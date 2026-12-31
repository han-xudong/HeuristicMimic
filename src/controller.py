# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Single G1 controller with a ten-step receding horizon.

Read Controller.action first. The observation estimator supplies the state,
support geometry and momentum shape a private reference window,
and the C++ solver returns feedforward corrections and feedback gains.
"""

from __future__ import annotations

import ctypes as ct
from enum import IntEnum
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from numpy.linalg import norm
from scipy.spatial.transform import Rotation

from .estimator import Estimator
from .model import DT, Plant

__all__ = ["Controller", "build"]

_HORIZON = 10
_STRIDE = 2
_PADS = np.array([[7, 8, 9, 10], [16, 17, 18, 19]])
_FLOOR_HEIGHT = 0.42
_TIME = DT * np.arange(_HORIZON + 1)[:, None]
_PROGRESS = _TIME[:, 0] / 0.20
_TILT_BLEND = np.minimum(_TIME[:, 0] / 0.15, 1.0)


def _unit(value: float) -> float:
    """Saturate a scalar blend weight."""
    return min(1.0, max(0.0, value))


class _Gain(IntEnum):
    """Online gains in mpc.hpp order."""

    STRIDE = 0
    POSTURE = 1
    SUPPORT_HEIGHT = 2
    SUPPORT_SPEED = 3
    SWING_LIFT = 4
    ORIENTATION = 5
    LINEAR_VELOCITY = 6
    ANGULAR_VELOCITY = 7
    CROUCH = 8
    TERMINAL_COM = 9
    STANCE_FOOT = 10
    IMPULSE = 11


def _bind(library: Path) -> ct.CDLL:
    lib = ct.CDLL(str(library))
    shapes = (
        (11, 36),
        (11, 35),
        (29,),
        (len(_Gain),),
        (107,),
        (10, 29),
        (72,),
        (29, 70),
    )
    arrays = [
        np.ctypeslib.ndpointer(dtype=np.float64, shape=shape, flags="C_CONTIGUOUS")
        for shape in shapes
    ]
    lib.optimize_window.argtypes = [ct.c_void_p, ct.c_void_p, *arrays, ct.c_int]
    lib.optimize_window.restype = ct.c_double
    return lib


def build(folder: Path | None = None) -> ct.CDLL:
    """Load a newly compiled kernel, outside the servo loop."""
    if folder is None:
        with TemporaryDirectory(prefix="g1-solver-") as temporary:
            return build(Path(temporary))
    root = Path(mj.__file__).resolve().parent
    # Prefer a system install. Some Python environments bundle Eigen with CasADi.
    eigen = Path(os.environ.get("EIGEN_INCLUDE_DIR", "/usr/include/eigen3"))
    if "EIGEN_INCLUDE_DIR" not in os.environ and not (eigen / "Eigen/Dense").is_file():
        eigen = root.parent / "casadi/include/eigen3"
    if not (eigen / "Eigen/Dense").is_file():
        raise FileNotFoundError("Install libeigen3-dev or set EIGEN_INCLUDE_DIR")
    folder.mkdir(parents=True, exist_ok=True)
    library = folder.resolve() / "solver.so"
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-march=native",
            "-O3",
            "-DNDEBUG",
            "-DEIGEN_DONT_PARALLELIZE",
            "-DEIGEN_UNROLLING_LIMIT=0",
            f"-I{root/'include'}",
            f"-I{eigen}",
            "-o",
            str(library),
            str(Path(__file__).with_name("solver.cc")),
            f"-Wl,-rpath,{root}",
            str(root / f"libmujoco.so.{mj.__version__}"),
        ],
        check=True,
    )
    return _bind(library)


class Controller:
    """One controller per continuous episode, using only actor inputs.

    The model is immutable. All dynamics, observer and local feedback buffers
    are private. No simulation handle from the evaluator enters action().
    """

    def __init__(self, plant: Plant, lib: ct.CDLL) -> None:
        self._est = Estimator(plant)
        self._model = plant.model
        self._data = mj.MjData(plant.model)
        self._scale = plant.scale.copy()
        self._lib = lib

        self._gains = np.empty(len(_Gain))
        self._cmd = np.empty((_STRIDE, 29))
        self._error = np.empty(70)
        self._initial = np.zeros(107)
        # Warm start, predicted state and next feedback law.
        self._residual = np.zeros((_HORIZON, 29))
        self._states = np.empty(72)
        self._feedback = np.empty((29, 70))
        self._feedback_index = 0
        self._risk = 0.0
        self._first = True
        self._height_error = 0.0
        self._recent_speed = 0.0
        self._near_floor = 0.0
        self._plane_error = 0.0

    def action(self, history: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Return 29 normalized joint targets for one 20 ms control tick.

        q and v are estimates of robot pose and velocity. qr and vr hold
        the current reference and ten future frames. All four are private
        to this call, so the solver can change its targets in place.
        """
        q, v, qr, vr = self._est.update(history, goal)
        i = self._step_index(q, v, qr, vr)
        if i == 0:
            self._rotation = Rotation.from_rotvec([0.0, 0.0, self._est.friction_yaw])
            self._align(qr, vr)
            self._align(q, v)
            self._prepare_targets(q, v, qr, vr)
            self._solve(q, v, qr, vr)
            correction = self._residual[0]
        else:
            self._align(q, v)
            correction = self._feedback_step(q, v)
        self._feedback_index = (i + 1) % _STRIDE
        io = self._est.sensor
        return (self._cmd[i] - io.default) / io.scale + correction

    def _step_index(
        self,
        q: np.ndarray,
        v: np.ndarray,
        qr: np.ndarray,
        vr: np.ndarray,
    ) -> int:
        """Replan early when a turn, descent or tracking error needs feedback."""
        self._min_z = qr[:, 2].min()
        self._peak_yaw = np.abs(vr[:, 5]).max()

        # Peak filters retain recent speed and low support through brief gaps.
        self._recent_speed = max(norm(vr[0, :2]), self._recent_speed * 0.99)
        self._near_floor = max(
            self._near_floor * 0.98, float(self._min_z < _FLOOR_HEIGHT)
        )
        support = self._support(q, v, qr)
        if self._feedback_index and not (
            support
            or (
                self._peak_yaw > 10.0
                and self._min_z > 0.48
                and self._near_floor <= 0.15
            )
            or (norm(v[:2]) > 2.0 and self._min_z > 0.55)
            or abs(v[2]) > 0.60
            or norm(v[3:5]) > 2.0
            or norm(v[:2] - vr[0, :2]) > 0.47
            or q[2] < max(0.59, qr[0, 2] - 0.06)
        ):
            return self._feedback_index
        self._gains[_Gain.STANCE_FOOT] = 0.5 * support
        self._gains[_Gain.POSTURE] = 2.0 + support
        self._gains[_Gain.TERMINAL_COM] = 3500 + 4500 * support
        # Shift the warm start by the number of commands actually sent.
        self._gains[_Gain.STRIDE] = self._feedback_index or _STRIDE
        return 0

    def _align(self, q: np.ndarray, v: np.ndarray) -> None:
        """Express a state or reference window in this stride's contact frame."""
        r = self._rotation
        q[..., :3] = r.apply(q[..., :3])
        v[..., :3] = r.apply(v[..., :3])
        q[..., 3:7] = (r * Rotation.from_quat(q[..., 3:7], scalar_first=True)).as_quat(
            scalar_first=True
        )

    def _prepare_targets(
        self, q: np.ndarray, v: np.ndarray, qr: np.ndarray, vr: np.ndarray
    ) -> None:
        """Adjust the private tracking targets before each horizon solve."""
        ref, rate = qr[0].copy(), vr[0].copy()
        self._gains[_Gain.ORIENTATION] = 6.0
        self._gains[_Gain.ANGULAR_VELOCITY] = 2.5
        # Balance around the pelvis, independently of world-frame drift.
        co, cm = self._momentum(q, v)
        cr, rm = self._momentum(ref, rate)
        error = co - cr + 0.25 * (cm - rm)
        self._track_path(q, qr, vr)
        if self._min_z > (0.52 if self._risk else 0.55) and self._near_floor < 0.15:
            self._balance_step(q, error, ref, rate, qr, vr)
        self._fit_support(q, error, ref, rate, qr, vr)

    def _fit_support(
        self,
        q: np.ndarray,
        error: np.ndarray,
        ref: np.ndarray,
        rate: np.ndarray,
        qr: np.ndarray,
        vr: np.ndarray,
    ) -> None:
        """Probe contacts on a lowered copy and fit the path to available support."""
        n = len(qr)
        pad, gap, z = np.empty((3, n))
        velocity = np.empty((n, 3))
        bias = np.zeros((n, 2))
        for i, x in enumerate(qr):
            d = self._centroidal(x, vr[i], drop=0.20)
            mj.mj_collision(self._model, d)
            velocity[i] = d.subtree_linvel[1]
            z[i] = d.subtree_com[1, 2] + 0.20
            gap[i] = 0.20 + min(d.contact.dist, default=0.0)
            pad[i] = d.geom_xpos[_PADS, 2].min() + 0.195
            if d.ncon:
                weights = np.exp((gap[i] - 0.20 - d.contact.dist) * 32)
                center = weights @ d.contact.pos[:, :2] / weights.sum()
                bias[i] = (d.subtree_com[1, :2] - center) / max(z[i], 0.30)
        # Normal impulse divided by weight times 200 ms. Free fall gives zero.
        load = _unit(1.0 + (velocity[-1, 2] - velocity[0, 2]) / 1.962)
        nonsole = _unit((np.max(np.minimum(pad, 0.20) - gap) - 0.01) * 25)
        unsupported = _unit((gap.min() - 0.025) * 25.0) * _unit((load - 0.60) * 3.0)
        ground = _unit(self._near_floor * 8)
        low = _unit((0.62 - z.min()) * 10.0) * max(nonsole, ground)
        # Filter sustained support errors over multiple horizons.
        pull = max(low, unsupported)
        static = np.clip(1.0 - norm(velocity, axis=1) / 0.8, 0.0, 1.0)
        stillness = np.exp(-np.sum(velocity**2, axis=1) / 0.64)
        gap_sample = min(gap.min(), self._plane_error + 0.04)
        offset = (1.0 - low) * (gap_sample * stillness.mean())
        self._plane_error += 0.025 * (offset - self._plane_error)
        drift_weight = _unit((self._plane_error - 0.009) / 0.006)
        # Apply the same support moment arm to both hips and ankles.
        h = bias * (static * load * low)[:, None] * 0.9
        h += _PROGRESS[:, None] * np.clip(error, -0.2, 0.2) * 0.12 * low
        h += bias * (load * drift_weight * 0.75 * stillness)[:, None]
        self._leg_shift(qr, np.c_[np.clip(h, -0.4, 0.4), np.zeros(n)])
        effort = pull * (1.0 - drift_weight)
        qr[:, 2] -= (
            effort
            * (
                0.9 * load * np.clip(gap - 0.012, 0, 0.14)
                + 0.5 * np.clip(gap + 0.015, -0.06, 0.0)
            )
            + drift_weight * load * gap
        )
        delta = ref[:2] - q[:2]
        # Radial feedback with a speed limit of 0.8 m/s.
        drift = delta * (0.8 / max(0.8 / 2.2, norm(delta)))
        qr[:, :2] += drift_weight * (q[:2] - qr[0, :2])
        correction = effort * (drift + rate[:2] - vr[0, :2])
        correction += drift_weight * (2.0 * delta + rate[:2] - vr[0, :2])
        support = low * nonsole * load * (1.0 - ground)
        # Scale recovery by inferred load in flight and during non-foot support.
        weight = self._gains[_Gain.IMPULSE] * load + support * (1.0 - unsupported)
        correction += weight * (np.sqrt(9.81 / z.mean()) * (delta - error) - drift)
        self._steer(qr, vr, correction)
        self._gains[_Gain.IMPULSE] += drift_weight + support
        self._gains[_Gain.TERMINAL_COM] += effort * 4000.0
        self._gains[_Gain.LINEAR_VELOCITY] = 5.0 + effort * 10.0
        self._gains[_Gain.ORIENTATION] += low * 4.0
        self._gains[_Gain.SWING_LIFT] = 0.156 * (1.0 + low * (0.95 - 1.0))

    def _solve(
        self, q: np.ndarray, v: np.ndarray, qr: np.ndarray, vr: np.ndarray
    ) -> None:
        """Refine one receding horizon and retain it as the next warm start."""
        self._initial[:36], self._initial[36:71] = q, v
        self._est.warm_start(self._initial[71:106])
        self._cmd[:] = qr[1 : _STRIDE + 1, 7:]
        cost = self._lib.optimize_window(
            self._model._address,
            self._data._address,
            qr,
            vr,
            self._scale,
            self._gains,
            self._initial,
            self._residual,
            self._states,
            self._feedback,
            int(self._first),
        )
        if not np.isfinite(cost):
            raise FloatingPointError("Invalid local dynamics solution")
        # Exclude the requested lift from the next height error.
        self._height_error = qr[-1, 2] - self._launch_lift - self._states[-1]
        self._first = False

    def _feedback_step(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Correct the current target using the measured state deviation."""
        nominal = self._states
        mj.mj_differentiatePos(self._model, self._error[:35], 1.0, nominal[:36], q)
        self._error[35:] = v - nominal[36:71]
        return np.clip(self._residual[1] + self._feedback @ self._error, -3.8, 3.8)

    def _clearance(self, q: np.ndarray) -> float:
        """Return the lower of the two reference soles above ground."""
        m, d = self._model, self._data
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        return min(
            d.xpos[body, 2]
            - 0.005
            + (m.geom_pos[pad : pad + 4] @ d.xmat[body, 6:]).min()
            for body, pad in ((7, 7), (13, 16))
        )

    def _centroidal(self, q: np.ndarray, v: np.ndarray, drop: float = 0.0) -> mj.MjData:
        """Refresh COM velocity and angular momentum on the shared scratch model."""
        d, m = self._data, self._model
        d.qpos[:], d.qvel[:] = q, v
        d.qpos[2] -= drop
        mj.mj_fwdKinematics(m, d)
        mj.mj_comVel(m, d)
        mj.mj_subtreeVel(m, d)
        return d

    def _momentum(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return COM offset and equivalent horizontal velocity about ground support."""
        d = self._centroidal(q, v)
        c = d.subtree_com[1]
        w = d.subtree_angmom[1]
        relative = c[:2] - q[:2]
        speed = d.subtree_linvel[1, :2] + np.array([w[1], -w[0]]) / (
            self._model.body_subtreemass[1] * max(c[2], 0.4)
        )
        return relative, speed

    def _balance_step(
        self,
        q: np.ndarray,
        err: np.ndarray,
        ref: np.ndarray,
        rate: np.ndarray,
        qr: np.ndarray,
        vr: np.ndarray,
    ) -> None:
        """Relax path recovery if the required step is beyond reach."""
        offset = q[:2] - ref[:2] + err
        length = norm(offset)
        release = _unit((length - 0.60) / 0.20)
        correction = (rate[:2] - vr[0, :2]) * release
        self._steer(qr, vr, correction)
        rp = Rotation.from_quat(ref[3:7], scalar_first=True)
        tilt = (rp.inv() * Rotation.from_quat(q[3:7], scalar_first=True)).as_rotvec()
        distance = norm(err)
        score = max(distance, norm(tilt[:2]) * 0.48, abs(self._height_error) * 1.7)
        risk = _unit((score - 0.12) / 0.11)
        self._risk = max(self._risk * 0.86, risk)
        if self._risk < 0.10:
            self._risk = 0.0
            return
        w = self._risk
        self._gains[_Gain.ORIENTATION] += 5 * w
        self._gains[_Gain.ANGULAR_VELOCITY] += w
        offset = w * 0.4 * err * (0.25 / max(0.25 / 1.3, distance))
        self._leg_shift(qr, np.r_[offset, 0.0], _PROGRESS[:, None])
        phase = _TILT_BLEND * w * 1.25
        roll, pitch = np.clip(tilt[:2], -0.35, 0.35)
        qr[:, 7:19:6] -= pitch * phase[:, None]
        qr[:, 8:19:6] -= roll * phase[:, None]

    @staticmethod
    def _steer(qr: np.ndarray, vr: np.ndarray, velocity: np.ndarray) -> None:
        """Apply the same horizontal velocity correction to pose and twist."""
        vr[:, :2] += velocity
        qr[:, :2] += _TIME * velocity

    def _track_path(self, q: np.ndarray, qr: np.ndarray, vr: np.ndarray) -> None:
        """Limit catch-up and set vertical reach in the private window."""
        xy = qr[:, :2]
        delta = xy[0] - q[:2]
        drift = np.clip(0.72 * delta, -0.30, 0.30)
        xy[:] = q[:2] + np.clip(delta, -0.04, 0.04) + (xy - xy[0]) + _TIME * drift
        vr[:, :2] += drift
        speed = norm(vr[0, :2])
        distance = norm(delta)
        nominal = Rotation.from_quat(qr[:, 3:7], scalar_first=True)
        yaw = (
            Rotation.from_quat(q[3:7], scalar_first=True) * nominal[0].inv()
        ).as_rotvec()[2]
        yaw_error = max(abs(yaw) - 0.30, 0.0) * _unit(self._peak_yaw - 1.0)
        yaw_error *= _unit((0.15 - self._near_floor) * 10.0) * _unit(
            (2.0 - self._recent_speed) * 5.0
        )
        if yaw_error:
            turn = Rotation.from_rotvec([0.0, 0.0, np.copysign(yaw_error, yaw)])
            qr[:, 3:7] = (turn * nominal).as_quat(scalar_first=True)

        # Widen support tolerances and ease crouch with speed.
        run = self._launch_lift = self._gains[_Gain.IMPULSE] = 0.0
        if self._min_z > 0.55:
            run = _unit((speed - 2.0) * 2.0)
            self._shape_vertical(qr, vr)
        self._gains[_Gain.SUPPORT_HEIGHT] = 107.441 * (1.0 - 0.30 * run)
        self._gains[_Gain.SUPPORT_SPEED] = 8.6456 * (1.0 - 0.75 * run)
        self._gains[_Gain.CROUCH] = 0.032 * (1.0 - 0.65 * run)
        # Limit catch-up speed along the drift direction, even on diagonals.
        excess = min(0.30, max(0.0, distance - 0.21))
        recovery = 1.15 * excess * delta / max(distance, 0.21)
        self._steer(qr, vr, recovery)

        # Brake and redirect toward the final 60 ms of the window without
        # adding acceleration in the direction of travel.
        change = vr[-3:, :2].mean(0) - vr[0, :2]
        heading = vr[0, :2] / max(2.0, speed)
        change -= max(0.0, change @ heading) * heading
        turning = _unit((norm(change) - 0.42) * 2.0)
        braking = 0.18 * (run * turning) * change
        self._steer(qr, vr, braking)

    @staticmethod
    def _leg_shift(
        qr: np.ndarray, offset: np.ndarray, weight: float | np.ndarray = 1.0
    ) -> None:
        """Map a world-frame support correction to both hips and ankles."""
        body = Rotation.from_quat(qr[:, 3:7], scalar_first=True)
        local = body.inv().apply(offset)
        x, y = local[:, :1], local[:, 1:2]
        qr[:, 7:19:6] -= weight * x
        qr[:, 8:19:6] += weight * y
        qr[:, 11:19:6] += weight * 0.5 * x
        qr[:, 12:19:6] -= weight * 0.5 * y

    def _shape_vertical(self, qr: np.ndarray, vr: np.ndarray) -> None:
        """Use sole rise for lift and vertical energy for momentum."""
        sole = self._clearance(qr[-1])
        # 0.99 m is neutral reach plus 200 ms of free fall.
        extension = np.maximum(0.0, qr[:, 2] + vr[:, 2] ** 2 / 19.62 - 0.99)
        self._gains[_Gain.IMPULSE] = 15 * extension.mean()
        # Project the last 40 ms of sole rise over 120 ms.
        rise = sole - self._clearance(qr[-3])
        self._launch_lift = max(0.0, min(3.0 * (rise - 0.04), 3.0 * (sole - 0.10), 0.2))
        qr[:, 2] += self._launch_lift * _PROGRESS**2

    def _support(self, q: np.ndarray, v: np.ndarray, qr: np.ndarray) -> float:
        """Measure the demand on a single foot or a loaded pivot."""
        if self._near_floor >= 0.15 or self._min_z <= 0.5 or self._recent_speed >= 2.0:
            return 0.0
        span = 0.0
        m, d = self._model, self._data
        for j in (0, 5, 10):
            d.qpos[:] = qr[j]
            mj.mj_kinematics(m, d)
            span = max(span, abs(d.xpos[7, 2] - d.xpos[13, 2]))
        # Stiffen a loaded leg when the other ankle is elevated.
        swing = _unit((span - 0.55) * 5)

        turn = _unit((self._peak_yaw - 8.0) * 0.5)
        if not turn or max(self._clearance(qr[j]) for j in (0, 5, 10)) > 0.035:
            return swing
        momentum = self._centroidal(q, v).subtree_angmom[1, 2]
        load = _unit(abs(momentum) - 2.0)
        return max(swing, turn * load)
