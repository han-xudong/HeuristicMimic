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

"""Model-based odometry in a frame fixed to the first reference heading."""

from __future__ import annotations

from math import cos, sin, hypot

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .observation import Observation
from .model import DT, SUBSTEPS, Plant

__all__ = ["Estimator"]


def _rotation(pair: np.ndarray) -> np.ndarray:
    """Decode two columns interleaved by row, with the third given by handedness."""
    mat = np.empty((*pair.shape[:-2], 3, 3))
    mat[..., :2] = pair
    mat[..., 2] = np.cross(pair[..., 0], pair[..., 1])
    return mat


def _initial_rotation(up: np.ndarray) -> np.ndarray:
    x, y, z = up
    h = hypot(y, z)
    if h < 1e-9:
        return np.array([[0.0, 0.0, -x], [0.0, 1.0, 0.0], [x, 0.0, 0.0]])
    return np.array([[h, -x * y / h, -x * z / h], [0.0, z / h, -y / h], [x, y, z]])


class Estimator:
    """Recover local state estimates from the BlinkMimic actor stream only.

    Each instance tracks one episode. Initial XY and heading define a fixed
    local coordinate frame. Initial height is inferred from support geometry.
    """

    def __init__(self, plant: Plant) -> None:
        self.sensor = Observation(plant)
        self._m = plant.model
        self._d = mj.MjData(self._m)
        self._previous: tuple[np.ndarray, np.ndarray] | None = None
        self._axis = 0.0
        self._contact = False
        self._warm = np.zeros(35)
        self._jac = np.empty((61, 5))
        self._eps = np.array([1e-6, 1e-4, 1e-4, 1e-4, 1e-4])
        self._limits = np.array([0.004, 0.10, 0.10, 0.10, 0.12])
        self._reg = np.diag([4.0, 0.01, 0.01, 0.01, 0.005])

    @property
    def friction_yaw(self) -> float:
        """Estimated rotation into the simulation friction frame, from observed motion."""
        return self._axis

    def warm_start(self, out: np.ndarray) -> None:
        """Copy accelerations from the observer's private dynamics model."""
        out[:] = self._warm

    def _simulate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Propagate one servo interval with an assumed height and velocity."""
        d = self._d
        theta = x[4]
        c, s = cos(theta), sin(theta)
        a, b = cos(0.5 * theta), sin(0.5 * theta)
        w, i, j, k = self._q[3:7]
        d.qpos[:3] = (0, 0, x[0])
        d.qpos[3:7] = (a * w - b * k, a * i - b * j, a * j + b * i, a * k + b * w)
        d.qpos[7:] = self._q[7:]
        d.qvel[:3] = (c * x[1] - s * x[2], s * x[1] + c * x[2], x[3])
        d.qvel[3:] = self._v[3:]
        d.time = 0.0
        d.qacc_warmstart[:] = self._warm
        mj.mj_step(self._m, d, nstep=SUBSTEPS)
        xp, yp, zp = d.qpos[:3]
        vx, vy, vz = d.qvel[:3]
        state = np.array(
            (c * xp + s * yp, c * yp - s * xp, zp, c * vx + s * vy, c * vy - s * vx, vz)
        )
        error = np.empty(61)
        error[:32] = d.qvel[3:] - self._observed_v
        error[32:] = 80 * (d.qpos[7:] - self._observed_q)
        return state, error

    def _correct(
        self, q: np.ndarray, v: np.ndarray, action: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Use contact-induced changes in observed velocities to infer translation."""
        self._observed_q, self._observed_v = q[7:], v[3:]
        self._d.ctrl[:] = self.sensor.target(action)
        x = np.array([self._q[2], *self._v[:3], self._axis])
        state, error = self._simulate(x)
        norm = error @ error
        original_z = x[0]
        needs_fit = norm > 1e-10
        if needs_fit and not self._contact:
            # Resolve touchdown timing before differentiating through contacts.
            # During free fall the initial height remains unobservable.
            trial = x.copy()
            for offsets in (
                (0.010, 0.006, 0.003, -0.003, -0.006, -0.009),
                (-0.0015, 0.0015),
                (-0.00075, 0.00075),
                (-0.000375, 0.000375),
            ):
                center = x[0]
                for shift in offsets:
                    trial[0] = center + shift
                    y, e = self._simulate(trial)
                    score = e @ e
                    if score < norm:
                        state, error, norm = y, e, score
                        x[0] = trial[0]
                    if norm < 1e-10:
                        break
                if norm < 1e-10:
                    break
        # The initial linear velocity is supplied by the reference displacement.
        # Fit height and friction-axis yaw alone until contact is established.
        # The latter accounts for MuJoCo's world-oriented pyramidal friction.
        for _ in range(3 if not self._contact else 1):
            if norm < 1e-10:
                break
            jac = self._jac
            jac.fill(0.0)
            for j in (range(5) if self._contact else (0, 4)):
                h = self._eps[j]
                trial = x.copy()
                trial[j] += h
                _, e = self._simulate(trial)
                jac[:, j] = (e - error) / h
            if np.max(abs(jac[:, 0])) < 1e-3:
                trial = x.copy()
                trial[0] -= 0.002
            else:
                step = np.linalg.solve(jac.T @ jac + self._reg, jac.T @ error)
                trial = x - np.clip(step, -self._limits, self._limits)
            y, e = self._simulate(trial)
            score = e @ e
            if score >= norm:
                break
            state, error, norm, x = y, e, score, trial
        # A local fit on one face of the friction pyramid can wrongly
        # attribute a contact impulse to horizontal velocity. If the
        # mismatch is still large after correction, test the quarter-turn
        # periodic friction axis at fixed height and velocity. Accept a
        # new axis only if it halves the remaining sensory residual.
        if self._contact and norm > 0.01:
            trial = np.array([self._q[2], *self._v[:3], self._axis])
            threshold = 0.25 * norm
            for angle in (1, -1, 2, -2, 3):
                trial[4] = self._axis + angle * (np.pi / 12)
                y, e = self._simulate(trial)
                score = e @ e
                if score < threshold:
                    state, error, norm = y, e, score
                    x[:] = trial
                    threshold = score
                if norm < 1e-10:
                    break
        # The last trial can have been rejected. Keep only accepted warm starts.
        if needs_fit and (not self._contact or norm >= 1e-10):
            state, _ = self._simulate(x)
        self._axis = float(x[4])
        dz = 0.0 if self._contact else x[0] - original_z
        self._contact |= bool(self._d.ncon)
        self._warm[:] = self._d.qacc_warmstart
        state[:2] += self._q[:2]
        return state, dz

    def update(
        self,
        history: np.ndarray,
        goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Estimate measured q, v and reference qr, vr for frames 0 through +10."""
        if history.shape != (10, 99) or goal.shape != (730,):
            raise ValueError(
                "Expected a 10 by 99 observation history and 730 goal values"
            )
        o, g = history[-1], goal.reshape(10, 73)
        rel = _rotation(o[93:].reshape(3, 2))
        first = self._previous is None
        current = _initial_rotation(-o[61:64] @ rel) if first else self._ref_rot
        robot = current @ rel.T
        cx, sy = current[:2, 0]
        # Invert the upstream heading convention, including its 1e-9
        # normalization term. Use a fixed frame at the pitch singularity.
        mag = cx * cx + sy * sy
        if mag < 1e-16:
            back = np.eye(3)
        else:
            f = (mag + 1e-9) ** 0.5 / mag
            back = np.array(
                [[cx * f, -sy * f, 0.0], [sy * f, cx * f, 0.0], [0.0, 0.0, 1.0]]
            )
        future = _rotation(back @ g[:, 3:9].reshape(10, 3, 2))
        rots = np.empty((12, 3, 3))
        rots[0], rots[1], rots[2:] = robot, current, future
        quat = Rotation.from_matrix(rots).as_quat(scalar_first=True)
        q, v = np.empty(36), np.empty(35)
        qr, vr = np.empty((11, 36)), np.empty((11, 35))
        q[3:7] = quat[0]
        q[7:] = o[:29] + self.sensor.default
        v[3:6] = o[58:61]
        v[6:] = o[29:58]
        dp = g[:, :3] @ back.T
        if first:
            q[:3] = 0
            self._d.qpos[:] = q
            mj.mj_fwdPosition(self._m, self._d)
            # The deepest contact anchors the initial height, even off the feet.
            q[2] = -min(self._d.contact.dist, default=0.0)
            v[:3] = dp[0] / DT
            qr[0] = q
            vr[0] = v
        else:
            state, dz = self._correct(q, v, o[64:93])
            q[:3], v[:3] = state[:3], state[3:]
            qr[0], vr[0] = self._previous
            qr[0, 2] += dz
        qr[1:, :3] = qr[0, :3] + dp
        qr[:, 3:7] = quat[1:]
        qr[1:, 7:] = g[:, 15:44]
        vr[1:, :3] = np.einsum("nij,nj->ni", future, g[:, 9:12])
        vr[1:, 3:6] = g[:, 12:15]
        vr[1:, 6:] = 10 * g[:, 44:]
        self._q, self._v = q.copy(), v.copy()
        self._previous = qr[1].copy(), vr[1].copy()
        self._ref_rot = Rotation.from_quat(quat[2], scalar_first=True).as_matrix()
        return q, v, qr, vr
