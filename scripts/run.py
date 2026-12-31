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

"""Track one G1 motion or every clip from a LAFAN download or 50 Hz archive.

Decision wall time starts before observation and ends after writing the PD
targets, including action checks. MuJoCo advances four 5 ms steps afterward.
With --pace, release-to-command starts at the scheduled 50 Hz tick and
includes wake-up delay. Compilation and warm-up are outside both timers.
The first decision counts. A clip must finish within the height
and tilt limits and have world-frame XY RMSE at most 20 cm. The summary
also reports a 10 cm threshold with the same deadlines. Summary RMSE
averages per-clip errors over the executed frames, including failures.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import multiprocessing as mp
import os
import sys
from pathlib import Path
from time import perf_counter_ns, sleep
from typing import NamedTuple
from uuid import uuid4

for backend in ("OPENBLAS", "OMP", "MKL"):
    os.environ[f"{backend}_NUM_THREADS"] = "1"

import mujoco as mj
import numpy as np

# Allow running scripts/run.py directly from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import Controller, Observation, Plant, build, load
from src.model import DT, SUBSTEPS

__all__: list[str] = []
_PERIOD = int(DT * 1e9)
_XY_LIMIT = 0.20
_WINDOW = 11  # current frame and 200 ms of preview
_slot: int
_args: argparse.Namespace
_plant: Plant
_kernel: ctypes.CDLL
_motions: dict[str, tuple[np.ndarray, np.ndarray]]


class _Result(NamedTuple):
    complete: bool
    rmse: float
    peak: int
    over: int
    release_peak: int
    missed: int

    def passed(self, limit: float) -> bool:
        """Require the complete motion, world-frame tracking and every deadline."""
        return (
            self.complete
            and self.rmse <= limit
            and not self.over
            and not (_args.pace and self.missed)
        )


def _report(label: str, rows: list[_Result]) -> None:
    rmse = np.mean([r.rmse for r in rows])
    line = (
        f"{label}  XY RMSE {rmse:.4f} m"
        f"  decision max {max(r.peak for r in rows) / 1e6:.3f} ms"
        f"  over 20 ms {sum(r.over for r in rows)}"
    )
    if _args.pace:
        line += (
            f"  release-to-command max {max(r.release_peak for r in rows) / 1e6:.3f} ms"
            f"  missed {sum(r.missed for r in rows)}"
        )
    print(line, flush=True)


def _warmup(q: np.ndarray, v: np.ndarray) -> None:
    """Exercise a disposable controller on copies of the initial frame."""
    obs, controller = Observation(_plant), Controller(_plant, _kernel)
    qr, vr = (np.repeat(a[None], _WINDOW, axis=0) for a in (q, v))
    action = np.zeros(29)
    for _ in range(4):
        action = controller.action(*obs.observe(q, v, qr, vr, action))
        obs.target(action)


def _episode(name: str) -> _Result:
    q, v = _motions[name]
    _warmup(q[0], v[0])
    d = mj.MjData(_plant.model)
    d.qpos[:], d.qvel[:] = q[0], v[0]

    obs, controller = Observation(_plant), Controller(_plant, _kernel)
    previous = np.zeros(29)
    pad = ((0, _WINDOW - 1), (0, 0))
    qr, vr = (np.pad(a, pad, mode="edge") for a in (q, v))
    steps = len(q) - 1
    xy = np.empty((steps, 2))
    # Keep the raw release, observation and target-write timestamps. Touch
    # all log pages before the first release and write files after the clip.
    clock = np.empty((steps, 3), dtype=np.int64)
    clock.fill(0)
    if _args.record:
        state, actions = np.empty((steps, 71)), np.empty((steps, 29))
        state.fill(0)
        actions.fill(0)
    status = "complete"
    spin = _args.spin_us * 1000
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        origin = perf_counter_ns()
        if _args.stagger:
            origin = (origin // _PERIOD + 1) * _PERIOD + _slot * _PERIOD // _args.jobs
        for i in range(steps):
            if _args.pace:
                due = origin + i * _PERIOD
                wait = due - perf_counter_ns() - spin
                if wait > 0:
                    sleep(wait * 1e-9)
                while (begin := perf_counter_ns()) < due:
                    pass
            else:
                due = begin = perf_counter_ns()

            window = slice(i, i + _WINDOW)
            history, goal = obs.observe(
                d.qpos, d.qvel, qr[window], vr[window], previous
            )
            action = controller.action(history, goal)
            d.ctrl[:] = obs.target(action)
            finish = perf_counter_ns()
            clock[i] = due, begin, finish
            previous = action

            mj.mj_step(_plant.model, d, nstep=SUBSTEPS)
            x, r = d.qpos, q[i + 1]
            if d.warning.number.any() or not (
                np.isfinite(x).all() and np.isfinite(d.qvel).all()
            ):
                raise FloatingPointError((name, i, "state"))
            if _args.record:
                state[i, :36], state[i, 36:], actions[i] = x, d.qvel, action
            xy[i] = x[:2] - r[:2]
            if abs(x[2] - r[2]) > 0.25:
                status = "height"
                break
            if abs(2 * (x[4] * x[4] + x[5] * x[5] - r[4] * r[4] - r[5] * r[5])) > 0.8:
                status = "tilt"
                break
    finally:
        if was_enabled:
            gc.enable()

    end = i + 1
    rmse = np.sqrt(np.mean(np.linalg.norm(xy[:end], axis=1) ** 2))
    due_ns, begin_ns, finish_ns = clock[:end].T
    times = np.column_stack((finish_ns - begin_ns, finish_ns - due_ns))
    peak, release = times.max(axis=0)
    over, missed = np.count_nonzero(times > _PERIOD, axis=0)
    if _args.record:
        np.savez(
            _args.record / "traces" / f"{name}.npz",
            clock_ns=clock[:end],
            state=state[:end],
            actions=actions[:end],
            reference_q=q[1 : end + 1],
            reference_v=v[1 : end + 1],
            run_id=_args.run_id,
            slot=_slot,
            jobs=_args.jobs,
            paced=_args.pace,
            cpu=sorted(os.sched_getaffinity(0)),
        )
    row = _Result(status == "complete", rmse, peak, over, release, missed)
    if row.complete and rmse > _XY_LIMIT:
        status = "drift"
    _report(f"{name}  {status} {end}/{steps}", [row])
    return row


def _place(cpus: list[int]) -> None:
    global _slot
    _slot = (mp.current_process()._identity[0] - 1) % _args.jobs
    if cpus:
        os.sched_setaffinity(0, {cpus[_slot]})


def _main() -> int:
    global _args, _plant, _motions, _kernel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("raw"),
        help="Download or archive directory (default: raw)",
    )
    parser.add_argument(
        "--record",
        type=Path,
        help="Save states, actions and timestamps to a new directory",
    )
    parser.add_argument("--clip", help="One motion name (default: all clips)")
    parser.add_argument("--jobs", type=int, default=1, help="Independent simulations")
    parser.add_argument("--pace", action="store_true", help="Run at 50 Hz wall time")
    parser.add_argument("--pin", action="store_true", help="Use one CPU per worker")
    parser.add_argument("--stagger", action="store_true", help="Spread worker releases")
    parser.add_argument(
        "--spin-us",
        type=int,
        default=19999,
        help="Busy-wait interval before release, in microseconds (default 19999)",
    )
    _args = parser.parse_args()
    if _args.jobs < 1 or not 0 <= _args.spin_us < 20000:
        parser.error("Use at least one job and 0 to 19999 spin microseconds")
    if _args.stagger and not _args.pace:
        parser.error("--stagger requires --pace")
    try:
        _plant = Plant(_args.data)
        _motions = load(_args.data, _plant.names, _args.clip)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not _motions:
        parser.error(f"Unknown clip: {_args.clip}")
    names = sorted(_motions, key=lambda k: -len(_motions[k][0]))
    _args.jobs = min(_args.jobs, len(names))
    cpus = []
    if _args.pin:
        allowed = sorted(os.sched_getaffinity(0))
        if _args.jobs > len(allowed):
            parser.error("--pin requires one allowed CPU per worker")
        offset = min(2, len(allowed) - _args.jobs)
        cpus = allowed[offset : offset + _args.jobs]

    # Fork after compiling once. Every clip starts with fresh controller state.
    if _args.record:
        _args.run_id = uuid4().hex
        _args.record.mkdir(parents=True, exist_ok=False)
        (_args.record / "traces").mkdir()
        print(f"Recording run {_args.run_id}", flush=True)
    _kernel = build()
    with mp.get_context("fork").Pool(_args.jobs, _place, (cpus,)) as pool:
        rows = pool.map(_episode, names, chunksize=1)
    done = sum(r.complete for r in rows)
    passed = sum(r.passed(_XY_LIMIT) for r in rows)
    strict = sum(r.passed(0.10) for r in rows)
    n = len(rows)
    _report(
        f"Completed {done}/{n}  passed at 20 cm {passed}/{n}  at 10 cm {strict}/{n}",
        rows,
    )
    return int(passed != n)


if __name__ == "__main__":
    raise SystemExit(_main())
