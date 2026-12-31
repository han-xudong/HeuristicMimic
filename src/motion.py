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

"""Load G1 reference motion, leaving all resampling outside the control loop."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    import torch

__all__ = ["load"]
_Motion = tuple[np.ndarray, np.ndarray]


def _angular_velocity(q: torch.Tensor) -> torch.Tensor:
    """World angular velocity, with one-sided differences at the endpoints."""
    import torch

    x, y, z, w = q.unbind(-1)
    k = 2.0 / (q * q).sum(-1)
    rot = torch.stack(
        (
            1 - k * (y * y + z * z),
            k * (x * y - z * w),
            k * (x * z + y * w),
            k * (x * y + z * w),
            1 - k * (x * x + z * z),
            k * (y * z - x * w),
            k * (x * z - y * w),
            k * (y * z + x * w),
            1 - k * (x * x + y * y),
        ),
        -1,
    ).view(-1, 3, 3)
    before = torch.cat((rot[:1], rot[:-1]))
    after = torch.cat((rot[1:], rot[-1:]))
    delta = after @ before.transpose(1, 2)
    # All relative rotations in this dataset are small. The scalar component
    # gives the best-conditioned conversion from a matrix to a quaternion.
    a, b, c, d, e, f, g, h, i = delta.reshape(-1, 9).unbind(1)
    if torch.any(a + e + i <= 1):
        raise ValueError("Unexpected orientation jump in the reference")
    t = torch.sqrt(1 + a + e + i)
    # Keep XYZW packed. Splitting out w before atan2 changes vectorization
    # and the last bit of some world angular velocities.
    relative = torch.stack((h - f, c - g, d - b, t.square()), 1) / (2 * t[:, None])
    xyz = relative[:, :3]
    half = torch.atan2(torch.linalg.norm(xyz, dim=-1), relative[:, 3])
    angle = 2 * half
    ratio = torch.where(
        angle > 1e-6, half.sin() / angle.clamp_min(1e-6), 0.5 - angle * angle / 48
    )
    span = torch.full_like(ratio, 0.04)
    span[0] = span[-1] = 0.02
    return xyz / ratio[:, None] / span[:, None]


def _csv(path: Path) -> _Motion:
    """Resample a 30 Hz clip at 50 Hz using the benchmark's float32 arithmetic."""
    import torch
    from torch.nn.functional import normalize

    raw = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    if raw.shape[1] != 36 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError(f"Invalid G1 motion in {path}")
    poses = torch.from_numpy(raw)
    count = (len(raw) - 1) * 5 // 3 + 1
    time = torch.arange(count, dtype=torch.float32) * 0.02 * 30
    j = time.floor().long().clamp(max=len(raw) - 2)
    u = (time - j.float()).clamp(0, 1)[:, None]
    p0, p1 = poses[j], poses[j + 1]
    pose = (1 - u) * p0 + u * p1
    a = normalize(p0[:, 3:7], dim=-1)
    b = normalize(p1[:, 3:7], dim=-1)
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp(max=1)
    small = dot > 1 - 1e-7
    arc = torch.acos(torch.where(small, 0.0, dot))
    denom = arc.sin()
    wa = torch.where(small, 1 - u, ((1 - u) * arc).sin() / denom)
    wb = torch.where(small, u, (u * arc).sin() / denom)
    quat = normalize(wa * a + wb * b, dim=-1)
    vel = torch.gradient(torch.cat((pose[:, :3], pose[:, 7:]), 1), spacing=0.02, dim=0)[
        0
    ]
    angular = _angular_velocity(quat)
    # Match the extra normalization used in the original 50 Hz archive.
    pose[:, 3:7] = normalize(quat, dim=-1)
    return _state(pose.numpy(), torch.cat((vel[:, :3], angular, vel[:, 3:]), 1).numpy())


def _state(pose: np.ndarray, vel: np.ndarray) -> _Motion:
    """Convert XYZW and world rates to MuJoCo WXYZ and body-local rates."""
    q, v = pose.astype(float), vel.astype(float)
    r = Rotation.from_quat(q[:, 3:7])
    v[:, 3:6] = r.apply(v[:, 3:6], inverse=True)
    q[:, 3:7] = r.as_quat(scalar_first=True)
    return q, v


def load(folder: Path, names: list[str], clip: str | None = None) -> dict[str, _Motion]:
    """Read raw LAFAN clips or an existing 50 Hz archive in SDK order."""
    archive = folder / "motion.npz"
    if not archive.is_file():
        import torch

        paths = sorted((folder / "g1").glob("*.csv"))
        if not paths or any(not p.stem.isidentifier() for p in paths):
            raise ValueError(f"Expected named G1 CSVs in {folder / 'g1'}")
        torch.set_num_threads(1)
        return {p.stem: _csv(p) for p in paths if clip is None or p.stem == clip}

    with np.load(archive, allow_pickle=False) as z:
        if (
            z["joint_names"].tolist() != names
            or str(z["quaternion_order"]) != "xyzw"
            or z["fps"] != 50
        ):
            raise ValueError("Expected G1 50 Hz XYZW with SDK joint names")
        q, v = _state(z["qpos"], z["qvel"])
        lengths, starts, clips = z["lengths"], z["starts"], z["names"].tolist()
        if (
            not clips
            or len(clips) != len(set(clips))
            or any(not k.isidentifier() for k in clips)
            or (lengths < 2).any()
            or not np.array_equal(starts, np.cumsum(lengths) - lengths)
            or q.shape != (sum(lengths), 36)
            or v.shape != (len(q), 35)
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid G1 motion archive")
        return {
            k: (q[s : s + n], v[s : s + n])
            for k, s, n in zip(clips, starts, lengths, strict=True)
            if clip is None or k == clip
        }
