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

"""G1 observation packing and action scaling compatible with BlinkMimic.

The frame layout follows upstream mdp.py, motion.py and rotations.py. The SDK
order, rest angles and motor parameters follow g1/g1_constants.py.
"""

from __future__ import annotations

from math import sqrt

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Plant

__all__ = ["Observation"]


class Observation:
    """Encode a single noise-free 50 Hz stream. Create one encoder per episode."""

    def __init__(self, plant: Plant) -> None:
        self.default = np.array(
            [-0.312, 0, 0, 0.669, -0.363, 0] * 2
            + [0, 0, 0]
            + [0.2, 0.2, 0, 0.6, 0, 0, 0]
            + [0.2, -0.2, 0, 0.6, 0, 0, 0]
        )
        self.default.flags.writeable = False
        self.scale = plant.action_scale
        self._history: np.ndarray | None = None

    def observe(
        self,
        q: np.ndarray,
        v: np.ndarray,
        qr: np.ndarray,
        vr: np.ndarray,
        previous_action: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return independent read-only (10, 99) history and (730,) future goal.

        Supply MuJoCo poses (WXYZ) and velocities in Plant order. Reference
        arrays start at the current frame and end at +10, repeating the last
        reference frame at the clip end. The previous full action is in SDK
        order, with zeros at reset. Root angular velocities are body-local.
        """
        if (q.shape, v.shape, qr.shape, vr.shape, previous_action.shape) != (
            (36,),
            (35,),
            (11, 36),
            (11, 35),
            (29,),
        ):
            raise ValueError("Expected G1 state, 11 reference frames and a 29D action")
        quat = np.empty((12, 4))
        quat[0] = q[3:7]
        quat[1:] = qr[:, 3:7]
        rotations = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        body, current, future = rotations[0], rotations[1], rotations[2:]

        # In the goal only the current reference's heading defines the axes.
        x, y = current[:2, 0]
        n = sqrt(x * x + y * y + 1e-9)
        heading = np.array(((x / n, -y / n, 0), (y / n, x / n, 0), (0, 0, 1)))
        goal = np.empty(730)
        g = goal.reshape(10, 73)
        g[:, :3] = (qr[1:, :3] - qr[0, :3]) @ heading
        g[:, 3:9] = (heading.T @ future[:, :, :2]).reshape(10, 6)
        g[:, 9:12] = np.einsum("nji,nj->ni", future, vr[1:, :3])
        g[:, 12:15] = vr[1:, 3:6]
        g[:, 15:44] = qr[1:, 7:]
        g[:, 44:] = 0.1 * vr[1:, 6:]

        history = np.empty((10, 99))
        o = history[-1]
        o[:29] = q[7:] - self.default
        o[29:58] = v[6:]
        o[58:61] = v[3:6]
        o[61:64] = -body[2]
        o[64:93] = previous_action
        o[93:] = (body.T @ current[:, :2]).reshape(6)
        if not np.isfinite(o).all() or not np.isfinite(goal).all():
            raise ValueError("Invalid BlinkMimic observation")
        history[:-1] = o if self._history is None else self._history[1:]
        self._history = history
        history.flags.writeable = goal.flags.writeable = False
        return history, goal

    def target(self, action: np.ndarray) -> np.ndarray:
        """Convert a full SDK action to read-only PD targets in Plant order."""
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite 29D BlinkMimic action")
        target = self.default + self.scale * action
        target.flags.writeable = False
        return target
