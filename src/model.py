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

"""Standalone floating-base G1 simulation for LAFAN1 policy experiments."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

__all__ = ["Plant", "DT", "SUBSTEPS"]

DT = 0.02
SUBSTEPS = 4

# This URDF stores the joints in SDK order. The solver also relies on its pad IDs.
_URDF = "824ce02c2c1e489aa8dece47a10fe02d1872289c0e6d01ba51abd291e66b7b2c"
# In this model the torque limit (N m) uniquely identifies the rotor inertia (kg m²).
_INERTIA = {
    88: 0.01017752004132231,
    139: 0.025101924999999997,
    50: 0.00721945,
    25: 0.003609725,
    5: 0.00425,
}


class Plant:
    """Build the floating-base G1 from the original or archived robot folder."""

    def __init__(self, folder: Path) -> None:
        robot = folder / "robot_description/g1"
        if not robot.is_dir():
            robot = folder / "robot"
        source = (robot / "g1_29dof_rev_1_0.urdf").resolve(strict=True)
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != _URDF:
            raise ValueError("Expected the pinned G1 29-DoF URDF")
        xml = ET.fromstring(raw)
        joints = xml.findall("joint[@type='revolute']")
        self.names = [j.attrib["name"] for j in joints]
        effort = np.array([float(j.find("limit").attrib["effort"]) for j in joints])
        inertia = np.array([_INERTIA[t] for t in effort])
        omega = 20 * 3.1415926535
        kp, kd = inertia * omega**2, inertia * (4 * omega)
        self.scale = 0.25 * effort / kp
        # The actor convention uses rounded inertias. Dynamics use full precision.
        self.action_scale = 0.25 * effort / (inertia.round(9) * omega**2)
        self.action_scale.flags.writeable = False

        xml.find("mujoco/compiler").attrib.update(
            meshdir=str(source.parent) + "/", discardvisual="true"
        )
        ET.SubElement(xml, "link", name="world")
        floating = ET.SubElement(xml, "joint", name="floating", type="floating")
        ET.SubElement(floating, "parent", link="world")
        ET.SubElement(floating, "child", link="pelvis")
        spec = mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
        # Disjoint collision bits permit robot/ground but exclude robot/robot.
        for g in spec.geoms:
            g.contype = 1
            g.conaffinity = 0
            g.friction[0] = 0.3
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_PLANE,
            size=[0, 0, 0.05],
            contype=0,
            conaffinity=1,
            friction=[1, 0.005, 0.0001],
        )
        for i, name in enumerate(self.names):
            joint = spec.joint(name)
            joint.armature = inertia[i]
            a = spec.add_actuator(
                target=name,
                trntype=mj.mjtTrn.mjTRN_JOINT,
                forcelimited=True,
                forcerange=[-effort[i], effort[i]],
            )
            a.set_to_position(kp[i], kd[i])
        spec.option.timestep = DT / SUBSTEPS
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mj.mjtCone.mjCONE_PYRAMIDAL
        m = self.model = spec.compile()
        # The linearization indexes the feet directly, so reject incompatible URDFs.
        pads = np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
        if not (
            (m.nq, m.nv, m.nu, m.na) == (36, 35, 29, 0)
            and [m.joint(i + 1).name for i in range(29)] == self.names
            and m.geom_type[0] == mj.mjtGeom.mjGEOM_PLANE
            and np.array_equal(pads, [7, 8, 9, 10, 16, 17, 18, 19])
            and np.array_equal(m.geom_bodyid[pads], [7] * 4 + [13] * 4)
            and m.opt.timestep == 0.005
            and SUBSTEPS == 4
        ):
            raise ValueError("Expected G1 SDK joint order and eight foot pads")
