"""Mujoco Backend for Reachy Mini.

This module provides the MujocoBackend class for simulating the Reachy Mini robot using the MuJoCo physics engine.

It includes methods for running the simulation, getting joint positions, and controlling the robot's joints.

"""

import logging
import time
import xml.etree.ElementTree as ET
from importlib.resources import files
from pathlib import Path
from threading import Thread
from typing import Annotated, Any

import mujoco
import mujoco.viewer
import numpy as np
import numpy.typing as npt

import reachy_mini
from reachy_mini.io.protocol import (
    HeadPoseMsg,
    JointPositionsMsg,
    MotorControlMode,
    MujocoBackendStatus,
)
from reachy_mini.media.gstreamer_udp_camera import GStreamerUDPCamera

from ..abstract import Backend
from .utils import (
    get_actuator_names,
    get_joint_addr_from_name,
)

CAMERA_REACHY = "eye_camera"
CAMERA_STUDIO_CLOSE = "studio_close"
CAMERA_SIZES = {CAMERA_REACHY: (1280, 720), CAMERA_STUDIO_CLOSE: (640, 640)}


def _load_mjmodel_from_string(scene_path: Path) -> mujoco.MjModel:
    """Load an MJCF scene and its referenced assets in memory.

    Used as a fallback on Windows when MuJoCo's C file loader cannot open an
    absolute path containing non-ASCII characters.
    """
    assets: dict[str, bytes] = {}
    visited: set[Path] = set()

    def collect(xml_path: Path) -> None:
        resolved = xml_path.resolve()
        if resolved in visited:
            return
        visited.add(resolved)
        xml_dir = resolved.parent
        root = ET.fromstring(resolved.read_text(encoding="utf-8"))
        meshdir = xml_dir
        texturedir = xml_dir
        for compiler in root.findall(".//compiler"):
            if assetdir := compiler.attrib.get("assetdir"):
                meshdir = xml_dir / assetdir
                texturedir = xml_dir / assetdir
            if mesh_attr := compiler.attrib.get("meshdir"):
                meshdir = xml_dir / mesh_attr
            if tex_attr := compiler.attrib.get("texturedir"):
                texturedir = xml_dir / tex_attr
        for include in root.findall(".//include"):
            if rel := include.attrib.get("file"):
                include_path = (xml_dir / rel).resolve()
                assets[rel] = include_path.read_bytes()
                collect(include_path)
        for tag, base_dir in (("mesh", meshdir), ("texture", texturedir)):
            for elem in root.findall(f".//{tag}"):
                if rel := elem.attrib.get("file"):
                    assets[rel] = (base_dir / rel).resolve().read_bytes()

    collect(scene_path)
    return mujoco.MjModel.from_xml_string(
        scene_path.read_text(encoding="utf-8"), assets=assets
    )


def _load_mjmodel(scene_path: Path) -> mujoco.MjModel:
    """Load an MJCF scene, falling back to in-memory assets on non-ASCII paths."""
    try:
        return mujoco.MjModel.from_xml_path(str(scene_path))
    except ValueError:
        if not scene_path.is_file() or str(scene_path).isascii():
            raise
        return _load_mjmodel_from_string(scene_path)


class MujocoBackend(Backend):
    """Simulated Reachy Mini using MuJoCo."""

    def __init__(
        self,
        scene: str = "empty",
        check_collision: bool = False,
        kinematics_engine: str = "AnalyticalKinematics",
        headless: bool = False,
        use_audio: bool = False,
    ) -> None:
        """Initialize the MujocoBackend with a specified scene.

        Args:
            scene (str): The name of the scene to load. Default is "empty".
            check_collision (bool): If True, enable collision checking. Default is False.
            kinematics_engine (str): Kinematics engine to use. Defaults to "AnalyticalKinematics".
            headless (bool): If True, run Mujoco in headless mode (no GUI). Default is False.
            use_audio (bool): If True, use audio. Default is False.

        """
        super().__init__(
            check_collision=check_collision,
            kinematics_engine=kinematics_engine,
            use_audio=use_audio,
        )

        self.headless = headless

        from reachy_mini.reachy_mini import (
            SLEEP_ANTENNAS_JOINT_POSITIONS,
            SLEEP_HEAD_JOINT_POSITIONS,
        )

        # Real robot convention for the order of the antennas joints is [right, left], but in mujoco it's [left, right]
        self._SLEEP_ANTENNAS_JOINT_POSITIONS = [
            SLEEP_ANTENNAS_JOINT_POSITIONS[1],
            SLEEP_ANTENNAS_JOINT_POSITIONS[0],
        ]
        self._SLEEP_HEAD_JOINT_POSITIONS = SLEEP_HEAD_JOINT_POSITIONS

        mjcf_root_path = Path(
            str(files(reachy_mini).joinpath("descriptions/reachy_mini/mjcf"))
        )
        self.model = _load_mjmodel(mjcf_root_path / "scenes" / f"{scene}.xml")
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 0.002  # s, simulation timestep, 500hz
        self.decimation = 10  # -> 50hz control loop
        self.rendering_timestep = 0.04  # s, rendering loop # 25Hz

        self.head_site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            "head",
        )

        self.current_head_pose = np.eye(4)

        self.joint_names = get_actuator_names(self.model)

        self.joint_qpos_addr = [
            get_joint_addr_from_name(self.model, n) for n in self.joint_names
        ]

        # Disable collisions at the beginning for smoother initialization
        self.col_inds = []
        for i, type in enumerate(self.model.geom_contype):
            if type != 0:
                geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
                # monkey-patch: the geoms in the minimal scene are named (duck_geom, table_top_collision ... ).
                # We don't disable the collision for them so that the objects don't fall to the ground at initialization
                if geom_name is None:
                    self.col_inds.append(i)
                    self.model.geom_contype[i] = 0
                    self.model.geom_conaffinity[i] = 0

    def _get_camera_id(self, camera_name: str) -> Any:
        """Get the id of the virtual camera."""
        return mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            camera_name,
        )

    def _get_renderer(self, camera_name: str) -> mujoco.Renderer:
        """Get the renderer for the virtual camera."""
        camera_size = CAMERA_SIZES[camera_name]
        return mujoco.Renderer(self.model, height=camera_size[1], width=camera_size[0])

    def rendering_loop(self, camera_name: str, port: int) -> None:
        """Offline Rendering loop for the Mujoco simulation.

        Capture the image from the virtual camera_name and send it over UDP to the port or over WebSocket to the ws_uri.
        """
        camera_size = CAMERA_SIZES[camera_name]
        frame_sender = GStreamerUDPCamera(
            width=camera_size[0],
            height=camera_size[1],
            log_level=logging.getLevelName(self.logger.level),
        )
        frame_sender.start()
        offscreen_renderer = self._get_renderer(camera_name)
        camera_id = self._get_camera_id(camera_name)

        while not self.should_stop.is_set():
            start_t = time.time()
            offscreen_renderer.update_scene(self.data, camera_id)

            im = offscreen_renderer.render()
            frame_sender.send_frame(im)

            took = time.time() - start_t
            time.sleep(max(0, self.rendering_timestep - took))

    def run(self) -> None:
        """Run the Mujoco simulation with a viewer.

        This method initializes the viewer and enters the main simulation loop.
        It updates the joint positions at a rate and publishes the joint positions.
        """
        step = 1

        if not self.headless:
            viewer = mujoco.viewer.launch_passive(
                self.model, self.data, show_left_ui=False, show_right_ui=False
            )
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.distance = 0.8  # ≃ ||pos - lookat||
                viewer.cam.azimuth = 160  # degrees
                viewer.cam.elevation = -20  # degrees
                viewer.cam.lookat[:] = [0, 0, 0.15]

                # force one render with your new camera
                mujoco.mj_step(self.model, self.data)
                viewer.sync()

                # im = self.get_camera()
                # self.streamer_udp.send_frame(im)

        self.data.qpos[self.joint_qpos_addr] = np.array(
            self._SLEEP_HEAD_JOINT_POSITIONS + self._SLEEP_ANTENNAS_JOINT_POSITIONS
        ).reshape(-1, 1)
        self.data.ctrl[:] = np.array(
            self._SLEEP_HEAD_JOINT_POSITIONS + self._SLEEP_ANTENNAS_JOINT_POSITIONS
        )

        # recompute all kinematics, collisions, etc.
        mujoco.mj_forward(self.model, self.data)

        for i in range(100):
            mujoco.mj_step(self.model, self.data)

        # enable collisions
        for i in self.col_inds:
            self.model.geom_contype[i] = 1
            self.model.geom_conaffinity[i] = 1

        for i in range(100):
            mujoco.mj_step(self.model, self.data)

        # one more frame so the viewer shows your startup pose
        mujoco.mj_step(self.model, self.data)
        if not self.headless:
            viewer.sync()

            rendering_thread = Thread(
                target=self.rendering_loop, args=(CAMERA_REACHY, 5005), daemon=True
            )
            rendering_thread.start()

        # Update the internal states of the IK and FK to the current configuration
        # This is important to avoid jumps when starting the robot (beore wake-up)
        self.head_kinematics.ik(self.get_mj_present_head_pose(), no_iterations=20)
        self.head_kinematics.fk(
            self.get_present_head_joint_positions(), no_iterations=20
        )

        # 3) now enter your normal loop
        while not self.should_stop.is_set():
            start_t = time.time()

            if step % self.decimation == 0:
                # update the current states
                self.current_head_joint_positions = (
                    self.get_present_head_joint_positions()
                )
                self.current_antenna_joint_positions = (
                    self.get_present_antenna_joint_positions()
                )
                # Update the Placo kinematics model to recompute passive joints
                self.update_head_kinematics_model(
                    self.current_head_joint_positions,
                    self.current_antenna_joint_positions,
                )
                self.current_head_pose = self.get_mj_present_head_pose()

                # Update the target head joint positions from IK if necessary
                # - does nothing if the targets did not change
                if self.ik_required:
                    try:
                        self.update_target_head_joints_from_ik(
                            self.target_head_pose, self.target_body_yaw
                        )
                    except ValueError as e:
                        self._log_ik_error(e)

                if self.target_head_joint_positions is not None:
                    self.data.ctrl[:7] = self.target_head_joint_positions
                if self.target_antenna_joint_positions is not None:
                    self.data.ctrl[-2:] = -self.target_antenna_joint_positions

                if (
                    self.joint_positions_publisher is not None
                    and self.pose_publisher is not None
                ):
                    if not self.is_shutting_down:
                        self.joint_positions_publisher.put(
                            JointPositionsMsg(
                                head_joint_positions=self.current_head_joint_positions.tolist(),
                                antennas_joint_positions=self.current_antenna_joint_positions.tolist(),
                            )
                        )
                        self.pose_publisher.put(
                            HeadPoseMsg(
                                head_pose=self.get_present_head_pose().tolist(),
                            )
                        )
                    self.ready.set()

                if not self.headless:
                    viewer.sync()

            mujoco.mj_step(self.model, self.data)

            took = time.time() - start_t
            time.sleep(max(0, self.model.opt.timestep - took))
            # print(f"Step {step}: took {took*1e6:.1f}us")
            step += 1

        if not self.headless:
            viewer.close()
            rendering_thread.join()

    def get_mj_present_head_pose(self) -> Annotated[npt.NDArray[np.float64], (4, 4)]:
        """Get the current head pose from the Mujoco simulation.

        Returns:
            np.ndarray: The current head pose as a 4x4 transformation matrix.

        """
        mj_current_head_pose = np.eye(4)

        mj_current_head_pose[:3, :3] = self.data.site_xmat[self.head_site_id].reshape(
            3, 3
        )
        mj_current_head_pose[:3, 3] = self.data.site_xpos[self.head_site_id]
        mj_current_head_pose[2, 3] -= 0.177
        return mj_current_head_pose

    def get_status(self) -> "MujocoBackendStatus":
        """Get the status of the Mujoco backend.

        Returns:
            dict: An empty dictionary as the Mujoco backend does not have a specific status to report.

        """
        return MujocoBackendStatus(motor_control_mode=self.get_motor_control_mode())

    def get_present_head_joint_positions(
        self,
    ) -> Annotated[npt.NDArray[np.float64], (7,)]:
        """Get the current joint positions of the head."""
        pos: npt.NDArray[np.float64] = self.data.qpos[
            self.joint_qpos_addr[:7]
        ].flatten()
        return pos

    def get_present_antenna_joint_positions(
        self,
    ) -> Annotated[npt.NDArray[np.float64], (2,)]:
        """Get the current joint positions of the antennas."""
        pos: npt.NDArray[np.float64] = self.data.qpos[
            self.joint_qpos_addr[-2:]
        ].flatten()
        return -pos

    def get_motor_control_mode(self) -> MotorControlMode:
        """Get the motor control mode."""
        return MotorControlMode.Enabled

    def set_motor_control_mode(self, mode: MotorControlMode) -> None:
        """Set the motor control mode."""
        pass

    def set_motor_torque_ids(self, ids: list[str], on: bool) -> None:
        """Set the motor torque state for specific motor names."""
        pass
