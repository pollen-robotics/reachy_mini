"""Robot Backend for Reachy Mini.

This module provides the `RobotBackend` class, which interfaces with the Reachy Mini motor controller to control the robot's movements and manage its status.
It handles the control loop, joint positions, torque enabling/disabling, and provides a status report of the robot's backend.
It uses the `ReachyMiniMotorController` to communicate with the robot's motors.
"""

import logging
import struct
import time
from datetime import timedelta
from multiprocessing import Event  # It seems to be more accurate than threading.Event
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
from reachy_mini_motor_controller import ReachyMiniPyControlLoop

from reachy_mini.io.protocol import (
    HeadPoseMsg,
    ImuDataMsg,
    JointPositionsMsg,
    MotorControlMode,
    RobotBackendStatus,
)
from reachy_mini.utils.hardware_config.parser import parse_yaml_config

from ..abstract import Backend


class RobotBackend(Backend):
    """Real robot backend for Reachy Mini."""

    def __init__(
        self,
        serialport: str,
        log_level: str = "INFO",
        check_collision: bool = False,
        kinematics_engine: str = "AnalyticalKinematics",
        hardware_error_check_frequency: float = 1.0,
        use_audio: bool = True,
        wireless_version: bool = False,
        hardware_config_filepath: str | None = None,
    ):
        """Initialize the RobotBackend.

        Args:
            serialport (str): The serial port to which the Reachy Mini is connected.
            log_level (str): The logging level for the backend. Default is "INFO".
            check_collision (bool): If True, enable collision checking. Default is False.
            kinematics_engine (str): Kinematics engine to use. Defaults to "AnalyticalKinematics".
            hardware_error_check_frequency (float): Frequency in seconds to check for hardware errors. Default is 1.0.
            use_audio (bool): If True, use audio. Default is True.
            wireless_version (bool): If True, indicates that the wireless version of Reachy Mini is used. Default is False.
            hardware_config_filepath (str | None): Path to the hardware configuration YAML file. Default is None.

        Tries to connect to the Reachy Mini motor controller and initializes the control loop.

        """
        super().__init__(
            check_collision=check_collision,
            kinematics_engine=kinematics_engine,
            use_audio=use_audio,
            wireless_version=wireless_version,
        )

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        self.control_loop_frequency = 50.0  # Hz
        self.c: ReachyMiniPyControlLoop | None = ReachyMiniPyControlLoop(
            serialport,
            read_position_loop_period=timedelta(
                seconds=1.0 / self.control_loop_frequency
            ),
            allowed_retries=5,
            stats_pub_period=timedelta(seconds=1.0),
        )

        self.name2id = self.c.get_motor_name_id()
        if hardware_config_filepath is not None:
            config = parse_yaml_config(hardware_config_filepath)
            for motor_name, motor_conf in config.motors.items():
                if motor_conf.pid is not None:
                    motor_id = self.name2id[motor_name]
                    p, i, d = motor_conf.pid
                    self.logger.info(
                        f"Setting PID gains for motor '{motor_name}' (ID: {motor_id}): P={p}, I={i}, D={d}"
                    )
                    self.c.async_write_pid_gains(motor_id, p, i, d)

        self.motor_control_mode = self._infer_control_mode()
        self._torque_enabled = self.motor_control_mode != MotorControlMode.Disabled
        # set_motor_torque_ids() drives the controller under the global mode's
        # back, so afterwards `motor_control_mode` describes an intent the
        # hardware no longer matches. This flag records that divergence so the
        # next set_motor_control_mode() does the real work instead of
        # short-circuiting on an equal-looking mode.
        self._partial_torque_override = False
        self.logger.info(f"Motor control mode: {self.motor_control_mode}")
        self.last_alive: float | None = None

        self._status = RobotBackendStatus(
            motor_control_mode=self.motor_control_mode,
            ready=False,
            last_alive=None,
            control_loop_stats={},
        )
        # Motors found off by the last health check, see _update_motors_off().
        self._motors_seen_off: set[str] = set()
        self._stats_record_period = 1.0  # seconds
        self._stats: dict[str, Any] = {
            "timestamps": [],
            "nb_error": 0,
            "record_period": self._stats_record_period,
        }

        self._current_head_operation_mode = -1  # Default to torque control mode
        self._current_antennas_operation_mode = -1  # Default to torque control mode

        if hardware_error_check_frequency <= 0:
            raise ValueError(
                "hardware_error_check_frequency must be positive and non-zero (Hz)."
            )

        self.hardware_error_check_period = (
            1.0 / hardware_error_check_frequency
        )  # seconds

        # Initialize IMU for wireless version
        if wireless_version:
            try:
                from bmi088 import BMI088

                self.bmi088 = BMI088(i2c_bus=4)
                self.logger.info("BMI088 IMU initialized successfully")
            except Exception as e:
                self.logger.warning(f"Failed to initialize IMU: {e}")
                self.bmi088 = None
        else:
            self.bmi088 = None

        # Latest IMU reading as (msg, monotonic ts), refreshed by the control
        # loop and served by `get_imu_data`. Only `_read_imu` (see its
        # docstring) may touch the BMI088.
        self._last_imu: tuple[ImuDataMsg, float] | None = None
        # Temperature drifts slowly: re-read it once a second, not every tick.
        self._imu_temperature: tuple[float, float] | None = None

    # A cached reading older than this is treated as absent: 0.5 s is 25
    # control-loop periods at 50 Hz, so the loop is stalled (e.g. died on a
    # motor error) and the data no longer describes the present.
    IMU_CACHE_FRESH_S = 0.5

    def run(self) -> None:
        """Run the control loop for the robot backend.

        This method continuously updates the motor controller at a specified frequency.
        It reads the joint positions, updates the motor controller, and publishes the joint positions.
        It also handles errors and retries if the motor controller is not responding.
        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        period = 1.0 / self.control_loop_frequency  # Control loop period in seconds

        self.retries = 5
        self.stats_record_t0 = time.time()

        self.last_hardware_error_check_time = time.time()

        next_call_event = Event()

        # Compute the forward kinematics to get the initial head pose
        # IMPORTANT for wake_up
        head_positions, _ = self.get_all_joint_positions()
        # make sure to converge fully (a lot of iterations)
        self.current_head_pose = self.head_kinematics.fk(
            np.array(head_positions),
            no_iterations=20,
        )
        assert self.current_head_pose is not None

        self.head_kinematics.ik(self.current_head_pose, no_iterations=20)

        while not self.should_stop.is_set():
            start_t = time.time()
            self._stats["timestamps"].append(time.time())
            self._update()
            took = time.time() - start_t

            sleep_time = period - took
            if sleep_time < 0:
                self.logger.debug(
                    f"Control loop took too long: {took * 1000:.3f} ms, expected {period * 1000:.3f} ms"
                )
                sleep_time = 0.001

            next_call_event.clear()
            next_call_event.wait(sleep_time)

    def _update(self) -> None:
        assert self.c is not None, "Motor controller not initialized or already closed."

        if self._torque_enabled:
            if self._current_head_operation_mode != 0:  # if position control mode
                if self.target_head_joint_positions is not None:
                    self.c.set_stewart_platform_position(
                        self.target_head_joint_positions[1:].tolist()
                    )
                    self.c.set_body_rotation(self.target_head_joint_positions[0])
            else:  # it's in torque control mode
                if self.gravity_compensation_mode:
                    # This function will set the head_joint_current
                    # to the current necessary to compensate for gravity
                    self.compensate_head_gravity()
                if self.target_head_joint_current is not None:
                    self.c.set_stewart_platform_goal_current(
                        np.round(self.target_head_joint_current[1:], 0)
                        .astype(int)
                        .tolist()
                    )

            if self._current_antennas_operation_mode != 0:  # if position control mode
                if self.target_antenna_joint_positions is not None:
                    self.c.set_antennas_positions(
                        self.target_antenna_joint_positions.tolist()
                    )

        if (
            self.joint_positions_publisher is not None
            and self.pose_publisher is not None
        ):
            try:
                head_positions, antenna_positions, read_time = (
                    self._read_joint_positions()
                )

                # Update the head kinematics model with the current head positions
                self.update_head_kinematics_model(
                    np.array(head_positions),
                    np.array(antenna_positions),
                )
                self._present_head_pose_time = read_time

                self.step_head_tracking()

                # Update the target head joint positions from IK if necessary
                # - does nothing if the targets did not change
                if self.ik_required:
                    try:
                        self.update_target_head_joints_from_ik(
                            self.target_head_pose, self.target_body_yaw
                        )
                    except ValueError as e:
                        self._log_ik_error(e)

                if not self.is_shutting_down:
                    self.joint_positions_publisher.put(
                        JointPositionsMsg(
                            head_joint_positions=head_positions,
                            antennas_joint_positions=antenna_positions,
                        )
                    )
                    self.pose_publisher.put(
                        HeadPoseMsg(
                            head_pose=self.get_present_head_pose().tolist(),
                        )
                    )

                    # Note: this block inherits the joint/pose publisher
                    # guards above, so the IMU cache is only refreshed once
                    # `WSServer.start()` has wired the publishers (it sets
                    # all four together).
                    if self.bmi088 is not None:
                        imu_msg = self._read_imu()
                        if imu_msg is not None:
                            self._last_imu = (imu_msg, time.monotonic())
                            if self.imu_publisher is not None:
                                self.imu_publisher.put(imu_msg)

                self.last_alive = time.time()

                self.ready.set()  # Mark the backend as ready
            except RuntimeError as e:
                self._stats["nb_error"] += 1

                assert self.last_alive is not None

                if self.last_alive + 1 < time.time():
                    self.error = (
                        "No response from the robot's motor for the last second."
                    )

                    self.logger.error(
                        "No response from the robot for the last second, stopping."
                    )
                    raise e

            if time.time() - self.stats_record_t0 > self._stats_record_period:
                dt = np.diff(self._stats["timestamps"])
                if len(dt) > 1:
                    self._status.control_loop_stats["mean_control_loop_frequency"] = (
                        float(np.mean(1.0 / dt))
                    )
                    self._status.control_loop_stats["max_control_loop_interval"] = (
                        float(np.max(dt))
                    )
                    self._status.control_loop_stats["nb_error"] = self._stats[
                        "nb_error"
                    ]
                    self._status.control_loop_stats["motor_controller"] = str(
                        self.c.get_stats()
                    )

                self._stats["timestamps"].clear()
                self._stats["nb_error"] = 0
                self.stats_record_t0 = time.time()

            if (
                time.time() - self.last_hardware_error_check_time
                > self.hardware_error_check_period
            ):
                self._check_motor_health()
                self.last_hardware_error_check_time = time.time()

    def close(self) -> None:
        """Close the motor controller connection and release resources."""
        if self.c is not None:
            self.c.close()
        self.c = None
        super().close()

    def get_status(self) -> "RobotBackendStatus":
        """Get the current status of the robot backend."""
        self._status.ready = self.ready.is_set() and not self.should_stop.is_set()
        self._status.last_alive = self.last_alive
        self._status.error = self.error
        self._status.motor_control_mode = self.motor_control_mode
        return self._status

    def enable_motors(self) -> None:
        """Enable motor torque; pin all targets to present pose first to avoid a snap."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        motor_pos = self.c.get_last_position()
        present_head_joints = np.array([motor_pos.body_yaw] + motor_pos.stewart)
        present_antennas = np.array(motor_pos.antennas)

        # Setter clears ik_required so the next IK tick can't overwrite the pin.
        self.set_target_head_joint_positions(present_head_joints)
        self.set_target_antenna_joint_positions(present_antennas)
        # Keep Cartesian target consistent (current_head_pose is FK'd each tick)
        # so a later body_yaw-only setTarget can't re-arm IK against a stale pose.
        if self.current_head_pose is not None:
            self.target_head_pose = self.current_head_pose
        self.target_body_yaw = float(motor_pos.body_yaw)

        if self._current_head_operation_mode != 0:
            self.c.set_stewart_platform_position(present_head_joints[1:].tolist())
            self.c.set_body_rotation(present_head_joints[0])
        if self._current_antennas_operation_mode != 0:
            self.c.set_antennas_positions(present_antennas.tolist())

        self.c.enable_torque()
        self._torque_enabled = True

    def disable_motors(self) -> None:
        """Disable the motors by turning the torque off."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        self.c.disable_torque()
        self._torque_enabled = False

    def set_head_operation_mode(self, mode: int) -> None:
        """Change the operation mode of the head motors.

        Args:
            mode (int): The operation mode for the head motors.

        The operation modes can be:
            0: torque control
            3: position control
            5: current-based position control.

        Important:
            In torque control mode only the Stewart platform is current-controlled;
            the body rotation motor is disabled.

        Args:
            mode (int): The operation mode for the head motors.
                        This could be a specific mode like position control, velocity control, or torque control.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        assert mode in [0, 3, 5], (
            "Invalid operation mode. Must be one of [0 (torque), 3 (position), 5 (current-limiting position)]."
            f" Got {mode} instead"
        )

        # if motors are enabled, disable them before changing the mode
        if self._torque_enabled:
            self.c.enable_stewart_platform(False)
        # set the new operation mode
        self.c.set_stewart_platform_operating_mode(mode)

        if mode != 0:
            # if the mode is not torque control, we need to set the head joint positions
            # to the current positions to avoid sudden movements
            motor_pos = self.c.get_last_position()
            self.target_head_joint_positions = np.array(
                [motor_pos.body_yaw] + motor_pos.stewart
            )

            self.c.set_stewart_platform_position(
                self.target_head_joint_positions[1:].tolist()
            )
            self.c.set_body_rotation(self.target_head_joint_positions[0])
            self.c.enable_body_rotation(True)
            self.c.set_body_rotation_operating_mode(0)
        else:
            self.c.enable_body_rotation(False)

        if self._torque_enabled:
            self.c.enable_stewart_platform(True)

        self._current_head_operation_mode = mode

    def set_antennas_operation_mode(self, mode: int) -> None:
        """Change the operation mode of the antennas motors.

        Args:
            mode (int): The operation mode for the antennas motors (0: torque control, 3: position control, 5: current-based position control).

        Important:
            In torque control mode the antennas are disabled, not current-controlled.

        Args:
            mode (int): The operation mode for the antennas motors.
                        This could be a specific mode like position control, velocity control, or torque control.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        assert mode in [
            0,
            3,
            5,
        ], (
            "Invalid operation mode. Must be one of [0 (torque), 3 (position), 5 (current-limiting position)]."
        )

        if self._current_antennas_operation_mode != mode:
            if mode != 0:
                # if the mode is not torque control, we need to set the head joint positions
                # to the current positions to avoid sudden movements
                self.target_antenna_joint_positions = np.array(
                    self.c.get_last_position().antennas
                )
                self.c.set_antennas_positions(
                    self.target_antenna_joint_positions.tolist()
                )
                self.c.enable_antennas(True)
            else:
                self.c.enable_antennas(False)

            self._current_antennas_operation_mode = mode

    def get_all_joint_positions(self) -> tuple[list[float], list[float]]:
        """Get the current joint positions of the robot.

        Returns:
            tuple: A tuple containing two lists - the first list is for the head joint positions,
                    and the second list is for the antenna joint positions.

        """
        head, antennas, _ = self._read_joint_positions()
        return head, antennas

    # The motor read loop runs at the control-loop rate, so a reading handed
    # over by get_last_position() is normally less than two periods old. An
    # older or future stamp means it cannot be trusted as a read time.
    _MAX_POSITION_READ_AGE_S = 0.1

    def _read_joint_positions(
        self,
    ) -> tuple[list[float], list[float], float | None]:
        """Return head and antenna joint positions and when they were read.

        The read time is in ``time.monotonic()`` seconds, converted from the
        motor controller's wall-clock stamp, or None if the stamp is missing
        or implausible.
        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        positions = self.c.get_last_position()
        read_time = self._position_read_monotonic(
            getattr(positions, "timestamp", None), time.time(), time.monotonic()
        )
        head = [positions.body_yaw] + list(positions.stewart)
        return head, list(positions.antennas), read_time

    @classmethod
    def _position_read_monotonic(
        cls, stamp: float | None, wall_now: float, monotonic_now: float
    ) -> float | None:
        """Convert a wall-clock read stamp to monotonic time, if plausible."""
        if stamp is None:
            return None
        age = wall_now - float(stamp)
        if not 0.0 <= age <= cls._MAX_POSITION_READ_AGE_S:
            return None
        return monotonic_now - age

    def get_present_head_joint_positions(
        self,
    ) -> Annotated[npt.NDArray[np.float64], (7,)]:
        """Get the current joint positions of the head.

        Returns:
            list: A list of joint positions for the head, including the body rotation.

        """
        return np.array(self.get_all_joint_positions()[0])

    def get_present_antenna_joint_positions(
        self,
    ) -> Annotated[npt.NDArray[np.float64], (2,)]:
        """Get the current joint positions of the antennas.

        Returns:
            list: A list of joint positions for the antennas.

        """
        return np.array(self.get_all_joint_positions()[1])

    def get_imu_data(self) -> ImuDataMsg | None:
        """Return the latest IMU reading cached by the control loop.

        Returns:
            An ImuDataMsg, or None if the IMU is missing or the cache is
            older than ``IMU_CACHE_FRESH_S``.

        """
        cached = self._last_imu
        if cached is None:
            return None
        msg, ts = cached
        if time.monotonic() - ts > self.IMU_CACHE_FRESH_S:
            return None
        return msg

    def _read_imu(self) -> ImuDataMsg | None:
        """Read the BMI088 directly. Control-loop only.

        The loop must stay the sensor's only reader: `get_quat(dt)`
        integrates the orientation filter with a fixed loop period, so an
        on-demand read would both race the i2c conversation and inject a
        spurious integration step. Everyone else reads the `_last_imu`
        cache through `get_imu_data`.

        Returns:
            An ImuDataMsg, or None if IMU is not available.

        """
        if self.bmi088 is None:
            return None

        try:
            # Read accelerometer (returns tuple of x, y, z in m/s^2)
            accel_x, accel_y, accel_z = self.bmi088.read_accelerometer(m_per_s2=True)

            # Read gyroscope (returns tuple of x, y, z in rad/s)
            gyro_x, gyro_y, gyro_z = self.bmi088.read_gyroscope(deg_per_s=False)

            # Get quaternion orientation (dt = control loop period).
            # Reuse the readings above: the filter normalizes accel, gyro is rad/s.
            dt = 1.0 / self.control_loop_frequency  # 0.02 seconds at 50Hz
            quat = self.bmi088.get_quat(
                dt, acc=(accel_x, accel_y, accel_z), gyr=(gyro_x, gyro_y, gyro_z)
            )

            # Read temperature in Celsius, at most once a second
            now = time.monotonic()
            if self._imu_temperature is None or now - self._imu_temperature[1] >= 1.0:
                self._imu_temperature = (self.bmi088.read_temperature(), now)
            temperature = self._imu_temperature[0]

            # Convert all numpy types to native Python floats for JSON serialization
            return ImuDataMsg(
                accelerometer=[float(accel_x), float(accel_y), float(accel_z)],
                gyroscope=[float(gyro_x), float(gyro_y), float(gyro_z)],
                quaternion=[float(q) for q in quat],
                temperature=float(temperature),
            )
        except Exception as e:
            self.logger.error(f"Error reading IMU data: {e}")
            return None

    def compensate_head_gravity(self) -> None:
        """Calculate the currents necessary to compensate for gravity."""
        assert self.kinematics_engine == "Placo", (
            "Gravity compensation is only supported with the Placo kinematics engine."
        )

        # Even though in their docs dynamixes says that 1 count is 1 mA, in practice I've found it to be 3mA.
        # I am not sure why this happens
        # Another explanation is that our model is bad and the current is overestimated 3x (but I have not had these issues with other robots)
        # So I am using a magic number to compensate for this.
        # for currents under 30mA the constant is around 1
        from_Nm_to_mA = 1.47 / 0.52 * 1000
        # Conversion factor from Nm to mA for the Stewart platform motors
        # The torque constant is not linear, so we need to use a correction factor
        # This is a magic number that should be determined experimentally
        # For currents under 30mA, the constant is around 4.0
        # Then it drops to 1.0 for currents above 1.5A
        correction_factor = 4.0
        # Get the current head joint positions
        head_joints = self.get_present_head_joint_positions()
        gravity_torque = self.head_kinematics.compute_gravity_torque(  # type: ignore [union-attr]
            np.array(head_joints)
        )
        # Convert the torque from Nm to mA
        current = gravity_torque * from_Nm_to_mA / correction_factor
        # Set the head joint current
        self.set_target_head_joint_current(current)

    def get_motor_control_mode(self) -> MotorControlMode:
        """Get the motor control mode."""
        return self.motor_control_mode

    def set_motor_control_mode(self, mode: MotorControlMode) -> None:
        """Set the motor control mode."""
        # Check if the mode is already set. A pending per-motor override means
        # the stored mode no longer describes the hardware, so re-apply it even
        # when it looks unchanged - that re-torques the motors an app detorqued
        # individually.
        if mode == self.motor_control_mode and not self._partial_torque_override:
            return
        # Reject before touching state, so a pending override survives.
        if (
            mode == MotorControlMode.GravityCompensation
            and self.kinematics_engine != "Placo"
        ):
            raise ValueError(
                "Gravity compensation requires the Placo kinematics engine."
            )
        self._partial_torque_override = False

        if mode == MotorControlMode.Enabled:
            if self.motor_control_mode == MotorControlMode.GravityCompensation:
                # First, make sure we switch to position control
                self.disable_motors()
                self.set_head_operation_mode(3)
                self.set_antennas_operation_mode(3)

            self.gravity_compensation_mode = False
            self.enable_motors()

        elif mode == MotorControlMode.Disabled:
            self.gravity_compensation_mode = False
            self.disable_motors()

        elif mode == MotorControlMode.GravityCompensation:
            self.disable_motors()
            self.set_head_operation_mode(0)
            self.set_antennas_operation_mode(0)
            self.gravity_compensation_mode = True
            self.enable_motors()

        self.motor_control_mode = mode

    def set_motor_torque_ids(self, ids: list[str], on: bool) -> None:
        """Set the torque state for specific motor names.

        Args:
            ids (list[int]): List of motor IDs to set the torque state for.
            on (bool): True to enable torque, False to disable.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        assert ids is not None and len(ids) > 0, "IDs list cannot be empty or None."

        ids_int = [self.name2id[name] for name in ids]

        if on:
            self.c.enable_torque_on_ids(ids_int)
        else:
            self.c.disable_torque_on_ids(ids_int)

        # Either direction leaves a subset in a state the global mode doesn't
        # know about, so both must force the next mode set to re-apply.
        self._partial_torque_override = True

    def _infer_control_mode(self) -> MotorControlMode:
        assert self.c is not None, "Motor controller not initialized or already closed."

        torque = self.c.is_torque_enabled()

        if not torque:
            return MotorControlMode.Disabled

        mode = self.c.get_stewart_platform_operating_mode()
        if mode == 3:
            return MotorControlMode.Enabled
        elif mode == 1:
            return MotorControlMode.GravityCompensation
        else:
            raise ValueError(f"Unknown motor control mode: {mode}")

    def _check_motor_health(self) -> None:
        """Log what is wrong with the motors and put it in the status."""
        hardware_errors, torque_off = self._read_motor_health()
        for motor_name, errors in hardware_errors.items():
            self.logger.error(f"Motor '{motor_name}' hardware errors: {errors}")
        self._status.hardware_errors = hardware_errors
        self._update_motors_off(torque_off)

    def _update_motors_off(self, torque_off: set[str]) -> None:
        """Report the motors that are off although they should all be on.

        A motor turns its own torque off to protect itself, and a torque command
        can get lost on the bus: neither changes ``motor_control_mode``.
        """
        # Some motors are off on purpose in the other modes, or when an app
        # switches them one by one.
        if (
            self.motor_control_mode != MotorControlMode.Enabled
            or not self._torque_enabled
            or self._partial_torque_override
        ):
            torque_off = set()
        # Two checks in a row: the mode may be changing during one of them.
        motors_off = sorted(torque_off & self._motors_seen_off)
        self._motors_seen_off = torque_off

        if motors_off != self._status.motors_off:
            if motors_off:
                self.logger.error(
                    f"Motors are enabled but these have no torque: {motors_off}"
                )
            else:
                self.logger.info("No motor is unexpectedly off anymore.")
            self._status.motors_off = motors_off

    def _read_motor_health(self) -> tuple[dict[str, list[str]], set[str]]:
        """Read the motors' hardware errors, and which ones have no torque.

        A motor that does not answer is in neither.
        """
        if self.c is None:
            return {}, set()

        def decode_hardware_error_byte(err_byte: int) -> list[str]:
            # https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#hardware-error-status
            bits_to_error = {
                0: "Input Voltage Error",
                2: "Overheating Error",
                4: "Electrical Shock Error",
                5: "Overload Error",
            }
            err_bits = [i for i in range(8) if (err_byte & (1 << i)) != 0]
            return [bits_to_error[b] for b in err_bits if b in bits_to_error]

        def voltage_ok(
            id: int,
            allowed_max_voltage: float = 7.8,
        ) -> bool:
            assert self.c is not None, (
                "Motor controller not initialized or already closed."
            )
            # https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#present-input-voltage
            resp_bytes = self.c.async_read_raw_bytes(id, 144, 2)
            resp = struct.unpack("h", bytes(resp_bytes))[0]
            voltage: float = resp / 10.0  # in Volts

            return voltage <= allowed_max_voltage

        errors = {}
        torque_off = set()
        for name, id in self.c.get_motor_name_id().items():
            try:
                # From torque enable (64) to hardware error status (70), in one read.
                # https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#control-table-of-ram-area
                registers = self.c.async_read_raw_bytes(id, 64, 7)
                assert len(registers) == 7
                if registers[0] == 0:
                    torque_off.add(name)
                err = decode_hardware_error_byte(registers[6])
                if err:
                    if "Input Voltage Error" in err:
                        if voltage_ok(id):
                            err.remove("Input Voltage Error")

                    # To avoid logging empty errors like "Motor 1: []"
                    if len(err) > 0:
                        errors[name] = err
            except (RuntimeError, AssertionError) as e:
                self.logger.warning(
                    f"Failed to read hardware errors for motor '{name}' (id={id}): {e}"
                )

        return errors, torque_off

    def write_raw_packet(self, packet: bytes) -> bytes:
        """Write a raw packet to the motor controller and return the response.

        Args:
            packet (bytes): The raw packet to send to the motor controller.

        Returns:
            bytes: The raw response packet from the motor controller.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        result: bytes = bytes(self.c.write_raw_packet(packet))
        return result
