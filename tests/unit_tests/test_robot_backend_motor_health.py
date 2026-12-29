"""The robot backend reports what is wrong with its motors."""

import logging
import struct

import pytest

from reachy_mini.daemon.backend.robot.backend import RobotBackend
from reachy_mini.io.protocol import MotorControlMode, RobotBackendStatus

TORQUE_ENABLE = 64
HARDWARE_ERROR = 70
PRESENT_VOLTAGE = 144
OVERLOAD = 1 << 5
INPUT_VOLTAGE = 1 << 0


class FakeController:
    """Two motors with their own registers, as the motor bus shows them."""

    def __init__(self) -> None:
        self.ids = {"stewart_1": 11, "left_antenna": 18}
        self.registers = {id: bytearray(200) for id in self.ids.values()}
        for registers in self.registers.values():
            registers[TORQUE_ENABLE] = 1
            registers[PRESENT_VOLTAGE : PRESENT_VOLTAGE + 2] = struct.pack("h", 70)
        self.silent: set[int] = set()

    def get_motor_name_id(self) -> dict[str, int]:
        return self.ids

    def async_read_raw_bytes(self, id: int, addr: int, length: int) -> list[int]:
        if id in self.silent:
            raise RuntimeError("Motor communication error")
        return list(self.registers[id][addr : addr + length])


@pytest.fixture
def backend() -> RobotBackend:
    b = object.__new__(RobotBackend)
    b.c = FakeController()  # type: ignore[assignment]
    b.logger = logging.getLogger("test_motor_health")
    b.motor_control_mode = MotorControlMode.Enabled
    b._status = RobotBackendStatus(
        ready=True,
        motor_control_mode=MotorControlMode.Enabled,
        last_alive=None,
        control_loop_stats={},
    )
    return b


def test_status_shows_a_motor_error_until_it_clears(backend: RobotBackend) -> None:
    backend.c.registers[11][HARDWARE_ERROR] = OVERLOAD
    backend._check_motor_health()
    assert backend._status.hardware_errors == {"stewart_1": ["Overload Error"]}

    backend.c.registers[11][HARDWARE_ERROR] = 0
    backend._check_motor_health()
    assert backend._status.hardware_errors == {}


def test_status_leaves_out_the_expected_voltage_error(backend: RobotBackend) -> None:
    """The robot runs above the motors' rated voltage on purpose."""
    backend.c.registers[11][HARDWARE_ERROR] = INPUT_VOLTAGE
    backend._check_motor_health()
    assert backend._status.hardware_errors == {}
