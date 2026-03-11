"""ROS2 bridge interface wrapping UnitreeInterface for holosoma<->far_pi communication.

Publishes robot state (HolosomaState) and subscribes to upper-body commands
(UpperBodyCommand) over ROS2/FastDDS topics, enabling the far_pi manipulation
stack to coordinate with holosoma's locomotion policy.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from holosoma_inference.config.config_types import RobotConfig
from holosoma_inference.sdk.base.base_interface import BaseInterface
from holosoma_inference.sdk.unitree.unitree_interface import UnitreeInterface


def _create_ros2_interface(robot_config, domain_id=0, interface_str=None, use_joystick=True):
    """Factory function for SDK entry point registration."""
    return ROS2Interface(robot_config, domain_id, interface_str, use_joystick)


class ROS2Interface(BaseInterface):
    """ROS2 bridge interface that wraps UnitreeInterface.

    Adds ROS2 pub/sub on top of normal Unitree robot communication:
    - Publishes HolosomaState on /holosoma/state at each get_low_state() call
    - Subscribes to UpperBodyCommand on /holosoma/upper_body_cmd
    - Merges received upper-body commands into send_low_command()
    """

    def __init__(
        self,
        robot_config: RobotConfig,
        domain_id: int = 0,
        interface_str: Optional[str] = None,
        use_joystick: bool = True,
    ):
        super().__init__(robot_config, domain_id, interface_str, use_joystick)

        # Wrap the real Unitree interface via composition
        self._unitree = UnitreeInterface(robot_config, domain_id, interface_str, use_joystick)

        # Latest upper-body command from far_pi (guarded by lock)
        self._upper_body_lock = threading.Lock()
        self._upper_body_cmd: Optional[dict] = None

        # ROS2 node and pub/sub (initialized lazily)
        self._node = None
        self._state_pub = None
        self._cmd_sub = None
        self._executor = None
        self._spin_thread = None

        self._init_ros2(domain_id)

    def _init_ros2(self, domain_id: int):
        """Initialize ROS2 node, publisher, and subscriber in a daemon thread."""
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        except ImportError as e:
            raise ImportError(
                "rclpy not found. Install ROS2 or source the ROS2 setup script."
            ) from e

        # Initialize rclpy if not already done (safe to call multiple times)
        if not rclpy.ok():
            rclpy.init(domain_id=domain_id)

        self._node = rclpy.create_node(
            "holosoma_bridge",
            namespace="holosoma",
        )

        # Best-effort, keep-last-1 for low-latency real-time state
        rt_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Use Float64MultiArray as wire format until gmp_interfaces is available.
        # Layout: HolosomaState fields packed into a single flat array.
        # Once gmp_interfaces is built, swap to gmp_interfaces.msg.HolosomaState.
        try:
            from gmp_interfaces.msg import HolosomaState, UpperBodyCommand
            self._use_native_msgs = True
        except ImportError:
            from std_msgs.msg import Float64MultiArray
            HolosomaState = Float64MultiArray
            UpperBodyCommand = Float64MultiArray
            self._use_native_msgs = False
            self._node.get_logger().warn(
                "gmp_interfaces not found, using Float64MultiArray fallback"
            )

        self._HolosomaState = HolosomaState
        self._UpperBodyCommand = UpperBodyCommand

        self._state_pub = self._node.create_publisher(
            HolosomaState, "state", rt_qos
        )
        self._cmd_sub = self._node.create_subscription(
            UpperBodyCommand, "upper_body_cmd", self._on_upper_body_cmd, rt_qos
        )

        # Spin in a daemon thread so it doesn't block the policy loop
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(
            target=self._executor.spin, daemon=True
        )
        self._spin_thread.start()

    def _on_upper_body_cmd(self, msg):
        """Callback for incoming upper-body commands from far_pi."""
        with self._upper_body_lock:
            if self._use_native_msgs:
                self._upper_body_cmd = {
                    "positions": np.array(msg.target_joint_positions),
                    "velocities": np.array(msg.target_joint_velocities),
                    "torques": np.array(msg.feedforward_torques),
                    "mode": msg.command_mode,
                }
            else:
                # Float64MultiArray fallback: first value is mode, rest is
                # [positions..., velocities..., torques...]
                data = np.array(msg.data)
                n = self.robot_config.num_upper_body_joints
                self._upper_body_cmd = {
                    "positions": data[1 : 1 + n],
                    "velocities": data[1 + n : 1 + 2 * n],
                    "torques": data[1 + 2 * n : 1 + 3 * n],
                    "mode": int(data[0]),
                }

    def _publish_state(self, low_state: np.ndarray):
        """Publish robot state to ROS2."""
        if self._state_pub is None:
            return

        state_flat = low_state.flatten()
        # low_state layout: [base_pos(3), quat(4), joint_pos(N), lin_vel(3), ang_vel(3), joint_vel(N)]
        n = self.robot_config.num_joints

        if self._use_native_msgs:
            msg = self._HolosomaState()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.base_position = state_flat[0:3].tolist()
            msg.base_quaternion = state_flat[3:7].tolist()
            msg.joint_positions = state_flat[7 : 7 + n].tolist()
            msg.linear_velocity = state_flat[7 + n : 10 + n].tolist()
            msg.angular_velocity = state_flat[10 + n : 13 + n].tolist()
            msg.joint_velocities = state_flat[13 + n : 13 + 2 * n].tolist()
            msg.imu_quaternion = state_flat[3:7].tolist()  # same as base quat for now
            msg.imu_angular_velocity = state_flat[10 + n : 13 + n].tolist()
            msg.num_joints = n
            msg.num_upper_body_joints = self.robot_config.num_upper_body_joints
        else:
            from std_msgs.msg import Float64MultiArray
            msg = Float64MultiArray()
            msg.data = state_flat.tolist()

        self._state_pub.publish(msg)

    def get_low_state(self) -> np.ndarray:
        """Get robot state and publish it over ROS2."""
        state = self._unitree.get_low_state()
        self._publish_state(state)
        return state

    def send_low_command(
        self,
        cmd_q: np.ndarray,
        cmd_dq: np.ndarray,
        cmd_tau: np.ndarray,
        dof_pos_latest: np.ndarray = None,
        kp_override: np.ndarray = None,
        kd_override: np.ndarray = None,
    ):
        """Send command to robot, merging any upper-body commands from far_pi."""
        # Check for pending upper-body commands
        with self._upper_body_lock:
            upper_cmd = self._upper_body_cmd
            self._upper_body_cmd = None  # consume it

        if upper_cmd is not None:
            n_upper = self.robot_config.num_upper_body_joints
            upper_start = self.robot_config.num_joints - n_upper
            positions = upper_cmd["positions"]
            velocities = upper_cmd["velocities"]
            torques = upper_cmd["torques"]

            # Only overwrite joints that have non-NaN values
            for i in range(min(n_upper, len(positions))):
                j = upper_start + i
                if not np.isnan(positions[i]):
                    cmd_q[j] = positions[i]
                if not np.isnan(velocities[i]):
                    cmd_dq[j] = velocities[i]
                if not np.isnan(torques[i]):
                    cmd_tau[j] = torques[i]

        self._unitree.send_low_command(
            cmd_q, cmd_dq, cmd_tau, dof_pos_latest, kp_override, kd_override
        )

    def update_config(self, robot_config: RobotConfig):
        """Propagate config update to wrapped interface."""
        super().update_config(robot_config)
        self._unitree.update_config(robot_config)

    def get_joystick_msg(self):
        """Delegate to wrapped UnitreeInterface."""
        return self._unitree.get_joystick_msg()

    def get_joystick_key(self, wc_msg=None):
        """Delegate to wrapped UnitreeInterface."""
        return self._unitree.get_joystick_key(wc_msg)

    @property
    def kp_level(self):
        return self._unitree.kp_level

    @kp_level.setter
    def kp_level(self, value):
        self._unitree.kp_level = value

    @property
    def kd_level(self):
        return self._unitree.kd_level

    @kd_level.setter
    def kd_level(self, value):
        self._unitree.kd_level = value

    def __del__(self):
        """Clean up ROS2 resources."""
        if self._executor is not None:
            self._executor.shutdown()
        if self._node is not None:
            self._node.destroy_node()
