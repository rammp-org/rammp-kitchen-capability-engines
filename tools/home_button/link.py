"""Between the buttons' windows (button.py, on the host) and the orchestrator (ROS).

A tap asks the orchestrator to run one of go_home's actions; Stop asks it to cancel what it is
running. It never commands the arm or the gripper itself.
"""

import os
import re
import socket
import sys
import threading
import time

import rclpy
from link_state import button_states
from rammp_arm_interfaces.msg import GripperState
from rammp_orchestrator_interfaces.action import ExecuteAction
from rammp_orchestrator_interfaces.srv import Control
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

ENGINE_STATUS = re.compile(r"^/[^/]+/status$")


class Link(Node):
    def __init__(self):
        super().__init__("home_button")
        self._heard, self._subs, self._grip = {}, {}, None
        self.create_subscription(
            GripperState, "/gripper_state", self._on_grip, qos_profile_sensor_data
        )
        self._execute = ActionClient(self, ExecuteAction, "/rammp_orchestrator/execute_action")
        self._control = self.create_client(Control, "/rammp_orchestrator/control")
        self.create_timer(2.0, self._find_engines)

    def _on_grip(self, m):
        if m.present:
            self._grip = (m.position, time.monotonic())

    def _find_engines(self):
        for topic, types in self.get_topic_names_and_types():
            if topic in self._subs or not ENGINE_STATUS.match(topic):
                continue
            if types == ["std_msgs/msg/String"]:
                self._subs[topic] = self.create_subscription(
                    String,
                    topic,
                    lambda m, t=topic: self._heard.update({t: (m.data, time.monotonic())}),
                    10,
                )

    def states(self):
        return button_states(dict(self._heard), self._grip, time.monotonic())

    def command(self, cmd):
        # Judged again here: the window's picture may be a moment old. Stop cancels only go_home.
        home, grip = self.states()
        self.get_logger().info(f"{cmd} (home {home}, gripper {grip})")
        if cmd == "go" and home == "ready":
            self._run("home")
        elif cmd in ("open", "close") and cmd == grip:
            self._run(f"{cmd}_gripper")
        elif cmd == "stop" and home == "moving":
            self._control.call_async(Control.Request(command=Control.Request.CANCEL))

    def _run(self, action_id):
        self._execute.send_goal_async(
            ExecuteAction.Goal(engine_id="go_home", action_id=action_id, params_json="{}")
        ).add_done_callback(self._sent)

    def _sent(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error("the orchestrator refused the goal")
            return
        handle.get_result_async().add_done_callback(
            lambda f: self.get_logger().info(f"ended: {f.result().result.result}")
        )


def serve(link, path):
    if os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    os.chmod(path, 0o660)
    server.listen(1)
    while rclpy.ok():
        conn, _ = server.accept()
        conn.settimeout(0.2)
        buffer = b""
        try:
            while True:
                conn.sendall(" ".join(link.states()).encode() + b"\n")
                try:
                    data = conn.recv(256)
                except TimeoutError:
                    continue
                if not data:
                    break
                buffer += data
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    link.command(line.decode())
        except OSError:
            pass
        conn.close()
        link.command("stop")  # the window went: so did its Stop


if __name__ == "__main__":
    rclpy.init()
    node = Link()
    threading.Thread(target=serve, args=(node, sys.argv[1]), daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
