"""Reverse-speed clamp relay (2026-11-14), for slow-simulation runs (VIO cameras: Gazebo ~0.2x real time).

nav_supervisor.py applies the same clamp, but its 0.6 s command watchdog runs on wall-clock time, so at 0.2x real
time it zeroes the 5 Hz (sim time) policy commands between messages. This relay has no timer: every command from
--in is republished at once on --out with linear.x clamped to >= -max_reverse (policy D was trained with 0.3 m/s).

    python3 reverse_clamp_relay.py [--in /policy_cmd] [--out /path_manager/path_manager_ros/nav_vel] [--max_reverse 0.3]
"""
import argparse

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class Relay(Node):
    def __init__(self, a):
        super().__init__("reverse_clamp_relay")
        self.a = a
        self.pub = self.create_publisher(Twist, a.out, 10)
        self.create_subscription(Twist, a.inp, self.on_cmd, 10)
        self.n = self.clamped = 0
        self.get_logger().info(f"{a.inp} -> {a.out}, reverse clamped to {a.max_reverse} m/s")

    def on_cmd(self, m):
        out = Twist()
        out.linear.x = max(m.linear.x, -self.a.max_reverse)
        out.angular.z = m.angular.z
        self.n += 1
        self.clamped += out.linear.x != m.linear.x
        self.pub.publish(out)
        if self.n % 200 == 0:
            self.get_logger().info(f"{self.n} commands, {self.clamped} reverse-clamped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/policy_cmd")
    ap.add_argument("--out", default="/path_manager/path_manager_ros/nav_vel")
    ap.add_argument("--max_reverse", type=float, default=0.3)
    a = ap.parse_args()
    rclpy.init()
    n = Relay(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.pub.publish(Twist())
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
