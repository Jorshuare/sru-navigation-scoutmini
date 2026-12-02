"""Raw-rate recorder (2026-11-03) for the wheel yaw-rate noise sweep (yaw_noise_sweep.py).

Writes four CSVs into --out, all stamped with the message header time (sim time in Gazebo):
  wheel.csv  t, x, y, yaw, vx, wz        (/odom, DiffDrive wheel odometry: pose and twist)
  imu.csv    t, gx, gy, gz               (/imu angular velocity)
  truth.csv  t, x, y, yaw, vx, wz        (/ground_truth_odom)
  goals.csv  t, x, y                     (/goal_pose; t = latest ground-truth stamp when it arrived)
Only listens; publishes nothing, so it cannot change a run.

    python3 odom_rate_recorder.py --out DIR
"""
import argparse
import math
import os

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Recorder(Node):
    def __init__(self, out):
        super().__init__("odom_rate_recorder")
        os.makedirs(out, exist_ok=True)
        self.f = {}
        for k, h in [("wheel", "t,x,y,yaw,vx,wz"), ("imu", "t,gx,gy,gz"), ("truth", "t,x,y,yaw,vx,wz"), ("goals", "t,x,y")]:
            self.f[k] = open(os.path.join(out, k + ".csv"), "w")
            self.f[k].write(h + "\n")
        self.t_truth = 0.0
        self.n = {"wheel": 0, "imu": 0, "truth": 0, "goals": 0}
        self.create_subscription(Odometry, "/odom", lambda m: self.odo("wheel", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/ground_truth_odom", lambda m: self.odo("truth", m), qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal, 10)
        self.create_timer(30.0, self.report)

    def odo(self, k, m):
        p, t = m.pose.pose.position, stamp(m)
        if k == "truth":
            self.t_truth = t
        self.f[k].write("%.4f,%.4f,%.4f,%.5f,%.4f,%.5f\n" % (t, p.x, p.y, yaw_of(m.pose.pose.orientation),
                                                            m.twist.twist.linear.x, m.twist.twist.angular.z))
        self.n[k] += 1

    def on_imu(self, m):
        w = m.angular_velocity
        self.f["imu"].write("%.4f,%.6f,%.6f,%.6f\n" % (stamp(m), w.x, w.y, w.z))
        self.n["imu"] += 1

    def on_goal(self, m):
        self.f["goals"].write("%.4f,%.3f,%.3f\n" % (self.t_truth, m.pose.position.x, m.pose.position.y))
        self.n["goals"] += 1
        self.f["goals"].flush()

    def report(self):
        for f in self.f.values():
            f.flush()
        self.get_logger().info("recorded %s (sim t %.1f)" % (self.n, self.t_truth))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = Recorder(a.out)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        for f in n.f.values():
            f.close()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
