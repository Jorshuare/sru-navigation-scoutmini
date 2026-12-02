"""Wheel-inertial odometry (2026-11-02): forward speed from the wheels, heading from the gyro.

Skid-steer wheel odometry is mostly wrong in heading: the wheels scrub sideways when the robot turns,
so the yaw rate computed from the wheel speed difference is far off (Gazebo: 53-72 deg mean heading
error per run, accel_benchmark_2026-11-01). A gyro measures yaw rate directly. This node integrates

    yaw += (gyro_z - bias) * dt          (gyro, at the IMU rate)
    x   += v_wheel * cos(yaw) * dt       (forward speed from the wheel odometry twist)
    y   += v_wheel * sin(yaw) * dt

The gyro bias is estimated while the robot stands still (wheel speeds ~0 for STILL_S): an exponential
average of gyro_z, so a constant bias is removed and a slowly drifting one is tracked between stops.
Publishes nav_msgs/Odometry on --out (frame odom_wio); no TF, so it cannot clash with other frames.
Plain rclpy, Python 3.8 compatible (ROS 2 Foxy on the robot; Jazzy here).

    python3 wheel_imu_odom.py --wheel /odom --imu /imu --out /odom_wio            # Gazebo
    python3 wheel_imu_odom.py --wheel /odom --imu /zed2/zed_node/imu/data          # real Scout + ZED 2
"""
import argparse
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

STILL_V, STILL_W = 0.01, 0.02  # wheel |v| (m/s) and |w| (rad/s) below which the robot counts as still
STILL_S = 0.5                  # ... for at least this long before the gyro is used for the bias
BIAS_TAU = 2.0                 # s, time constant of the bias average
MAX_STILL_GYRO = 0.2           # rad/s: larger readings while "still" are not bias (bumps, teleports)


class WheelImuOdom(Node):
    def __init__(self, a):
        super().__init__("wheel_imu_odom")
        self.a = a
        self.x = self.y = self.yaw = 0.0
        self.v = self.w_wheel = 0.0
        self.bias = 0.0
        self.bias_ready = False
        self.still_since = None
        self.last_t = None
        self.pub = self.create_publisher(Odometry, a.out, 10)
        self.create_subscription(Odometry, a.wheel, self.on_wheel, qos_profile_sensor_data)
        self.create_subscription(Imu, a.imu, self.on_imu, qos_profile_sensor_data)

    def on_wheel(self, m):
        self.v = m.twist.twist.linear.x
        self.w_wheel = m.twist.twist.angular.z

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        gz = m.angular_velocity.z
        if self.last_t is None or t <= self.last_t or t - self.last_t > 0.2:
            self.last_t = t  # first message, clock reset (e.g. sim restart) or a gap: just resync
            return
        dt = t - self.last_t
        self.last_t = t
        still = abs(self.v) < STILL_V and abs(self.w_wheel) < STILL_W
        if still:
            if self.still_since is None:
                self.still_since = t
            if t - self.still_since >= STILL_S and abs(gz) < MAX_STILL_GYRO:
                k = 1.0 if not self.bias_ready else min(1.0, dt / BIAS_TAU)
                self.bias += k * (gz - self.bias)
                self.bias_ready = True
        else:
            self.still_since = None
        w = 0.0 if still else gz - self.bias  # standing still: no heading change (removes noise drift)
        self.yaw = math.atan2(math.sin(self.yaw + w * dt), math.cos(self.yaw + w * dt))
        v = 0.0 if still else self.v
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        o = Odometry()
        o.header.stamp = m.header.stamp
        o.header.frame_id = "odom_wio"
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        o.twist.twist.linear.x, o.twist.twist.angular.z = v, w
        self.pub.publish(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", default="/odom", help="wheel odometry (nav_msgs/Odometry; only twist.linear.x is used)")
    ap.add_argument("--imu", default="/imu", help="IMU (sensor_msgs/Imu; only angular_velocity.z is used)")
    ap.add_argument("--out", default="/odom_wio")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = WheelImuOdom(a)
    n.get_logger().info("wheel-inertial odometry: wheel %s + gyro %s -> %s" % (a.wheel, a.imu, a.out))
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):  # Ctrl-C / SIGINT from a launcher: stop quietly
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
