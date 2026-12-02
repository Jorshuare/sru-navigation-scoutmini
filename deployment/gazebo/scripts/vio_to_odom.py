"""OpenVINS -> controller odometry adapter (2026-11-03).

OpenVINS publishes /ov_msckf/odomimu: the IMU (= ZED camera link) pose in its own gravity-aligned "global"
frame (origin and yaw = wherever it initialised), velocity in the IMU frame, angular rate = bias-corrected
gyro (ov_msckf Propagator::fast_state_propagate, ROS2Visualizer::publish_state; orientation is the JPL
q_GtoI, which as numbers is the usual Hamilton orientation of the IMU in global).
The controller needs base_link pose + base-frame velocity (its policy also reads velocity and the gravity
direction from this message). This node
  - moves the pose from the camera link to base_link (fixed mount, gazebo_real.xacro: (0.06, 0, 0.257),
    no rotation): p_base = p_imu - R r,   v_base = v_imu - w x r
  - re-anchors it so the first VIO pose is (0, 0, yaw 0) = the start point, facing the start heading
    (same convention as wheel /odom, so send_goal.sh's start-point conversion works); roll/pitch kept
  - publishes nav_msgs/Odometry on /odom_vio (frame odom_vio, child base_link, no TF).
OpenVINS initialises while the robot stands still (try_zupt: true -> static init: position 0 in its global
frame = where it initialised), but publishes odomimu only once the robot moves (checked 2026-11-03: while
still it only runs zero-velocity updates). The controller waits for odometry before it moves, so until the
first VIO message this node publishes "standing still at the start" (0, 0, yaw 0) at 20 Hz. When VIO
arrives, the anchor is VIO's own origin (the start point) with the heading of its first message.
Guard: if the wheel odometry (/odom) shows > 0.5 m of travel and VIO is still silent, the hold stops (no
more output) and a warning is printed - VIO has not initialised, do not trust the run.

    python3 vio_to_odom.py [--in /ov_msckf/odomimu] [--out /odom_vio] [--lever 0.06 0 0.257]
"""
import argparse
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


def qmul(a, b):  # Hamilton, (x, y, z, w)
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def rot(q, v):  # rotate vector v by unit quaternion q
    x, y, z, w = q
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx)


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class VioToOdom(Node):
    def __init__(self, a):
        super().__init__("vio_to_odom")
        self.r = tuple(a.lever)
        self.anchor = None
        self.n = 0
        self.last = None
        self.pub = self.create_publisher(Odometry, a.out, 10)
        self.create_subscription(Odometry, a.inp, self.on_vio, qos_profile_sensor_data)
        self.hold = a.hold
        self.wheel0 = None
        self.wheel_moved = 0.0
        self.stamp = None
        if self.hold:
            self.create_subscription(Odometry, "/odom", self.on_wheel, qos_profile_sensor_data)
            self.create_timer(0.05, self.publish_hold)
        self.get_logger().info("waiting for OpenVINS on %s (it publishes once initialised)" % a.inp)

    def on_wheel(self, m):
        p = m.pose.pose.position
        self.stamp = m.header.stamp
        if self.wheel0 is None:
            self.wheel0 = (p.x, p.y)
        self.wheel_moved = math.hypot(p.x - self.wheel0[0], p.y - self.wheel0[1])

    def publish_hold(self):
        if not self.hold or self.anchor is not None or self.stamp is None:
            return
        if self.wheel_moved > 0.5:
            self.hold = False
            self.get_logger().error("robot moved %.2f m (wheels) but VIO is silent: hold stopped, no output" % self.wheel_moved)
            return
        out = Odometry()
        out.header.stamp = self.stamp
        out.header.frame_id = "odom_vio"
        out.child_frame_id = "base_link"
        out.pose.pose.orientation.w = 1.0
        self.pub.publish(out)

    def on_vio(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        q = (o.x, o.y, o.z, o.w)
        rr = rot(q, self.r)
        pb = (p.x - rr[0], p.y - rr[1], p.z - rr[2])
        if self.anchor is None:
            y0 = yaw_of(q)
            rr0 = rot(q, self.r)
            p0 = (-rr0[0], -rr0[1], -rr0[2])  # base_link at VIO's origin (the IMU was at 0 when it initialised)
            self.anchor = (p0, (0.0, 0.0, -math.sin(y0 / 2), math.cos(y0 / 2)))
            self.get_logger().info("VIO initialised: first message at %.2f m from its origin, heading %.1f deg; "
                                   "anchored to the start point" % (math.sqrt(p.x ** 2 + p.y ** 2), math.degrees(y0)))
        p0, qa = self.anchor
        pr = rot(qa, (pb[0] - p0[0], pb[1] - p0[1], pb[2] - p0[2]))
        qo = qmul(qa, q)
        v, w = m.twist.twist.linear, m.twist.twist.angular
        wr = (w.x, w.y, w.z)
        cx = (wr[1] * self.r[2] - wr[2] * self.r[1], wr[2] * self.r[0] - wr[0] * self.r[2], wr[0] * self.r[1] - wr[1] * self.r[0])
        vb = (v.x - cx[0], v.y - cx[1], v.z - cx[2])
        out = Odometry()
        out.header.stamp = m.header.stamp
        out.header.frame_id = "odom_vio"
        out.child_frame_id = "base_link"
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = pr
        out.pose.pose.orientation.x, out.pose.pose.orientation.y, out.pose.pose.orientation.z, out.pose.pose.orientation.w = qo
        out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.linear.z = vb
        out.twist.twist.angular.x, out.twist.twist.angular.y, out.twist.twist.angular.z = wr
        out.pose.covariance = m.pose.covariance
        self.pub.publish(out)
        self.n += 1
        sp = math.sqrt(vb[0] ** 2 + vb[1] ** 2 + vb[2] ** 2)
        if sp > 4.0 and (self.last is None or self.n - self.last > 50):
            self.last = self.n
            self.get_logger().warn("VIO speed %.1f m/s - the robot cannot go this fast; VIO is probably diverging" % sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/ov_msckf/odomimu")
    ap.add_argument("--out", default="/odom_vio")
    ap.add_argument("--lever", type=float, nargs=3, default=[0.06, 0.0, 0.257], help="IMU position in base_link (m)")
    ap.add_argument("--no_hold", dest="hold", action="store_false", help="publish nothing until VIO arrives")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = VioToOdom(a)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
