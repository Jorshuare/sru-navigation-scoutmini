"""Live wheel + gyro yaw-rate fusion at several wheel noise settings at once (2026-11-03).

The live version of yaw_noise_sweep.py (supervisor's question: what if the wheel odometry's rotation /
angular velocity gets a larger noise in the fusion?). For each --sigmas value it runs the yaw part of
robot_localization's EKF (state yaw, yaw rate; default vyaw process noise 0.02/s) with two yaw-rate
measurements: wheel  k * wz_wheel  (variance sigma_w^2)  and gyro  gz - bias  (variance 0.025^2).
Forward speed from the wheels. Gyro bias estimated while the wheels report standstill.
  sigma 0    = wheel rotation only (gyro unused)     -> like /odom
  sigma inf  = gyro rotation only                    -> like wheel_imu_odom.py
Each setting is published on its own topic, /odom_yaw_<label> (frame odom_yaw_<label>, no TF), e.g.
  --sigmas 0 0.025 0.05 0.1 inf  ->  /odom_yaw_s0  /odom_yaw_s0p025  /odom_yaw_s0p05  /odom_yaw_s0p1  /odom_yaw_sinf
Log them against ground truth with odom_vs_truth_logger.py --src <those topics>. Only listens to /odom
and /imu and publishes its own topics, so it does not change anything else. Python 3.8 compatible.

    python3 yaw_fusion_odom.py --sigmas 0 0.025 0.05 0.1 inf [--wheel_scale 1.0]
"""
import argparse
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

Q_VYAW, SIG_G = 0.02, 0.025
STILL_V, STILL_W, STILL_S, BIAS_TAU, MAX_STILL_GYRO = 0.01, 0.02, 0.5, 2.0, 0.2


def label(s):
    return "s" + ("inf" if math.isinf(s) else ("%g" % s).replace(".", "p"))


class Filt:
    def __init__(self, sw):
        self.wheel_only = sw == 0.0
        self.rw = 1e-8 if self.wheel_only else sw * sw
        self.rg = math.inf if self.wheel_only else SIG_G ** 2
        self.yaw = self.om = self.x = self.y = 0.0
        self.P = [0.0, 0.0, 0.1]  # P00, P01, P11

    def predict(self, dt):
        p00, p01, p11 = self.P
        self.yaw += self.om * dt
        self.P = [p00 + 2 * dt * p01 + dt * dt * p11, p01 + dt * p11, p11 + Q_VYAW * dt]

    def update(self, z, R):
        if math.isinf(R):
            return
        p00, p01, p11 = self.P
        S = p11 + R
        k0, k1 = p01 / S, p11 / S
        inn = z - self.om
        self.yaw += k0 * inn
        self.om += k1 * inn
        self.P = [p00 - k0 * p01, p01 - k0 * p11, p11 - k1 * p11]


class YawFusion(Node):
    def __init__(self, a):
        super().__init__("yaw_fusion_odom")
        self.k = a.wheel_scale
        self.f = [(label(s), Filt(s)) for s in a.sigmas]
        self.pub = {lb: self.create_publisher(Odometry, "/odom_yaw_" + lb, 10) for lb, _ in self.f}
        self.v = self.wz = 0.0
        self.new_wheel = False
        self.bias, self.nb, self.still_since, self.last_t = 0.0, 0, None, None
        self.create_subscription(Odometry, a.wheel, self.on_wheel, qos_profile_sensor_data)
        self.create_subscription(Imu, a.imu, self.on_imu, qos_profile_sensor_data)
        self.get_logger().info("publishing " + " ".join("/odom_yaw_" + lb for lb, _ in self.f))

    def on_wheel(self, m):
        self.v, self.wz = m.twist.twist.linear.x, m.twist.twist.angular.z
        self.new_wheel = True

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        g = m.angular_velocity.z
        if self.last_t is None or t <= self.last_t or t - self.last_t > 0.2:
            self.last_t = t
            return
        dt, self.last_t = t - self.last_t, t
        still = abs(self.v) < STILL_V and abs(self.wz) < STILL_W
        if still:
            self.still_since = t if self.still_since is None else self.still_since
            if t - self.still_since >= STILL_S and abs(g) < MAX_STILL_GYRO:
                self.nb += 1
                k = max(1.0 / self.nb, min(1.0, dt / BIAS_TAU))
                self.bias += k * (g - self.bias)
        else:
            self.still_since = None
        for lb, f in self.f:
            if still:
                f.om = 0.0
            else:
                f.predict(dt)
                f.update(g - self.bias, f.rg)
                if self.new_wheel:
                    f.update(self.k * self.wz, f.rw)
                f.x += self.v * math.cos(f.yaw) * dt
                f.y += self.v * math.sin(f.yaw) * dt
            o = Odometry()
            o.header.stamp = m.header.stamp
            o.header.frame_id = "odom_yaw_" + lb
            o.child_frame_id = "base_link"
            o.pose.pose.position.x, o.pose.pose.position.y = f.x, f.y
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(f.yaw / 2), math.cos(f.yaw / 2)
            o.twist.twist.linear.x, o.twist.twist.angular.z = 0.0 if still else self.v, f.om
            self.pub[lb].publish(o)
        self.new_wheel = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.025, 0.05, 0.1, math.inf],
                    help="wheel yaw-rate noise sigma_w (rad/s); 0 = wheel only, inf = gyro only")
    ap.add_argument("--wheel_scale", type=float, default=1.0, help="true/wheel yaw-rate ratio (Gazebo ~0.48)")
    ap.add_argument("--wheel", default="/odom")
    ap.add_argument("--imu", default="/imu")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = YawFusion(a)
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
