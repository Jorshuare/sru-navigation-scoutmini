"""Depth image -> LaserScan for Nav2's obstacle layers (2026-11-14). Same sensor the RL policy uses
(/zed/zed_node/depth/depth_registered, 240x150, horizontal FOV 1.758 rad, range 0.3-20 m, camera 0.06 m ahead of and
0.257 m above base_link, level). The bridge publishes no camera_info, so depthimage_to_laserscan cannot be used.

Every pixel becomes a 3-D point; points between --hmin and --hmax above the floor are obstacles (the floor and
anything the rover passes under are dropped). Per bearing (uniform bins, base_link frame) the nearest obstacle is the
range; a bearing with no obstacle reports +inf (free up to the sensor range), so the costmap can clear.
"""
import argparse
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan

HFOV, CAM_X, CAM_Z = 1.7582794098833934, 0.06, 0.257


class D2S(Node):
    def __init__(self, a):
        super().__init__("depth_to_scan")
        self.a = a
        self.pub = self.create_publisher(LaserScan, a.out, qos_profile_sensor_data)
        self.create_subscription(Image, a.inp, self.cb, qos_profile_sensor_data)
        self.grid = None

    def cb(self, m):
        d = np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.width)
        if self.grid is None:
            fx = (m.width / 2) / math.tan(HFOV / 2)
            u = (np.arange(m.width) - (m.width - 1) / 2) / fx
            v = (np.arange(m.height) - (m.height - 1) / 2) / fx
            self.grid = np.meshgrid(u, v)
        uu, vv = self.grid
        ok = np.isfinite(d) & (d > 0.3) & (d < 20.0)
        x = np.where(ok, d, np.nan) + CAM_X          # forward (base_link)
        y = -uu * d                                   # left
        h = self.a.base_z + CAM_Z - vv * d            # height above the floor
        obst = ok & (h > self.a.hmin) & (h < self.a.hmax)
        rng = np.hypot(x, y)[obst]; ang = np.arctan2(y, x)[obst]
        n = self.a.bins; amin, amax = -HFOV / 2, HFOV / 2
        out = np.full(n, np.inf, dtype=np.float32)
        if rng.size:
            idx = np.clip(((ang - amin) / (amax - amin) * n).astype(int), 0, n - 1)
            np.minimum.at(out, idx, rng.astype(np.float32))
        s = LaserScan()
        s.header.stamp = m.header.stamp; s.header.frame_id = "base_link"
        s.angle_min = amin + (amax - amin) / n / 2; s.angle_increment = (amax - amin) / n
        s.angle_max = s.angle_min + s.angle_increment * (n - 1)
        s.range_min, s.range_max = 0.3, 20.0
        s.ranges = out.tolist()
        self.pub.publish(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/zed/zed_node/depth/depth_registered")
    ap.add_argument("--out", default="/scan")
    ap.add_argument("--base_z", type=float, default=0.2, help="base_link height above the floor (m)")
    ap.add_argument("--hmin", type=float, default=0.08)
    ap.add_argument("--hmax", type=float, default=0.60, help="rover is ~0.46 m high at the camera")
    ap.add_argument("--bins", type=int, default=120)
    a, _ = ap.parse_known_args()
    rclpy.init(); n = D2S(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
