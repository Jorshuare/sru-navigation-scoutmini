"""Live logger (2026-11-03): ground truth vs one or more odometry sources, while you drive goals by hand.

Records /ground_truth_odom and each --src topic at 10 Hz to a CSV. Every source is aligned to ground truth
at the moment the logger starts (each odometry has its own origin: /odom starts where the robot spawned,
/odom_wio where its node started), so start the logger while the robot stands still, before the first goal.
On Ctrl-C it prints the final and the largest position / heading error of each source.

    python3 odom_vs_truth_logger.py --src /odom                 # wheel odometry
    python3 odom_vs_truth_logger.py --src /odom /odom_wio       # wheel and wheel-inertial
"""
import argparse
import math
import os
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def pose(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    return p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Logger(Node):
    def __init__(self, srcs):
        super().__init__("odom_vs_truth_logger")
        self.msgs = {s: None for s in ["/ground_truth_odom"] + srcs}
        for s in self.msgs:
            self.create_subscription(Odometry, s, lambda m, s=s: self.msgs.__setitem__(s, m), 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", default=["/odom"])
    ap.add_argument("--out", default=os.path.expanduser("~/odom_vs_truth_%s.csv" % time.strftime("%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    rclpy.init()
    n = Logger(a.src)
    t0 = time.time()
    while any(v is None for v in n.msgs.values()) and time.time() - t0 < 15:
        rclpy.spin_once(n, timeout_sec=0.1)
    missing = [s for s, v in n.msgs.items() if v is None]
    if missing:
        print("no messages on", missing, "- is it published?")
        return
    g0 = pose(n.msgs["/ground_truth_odom"])
    s0 = {s: pose(n.msgs[s]) for s in a.src}
    f = open(a.out, "w")
    f.write("t,gt_x,gt_y,gt_yaw_deg" + "".join(",%s_x,%s_y,%s_yaw_deg,%s_pos_err,%s_yaw_err_deg" % ((s.strip("/"),) * 5) for s in a.src) + "\n")
    worst = {s: [0.0, 0.0] for s in a.src}
    last = {}
    print("logging to %s - drive your goals, Ctrl-C to stop" % a.out)
    t0 = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.1)
            gx, gy, gyaw = pose(n.msgs["/ground_truth_odom"])
            row = "%.2f,%.3f,%.3f,%.1f" % (time.time() - t0, gx, gy, math.degrees(gyaw))
            for s in a.src:
                x, y, yaw = pose(n.msgs[s])
                dth = g0[2] - s0[s][2]
                dx, dy = x - s0[s][0], y - s0[s][1]
                ax = g0[0] + dx * math.cos(dth) - dy * math.sin(dth)
                ay = g0[1] + dx * math.sin(dth) + dy * math.cos(dth)
                ayaw = yaw + dth
                pe = math.hypot(ax - gx, ay - gy)
                ye = math.degrees(math.atan2(math.sin(ayaw - gyaw), math.cos(ayaw - gyaw)))
                worst[s] = [max(worst[s][0], pe), max(worst[s][1], abs(ye))]
                last[s] = (pe, ye)
                row += ",%.3f,%.3f,%.1f,%.3f,%.1f" % (ax, ay, math.degrees(ayaw), pe, ye)
            f.write(row + "\n")
    except (KeyboardInterrupt, Exception):  # Ctrl-C; Jazzy's rclpy raises ExternalShutdownException instead
        pass
    f.close()
    for s in a.src:
        if s in last:
            print("%-12s final error %.2f m, heading %+.1f deg | largest %.2f m, %.1f deg"
                  % (s, last[s][0], last[s][1], worst[s][0], worst[s][1]))
    print("saved", a.out)
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
