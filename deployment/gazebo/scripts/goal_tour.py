"""Drive one continuous tour of goals without teleporting (2026-11-03; for VIO, which a teleport would break).

Goals are given in WORLD coordinates. If the controller drives on an odometry whose origin is the start
point (wheel /odom, /odom_wio, /odom_vio), pass --frame and --spawn and each goal is converted to that frame
(same conversion as send_goal.sh). Arrival is judged on /ground_truth_odom (0.75 m = the controller's
threshold). The goal is re-published every 2 s until reached or timed out, then the next one is sent.
STOPPED_NEAR (2026-11-03): the robot stood still for 3 s sim within 2 m of the goal without being within
0.75 m on ground truth = the controller believed it had arrived (its odometry was off by the gap).
Prints one RES line per goal.

    python3 goal_tour.py --goals "-0.9,12.8;0.1,6.8" --frame odom_vio --spawn=-0.9,18.7,-1.5708 [--timeout 120]
"""
import argparse
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

ARRIVE = 0.75


class Tour(Node):
    def __init__(self):
        super().__init__("goal_tour")
        self.gt = None
        self.create_subscription(Odometry, "/ground_truth_odom", lambda m: setattr(self, "gt", m), 50)
        self.pub = self.create_publisher(PoseStamped, "/goal_pose", 1)

    def spin_for(self, s):
        t = time.time()
        while time.time() - t < s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def sim_t(self):
        return self.gt.header.stamp.sec + self.gt.header.stamp.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goals", required=True, help="x,y;x,y;... world coordinates")
    ap.add_argument("--frame", default="ground_truth_odom")
    ap.add_argument("--spawn", default=None, help="x,y,yaw of the start (needed unless --frame ground_truth_odom)")
    ap.add_argument("--timeout", type=float, default=120.0, help="per goal, simulation seconds")
    a = ap.parse_args()
    goals = [tuple(map(float, g.split(","))) for g in a.goals.split(";")]
    sx, sy, syaw = map(float, a.spawn.split(",")) if a.spawn else (0.0, 0.0, 0.0)
    rclpy.init()
    n = Tour()
    while n.gt is None:
        n.spin_for(0.2)
    for i, (gx, gy) in enumerate(goals):
        fx, fy = gx, gy
        if a.frame != "ground_truth_odom":
            dx, dy = gx - sx, gy - sy
            fx, fy = math.cos(syaw) * dx + math.sin(syaw) * dy, -math.sin(syaw) * dx + math.cos(syaw) * dy
        msg = PoseStamped()
        msg.header.frame_id = a.frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.orientation.w = fx, fy, 1.0
        t0, last_pub, res = n.sim_t(), -1e9, "TIMEOUT"
        p = n.gt.pose.pose.position
        start, path, prev = (p.x, p.y), 0.0, (p.x, p.y)
        still_since = None
        while n.sim_t() - t0 < a.timeout:
            if time.time() - last_pub > 2.0:
                n.pub.publish(msg)
                last_pub = time.time()
            n.spin_for(0.1)
            p = n.gt.pose.pose.position
            path += math.hypot(p.x - prev[0], p.y - prev[1])
            prev = (p.x, p.y)
            d = math.hypot(p.x - gx, p.y - gy)
            if d < ARRIVE:
                res = "REACHED"
                break
            v = n.gt.twist.twist
            if d < 2.0 and abs(v.linear.x) < 0.02 and abs(v.angular.z) < 0.02:
                still_since = n.sim_t() if still_since is None else still_since
                if n.sim_t() - still_since > 3.0:
                    res = "STOPPED_NEAR"
                    break
            else:
                still_since = None
        print("RES goal %d (%+.1f,%+.1f) from (%+.1f,%+.1f): %s in %.1f s sim, path %.1f m, end dist %.2f m"
              % (i, gx, gy, start[0], start[1], res, n.sim_t() - t0, path, math.hypot(p.x - gx, p.y - gy)), flush=True)
        n.spin_for(2.0)
    print("TOUR_DONE", flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
