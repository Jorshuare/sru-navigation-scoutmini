"""Gazebo turning benchmark (2026-11-01). Same mechanics as gz_goal_benchmark.py (teleport the rover,
send /goal_pose, watch /ground_truth_odom), but with a chosen spawn pose, goals in world coordinates,
tip-over detection, and a per-goal trace (x, y, yaw, roll, pitch at 10 Hz) for later analysis.
--wheel_odom (2026-11-01): also log /odom (DiffDrive wheel dead-reckoning). A teleport does NOT reset /odom,
so each run aligns it to ground truth at its own start (SE2: same start pose), and logs the error vs ground
truth; one row per run is appended to OUT/summary.csv (drift across runs).

    python3 gz_turn_benchmark.py --label g1.0 --spawn 11,20,-0.79 --goals_abs "20,20" --repeats 2 --out DIR
"""
import argparse
import math
import os
import subprocess
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

ARRIVE = 0.75  # = the controller's ARRIVE_GOAL_THRESHOLD
WORLD, MODEL = "ISAACLAB_TRAIN_world", "scout_mini"
TIP_DEG = 50.0


class Bench(Node):
    def __init__(self):
        super().__init__("gz_turn_benchmark")
        self.od = None
        self.create_subscription(Odometry, "/ground_truth_odom", lambda m: setattr(self, "od", m), 50)
        self.wo = None
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "wo", m), 50)
        self.wio = None  # 2026-11-02: wheel-inertial odometry (wheel_imu_odom.py), with --wio
        self.create_subscription(Odometry, "/odom_wio", lambda m: setattr(self, "wio", m), 50)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 1)
        self.cmd_pub = self.create_publisher(Twist, "/path_manager/path_manager_ros/nav_vel", 1)

    def spin_for(self, s):
        t = time.time()
        while time.time() - t < s:
            rclpy.spin_once(self, timeout_sec=0.02)

    def state(self):
        p, q, v = self.od.pose.pose.position, self.od.pose.pose.orientation, self.od.twist.twist.linear
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        return p.x, p.y, yaw, v.x, math.degrees(roll), math.degrees(pitch)

    def wait_still(self, timeout):
        """Spin until |vx| < 0.03 m/s for 0.5 s (or timeout)."""
        t, still = time.time(), 0.0
        while time.time() - t < timeout and still < 0.5:
            self.spin_for(0.1)
            still = still + 0.1 if abs(self.state()[3]) < 0.03 else 0.0

    def wheel(self, src="wo"):
        """(x, y, yaw) of the wheel odometry (src "wo") or wheel-inertial odometry ("wio"), or None."""
        m = getattr(self, src)
        if m is None:
            return None
        p, q = m.pose.pose.position, m.pose.pose.orientation
        return p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def goal(self, x, y):
        g = PoseStamped(); g.header.frame_id = "ground_truth_odom"; g.pose.orientation.w = 1.0
        g.pose.position.x, g.pose.position.y = x, y
        return g


def set_pose(x, y, yaw, world=WORLD):
    r = subprocess.run(["gz", "service", "-s", f"/world/{world}/set_pose", "--reqtype", "gz.msgs.Pose",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
                        "--req", f'name: "{MODEL}", position: {{x: {x}, y: {y}, z: 0.3}}, '
                                 f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}'],
                       capture_output=True, text=True, timeout=15)
    return "data: true" in r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--spawn", required=True, help="x,y,yaw (world, rad)")
    ap.add_argument("--goals_abs", required=True, help="x,y;x,y;... world coordinates")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", default=WORLD, help="Gazebo world name (2026-11-02: e.g. husarion_office)")
    ap.add_argument("--wheel_odom", action="store_true", help="also log /odom drift vs ground truth")
    ap.add_argument("--wio", action="store_true", help="also log /odom_wio (wheel_imu_odom.py) drift; needs --wheel_odom")
    a = ap.parse_args()
    sx, sy, syaw = (float(v) for v in a.spawn.split(","))
    goals = [tuple(float(v) for v in g.split(",")) for g in a.goals_abs.split(";")]
    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    n = Bench()
    t = time.time()
    while (n.od is None or (a.wheel_odom and n.wo is None) or (a.wio and n.wio is None)) and time.time() - t < 30.0:
        n.spin_for(0.2)
    if n.od is None or (a.wheel_odom and n.wo is None) or (a.wio and n.wio is None):
        print(f"RES {a.label}: NO ODOMETRY (ground truth {n.od is not None}, wheel {n.wo is not None}) - not run", flush=True)
        return
    for rep in range(a.repeats):
        for gx, gy in goals:
            ok = False
            for _ in range(4):
                # 1) stop where it is and wait until it is still
                x, y, *_ = n.state()
                for _ in range(5):
                    n.goal_pub.publish(n.goal(x, y)); n.cmd_pub.publish(Twist()); n.spin_for(0.2)
                n.wait_still(3.0)
                # 2) teleport, and wait until odometry SHOWS the rover at the spawn (the pose can apply late)
                set_pose(sx, sy, syaw, a.world)
                t1 = time.time()
                while time.time() - t1 < 4.0:
                    n.spin_for(0.1)
                    x, y, *_ = n.state()
                    if math.hypot(x - sx, y - sy) < 0.3:
                        break
                # 3) only now hold it there, let it settle, then check
                for _ in range(5):
                    n.goal_pub.publish(n.goal(sx, sy)); n.cmd_pub.publish(Twist()); n.spin_for(0.2)
                n.wait_still(3.0)
                x0, y0, yaw0, v0, r0, p0 = n.state()
                w0 = n.wheel() if a.wheel_odom else None  # wheel-odom pose at the same moment, for alignment
                i0 = n.wheel("wio") if a.wio else None
                dyaw = math.atan2(math.sin(yaw0 - syaw), math.cos(yaw0 - syaw))
                ok = (math.hypot(x0 - sx, y0 - sy) < 0.3 and abs(dyaw) < 0.2 and abs(r0) < 10 and abs(p0) < 10
                      and abs(v0) < 0.05)
                if ok:
                    break
            tag = f"{a.label} spawn ({sx:+.1f},{sy:+.1f},{math.degrees(syaw):+.0f}deg) goal ({gx:+.1f},{gy:+.1f}) rep {rep}"
            if not ok:
                print(f"RES {tag}: INVALID reset (odom {x0:+.2f},{y0:+.2f} yaw {math.degrees(yaw0):+.0f})", flush=True)
                continue
            bearing = math.degrees(math.atan2(math.sin(math.atan2(gy - y0, gx - x0) - yaw0), math.cos(math.atan2(gy - y0, gx - x0) - yaw0)))
            for _ in range(3):
                n.goal_pub.publish(n.goal(gx, gy)); n.spin_for(0.2)
            moving_at_start = abs(n.state()[3]) > 0.1
            errs, ierrs = [], []
            t0 = time.time(); px, py, pyaw = x0, y0, yaw0
            path = turned = rev_t = 0.0; last = t0; result = "timeout"; trace = []
            maxaway = 0.0; d0 = math.hypot(gx - x0, gy - y0)  # max away = farthest beyond d0
            while time.time() - t0 < a.timeout:
                n.spin_for(0.1)
                x, y, yaw, vx, roll, pitch = n.state(); now = time.time()
                row = (now - t0, x, y, yaw, vx, roll, pitch)
                if w0 is not None:
                    wx, wy, wyaw = n.wheel()
                    # wheel-odom motion since the start, expressed from the ground-truth start pose
                    dth = yaw0 - w0[2]
                    ddx, ddy = wx - w0[0], wy - w0[1]
                    ax = x0 + ddx * math.cos(dth) - ddy * math.sin(dth)
                    ay = y0 + ddx * math.sin(dth) + ddy * math.cos(dth)
                    ayaw = math.atan2(math.sin(wyaw + dth), math.cos(wyaw + dth))
                    perr = math.hypot(ax - x, ay - y)
                    yerr = math.degrees(math.atan2(math.sin(ayaw - yaw), math.cos(ayaw - yaw)))
                    errs.append((perr, yerr))
                    row = row + (ax, ay, ayaw, perr, yerr)
                if i0 is not None:
                    wx, wy, wyaw = n.wheel("wio")
                    dth = yaw0 - i0[2]
                    ddx, ddy = wx - i0[0], wy - i0[1]
                    ax = x0 + ddx * math.cos(dth) - ddy * math.sin(dth)
                    ay = y0 + ddx * math.sin(dth) + ddy * math.cos(dth)
                    ayaw = math.atan2(math.sin(wyaw + dth), math.cos(wyaw + dth))
                    perr = math.hypot(ax - x, ay - y)
                    yerr = math.degrees(math.atan2(math.sin(ayaw - yaw), math.cos(ayaw - yaw)))
                    ierrs.append((perr, yerr))
                    row = row + (ax, ay, ayaw, perr, yerr)
                trace.append(row)
                path += math.hypot(x - px, y - py)
                turned += abs(math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw)))
                rev_t += (now - last) if vx < -0.05 else 0.0
                px, py, pyaw, last = x, y, yaw, now
                d = math.hypot(gx - x, gy - y); maxaway = max(maxaway, d - d0)
                if abs(roll) > TIP_DEG or abs(pitch) > TIP_DEG:
                    result = "TIPPED"; break
                if d < ARRIVE:
                    result = "REACHED"; break
            dt = time.time() - t0
            fn = os.path.join(a.out, f"{a.label}_g{gx:+.0f}{gy:+.0f}_b{bearing:+.0f}_r{rep}.csv".replace("+", "p").replace("-", "m"))
            with open(fn, "w") as f:
                f.write("t,x,y,yaw,vx,roll,pitch" + (",wo_x,wo_y,wo_yaw,wo_pos_err,wo_yaw_err_deg" if w0 is not None else "")
                        + (",wio_x,wio_y,wio_yaw,wio_pos_err,wio_yaw_err_deg" if i0 is not None else "") + "\n")
                for row in trace:
                    f.write(",".join(f"{v:.3f}" for v in row) + "\n")
            print(f"RES {tag}: bearing {bearing:+4.0f} deg | {result} in {dt:5.1f} s | straight {d0:4.1f} m path {path:5.1f} m "
                  f"| turned {turned / (2 * math.pi):4.2f} turns | max away {maxaway:4.1f} m | reversing {rev_t / dt * 100:3.0f}%"
                  + (" | WARNING moving at goal send" if moving_at_start else "")
                  + (f" | wheel odom: end err {errs[-1][0]:.2f} m ({errs[-1][0] / max(path, 0.1) * 100:.1f}% of path), "
                     f"max err {max(e[0] for e in errs):.2f} m, end heading err {errs[-1][1]:+.1f} deg" if errs else "")
                  + (f" | wheel-inertial: end err {ierrs[-1][0]:.2f} m ({ierrs[-1][0] / max(path, 0.1) * 100:.1f}% of path), "
                     f"max err {max(e[0] for e in ierrs):.2f} m, end heading err {ierrs[-1][1]:+.1f} deg" if ierrs else ""), flush=True)
            if errs:
                sp = os.path.join(a.out, "summary.csv")
                new = not os.path.exists(sp)
                with open(sp, "a") as f:
                    if new:
                        f.write("label,spawn_x,spawn_y,spawn_yaw_deg,goal_x,goal_y,bearing_deg,rep,result,time_s,path_m,"
                                "turned_turns,end_pos_err_m,max_pos_err_m,end_err_pct_of_path,end_yaw_err_deg,max_abs_yaw_err_deg,trace"
                                + (",wio_end_pos_err_m,wio_max_pos_err_m,wio_end_err_pct_of_path,wio_end_yaw_err_deg,wio_max_abs_yaw_err_deg" if ierrs else "") + "\n")
                    f.write(f"{a.label},{sx},{sy},{math.degrees(syaw):.1f},{gx},{gy},{bearing:.0f},{rep},{result},{dt:.1f},{path:.2f},"
                            f"{turned / (2 * math.pi):.3f},{errs[-1][0]:.3f},{max(e[0] for e in errs):.3f},"
                            f"{errs[-1][0] / max(path, 0.1) * 100:.2f},{errs[-1][1]:.2f},{max(abs(e[1]) for e in errs):.2f},{os.path.basename(fn)}"
                            + (f",{ierrs[-1][0]:.3f},{max(e[0] for e in ierrs):.3f},{ierrs[-1][0] / max(path, 0.1) * 100:.2f},"
                               f"{ierrs[-1][1]:.2f},{max(abs(e[1]) for e in ierrs):.2f}" if ierrs else "") + "\n")
            if result != "REACHED":
                x, y, *_ = n.state(); n.goal_pub.publish(n.goal(x, y)); n.spin_for(1.0)
    n.cmd_pub.publish(Twist())
    rclpy.shutdown()


if __name__ == "__main__":
    main()
