"""Chained short-goal benchmark (2026-11-14): rehearsal of the live test's "short goals at intervals".

Each repeat: teleport to the spawn (same reset as gz_turn_benchmark.py), then send the waypoints one after the
other WITHOUT teleporting: the next waypoint is sent once the rover is within 0.75 m of the current one (ground
truth), or after the per-leg timeout. Goals are re-published every 2 s (the controller and the supervisor both
subscribe; a single publish can be missed). Prints one RES line per leg and one CHAIN line per repeat; writes one
trace CSV per repeat (t, x, y, yaw, vx, roll, pitch, leg).

    python3 gz_chain_benchmark.py --label D --world husarion_office --spawn=0.8,-0.2,-1.5708 \
        --waypoints "1.45,-4.0;3.4,-6.75;..." --repeats 3 --timeout 120 --out DIR
"""
import argparse
import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist

from gz_turn_benchmark import ARRIVE, TIP_DEG, Bench, set_pose


def reset(n, sx, sy, syaw, world):
    """Stop, teleport to the spawn, settle; True if the rover is at the spawn, level and still."""
    for _ in range(4):
        x, y, *_ = n.state()
        for _ in range(5):
            n.goal_pub.publish(n.goal(x, y)); n.cmd_pub.publish(Twist()); n.spin_for(0.2)
        n.wait_still(3.0)
        set_pose(sx, sy, syaw, world)
        t1 = time.time()
        while time.time() - t1 < 4.0:
            n.spin_for(0.1)
            x, y, *_ = n.state()
            if math.hypot(x - sx, y - sy) < 0.3:
                break
        for _ in range(5):
            n.goal_pub.publish(n.goal(sx, sy)); n.cmd_pub.publish(Twist()); n.spin_for(0.2)
        n.wait_still(3.0)
        x0, y0, yaw0, v0, r0, p0 = n.state()
        dyaw = math.atan2(math.sin(yaw0 - syaw), math.cos(yaw0 - syaw))
        if math.hypot(x0 - sx, y0 - sy) < 0.3 and abs(dyaw) < 0.2 and abs(r0) < 10 and abs(p0) < 10 and abs(v0) < 0.05:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--spawn", required=True, help="x,y,yaw (world, rad)")
    ap.add_argument("--waypoints", required=True, help="x,y;x,y;... world coordinates, in order; the last is the goal")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=120.0, help="per leg (s)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sx, sy, syaw = (float(v) for v in a.spawn.split(","))
    wps = [tuple(float(v) for v in p.split(",")) for p in a.waypoints.split(";")]
    rclpy.init()
    n = Bench()
    t = time.time()
    while n.od is None and time.time() - t < 30.0:
        n.spin_for(0.2)
    if n.od is None:
        print(f"CHAIN {a.label}: NO GROUND-TRUTH ODOMETRY - not run", flush=True)
        return
    for rep in range(a.repeats):
        if not reset(n, sx, sy, syaw, a.world):
            print(f"CHAIN {a.label} rep {rep}: INVALID reset - skipped", flush=True)
            continue
        trace, legs_ok, total_t, total_path, total_turn, total_rev, tipped = [], 0, 0.0, 0.0, 0.0, 0.0, False
        x, y, yaw, *_ = n.state()
        for k, (gx, gy) in enumerate(wps):
            sx0, sy0 = x, y
            d0 = math.hypot(gx - x, gy - y)
            t0 = last = time.time(); last_pub = 0.0
            px, py, pyaw = x, y, yaw
            path = turned = rev_t = 0.0; result = "timeout"
            while time.time() - t0 < a.timeout:
                now = time.time()
                if now - last_pub > 2.0:
                    n.goal_pub.publish(n.goal(gx, gy)); last_pub = now
                n.spin_for(0.1)
                x, y, yaw, vx, roll, pitch = n.state(); now = time.time()
                trace.append((total_t + now - t0, x, y, yaw, vx, roll, pitch, k + 1))
                path += math.hypot(x - px, y - py)
                turned += abs(math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw)))
                rev_t += (now - last) if vx < -0.05 else 0.0
                px, py, pyaw, last = x, y, yaw, now
                if abs(roll) > TIP_DEG or abs(pitch) > TIP_DEG:
                    result = "TIPPED"; break
                if math.hypot(gx - x, gy - y) < ARRIVE:
                    result = "REACHED"; break
            dt = time.time() - t0
            total_t += dt; total_path += path; total_turn += turned; total_rev += rev_t
            legs_ok += result == "REACHED"
            print(f"RES {a.label} rep {rep} leg {k + 1}/{len(wps)} ({sx0:+.2f},{sy0:+.2f}) -> ({gx:+.2f},{gy:+.2f}): "
                  f"{result} in {dt:5.1f} s | straight {d0:4.1f} m path {path:5.1f} m | turned {turned / (2 * math.pi):4.2f} turns "
                  f"| reversing {rev_t / max(dt, 0.1) * 100:3.0f}%", flush=True)
            if result == "TIPPED":
                tipped = True; break
        gx, gy = wps[-1]
        end_d = math.hypot(gx - x, gy - y)
        fn = os.path.join(a.out, f"{a.label}_chain_r{rep}.csv")
        with open(fn, "w") as f:
            f.write("t,x,y,yaw,vx,roll,pitch,leg\n")
            for row in trace:
                f.write(",".join(f"{v:.3f}" for v in row[:7]) + f",{row[7]}\n")
        print(f"CHAIN {a.label} rep {rep}: {'FINAL GOAL REACHED' if end_d < ARRIVE else 'final goal NOT reached'} | legs reached "
              f"{legs_ok}/{len(wps)} | {'TIPPED | ' if tipped else ''}time {total_t:.1f} s | path {total_path:.1f} m | turned "
              f"{total_turn / (2 * math.pi):.2f} turns | reversing {total_rev / max(total_t, 0.1) * 100:.0f}% | end {end_d:.2f} m from goal",
              flush=True)
        x, y, *_ = n.state(); n.goal_pub.publish(n.goal(x, y)); n.cmd_pub.publish(Twist()); n.spin_for(1.0)
    n.cmd_pub.publish(Twist())
    rclpy.shutdown()


if __name__ == "__main__":
    main()
