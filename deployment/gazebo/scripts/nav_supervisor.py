#!/usr/bin/env python3
"""Navigation supervisor (Stage 0 / Step 2a of INDOOR_ROBUSTNESS_PLAN_2026-11-12.md).

Sits between the RL controller and the wheels and is the ONLY publisher of the wheel command:
    controller --(/policy_cmd)--> nav_supervisor --(/path_manager/path_manager_ros/nav_vel)--> wheels
The controller is launched with its output remapped to /policy_cmd (rl_nav_controller_supervised.launch.py).
The controller itself is unchanged.

Detectors (only while a goal is active, i.e. received and farther than the arrival radius):
  STUCK        physically stuck: a meaningful command SENT to the wheels (expected motion e = sqrt(v^2 + (w*r)^2) with
               r = 0.30 m, mean e > --stuck_min_cmd) for --stuck_window s while the measured motion is below
               --stuck_ratio of it. A normal turn on the spot moves the robot (w measured) and does not trigger.
  SPIN         looping on the spot: more than --spin_turns full turns within --loop_window s while staying
               within --loop_radius m of where the window started.
  NO_PROGRESS  Nav2-style progress check (SimpleProgressChecker semantics): the robot has not moved more than
               --progress_radius m from a baseline pose within --progress_time s; the baseline resets whenever
               it does. Moving AWAY from the goal counts as progress (leaving a dead end).
Modes:
  monitor  log detector events only; commands pass through unchanged (except the reverse limiter, if on).
  stop     on the first event: publish zero velocity, log it, and hold (HALTED) until a NEW goal arrives.
Reverse limiter (--reverse_limit, default on): reverse speed clamped to --max_reverse m/s; after --max_reverse_time s
of continuous reversing the linear command is zeroed (turning still passes) until the policy commands v >= 0 again
(--max_reverse_time 0 disables that block: a pure speed clamp, e.g. to match a policy trained with a reverse cap).
It reduces how bad a blind reverse is; it cannot establish that the space behind the robot is clear.
Watchdog: no /policy_cmd for 0.6 s -> zero velocity (DiffDrive has no command timeout).

Every event is printed and appended to --log (CSV). Status on /supervisor/state (std_msgs/String).
Python 3.8+ / rclpy only (works on Jazzy and Foxy). Motion source: --motion_topic (nav_msgs/Odometry);
in Gazebo use /ground_truth_odom. On the real robot the wheel odometry can show wheel spin while the body is
pinned, so use a body-motion source there (e.g. the ZED odometry for position/velocity) - see the plan, Step 7.
"""
import argparse
import collections
import csv
import math
import os
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

FOOT_R = 0.30  # m, converts yaw rate into a corner speed (Scout Mini half-diagonal ~0.42, body half-width ~0.29)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Supervisor(Node):
    def __init__(self, a):
        super().__init__('nav_supervisor')
        self.a = a
        self.pub = self.create_publisher(Twist, a.out_topic, 10)
        self.state_pub = self.create_publisher(String, '/supervisor/state', 10)
        self.create_subscription(Twist, a.in_topic, self.on_cmd, 10)
        self.create_subscription(Odometry, a.motion_topic, self.on_odom, 50)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.cmd = Twist()
        self.cmd_t = 0.0
        self.sent = (0.0, 0.0)   # (v, w) actually published to the wheels on the last tick
        self.pose = None          # (x, y, yaw)
        self.meas = (0.0, 0.0)    # body-frame (v, w)
        self.goal = None
        self.goal_t = 0.0
        self.state = 'IDLE'       # IDLE | ACTIVE | HALTED
        self.hist = collections.deque()   # (t, e_cmd, e_meas, x, y, yaw)
        self.base = None          # progress baseline (t, x, y)
        self.rev_t0 = None        # start of continuous reversing
        self.rev_blocked = False
        self.events = 0
        new = not os.path.exists(a.log)
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        self.logf = open(a.log, 'a', newline='')
        self.log = csv.writer(self.logf)
        if new:
            self.log.writerow(['wall_time', 'event', 'mode', 'x', 'y', 'yaw_deg', 'goal_x', 'goal_y', 'goal_dist',
                               'cmd_v', 'cmd_w', 'meas_v', 'meas_w', 'detail'])
        self.create_timer(0.1, self.tick)
        self.get_logger().info(f'nav_supervisor up: mode={a.mode}, reverse_limit={a.reverse_limit} '
                               f'(max {a.max_reverse} m/s, {a.max_reverse_time} s), in {a.in_topic} -> out {a.out_topic}, '
                               f'motion {a.motion_topic}, log {a.log}')

    # ---- inputs ----
    def on_cmd(self, m):
        self.cmd = m
        self.cmd_t = time.monotonic()

    def on_odom(self, m):
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.meas = (m.twist.twist.linear.x, m.twist.twist.angular.z)

    def on_goal(self, m):
        g = (m.pose.position.x, m.pose.position.y)
        if self.goal is not None and math.hypot(g[0] - self.goal[0], g[1] - self.goal[1]) < 1e-3 \
                and self.state == 'ACTIVE' and time.monotonic() - self.goal_t < 3.0:
            return  # the same goal repeated within 3 s (pub -t 3 -r 2): not a new goal
        self.goal = g
        self.goal_t = time.monotonic()
        self.hist.clear()
        self.base = None
        self.rev_t0 = None
        self.rev_blocked = False
        prev = self.state
        self.state = 'ACTIVE'
        self.record('NEW_GOAL', f'previous state {prev}')

    # ---- helpers ----
    def goal_dist(self):
        if self.goal is None or self.pose is None:
            return float('nan')
        return math.hypot(self.goal[0] - self.pose[0], self.goal[1] - self.pose[1])

    def record(self, event, detail=''):
        x, y, yaw = self.pose if self.pose else (float('nan'),) * 3
        gx, gy = self.goal if self.goal else (float('nan'),) * 2
        row = [f'{time.time():.2f}', event, self.a.mode, f'{x:.3f}', f'{y:.3f}', f'{math.degrees(yaw):.1f}',
               f'{gx:.2f}', f'{gy:.2f}', f'{self.goal_dist():.2f}', f'{self.cmd.linear.x:.3f}',
               f'{self.cmd.angular.z:.3f}', f'{self.meas[0]:.3f}', f'{self.meas[1]:.3f}', detail]
        self.log.writerow(row)
        self.logf.flush()
        msg = f'[{event}] pose ({x:.2f},{y:.2f}) goal ({gx:.2f},{gy:.2f}) dist {self.goal_dist():.2f} m | {detail}'
        if event in ('STUCK', 'SPIN', 'NO_PROGRESS'):
            self.events += 1
            self.get_logger().error(msg)
        else:
            self.get_logger().info(msg)

    def detect(self, now):
        a = self.a
        # compare with what was actually SENT to the wheels (after reverse limiter / watchdog / halt), not the raw policy output
        e_cmd = math.hypot(self.sent[0], self.sent[1] * FOOT_R)
        e_meas = math.hypot(self.meas[0], self.meas[1] * FOOT_R)
        x, y, yaw = self.pose
        self.hist.append((now, e_cmd, e_meas, x, y, yaw))
        while self.hist and now - self.hist[0][0] > max(a.loop_window, a.stuck_window) + 0.5:
            self.hist.popleft()
        # STUCK
        win = [h for h in self.hist if now - h[0] <= a.stuck_window]
        if win and now - self.hist[0][0] >= a.stuck_window - 0.05:
            mc = sum(h[1] for h in win) / len(win)
            mm = sum(h[2] for h in win) / len(win)
            if mc > a.stuck_min_cmd and mm < a.stuck_ratio * mc:
                return 'STUCK', f'commanded motion {mc:.2f} m/s, measured {mm:.2f} m/s over {a.stuck_window:.1f} s'
        # SPIN
        win = [h for h in self.hist if now - h[0] <= a.loop_window]
        if len(win) > 2 and now - self.hist[0][0] >= a.loop_window - 0.05:
            turned = sum(abs(wrap(win[i][5] - win[i - 1][5])) for i in range(1, len(win))) / (2 * math.pi)
            spread = max(math.hypot(h[3] - win[0][3], h[4] - win[0][4]) for h in win)
            if turned > a.spin_turns and spread < a.loop_radius:
                return 'SPIN', f'{turned:.1f} turns in {a.loop_window:.0f} s within {spread:.2f} m'
        # NO_PROGRESS
        if self.base is None or math.hypot(x - self.base[1], y - self.base[2]) > a.progress_radius:
            self.base = (now, x, y)
        elif now - self.base[0] > a.progress_time:
            return 'NO_PROGRESS', f'moved less than {a.progress_radius} m in {a.progress_time:.0f} s'
        return None, ''

    # ---- main loop ----
    def tick(self):
        now = time.monotonic()
        out = Twist()
        fresh = now - self.cmd_t < 0.6
        if self.state == 'ACTIVE' and self.pose is not None:
            if self.goal_dist() < self.a.arrive:
                self.state = 'IDLE'
                self.record('ARRIVED', f'{now - self.goal_t:.1f} s after the goal')
            else:
                ev, detail = self.detect(now)
                if ev:
                    self.record(ev, detail)
                    if self.a.mode == 'stop':
                        self.state = 'HALTED'
                        self.record('HALT', 'zero velocity until a new goal is sent')
                    else:
                        # monitor mode: re-arm so the same condition is logged again after a full window
                        self.hist.clear()
                        self.base = None
        if self.state != 'HALTED' and fresh:
            out.linear.x = self.cmd.linear.x
            out.angular.z = self.cmd.angular.z
            if self.a.reverse_limit:
                if out.linear.x < -0.05:
                    self.rev_t0 = self.rev_t0 or now
                    if self.a.max_reverse_time > 0 and now - self.rev_t0 > self.a.max_reverse_time and not self.rev_blocked:
                        self.rev_blocked = True
                        self.record('REVERSE_BLOCKED', f'reversing longer than {self.a.max_reverse_time} s')
                    out.linear.x = 0.0 if self.rev_blocked else max(out.linear.x, -self.a.max_reverse)
                else:
                    self.rev_t0 = None
                    self.rev_blocked = False
        self.pub.publish(out)  # always publish: this node owns the wheel command
        self.sent = (out.linear.x, out.angular.z)
        s = String()
        s.data = f'{self.state} events={self.events} goal_dist={self.goal_dist():.2f} cmd_fresh={fresh}'
        self.state_pub.publish(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['monitor', 'stop'], default='stop')
    ap.add_argument('--in_topic', default='/policy_cmd')
    ap.add_argument('--out_topic', default='/path_manager/path_manager_ros/nav_vel')
    ap.add_argument('--motion_topic', default='/ground_truth_odom')
    ap.add_argument('--arrive', type=float, default=0.75)
    ap.add_argument('--stuck_window', type=float, default=2.0)
    ap.add_argument('--stuck_min_cmd', type=float, default=0.15)
    ap.add_argument('--stuck_ratio', type=float, default=0.2)
    ap.add_argument('--loop_window', type=float, default=20.0)
    ap.add_argument('--spin_turns', type=float, default=2.0)
    ap.add_argument('--loop_radius', type=float, default=1.0)
    ap.add_argument('--progress_radius', type=float, default=0.5)
    ap.add_argument('--progress_time', type=float, default=10.0)  # Nav2 SimpleProgressChecker default
    ap.add_argument('--reverse_limit', type=lambda s: s.lower() in ('1', 'true', 'yes', 'on'), default=True)
    ap.add_argument('--max_reverse', type=float, default=0.3)
    ap.add_argument('--max_reverse_time', type=float, default=1.5)
    ap.add_argument('--log', default=os.path.expanduser(
        '~/.ros/sru_scoutmini/supervisor_events.csv'))
    a, _ = ap.parse_known_args()
    rclpy.init()
    n = Supervisor(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            n.pub.publish(Twist())
        except Exception:
            pass
        n.logf.close()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
