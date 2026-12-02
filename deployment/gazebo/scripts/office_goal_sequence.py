"""Send office goals one at a time; never teleport the rover.

Run in the ROS Jazzy container with Gazebo and the navigation controller up.
Arrival matches the controller's 0.75 m XY threshold. Time limits use simulation
time from ground-truth odometry; a wall-clock watchdog catches missing odometry.
On timeout/interruption, request a stop by setting the goal to the current pose.
This relies on the navigation controller; it is not an emergency-stop system.
"""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

GOALS = [(12.5, -6.5), (1.0, -10.0), (6.0, -5.5), (7.3, -9.6)]


class OfficeSequence(Node):
    def __init__(self, args):
        super().__init__('office_goal_sequence')
        self.args = args
        self.position = None
        self.sim_time = None
        self.last_odom = None
        self.publisher = self.create_publisher(PoseStamped, '/goal_pose', 1)
        self.subscription = self.create_subscription(
            Odometry, '/ground_truth_odom', self.on_odom, qos_profile_sensor_data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        self.file = args.output.open('x', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['lap', 'leg', 'goal_x', 'goal_y', 'outcome',
                              'sim_seconds', 'final_distance_m'])
        self.file.flush()

    def on_odom(self, msg):
        p = msg.pose.pose.position
        if not all(math.isfinite(v) for v in (p.x, p.y)):
            return
        self.position = (p.x, p.y)
        self.sim_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.last_odom = time.monotonic()

    def goal(self, xy):
        msg = PoseStamped()
        msg.header.frame_id = 'ground_truth_odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = map(float, xy)
        msg.pose.orientation.w = 1.0
        self.publisher.publish(msg)

    def request_stop(self):
        if self.position is not None and rclpy.ok():
            # Replacing the old goal makes the existing controller command zero.
            for _ in range(3):
                self.goal(self.position)
                rclpy.spin_once(self, timeout_sec=0.1)

    def run(self):
        self.get_logger().info('Waiting for ground-truth odometry and a goal subscriber...')
        deadline = time.monotonic() + 30
        while self.position is None or self.publisher.get_subscription_count() == 0:
            if time.monotonic() > deadline:
                raise RuntimeError('No odometry/controller within 30 s. Start Gazebo and the controller first.')
            rclpy.spin_once(self, timeout_sec=.1)
        lap = 0
        while self.args.laps == 0 or lap < self.args.laps:
            lap += 1
            for leg, target in enumerate(GOALS, 1):
                started = self.sim_time
                self.get_logger().info(f'Lap {lap}, leg {leg}: goal {target}')
                self.goal(target)
                outcome = None
                # Allow the controller time to receive the target before advancing.
                sent_at = time.monotonic()
                while outcome is None:
                    rclpy.spin_once(self, timeout_sec=.1)
                    elapsed = self.sim_time - started
                    distance = math.dist(self.position, target)
                    if time.monotonic() - self.last_odom > 5:
                        outcome = 'odometry_lost'
                    elif elapsed < -.1:
                        outcome = 'simulation_reset'
                    elif distance <= .75 and time.monotonic() - sent_at >= .5:
                        outcome = 'reached'
                    elif elapsed >= self.args.timeout:
                        outcome = 'timeout'
                self.writer.writerow([lap, leg, *target, outcome,
                                      round(elapsed, 3), round(distance, 3)])
                self.file.flush()
                self.get_logger().info(f'{outcome}: {elapsed:.1f} simulation seconds; distance {distance:.2f} m')
                if outcome != 'reached':
                    self.request_stop()
                    self.get_logger().warning('Sequence stopped; inspect the rover before continuing.')
                    return
        self.request_stop()
        self.get_logger().info(f'Circuit complete. Results: {self.args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--laps', type=int, default=1, help='Circuits; 0 repeats until Ctrl+C')
    parser.add_argument('--timeout', type=float, default=120, help='Simulation seconds per leg')
    parser.add_argument('--output', type=Path, default=Path.home() / 'office_test_recordings' /
                        f'office_circuit_{datetime.now():%Y%m%d_%H%M%S}.csv')
    args = parser.parse_args()
    if args.laps < 0 or args.timeout <= 0:
        parser.error('laps must be >= 0 and timeout must be > 0')
    # Keep ROS alive during KeyboardInterrupt so we can replace the old target.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = OfficeSequence(args)
    try:
        node.run()
    except KeyboardInterrupt:
        node.request_stop()
    except RuntimeError as exc:
        node.request_stop()
        node.get_logger().error(str(exc))
    finally:
        node.file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
