"""Republish the raw 32FC1 depth topic as a colormapped BGR8 image for easier
viewing. Fixed normalization range (0.25-10.0m) matches the clamp range used
by DepthNoise in training (depth_noise_encoder.py), so colors are stable
frame-to-frame instead of auto-stretching.

Usage:
    ros2 run ... or: python3 depth_colorizer.py
Then view /zed/zed_node/depth/depth_colored instead of the raw topic.
"""
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

MIN_DEPTH = 0.25
MAX_DEPTH = 10.0
SRC_TOPIC = "/zed/zed_node/depth/depth_registered"
DST_TOPIC = "/zed/zed_node/depth/depth_colored"

class DepthColorizer(Node):
    def __init__(self):
        super().__init__("depth_colorizer")
        self.pub = self.create_publisher(Image, DST_TOPIC, 1)
        self.sub = self.create_subscription(Image, SRC_TOPIC, self.cb, 1)
        self.get_logger().info(f"colorizing {SRC_TOPIC} -> {DST_TOPIC}")

    def cb(self, msg: Image):
        if msg.encoding not in ("32FC1", "16UC1"):
            self.get_logger().warn_once(f"unexpected depth encoding: {msg.encoding}")
        if msg.encoding == "32FC1":
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        else:  # 16UC1, millimeters
            depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) / 1000.0

        invalid = ~np.isfinite(depth) | (depth <= 0.0)
        depth = np.clip(depth, MIN_DEPTH, MAX_DEPTH)
        norm = ((depth - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH) * 255.0).astype(np.uint8)
        color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        color[invalid] = (0, 0, 0)  # invalid/no-return pixels shown black

        out = Image()
        out.header = msg.header
        out.height, out.width = msg.height, msg.width
        out.encoding = "bgr8"
        out.is_bigendian = 0
        out.step = msg.width * 3
        out.data = color.tobytes()
        self.pub.publish(out)

def main():
    rclpy.init()
    node = DepthColorizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == "__main__":
    main()
