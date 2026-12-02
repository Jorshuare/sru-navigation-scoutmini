"""Save one frame of a sensor_msgs/Image topic as PNG and print a feature count (FAST, like OpenVINS uses).
    python3 save_camera_frame.py /zed/left/image_raw out.png      (2026-11-03, VIO texture check)"""
import sys
import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import Image

rclpy.init()
n = rclpy.create_node("save_camera_frame")
got = []
n.create_subscription(Image, sys.argv[1], lambda m: got.append(m), 1)
while not got:
    rclpy.spin_once(n, timeout_sec=0.5)
m = got[0]
img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
cv2.imwrite(sys.argv[2], cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if m.encoding.lower().startswith("rgb") else img)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.shape[2] == 3 else img[:, :, 0]
kp = cv2.FastFeatureDetector_create(20).detect(gray)
print("saved %s (%dx%d %s), FAST features at threshold 20: %d" % (sys.argv[2], m.width, m.height, m.encoding, len(kp)))
