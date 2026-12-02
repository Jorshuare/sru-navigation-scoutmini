"""Record OpenVINS (/ov_msckf/odomimu) and Gazebo ground truth (/ground_truth_odom) together
on simulation time, then report the trajectory error.

Run inside the ROS sandbox:
    bash sb.sh 'python3 deployment/vio_openvins/scripts/compare_vio_gt.py [--sim-seconds 60] [--out DIR]'
Drive the robot while it records. Press Ctrl+C to stop early; it still analyses what it has.

Method
 - VIO pose is the IMU/camera pose; it is moved to the base_link position with the real
   base_link->camera lever arm (read from /tf_static), so turning in place isn't counted as error.
 - Ground truth is interpolated to the VIO timestamps (both are simulation time).
 - VIO starts in its own frame, so the two trajectories are aligned with one rigid 2D transform
   (rotation + translation, no scale) fitted over the whole run, then ATE RMSE is reported.
   Also reported: path length, final error, drift as % of path, and yaw error.
 - If VIO's scale were wrong, a rigid alignment would hide it, so a scale-aware fit is
   reported separately.
"""
import argparse, os, time, csv
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return np.arctan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


def quat_to_R(q):  # x y z w
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Rec(Node):
    def __init__(self):
        super().__init__("compare_vio_gt")
        self.vio, self.gt = [], []
        self.create_subscription(Odometry, "/ov_msckf/odomimu", lambda m: self.vio.append(self.row(m)), 50)
        self.create_subscription(Odometry, "/ground_truth_odom", lambda m: self.gt.append(self.row(m)), 200)
        self.tfbuf = Buffer(); self.tfl = TransformListener(self.tfbuf, self)

    @staticmethod
    def row(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        return [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w]


def umeyama2d(src, dst, with_scale=False):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    d = np.sign(np.linalg.det(U @ Vt)); E = np.diag([1, d])
    R = U @ E @ Vt
    s = (sig * np.array([1, d])).sum() / (S ** 2).sum() * len(src) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-seconds", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rclpy.init(); n = Rec()
    t_wall = time.time(); first = last = None
    print("recording... (Ctrl+C to stop early)", flush=True)
    try:
        while True:
            rclpy.spin_once(n, timeout_sec=0.1)
            if n.vio:
                first = first or n.vio[0][0]; last = n.vio[-1][0]
                if last - first >= a.sim_seconds: break
            if time.time() - t_wall > 20 and not n.vio:
                print("no /ov_msckf/odomimu messages after 20 s: is OpenVINS running and initialised (robot moved)?")
                break
    except KeyboardInterrupt:
        pass

    lever = np.array([0.06, 0.0, 0.0]); src = "default (0.06, 0, 0)"
    try:
        tr = n.tfbuf.lookup_transform("base_link", "zed_x_camera", rclpy.time.Time())
        t = tr.transform.translation; lever = np.array([t.x, t.y, t.z]); src = "from /tf_static"
    except Exception:
        pass
    print(f"lever arm base_link->camera: {lever.round(3)} ({src})")

    V, G = np.array(n.vio), np.array(n.gt)
    if len(V) < 10 or len(G) < 10:
        print(f"too little data: vio {len(V)}, gt {len(G)}"); return
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", time.strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    np.savetxt(os.path.join(out, "vio_raw.csv"), V, delimiter=",", header="t,x,y,z,qx,qy,qz,qw")
    np.savetxt(os.path.join(out, "gt_raw.csv"), G, delimiter=",", header="t,x,y,z,qx,qy,qz,qw")

    # VIO IMU position -> base_link position (remove lever arm using VIO's own orientation)
    vb = np.array([r[1:4] - quat_to_R(r[4:8]) @ lever for r in V])
    vyaw = np.array([yaw_of(r[4:8]) for r in V])
    # ground truth at VIO timestamps
    ok = (V[:, 0] >= G[0, 0]) & (V[:, 0] <= G[-1, 0])
    tv = V[ok, 0]; vb = vb[ok]; vyaw = vyaw[ok]
    gx = np.interp(tv, G[:, 0], G[:, 1]); gy = np.interp(tv, G[:, 0], G[:, 2])
    gyaw_all = np.unwrap([yaw_of(r[4:8]) for r in G]); gyaw = np.interp(tv, G[:, 0], gyaw_all)
    P = vb[:, :2]; Q = np.stack([gx, gy], 1)
    path = np.sum(np.linalg.norm(np.diff(Q, axis=0), axis=1))
    print(f"\nsamples {len(tv)}  | sim time {tv[-1]-tv[0]:.1f} s | ground-truth path length {path:.2f} m")
    if path < 0.5:
        print("ground-truth path < 0.5 m: robot barely moved, so error numbers are not meaningful. Drive further.")
    s, R, t = umeyama2d(P, Q)
    A = (R @ P.T).T + t
    err = np.linalg.norm(A - Q, axis=1)
    print(f"ATE RMSE (rigid 2D alignment)   {np.sqrt((err**2).mean()):.3f} m   max {err.max():.3f} m   final {err[-1]:.3f} m")
    if path > 0.5:
        print(f"final error / path length       {100*err[-1]/path:.1f} %")
    s2, R2, t2 = umeyama2d(P, Q, with_scale=True)
    print(f"fitted scale (1.00 = correct)   {s2:.3f}")
    dyaw = np.unwrap(vyaw - gyaw); dyaw -= dyaw[0]
    print(f"yaw drift vs ground truth       {np.degrees(dyaw[-1]):+.1f} deg at end, max |{np.degrees(np.abs(dyaw).max()):.1f}| deg")
    np.savetxt(os.path.join(out, "aligned.csv"), np.column_stack([tv, A, Q, err]), delimiter=",", header="t,vio_x,vio_y,gt_x,gt_y,err")
    print(f"\nsaved to {os.path.abspath(out)}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
