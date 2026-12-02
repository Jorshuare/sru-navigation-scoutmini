"""Top-down height map of the Gazebo terrain mesh (max surface z per cell), plus a PNG.

World frame = mesh frame + (-10, -5) (the <include> pose in ISAACLAB_TRAIN.world); the robot
spawns at world (0, 0).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_dae import load

RES = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
OFF = np.array([-10.0, -5.0])


def rasterize(v, f, res):
    nx = int(np.ceil(v[:, 0].max() / res)) + 1
    ny = int(np.ceil(v[:, 1].max() / res)) + 1
    H = np.full((ny, nx), -np.inf)
    T = v[f]  # (n, 3, 3)
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    nz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]  # 2D cross = 2*signed area in xy
    keep = np.abs(nz) > 1e-9  # skip vertical faces (they have no xy area)
    T, nz = T[keep], nz[keep]
    lo = np.floor(T[:, :, :2].min(1) / res).astype(int)
    hi = np.ceil(T[:, :, :2].max(1) / res).astype(int)
    span = (hi - lo + 1)
    ncell = span[:, 0] * span[:, 1]
    for chunk in np.array_split(np.arange(len(T)), 64):
        rep = np.repeat(chunk, ncell[chunk])
        start = np.repeat(np.cumsum(ncell[chunk]) - ncell[chunk], ncell[chunk])
        k = np.arange(len(rep)) - start
        cx = lo[rep, 0] + k % span[rep, 0]
        cy = lo[rep, 1] + k // span[rep, 0]
        px, py = (cx + 0.5) * res, (cy + 0.5) * res
        a, b, c = T[rep, 0], T[rep, 1], T[rep, 2]
        d = nz[rep]
        w1 = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (py - a[:, 1]) * (c[:, 0] - a[:, 0])) / d
        w2 = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / d
        w0 = 1 - w1 - w2
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (cx < nx) & (cy < ny) & (cx >= 0) & (cy >= 0)
        z = w0 * a[:, 2] + w1 * b[:, 2] + w2 * c[:, 2]
        np.maximum.at(H, (cy[ins], cx[ins]), z[ins])
    return H


if __name__ == "__main__":
    v, f, _ = load()
    H = rasterize(v, f, RES)
    np.save("heightmap_%.2f.npy" % RES, H)
    Hp = np.where(np.isfinite(H), H, np.nan)
    ext = [OFF[0], OFF[0] + H.shape[1] * RES, OFF[1], OFF[1] + H.shape[0] * RES]
    fig, ax = plt.subplots(figsize=(6, 20))
    im = ax.imshow(Hp, origin="lower", extent=ext, cmap="terrain")
    ax.plot(0, 0, "r*", ms=12)
    ax.set_xlabel("world x [m]"); ax.set_ylabel("world y [m]")
    fig.colorbar(im, ax=ax, shrink=0.3, label="height [m]")
    fig.savefig("heightmap_full.png", dpi=80, bbox_inches="tight")
    print("grid", H.shape, "empty cells", (~np.isfinite(H)).sum())
