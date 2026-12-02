"""Find staircase vertices in ISAACLAB_TRAIN.dae and (optionally) write a copy with them lowered to z=0.

Stair vertex: z is one of the stair levels 0.2/0.4/0.6/0.8 m (exact to 1 mm), and it belongs to a
4-connected group of such grid points that spans >= 2 levels and >= MIN_PTS points. Platform tops
(1.0 m) and ordinary blocks (non-stair heights) are never moved. Faces left with zero area after the
move are dropped; vertex normals of moved vertices are recomputed.

usage: python flatten_stairs.py            -> report + preview PNG only
       python flatten_stairs.py OUT.dae    -> also write the edited mesh
"""
import re
import sys
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_dae import load, DAE

LEVELS = np.array([0.2, 0.4, 0.6, 0.8])
MIN_PTS = 20
R = 0.1
OFF = np.array([-10.0, -5.0])

v, f, txt = load()
gi = np.round(v[:, :2] / R).astype(int)
assert np.allclose(gi * R, v[:, :2], atol=1e-4), "vertices are not on the 0.1 m grid"
lvl = np.full(len(v), -1)
for k, L in enumerate(LEVELS):
    lvl[np.abs(v[:, 2] - L) < 1e-3] = k
cand = lvl >= 0

nx, ny = gi[:, 0].max() + 1, gi[:, 1].max() + 1
G = np.zeros((ny, nx), bool)
G[gi[cand, 1], gi[cand, 0]] = True
lab, n = ndimage.label(G)  # 4-connectivity
vlab = np.where(cand, lab[gi[:, 1], gi[:, 0]], 0)

move = np.zeros(len(v), bool)
groups = []
for c in range(1, n + 1):
    sel = vlab == c
    pts = (lab == c).sum()
    nl = len(np.unique(lvl[sel]))
    if nl >= 2 and pts >= MIN_PTS:
        move |= sel
        xy = v[sel, :2] + OFF
        groups.append((xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max(), nl, v[sel, 2].max()))
print("stair groups:", len(groups), " vertices to lower:", move.sum())
for band, lo, hi in [("spawn blocks", -5, 55), ("scattered", 55, 112), ("platforms", 112, 178), ("pits", 178, 240)]:
    g = [x for x in groups if lo <= x[2] < hi]
    print("  %-12s %3d groups" % (band, len(g)))

# preview: original height map with moved vertices in red
H = np.load("heightmap_0.10.npy"); H = np.where(np.isfinite(H), H, 0)
for name, (x0, x1, y0, y1) in {"preview_spawn.png": (-10, 50, -5, 55), "preview_full.png": (-10, 50, -5, 236)}.items():
    fs = (12, 12) if "spawn" in name else (6, 20)
    fig, ax = plt.subplots(figsize=fs)
    ax.imshow(H, origin="lower", extent=[OFF[0], OFF[0] + H.shape[1] * R, OFF[1], OFF[1] + H.shape[0] * R], cmap="gray")
    m = move & (v[:, 0] + OFF[0] >= x0) & (v[:, 0] + OFF[0] <= x1) & (v[:, 1] + OFF[1] >= y0) & (v[:, 1] + OFF[1] <= y1)
    ax.scatter(v[m, 0] + OFF[0], v[m, 1] + OFF[1], s=0.5 if "spawn" in name else 0.2, c="r")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.plot(0, 0, "c*", ms=12)
    ax.set_title("red = stair vertices lowered to the floor")
    fig.savefig(name, dpi=70, bbox_inches="tight")

if len(sys.argv) > 1:
    out = sys.argv[1]
    v2 = v.copy()
    v2[move, 2] = 0.0
    T = v2[f]
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    touched = move[f].any(1)
    drop = touched & (area < 1e-9)
    print("faces dropped (zero area after the move):", drop.sum(), "of", len(f))
    # recompute normals of moved vertices from their remaining faces (area-weighted)
    keepf = ~drop
    # normal index == vertex index in this file; check
    tri = re.search(r'(<triangles count=")(\d+)("[^>]*>.*?<p>)([^<]*)(</p>)', txt, re.S)
    p = np.array(tri.group(4).split(), dtype=np.int64).reshape(-1, 3, 2)
    assert (p[:, :, 0] == p[:, :, 1]).all(), "normal index differs from vertex index"
    na = re.search(r'(<float_array count="\d+" id="normals-array-array">)([^<]*)(</float_array>)', txt)
    nrm = np.array(na.group(2).split(), dtype=np.float64).reshape(-1, 3)
    acc = np.zeros_like(nrm)
    for k in range(3):
        np.add.at(acc, f[keepf, k], cr[keepf])
    mv = np.where(move)[0]
    ln = np.linalg.norm(acc[mv], axis=1, keepdims=True)
    nrm[mv] = np.where(ln > 0, acc[mv] / np.maximum(ln, 1e-12), np.array([0, 0, 1.0]))
    p2 = p[keepf]
    fmt = lambda a: " ".join("%.6g" % x for x in a.ravel())
    va = re.search(r'(<float_array count="\d+" id="verts-array-array">)([^<]*)(</float_array>)', txt)
    new = txt[:va.start(2)] + fmt(v2) + txt[va.end(2):]
    na = re.search(r'(<float_array count="\d+" id="normals-array-array">)([^<]*)(</float_array>)', new)
    new = new[:na.start(2)] + fmt(nrm) + new[na.end(2):]
    tri = re.search(r'(<triangles count=")(\d+)("[^>]*>.*?<p>)([^<]*)(</p>)', new, re.S)
    new = new[:tri.start(2)] + str(len(p2)) + new[tri.end(2):tri.start(4)] + " ".join(map(str, p2.ravel())) + new[tri.end(4):]
    open(out, "w").write(new)
    np.save("moved_vertices.npy", np.where(move)[0])
    print("wrote", out)
