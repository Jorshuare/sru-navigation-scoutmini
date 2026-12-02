"""Mark staircase cells in the height map: runs of >= 4 consecutive rises of 0.05-0.2 m, each
within 0.5 m, along x or y (both directions)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = np.load("heightmap_0.10.npy")
H = np.where(np.isfinite(H), H, 0.0)
R, OX, OY = 0.1, -10.0, -5.0


def runs_1d(row):
    """Return mask of cells belonging to a staircase in a 1-D height profile."""
    m = np.zeros(len(row), bool)
    d = np.diff(row)
    idx = np.where((np.abs(d) > 0.05) & (np.abs(d) < 0.2))[0]
    if len(idx) == 0:
        return m
    # group step edges with the same sign whose gaps are <= 5 cells
    groups, cur = [], [idx[0]]
    for a in idx[1:]:
        if a - cur[-1] <= 5 and np.sign(d[a]) == np.sign(d[cur[-1]]):
            cur.append(a)
        else:
            groups.append(cur); cur = [a]
    groups.append(cur)
    for g in groups:
        if len(g) >= 4:
            m[g[0]:g[-1] + 2] = True
    return m


M = np.zeros(H.shape, bool)
for i in range(H.shape[0]):
    M[i] |= runs_1d(H[i])
for j in range(H.shape[1]):
    M[:, j] |= runs_1d(H[:, j])

np.save("stairs_mask.npy", M)
ys, xs = np.where(M)
print("stair cells", M.sum())
# bands
wy = OY + (ys + 0.5) * R
for lo, hi in [(-5, 55), (55, 112), (112, 178), (178, 240)]:
    s = (wy >= lo) & (wy < hi)
    print("world y %4d..%4d: %6d stair cells" % (lo, hi, s.sum()))

fig, ax = plt.subplots(figsize=(6, 20))
ax.imshow(H, origin="lower", extent=[OX, OX + H.shape[1] * R, OY, OY + H.shape[0] * R], cmap="gray")
ax.scatter(OX + (xs + 0.5) * R, OY + (ys + 0.5) * R, s=0.3, c="r")
ax.plot(0, 0, "c*", ms=12)
fig.savefig("stairs_mask.png", dpi=80, bbox_inches="tight")
