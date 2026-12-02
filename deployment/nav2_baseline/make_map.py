"""Nav2 map (PGM + YAML) from a world's collision occupancy grid (2026-11-14).
The grid (occ[y, x], origin lo, resolution res) is the top-down footprint of every collision shape between 0.05 and
0.50 m height (deployment_adaptation: office_map.py / map_d12.py). Map frame = Gazebo world frame. This gives Nav2 a
perfect prior map (the best case for the map-based baseline).
    python make_map.py maps/office_doors12_occ.npz maps/office_doors12
"""
import sys
import numpy as np
z = np.load(sys.argv[1]); occ, lo, res = z["occ"], z["lo"], float(z["res"]); out = sys.argv[2]
img = np.where(occ, 0, 254).astype(np.uint8)[::-1]  # PGM row 0 = top = largest y
with open(out + ".pgm", "wb") as f:
    f.write(b"P5\n%d %d\n255\n" % (img.shape[1], img.shape[0])); f.write(img.tobytes())
with open(out + ".yaml", "w") as f:
    f.write("image: %s.pgm\nmode: trinary\nresolution: %.3f\norigin: [%.3f, %.3f, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"
            % (out.split("/")[-1], res, lo[0], lo[1]))
print(out, img.shape, "occupied %.1f%%" % (occ.mean() * 100), "origin", lo, "res", res)
