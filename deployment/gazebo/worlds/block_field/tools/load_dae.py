"""Load ISAACLAB_TRAIN.dae (single geometry, triangles with VERTEX+NORMAL inputs) into numpy."""
import re
import sys
import numpy as np

import os
DAE = os.environ.get("ISAACLAB_TRAIN_DAE", os.path.expanduser("~/sru_ws/src/sru-robot-deployment/b2w_sim/b2w_sim_worlds/models/ISAACLAB_TRAIN/meshes/ISAACLAB_TRAIN.dae"))


def load(path=DAE):
    txt = open(path).read()
    va = re.search(r'<float_array count="(\d+)" id="verts-array-array">([^<]*)</float_array>', txt)
    verts = np.array(va.group(2).split(), dtype=np.float64).reshape(-1, 3)
    assert verts.shape[0] * 3 == int(va.group(1))
    tri = re.search(r'<triangles count="(\d+)"[^>]*>.*?<p>([^<]*)</p>', txt, re.S)
    p = np.array(tri.group(2).split(), dtype=np.int64).reshape(-1, 3, 2)  # (tri, corner, [vertex, normal])
    faces = p[:, :, 0]
    assert faces.shape[0] == int(tri.group(1))
    return verts, faces, txt


if __name__ == "__main__":
    v, f, txt = load()
    print("verts", v.shape, "faces", f.shape)
    for i, a in enumerate("xyz"):
        print(a, "min %.3f max %.3f" % (v[:, i].min(), v[:, i].max()))
    m = re.search(r"<matrix[^>]*>([^<]*)</matrix>", txt)
    print("node matrix:", m.group(1) if m else None)
