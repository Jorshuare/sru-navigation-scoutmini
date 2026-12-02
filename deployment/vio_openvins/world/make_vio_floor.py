"""Generate a visual-only textured floor for the first VIO pipeline test.

The Gazebo world (ISAACLAB_TRAIN) is plain grey, which gives VIO nothing to track. This
writes unique, non-repeating, high-contrast textures (multi-scale blobs + random marks)
and an SDF model of 10 m x 10 m visual-only tiles laid 2 mm above the floor.

Only the flat area south of y = 5 m is tiled: the world mesh has depressions (down to
-0.24 m) in y = 5..15 m, and a plane drawn over them would hide them from the policy's
depth camera. The tiles have no <collision>, so physics is unchanged.

Spawn into a running Gazebo (inside the ROS sandbox):
    ros2 run ros_gz_sim create -file <this folder>/vio_floor.sdf -name vio_floor
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "floor_textures")
TILE_M = 10.0
TEX_PX = 1024            # 1 cm per pixel on a 10 m tile
X_RANGE = (-36.0, 16.0)  # world x extent
Y_RANGE = (-26.0, 5.0)   # stop at y = 5 m (depressions beyond)
Z_TOP = 0.002
THICK = 0.001


def make_texture(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = np.zeros((TEX_PX, TEX_PX), np.float32)
    for scale_px, weight in ((256, 0.35), (64, 0.3), (16, 0.2), (4, 0.15)):
        n = rng.random((TEX_PX // scale_px + 2, TEX_PX // scale_px + 2)).astype(np.float32)
        layer = Image.fromarray((n * 255).astype(np.uint8)).resize(
            (TEX_PX + 2 * scale_px, TEX_PX + 2 * scale_px), Image.BICUBIC)
        layer = np.asarray(layer, np.float32)[scale_px:scale_px + TEX_PX, scale_px:scale_px + TEX_PX] / 255.0
        img += weight * layer
    img = (img - img.min()) / (img.max() - img.min())
    pil = Image.fromarray((img * 200 + 30).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(pil)
    for _ in range(120):  # random marks: corners and edges for feature trackers
        x, y = rng.integers(0, TEX_PX, 2)
        w, h = rng.integers(8, 90, 2)
        shade = int(rng.choice([rng.integers(0, 60), rng.integers(190, 256)]))
        color = (shade, shade, shade)
        kind = rng.integers(0, 3)
        if kind == 0:
            draw.rectangle([x, y, x + w, y + h], fill=color)
        elif kind == 1:
            draw.ellipse([x, y, x + w, y + h], fill=color)
        else:
            draw.line([x, y, x + w * 3, y + h * 3], fill=color, width=int(rng.integers(2, 8)))
    return pil.filter(ImageFilter.GaussianBlur(0.6))


def main():
    os.makedirs(TEX_DIR, exist_ok=True)
    xs = np.arange(X_RANGE[0] + TILE_M / 2, X_RANGE[1], TILE_M)
    ys = np.arange(Y_RANGE[0] + TILE_M / 2, Y_RANGE[1], TILE_M)
    visuals = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            # last row/column may overhang the range; trim the tile to fit
            sx = min(TILE_M, X_RANGE[1] - (x - TILE_M / 2))
            sy = min(TILE_M, Y_RANGE[1] - (y - TILE_M / 2))
            cx, cy = x - TILE_M / 2 + sx / 2, y - TILE_M / 2 + sy / 2
            name = f"tile_{i:02d}_{j:02d}"
            path = os.path.join(TEX_DIR, name + ".jpg")
            make_texture(seed=1000 * i + j).save(path, quality=92)
            visuals.append(f"""      <visual name="{name}">
        <pose>{cx:.3f} {cy:.3f} {Z_TOP - THICK / 2:.4f} 0 0 0</pose>
        <geometry><box><size>{sx:.3f} {sy:.3f} {THICK}</size></box></geometry>
        <material>
          <diffuse>1 1 1 1</diffuse>
          <pbr><metal><albedo_map>{path}</albedo_map><roughness>1.0</roughness><metalness>0.0</metalness></metal></pbr>
        </material>
      </visual>""")
    sdf = f"""<?xml version="1.0"?>
<sdf version="1.10">
  <model name="vio_floor">
    <static>true</static>
    <link name="link">
{chr(10).join(visuals)}
    </link>
  </model>
</sdf>
"""
    out = os.path.join(HERE, "vio_floor.sdf")
    open(out, "w").write(sdf)
    print(f"{len(visuals)} tiles -> {out}")


if __name__ == "__main__":
    main()
