"""Offline compatibility conversion and geometric goal checks for PAL Small Office.

Preserves source geometry, layout and collision surface settings. Does not launch Gazebo.
"""
from pathlib import Path
import copy
import csv
import hashlib
import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import trimesh

OUT = Path(__file__).resolve().parent
SOURCE = OUT / "source/small_office.world"
WORLD = OUT / "pal_small_office_scout.sdf"
LO, HI, RES = np.array([-6., -14.]), np.array([6., 3.]), .025


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(element):
    return ET.canonicalize(ET.tostring(element, encoding="unicode"), strip_text=True)


def geometry_signature(world):
    result = []
    for model in world.findall("model"):
        for link in model.findall("link"):
            for collision in link.findall("collision"):
                result.append((model.get("name"), model.findtext("pose", ""),
                    link.get("name"), link.findtext("pose", ""),
                    collision.get("name"), collision.findtext("pose", ""),
                    canonical(collision.find("geometry")),
                    canonical(collision.find("surface")) if collision.find("surface") is not None else None))
    return result


def transform(text):
    values = list(map(float, (text or "0 0 0 0 0 0").split()))
    return trimesh.transformations.compose_matrix(translate=values[:3], angles=values[3:])


def convert():
    tree = ET.parse(SOURCE)
    root, source_world = tree.getroot(), tree.getroot().find("world")
    signature = geometry_signature(source_world)
    root.set("version", "1.9")
    source_world.set("name", "pal_small_office")
    old_physics = source_world.find("physics")
    gravity = old_physics.findtext("gravity", "0 0 -9.81")
    source_world.remove(old_physics)
    physics = ET.SubElement(source_world, "physics", name="1ms", type="ignored")
    ET.SubElement(physics, "max_step_size").text = "0.001"
    ET.SubElement(physics, "real_time_factor").text = "1.0"
    ET.SubElement(source_world, "gravity").text = gravity
    # All source models are static: obsolete velocity-decay fields have no effect here.
    removed_decay = 0
    for parent in source_world.iter():
        for child in list(parent):
            if child.tag == "velocity_decay":
                parent.remove(child)
                removed_decay += 1
    colors = {"Gazebo/Grey": ".6 .6 .6 1", "Gazebo/Wood": ".65 .46 .28 1"}
    converted_materials = 0
    renamed_visuals = 0
    # Modern SDF requires distinct names for collisions and visuals in a link.
    for link in source_world.findall(".//link"):
        used = {child.get("name") for child in link if child.tag != "visual" and child.get("name")}
        for visual in link.findall("visual"):
            original_name = visual.get("name")
            name = original_name
            while name in used:
                name = "render_" + name
            if name != original_name:
                visual.set("name", name)
                renamed_visuals += 1
            used.add(name)
    for material in source_world.findall(".//visual/material"):
        script = material.find("script")
        if script is not None:
            color = colors[script.findtext("name")]
            material.remove(script)
            ET.SubElement(material, "ambient").text = color
            ET.SubElement(material, "diffuse").text = color
            converted_materials += 1
    for name, filename in [("Physics", "physics"), ("UserCommands", "user-commands"),
                           ("SceneBroadcaster", "scene-broadcaster"), ("Contact", "contact")]:
        ET.SubElement(source_world, "plugin", filename=f"gz-sim-{filename}-system",
                      name=f"gz::sim::systems::{name}")
    assert all(m.findtext("static") in {"1", "true"} for m in source_world.findall("model"))
    assert geometry_signature(source_world) == signature, "Source collision geometry or surfaces changed"
    assert not source_world.findall(".//uri"), "Unexpected external resource dependency"
    ET.indent(tree, space="  ")
    tree.write(WORLD, encoding="utf-8", xml_declaration=True)
    return source_world, dict(source_sha256=digest(SOURCE), converted_world_sha256=digest(WORLD),
                             source_collision_geometry_and_surface_settings_preserved=True,
                             source_static_models=len(source_world.findall("model")), collision_shapes=len(signature),
                             legacy_materials_converted=converted_materials, obsolete_decay_fields_removed=removed_decay,
                             duplicate_visual_names_renamed=renamed_visuals)


def make_map(world):
    shape = tuple((np.ceil((HI-LO)/RES).astype(int)+1)[::-1])
    blocked = np.zeros(shape, np.uint8)
    for model in world.findall("model"):
        tm = transform(model.findtext("pose"))
        for link in model.findall("link"):
            tl = tm @ transform(link.findtext("pose"))
            for collision in link.findall("collision"):
                g = collision.find("geometry")[0]
                if g.tag == "plane":
                    continue
                if g.tag == "box":
                    mesh = trimesh.creation.box(extents=list(map(float, g.findtext("size").split())))
                elif g.tag == "cylinder":
                    mesh = trimesh.creation.cylinder(radius=float(g.findtext("radius")), height=float(g.findtext("length")))
                else:
                    raise ValueError(f"Unsupported shape: {g.tag}")
                mesh.apply_transform(tl @ transform(collision.findtext("pose")))
                if mesh.vertices[:, 2].max()>.05 and mesh.vertices[:, 2].min()<.50:
                    points = np.round((mesh.vertices[:, :2]-LO)/RES).astype(np.int32)
                    cv2.fillConvexPoly(blocked, cv2.convexHull(points), 1)
    iy, ix = np.indices(shape)
    x, y = LO[0]+ix*RES, LO[1]+iy*RES
    interior = (x>-4.9) & (x<4.9) & (y>-12.9) & (y<1.9)
    floor = ~blocked.astype(bool) & interior
    clearance = distance_transform_edt(floor)*RES
    safe = clearance>=.45
    candidates = safe & (x>-3) & (x<-1) & (y>-.9) & (y<.8)
    assert candidates.any()
    start_cell = np.unravel_index(np.argmax(np.where(candidates, clearance, -1)), shape)
    ids = np.arange(safe.size).reshape(shape)
    sources, destinations, weights = [], [], []
    h, w = shape
    for di,dj in [(1,0),(0,1),(1,1),(1,-1)]:
        a=(slice(0,h-di),slice(max(0,-dj),w-max(0,dj)))
        b=(slice(di,h),slice(max(0,dj),w-max(0,-dj)))
        ok=safe[a]&safe[b]
        if di and dj:
            ok &= safe[a[0],b[1]] & safe[b[0],a[1]]
        sources.append(ids[a][ok]);destinations.append(ids[b][ok]);weights.append(np.full(ok.sum(),RES*np.hypot(di,dj)))
    src,dst,wt=map(np.concatenate,(sources,destinations,weights))
    graph=csr_matrix((np.r_[wt,wt],(np.r_[src,dst],np.r_[dst,src])),shape=(safe.size,safe.size))
    distance=dijkstra(graph,directed=False,indices=ids[start_cell]).reshape(shape)
    start = np.array([x[start_cell],y[start_cell]])
    goals=[]
    for number,(lower,upper,zone) in enumerate([(3.,5.,y>-2.2),(6.,8.,y<-3.8),(9.,12.,y<-5.)],1):
        eligible=(distance>=lower)&(distance<=upper)&(clearance>=.8)&zone
        assert eligible.any(), f"No geometrically valid goal in route band {lower,upper}"
        # Select clear, central space, rather than a target immediately beside an obstacle.
        score=np.where(eligible,clearance-.08*np.abs(distance-(lower+upper)/2),-np.inf)
        c=np.unravel_index(np.argmax(score),shape)
        goals.append(dict(number=number,x=round(float(x[c]),3),y=round(float(y[c]),3),
                          straight_distance_m=round(float(np.linalg.norm([x[c]-start[0],y[c]-start[1]])),2),
                          geometric_route_m=round(float(distance[c]),2),centre_clearance_m=round(float(clearance[c]),3)))
    np.savez_compressed(OUT/"small_office_collision_map.npz",blocked=blocked,floor=interior,clearance=clearance,lo=LO,res=RES)
    rgb=np.full((*shape,3),.93);rgb[interior]=1.;rgb[blocked.astype(bool)]=[.23,.25,.28]
    fig,ax=plt.subplots(figsize=(8,10))
    extent=[LO[0]-RES/2,LO[0]+(shape[1]-.5)*RES,LO[1]-RES/2,LO[1]+(shape[0]-.5)*RES]
    ax.imshow(rgb,origin="lower",extent=extent,interpolation="nearest")
    ax.scatter(*start,marker="s",s=80,c="#0072B2",label=f"Start ({start[0]:.2f}, {start[1]:.2f}), yaw -90°")
    for goal in goals:
        ax.scatter(goal["x"],goal["y"],marker="*",s=180,c="#CC3311")
        ax.annotate(f"G{goal['number']} ({goal['x']:g}, {goal['y']:g})\nroute {goal['geometric_route_m']:.1f} m",
                    (goal["x"],goal["y"]),xytext=(8,8),textcoords="offset points",fontsize=9,
                    bbox=dict(facecolor="white",alpha=.9,edgecolor="none"))
    ax.set(xlabel="World x (m)",ylabel="World y (m)",aspect="equal",xlim=(-5.5,5.5),ylim=(-13.5,2.5),
           title="PAL Robotics Small Office\nSource layout preserved; geometrically checked test goals")
    ax.grid(alpha=.2);ax.legend(loc="lower left",fontsize=8)
    fig.tight_layout()
    for fmt in ["png","pdf"]:
        fig.savefig(OUT/f"small_office_test_plan.{fmt}",dpi=180,bbox_inches="tight")
    plt.close(fig)
    return dict(start_xy=[round(float(v),3) for v in start],start_yaw_rad=-1.5708,
                start_centre_clearance_m=round(float(clearance[start_cell]),3),goals=goals,
                original_opening_width_m=2.,route_check_clearance_radius_m=.45,
                limit="Static geometric connectivity with a 0.45 m circle; no driving-policy performance has been tested.")


def main():
    world,manifest=convert()
    manifest.update(make_map(world))
    manifest["source_url"]="https://github.com/pal-robotics/pal_gazebo_worlds/blob/humble-devel/worlds/small_office.world"
    manifest["new_world_loaded_in_gazebo"]=False
    (OUT/"world_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    x,y=manifest["start_xy"]
    command=("#!/usr/bin/env bash\nset -eo pipefail\n"
             "# Run inside the existing ROS Jazzy sandbox. This starts Gazebo, not a policy.\n"
             "# Supply the same acceleration launch arguments used for the previous D office test.\n"
             "source /opt/ros/jazzy/setup.bash\nsource $HOME/sru_ws/install/setup.bash\n"
             "exec ros2 launch scout_description scout_gazebo.launch.py \\\n"
             f"  world_file:={WORLD} \\\n"
             f"  vio_sensors:=false x:={x} y:={y} yaw:=-1.5708 \"$@\"\n")
    (OUT/"launch_small_office.sh").write_text(command)
    (OUT/"README.md").write_text(f"""# PAL Robotics Small Office: independent test environment

Source: {manifest['source_url']} (Apache-2.0; original file, license and hashes in `source/`).
This is a different vendor layout, not another modification of Husarion's office.
Room envelope: 10 x 15 m, two main spaces separated by a 2.0 m opening,
with tables, cabinets and bookshelves. Geometry, furniture locations,
opening width and collision surface properties are preserved from the source.

Compatibility changes: modern Gazebo system plugins, SDF 1.9, world-level gravity,
existing 1 ms step, explicit grey/wood colours instead of Classic material scripts,
removal of obsolete velocity-decay fields on the entirely static source models,
and unique visual names where the Classic source shared collision/visual names.
No external meshes or downloadable model dependencies are needed.

Open `small_office_test_plan.png` first. `world_manifest.json` lists checked goals.
Start: ({x}, {y}), yaw -90 degrees. Goals are connected through free floor
with a 0.45 m centre-clearance radius; this is geometry checking, not a policy result.
The plan is only for selecting valid test positions; it is NOT an input to policy D.

When ready, stop the previous controller/world yourself, then inside the ROS sandbox:

```bash
bash {OUT/'launch_small_office.sh'}
```

The world script uses the Scout launch defaults unless you append acceleration
arguments. To compare with the previous office, append the same actual
`accel_limits`, `lin_accel` and `ang_accel` arguments used there. Robot acceleration
settings from that GUI launch are not established by the saved D controller log.

In a SECOND ROS sandbox terminal, start D:

```bash
bash {OUT/'start_D.sh'}
```

This uses forward 1.2 m/s, reverse 0.3 m/s, angular 2.523 rad/s and no command filter.
The supervisor is in monitor mode, with the reverse-speed cap and no reverse-duration
limit, matching the previous D controller configuration.

In a THIRD ROS sandbox terminal, copy ONE goal command from `GOALS.txt`.
Goals 2 and 3 enter the other room. The listed route lengths assume the initial
spawn. Publishing the next goal does not reset or teleport the rover.

For optional recording, run this in another ROS sandbox terminal BEFORE the goal:

```bash
python3 track_logger.py
```

The logger prints its output CSV path; Ctrl-C stops recording, not the rover.

Do not run the old office benchmark here:
it teleports to the old spawn, references the old world and publishes the old goals.
Use the new goals from this folder instead, in `ground_truth_odom`.

This preparation did not start Gazebo, a controller, a benchmark or training.
SDF syntax validation and runtime checks, if performed later, are recorded separately.
""")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
