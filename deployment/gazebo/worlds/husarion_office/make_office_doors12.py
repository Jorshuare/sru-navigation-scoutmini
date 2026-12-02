"""Furnished Husarion office with EVERY doorway widened to a 1.2 m wall gap (2026-11-12).

Source: husarion_office_scout.sdf (the original furnished office used for the 3/21 test).
Only wall/glass meshes are clipped; all furniture, stairs, floors, physics and the world
name stay as in the source. Clipping reuses make_office_navigation.py (convex wall parts,
axis-aligned full-height cutters, same mesh used for collision and visual). Where a cut
opens the cavity of a double wall, a thin wall-coloured cap box closes it. The source file
is checked unchanged afterwards. Output: husarion_office_doors12_scout.sdf + doors12_meshes/.

Run with the IsaacLab Python:  .../conda_envs/isaaclab/bin/python make_office_doors12.py
"""
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

import check_office_sparse as chk
from check_office_sparse import ROOT, pose
from make_office_navigation import subtract

MODELS = ROOT / 'src_husarion_gz_worlds' / 'models'
_cached_mesh_for = chk.mesh_for


def mesh_for(geometry):
    """Resolve the original office's model:// URIs from the local Husarion models."""
    g = geometry[0]
    if g.tag == 'mesh' and g.findtext('uri').strip().startswith('model://'):
        mesh = trimesh.load(MODELS / g.findtext('uri').strip()[len('model://'):], force='mesh', process=False)
        if g.findtext('scale'):
            mesh.apply_scale(list(map(float, g.findtext('scale').split())))
        return mesh
    return _cached_mesh_for(geometry)


# name, cutter min (x, y, z), cutter max, original wall gap (m), new wall gap (m)
Z0, Z1 = -0.1, 2.6
DOORS = [
    ('start_room_partition', [0.23, -1.45, Z0], [1.43, -1.20, Z1], 0.71, 1.20),
    ('meeting_room_east_door_leaf', [2.10, -4.80, Z0], [2.52, -4.385, Z1], None, None),
    ('west_wing_to_central', [3.95, -7.37, Z0], [4.25, -6.17, Z1], 0.75, 1.20),
    ('south_west_room', [3.95, -10.05, Z0], [4.25, -8.85, Z1], 0.68, 1.20),
    ('east_lower_room', [8.70, -10.03, Z0], [9.00, -8.83, Z1], 0.80, 1.20),
    ('east_middle_glass', [8.95, -5.90, Z0], [9.25, -4.70, Z1], 0.78, 1.20),
    ('north_west_top_room', [6.04, -0.75, Z0], [7.24, -0.50, Z1], 0.72, 1.20),
    ('north_middle_top_room', [7.95, -0.75, Z0], [9.15, -0.50, Z1], 0.69, 1.20),
    ('north_west_room', [7.55, -1.87, Z0], [7.85, -0.67, Z1], 0.68, 1.20),
    ('north_east_room', [9.25, -1.87, Z0], [9.55, -0.67, Z1], 0.71, 1.20),
    ('north_hall', [7.86, -4.45, Z0], [9.06, -3.85, Z1], 1.02, 1.20),
]
# Thin caps closing double-wall cavities exposed by a cut: name, centre xy, size xyz
CAPS = [('north_hall_east_cap', (9.11, -4.135), (0.10, 0.45, 2.5))]


def main():
    source = ROOT / 'husarion_office_scout.sdf'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    tree = ET.parse(source)
    world = tree.getroot().find('world')
    assets = ROOT / 'doors12_meshes'
    assets.mkdir(exist_ok=True)
    changed = []
    for model in world.findall('model'):
        if model.get('name') not in {'Surfaces', 'Glass_wall_1', 'Glass_wall_2'}:
            continue
        for link in model.findall('link'):
            if model.get('name') == 'Surfaces' and not link.get('name').startswith('wall_'):
                continue
            collision = link.find('collision')
            transform = pose(model.findtext('pose')) @ pose(link.findtext('pose')) @ pose(collision.findtext('pose'))
            mesh = mesh_for(collision.find('geometry'))
            mesh.apply_transform(transform)
            mesh.merge_vertices()
            pieces, touched = [], False
            for part in mesh.split(only_watertight=False):
                affected = any(np.all(part.bounds[1] > lo) and np.all(part.bounds[0] < hi) for _, lo, hi, _, _ in DOORS)
                if not affected:
                    pieces.append(part)
                    continue
                touched = True
                if not part.is_watertight:
                    # Original OBJ duplicates wall top faces as separate flat surfaces.
                    assert np.ptp(part.vertices[:, 2]) < 1e-6
                    continue
                assert part.is_convex, 'Do not replace a non-convex wall with its hull'
                current = [part]
                for _, lo, hi, _, _ in DOORS:
                    current = [out for p in current for out in subtract(p, np.array(lo), np.array(hi))]
                assert all(p.is_watertight for p in current)
                pieces.extend(current)
            if not touched:
                continue
            result = trimesh.util.concatenate(pieces)
            for element in link.findall('collision') + link.findall('visual'):
                local = result.copy()
                tf = pose(model.findtext('pose')) @ pose(link.findtext('pose')) @ pose(element.findtext('pose'))
                local.apply_transform(np.linalg.inv(tf))
                path = assets / f"{model.get('name')}_{link.get('name')}_{element.tag}.obj"
                # DART needs one normal per vertex; trimesh omits normals by default.
                path.write_text(trimesh.exchange.obj.export_obj(local, include_normals=True))
                geometry = element.find('geometry')
                geometry.clear()
                ET.SubElement(ET.SubElement(geometry, 'mesh'), 'uri').text = path.as_uri()
            changed.append(f"{model.get('name')}/{link.get('name')}")

    for name, xy, size in CAPS:
        model = ET.SubElement(world, 'model', name=name)
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = f'{xy[0]} {xy[1]} {size[2] / 2} 0 0 0'
        link = ET.SubElement(model, 'link', name='body')
        for kind in ('collision', 'visual'):
            element = ET.SubElement(link, kind, name=kind)
            ET.SubElement(ET.SubElement(ET.SubElement(element, 'geometry'), 'box'), 'size').text = ' '.join(map(str, size))
            if kind == 'visual':
                material = ET.SubElement(element, 'material')
                for tag in ('ambient', 'diffuse'):
                    ET.SubElement(material, tag).text = '0.9 0.9 0.9 1'

    ET.indent(tree, space='  ')
    target = ROOT / 'husarion_office_doors12_scout.sdf'
    tree.write(target, encoding='utf-8', xml_declaration=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    manifest = dict(
        source=source.name, source_sha256=digest, output=target.name, changed_mesh_links=changed,
        doorways=[dict(name=n, cutter_min=lo, cutter_max=hi, original_wall_gap_m=a, new_wall_gap_m=b)
                  for n, lo, hi, a, b in DOORS],
        caps=[dict(name=n, xy=xy, size_xyz=s) for n, xy, s in CAPS],
        note='All doorways widened to a 1.2 m wall gap through full wall height; no lintels. '
             'Furniture, stairs, floors and physics unchanged from the furnished office. Robot/controller unchanged.')
    (ROOT / 'office_doors12_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(target)


if __name__ == '__main__':
    main()
