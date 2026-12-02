"""Make a separate furnished office with selected widened doorways.

Clips convex wall components, preserving their original slopes and heights.
The new closed meshes serve BOTH collision and visual geometry. No simulation
is launched and neither original office file is overwritten.
"""
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from check_office_sparse import ROOT, mesh_for, pose

DOORS = [
    ('west_lower', [3.8, -10.4, -.1], [4.4, -9.0, 2.6], 1.4),
    ('east_lower', [8.6, -10.15, -.1], [9.2, -8.65, 2.6], 1.5),
    ('east_middle_glass', [8.8, -5.85, -.1], [9.5, -4.35, 2.6], 1.5),
    ('north_hall', [7.5, -4.6, -.1], [9.0, -3.7, 2.6], 1.5),
]


def clip(mesh, axis, limit, lower):
    """Intersect a convex polyhedron with one halfspace; cap using its hull."""
    v = mesh.vertices
    d = (v[:, axis] - limit) * (1 if lower else -1)
    if np.all(d <= 1e-9):
        return mesh
    if np.all(d >= -1e-9):
        return None
    edge = mesh.edges_unique
    crossing = edge[(d[edge[:, 0]] < -1e-9) & (d[edge[:, 1]] > 1e-9) |
                    (d[edge[:, 1]] < -1e-9) & (d[edge[:, 0]] > 1e-9)]
    a, b = v[crossing[:, 0]], v[crossing[:, 1]]
    t = (limit - a[:, axis]) / (b[:, axis] - a[:, axis])
    points = np.vstack([v[d <= 1e-9], a + t[:, None] * (b - a)])
    return trimesh.convex.convex_hull(points)


def subtract(mesh, lo, hi):
    """Partition a convex solid around an axis-aligned doorway cutter."""
    if np.any(mesh.bounds[1] <= lo) or np.any(mesh.bounds[0] >= hi):
        return [mesh]
    remainder = mesh
    output = []
    for axis in range(3):
        for limit, outside_lower in [(lo[axis], True), (hi[axis], False)]:
            if remainder is None:
                break
            outside = clip(remainder, axis, limit, outside_lower)
            if outside is not None:
                output.append(outside)
            remainder = clip(remainder, axis, limit, not outside_lower)
    return output


def main():
    source = ROOT / 'husarion_office_sparse_scout.sdf'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    tree = ET.parse(source)
    world = tree.getroot().find('world')
    assets = ROOT / 'navigation_meshes'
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
            pieces = []
            for part in mesh.split(only_watertight=False):
                affected = any(np.all(part.bounds[1] > lo) and np.all(part.bounds[0] < hi)
                               for _, lo, hi, _ in DOORS)
                if not affected:
                    pieces.append(part)
                    continue
                if not part.is_watertight:
                    # Original OBJ duplicates wall top faces as separate surfaces.
                    assert np.ptp(part.vertices[:, 2]) < 1e-6
                    continue
                assert part.is_convex, 'Do not replace a non-convex wall with its hull'
                current = [part]
                for _, lo, hi, _ in DOORS:
                    current = [out for p in current for out in subtract(p, np.array(lo), np.array(hi))]
                assert all(p.is_watertight for p in current)
                pieces.extend(current)
            result = trimesh.util.concatenate(pieces)
            # Store in world coordinates and compensate each original local pose.
            # This keeps the original model/link transforms and floor meshes intact.
            for element in link.findall('collision') + link.findall('visual'):
                local = result.copy()
                tf = pose(model.findtext('pose')) @ pose(link.findtext('pose')) @ pose(element.findtext('pose'))
                local.apply_transform(np.linalg.inv(tf))
                path = assets / f"{model.get('name')}_{link.get('name')}_{element.tag}.obj"
                # DART requires one surface normal per loaded mesh vertex.
                # Trimesh's default OBJ export omits normals; SDF validation
                # does not detect that Gazebo runtime incompatibility.
                path.write_text(trimesh.exchange.obj.export_obj(local, include_normals=True))
                geometry = element.find('geometry')
                geometry.clear()
                ET.SubElement(ET.SubElement(geometry, 'mesh'), 'uri').text = path.as_uri()
            changed.append(f"{model.get('name')}/{link.get('name')}")

    # Floor-standing office furniture: identical visible and collision boxes.
    furniture = [
        ('central_cabinet', (5.15, -7.25), (1.0, .55, .9), (.48, .34, .22, 1)),
        ('central_low_storage', (7.85, -7.55), (.8, .6, .65), (.55, .60, .66, 1)),
        ('east_lower_storage', (12.45, -10.55), (.75, .6, .85), (.48, .34, .22, 1)),
        ('east_lower_box', (11.85, -8.75), (.6, .6, .45), (.70, .52, .29, 1)),
        ('east_middle_cabinet', (12.55, -5.0), (.75, .55, 1.0), (.55, .60, .66, 1)),
        ('east_middle_box', (10.55, -6.8), (.65, .65, .5), (.70, .52, .29, 1)),
    ]
    for name, xy, size, rgba in furniture:
        model = ET.SubElement(world, 'model', name=name)
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = f'{xy[0]} {xy[1]} {size[2]/2} 0 0 0'
        link = ET.SubElement(model, 'link', name='body')
        for kind in ('collision', 'visual'):
            element = ET.SubElement(link, kind, name=kind)
            ET.SubElement(ET.SubElement(ET.SubElement(element, 'geometry'), 'box'), 'size').text = ' '.join(map(str, size))
            if kind == 'visual':
                material = ET.SubElement(element, 'material')
                for tag in ('ambient', 'diffuse'):
                    ET.SubElement(material, tag).text = ' '.join(map(str, rgba))
    ET.indent(tree, space='  ')
    target = ROOT / 'husarion_office_navigation_scout.sdf'
    tree.write(target, encoding='utf-8', xml_declaration=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    manifest = dict(source=source.name, source_sha256=digest, output=target.name,
                    changed_mesh_links=changed,
                    doorways=[dict(name=n, cutter_min=lo, cutter_max=hi, nominal_width_m=w) for n, lo, hi, w in DOORS],
                    added_furniture=[dict(name=n, xy=xy, size_xyz=size) for n, xy, size, _ in furniture],
                    note='Selected openings widened through full wall height; no lintels added. Remaining doors retain their original widths. Western lower room kept mostly empty. Robot/controller unchanged.')
    (ROOT / 'office_navigation_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(target)


if __name__ == '__main__':
    main()
