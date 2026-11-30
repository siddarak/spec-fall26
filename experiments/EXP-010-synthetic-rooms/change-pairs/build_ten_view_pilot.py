"""Build 10 matched before/after views for each of the ten selected EXP-010 rooms.

Run with the installed Blender in background mode. Original .blend files are read only.
This is a stimulus-generation pilot; image-only human validation follows.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import traceback
from datetime import datetime
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_change_pairs as base

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "researcher-only"
SEED = 20261124
KINDS = {room: ("added" if room in {1, 3, 5, 7, 9} else "removed") for room in range(1, 11)}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def cameras(room: dict) -> list[dict]:
    # Build around the source views selected for the existing pilot. Some
    # saved fourth-corner cameras mainly show a wall, so exclude them here.
    original = [bpy.data.objects[name] for name in room["cameras"]]
    offsets = [0.0, -.18, .18, -.36, .36]
    specs = [(camera, offset) for offset in offsets for camera in original][:10]
    result = []
    for index, (source, offset) in enumerate(specs, 1):
        copy = source.copy()
        copy.data = source.data.copy()
        copy.name = f"pilot_camera_{index:02d}"
        bpy.context.scene.collection.objects.link(copy)
        direction = source.location.xy.normalized()
        tangent = Vector((-direction.y, direction.x, 0))
        copy.location = source.location + tangent * offset
        source_rotation = source.rotation_euler.to_quaternion() if source.rotation_mode != "QUATERNION" else source.rotation_quaternion
        gaze_target = source.location + source_rotation @ Vector((0, 0, -3))
        copy.rotation_mode = "QUATERNION"
        copy.rotation_quaternion = (gaze_target - copy.location).to_track_quat("-Z", "Y")
        result.append({"object": copy, "name": copy.name,
                       "location_xyz_m": base.v3(copy.location),
                       "rotation_quaternion": [round(float(x), 7) for x in copy.rotation_quaternion]})
    return result


def render(camera, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.filepath = str(path)
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    return {"path": str(path.relative_to(ROOT)), "sha256": digest(path),
            "width_px": scene.render.resolution_x, "height_px": scene.render.resolution_y}


def visibility_count(members: list, cams: list[dict]) -> int:
    rules = dict(base.POOL["visibility"])
    rules.update(min_short_edge_px=20, min_unoccluded_fraction=.15,
                 min_unoccluded_samples=1, min_in_frame_samples=1,
                 min_bbox_dim_m=.02)
    return sum(bool(base.visibility(bpy.context.scene, entry["object"], members, rules).get("clearly_visible"))
               for entry in cams)


def choose_removal(room: int, cams: list[dict]) -> dict:
    candidates, excluded = base.build_candidates()
    eligible = []
    for candidate in candidates:
        bounds = candidate["bounds"]
        if not .06 <= bounds["longest_side_m"] <= 1.4:
            continue
        members = [bpy.data.objects[name] for name in candidate["members"]]
        views = visibility_count(members, cams)
        if views:
            eligible.append((candidate, views))
    if not eligible:
        raise RuntimeError("No visible portable object for removal")
    eligible.sort(key=lambda item: item[0]["name"])
    rng = random.Random(f"{SEED}|room-{room:02d}|remove")
    choice, views = eligible[rng.randrange(len(eligible))]
    members = list(choice["members"])
    members.sort(key=lambda name: sum(1 for _ in base.ancestor_chain(bpy.data.objects[name])), reverse=True)
    for name in members:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    return {"kind": "removed", "object": choice["name"],
            "members": choice["members"], "origin": choice["origin"],
            "eligible_count": len(eligible), "visible_views_before": views,
            "excluded_candidates": excluded}


def make_book(location: Vector, color: tuple[float, float, float]):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(location.x, location.y, location.z + .025))
    obj = bpy.context.object
    obj.name = "pilot_added_book"
    obj.dimensions = (.29, .20, .05)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    material = bpy.data.materials.new("pilot_added_book_cover")
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    node = material.node_tree.nodes.get("Principled BSDF")
    if node:
        node.inputs["Base Color"].default_value = (*color, 1.0)
        node.inputs["Roughness"].default_value = .65
    obj.data.materials.append(material)
    return obj


def make_floor_box(location: Vector, color: tuple[float, float, float]):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(location.x, location.y, location.z + .13))
    obj = bpy.context.object
    obj.name = "pilot_added_storage_box"
    obj.dimensions = (.31, .26, .26)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    material = bpy.data.materials.new("pilot_added_storage_box_material")
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1.0)
    obj.data.materials.append(material)
    return obj


def choose_addition(room: int, cams: list[dict]) -> dict:
    # Put a modest book on a clear horizontal furniture top. Ray hits and
    # collision checks keep it supported and away from existing props.
    groups = base.destination_groups()
    names = sorted(name for name in groups if base.head_token(name) in {
        "table", "desk", "counter", "countertop", "nightstand", "dresser", "console"})
    rng = random.Random(f"{SEED}|room-{room:02d}|add")
    rng.shuffle(names)
    colors = [(0.12, .37, .74), (.72, .18, .14), (.16, .53, .28), (.72, .55, .10)]
    color = colors[rng.randrange(len(colors))]
    reasons = {"no_hit": 0, "wrong_support": 0, "bad_height": 0, "blocked": 0, "not_visible": 0}
    for support in names:
        bounds = base.combined_bounds(groups[support])
        if bounds is None:
            continue
        low, high = bounds
        xs = [low.x + (high.x - low.x) * f for f in (.3, .5, .7)]
        ys = [low.y + (high.y - low.y) * f for f in (.3, .5, .7)]
        locations = [(x, y) for x in xs for y in ys]
        rng.shuffle(locations)
        for x, y in locations:
            hit = base.ray_cast(bpy.context.scene, (x, y, min(2.9, high.z + .8)), (0, 0, -1), 1.7)
            if not hit[0]:
                reasons["no_hit"] += 1
                continue
            hit_obj = base.hit_name(hit)
            if not hit_obj or base.surface_group(bpy.data.objects[hit_obj], base.is_destination_name) != support:
                reasons["wrong_support"] += 1
                continue
            z = float(hit[1].z)
            if z < .35 or z > 1.65:
                reasons["bad_height"] += 1
                continue
            # Reserve the object's footprint and height above the support.
            blocked = False
            for obj in bpy.data.objects:
                if obj.type not in base.GEOM_TYPES or obj.name in {o.name for o in groups[support]}:
                    continue
                box = base.combined_bounds([obj])
                if box is None:
                    continue
                a, b = box
                if (a.x < x + .18 and b.x > x - .18 and a.y < y + .13 and b.y > y - .13
                        and a.z < z + .08 and b.z > z + .003):
                    blocked = True
                    break
            if blocked:
                reasons["blocked"] += 1
                continue
            book = make_book(Vector((x, y, z + .005)), color)
            bpy.context.view_layer.update()
            views = visibility_count([book], cams)
            if views:
                return {"kind": "added", "object": book.name,
                        "support": support, "location_xyz_m": base.v3(book.location),
                        "color_rgb": list(color), "visible_views_after": views}
            bpy.data.objects.remove(book, do_unlink=True)
            reasons["not_visible"] += 1
    # Some crowded rooms have no free tabletop. A small storage box can rest
    # directly on an unoccupied part of the floor without violating support.
    spots = [(x, y) for x in (-1.6, -1.0, -.4, .4, 1.0, 1.6)
             for y in (-1.6, -1.0, -.4, .4, 1.0, 1.6)]
    rng.shuffle(spots)
    for x, y in spots:
        hit = base.ray_cast(bpy.context.scene, (x, y, .6), (0, 0, -1), .8)
        if not hit[0] or base.hit_name(hit) != "floor":
            continue
        z = float(hit[1].z)
        blocked = False
        for obj in bpy.data.objects:
            if obj.type not in base.GEOM_TYPES or obj.name == "floor":
                continue
            box = base.combined_bounds([obj])
            if box is None:
                continue
            a, b = box
            if (a.x < x + .2 and b.x > x - .2 and a.y < y + .18 and b.y > y - .18
                    and a.z < z + .29 and b.z > z + .005):
                blocked = True
                break
        if blocked:
            continue
        box_obj = make_floor_box(Vector((x, y, z)), color)
        bpy.context.view_layer.update()
        views = visibility_count([box_obj], cams)
        if views:
            return {"kind": "added", "object": box_obj.name, "support": "floor",
                    "location_xyz_m": base.v3(box_obj.location), "color_rgb": list(color),
                    "visible_views_after": views}
        bpy.data.objects.remove(box_obj, do_unlink=True)
    raise RuntimeError(f"No clear and visible support for addition: supports={names}, reasons={reasons}")


def build(room: dict) -> dict:
    room_id = room["room"]
    source = base.EXP / room["editable_scene"]
    original_sha = digest(source)
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    cams = cameras(room)
    target = ROOT / "ten-view-pilot" / f"room-{room_id:02d}"
    before = [render(cam["object"], target / "before" / f"view-{i:02d}.png")
              for i, cam in enumerate(cams, 1)]
    edit = choose_addition(room_id, cams) if KINDS[room_id] == "added" else choose_removal(room_id, cams)
    changed_path = ROOT / "variants" / f"room-{room_id:02d}-{edit['kind']}.blend"
    changed_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(changed_path), check_existing=False, copy=True)
    after = [render(cam["object"], target / "after" / f"view-{i:02d}.png")
             for i, cam in enumerate(cams, 1)]
    if digest(source) != original_sha:
        raise RuntimeError("Source scene changed unexpectedly")
    differences = [a["sha256"] != b["sha256"] for a, b in zip(before, after)]
    if not any(differences):
        raise RuntimeError("Edit changed no rendered view")
    return {"room": room_id, "status": "generated_unreviewed", "source_blend": str(source.relative_to(base.EXP)),
            "source_sha256": original_sha, "variant_blend": str(changed_path.relative_to(ROOT)),
            "variant_sha256": digest(changed_path), "edit": edit,
            "cameras": [{key: value for key, value in cam.items() if key != "object"} for cam in cams],
            "before": before, "after": after, "different_pairs": sum(differences),
            "render_settings": base.render_settings_snapshot(bpy.context.scene)}


def main():
    _, rooms = base.load_pilot_rooms()
    requested = {int(arg) for arg in sys.argv[sys.argv.index("--") + 1:]} if "--" in sys.argv else set()
    output = PRIVATE / "ten-view-gold.json"
    existing = json.loads(output.read_text()) if output.exists() else {"rooms": []}
    by_id = {r["room"]: r for r in existing.get("rooms", [])}
    for room in rooms:
        if requested and room["room"] not in requested:
            continue
        print(f"ROOM {room['room']:02d} START", flush=True)
        try:
            by_id[room["room"]] = build(room)
        except Exception:
            by_id[room["room"]] = {"room": room["room"], "status": "failed", "error": traceback.format_exc()}
        write_json(output, {"status": "generation_unreviewed", "seed": SEED,
                            "selection": "Five seeded room IDs add a storage box or book to an eligible location; five remove one seeded eligible portable object. Exact choices are private.",
                            "generated_at": datetime.now().isoformat(timespec="seconds"),
                            "rooms": [by_id[key] for key in sorted(by_id)]})
        print(f"ROOM {room['room']:02d} {by_id[room['room']]['status']}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
