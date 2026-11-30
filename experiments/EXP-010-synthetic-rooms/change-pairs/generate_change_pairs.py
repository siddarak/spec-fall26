"""Reproducible no-change, removal, and move pairs for the ten EXP-010 pilot rooms.

Run inside Blender so the saved cameras, lights, renderer, resolution, and color
settings stay the ones stored in each source file:

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
    --disable-autoexec --python-exit-code 1 --python \\
    experiments/EXP-010-synthetic-rooms/change-pairs/generate_change_pairs.py -- \\
    --rooms 02

The script never saves over the ten source .blend files or the pilot PNGs.
Researcher answers stay under change-pairs/researcher-only/. The image-only
folder has opaque filenames and no object names, supports, or coordinates.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path

try:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
except ImportError:
    bpy = None
    world_to_camera_view = None
    Vector = None

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
WORK = EXP.parent.parent
POOL_PATH = HERE / "candidate-pool.json"
PILOT_PATH = EXP / "pilot-25" / "manifest.json"
GOLD_PATH = HERE / "researcher-only" / "gold-manifest.json"
LOG_PATH = HERE / "researcher-only" / "run.log"
GEOM_TYPES = {"MESH", "FONT", "CURVE", "SURFACE", "META"}
PAIR_TYPES = ("no-change", "removed", "moved")


def log(message: str) -> None:
    print(message, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def rel(path: Path) -> str:
    return path.resolve().relative_to(WORK).as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def v3(values) -> list[float]:
    return [round(float(value), 6) for value in values]


def load_pool() -> dict:
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    pool["removable_tokens"] = set(pool["removable_tokens"])
    pool["destination_support_tokens"] = set(pool["destination_support_tokens"])
    pool["origin_surface_tokens"] = set(pool["origin_surface_tokens"])
    pool["shell_tokens"] = set(pool["shell_tokens"])
    pool["not_a_book_tokens"] = set(pool["not_a_book_tokens"])
    return pool


POOL = load_pool()


def name_tokens(name: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", name.lower()) if token and not token.isdigit()]


def expand_tokens(name: str) -> set[str]:
    expanded = set()
    aliases = POOL["token_aliases"]
    for token in name_tokens(name):
        expanded.add(token)
        if token in aliases:
            expanded.add(aliases[token])
    if expanded & POOL["not_a_book_tokens"]:
        expanded.discard("book")
        expanded.discard("shelf")
    return expanded


def is_label_name(name: str) -> bool:
    lowered = name.lower()
    return any(piece in lowered for piece in POOL["label_substrings"])


def is_removable_name(name: str) -> bool:
    if is_label_name(name):
        return False
    tokens = expand_tokens(name)
    if not (tokens & POOL["removable_tokens"]):
        return False
    blocked = {"wall", "ceiling", "door", "window", "envelope"}
    return not bool(tokens & blocked)


GENERIC_TOKENS = {
    "left", "right", "part", "top", "leg", "legs", "fixed", "back", "front",
    "side", "low", "high", "new", "main", "base", "inner", "outer",
}


def head_token(name: str) -> str:
    tokens = [token for token in name_tokens(name) if token not in GENERIC_TOKENS]
    if not tokens:
        return ""
    return POOL["token_aliases"].get(tokens[-1], tokens[-1])


def is_destination_name(name: str) -> bool:
    if is_label_name(name) or is_removable_name(name):
        return False
    if expand_tokens(name) & POOL["shell_tokens"]:
        return False
    return head_token(name) in POOL["destination_support_tokens"]


def is_surface_name(name: str) -> bool:
    if is_label_name(name) or is_removable_name(name):
        return False
    if expand_tokens(name) & POOL["shell_tokens"]:
        return False
    head = head_token(name)
    return head in POOL["destination_support_tokens"] or head in POOL["origin_surface_tokens"]


def classify_name(name: str) -> str:
    if is_label_name(name):
        return "label"
    if is_removable_name(name):
        return "removable"
    tokens = expand_tokens(name)
    if tokens & POOL["shell_tokens"]:
        return "shell"
    if is_destination_name(name):
        return "support"
    if is_surface_name(name):
        return "origin"
    return "other"


def run_self_tests() -> None:
    expected = {
        "desk_cup": "removable",
        "bookshelf": "support",
        "shelf_book_01_A": "removable",
        "coffee_table": "support",
        "houseplant": "removable",
        "table_book_cover_title": "label",
        "floor_lamp": "removable",
        "envelope_ceiling": "shell",
        "fruit_bowl": "removable",
        "blue_cup_stripe": "removable",
        "desk_pen_01": "removable",
        "bed_book": "removable",
        "nightstand": "support",
        "bed_blanket": "origin",
        "potted_plant": "removable",
        "challenge_book_title": "label",
        "challenge_glass_0_mark": "label",
        "floor": "shell",
        "interior_softbox_01": "other",
        "closed_book": "removable",
        "tea_cup": "removable",
        "tv_console": "support",
        "desk_chair": "other",
        "countertop_fixed": "support",
        "challenge_dresser_tray": "removable",
        "challenge_shelf_book_00": "removable",
        "pillow_left": "removable",
        "floor_basket": "removable",
    }
    for name, kind in expected.items():
        actual = classify_name(name)
        if actual != kind:
            raise AssertionError(f"{name}: expected {kind}, got {actual}")


def write_json(path: Path, payload: dict) -> None:
    assert_under_change_pairs(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def assert_under_change_pairs(path: Path) -> None:
    resolved = path.resolve()
    root = HERE.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"Refusing to write outside change-pairs: {resolved}")


def load_pilot_rooms() -> tuple[dict, list[dict]]:
    manifest = json.loads(PILOT_PATH.read_text(encoding="utf-8"))
    rooms: dict[int, dict] = {}
    for image in manifest["images"]:
        room_id = int(image["room"])
        slot = rooms.setdefault(room_id, {
            "room": room_id,
            "editable_scene": image["editable_scene"],
            "source_record": image["source_record"],
            "cameras": [],
        })
        if image["editable_scene"] != slot["editable_scene"] or image["source_record"] != slot["source_record"]:
            raise RuntimeError(f"Room {room_id} pilot entries do not share one scene version")
        if image["camera"] not in slot["cameras"]:
            slot["cameras"].append(image["camera"])
    return manifest, [rooms[room_id] for room_id in sorted(rooms)]


def check_pilot_hashes(manifest: dict) -> list[dict]:
    mismatches = []
    for image in manifest["images"]:
        path = EXP / image["pilot_image"]
        digest = sha256_file(path)
        if digest != image["sha256"]:
            mismatches.append({"path": image["pilot_image"], "expected": image["sha256"], "actual": digest})
    return mismatches


def ancestor_chain(obj):
    node = obj.parent
    while node is not None:
        yield node
        node = node.parent


def descendants(obj) -> list:
    found = []
    for child in obj.children:
        found.append(child)
        found.extend(descendants(child))
    return found


def geometry_nodes(obj) -> list:
    return [node for node in [obj, *descendants(obj)] if node.type in GEOM_TYPES]


def world_points(obj) -> list:
    return [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]


def combined_bounds(nodes: list) -> tuple[Vector, Vector] | None:
    points = []
    for node in nodes:
        if node.type in GEOM_TYPES:
            points.extend(world_points(node))
    if not points:
        return None
    minimum = Vector((min(point.x for point in points), min(point.y for point in points), min(point.z for point in points)))
    maximum = Vector((max(point.x for point in points), max(point.y for point in points), max(point.z for point in points)))
    return minimum, maximum


def bounds_record(bounds) -> dict:
    minimum, maximum = bounds
    center = (minimum + maximum) * 0.5
    size = maximum - minimum
    return {
        "bbox_min_xyz_m": v3(minimum),
        "bbox_max_xyz_m": v3(maximum),
        "bbox_center_xyz_m": v3(center),
        "bbox_size_xyz_m": v3(size),
        "longest_side_m": round(max(size), 6),
    }


def surface_group(obj, predicate) -> str | None:
    found = None
    node = obj
    while node is not None:
        if predicate(node.name):
            found = node.name
        node = node.parent
    return found


def view_update() -> None:
    bpy.context.view_layer.update()


def ray_cast(scene, origin, direction, distance: float):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    direction = Vector(direction).normalized()
    try:
        return scene.ray_cast(depsgraph, Vector(origin), direction, distance=float(distance))
    except TypeError:
        return scene.ray_cast(depsgraph, Vector(origin), direction)


def hit_name(hit) -> str | None:
    if not hit[0] or hit[4] is None:
        return None
    obj = hit[4]
    original = getattr(obj, "original", None)
    return original.name if original is not None else obj.name


def object_snapshot(obj) -> dict:
    quaternion = obj.matrix_world.to_quaternion()
    record = {
        "translation": v3(obj.matrix_world.translation),
        "quaternion": [round(float(part), 7) for part in quaternion],
        "scale": v3(obj.scale),
        "parent": obj.parent.name if obj.parent else None,
    }
    if obj.type == "LIGHT":
        record["energy"] = round(float(obj.data.energy), 6)
        record["color"] = v3(obj.data.color)
    return record


def scene_snapshot() -> dict:
    return {obj.name: object_snapshot(obj) for obj in bpy.data.objects}


def snapshot_drift(before: dict, after: dict, ignored: set[str] | None = None) -> list[str]:
    ignored = ignored or set()
    problems = []
    if set(before) - ignored != set(after) - ignored:
        missing = sorted((set(before) - set(after)) - ignored)
        extra = sorted((set(after) - set(before)) - ignored)
        if missing:
            problems.append("missing objects: " + ", ".join(missing[:12]))
        if extra:
            problems.append("extra objects: " + ", ".join(extra[:12]))
    for name in sorted(set(before) & set(after) - ignored):
        old = before[name]
        new = after[name]
        shift = sum((a - b) ** 2 for a, b in zip(old["translation"], new["translation"])) ** 0.5
        if shift > 1e-4:
            problems.append(f"{name} moved {shift:.6f} m")
        qshift = sum((a - b) ** 2 for a, b in zip(old["quaternion"], new["quaternion"])) ** 0.5
        if qshift > 1e-4:
            problems.append(f"{name} rotated")
        sshift = sum((a - b) ** 2 for a, b in zip(old["scale"], new["scale"])) ** 0.5
        if sshift > 1e-4:
            problems.append(f"{name} scaled")
        if old.get("energy") != new.get("energy") or old.get("color") != new.get("color"):
            problems.append(f"{name} light changed")
        if len(problems) > 8:
            break
    return problems


def setting(obj, name: str):
    if obj is None or not hasattr(obj, name):
        return None
    value = getattr(obj, name)
    if isinstance(value, float):
        return round(float(value), 6)
    if isinstance(value, (int, str, bool)):
        return value
    return str(value)


def render_settings_snapshot(scene) -> dict:
    image = scene.render.image_settings
    view = scene.view_settings
    record = {
        "engine": setting(scene.render, "engine"),
        "resolution_x": setting(scene.render, "resolution_x"),
        "resolution_y": setting(scene.render, "resolution_y"),
        "resolution_percentage": setting(scene.render, "resolution_percentage"),
        "pixel_aspect_x": setting(scene.render, "pixel_aspect_x"),
        "pixel_aspect_y": setting(scene.render, "pixel_aspect_y"),
        "film_transparent": setting(scene.render, "film_transparent"),
        "dither": setting(scene.render, "dither"),
        "use_compositing": setting(scene.render, "use_compositing"),
        "use_sequencer": setting(scene.render, "use_sequencer"),
        "filter_size": setting(scene.render, "filter_size"),
        "file_format": setting(image, "file_format"),
        "color_mode": setting(image, "color_mode"),
        "color_depth": setting(image, "color_depth"),
        "compression": setting(image, "compression"),
        "view_transform": setting(view, "view_transform"),
        "look": setting(view, "look"),
        "exposure": setting(view, "exposure"),
        "gamma": setting(view, "gamma"),
        "display_device": setting(getattr(scene, "display_settings", None), "display_device"),
    }
    if scene.render.engine == "CYCLES":
        record["cycles_samples"] = setting(getattr(scene, "cycles", None), "samples")
    record["eevee_render_samples"] = setting(getattr(scene, "eevee", None), "taa_render_samples")
    return {key: value for key, value in record.items() if value is not None}


def camera_record(camera) -> dict:
    return {
        "name": camera.name,
        "location_xyz_m": v3(camera.matrix_world.translation),
        "rotation_euler_xyz_rad": v3(camera.rotation_euler),
        "rotation_quaternion": [round(float(part), 7) for part in camera.matrix_world.to_quaternion()],
        "lens_mm": round(float(camera.data.lens), 6),
        "type": camera.data.type,
        "clip_start_m": round(float(camera.data.clip_start), 6),
        "clip_end_m": round(float(camera.data.clip_end), 6),
        "shift_x": round(float(camera.data.shift_x), 6),
        "shift_y": round(float(camera.data.shift_y), 6),
    }


def capture_transform(obj) -> dict:
    return {
        "parent": obj.parent,
        "inverse": obj.matrix_parent_inverse.copy(),
        "world": obj.matrix_world.copy(),
    }


def restore_transform(obj, state) -> None:
    obj.parent = state["parent"]
    if state["parent"] is not None:
        obj.matrix_parent_inverse = state["inverse"].copy()
    obj.matrix_world = state["world"].copy()


def set_world_translation(obj, target) -> None:
    world = obj.matrix_world.copy()
    world.translation = Vector(target)
    obj.parent = None
    obj.matrix_world = world


def transform_probe() -> dict:
    mesh = next((obj for obj in bpy.data.objects if obj.type == "MESH"), None)
    if mesh is None:
        return {"ok": False, "error": "no mesh for transform probe"}
    state = capture_transform(mesh)
    start = Vector(state["world"].translation)
    target = start + Vector((0.2, -0.1, 0.04))
    set_world_translation(mesh, target)
    view_update()
    moved = (mesh.matrix_world.translation - target).length
    restore_transform(mesh, state)
    view_update()
    restored = (mesh.matrix_world.translation - start).length
    parent_ok = mesh.parent == state["parent"]
    return {
        "ok": moved < 1e-4 and restored < 1e-4 and parent_ok,
        "move_error_m": round(float(moved), 7),
        "restore_error_m": round(float(restored), 7),
        "parent_restored": parent_ok,
        "probe_object": mesh.name,
    }


def sample_points(nodes: list) -> list:
    cap = POOL["visibility"]["max_samples_per_mesh"]
    total_cap = POOL["visibility"]["max_samples_total"]
    points = []
    for node in nodes:
        if node.type != "MESH" or not node.data.vertices:
            if node.type in GEOM_TYPES:
                points.append(node.matrix_world.translation.copy())
            continue
        vertices = node.data.vertices
        step = max(1, len(vertices) // cap)
        for index in range(0, len(vertices), step):
            points.append(node.matrix_world @ vertices[index].co)
            if len(points) >= total_cap:
                return points
    return points[:total_cap]


def visibility(scene, camera, nodes: list, rules: dict) -> dict:
    bounds = combined_bounds(nodes)
    if bounds is None:
        return {"clearly_visible": False, "reason": "no geometry"}
    record = bounds_record(bounds)
    minimum, maximum = bounds
    center = (minimum + maximum) * 0.5
    center_co = world_to_camera_view(scene, camera, center)
    margin = rules["frame_margin"]
    center_in_frame = bool(center_co.z > 0.02 and margin <= center_co.x <= 1 - margin and margin <= center_co.y <= 1 - margin)
    projected = []
    for corner in (
        Vector((x, y, z))
        for x in (minimum.x, maximum.x)
        for y in (minimum.y, maximum.y)
        for z in (minimum.z, maximum.z)
    ):
        co = world_to_camera_view(scene, camera, corner)
        if co.z > 0.02:
            projected.append(co)
    short_edge = 0.0
    if projected:
        xs = [min(1.0, max(0.0, co.x)) for co in projected]
        ys = [min(1.0, max(0.0, co.y)) for co in projected]
        short_edge = min((max(xs) - min(xs)) * scene.render.resolution_x, (max(ys) - min(ys)) * scene.render.resolution_y)
    member_names = {node.name for node in nodes}
    in_frame = 0
    unoccluded = 0
    camera_origin = camera.matrix_world.translation
    for point in sample_points(nodes):
        co = world_to_camera_view(scene, camera, point)
        if co.z <= 0.02 or not (margin <= co.x <= 1 - margin and margin <= co.y <= 1 - margin):
            continue
        in_frame += 1
        direction = point - camera_origin
        distance = direction.length
        if distance < camera.data.clip_start + 0.02:
            continue
        hit = ray_cast(scene, camera_origin, direction, max(0.01, distance - 0.015))
        name = hit_name(hit)
        if name is None or name in member_names:
            unoccluded += 1
    fraction = (unoccluded / in_frame) if in_frame else 0.0
    longest = record["longest_side_m"]
    clearly = bool(
        center_in_frame
        and short_edge >= rules["min_short_edge_px"]
        and in_frame >= rules["min_in_frame_samples"]
        and unoccluded >= rules["min_unoccluded_samples"]
        and fraction >= rules["min_unoccluded_fraction"]
        and rules["min_bbox_dim_m"] <= longest <= rules["max_bbox_dim_m"]
    )
    record.update({
        "camera": camera.name,
        "center_in_frame": center_in_frame,
        "short_edge_px": round(float(short_edge), 2),
        "in_frame_samples": in_frame,
        "unoccluded_samples": unoccluded,
        "unoccluded_fraction": round(float(fraction), 4),
        "clearly_visible": clearly,
    })
    return record


def measure_members(root_name: str, member_names: list[str]) -> dict:
    root = bpy.data.objects[root_name]
    nodes = [bpy.data.objects[name] for name in member_names]
    bounds = combined_bounds(nodes)
    record = bounds_record(bounds) if bounds else {}
    record["root_world_xyz_m"] = v3(root.matrix_world.translation)
    record["root_parent"] = root.parent.name if root.parent else None
    record["member_names"] = list(member_names)
    return record


def origin_support(members: list) -> dict:
    bounds = combined_bounds(members)
    if bounds is None:
        return {"support": None, "note": "no geometry"}
    minimum, maximum = bounds
    center = (minimum + maximum) * 0.5
    origin = Vector((center.x, center.y, minimum.z - 0.003))
    hit = ray_cast(bpy.context.scene, origin, (0, 0, -1), 0.8)
    name = hit_name(hit)
    support = None
    if name and name not in {node.name for node in members}:
        hit_obj = bpy.data.objects.get(name)
        if hit_obj is not None and not is_removable_name(hit_obj.name):
            support = surface_group(hit_obj, is_surface_name)
    if support is None:
        for node in members:
            for ancestor in ancestor_chain(node):
                if is_surface_name(ancestor.name):
                    support = surface_group(ancestor, is_surface_name)
                    break
            if support:
                break
    point = v3(hit[1]) if hit[0] else None
    return {"support": support, "support_point_xyz_m": point, "note": None if support else "no named surface within 0.8 m below the object"}


def external_resting(member_names: set[str], bounds) -> list[str]:
    minimum, maximum = bounds
    resting = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.name in member_names or is_label_name(obj.name):
            continue
        if is_removable_name(obj.name) is False and expand_tokens(obj.name) & POOL["shell_tokens"]:
            continue
        other = combined_bounds([obj])
        if other is None:
            continue
        other_min, other_max = other
        if other_min.z < minimum.z - 0.02:
            continue
        if other_max.x < minimum.x - 0.02 or other_min.x > maximum.x + 0.02:
            continue
        if other_max.y < minimum.y - 0.02 or other_min.y > maximum.y + 0.02:
            continue
        start = Vector(((other_min.x + other_max.x) * 0.5, (other_min.y + other_max.y) * 0.5, other_min.z - 0.002))
        hit = ray_cast(bpy.context.scene, start, (0, 0, -1), 0.12)
        if hit_name(hit) in member_names:
            resting.append(obj.name)
    return resting


def build_candidates() -> tuple[list[dict], list[str]]:
    objects = list(bpy.data.objects)
    raw = []
    for obj in objects:
        if not is_removable_name(obj.name):
            continue
        if not geometry_nodes(obj) and not any(geometry_nodes(child) for child in descendants(obj)):
            continue
        raw.append(obj)
    roots = []
    for obj in raw:
        if any(is_removable_name(ancestor.name) for ancestor in ancestor_chain(obj)):
            continue
        if any(obj is not other and obj.name.startswith(other.name + "_") for other in raw):
            continue
        roots.append(obj)
    candidates = []
    excluded = []
    labels = [obj for obj in objects if obj.type == "FONT" or is_label_name(obj.name)]
    for root in roots:
        members = {root, *descendants(root)}
        prefix = root.name + "_"
        for obj in objects:
            if obj.name.startswith(prefix):
                members.add(obj)
                members.update(descendants(obj))
        nodes = [obj for obj in members if obj.type in GEOM_TYPES or obj is root]
        bounds = combined_bounds(nodes)
        if bounds is None:
            continue
        candidates.append({"root": root, "members": members, "bounds": bounds})
    for label in labels:
        center = label.matrix_world.translation
        containers = []
        for candidate in candidates:
            if label in candidate["members"]:
                continue
            minimum, maximum = candidate["bounds"]
            pad = 0.04
            inside = (
                minimum.x - pad <= center.x <= maximum.x + pad
                and minimum.y - pad <= center.y <= maximum.y + pad
                and minimum.z - pad <= center.z <= maximum.z + pad
            )
            if inside:
                size = maximum - minimum
                volume = max(size.x, 0.001) * max(size.y, 0.001) * max(size.z, 0.001)
                containers.append((volume, (center - (minimum + maximum) * 0.5).length, candidate))
        if containers:
            containers.sort(key=lambda item: (item[0], item[1]))
            containers[0][2]["members"].add(label)
    leaf_candidates = []
    for candidate in candidates:
        names = {obj.name for obj in candidate["members"]}
        resting = external_resting(names, candidate["bounds"])
        record = {
            "name": candidate["root"].name,
            "members": sorted(names),
            "roots": sorted(obj.name for obj in candidate["members"] if obj.parent not in candidate["members"]),
            "bounds": bounds_record(candidate["bounds"]),
            "origin": origin_support(list(candidate["members"])),
        }
        if resting:
            excluded.append({"name": candidate["root"].name, "resting_objects": resting[:8]})
            continue
        leaf_candidates.append(record)
    return leaf_candidates, excluded


def destination_groups() -> dict[str, list]:
    groups: dict[str, list] = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or is_removable_name(obj.name) or is_label_name(obj.name):
            continue
        group = surface_group(obj, is_destination_name)
        if group:
            groups.setdefault(group, []).append(obj)
    return groups


def floor_bounds():
    floors = []
    for obj in bpy.data.objects:
        if obj.type == "MESH" and "floor" in expand_tokens(obj.name) and not is_removable_name(obj.name):
            bounds = combined_bounds([obj])
            if bounds:
                floors.append(bounds)
    if not floors:
        return None
    minimum_x = min(item[0].x for item in floors)
    maximum_x = max(item[1].x for item in floors)
    minimum_y = min(item[0].y for item in floors)
    maximum_y = max(item[1].y for item in floors)
    return minimum_x, maximum_x, minimum_y, maximum_y


def ceiling_z() -> float:
    values = []
    for obj in bpy.data.objects:
        if obj.type == "MESH" and "ceiling" in expand_tokens(obj.name):
            bounds = combined_bounds([obj])
            if bounds:
                values.append(bounds[0].z)
    return (min(values) - 0.02) if values else 2.9


def collides(member_names: set[str], destination: str, bounds) -> str | None:
    minimum, maximum = bounds
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.name in member_names or is_label_name(obj.name):
            continue
        if surface_group(obj, is_destination_name) == destination and not is_removable_name(obj.name):
            continue
        other = combined_bounds([obj])
        if other is None:
            continue
        shell = bool(expand_tokens(obj.name) & POOL["shell_tokens"])
        margin = 0.08 if shell else 0.02
        other_min, other_max = other
        overlap = all(
            minimum[index] < other_max[index] - margin and maximum[index] > other_min[index] + margin
            for index in range(3)
        )
        if overlap:
            return obj.name
    return None


def move_options_for(candidate: dict, camera, groups: dict[str, list], rules: dict) -> list[dict]:
    if candidate["bounds"]["longest_side_m"] > POOL["move"]["max_object_height_m"] and candidate["bounds"]["bbox_size_xyz_m"][2] > POOL["move"]["max_object_height_m"]:
        return []
    root = bpy.data.objects[candidate["name"]]
    members = [bpy.data.objects[name] for name in candidate["members"]]
    member_names = set(candidate["members"])
    roots = [bpy.data.objects[name] for name in candidate["roots"]]
    before_bounds = combined_bounds(members)
    if before_bounds is None:
        return []
    before_measure = measure_members(candidate["name"], candidate["members"])
    origin_name = candidate["origin"]["support"]
    options = []
    rejects: dict[str, int] = {}
    examples = []

    def reject(reason: str, detail: str) -> None:
        rejects[reason] = rejects.get(reason, 0) + 1
        if len(examples) < 6:
            examples.append(f"{detail}: {reason}")

    height = before_bounds[1].z - before_bounds[0].z
    floor = floor_bounds()
    ceiling = ceiling_z()
    grid = int(POOL["move"]["grid"])
    for group_name, meshes in sorted(groups.items()):
        if group_name == origin_name:
            reject("same_support", group_name)
            continue
        group_bounds = combined_bounds(meshes)
        if group_bounds is None:
            continue
        top_z = max(combined_bounds([mesh])[1].z for mesh in meshes if combined_bounds([mesh]))
        top_meshes = []
        for mesh in meshes:
            mesh_bounds = combined_bounds([mesh])
            if mesh_bounds and mesh_bounds[1].z >= top_z - 0.08:
                top_meshes.append(mesh_bounds)
        if not top_meshes:
            continue
        min_x = min(item[0].x for item in top_meshes)
        max_x = max(item[1].x for item in top_meshes)
        min_y = min(item[0].y for item in top_meshes)
        max_y = max(item[1].y for item in top_meshes)
        if max_x - min_x < 0.05 or max_y - min_y < 0.05:
            reject("support_too_small", group_name)
            continue
        best = None
        for ix in range(grid):
            for iy in range(grid):
                x = min_x + (ix + 0.5) * (max_x - min_x) / grid
                y = min_y + (iy + 0.5) * (max_y - min_y) / grid
                hit = ray_cast(bpy.context.scene, (x, y, top_z + 0.35), (0, 0, -1), 0.7)
                name = hit_name(hit)
                hit_obj = bpy.data.objects.get(name) if name else None
                if hit_obj is None or surface_group(hit_obj, is_destination_name) != group_name:
                    reject("missed_surface", group_name)
                    continue
                if hit[2].z < POOL["move"]["min_normal_z"]:
                    reject("not_horizontal", group_name)
                    continue
                delta = Vector((x - before_measure["bbox_center_xyz_m"][0], y - before_measure["bbox_center_xyz_m"][1], hit[1].z + 0.004 - before_bounds[0].z))
                if delta.length < POOL["move"]["min_translation_m"]:
                    reject("too_close", group_name)
                    continue
                states = [capture_transform(obj) for obj in roots]
                surface_ok = False
                collision = "not-tested"
                visible = None
                after_measure = None
                targets = None
                try:
                    for obj, state in zip(roots, states):
                        set_world_translation(obj, Vector(state["world"].translation) + delta)
                    view_update()
                    moved_bounds = combined_bounds(members)
                    collision = collides(member_names, group_name, moved_bounds) if moved_bounds else "no-bounds"
                    surface_ok = True
                    if moved_bounds is not None:
                        moved_min, moved_max = moved_bounds
                        center = (moved_min + moved_max) * 0.5
                        if floor and not (floor[0] + 0.05 <= center.x <= floor[1] - 0.05 and floor[2] + 0.05 <= center.y <= floor[3] - 0.05):
                            surface_ok = False
                            reject("outside_room", group_name)
                        if moved_max.z > ceiling or moved_min.z < -0.01:
                            surface_ok = False
                            reject("vertical_limits", group_name)
                        corners = (
                            (moved_min.x, moved_min.y),
                            (moved_min.x, moved_max.y),
                            (moved_max.x, moved_min.y),
                            (moved_max.x, moved_max.y),
                            (center.x, center.y),
                        )
                        supported = 0
                        for corner_x, corner_y in corners:
                            corner_hit = ray_cast(bpy.context.scene, (corner_x, corner_y, hit[1].z + 0.2), (0, 0, -1), 0.35)
                            corner_name = hit_name(corner_hit)
                            corner_obj = bpy.data.objects.get(corner_name) if corner_name else None
                            if corner_obj and surface_group(corner_obj, is_destination_name) == group_name and abs(corner_hit[1].z - hit[1].z) < 0.04:
                                supported += 1
                        if supported < 3:
                            surface_ok = False
                            reject("falls_off_support", group_name)
                    if surface_ok and collision is None and moved_bounds is not None:
                        visible = visibility(bpy.context.scene, camera, members, rules)
                        if not visible["clearly_visible"]:
                            reject("destination_not_visible", group_name)
                    elif collision is not None:
                        reject("collision:" + collision, group_name)
                    after_measure = measure_members(candidate["name"], candidate["members"])
                    targets = {obj.name: v3(obj.matrix_world.translation) for obj in roots}
                finally:
                    for obj, state in zip(roots, states):
                        restore_transform(obj, state)
                    view_update()
                if not surface_ok or collision is not None or visible is None or not visible["clearly_visible"]:
                    continue
                distance_to_center = ((x - (min_x + max_x) * 0.5) ** 2 + (y - (min_y + max_y) * 0.5) ** 2) ** 0.5
                option = {
                    "destination_support": group_name,
                    "translation_m": round(float(delta.length), 6),
                    "delta_xyz_m": v3(delta),
                    "root_targets": targets,
                    "location_before": before_measure,
                    "location_after": after_measure,
                    "visibility_after": visible,
                    "distance_to_support_center_m": round(float(distance_to_center), 6),
                    "object_height_m": round(float(height), 6),
                }
                if best is None or (option["distance_to_support_center_m"], -option["visibility_after"]["unoccluded_fraction"]) < (best["distance_to_support_center_m"], -best["visibility_after"]["unoccluded_fraction"]):
                    best = option
        if best:
            options.append(best)
    candidate["move_reject_counts"] = rejects
    candidate["move_reject_examples"] = examples
    return options


def choose_plan(room: dict, candidates: list[dict], groups: dict[str, list]) -> dict | None:
    rules = POOL["visibility"]
    plans = []
    visible_by_camera = {camera_name: [] for camera_name in room["cameras"]}
    for camera_name in room["cameras"]:
        camera = bpy.data.objects.get(camera_name)
        if camera is None or camera.type != "CAMERA":
            continue
        for candidate in candidates:
            nodes = [bpy.data.objects[name] for name in candidate["members"]]
            report = visibility(bpy.context.scene, camera, nodes, rules)
            if report.get("clearly_visible"):
                visible_by_camera[camera_name].append((candidate, report))
    for camera_name, visible in visible_by_camera.items():
        camera = bpy.data.objects[camera_name]
        move_lists = {}
        for candidate, report in visible:
            move_lists[candidate["name"]] = move_options_for(candidate, camera, groups, rules)
        for removal, removal_view in visible:
            movers = [item for item in visible if item[0]["name"] != removal["name"] and move_lists[item[0]["name"]]]
            if not movers:
                movers = [item for item in visible if move_lists[item[0]["name"]]]
            for mover, mover_view in movers:
                for option in move_lists[mover["name"]]:
                    plans.append({
                        "camera": camera_name,
                        "removal_name": removal["name"],
                        "removal_members": removal["members"],
                        "removal_visibility": removal_view,
                        "removal_origin": removal["origin"],
                        "move_name": mover["name"],
                        "move_members": mover["members"],
                        "move_roots": mover["roots"],
                        "move_visibility_before": mover_view,
                        "move_origin": mover["origin"],
                        "objects_distinct": removal["name"] != mover["name"],
                        **option,
                    })
    distinct = [plan for plan in plans if plan["objects_distinct"]]
    pool = distinct or plans
    if not pool:
        return {"plans": [], "selected": None, "draw": None}
    seed_text = f"{POOL['seed']}|exp010-change-pairs|room-{room['room']:02d}|pool-{POOL['id']}"
    rng = random.Random(seed_text)
    cameras = sorted({plan["camera"] for plan in pool})
    camera_name = cameras[rng.randrange(len(cameras))]
    removals = sorted({plan["removal_name"] for plan in pool if plan["camera"] == camera_name})
    removal_name = removals[rng.randrange(len(removals))]
    movers = sorted({plan["move_name"] for plan in pool if plan["camera"] == camera_name and plan["removal_name"] == removal_name})
    move_name = movers[rng.randrange(len(movers))]
    destinations = sorted({
        plan["destination_support"]
        for plan in pool
        if plan["camera"] == camera_name and plan["removal_name"] == removal_name and plan["move_name"] == move_name
    })
    destination = destinations[rng.randrange(len(destinations))]
    selected = next(
        plan for plan in pool
        if plan["camera"] == camera_name
        and plan["removal_name"] == removal_name
        and plan["move_name"] == move_name
        and plan["destination_support"] == destination
    )
    draw = {
        "seed_text": seed_text,
        "python": sys.version.split()[0],
        "order": ["camera", "removal_object", "move_object", "destination_support"],
        "cameras": cameras,
        "removal_objects": removals,
        "move_objects": movers,
        "destinations": destinations,
        "selected_camera": camera_name,
        "selected_removal": removal_name,
        "selected_move": move_name,
        "selected_destination": destination,
        "plan_count": len(pool),
        "distinct_object_plans": len(distinct),
    }
    compact = [{
        "camera": plan["camera"],
        "removal": plan["removal_name"],
        "move": plan["move_name"],
        "destination": plan["destination_support"],
        "translation_m": plan["translation_m"],
    } for plan in pool]
    return {"plans": compact, "selected": selected, "draw": draw}


def assert_output(path: Path) -> None:
    assert_under_change_pairs(path)
    renders = (HERE / "renders").resolve()
    variants = (HERE / "variants").resolve()
    images = (HERE / "image-only").resolve()
    resolved = path.resolve()
    if renders not in resolved.parents and variants not in resolved.parents and images not in resolved.parents and resolved.parent != (HERE / "researcher-only").resolve() and (HERE / "researcher-only").resolve() not in resolved.parents and (HERE / "source-records").resolve() not in resolved.parents:
        raise RuntimeError(f"Refusing output path: {resolved}")


def save_variant(path: Path, source: Path) -> None:
    assert_output(path)
    if path.resolve() == source.resolve():
        raise RuntimeError("Refusing to save the variant onto the source blend")
    path.parent.mkdir(parents=True, exist_ok=True)
    before = sha256_file(source)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), check_existing=False, copy=True)
    after = sha256_file(source)
    if before != after:
        raise RuntimeError(f"Source blend hash changed while saving {path.name}")


def render_to(scene, camera, path: Path, settings: dict, camera_pose: dict) -> dict:
    assert_output(path)
    if render_settings_snapshot(scene) != settings:
        raise RuntimeError("Render settings drifted from the saved source settings")
    if camera_record(camera)["location_xyz_m"] != camera_pose["location_xyz_m"] or camera_record(camera)["rotation_quaternion"] != camera_pose["rotation_quaternion"]:
        raise RuntimeError("Camera pose drifted")
    scene.camera = camera
    scene.render.filepath = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
    if not path.exists() or path.stat().st_size < 1000:
        raise RuntimeError(f"Render did not write {path.name}")
    return {"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def open_source(source: Path) -> None:
    bpy.ops.wm.open_mainfile(filepath=str(source))
    prefs = bpy.context.preferences.filepaths
    prefs.save_version = 0
    if hasattr(prefs, "use_auto_save_temporary_files"):
        prefs.use_auto_save_temporary_files = False
    view_update()


def prepare_room_dirs(room_id: int) -> None:
    room_dir = HERE / "renders" / f"room-{room_id:02d}"
    room_dir.mkdir(parents=True, exist_ok=True)
    for path in room_dir.glob("*"):
        if path.is_file():
            path.unlink()
    for kind in ("removed", "moved"):
        variant = HERE / "variants" / f"room-{room_id:02d}-{kind}.blend"
        if variant.exists():
            variant.unlink()


def produce_room(room: dict, source: Path, inventory_only: bool) -> dict:
    result = {
        "room": room["room"],
        "status": "pending",
        "scene_version": room["editable_scene"],
        "source_record": room["source_record"],
        "source_blend": rel(source),
        "source_blend_sha256": sha256_file(source),
        "pilot_cameras": room["cameras"],
        "failures": [],
        "pairs": {},
    }
    source_hash = result["source_blend_sha256"]
    try:
        open_source(source)
        probe = transform_probe()
        result["transform_probe"] = probe
        if not probe["ok"]:
            raise RuntimeError(f"Transform round-trip failed: {probe}")
        scene = bpy.context.scene
        result["blender_version"] = bpy.app.version_string
        result["saved_render_settings"] = render_settings_snapshot(scene)
        positions_before = {obj.name: v3(obj.matrix_world.translation) for obj in bpy.data.objects}
        candidates, excluded = build_candidates()
        groups = destination_groups()
        result["excluded_supporting_containers"] = excluded
        result["candidate_names"] = [candidate["name"] for candidate in candidates]
        result["destination_supports"] = sorted(groups)
        choice = choose_plan(room, candidates, groups)
        drifted = []
        for obj in bpy.data.objects:
            shift = sum((a - b) ** 2 for a, b in zip(positions_before.get(obj.name, v3(obj.matrix_world.translation)), v3(obj.matrix_world.translation))) ** 0.5
            if obj.name not in positions_before or shift > 1e-4:
                drifted.append(obj.name)
        if drifted:
            raise RuntimeError("Planning moved objects and did not restore them: " + ", ".join(drifted[:8]))
        result["draw"] = choice["draw"]
        result["eligible_plan_count"] = len(choice["plans"])
        result["eligible_plans"] = choice["plans"]
        selected = choice["selected"]
        if inventory_only:
            result["status"] = "inventory_only" if selected else "inventory_no_eligible_plan"
            result["selected_preview"] = None if not selected else {
                "camera": selected["camera"],
                "removal": selected["removal_name"],
                "move": selected["move_name"],
                "from": selected["move_origin"]["support"],
                "to": selected["destination_support"],
                "translation_m": selected["translation_m"],
                "objects_distinct": selected["objects_distinct"],
                "removal_short_edge_px": selected["removal_visibility"]["short_edge_px"],
                "move_before_short_edge_px": selected["move_visibility_before"]["short_edge_px"],
                "move_after_short_edge_px": selected["visibility_after"]["short_edge_px"],
            }
            return result
        if not selected:
            result["status"] = "incomplete"
            result["failures"].append({"pair": "removed+moved", "message": "No camera had both a clearly visible removable object and a clearly visible move onto a different support."})
            return result
        prepare_room_dirs(room["room"])
        open_source(source)
        scene = bpy.context.scene
        settings = render_settings_snapshot(scene)
        camera = bpy.data.objects[selected["camera"]]
        pose = camera_record(camera)
        result["camera"] = pose
        result["render_settings"] = settings
        room_dir = HERE / "renders" / f"room-{room['room']:02d}"
        pristine = {}
        for label in ("no-change-a", "no-change-b", "removed-before", "moved-before"):
            pristine[label] = render_to(scene, camera, room_dir / f"{label}.png", settings, pose)
        drift = snapshot_drift(scene_snapshot(), scene_snapshot())
        result["pairs"]["no-change"] = {
            "intervention": None,
            "intervention_count": 0,
            "camera": pose,
            "render_settings": settings,
            "images": {"first": pristine["no-change-a"], "second": pristine["no-change-b"]},
            "hashes_equal": pristine["no-change-a"]["sha256"] == pristine["no-change-b"]["sha256"],
            "location_answer": None,
        }
        result["pairs"]["removed"] = {"before_image": pristine["removed-before"]}
        result["pairs"]["moved"] = {"before_image": pristine["moved-before"]}

        open_source(source)
        scene = bpy.context.scene
        before_snap = scene_snapshot()
        removal_before = measure_members(selected["removal_name"], selected["removal_members"])
        def parent_depth(name: str) -> int:
            return len(list(ancestor_chain(bpy.data.objects[name])))

        for name in sorted(selected["removal_members"], key=parent_depth, reverse=True):
            obj = bpy.data.objects.get(name)
            if obj is not None:
                bpy.data.objects.remove(obj, do_unlink=True)
        view_update()
        removal_problems = snapshot_drift(before_snap, scene_snapshot(), set(selected["removal_members"]))
        if removal_problems:
            raise RuntimeError("Removal changed other objects: " + "; ".join(removal_problems))
        removed_after = render_to(scene, bpy.data.objects[selected["camera"]], room_dir / "removed-after.png", settings, pose)
        variant = HERE / "variants" / f"room-{room['room']:02d}-removed.blend"
        save_variant(variant, source)
        result["pairs"]["removed"].update({
            "intervention": "remove",
            "intervention_count": 1,
            "removal_key": selected["removal_members"],
            "object": selected["removal_name"],
            "support_before": selected["removal_origin"]["support"],
            "support_point_before_xyz_m": selected["removal_origin"].get("support_point_xyz_m"),
            "location_before": removal_before,
            "location_after": None,
            "visibility_before": selected["removal_visibility"],
            "other_objects_unchanged": True,
            "after_image": removed_after,
            "variant_blend": {"path": rel(variant), "sha256": sha256_file(variant)},
            "camera": pose,
            "render_settings": settings,
        })

        open_source(source)
        scene = bpy.context.scene
        before_snap = scene_snapshot()
        move_before = measure_members(selected["move_name"], selected["move_members"])
        for root_name, target in selected["root_targets"].items():
            set_world_translation(bpy.data.objects[root_name], target)
        view_update()
        move_after = measure_members(selected["move_name"], selected["move_members"])
        move_problems = []
        after_snap = scene_snapshot()
        for name in selected["move_members"]:
            if name not in before_snap or name not in after_snap:
                move_problems.append(f"{name} missing")
                continue
            qshift = sum((a - b) ** 2 for a, b in zip(before_snap[name]["quaternion"], after_snap[name]["quaternion"])) ** 0.5
            if qshift > 1e-3:
                move_problems.append(f"{name} rotation changed")
        move_problems.extend(snapshot_drift(before_snap, after_snap, set(selected["move_members"])))
        shift = sum((a - b) ** 2 for a, b in zip(move_before["bbox_center_xyz_m"], move_after["bbox_center_xyz_m"])) ** 0.5
        if shift < POOL["move"]["min_translation_m"]:
            move_problems.append(f"move too small: {shift:.4f} m")
        if move_problems:
            raise RuntimeError("Move was not a single translation: " + "; ".join(move_problems))
        moved_image = render_to(scene, bpy.data.objects[selected["camera"]], room_dir / "moved-after.png", settings, pose)
        move_variant = HERE / "variants" / f"room-{room['room']:02d}-moved.blend"
        save_variant(move_variant, source)
        result["pairs"]["moved"].update({
            "intervention": "move",
            "intervention_count": 1,
            "object": selected["move_name"],
            "moved_members": selected["move_members"],
            "support_before": selected["move_origin"]["support"],
            "support_after": selected["destination_support"],
            "location_before": move_before,
            "location_after": move_after,
            "translation_m": round(shift, 6),
            "root_targets_xyz_m": selected["root_targets"],
            "visibility_before": selected["move_visibility_before"],
            "visibility_after": selected["visibility_after"],
            "other_objects_unchanged": True,
            "rotation_preserved": True,
            "after_image": moved_image,
            "variant_blend": {"path": rel(move_variant), "sha256": sha256_file(move_variant)},
            "camera": pose,
            "render_settings": settings,
            "objects_distinct_from_removal": selected["objects_distinct"],
        })
        checks = {
            "no_change_hashes_equal": result["pairs"]["no-change"]["hashes_equal"],
            "removed_before_matches_control": pristine["removed-before"]["sha256"] == pristine["no-change-a"]["sha256"],
            "moved_before_matches_control": pristine["moved-before"]["sha256"] == pristine["no-change-a"]["sha256"],
            "removed_after_differs": removed_after["sha256"] != pristine["removed-before"]["sha256"],
            "moved_after_differs": moved_image["sha256"] != pristine["moved-before"]["sha256"],
            "move_and_removal_differ": moved_image["sha256"] != removed_after["sha256"],
            "source_unchanged": sha256_file(source) == source_hash,
        }
        result["checks"] = checks
        result["status"] = "complete" if all(checks.values()) else "rendered_check_failed"
    except Exception:
        result["failures"].append({"pair": "room", "message": traceback.format_exc()})
        result["status"] = "failed" if not result["pairs"] else "partial"
    finally:
        if sha256_file(source) != source_hash:
            result["failures"].append({"pair": "source", "message": "CRITICAL: source blend hash changed"})
            result["status"] = "failed"
            result["source_overwritten"] = True
    return result


def opaque_pair_id(room_id: int, pair_type: str) -> str:
    raw = f"{POOL['seed']}|exp010-change-pairs|room-{room_id:02d}|{pair_type}|image-only-v1".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def publish_image_only(gold: dict) -> None:
    image_dir = HERE / "image-only" / "images"
    assert_under_change_pairs(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    for old in image_dir.glob("*.png"):
        old.unlink()
    rows = []
    for room in gold["rooms"]:
        pairs = room.get("pairs") or {}
        mapping = {
            "no-change": ("first", "second"),
            "removed": ("before_image", "after_image"),
            "moved": ("before_image", "after_image"),
        }
        for pair_type, keys in mapping.items():
            pair = pairs.get(pair_type) or {}
            images = pair.get("images") if pair_type == "no-change" else None
            ordered = []
            if images:
                ordered = [images.get("first"), images.get("second")]
            else:
                ordered = [pair.get(keys[0]), pair.get(keys[1])]
            if not all(ordered):
                continue
            pair_id = opaque_pair_id(room["room"], pair_type)
            for order, image in enumerate(ordered, start=1):
                source = WORK / image["path"]
                target = image_dir / f"{pair_id}-{order}.png"
                shutil.copy2(source, target)
                digest = sha256_file(target)
                if digest != image["sha256"]:
                    raise RuntimeError(f"Image-only copy hash mismatch for room {room['room']} {pair_type}")
                image["image_only"] = rel(target)
                image["pair_id"] = pair_id
                rows.append({
                    "file": rel(target),
                    "sha256": digest,
                    "width_px": room.get("render_settings", {}).get("resolution_x"),
                    "height_px": room.get("render_settings", {}).get("resolution_y"),
                    "scene": f"{room['room']:02d}",
                    "pair_id": pair_id,
                    "order": order,
                })
    rows.sort(key=lambda row: (row["pair_id"], row["order"]))
    write_json(HERE / "image-only" / "index.json", {
        "researcher_warning": "No object names, supports, coordinates, change types, camera names, or blend paths are in this file.",
        "images": rows,
    })
    readme = HERE / "image-only" / "README.md"
    readme.write_text(
        "# Image-only change-pair files\n\n"
        "These PNGs are the pixels that could later be shown to a VLM. This folder has no object names, "
        "support names, coordinates, change-type labels, camera names, or Blender paths. "
        "The mapping from `pair_id` to the intervention is only in `researcher-only/gold-manifest.json`.\n\n"
        "Do not copy that manifest, `variants/`, or `researcher-only/` into `model-input/` or a raw-response folder.\n",
        encoding="utf-8",
    )


def source_record(room_result: dict) -> dict:
    return {
        "room": room_result["room"],
        "scene_version": room_result["scene_version"],
        "source_record": room_result["source_record"],
        "source_blend": room_result["source_blend"],
        "source_blend_sha256": room_result["source_blend_sha256"],
        "pilot_cameras": room_result["pilot_cameras"],
        "saved_render_settings": room_result.get("saved_render_settings") or room_result.get("render_settings"),
        "blender_version": room_result.get("blender_version"),
        "note": "Source identity only. The selected object, removal key, and locations are not in this file.",
    }


def write_variant_records(room_result: dict) -> None:
    folder = HERE / "researcher-only" / "variant-records"
    for pair_type in PAIR_TYPES:
        pair = (room_result.get("pairs") or {}).get(pair_type)
        if not pair:
            continue
        write_json(folder / f"room-{room_result['room']:02d}-{pair_type}.json", {
            "researcher_only": True,
            "do_not_copy_to": ["model-input", "study-runs", "raw-response"],
            "room": room_result["room"],
            "pair_type": pair_type,
            "scene_version": room_result["scene_version"],
            "camera": pair.get("camera") or room_result.get("camera"),
            "render_settings": pair.get("render_settings") or room_result.get("render_settings"),
            "pair": pair,
        })


def parse_args(argv: list[str]) -> dict:
    args = {"inventory_only": False, "rooms": []}
    tokens = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--inventory-only":
            args["inventory_only"] = True
        elif token == "--rooms":
            index += 1
            args["rooms"] = [int(part) for part in tokens[index].split(",") if part]
        elif token == "--self-test":
            args["self_test"] = True
        index += 1
    return args


def main() -> None:
    if bpy is None:
        raise SystemExit("Run this generator with Blender. The module docstring has the command.")
    args = parse_args(sys.argv)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("", encoding="utf-8")
    manifest, rooms = load_pilot_rooms()
    requested = set(args["rooms"]) or {room["room"] for room in rooms}
    pilot_before = check_pilot_hashes(manifest)
    if pilot_before:
        raise SystemExit("Pilot PNG hash mismatch before generation: " + json.dumps(pilot_before))
    existing = json.loads(GOLD_PATH.read_text(encoding="utf-8")) if GOLD_PATH.exists() and args["rooms"] else None
    by_room = {int(room["room"]): room for room in existing.get("rooms", [])} if existing else {}
    log(f"CHANGE_PAIRS start inventory_only={args['inventory_only']} rooms={sorted(requested)}")
    results = []
    critical = False
    for room in rooms:
        if room["room"] not in requested:
            continue
        source = EXP / room["editable_scene"]
        log(f"ROOM {room['room']:02d} {room['editable_scene']}")
        result = produce_room(room, source, args["inventory_only"])
        results.append(result)
        by_room[room["room"]] = result
        preview = result.get("selected_preview") or {
            "status": result["status"],
            "removal": (result.get("pairs") or {}).get("removed", {}).get("object"),
            "move": (result.get("pairs") or {}).get("moved", {}).get("object"),
        }
        log(f"ROOM {room['room']:02d} {result['status']} {json.dumps(preview, default=str)}")
        if result.get("source_overwritten"):
            critical = True
            break
        if not args["inventory_only"]:
            write_json(HERE / "source-records" / f"room-{room['room']:02d}.json", source_record(result))
            write_variant_records(result)
    ordered = [by_room[room["room"]] for room in rooms if room["room"] in by_room]
    for room in rooms:
        if room["room"] not in by_room:
            ordered.append({
                "room": room["room"],
                "status": "pending",
                "scene_version": room["editable_scene"],
                "source_record": room["source_record"],
                "source_blend": rel(EXP / room["editable_scene"]),
                "failures": [{"pair": "room", "message": "Not attempted in this run."}],
            })
    pilot_after = check_pilot_hashes(manifest)
    source_guard = []
    for room in rooms:
        path = EXP / room["editable_scene"]
        source_guard.append({"room": room["room"], "path": room["editable_scene"], "sha256": sha256_file(path)})
    gold = {
        "claim_boundary": "Generated stimuli for author screening only. Not independently validated. Not scored benchmark items. Do not send this file, variant blends, or location fields to a VLM or copy them into model-input.",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "path_base": "workspace root; every path below is relative to the Independent Research folder",
        "seed": POOL["seed"],
        "seed_formula": POOL["seed_formula"],
        "pool_id": POOL["id"],
        "pool_sha256": sha256_file(POOL_PATH),
        "generator": rel(Path(__file__).resolve()),
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "blender": results[0].get("blender_version") if results else None,
        "python": sys.version.split()[0],
        "inventory_only": args["inventory_only"],
        "pilot_hash_mismatches_after": pilot_after,
        "source_guard": source_guard,
        "rooms": ordered,
        "incomplete_rooms": [room["room"] for room in ordered if room.get("status") != "complete"],
        "image_only_id_formula": "sha256('{seed}|exp010-change-pairs|room-{room:02d}|{pair_type}|image-only-v1')[:12] stored only here",
    }
    if not args["inventory_only"]:
        publish_image_only(gold)
        write_json(GOLD_PATH, gold)
    else:
        write_json(HERE / "researcher-only" / "inventory.json", gold)
    log("CHANGE_PAIRS done " + json.dumps({"incomplete": gold["incomplete_rooms"], "pilot_mismatches": pilot_after}))
    if critical or pilot_after:
        raise SystemExit(1)


if __name__ == "__main__":
    run_self_tests()
    user_args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if "--self-test" in sys.argv or "--self-test" in user_args:
        print("SELF_TEST_OK")
    else:
        main()
