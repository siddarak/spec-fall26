"""Export only ordered PNGs and hashes for the ten-room pilot model run."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GOLD = ROOT / "researcher-only" / "ten-view-gold.json"
OUTPUT = ROOT / "image-only" / "ten-view-pilot"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    gold = json.loads(GOLD.read_text())
    rooms = sorted(gold["rooms"], key=lambda entry: entry["room"])
    if len(rooms) != 10 or any(room["status"] != "generated_unreviewed" for room in rooms):
        raise RuntimeError("Ten successful room generations are required")
    rows = []
    for room in rooms:
        room_id = room["room"]
        for phase in ("before", "after"):
            images = room[phase]
            if len(images) != 10:
                raise RuntimeError(f"Room {room_id} {phase} does not have ten images")
            for index, entry in enumerate(images, 1):
                source = ROOT / entry["path"]
                if sha256(source) != entry["sha256"]:
                    raise RuntimeError(f"Source image checksum mismatch: {source}")
                target = OUTPUT / f"room-{room_id:02d}" / phase / f"view-{index:02d}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                if sha256(target) != entry["sha256"]:
                    raise RuntimeError(f"Export checksum mismatch: {target}")
                rows.append({"room": room_id, "phase": phase, "view": index,
                             "file": target.relative_to(ROOT).as_posix(),
                             "sha256": entry["sha256"],
                             "width_px": entry["width_px"], "height_px": entry["height_px"]})
    index = {"purpose": "Answer-free images for the ten-room before/after pilot",
             "status": "generated_unreviewed; questions and scoring not locked",
             "image_count": len(rows), "rooms": 10, "views_per_phase_per_room": 10,
             "images": rows}
    (OUTPUT / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    (OUTPUT / "README.md").write_text(
        "# Ten-room image-only pilot\n\n"
        "Each room has ten ordered `before` views and ten camera-matched `after` views. "
        "The directory and index contain no object-change labels, Blender files, or answer keys. "
        "These images have not yet had the researcher's model-sized image review. "
        "Questions and scoring must be locked before an accuracy claim.\n"
    )
    print(f"Exported {len(rows)} verified PNGs to {OUTPUT}")


if __name__ == "__main__":
    main()
