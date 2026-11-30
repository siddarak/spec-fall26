"""Reproduce the post-run author review from the frozen ledger and raw replies.

Run without arguments to verify the published review ledger. Pass --write to
regenerate it. See EXP-010-author-image-audit-2026-11-30.md for the decisions.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "protocols/EXP-010-change-score-matrix-stage-v2-2026-11-24.csv"
REVIEW = ROOT / "research/EXP-010-author-reviewed-scores-2026-11-30.csv"
MODELS = ("gemma4-e4b", "qwen3-vl-4b", "qwen3-vl-8b", "qwen3.5-4b")
EXACT = "NO_CHANGE_EXACT_REPEAT"
SHIFT = "NO_CHANGE_VIEW_SHIFT"


def audited_row(row, image_index, edits):
    record = json.loads((ROOT / row["raw_response_path"]).read_text())
    body = record["raw_response_body"]
    digest = hashlib.sha256(body.encode()).hexdigest()
    if (row["raw_response_sha256"] != digest or record["raw_response_sha256"] != digest
            or record["room"] != int(row["room_id"][-2:])
            or record["model"]["digest"] != row["model_digest"]
            or record["http_status"] != 200 or record["output_truncated"]
            or record["options"]["num_ctx"] != 32768 or record["options"]["num_predict"] != 256):
        raise ValueError("Raw record mismatch: " + row["row_id"])
    raw = json.loads(body)["message"]["content"].strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if row["response_validity"] == "VALID_JSON":
        if (not isinstance(parsed, dict) or parsed["change_type"] != row["predicted_change_class"]
                or parsed["object"] != row["json_object"] or parsed["location"] != row["json_location"]):
            raise ValueError("Parsed fields mismatch: " + row["row_id"])
    elif row["predicted_change_class"] != "INVALID":
        raise ValueError("Unexpected response status: " + row["row_id"])

    condition = row["condition"]
    room = row["room_id"]
    k = int(row["checkpoint_pairs"])
    if condition == "EDITED":
        phases = ("before", "after")
        view_sets = [range(1, k + 1)] * 2
        expected_label = edits[int(room[-2:])]
    else:
        if condition not in (EXACT, SHIFT) or k != 5:
            raise ValueError("Unexpected control: " + row["row_id"])
        phases = ("before", "before")
        view_sets = [range(1, 11, 2), range(1, 11, 2) if condition == EXACT else range(2, 11, 2)]
        expected_label = "NO_CHANGE"
    expected_images = [f"{room}/{phase}/view-{view:02d}.png"
                       for phase, views in zip(phases, view_sets) for view in views]
    submitted = [(entry["path"], entry["sha256"]) for entry in record["ordered_images"]]
    if (submitted != [(path, image_index[path]) for path in expected_images]
            or row["true_change_class"] != expected_label):
        raise ValueError("Image schedule or scene label mismatch: " + row["row_id"])
    prediction = row["predicted_change_class"]
    eligibility = row["class_eligibility"]
    instance = row["instance_score"]
    joint = row["joint_full_score"]
    reason = "retained original coding"
    if condition == "EDITED":
        if record["views"] != list(range(1, k + 1)):
            raise ValueError("Unexpected camera order: " + row["row_id"])
        if (room == "room-06" and k >= 3) or (room == "room-08" and k == 1):
            eligibility = "ELIGIBLE"
            reason = "author identified removal in submitted prefix"
            # For these recorded replies the wrong class settles the conjunction.
            # Separate object/place judgments were not made for the new rows.
            if prediction == row["true_change_class"] or row["true_change_class"] != "REMOVED":
                raise ValueError("New joint adjudication needed: " + row["row_id"])
            joint = "0"
        if instance == "UNCERTAIN":
            if room not in ("room-05", "room-09", "room-10"):
                raise ValueError("Unreviewed object dispute: " + row["row_id"])
            instance = "1"
            joint = str(int(prediction == row["true_change_class"] and row["place_score"] == "1"))
            reason = "author accepted description of the specific object"
    class_score = str(int(prediction == row["true_change_class"])) if eligibility == "ELIGIBLE" else "NA"
    return dict(row_id=row["row_id"], model_id=row["model_id"], room_id=room, condition=condition,
                checkpoint_pairs=k, true_change_class=row["true_change_class"], predicted_change_class=prediction,
                original_class_eligibility=row["class_eligibility"], reviewed_class_eligibility=eligibility,
                reviewed_class_score=class_score, original_instance_score=row["instance_score"],
                reviewed_instance_score=instance, category_score=row["category_score"], place_score=row["place_score"],
                original_joint_score=row["joint_full_score"], reviewed_joint_score=joint, review_basis=reason,
                unsupported_extra_changes=row["unsupported_extra_change_count"], abstention=row["abstention"],
                response_object=row["json_object"], response_location=row["json_location"],
                raw_response_path=row["raw_response_path"], raw_response_sha256=digest)


def fraction(rows, column):
    values = [r[column] for r in rows]
    if any(v not in ("0", "1") for v in values):
        raise ValueError(f"Unresolved {column}")
    return f"{values.count('1')}/{len(values)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    pairs = ROOT / "experiments/EXP-010-synthetic-rooms/change-pairs"
    index = json.loads((pairs / "image-only/ten-view-pilot/index.json").read_text())
    image_index = {item["file"].split("ten-view-pilot/", 1)[1]: item["sha256"] for item in index["images"]}
    key = json.loads((pairs / "researcher-only/ten-view-gold.json").read_text())
    edits = {item["room"]: item["edit"]["kind"].upper() for item in key["rooms"]}
    with FROZEN.open(newline="") as f:
        rows = [audited_row(r, image_index, edits) for r in csv.DictReader(f)]
    if len(rows) != 280 or len({r["row_id"] for r in rows}) != 280 or len({r["raw_response_path"] for r in rows}) != 280:
        raise ValueError("Expected 280 distinct primary responses")
    reasons = Counter(r["review_basis"] for r in rows)
    if sorted(reasons.values()) != [18, 20, 242]:
        raise ValueError(f"Unexpected source ledger or review: {reasons}")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.write:
        REVIEW.write_bytes(buf.getvalue().encode())
    elif REVIEW.read_bytes() != buf.getvalue().encode():
        raise ValueError("Saved author-review ledger differs from reproduced rows")

    print("Model | 1, 3, 5, 7, 10 pairs | five-pair additions/removals | ten-pair joint | repeat/shift alarms")
    for model in MODELS:
        subset = [r for r in rows if r["model_id"] == model and r["reviewed_class_eligibility"] == "ELIGIBLE"]
        edited = [r for r in subset if r["condition"] == "EDITED"]
        checkpoints = [fraction([r for r in edited if r["checkpoint_pairs"] == k], "reviewed_class_score")
                       for k in (1, 3, 5, 7, 10)]
        by_type = [fraction([r for r in edited if r["checkpoint_pairs"] == 5 and r["true_change_class"] == c],
                            "reviewed_class_score") for c in ("ADDED", "REMOVED")]
        joint = fraction([r for r in edited if r["checkpoint_pairs"] == 10], "reviewed_joint_score")
        alarms = []
        for condition in (EXACT, SHIFT):
            controls = [r for r in subset if r["condition"] == condition]
            alarms.append(f"{sum(r['predicted_change_class'] in ('ADDED', 'REMOVED') for r in controls)}/{len(controls)}")
        print(" | ".join((model, ", ".join(checkpoints), ", ".join(by_type), joint, ", ".join(alarms))))

    print("Actual condition | said added, removed, no change, invalid, cannot tell (five pairs)")
    pools = [(cls, [r for r in rows if r["condition"] == "EDITED" and r["true_change_class"] == cls])
             for cls in ("ADDED", "REMOVED")]
    pools.extend((cls, [r for r in rows if r["condition"] == cls]) for cls in (EXACT, SHIFT))
    for label, pool in pools:
        counts = Counter(r["predicted_change_class"] for r in pool
                         if r["checkpoint_pairs"] == 5 and r["reviewed_class_eligibility"] == "ELIGIBLE")
        print(label, *(counts[tag] for tag in ("ADDED", "REMOVED", "NO_CHANGE", "INVALID", "CANNOT_TELL")))
    eligible = [r for r in rows if r["reviewed_class_eligibility"] == "ELIGIBLE"]
    extras = [int(r["unsupported_extra_changes"]) for r in eligible if r["condition"] == "EDITED"]
    print("Additional unsupported edits / replies containing them:", sum(extras), sum(x > 0 for x in extras))
    print("Explicit abstentions on eligible calls:", sum(int(r["abstention"]) for r in eligible))

    print("Room | actual edit | Gemma 4 E4B | Qwen3-VL 4B | Qwen3-VL 8B | Qwen3.5 4B (5, 10 pairs per model)")
    by_cell = {(r["room_id"], r["model_id"], r["checkpoint_pairs"]): r for r in rows if r["condition"] == "EDITED"}
    for room in key["rooms"]:
        room_id = f"room-{room['room']:02d}"
        edit = room["edit"]
        cells = [room_id, edit["kind"] + " " + edit["object"]]
        for model in MODELS:
            pair = []
            for k in (5, 10):
                row = by_cell[room_id, model, k]
                if row["reviewed_class_eligibility"] != "ELIGIBLE":
                    raise ValueError("Ineligible room in reported comparison: " + row["row_id"])
                if row["reviewed_class_score"] == "0":
                    pair.append("Miss")
                elif row["reviewed_instance_score"] in ("0", "1"):
                    pair.append("Both" if row["reviewed_instance_score"] == "1" else "Type")
                else:
                    raise ValueError("Unresolved object identity: " + row["row_id"])
            cells.append(", ".join(pair))
        print(" | ".join(cells))


if __name__ == "__main__":
    main()
