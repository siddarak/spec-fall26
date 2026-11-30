#!/usr/bin/env python3
"""Run a master-locked, image-only VLM protocol against local Ollama.

The only study inputs read here are model-input/input-manifest.json, its PNGs,
and a locked protocol JSON in model-input/. No answer key is accepted.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "model-input"
IMAGE_DIR = INPUT_DIR / "images"
INPUT_MANIFEST = INPUT_DIR / "input-manifest.json"
OUTPUT_DIR = ROOT / "study-runs"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
IMAGE_NAME = re.compile(r"images/(sequence_[0-9]{2})_image_([0-9]{2})\.png\Z")
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
OPTION_KEYS = {"num_ctx", "num_predict", "temperature", "top_p", "top_k", "seed"}
TIMEOUT_SECONDS = 900
KEEP_ALIVE = "5m"


class InputError(Exception):
    pass


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exact_keys(obj: object, keys: set[str], where: str) -> dict:
    if not isinstance(obj, dict) or set(obj) != keys:
        raise InputError(f"{where} must have exactly these fields: {sorted(keys)}")
    return obj


def safe_id(value: object, where: str) -> str:
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise InputError(f"{where} needs a simple nonempty identifier")
    return value


def json_bytes(data: bytes, path: Path) -> dict:
    try:
        value = json.loads(data)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InputError(f"Could not read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise InputError(f"{path} must contain a JSON object")
    return value


def json_file(path: Path) -> dict:
    return json_bytes(path.read_bytes(), path)


def load_images() -> tuple[dict, str]:
    manifest_bytes = INPUT_MANIFEST.read_bytes()
    manifest = json_bytes(manifest_bytes, INPUT_MANIFEST)
    exact_keys(manifest, {"purpose", "status", "images"}, "input manifest")
    entries = manifest["images"]
    if not isinstance(entries, list) or not entries:
        raise InputError("Input manifest needs an image list")
    catalog: dict[str, dict] = {}
    seen_order: set[tuple[str, int]] = set()
    for index, entry in enumerate(entries):
        exact_keys(entry, {"sequence", "order", "image", "sha256"}, f"image {index}")
        rel = entry["image"]
        match = IMAGE_NAME.fullmatch(rel) if isinstance(rel, str) else None
        if not match or entry["sequence"] != match.group(1):
            raise InputError(f"Invalid anonymous image path at index {index}")
        order = entry["order"]
        if type(order) is not int or order != int(match.group(2)) or order < 1:
            raise InputError(f"Invalid image order for {rel}")
        if (entry["sequence"], order) in seen_order or rel in catalog:
            raise InputError(f"Duplicate image entry: {rel}")
        seen_order.add((entry["sequence"], order))
        path = (INPUT_DIR / rel).resolve(strict=True)
        if path.parent != IMAGE_DIR.resolve() or not path.is_file():
            raise InputError(f"Image must be a regular file directly in images/: {rel}")
        image_bytes = path.read_bytes()
        if not image_bytes.startswith(PNG_MAGIC):
            raise InputError(f"Image is not a PNG: {rel}")
        expected = entry["sha256"]
        actual = sha256(image_bytes)
        if not isinstance(expected, str) or not SHA256.fullmatch(expected) or actual != expected:
            raise InputError(f"Image SHA-256 mismatch: {rel}")
        catalog[rel] = {
            "sequence": entry["sequence"],
            "order": order,
            "sha256": actual,
            "size_bytes": len(image_bytes),
        }
    return catalog, sha256(manifest_bytes)


def load_protocol(path: Path, catalog: dict, manifest_hash: str) -> tuple[dict, str]:
    resolved = path.resolve(strict=True)
    if resolved.parent != INPUT_DIR.resolve() or not resolved.name.startswith("locked-"):
        raise InputError("The locked protocol must be a locked-*.json file in model-input/")
    protocol_bytes = resolved.read_bytes()
    protocol = json_bytes(protocol_bytes, resolved)
    exact_keys(
        protocol,
        {"schema_version", "status", "protocol_id", "input_manifest_sha256", "models", "options", "think", "items"},
        "protocol",
    )
    if protocol["schema_version"] != 1 or protocol["status"] != "locked":
        raise InputError("Protocol must use schema_version 1 and status locked")
    safe_id(protocol["protocol_id"], "protocol_id")
    if protocol["input_manifest_sha256"] != manifest_hash:
        raise InputError("Locked protocol does not match the current input manifest SHA-256")

    models = protocol["models"]
    if not isinstance(models, list) or len(models) != 3:
        raise InputError("The master must lock exactly three models")
    tags: set[str] = set()
    for index, model in enumerate(models):
        exact_keys(model, {"tag", "digest"}, f"model {index}")
        tag = model["tag"]
        digest = model["digest"]
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9_./:-]+", tag) or ":" not in tag:
            raise InputError(f"Model {index} needs a complete model:tag")
        if tag in tags or not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise InputError(f"Duplicate model or invalid digest for {tag}")
        tags.add(tag)

    options = exact_keys(protocol["options"], OPTION_KEYS, "options")
    for key in ("num_ctx", "num_predict", "top_k"):
        if type(options[key]) is not int or options[key] < (0 if key == "top_k" else 1):
            raise InputError(f"options.{key} must be an integer in range")
    if type(options["seed"]) is not int or options["seed"] < 0:
        raise InputError("options.seed must be a nonnegative integer")
    if type(options["temperature"]) not in (int, float) or options["temperature"] < 0:
        raise InputError("options.temperature must be nonnegative")
    if type(options["top_p"]) not in (int, float) or not 0 < options["top_p"] <= 1:
        raise InputError("options.top_p must be in (0, 1]")
    if type(protocol["think"]) is not bool:
        raise InputError("think must be explicitly true or false for every model")

    items = protocol["items"]
    if not isinstance(items, list) or not items:
        raise InputError("Protocol needs at least one item")
    item_ids: set[str] = set()
    for index, item in enumerate(items):
        exact_keys(item, {"id", "sequence", "condition", "turns"}, f"item {index}")
        item_id = safe_id(item["id"], f"item {index} id")
        safe_id(item["condition"], f"item {index} condition")
        if item_id in item_ids:
            raise InputError(f"Duplicate item ID: {item_id}")
        item_ids.add(item_id)
        sequence = item["sequence"]
        if sequence not in {entry["sequence"] for entry in catalog.values()}:
            raise InputError(f"Unknown sequence for {item_id}")
        turns = item["turns"]
        if not isinstance(turns, list) or not turns:
            raise InputError(f"{item_id} needs at least one turn")
        used_images: set[str] = set()
        for turn_index, turn in enumerate(turns):
            exact_keys(turn, {"text", "images"}, f"{item_id} turn {turn_index}")
            if not isinstance(turn["text"], str) or (turn_index < len(turns) - 1 and turn["text"] != ""):
                raise InputError(f"Only the last turn of {item_id} may contain question text")
            if not isinstance(turn["images"], list):
                raise InputError(f"{item_id} turn {turn_index} needs an images list")
            for rel in turn["images"]:
                if not isinstance(rel, str) or rel not in catalog or catalog[rel]["sequence"] != sequence:
                    raise InputError(f"{item_id} refers to an image outside its sequence")
                if rel in used_images:
                    raise InputError(f"{item_id} repeats an image")
                used_images.add(rel)
        if not turns[-1]["text"].strip():
            raise InputError(f"{item_id} needs question text in its last turn")
    return protocol, sha256(protocol_bytes)


def api(method: str, route: str, payload: bytes | None = None, timeout: int = 20) -> tuple[int, str]:
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        connection.request(method, route, body=payload, headers=headers)
        response = connection.getresponse()
        body = response.read().decode("utf-8", errors="replace")
        return response.status, body
    finally:
        connection.close()


def local_models() -> tuple[dict, dict]:
    status, body = api("GET", "/api/tags")
    if status != 200:
        raise InputError(f"Local Ollama /api/tags returned HTTP {status}: {body[:500]}")
    try:
        models = json.loads(body)["models"]
    except (ValueError, KeyError, TypeError) as exc:
        raise InputError("Could not parse local Ollama model list") from exc
    if not isinstance(models, list):
        raise InputError("Local Ollama model list is malformed")
    version_status, version_body = api("GET", "/api/version")
    if version_status != 200:
        raise InputError(f"Local Ollama /api/version returned HTTP {version_status}")
    try:
        version = json.loads(version_body)
    except ValueError as exc:
        raise InputError("Could not parse local Ollama version") from exc
    return {model["name"]: model for model in models}, version


def verify_models(locked_models: list[dict], available: dict) -> list[dict]:
    verified = []
    for locked in locked_models:
        tag = locked["tag"]
        model = available.get(tag)
        if model is None:
            raise InputError(f"Locked model is not installed locally: {tag}")
        if model.get("digest") != locked["digest"]:
            raise InputError(f"Local digest changed for {tag}")
        if model.get("remote_host") or model.get("remote_model") or model.get("size", 0) < 1_000_000:
            raise InputError(f"Remote or incomplete model is not allowed: {tag}")
        if "vision" not in model.get("capabilities", []):
            raise InputError(f"Model does not advertise vision capability: {tag}")
        verified.append(model)
    return verified


def show_models(locked_models: list[dict], think: bool) -> list[dict]:
    shown = []
    for locked in locked_models:
        status, body = api("POST", "/api/show", json.dumps({"model": locked["tag"]}).encode("utf-8"))
        if status != 200:
            raise InputError(f"Local Ollama /api/show failed for {locked['tag']}: HTTP {status}")
        try:
            info = json.loads(body)
        except ValueError as exc:
            raise InputError(f"Could not parse model information for {locked['tag']}") from exc
        thinking = info.get("thinking")
        if not isinstance(thinking, dict) or think not in thinking.get("values", []):
            raise InputError(f"Locked think setting is unsupported for {locked['tag']}")
        shown.append({
            "tag": locked["tag"],
            "digest": locked["digest"],
            "thinking": thinking,
            "parameters": info.get("parameters"),
            "capabilities": info.get("capabilities"),
        })
    return shown


def request_for(item: dict, model: dict, protocol: dict, catalog: dict) -> tuple[bytes, list[dict]]:
    messages = []
    ordered_images = []
    for turn_index, turn in enumerate(item["turns"]):
        message = {"role": "user", "content": turn["text"]}
        if turn["images"]:
            encoded = []
            for image_index, rel in enumerate(turn["images"]):
                image_bytes = (INPUT_DIR / rel).read_bytes()
                actual = sha256(image_bytes)
                if actual != catalog[rel]["sha256"]:
                    raise InputError(f"Image changed since preflight: {rel}")
                encoded.append(base64.b64encode(image_bytes).decode("ascii"))
                ordered_images.append({
                    "turn_index": turn_index,
                    "image_index": image_index,
                    "path": rel,
                    "sha256": actual,
                    "size_bytes": len(image_bytes),
                })
            message["images"] = encoded
        messages.append(message)
    payload = {
        "model": model["tag"],
        "messages": messages,
        "stream": False,
        "think": protocol["think"],
        "options": protocol["options"],
        "keep_alive": KEEP_ALIVE,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), ordered_images


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run(protocol: dict, protocol_hash: str, manifest_hash: str, catalog: dict, verified: list[dict], shown: list[dict], version: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUTPUT_DIR / f"{stamp}-{protocol['protocol_id']}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    records_dir = run_dir / "records"
    records_dir.mkdir()
    summary = {
        "status": "running",
        "started_at_utc": now_utc(),
        "protocol_sha256": protocol_hash,
        "input_manifest_sha256": manifest_hash,
        "ollama_version": version,
        "ollama_host": "127.0.0.1:11434",
        "verified_models": verified,
        "model_parameters_and_thinking": shown,
        "locked_protocol": protocol,
        "request_settings": {"stream": False, "think": protocol["think"], "options": protocol["options"], "keep_alive": KEEP_ALIVE},
        "timeout_seconds": TIMEOUT_SECONDS,
        "planned_calls": len(protocol["items"]) * len(protocol["models"]),
        "recorded_calls": 0,
    }
    atomic_json(run_dir / "run.json", summary)
    call_index = 0
    for item in protocol["items"]:
        for model in protocol["models"]:
            call_index += 1
            record = {
                "call_index": call_index,
                "item_id": item["id"],
                "sequence": item["sequence"],
                "condition": item["condition"],
                "model_tag": model["tag"],
                "model_digest": model["digest"],
                "prompt": item["turns"][-1]["text"],
                "turns_without_image_bytes": item["turns"],
                "request_settings": summary["request_settings"],
                "started_at_utc": now_utc(),
            }
            start = time.monotonic()
            try:
                if sha256(INPUT_MANIFEST.read_bytes()) != manifest_hash:
                    raise InputError("Input manifest changed after preflight")
                available, _ = local_models()
                verify_models([model], available)
                payload, ordered_images = request_for(item, model, protocol, catalog)
                record["ordered_images"] = ordered_images
                record["request_sha256"] = sha256(payload)
                api_start = time.monotonic()
                status, body = api("POST", "/api/chat", payload, timeout=TIMEOUT_SECONDS)
                record["api_wall_seconds"] = round(time.monotonic() - api_start, 6)
                record["http_status"] = status
                record["raw_response_body"] = body
                record["raw_response_sha256"] = sha256(body.encode("utf-8"))
                if status != 200:
                    raise InputError(f"Ollama returned HTTP {status}")
                response = json.loads(body)
                if response.get("model") != model["tag"] or response.get("done") is not True:
                    raise InputError("Ollama returned a mismatched or incomplete response")
                record["status"] = "ok"
            except (OSError, ValueError, InputError, http.client.HTTPException) as exc:
                record["status"] = "failed"
                record["error_type"] = type(exc).__name__
                record["error_message"] = str(exc)
            record["ended_at_utc"] = now_utc()
            record["wall_seconds"] = round(time.monotonic() - start, 6)
            atomic_json(records_dir / f"{call_index:04d}.json", record)
            summary["recorded_calls"] = call_index
            if record["status"] != "ok":
                summary["status"] = "aborted"
                summary["failure_record"] = f"records/{call_index:04d}.json"
                summary["ended_at_utc"] = now_utc()
                atomic_json(run_dir / "run.json", summary)
                return run_dir
            atomic_json(run_dir / "run.json", summary)
    summary["status"] = "complete"
    summary["ended_at_utc"] = now_utc()
    atomic_json(run_dir / "run.json", summary)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-inputs", action="store_true", help="Verify the manifest and every PNG; no Ollama access")
    action.add_argument("--preflight", action="store_true", help="Check a locked protocol and local models; no VLM calls")
    action.add_argument("--run", action="store_true", help="Run the locked protocol and log raw calls")
    parser.add_argument("--protocol", type=Path, help="Master-supplied model-input/locked-*.json")
    args = parser.parse_args()
    try:
        catalog, manifest_hash = load_images()
        if args.check_inputs:
            print(json.dumps({"images_verified": len(catalog), "input_manifest_sha256": manifest_hash}, indent=2))
            return 0
        if args.protocol is None:
            raise InputError("--protocol is required for preflight and run")
        protocol, protocol_hash = load_protocol(args.protocol, catalog, manifest_hash)
        available, version = local_models()
        verified = verify_models(protocol["models"], available)
        shown = show_models(protocol["models"], protocol["think"])
        if sha256(INPUT_MANIFEST.read_bytes()) != manifest_hash:
            raise InputError("Input manifest changed during preflight")
        if args.preflight:
            print(json.dumps({
                "status": "ready_no_model_calls_made",
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": protocol_hash,
                "input_manifest_sha256": manifest_hash,
                "ollama_version": version,
                "models": [{"tag": model["name"], "digest": model["digest"]} for model in verified],
                "model_parameters_and_thinking": shown,
                "items": len(protocol["items"]),
                "planned_calls": len(protocol["items"]) * len(verified),
                "locked_protocol": protocol,
            }, indent=2, ensure_ascii=False))
            return 0
        run_dir = run(protocol, protocol_hash, manifest_hash, catalog, verified, shown, version)
        result = json_file(run_dir / "run.json")
        print(json.dumps({"run_dir": str(run_dir), "status": result["status"], "recorded_calls": result["recorded_calls"]}, indent=2))
        return 0 if result["status"] == "complete" else 2
    except (OSError, InputError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
