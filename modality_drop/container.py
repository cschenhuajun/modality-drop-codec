"""Deterministic self-contained container for the method."""
from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping


MAGIC = b"MMVCO1\0\0"
PREFIX = struct.Struct("<8sI")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def pack_container(metadata: Mapping, parts: Mapping[str, bytes]) -> bytes:
    if not parts or any(not name or not isinstance(payload, bytes) for name, payload in parts.items()):
        raise RuntimeError("depth stream requires named byte payloads")
    ordered_names = sorted(parts)
    header = {
        "schema": 1,
        "metadata": dict(metadata),
        "parts": [
            {"name": name, "bytes": len(parts[name]), "sha256": _sha256(parts[name])}
            for name in ordered_names
        ],
    }
    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return b"".join(
        [PREFIX.pack(MAGIC, len(header_bytes)), header_bytes]
        + [parts[name] for name in ordered_names]
    )


def unpack_container(payload: bytes) -> tuple[dict, dict[str, bytes]]:
    if len(payload) < PREFIX.size:
        raise RuntimeError("truncated depth stream prefix")
    magic, header_length = PREFIX.unpack_from(payload, 0)
    if magic != MAGIC or header_length <= 0:
        raise RuntimeError("unsupported depth stream")
    header_end = PREFIX.size + header_length
    if header_end > len(payload):
        raise RuntimeError("truncated depth stream header")
    try:
        header = json.loads(payload[PREFIX.size:header_end])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("invalid depth stream JSON header") from error
    if header.get("schema") != 1 or not isinstance(header.get("parts"), list):
        raise RuntimeError("invalid depth stream schema")
    offset = header_end
    parts = {}
    for entry in header["parts"]:
        name = entry.get("name")
        length = entry.get("bytes")
        if not isinstance(name, str) or not name or name in parts:
            raise RuntimeError("invalid or duplicate depth stream part")
        if not isinstance(length, int) or length < 0 or offset + length > len(payload):
            raise RuntimeError("truncated depth stream part")
        part = payload[offset : offset + length]
        offset += length
        if _sha256(part) != entry.get("sha256"):
            raise RuntimeError("depth stream part hash differs")
        parts[name] = part
    if offset != len(payload):
        raise RuntimeError("depth stream has trailing bytes")
    metadata = header.get("metadata")
    if not isinstance(metadata, dict):
        raise RuntimeError("depth stream metadata must be an object")
    return metadata, parts
