"""Shared container format. Both the header and payload count toward the rate."""

import json


MAGIC = b"MEC2"


def pack(bitstream, metadata):
    """Serialize codec output to MEC2 + uint32 header length + UTF-8 JSON + payload."""
    if type(bitstream) is not bytes or not bitstream:
        raise ValueError("encode() must return a nonempty bytes payload.")
    if type(metadata) is not dict:
        raise ValueError("encode() metadata must be a JSON object (dict).")
    try:
        header = json.dumps(metadata, ensure_ascii=False, allow_nan=False,
                            sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, OverflowError) as exc:
        raise ValueError("Metadata must contain JSON-compatible keys and values.") from exc
    if len(header) > 0xffffffff:
        raise ValueError("Metadata exceeds the container header limit.")
    return MAGIC + len(header).to_bytes(4, "big") + header + bitstream


def unpack(data):
    """Recover the payload and the JSON-decoded metadata actually available to decode()."""
    if type(data) is not bytes or len(data) < 10 or data[:4] != MAGIC:
        raise ValueError("Invalid MEC2 container.")
    header_end = 8 + int.from_bytes(data[4:8], "big")
    if header_end >= len(data):
        raise ValueError("Truncated MEC2 header or empty payload.")
    try:
        metadata = json.loads(data[8:header_end].decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid JSON metadata.") from exc
    if type(metadata) is not dict:
        raise ValueError("Expected a JSON object.")
    return data[header_end:], metadata
