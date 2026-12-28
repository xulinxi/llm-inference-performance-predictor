"""Minimal reader for the key/value header of a GGUF model file (stdlib only).

We only need a handful of architecture numbers (layers, hidden size, heads,
feed-forward size), so large arrays such as the tokenizer vocabulary are
skipped rather than decoded.
"""
from __future__ import annotations

import struct
from pathlib import Path

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


def _read(f, fmt: str):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _read_string(f) -> str:
    return f.read(_read(f, "<Q")).decode("utf-8", "replace")


def _read_value(f, vtype: int, keep: bool):
    if vtype in _SCALARS:
        return _read(f, _SCALARS[vtype])
    if vtype == _STRING:
        return _read_string(f)
    if vtype == _ARRAY:
        etype, count = _read(f, "<I"), _read(f, "<Q")
        if etype in _SCALARS:
            size = struct.calcsize(_SCALARS[etype]) * count
            if keep and count <= 64:
                return list(struct.unpack("<" + _SCALARS[etype][1] * count, f.read(size)))
            f.seek(size, 1)
            return None
        for _ in range(count):  # arrays of strings / nested arrays: walk and drop
            _read_value(f, etype, keep=False)
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_metadata(path: str | Path) -> dict:
    """Return the scalar/string metadata of a GGUF file as a dict."""
    meta: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        meta["gguf.version"] = _read(f, "<I")
        meta["gguf.tensor_count"] = _read(f, "<Q")
        n_kv = _read(f, "<Q")
        for _ in range(n_kv):
            key = _read_string(f)
            value = _read_value(f, _read(f, "<I"), keep=True)
            if value is not None:
                meta[key] = value
    return meta


def architecture_summary(path: str | Path) -> dict:
    """The architecture numbers used as model descriptors in the benchmark."""
    meta = read_metadata(path)
    arch = meta.get("general.architecture", "")
    get = lambda name: meta.get(f"{arch}.{name}")  # noqa: E731
    return {
        "architecture": arch,
        "n_layer": get("block_count"),
        "n_embd": get("embedding_length"),
        "n_head": get("attention.head_count"),
        "n_head_kv": get("attention.head_count_kv"),
        "n_ff": get("feed_forward_length"),
        "n_ctx_train": get("context_length"),
    }


if __name__ == "__main__":
    import json
    import sys

    for p in sys.argv[1:]:
        print(Path(p).name, json.dumps(architecture_summary(p)))
