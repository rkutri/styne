"""Portable storage of the numerical experiments' arrays and chain readouts."""
import hashlib
import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

schema = 1


def json_value(value):
    """``value`` in plain JSON types, with non-finite floats spelled out."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": str(value)}
    return value

def restore_value(value):
    """Inverse of 'json_value' for the non-finite floats."""
    if isinstance(value, dict):
        if set(value) == {"nonfinite"}:
            return float(value["nonfinite"])
        return {key: restore_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [restore_value(item) for item in value]
    return value

def canonical(value) -> str:
    return json.dumps(json_value(value), sort_keys=True, allow_nan=False,
                      separators=(",", ":"))

def digest(value) -> str:
    """SHA-256 of the canonical JSON of ``value``."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def shared_access(operation, attempts=40):
    """``operation()``, retried while another process holds the file.

    On Windows a reader opens a file without delete sharing, so replacing
    it fails while the reader holds it, and opening it fails while it is
    being replaced. Both last moments, so a bounded wait suffices.
    """
    for attempt in range(attempts):
        try:
            return operation()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.5, 0.01 * 2 ** attempt))

def atomic_write(path, writer):
    """Write through ``writer(stream)`` to a temporary file, then replace.

    A reader sees the old file or the complete new one, never a part.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", dir=path.parent, suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        shared_access(lambda: os.replace(temporary, path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def write_json(path, value):
    payload = (json.dumps(json_value(value), indent=2, sort_keys=True,
                          allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(payload))

def read_json(path):
    text = shared_access(lambda: Path(path).read_text(encoding="utf-8"))
    return restore_value(json.loads(text))

def save_bundle(path, identity, metadata, arrays=None):
    """Arrays and a JSON record in one compressed archive, without pickle.

    ``identity`` names the run that wrote it, and loading checks it.
    """
    arrays = dict(arrays or {})
    if "__record__" in arrays or any(
            np.asarray(array).dtype.hasobject for array in arrays.values()):
        raise ValueError("Object arrays and reserved keys are not allowed.")
    document = {"schema": schema, "identity": identity, "metadata": metadata}
    arrays["__record__"] = np.array(canonical(document))
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))

def load_bundle(path, identity=None):
    with np.load(path, allow_pickle=False) as archive:
        document = restore_value(json.loads(str(archive["__record__"])))
        if document.get("schema") != schema:
            raise ValueError("Unsupported artifact schema.")
        if identity is not None \
                and document["identity"] != restore_value(json_value(identity)):
            raise ValueError("Artifact identity mismatch, start a new run.")
        arrays = {key: archive[key] for key in archive.files
                  if key != "__record__"}
    return document, arrays

def save_object(path, identity, value):
    """Persist nested dicts, lists, arrays and parameters exactly."""
    arrays = {}

    def pack(item):
        if hasattr(item, "coordinate"):
            return {"__vector__": pack(np.asarray(item.coordinate))}
        if isinstance(item, np.ndarray):
            key = "array_" + str(len(arrays))
            arrays[key] = item
            return {"__array__": key}
        if isinstance(item, dict):
            return {key: pack(part) for key, part in item.items()}
        if isinstance(item, (list, tuple)):
            return [pack(part) for part in item]
        return item

    save_bundle(path, identity, pack(value), arrays)

def load_object(path, identity=None):
    document, arrays = load_bundle(path, identity)

    def unpack(item):
        if isinstance(item, dict):
            if set(item) == {"__vector__"}:
                from styne.parameter import Vector
                return Vector(unpack(item["__vector__"]))
            if set(item) == {"__array__"}:
                return arrays[item["__array__"]]
            return {key: unpack(part) for key, part in item.items()}
        if isinstance(item, list):
            return [unpack(part) for part in item]
        return item

    return unpack(document["metadata"])

def load_checkpoint(path, identity, series=None):
    """The state and selected series of a chunked checkpoint.

    ``series`` defaults to every saved series.  Selecting names leaves the
    other immutable shards on disk, which lets reporting load only the arrays
    needed for one reduction.
    """
    payload = load_object(path, identity)
    manifest = payload.pop("_chunkedSeries", None)
    if manifest is None:
        return payload
    selected = None if series is None else set(series)
    for key, entry in manifest.items():
        if selected is not None and key not in selected:
            continue
        pieces = []
        position = 0
        for part in entry["parts"]:
            if part["start"] != position or part["stop"] <= position:
                raise ValueError("Checkpoint shard offsets are not contiguous.")
            expected = {"parent": identity, "series": key,
                        "start": part["start"], "stop": part["stop"]}
            values = np.asarray(
                load_object(Path(path).parent / part["file"], expected)
            )
            if values.dtype != np.dtype(entry["dtype"]) \
                    or values.shape[entry["axis"]] != part["stop"] - position:
                raise ValueError("Checkpoint shard shape or dtype mismatch.")
            pieces.append(values)
            position = part["stop"]
        if position != entry["shape"][entry["axis"]]:
            raise ValueError("Checkpoint shard count mismatch.")
        payload[key] = np.concatenate(pieces, axis=entry["axis"]) if pieces \
            else np.empty(entry["shape"], dtype=entry["dtype"])
    return payload

def append_checkpoint(path, identity, state, newSeries, axes):
    """Write ``state`` and append only the new samples of each series.

    Each append adds one immutable shard per series beside the checkpoint,
    so a resume never rewrites the samples already kept.
    """
    path = Path(path)
    previous = load_object(path, identity) if path.exists() else {}
    manifest = {
        key: {**entry, "parts": list(entry["parts"])}
        for key, entry in previous.get("_chunkedSeries", {}).items()
    }
    for key, axis in axes.items():
        values = np.asarray(newSeries[key])
        entry = manifest.setdefault(key, {
            "axis": axis, "shape": [*values.shape[:axis], 0, *values.shape[axis + 1:]],
            "dtype": str(values.dtype), "parts": [],
        })
        if entry["axis"] != axis or values.dtype != np.dtype(entry["dtype"]):
            raise ValueError("Checkpoint series axis or dtype changed.")
        start = entry["shape"][axis]
        stop = start + values.shape[axis]
        if stop > start:
            write_shard(path, identity, key, start, stop, values, entry)
        entry["shape"][axis] = stop
    save_object(path, identity, dict(state, _chunkedSeries=manifest))

def write_shard(path, identity, key, start, stop, values, entry):
    directory = path.with_name(path.name + ".chunks")
    directory.mkdir(parents=True, exist_ok=True)
    shard = directory / f"{key}-{start:012d}-{stop:012d}.npz"
    expected = {"parent": identity, "series": key, "start": start, "stop": stop}
    save_object(shard, expected, values)
    entry["parts"].append({"file": shard.relative_to(path.parent).as_posix(),
                           "start": start, "stop": stop})
