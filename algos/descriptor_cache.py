"""Content-keyed, atomic descriptor caches. Legacy name-only files are ignored."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


_HASH_CHUNK_BYTES = 1024 * 1024


def _digest(path):
    """Return the full streaming SHA-256 content digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_HASH_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(frames, image_dir, model_dir, settings):
    """Include ordered image bytes and model inputs, but exclude graph-only parameters."""
    root = Path(image_dir).resolve()
    model = Path(model_dir).resolve()
    weights = sorted(p for p in model.iterdir()
                     if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".pt"})
    workers = max(1, min(8, int(os.environ.get("AERO3R_IMAGE_LOAD_WORKERS", "8"))))
    image_paths = [root / name for name in frames]
    if len(image_paths) > 1 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            image_digests = list(pool.map(_digest, image_paths))
    else:
        image_digests = [_digest(p) for p in image_paths]
    inputs = {
        "schema": 3, "settings": settings,
        "root": str(root), "images": list(zip(frames, image_digests)),
        "model": str(model), "files": [(p.name, _digest(p)) for p in weights],
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def save_array(path, key, array):
    # One archive per stage keeps each array inseparable from its own metadata.
    target = Path(path)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        try:
            np.savez(tmp, key=key, shape=array.shape, data=array)
            tmp.close()
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load_array(path, key, rows, ndim):
    if os.environ.get("AERO3R_FORCE_REBUILD") == "1":
        return None
    try:
        with open(path, "rb") as stream, np.load(stream, allow_pickle=False) as archive:
            if archive["key"].item() != key:
                return None
            shape = tuple(archive["shape"])
            if len(shape) != ndim or shape[0] != rows or min(shape) <= 0:
                return None
            data = archive["data"]
            if data.shape == shape and data.dtype == np.float32:
                return data
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        print(f"Ignoring damaged descriptor cache {path}: {exc}")
    return None
