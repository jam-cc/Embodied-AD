"""Fingerprint the actual inputs, including extracted geometry, rather than stale archive names."""
from hashlib import sha256
import json
from pathlib import Path


def fingerprint(config, paths):
    h = sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode())
    for group, path in enumerate(paths):
        path = Path(path)
        files = sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]
        for f in files:
            key = f.relative_to(path) if f != path else f.name
            h.update(f"\0{group}/{key}\0{f.stat().st_size}\0".encode())
            with f.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
    return h.hexdigest()


def load_cache(path, signature):
    try:
        data = json.loads(Path(path).read_text())
        if isinstance(data, dict) and data.get("signature") == signature:
            return data
    except (FileNotFoundError, ValueError):
        pass
    return None
