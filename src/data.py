import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = json.loads((ROOT / "source.json").read_text())


def acquire(folder=ROOT / "data" / "raw"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "example.csv"
    cached = path.exists()
    try:
        if cached:
            content = path.read_bytes()
        else:
            with urlopen(SOURCE["source_url"], timeout=60) as response:
                content = response.read()
    except OSError as exc:
        raise RuntimeError(f"Cannot retrieve experiment data: {exc}") from exc
    if (
        len(content) != SOURCE["size_bytes"]
        or hashlib.sha256(content).hexdigest() != SOURCE["sha256"]
    ):
        raise ValueError(
            "Dataset checksum or size mismatch. Inspect the source or cached file."
        )
    if not cached:
        with NamedTemporaryFile(dir=folder, delete=False) as temp:
            temp.write(content)
        Path(temp.name).replace(path)
    return path
