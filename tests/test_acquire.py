from io import BytesIO
import hashlib

import pytest
from src import data


def test_download_cache_and_corruption(tmp_path, monkeypatch):
    content = b"original bytes"
    monkeypatch.setattr(
        data,
        "SOURCE",
        dict(
            source_url="example",
            size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        ),
    )
    monkeypatch.setattr(data, "urlopen", lambda *a, **kw: BytesIO(content))
    path = data.acquire(tmp_path)
    assert path.read_bytes() == content

    def offline(*a, **kw):
        raise OSError("offline")

    monkeypatch.setattr(data, "urlopen", offline)
    assert data.acquire(tmp_path) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        data.acquire(tmp_path)
    with pytest.raises(RuntimeError, match="offline"):
        data.acquire(tmp_path / "fresh")
