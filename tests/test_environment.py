import sys
from importlib.metadata import version
from pathlib import Path


def test_supported_environment():
    assert sys.version_info[:2] == (3, 12)
    for line in (
        (Path(__file__).resolve().parents[1] / "requirements.txt")
        .read_text()
        .splitlines()
    ):
        package, expected = line.split("==")
        assert version(package) == expected
