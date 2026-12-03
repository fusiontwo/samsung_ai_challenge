"""The vendored official client must be byte-identical to the pinned commit."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "third_party/official_challenge"


def test_official_client_unmodified():
    for line in (ROOT / "2627.SHA256SUMS").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
