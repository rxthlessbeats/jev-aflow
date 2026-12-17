"""The six AFlow benchmarks, from the tarball the AFlow repo distributes."""

import hashlib
import io
import json
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "https://drive.google.com/uc?export=download&id=1DNoegtZiUhWtvkd2xoIuElmIi4ah7k8e"
SHA256 = "7089a373c27184ae1b67e322f8276642dab246359052989b03a27f48251ae053"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "aflow"


def download() -> None:
    if DATA_DIR.exists():
        return
    with urllib.request.urlopen(URL) as response:
        archive = response.read()
    digest = hashlib.sha256(archive).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"AFlow data checksum mismatch: got {digest}")
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    # Extract next to the target and rename, so a failed run leaves no partial DATA_DIR.
    staging = Path(tempfile.mkdtemp(dir=DATA_DIR.parent))
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(staging, filter="data")
    staging.rename(DATA_DIR)


def load(benchmark: str, split: str) -> list[dict]:
    """Rows of one split: "validate", "test", or "public_test" (humaneval and mbpp only)."""
    download()
    with open(DATA_DIR / f"{benchmark}_{split}.jsonl") as f:
        return [json.loads(line) for line in f]
