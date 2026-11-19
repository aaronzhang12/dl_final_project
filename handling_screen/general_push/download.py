"""Fetch the two physical studies into the ignored data directory and verify checksums."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

BANK = Path(__file__).resolve().parents[1] / "data" / "general-push"
FILES = [
    (
        "rect1_json.zip",
        "5h3dsjorbrpmjqh/rect1_json.zip",
        "c68b7a1739cf433cc385fe09bdf60f4a4d85b440eb1131e11ecf3c64713005a7",
    ),
    (
        "unreliable.txt",
        "buolrd3y9v3x31l/unreliable_files.txt",
        "b271a915b4e9ec0d43c4a07683ec8a70a67f77841b39f193190b50fc3149a0f8",
    ),
    (
        "cmu.tar.gz",
        "ftostshszsbpehm/data.tar.gz",
        "5402d9e2e335e7b9d2fc32464b9b3456579bb86a509fe38616e725dfb0db6bb4",
    ),
]


def verify(path, expected):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected archive contents in {path}")


if __name__ == "__main__":
    BANK.mkdir(parents=True, exist_ok=True)
    for name, link, digest in FILES:
        final = BANK / name
        if final.exists():
            verify(final, digest)
        else:
            partial = final.with_suffix(".partial")
            urlretrieve("https://dl.dropboxusercontent.com/s/" + link, partial)
            verify(partial, digest)
            partial.replace(final)
