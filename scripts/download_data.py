"""Fetch Zenodo v2 raw data and verify its published MD5 checksum."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "segments.csv"
URL = "https://zenodo.org/records/15108715/files/segments.csv?download=1"
EXPECTED_MD5 = "72f109630abb933a386106897a631188"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        partial = DEST.with_suffix(".csv.part")
        try:
            with urllib.request.urlopen(URL, timeout=120) as response, partial.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            if md5(partial) != EXPECTED_MD5:
                raise ValueError("Downloaded file does not match Zenodo v2 MD5")
            partial.replace(DEST)
        finally:
            partial.unlink(missing_ok=True)
    actual = md5(DEST)
    if actual != EXPECTED_MD5:
        raise ValueError(f"Existing dataset has wrong MD5: {actual}")
    print(f"Verified {DEST} ({DEST.stat().st_size} bytes; MD5 {actual})")


if __name__ == "__main__":
    main()
