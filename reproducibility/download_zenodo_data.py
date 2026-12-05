#!/usr/bin/env python3
"""Download the companion StructKO Zenodo data archive into data/.

Usage:
    python reproducibility/download_zenodo_data.py --record-id <ZENODO_RECORD_ID>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Download StructKO reproduction datasets from Zenodo.")
    ap.add_argument("--record-id", default="24862860", help="Numeric Zenodo record ID (default: 24862860).")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Destination directory (default: data/).")
    ap.add_argument("--overwrite", action="store_true", help="Re-download existing files.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api_url = f"https://zenodo.org/api/records/{args.record_id}"
    print(f"Fetching Zenodo metadata: {api_url}")
    with urllib.request.urlopen(api_url, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    files = meta.get("files", [])
    if not files:
        sys.exit(f"ERROR: No files found in Zenodo record {args.record_id}.")

    for entry in files:
        fname = entry["key"]
        dl_url = entry["links"]["self"]
        expected_md5 = entry.get("checksum", "")
        dest = out_dir / fname
        if dest.is_file() and not args.overwrite:
            print(f"  [skip] {fname} already exists")
            continue
        print(f"  [download] {fname} ({entry.get('size', 0) / 1e6:.2f} MB)...")
        urllib.request.urlretrieve(dl_url, dest)
        if expected_md5.startswith("md5:"):
            want = expected_md5.split(":", 1)[1]
            got = hashlib.md5(dest.read_bytes()).hexdigest()
            if got != want:
                dest.unlink(missing_ok=True)
                sys.exit(f"ERROR: MD5 mismatch for {fname}: expected {want}, got {got}")
        print(f"  [ok] {fname} (sha256={sha256_file(dest)[:12]}...)")

    print(f"Done. Downloaded {len(files)} file(s) to {out_dir}")


if __name__ == "__main__":
    main()
