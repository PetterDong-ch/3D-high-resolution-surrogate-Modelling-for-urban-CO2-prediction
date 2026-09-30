#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


# Compute the SHA-256 checksum of a file.
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Entry point for the command-line workflow.
def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Verify the two-stage V12 reproducibility package.")
    parser.add_argument("--data-root", type=Path, help="Optional external-data root.")
    parser.add_argument("--stage2", action="store_true", help="Also check Stage 2 external data.")
    parser.add_argument("--check-initialization", action="store_true", help="Check the V40 initialization weights.")
    args = parser.parse_args()
    manifest = json.loads((root / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    failures: list[str] = []
    entries = {**manifest["reference_files"], **manifest["checkpoints"]}
    if args.check_initialization:
        entries.update(manifest["initialization_checkpoints"])
    for relative, expected in entries.items():
        path = root / relative
        if not path.is_file():
            failures.append(f"missing file: {relative}")
        elif sha256(path) != expected:
            with path.open("rb") as handle:
                is_pointer = handle.read(80).startswith(b"version https://git-lfs.github.com/spec/v1")
            failures.append(f"Git LFS pointer; run git lfs pull: {relative}" if is_pointer else f"checksum mismatch: {relative}")
        else:
            print(f"OK file {relative}")
    if args.data_root:
        data_entries = list(manifest["external_data_entries"])
        if args.stage2:
            data_entries.extend(manifest["stage2_external_data_entries"])
        for relative in data_entries:
            if not (args.data_root / relative).exists():
                failures.append(f"missing external data: {relative}")
            else:
                print(f"OK data {relative}")
    else:
        print("External data not checked; pass --data-root after obtaining it.")
    print(f"Python runtime: {sys.version.split()[0]} (reference {manifest['python']})")
    print(f"Stage 1 checkpoint: {manifest['stage1_checkpoint_status']}")
    print(f"Stage 2: {manifest['stage2_status']}")
    if failures:
        print("Verification failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("Package reference-file verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
