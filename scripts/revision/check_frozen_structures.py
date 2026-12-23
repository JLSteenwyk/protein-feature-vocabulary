"""Validate original structure bytes, optionally fixing paths in a new replay workspace."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def verify(folder, index, *, compact_only=False):
    with index.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 11780 or len({r["accession"] for r in rows}) != len(rows):
        raise ValueError("Invalid or incomplete structure index")
    checked = {}
    for row in rows:
        pid = row["accession"]
        if not pid.isalnum():
            raise ValueError("Unexpected accession")
        if compact_only and row["source"] != "compact":
            continue
        path = folder / (pid + ".pdb")
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(
                f"Expected frozen file: {path.name}. Use --compact-only for the 100-file subset "
                "or extract additional-structure-inputs.tar.xz from Figshare v4."
            )
        data = path.read_bytes()
        if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected structure bytes: {pid}")
        if data.startswith(b"\x1f\x8b") != (row["encoding"] == "gzip"):
            raise ValueError(f"Unexpected structure encoding: {pid}")
        checked[pid] = str(path.resolve())
    if len(checked) != (100 if compact_only else 11780):
        raise ValueError("Unrecognized release selection")
    return checked


def relocate(folder, paths):
    path = folder / "manifest.json"
    backup = path.with_name("manifest.as-published.json")
    if path.is_symlink() or backup.exists() or backup.is_symlink():
        raise ValueError("Use a new workspace; do not overwrite an existing backup")
    record = json.loads(path.read_text())
    if len(paths) != 11780 or set(record["available"]) != paths.keys():
        raise ValueError("Require all 11,780 frozen inputs to relocate the historical manifest")
    if len(record["failed"]) != 711 or set(record["failed"]) & paths.keys():
        raise ValueError("Unexpected failed download membership")
    record["available"] = {pid: paths[pid] for pid in record["available"]}
    temp = folder / "manifest.relocated.json"
    with temp.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    shutil.copyfile(path, backup)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compact-only", action="store_true")
    group.add_argument("--relocate", action="store_true", help="Back up and rewrite paths on a full replay copy")
    args = parser.parse_args()
    folder = args.root / "data/eval_expanded/structures"
    paths = verify(folder, args.root / "structure-inputs.tsv", compact_only=args.compact_only)
    if args.relocate:
        relocate(folder, paths)
    print(f"Verified {len(paths)} frozen structure files. Manifest relocated: {args.relocate}")


if __name__ == "__main__":
    main()
