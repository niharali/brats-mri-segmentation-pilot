"""Inventory an authorized BraTS-GLI copy without loading image voxels.

Usage: python reaudit_brats_copy.py /path/to/Brats2023 /path/to/inventory.csv
Output contains challenge IDs, counts and reason codes. Use the experiment's
voxel-level checks for label values, finite intensities and spatial alignment.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import struct

VISIT = re.compile(r"BraTS-GLI-\d{5}-\d{3}", re.IGNORECASE)
COMPONENTS = ("t1n", "t1c", "t2w", "t2f", "seg")


def header_shape(path):
    if path.stat().st_size == 0:
        raise ValueError("zero_byte")
    compressed = path.name.lower().endswith(".gz")
    opener = gzip.open if compressed else open
    with opener(path, "rb") as stream:
        header = stream.read(348)
    if len(header) < 348 or header[344:348] != b"n+1\x00":
        raise ValueError("invalid_nifti1_header")
    endian = next((prefix for prefix in ("<", ">")
                   if struct.unpack_from(prefix + "i", header)[0] == 348), None)
    if endian is None:
        raise ValueError("invalid_header_size")
    dims = struct.unpack_from(endian + "8h", header, 40)
    if dims[0] != 3 or min(dims[1:4]) <= 0:
        raise ValueError("unexpected_dimensions")
    if not compressed:
        bits = struct.unpack_from(endian + "h", header, 72)[0]
        offset = struct.unpack_from(endian + "f", header, 108)[0]
        if bits <= 0 or offset < 352:
            raise ValueError("invalid_nifti_payload_metadata")
        payload_bytes = (dims[1] * dims[2] * dims[3] * bits + 7) // 8
        if path.stat().st_size < offset + payload_bytes:
            raise ValueError("short_uncompressed_payload")
    return dims[1:4]


def audit(visit):
    issues = []
    dimensions = {}
    paths = list(visit.iterdir())
    for component in COMPONENTS:
        base = f"{visit.name}-{component}.nii".lower()
        matches = [p for p in paths if p.is_file() and p.name.lower() in (base, base + ".gz")]
        if len(matches) != 1:
            issues.append(f"{component}:{'missing' if not matches else 'duplicate'}")
            continue
        try:
            dimensions[component] = header_shape(matches[0])
        except ValueError as error:
            issues.append(f"{component}:{error}")
        except (OSError, EOFError):
            issues.append(f"{component}:unreadable")
    if len(set(dimensions.values())) > 1:
        issues.append("grid_shape_mismatch")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    directories = sorted(p for p in args.root.iterdir() if p.is_dir() and VISIT.fullmatch(p.name))
    if not directories:
        parser.error("No directly nested BraTS-GLI visit directories were found")
    rows = []
    for visit in directories:
        subject, suffix = visit.name.rsplit("-", 1)
        issues = audit(visit)
        rows.append(dict(subject_key=subject, visit_key=visit.name, visit_suffix=suffix,
                         header_complete=int(not issues), issues=";".join(issues)))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    complete = [r for r in rows if r["header_complete"]]
    print(json.dumps(dict(visits=len(rows), subject_prefixes=len({r["subject_key"] for r in rows}),
                          complete_visits=len(complete), complete_subject_prefixes=
                          len({r["subject_key"] for r in complete})), indent=2))


if __name__ == "__main__":
    main()
