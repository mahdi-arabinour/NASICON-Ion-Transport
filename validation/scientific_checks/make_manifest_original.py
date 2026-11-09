#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[2]

ROOT_SEAL = ROOT / "SHA256SUMS.txt"
SHA_FILE = ROOT / "provenance" / "SHA256SUMS.txt"
REPO_MANIFEST = (
    ROOT
    / "provenance"
    / "manifests"
    / "REPOSITORY_MANIFEST.tsv"
)

EXCLUDE_PARTS = {
    ".git",
    ".venv",
    ".venv-chgnet",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

EXCLUDE_SUFFIXES = {
    ".pyc",
    ".pkl",
    ".traj",
    ".tif",
    ".tiff",
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


rows = []

for p in sorted(ROOT.rglob("*")):
    if not p.is_file():
        continue

    # The two internal manifest files exclude themselves, and the
    # top-level package seal is generated afterward as the outer layer.
    if p in {ROOT_SEAL, SHA_FILE, REPO_MANIFEST}:
        continue

    rel = p.relative_to(ROOT)

    if any(part in EXCLUDE_PARTS for part in rel.parts):
        continue

    if p.suffix.lower() in EXCLUDE_SUFFIXES:
        continue

    rows.append(
        (
            rel.as_posix(),
            p.stat().st_size,
            sha256(p),
        )
    )


REPO_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

with REPO_MANIFEST.open("w", newline="") as f:
    writer = csv.writer(f, delimiter="\t")

    writer.writerow(
        [
            "relative_path",
            "size_bytes",
            "sha256",
        ]
    )

    writer.writerows(rows)


with SHA_FILE.open("w") as f:
    for rel, _, digest in rows:
        f.write(f"{digest}  {rel}\n")

    f.write(
        f"{sha256(REPO_MANIFEST)}  "
        "provenance/manifests/REPOSITORY_MANIFEST.tsv\n"
    )


print(f"Repository manifest rows: {len(rows)}")
print(SHA_FILE)
