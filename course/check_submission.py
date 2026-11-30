"""Offline course-document and receipt-index checks; no GPU reproduction claim.

Run from any working directory with Python 3.11+. Standard library only.
Checks explicit local Markdown link targets (not HTTP availability or anchors),
control characters, JSON/TOML parsing, and CSV/JSON receipt-index consistency.
AI-assisted course utility; research evidence is read only.
"""

import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import tomllib
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"atm", "brain-hive", "nice", "eegnet", "ridge", "m1a-d2"}
BUDGETS = {"official-r4", "official-r80"}


def check():
    errors = []
    links = 0
    for name in ("README.md", "course/README.md", "course/REPRODUCIBILITY_MAP.md", "AI_DISCLOSURE.md"):
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        if any(ord(c) < 32 and c not in "\r\n\t" for c in text):
            errors.append(f"Control character in {name}")
        # Our guides use simple inline links; strip fenced code before scanning.
        prose = re.sub(r"```.*?```", "", text, flags=re.S)
        for target in re.findall(r"\]\(([^\s)]+)\)", prose):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            local = (path.parent / unquote(parsed.path)).resolve()
            links += 1
            if not local.is_relative_to(ROOT) or not local.exists():
                errors.append(f"Missing/escaping local link: {name} -> {target}")
    tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    evidence = ROOT / "course/evidence/20261129"
    bindings = json.loads((evidence / "completed_gpu_bindings.json").read_text(encoding="utf-8"))
    for name in ("manifest.json", "recomputed_results.json"):
        json.loads((evidence / name).read_text(encoding="utf-8"))
    with (evidence / "completed_gpu_experiments.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    entries = bindings["experiments"]
    indexed = {x["run_id"]: x for x in entries}
    expected = {f"{m}/{b}/sub-{s:02d}" for m in METHODS for b in BUDGETS for s in range(1, 11)}
    if len(rows) != 120 or {r["run_id"] for r in rows} != expected:
        errors.append("CSV does not contain exactly the 120 registered run IDs")
    if len(entries) != 120 or set(indexed) != expected:
        errors.append("JSON does not contain exactly the 120 registered run IDs")
    for row in rows:
        entry = indexed.get(row["run_id"], {})
        for field in ("checkpoint_sha256", "split_sha256", "receipt_member", "receipt_sha256"):
            if row[field] != entry.get(field):
                errors.append(f"CSV/JSON mismatch: {row['run_id']} {field}")
        if int(row["n_outputs"]) != 200 or entry.get("seed_binding", {}).get("count") != 200:
            errors.append(f"Unexpected query/seed count: {row['run_id']}")
    archive = ROOT / "research/icme2027/experiments/full-metric-benchmark/common-canonical-scores.tar"
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != bindings["source_archive_sha256"]:
        errors.append("Canonical archive hash differs from receipt bindings")
    for error in errors:
        print("FAIL:", error)
    if errors:
        return 1
    print(f"PASS: {links} local link targets; Markdown control characters; TOML/JSON parsing")
    print("PASS: 120 run IDs, 24,000 output/seed bindings, CSV/JSON consistency, canonical archive SHA-256")
    print("Scope: offline packaging checks only; HTTP access, weights and GPU execution are not verified.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(check())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
