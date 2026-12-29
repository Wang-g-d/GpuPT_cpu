"""Recompute the historical 3060 metrics from the anonymized observation table."""

import argparse
import csv
import math
import re
from pathlib import Path

from .benchmark import summarize


# Stable CSV identifiers, independent of future changes to the live router.
CONFIGS = [("base", "direct")] + [
    (profile, mode)
    for profile in ("fast", "balanced", "quality", "original")
    for mode in ("whole", "route", "review", "adaptive")
]
SPLITS = {"past": (135, 36), "final": (43, 29)}
OBSERVATIONS = (
    "item config multi final correct empty seconds tokens calls rule forced flagged escalated"
).split()
FLAGS = ("multi", "final", "correct", "empty", "rule", "flagged", "escalated")
METRICS = (
    "n target hits accuracy_pct mean_seconds median_seconds p90_seconds tokens mean_tokens "
    "empty calls rule forced flagged escalated single_hits single_n single_pct multi_hits multi_n multi_pct"
).split()


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(
                    f"Malformed record at {path.name} line {reader.line_num}"
                )
            yield row


def observations(path):
    items = {}
    groups = [{} for _ in CONFIGS]
    for line, raw in enumerate(read_csv(path, OBSERVATIONS), 2):
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", raw["seconds"]) or any(
            not re.fullmatch(r"[0-9]+", v) for k, v in raw.items() if k != "seconds"
        ):
            raise ValueError(f"Expected numeric observations at line {line}")
        row = {k: int(v) for k, v in raw.items() if k != "seconds"}
        row["seconds"] = float(raw["seconds"])
        item, config = row["item"], row["config"]
        if not (1 <= item <= 171 and 0 <= config < len(CONFIGS)):
            raise ValueError(f"Unknown item or config at line {line}")
        if not math.isfinite(row["seconds"]) or any(
            row[k] not in (0, 1) for k in FLAGS
        ):
            raise ValueError(f"Invalid timing or flag at line {line}")
        if row["correct"] and row["empty"]:
            raise ValueError(f"Empty answer marked correct at line {line}")
        if item in groups[config]:
            raise ValueError(f"Duplicate observation at line {line}")
        metadata = row["multi"], row["final"]
        if items.setdefault(item, metadata) != metadata:
            raise ValueError(f"Inconsistent item metadata at line {line}")
        row["kind"] = "multi" if row["multi"] else "single"
        # summarize() only needs the presence of a response for its empty count.
        row["answer"] = not row["empty"]
        groups[config][item] = row
    if any(len(group) != 171 for group in groups):
        raise ValueError("Expected exactly 171 items for each of the 17 configurations")
    return groups


def audit(directory):
    groups = observations(directory / "observations.csv")
    computed = {}
    for split, counts in SPLITS.items():
        for (profile, mode), group in zip(CONFIGS, groups):
            rows = [row for row in group.values() if split == "past" or row["final"]]
            if (
                len(rows) != sum(counts)
                or sum(row["multi"] for row in rows) != counts[1]
            ):
                raise ValueError(f"Incorrect subset size or question types for {split}")
            stats = summarize(profile, mode, rows)
            stats["target"] = sum(counts)
            computed[split, profile, mode] = stats

    remaining = set(computed)
    for row in read_csv(
        directory / "summary.csv", ["split", "profile", "mode", *METRICS]
    ):
        key = row["split"], row["profile"], row["mode"]
        if key not in remaining:
            raise ValueError(f"Unexpected or duplicate summary group {key}")
        remaining.remove(key)
        for field in METRICS:
            expected = computed[key][field]
            if float(row[field]) != expected:
                raise ValueError(
                    f"{key} {field}: expected {expected}, found {row[field]}"
                )
    if remaining:
        raise ValueError(f"Missing {len(remaining)} summary groups")
    return computed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("results"), help="CSV directory"
    )
    args = parser.parse_args(argv)
    try:
        checked = audit(args.results)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"audit failed: {exc}\n")
    print(
        f"Verified {171 * len(CONFIGS)} observations, {len(checked)} summary rows, "
        f"{len(checked) * len(METRICS)} numeric metrics."
    )


if __name__ == "__main__":
    main()
