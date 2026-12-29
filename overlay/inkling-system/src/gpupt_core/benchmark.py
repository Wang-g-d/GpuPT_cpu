"""Run each question/configuration independently. Never put reference answers in prompts."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from .decisions import canonical, parse_input
from .router import MODES, NOTES_MODES, PROFILES, Router
from .vectors import add_notes_args, open_notes, validate_notes
from .runtime import add_runtime_args, open_runtime, resolve_runtime_args


def load_cases(path):
    cases = {}
    with path.open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                uid = item["uid"]
                if not isinstance(uid, str) or not uid.strip() or uid in cases:
                    raise ValueError("Expected a unique nonempty string uid")
                q = parse_input(item["q"], kind=item["kind"], uid=uid)
                value = item["gold"]
                gold = (
                    canonical(q, value.strip().upper())
                    if isinstance(value, str)
                    else ""
                )
                if not gold:
                    raise ValueError(
                        "Invalid gold answer for the question type or labels"
                    )
                cases[uid] = q, gold
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}, line {line_no}: {exc}") from exc
    if not cases:
        raise ValueError("No input questions")
    return cases


def groups(profiles, modes):
    # Direct decoding and rules have no profile-dependent budget.
    return list(
        dict.fromkeys(
            ("base" if m in ("direct", "rules") else p, m)
            for p in profiles
            for m in modes
        )
    )


def summarize(profile, mode, rows):
    n = len(rows)
    times = sorted(r["seconds"] for r in rows)
    hits = sum(r["correct"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    result = dict(
        profile=profile,
        mode=mode,
        n=n,
        hits=hits,
        accuracy_pct=round(100 * hits / n, 3),
        total_seconds=round(sum(times), 4),
        mean_seconds=round(statistics.mean(times), 4),
        median_seconds=round(statistics.median(times), 4),
        p90_seconds=round(times[math.ceil(0.9 * n) - 1], 4),
        tokens=tokens,
        mean_tokens=round(tokens / n, 2),
        empty=sum(not r["answer"] for r in rows),
    )
    for field in ("calls", "rule", "forced", "flagged", "escalated"):
        result[field] = sum(r[field] for r in rows)
    for kind in ("single", "multi", "variable"):
        subset = [r for r in rows if r["kind"] == kind]
        hits = sum(r["correct"] for r in subset)
        result[kind + "_hits"] = hits
        result[kind + "_n"] = len(subset)
        result[kind + "_pct"] = round(100 * hits / len(subset), 3) if subset else None
    return result


def fingerprint(args, cases, plan):
    """Keep local paths and the question text out of the checkpoint."""
    settings = {
        k: v for k, v in vars(args).items() if k not in ("input", "output", "resume")
    }
    data = [[q.uid, q.kind, q.tagged, gold] for q, gold in cases.values()]
    digest = hashlib.sha256(
        json.dumps([settings, data, plan], sort_keys=True, default=str).encode()
    )
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        digest.update(path.read_bytes())
    for value in (args.model, args.server, getattr(args, "notes", None),
                  getattr(args, "vectors", None), getattr(args, "embedding_model", None),
                  getattr(args, "embedding_server", None)):
        if not value or not Path(value).is_file():
            digest.update(b"missing")
            continue
        digest.update(str(Path(value).stat().st_size).encode())
        with Path(value).open("rb") as src:
            for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
    return dict(run_sha256=digest.hexdigest())


def checkpoint(path, manifest, resume):
    if not path.exists():
        if any(path.parent.iterdir()):
            raise ValueError("Choose a new or empty output directory")
        with path.open("x", encoding="utf-8") as dst:
            print(json.dumps(manifest), file=dst)
        return {}
    if not resume:
        raise ValueError(
            "Output already exists. Use --resume or choose another directory"
        )
    saved = {}
    with path.open("rb+") as src:
        if json.loads(src.readline()) != manifest:
            raise ValueError(
                "Checkpoint mismatch. Use the same input, code, model and arguments"
            )
        while True:
            offset = src.tell()
            line = src.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # A line is committed only after the trailing newline has reached the file.
                src.truncate(offset)
                break
            row = json.loads(line)
            key = row["profile"], row["mode"], row["uid"]
            if key in saved:
                raise ValueError("Duplicate checkpoint record")
            saved[key] = row
    return saved


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            if row.get("uid", "").lstrip().startswith(("=", "+", "-", "@")):
                row = dict(row, uid="'" + row["uid"])
            writer.writerow(row)


def run(args):
    resolve_runtime_args(args)
    validate_notes(args)
    cases = load_cases(args.input)
    plan = groups(args.profiles, args.modes)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "checkpoint.jsonl"
    saved = checkpoint(path, fingerprint(args, cases, plan), args.resume)
    keys = [(p, m, uid) for p, m in plan for uid in cases]
    if not saved.keys() <= set(keys):
        raise ValueError("Unexpected checkpoint record")
    if len(saved) < len(keys):
        with open_runtime(args) as backend, path.open("a", encoding="utf-8") as dst:
            notes = open_notes(args, backend)
            for profile, mode in plan:
                router = Router(
                    backend, profile="original" if profile == "base" else profile, notes=notes
                )
                for uid, (q, _) in cases.items():
                    key = profile, mode, uid
                    if key in saved:
                        continue
                    pred = router.answer(q, mode)
                    answer = canonical(q, pred["answer"])
                    row = dict(
                        profile=profile,
                        mode=mode,
                        uid=uid,
                        kind=q.kind,
                        answer=answer,
                        seconds=pred["seconds"],
                        tokens=pred["generated"],
                        calls=pred["calls"],
                        rule=bool(pred["rule"].get("answer")),
                        forced=pred["forced"],
                        escalated=pred["escalated"],
                        flagged=bool(pred["needs_review"] or not answer),
                    )
                    print(json.dumps(row, allow_nan=False), file=dst, flush=True)
                    saved[key] = row
                    print(f"[{len(saved)}/{len(keys)}] {profile}/{mode}", flush=True)
    # Join labels only for scoring, including when replaying an interrupted run.
    details, summary = [], []
    for profile, mode in plan:
        rows = [saved[profile, mode, uid] for uid in cases]
        for row in rows:
            row["correct"] = row["answer"] == cases[row["uid"]][1]
        details.extend(rows)
        stats = summarize(profile, mode, rows)
        summary.append(stats)
        print(
            f"{profile}/{mode} {stats['hits']}/{stats['n']} ({stats['accuracy_pct']}%), "
            f"multi {stats['multi_hits']}/{stats['multi_n']}, mean {stats['mean_seconds']}s"
        )
    write_csv(args.output / "predictions.csv", details)
    write_csv(args.output / "summary.csv", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path, help="UTF-8 JSONL: uid, kind, q, gold"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Dedicated output directory"
    )
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["original"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["review"])
    add_notes_args(parser)
    parser.add_argument(
        "--resume", action="store_true", help="Skip completed predictions in this run"
    )
    add_runtime_args(parser)
    args = parser.parse_args(argv)
    if args.notes and not set(NOTES_MODES).intersection(args.modes):
        parser.error("--notes requires at least one of these modes: " + ", ".join(NOTES_MODES))
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
