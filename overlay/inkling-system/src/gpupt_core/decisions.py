"""Typed inputs, canonical answers and bidirectional review decisions."""

import re
import json
import hashlib

from .protocol import TAGS, Question

MARGIN = 1.0
VERSION = "paired-v1"


def parse_input(text, kind=None, uid="adhoc"):
    """Keep the original option content. Reject missing types instead of inferring from keys."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a non-empty question string")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not isinstance(kind, (str, type(None))):
        raise ValueError("Question type must be a string")
    if re.search(r"<\|[^>\n]*\|>|</?think>", text):
        raise ValueError("Remove chat template control tokens from the question")
    aliases = {"单选": "single", "多选": "multi", "不定项": "variable"}
    tags = {v: k for k, v in TAGS.items()}
    for name, code in aliases.items():
        tags.update({f"【{name}】": code, f"[{name}]": code, f"（{name}）": code})
    kind = aliases.get(kind, kind)
    for tag, value in tags.items():
        if text.lower().startswith(tag.lower()):
            if kind and kind != value:
                raise ValueError("Conflicting question types")
            kind = value
            text = text[len(tag) :].strip()
            break
    if kind not in TAGS:
        raise ValueError(
            "Specify single, multi or variable, or supply a question type prefix"
        )
    text = re.sub(
        r"(?m)^[ \t]*(?:[（(]([A-E])[)）]|([A-E])[.．、:：])[ \t]*",
        lambda m: (m[1] or m[2]) + ". ",
        text,
    )
    q = Question(uid, "live", TAGS[kind] + " " + text, kind)
    if q.labels not in ("ABC", "ABCD", "ABCDE") or re.search(
        r"(?m)^[ \t]*(?:[F-Z][.．、:：]|[(（][F-Z][)）])", text
    ):
        raise ValueError("Expected contiguous options A through C, D or E")
    if any(not part.strip() for part in re.split(r"(?m)^[A-E]\. ", text)):
        raise ValueError("Empty stem or option")
    return q


def canonical(q, answer):
    if (
        not answer
        or not set(answer) <= set(q.labels)
        or len(answer) != len(set(answer))
    ):
        return ""
    if q.kind == "single" and len(answer) != 1:
        return ""
    return "".join(sorted(answer))


def combine(q, votes):
    if not q.independent:
        return canonical(q, votes[""]["bounded"])
    if set(votes) != set(q.labels) or any(
        x["bounded"] not in ("YES", "NO") for x in votes.values()
    ):
        raise ValueError("Incomplete independent votes")
    return "".join(l for l in q.labels if votes[l]["bounded"] == "YES")


def conflict(q, whole, bounded):
    if not q.independent:
        return ""
    return "".join(l for l in q.labels if (l in whole) != (l in bounded))


def review_system(letter, reverse):
    task = (
        "Should this option be LEFT OUT of a complete answer? YES means exclude, NO means include."
        if reverse
        else "Should this option be INCLUDED in a complete answer? YES means include, NO means exclude."
    )
    return (
        f"Audit option {letter} only. Use the stated GPU configuration, units and question polarity. "
        "Check the claim against the stem. Do not drop a true claim because another option is equivalent. "
        "Do not assume a fixed count. " + task + " Return VERDICT: YES or VERDICT: NO."
    )


def task(q, letter, reverse):
    return dict(
        uid=q.uid,
        letter=letter,
        reverse=reverse,
        q=q.tagged,
        system=review_system(letter, reverse),
    )


def task_id(t):
    raw = json.dumps([VERSION, t["q"], t["system"]], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def choose(q, whole, bounded, reviews, threshold=MARGIN):
    """A failed, weak or contradictory check cannot unilaterally flip a decision."""
    whole, bounded = canonical(q, whole), canonical(q, bounded)
    primary = whole if q.kind == "multi" else bounded
    primary = primary or bounded or whole
    selected = set(primary)
    pending, uncertain, changed, checks = [], [], [], {}
    for l in conflict(q, whole, bounded):
        pair = [reviews.get(task_id(task(q, l, rev))) for rev in (False, True)]
        if None in pair:
            pending.append(l)
            continue
        a, b = pair[0]["gap"], -pair[1]["gap"]
        checks[l] = [a, b]
        if a * b <= 0 or min(abs(a), abs(b)) < threshold:
            uncertain.append(l)
        elif (a > 0) != (l in selected):
            changed.append(l)
            if a > 0:
                selected.add(l)
            else:
                selected.discard(l)
    if not selected:
        # No artificial minimum answer count. An empty primary stays unanswered.
        uncertain.extend(changed)
        selected = set(primary)
        changed = []
    return dict(
        primary=primary,
        answer="".join(sorted(selected)),
        changes="".join(changed),
        pending="".join(pending),
        uncertain="".join(sorted(set(uncertain))),
        check_gaps=checks,
        needs_review=bool(uncertain or pending or not selected),
    )


def outstanding(qs, cache, solved, reviews):
    tasks = {}
    for q in qs:
        if q.uid not in cache or solved.get(q.uid, {}).get("answer"):
            continue
        pair = cache[q.uid]
        for l in conflict(q, pair["whole"], pair["bounded"]):
            for reverse in (False, True):
                t = task(q, l, reverse)
                key = task_id(t)
                if key not in reviews:
                    tasks[key] = t
    return tasks
