"""Validated, order-independent rule dispatch. Do not evaluate arbitrary code in a question."""

import re

from .decisions import canonical
from .protocol import Question, TAGS
from . import (
    api_facts, banks, cfg, course_checks, course_parser, extra_math, occupancy,
    mapping, simt, stencil, tiles, transactions,
)


def course(q):
    if q.independent:
        return None
    parsed = course_parser.parse(q.bare)
    if not parsed or "".join(opt["letter"] for opt in parsed["options"]) != q.labels:
        return None
    parsed["multiple"] = False
    z = course_checks.solve(parsed)
    if z and z.get("pick"):
        reason = z["answer"].split("最终答案")[0].strip()
        return dict(answer=z["pick"], topic="course", fields={}, reason=reason[:700])


def rotated(q, offset):
    parts = re.split(r"(?m)^[A-E]\.\s*", q.bare)
    choices = parts[1:]
    assert len(choices) == len(q.labels)
    indexes = [(i + offset) % len(choices) for i in range(len(choices))]
    text = (
        TAGS[q.kind]
        + " "
        + parts[0].rstrip()
        + "\n"
        + "\n".join(l + ". " + choices[i].strip() for l, i in zip(q.labels, indexes))
    )
    return Question(q.uid, q.split, text, q.kind), dict(
        zip(q.labels, [q.labels[i] for i in indexes])
    )


def solve(q, *, original_only=False):
    if len(q.tagged) > 24000 or any(
        not re.fullmatch(r"[01]{32}|[01]{64}", n)
        for n in re.findall(r"\d{25,}", q.tagged)
    ):
        return {"answer": "", "rejected": ["input_size"]}
    found = []
    rejected = []
    stem = q.bare.split("\nA.")[0]
    negative = bool(
        re.search(
            r"\b(?:except|false|incorrect|which .*?\bnot)\b|不正确|错误的是|不成立",
            stem,
            re.I,
        )
    )
    for name, fn in (
        ("course", course),
        ("occupancy", occupancy.solve),
        ("mapping", mapping.solve),
        ("simt", simt.solve),
        ("stencil", stencil.solve),
        ("cfg", cfg.solve),
        ("tiles", tiles.solve),
        ("transactions", transactions.solve),
        ("banks", banks.solve),
        ("extra_math", extra_math.solve),
        ("api_facts", api_facts.solve),
    ):
        if original_only and name != "course":
            break
        if name != "course" and negative:
            continue

        def run(item):
            return fn(item) if name == "course" else fn(item.tagged)

        try:
            proposal = run(q)
            if not proposal:
                continue
            answer = canonical(q, proposal["answer"])
            if not answer:
                rejected.append(name + ":format")
                continue
            for i in range(1, len(q.labels)):
                shifted, back = rotated(q, i)
                test = run(shifted)
                if (
                    not test
                    or not canonical(shifted, test["answer"])
                    or "".join(sorted(back[l] for l in test["answer"])) != answer
                ):
                    rejected.append(name + ":rotation")
                    break
            else:
                found.append(dict(**proposal, solver=name))
        except (
            ArithmeticError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            RecursionError,
        ) as exc:
            rejected.append(name + ":" + type(exc).__name__)
    if not found:
        return dict(answer="", rejected=rejected)
    if len({x["answer"] for x in found}) > 1:
        return dict(answer="", rejected=rejected + ["conflict"], proposals=found)
    return dict(
        **found[-1],
        sources=[x["solver"] for x in found],
        rejected=rejected,
        rotations=len(q.labels) - 1,
    )
