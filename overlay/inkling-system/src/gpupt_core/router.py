"""P0 strategy selection. Backends receive only the question, never reference answers."""

import time
from typing import NamedTuple

from .decisions import choose, combine, outstanding
from .rules import solve
from .recheck import revise
from .retry import independent, risk_of


class Budget(NamedTuple):
    whole: int
    bounded: int
    review: int


PROFILES = {
    "fast": Budget(256, 1024, 256),
    "balanced": Budget(512, 2048, 384),
    "quality": Budget(1024, 4096, 768),
    "original": Budget(4096, 4096, 384),
}
MODES = ("review", "route", "direct", "whole", "bounded", "adaptive", "rules",
         "recheck", "consensus", "grounded", "retry")
NOTES_MODES = ("recheck", "consensus", "grounded", "retry")


class Router:
    def __init__(self, model=None, profile="original", notes=None):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile}")
        self.profile = profile
        self.model = model
        self.notes = notes

    def backend(self):
        if self.model is None:
            raise RuntimeError(
                "No model configured. Use open_runtime() or select mode='rules'."
            )
        if hasattr(self.model, "for_profile"):
            return self.model.for_profile(self.profile)
        return self.model

    def answer(self, q, mode="review"):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        started = time.monotonic()
        if mode == "retry":
            result = self.answer(q, "grounded")
            risk = not result["rule"].get("answer") and risk_of(result)
            result.update(mode=mode, grounded_answer=result["answer"], retry_risk=risk, retry=None)
            if risk:
                row = independent(q, self.backend(), self.notes)
                result["retry"] = row
                # Count one logical attempt, as with bounded reasoning + readout.
                result["calls"] += int(row["attempted"])
                result["generated"] += row["generated"]
                result["forced"] += int(row["forced"]) + int(row["final_limited"])
                result["escalated"] = True
                if row["valid"]:
                    result["answer"] = row["answer"]
                else:
                    result["needs_review"] = True
            result["seconds"] = round(time.monotonic() - started, 4)
            return result
        if mode in ("recheck", "consensus", "grounded"):
            result = self.answer(q, "review")
            result["mode"] = mode
            if not result["rule"].get("answer"):
                revise(q, result, self.backend(), self.notes,
                       consensus=mode != "recheck", handbook=mode == "grounded")
            result["seconds"] = round(time.monotonic()-started, 4)
            return result
        rule = {} if mode == "direct" else solve(q)
        result = dict(
            uid=q.uid,
            kind=q.kind,
            mode=mode,
            profile=self.profile,
            rule=rule,
            calls=0,
            generated=0,
            forced=0,
            escalated=False,
        )

        def finish(primary, route, decision=None):
            if decision is None:
                decision = dict(
                    answer=primary,
                    primary=primary,
                    needs_review=not primary,
                    changes="",
                    pending="",
                    uncertain="",
                    check_gaps={},
                )
            return dict(
                **result,
                **decision,
                route=route,
                seconds=round(time.monotonic() - started, 4),
            )

        if rule.get("answer") or mode == "rules":
            return finish(rule.get("answer", ""), rule.get("topic", "abstain"))

        net = self.backend()

        def count(row):
            result["calls"] += 1 + int(row.get("fallback", False))
            result["generated"] += row["generated"]
            result["forced"] += int(row.get("forced", 0))

        if mode == "direct":
            direct = net.direct(q)
            count(direct)
            return finish(direct["answer"], "direct")

        def whole():
            row = net.whole(q)
            count(row)
            result.update(whole=row["answer"], whole_fallback=row["fallback"])
            return row["answer"]

        def bounded():
            votes = net.vote(q)
            for row in votes.values():
                count(row)
            answer = combine(q, votes)
            result.update(bounded=answer, votes=votes)
            return answer

        if mode == "whole":
            return finish(whole(), mode)
        if mode == "bounded":
            return finish(bounded(), mode)

        route = {"single": "constrained", "multi": "whole", "variable": "per_option"}[
            q.kind
        ]
        if mode == "route":
            if q.kind == "multi":
                answer = whole() or bounded()
            else:
                answer = bounded() or whole()
            return finish(answer, route)

        if mode == "adaptive":
            w = whole()
            if (
                not result["whole_fallback"]
                and w
                and not (q.independent and len(w) < 2)
            ):
                return finish(w, "whole")
            result["escalated"] = True
            b = bounded()
        elif q.kind == "multi":
            w, b = whole(), bounded()
        else:
            b = bounded()
            w = whole() if q.independent or not b else ""
        if not q.independent:
            return finish(b or w, route)

        tasks = outstanding([q], {q.uid: dict(whole=w, bounded=b)}, {}, {})
        checks = {}
        if tasks:
            for batch in net.review(tasks):
                checks.update(batch)
        for row in checks.values():
            count(row)
        result["review_forced"] = sum(x.get("forced", False) for x in checks.values())
        decision = choose(q, w, b, checks)
        return finish(decision["primary"], route, decision)
