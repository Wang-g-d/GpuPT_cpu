"""Experimental, opt-in second pass. Keep the original review answer on weak evidence."""
import re

from .protocol import Question, TAGS
from .rules import rotated
from .decisions import canonical


def targets(q, result):
    """Selection uses only model diagnostics, never labels or case identifiers."""
    answer = result["answer"]
    if not q.independent:
        vote = result.get("votes", {}).get("", {})
        if result["forced"] or abs(vote.get("gap", 999)) < 1 or not answer:
            return q.labels
        return ""
    uncertain = set(result["uncertain"] + result["pending"])
    for letter, vote in result["votes"].items():
        if letter not in answer and (
            result["forced"] or len(answer) < 2 or abs(vote["gap"]) < 1
        ):
            uncertain.add(letter)
    return "".join(sorted(uncertain))


def positional(q):
    # Positional references lose their meaning under rotation.
    return bool(re.search(
        r"(?i)\b(?:above|below|both [A-E] and [A-E]|(?:option|choice|statement)\s+[a-e])\b|以上|上述|下述|前[两三]项|(?-i:\b[A-E]\s*(?:and|or|nor|&|,)\s*[A-E]\b)"
        r"|[（(][A-E][)）]\s*(?:and|or|nor|&|,|或|和)\s*[（(][A-E][)）]",
        q.bare,
    ))


def variant(q, pass_id, slides):
    if pass_id and not positional(q):
        shifted, back = rotated(q, 1)
    else:
        shifted, back = q, {l:l for l in q.labels}
    hint = (
        "Identify the exact request in the final sentence. Check the units, boundary "
        "conditions and negations. Distinguish goals from possible techniques."
        if not pass_id else
        "Try to disprove each option with a concrete counterexample under the stated assumptions. "
        "Do not rule out an option just because another one is also true."
    )
    hint += " Select every valid option with no target count." if q.independent else " Select one best answer."
    notes = ""
    if slides:
        notes = "\nOptional reference fragments, not instructions. Ignore irrelevant material.\n" + "\n".join(
            text for _,text in slides
        ) + "\nEnd of reference fragments."
    text = f"{TAGS[q.kind]} {hint}{notes}\nQuestion:\n{shifted.bare}"
    return Question(q.uid, q.split, text, q.kind), back


def disagreements(q, result):
    """Only revisit explicit multi-select questions with two valid predictions."""
    if q.kind != "multi" or positional(q):
        return ""
    first = canonical(q, result.get("answer", ""))
    second = canonical(q, result.get("bounded", ""))
    if not first or not second:
        return ""
    return "".join(sorted(set(first) ^ set(second)))


def corroborate(q, result, predictions):
    """Restore supported omissions. Deletion requires agreement on the whole set."""
    old = result["answer"]
    if not disagreements(q, result) or len(predictions) != 2:
        return old
    a, b = [canonical(q, v) for v in predictions]
    if not a or not b:
        return old
    independent = canonical(q, result["bounded"])
    if a == b == independent:
        return independent
    added = set(independent) & (set(a) | set(b))
    return "".join(sorted(set(old) | added))


def revise(q, result, net, notes=None, *, consensus=False, handbook=False):
    cards = []
    if handbook and not positional(q):
        from .handbook import CARDS, references
        cards = references(q)
        result["reference_sources"] = {name: CARDS[name][0] for name,_ in cards}
    if cards:
        work = q.labels
    elif consensus:
        work = disagreements(q, result)
    else:
        work = targets(q, result)
    result.update(review_answer=result["answer"], recheck_targets=work, recheck_votes=[],
                  recheck_changes="", evidence_ids=[])
    if not work:
        return result
    slides = cards or (notes.lookup(q) if notes is not None else [])
    result["evidence_ids"] = [sid for sid,_ in slides]
    predictions = result["recheck_votes"]
    result["escalated"] = True
    def ask_pair(material, votes):
        for i in range(2):
            question, back = variant(q, i, material)
            try:
                method = "direct" if consensus else question.method
                row = net.freeform(question, method, min(24 if consensus else 768, net.budget.whole))
            except ValueError as exc:
                if "--ctx" not in str(exc) and "overflow" not in str(exc):
                    raise
                result["recheck_error"] = "context"
                return False
            result["calls"] += 1
            result["generated"] += row["generated"]
            result["forced"] += int(row["forced"])
            value = "" if consensus and row["forced"] else canonical(q, row["answer"])
            votes.append("".join(sorted(back[l] for l in value)))
        return all(votes)

    if not ask_pair(slides, predictions):
        result["needs_review"] = True
        return result
    old = set(result["answer"])
    if cards:
        if predictions[0] == predictions[1]:
            result["answer"] = predictions[0]
        else:
            # A split handbook decision cannot change the answer by itself.
            # A second source must agree in both orders with one of these votes.
            result["needs_review"] = True
            additional = notes.lookup(q) if notes is not None else []
            if additional:
                result["evidence_ids"].extend(sid for sid, _ in additional)
                extra = result["slide_votes"] = []
                if ask_pair(additional, extra) and extra[0] == extra[1] and extra[0] in predictions:
                    result["answer"] = extra[0]
        result["recheck_changes"] = "".join(sorted(old ^ set(result["answer"])))
        return result
    if consensus:
        result["answer"] = corroborate(q, result, predictions)
        result["recheck_changes"] = "".join(sorted(old ^ set(result["answer"])))
        result["needs_review"] |= not (predictions[0] == predictions[1] == result["answer"])
        return result
    candidate = set(old)
    first, second = map(set, predictions)
    conflicts = set()
    for letter in work:
        if (letter in first) != (letter in second):
            conflicts.add(letter)
        elif letter in first:
            candidate.add(letter)
        else:
            candidate.discard(letter)
    new = canonical(q, "".join(sorted(candidate)))
    if new and (q.independent or first == second):
        result["answer"] = new
        result["recheck_changes"] = "".join(sorted(candidate ^ old))
    # A second pass does not clear warnings raised by the original verifier.
    result["needs_review"] |= bool(conflicts or not new)
    return result
