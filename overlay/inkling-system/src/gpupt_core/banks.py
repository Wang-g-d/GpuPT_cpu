"""Shared word arbitration with broadcast, and explicit row padding."""

import re

from .mapping import bank_profile
from .protocol import TAGS


_STRIDED = re.compile(
    r"lanes (\d{1,2}) (?:to|through) (\d{1,2}) read distinct shared words at "
    r"(\d{1,9}) *\+ *lane *\* *(\d{1,9})\. word w maps to bank w *% *(\d{1,4})\. "
    r"each bank supplies one word per round\. "
)
_GROUPED = re.compile(
    r"a full warp reads shared float32 words with index "
    r"(\d{1,9}) *\+ *\(lane */ *(\d{1,5})\) *\* *(\d{1,9}), using integer division\. "
    r"a bank serves one distinct word per round; same-word reads broadcast\. "
    r"there are (\d{1,4}) banks indexed modulo \4\. "
)
_PADDED = re.compile(
    r"shared memory holds (\d{1,6}) independent arrays? of (\d{1,6}) rows? and "
    r"(\d{1,6}) (float32|float64|int32|float16) columns?\. each row is padded "
    r"with (\d{1,6}) additional \4 values?\. "
)
_MULTI = {
    "which statements hold?", "select every valid conclusion.",
    "identify the correct statements.", "which of these claims are true?",
    "select all that apply.", "which statements are valid?", "which conclusions follow?",
    "select all claims supported by these assumptions.", "identify all correct results.",
    "select every correct statement.",
}


def _profile(stem):
    if m := _PADDED.match(stem):
        count, rows, cols = map(int, m.groups()[:3])
        size, pad = int(m[4][-2:]) // 8, int(m[5])
        if min(count, rows, cols) <= 0:
            return None
        pitch = (cols + pad) * size
        metrics = {
            "row stride in bytes": pitch,
            "padding bytes in total": count * rows * pad * size,
            "unpadded bytes across all arrays": count * rows * cols * size,
            "bytes for all arrays": count * rows * pitch,
        }
        reason = (
            f"{count} arrays × {rows} rows, each row has {cols} + {pad} "
            f"elements of {size} bytes. Padded row stride = {pitch} bytes."
        )
        return m.end(), "padding", metrics, reason
    if m := _STRIDED.match(stem):
        start, end, offset, step, banks = map(int, m.groups())
        if not 0 <= start <= end < 32 or not step:
            return None
        group = 1
    elif m := _GROUPED.match(stem):
        offset, group, step, banks = map(int, m.groups())
        if not group:
            return None
        start, end = 0, 31
    else:
        return None
    if not banks:
        return None
    words = [offset + (lane // group) * step for lane in range(start, end + 1)]
    used, rounds = bank_profile(words, banks)
    distinct = len(set(words))
    metrics = {
        "banks used": used, "distinct banks touched": used,
        "last lane bank id": words[-1] % banks, "unused banks": banks - used,
        "service rounds": rounds, "distinct shared words": distinct,
        "reads beyond the first per word summed across words": len(words) - distinct,
    }
    reason = (
        f"word = {offset} + floor(lane/{group}) × {step}. "
        f"{distinct} distinct words across {used} banks by word modulo {banks}. "
        f"Maximum distinct words in a bank = {rounds}."
    )
    return m.end(), "bank", metrics, reason


def solve(text: str) -> dict | None:
    if not isinstance(text, str) or len(text) > 24000:
        return None
    parts = re.split(r"(?m)^([A-E])\. *", text)
    labels = "".join(parts[1::2])
    if labels not in ("AB", "ABC", "ABCD", "ABCDE"):
        return None
    raw = parts[0].strip()
    multi = raw.startswith((TAGS["multi"], TAGS["variable"]))
    tag = next((v for v in TAGS.values() if raw.startswith(v)), "")
    stem = " ".join(raw[len(tag):].lower().split()).replace("×", "*")
    profile = _profile(stem)
    if not profile:
        return None
    pos, topic, metrics, reason = profile
    question = stem[pos:]
    if multi:
        if question not in _MULTI:
            return None
    else:
        target = re.sub(
            r'^(?:find (?:the )?|what is the value for |select the correct result for:? '
            r'|report the following metric: )', "", question,
        ).rstrip(".?").strip('"')
        if target not in metrics:
            return None
    winners = []
    for letter, option in zip(labels, parts[2::2]):
        option = " ".join(option.lower().split()).rstrip(".")
        if multi:
            lhs, mark, option = option.partition("=")
            target = lhs.strip()
            if not mark or target not in metrics:
                return None
        if not re.fullmatch(r"\d{1,24}", option.strip()):
            return None
        if int(option) == metrics[target]:
            winners.append(letter)
    if winners and (multi or len(winners) == 1):
        return dict(answer="".join(winners), topic=topic, fields=metrics, reason=reason)
