"""官方文档补充知识卡（data/official_cards.jsonl）：词项锚定匹配，最多注入一张。

卡片来自 V0-V6 实验的 knowledge/official.jsonl，内容为 NVIDIA CUDA 官方文档
（Best Practices Guide / Runtime API / Binary Utilities / Programming Guide）
的事实摘录（英文事实 + 中文概括），不含题目或答案键。匹配算法与
GpuPT-V0-V6/experiment/retrieval.py 的 _best 一致：对题干做词项 IDF 加权，
cuda* 标识符、带 . 或 _ 的符号与工具名作为锚点；选项词只参与加分，不单独触发。
若 course_notes 已命中同一主题则由调用方传入 note_titles 去重跳过。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import unicodedata

CARDS_FILE = Path(__file__).resolve().parents[1] / "data" / "official_cards.jsonl"
RECORD_PREFIX = "gpu-doc-"

try:
    from gpupt_core.evidence import norm, tokens
    from gpupt_core.hybrid import _EXTRA_LABEL, _NAME, _identifiers
except Exception:  # gpupt_core 缺失时整层静默禁用
    norm = tokens = _EXTRA_LABEL = _NAME = _identifiers = None

_TOOL = {"ptx", "sass", "simt", "simd", "wmma", "nvcc", "nvdisasm", "elf",
         "cuobjdump", "threadidx", "blockidx", "blockdim", "griddim", "warpsize"}
_UNSAFE = re.compile(
    r"答案|正确选项|解答|试题|例题|选择题|习题|讲评|<\||</?think>"
    r"|\b(?:solution|answer|gold|correct choice|correct option|answer key)\b"
    r"|\b(?:option|choice)\s+[\[(]?[a-h]\b|select all that apply"
    r"|(?:^|\s)(?-i:\([A-H]\)|[A-H][.)、])(?=\s|$)", re.I
)
_DENY_FIELDS = {"q", "gold", "answer", "answers", "correct", "options", "opts",
                "label", "solution", "question", "answer_key"}
_ID = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}")
_GENERIC = set("gpu gpus cpu cpus cuda block blocks warp warps thread threads "
               "memory kernel kernels device host code data program execution using "
               "value values different following statement statements same number "
               "each required input output student result function shared global "
               "access size maximum call calling chosen choose possible".split())

# 与 course_notes 现有卡片主题重复的官方卡：对应课程卡已命中时不再重复注入。
_DEDUP_WITH_NOTES = {
    "official_block_size": "性能调优",
    "official_occupancy": "驻留上限",
    "official_bank_conflicts": "共享内存",
    "official_pinned_memory": "主机与设备",
    "official_async_copy": "主机与设备",
}


@dataclass(frozen=True)
class _Card:
    uid: str
    section: str
    text: str
    flat: str
    terms: frozenset
    words: frozenset
    source: str


@lru_cache(maxsize=4)
def _read(path, size, mtime_ns):
    out = []
    if tokens is None or norm is None or _EXTRA_LABEL is None:
        return ()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or _DENY_FIELDS.intersection(row):
                continue
            uid, text = row.get("slide_id"), row.get("text")
            if not isinstance(uid, str) or not _ID.fullmatch(uid) or not isinstance(text, str):
                continue
            if row.get("accepted", True) is not True or not row.get("sources"):
                continue
            text = " ".join(unicodedata.normalize("NFKC", text).split())
            if not 24 <= len(text) <= 280 or _UNSAFE.search(text) or _EXTRA_LABEL.search(text):
                continue
            source = row["sources"][0] if isinstance(row["sources"], list) else str(row["sources"])
            out.append(_Card(uid, str(row.get("section") or "CUDA 文档"), text, norm(text),
                             _terms(text), frozenset(_words(text)), str(source)))
    return tuple(out)


def _words(text):
    return set(_NAME.findall(unicodedata.normalize("NFKC", text).lower()))


def _terms(text):
    plurals = {"banks", "conflicts", "warps", "threads", "blocks", "instructions", "lanes"}
    return frozenset(w[:-1] if w in plurals else w for w in tokens(text))


def _anchors(stem):
    return {w for w in _identifiers(stem)
            if w.startswith("cuda") or "." in w or "_" in w} | (_words(stem) & _TOOL)


def _focus(stem):
    after = stem.rpartition("}")[-1].strip()
    if "}" in stem and len(after) >= 16:
        return after
    return " ".join(line for line in stem.splitlines() if not re.search(
        r"^\s*(?:#|//|__global__|\{|\})|;\s*(?://.*)?$", line))


def cards():
    try:
        info = CARDS_FILE.stat()
        return _read(str(CARDS_FILE.resolve()), info.st_size, info.st_mtime_ns)
    except (OSError, UnicodeError):
        return ()


def match(parsed, fallback_q="", note_titles=()):
    """返回最匹配的官方卡（_Card）；无匹配或 gpupt_core 不可用时返回 None。"""
    pool = cards()
    if not pool or tokens is None:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("stem"), str) and parsed["stem"].strip():
        stem = parsed["stem"]
        options = [item["text"] for item in parsed.get("options") or ()
                   if isinstance(item, dict) and isinstance(item.get("text"), str)]
    else:
        stem = str(fallback_q or "")
        options = []
    if not stem.strip():
        return None
    covered = set(note_titles or ())
    focus = _focus(stem)
    main = _terms(focus)
    anchors = _anchors(focus)
    opts = _terms(" ".join(options)) - main
    stem_key = norm(focus)
    option_keys = {s for s in map(norm, options) if len(s) >= 10}
    df = Counter(t for card in pool for t in card.terms)
    idf = {t: math.log((len(pool) + 1) / (f + 1)) + 1 for t, f in df.items()}
    winner = None
    best = 0.0
    for card in pool:
        if len(stem_key) >= 24 and stem_key in card.flat:
            continue
        if sum(key in card.flat for key in option_keys) >= 2:
            continue
        matched = card.terms & main
        specific = matched - _GENERIC
        anchored = anchors & card.words
        rare = any(df[t] <= max(2, len(pool) * 0.05) for t in specific)
        exact = any(a.startswith("cuda") or "." in a or "_" in a or a in
                    {"nvcc", "nvdisasm", "cuobjdump", "elf"} for a in anchored)
        if not exact and (len(matched) < 3 or len(specific) < 2 or not rare):
            continue
        score = (sum(idf[t] for t in sorted(matched)) + 6 * len(anchored)
                 + 0.35 * sum(idf[t] for t in sorted(card.terms & opts)))
        score /= math.sqrt(10 + len(card.terms))
        if card.uid.startswith("official_"):
            score *= 1.15
        if score > best:
            best, winner = score, card
    if winner is not None and _DEDUP_WITH_NOTES.get(winner.uid) in covered:
        return None
    return winner


def note_text(card):
    return f"【官方文档补充·{card.section}】{card.text}"


def record(card):
    return dict(id=RECORD_PREFIX + card.uid, kind="考点", c=0,
                title="官方文档·" + card.section, body=card.text,
                source=f"NVIDIA CUDA 文档 · {card.section}（{card.source}）", links=[])


def lookup(parsed, fallback_q="", note_titles=()):
    card = match(parsed, fallback_q, note_titles)
    return note_text(card) if card else ""


def register_records(search_records):
    for card in cards():
        search_records.setdefault(RECORD_PREFIX + card.uid, record(card))
