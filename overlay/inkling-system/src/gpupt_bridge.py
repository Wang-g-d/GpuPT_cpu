"""GPU9-PT：把 GpuPT 的规则求解、受限读出与双向复核接到 GPU9 本地服务上。

来源：https://github.com/Wang-g-d/GpuPT (v0.5.2)，规则模块改编自 UCAS-GPU-Study-Flow (MIT)。
本模块只做适配，不改变 GPU9 前端与接口格式：
- rule_answer():  /api/tasks 的规则直出（返回 direct 字典，格式同 photo_checks）。
- review_choice(): rag_server 生成完成后的 GpuPT 复核层（受限读出 + 双向复核），
  返回最终字母与复核备注，由 rag_server 重排成“说明…\\n最终答案 X”的文本。
"""
import os
import sys
import threading
from typing import NamedTuple

import engine
import choice_output
from gpupt_core.protocol import Question, TAGS
from gpupt_core.decisions import (
    parse_input, canonical, combine, conflict, task as review_task, task_id, MARGIN,
)
from gpupt_core.backend import GGUF
from gpupt_core import rules as gp_rules
from gpupt_core import retry as gp_retry


class Budget(NamedTuple):
    whole: int
    bounded: int
    review: int
    think: bool = True


# "cpu" 为 GPU9-PT 默认档：不做受限思考，直接预关闭 </think> 后读出候选概率，适合纯 CPU。
PROFILES = {
    "cpu": Budget(256, 256, 48, False),
    "fast": Budget(256, 1024, 256, True),
    "balanced": Budget(512, 2048, 384, True),
    "quality": Budget(1024, 4096, 768, True),
    "original": Budget(4096, 4096, 384, True),
}

_REVIEW_LOCK = threading.Lock()


def _log(message):
    if sys.stderr is not None:
        print(message, file=sys.stderr, flush=True)


def _profile_budget(profile=None):
    name = str(profile or os.environ.get("GPU9_PT_PROFILE") or "cpu").strip().lower()
    if name not in PROFILES:
        name = "cpu"
    return PROFILES[name], name


def _gpupt_question(q, spec=None):
    """把 GPU9 题面转成 GpuPT Question；不满足 GpuPT 格式（标签连续 A-C/D/E 等）时返回 None。"""
    try:
        return parse_input(q, None, "live")
    except (ValueError, TypeError):
        pass
    if spec is None:
        try:
            spec = choice_output.question(q)
        except Exception:
            spec = None
    if spec is None:
        return None
    kind = "variable" if spec.auto else ("multi" if spec.multi else "single")
    try:
        return parse_input(q, kind, "live")
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------- 规则直出

def rule_answer(q, shared=""):
    """GpuPT 规则求解器（选项轮换一致性校验）。命中返回 direct 字典，否则 None。"""
    if not q or shared:
        return None
    question = _gpupt_question(q)
    if question is None:
        return None
    out = gp_rules.solve(question)
    answer = out.get("answer") or ""
    if not answer:
        return None
    letters = canonical(question, answer)
    if not letters:
        return None
    solver = out.get("solver") or out.get("topic") or "gpupt"
    reason = (out.get("reason") or out.get("why") or "").strip()
    detail = reason or f"GpuPT {solver} 规则求解，已通过全部选项轮换一致性校验。"
    return dict(
        mode="GpuPT 规则求解 · 选项轮换校验",
        pick=letters,
        answer=f"【GpuPT 规则求解：{solver}】\n{detail}\n最终答案 {letters}",
    )


# ---------------------------------------------------------------- 受限读出与双向复核

def _api(path, **fields):
    """把 GpuPT backend 的 api(path, **fields) 映射到 GPU9 正在运行的 llama-server。"""
    timeout = 3600
    return engine.call(engine.port, "/" + path, fields or None, timeout=timeout)


def make_net(profile=None):
    budget, name = _profile_budget(profile)
    return GGUF(_api, budget, engine.CTX_SIZE, think=budget.think), name


def _decide(question, whole, bounded, reviews, threshold=MARGIN):
    """GpuPT decisions.choose 的 GPU9-PT 变体：整题初答（GPU9 主答复）恒为基准，
    逐项读出与初答冲突的选项须经正反双向复核且 |gap| 同号 ≥ 阈值才允许改判。"""
    whole = canonical(question, whole)
    bounded = canonical(question, bounded)
    primary = whole or bounded
    selected = set(primary)
    pending, uncertain, changed, checks = [], [], [], {}
    for letter in conflict(question, whole, bounded):
        pair = [reviews.get(task_id(review_task(question, letter, reverse)))
                for reverse in (False, True)]
        if None in pair:
            pending.append(letter)
            continue
        a, b = pair[0]["gap"], -pair[1]["gap"]
        checks[letter] = [round(a, 3), round(b, 3)]
        if a * b <= 0 or min(abs(a), abs(b)) < threshold:
            uncertain.append(letter)
        elif (a > 0) != (letter in selected):
            changed.append(letter)
            if a > 0:
                selected.add(letter)
            else:
                selected.discard(letter)
    if not selected:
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


def review_choice(q, letters, spec=None, profile=None):
    """GpuPT 复核层。返回 dict(final, changed, needs_review, note, info) 或 None（不适用/关闭）。"""
    if os.environ.get("GPU9_PT_REVIEW", "1") == "0":
        return None
    question = _gpupt_question(q, spec)
    if question is None or len(question.labels) < 2:
        return None
    whole = canonical(question, letters)
    if not whole:
        return None
    with _REVIEW_LOCK:  # GPU9 llama-server 单槽，串行复核避免插入其他请求
        net, name = make_net(profile)
        votes = net.vote(question)
        bounded = combine(question, votes)
        info = dict(profile=name, whole=whole, bounded=bounded,
                    vote_gaps={k or "answer": v.get("gap") for k, v in votes.items()},
                    calls=len(votes))
        if not question.independent:
            # 单选：以 GPU9 初答为准。受限读出只作一致性提示，不单独翻案。
            if bounded and bounded != whole:
                info.update(needs_review=True, final=whole)
                return dict(final=whole, changed=False, needs_review=True,
                            note=f"【GpuPT 复核】受限读出倾向 {bounded}，与初答 {whole} 不一致，保留初答，请核对。",
                            info=info)
            info.update(needs_review=False, final=whole)
            return dict(final=whole, changed=False, needs_review=False, note="", info=info)

        tasks = {}
        for letter in conflict(question, whole, bounded):
            for reverse in (False, True):
                t = review_task(question, letter, reverse)
                tasks[task_id(t)] = t
        reviews = {}
        if tasks:
            for batch in net.review(tasks):
                reviews.update(batch)
        info["review_calls"] = len(reviews)
        info["calls"] += len(reviews)
        decision = _decide(question, whole, bounded, reviews)
        final = decision["answer"] or whole
        needs_review = decision["needs_review"]

        # 可选：风险信号出现时做一次不看初答的独立重答（GpuPT retry），默认关闭。
        if os.environ.get("GPU9_PT_RETRY", "0") == "1" and gp_retry.risk_of(
                dict(answer=decision["answer"], forced=0, needs_review=needs_review,
                     votes=votes, whole=whole, bounded=bounded)):
            try:
                row = gp_retry.independent(question, net, None)
                if row.get("valid") and row.get("answer"):
                    final = row["answer"]
                    info["retry"] = row.get("answer")
            except Exception as exc:  # 重答失败保留原结论
                info["retry_error"] = str(exc)[:120]

        info.update(decision)
        info.update(final=final, needs_review=needs_review)
        note = ""
        if final != whole:
            pairs = "；".join(f"{l}: {g[0]:+.2f}/{g[1]:+.2f}"
                             for l, g in decision["check_gaps"].items()) or "无"
            note = (f"【GpuPT 双向复核】初答 {whole} → 复核后 {final}。"
                    f"受限读出 {bounded or '无'}；分歧项正/反复核 gap：{pairs}，"
                    f"须同号且 |gap|≥{MARGIN:g}。")
        elif needs_review and (decision["uncertain"] or decision["pending"]):
            letters_ = "、".join(sorted(set(decision["uncertain"] + decision["pending"])))
            note = (f"【GpuPT 复核】受限读出 {bounded or '无'}；分歧项 {letters_} "
                    f"未达到改判阈值，保留初答 {whole}，请核对。")
        return dict(final=final, changed=final != whole, needs_review=needs_review,
                    note=note, info=info)
