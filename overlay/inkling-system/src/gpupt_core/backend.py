"""Greedy Qwen generation and constrained next-token comparisons via llama.cpp."""

import math
from concurrent.futures import ThreadPoolExecutor
from .protocol import SYSTEMS, option_system, parse_final
from .decisions import canonical, task_id


def prompt(system, q, think):
    return (
        "<|im_start|>system\n"
        + system.strip()
        + "<|im_end|>\n<|im_start|>user\n"
        + q.strip()
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        + ("" if think else "\n</think>\n\n")
    )


def system_for(q, mode):
    return SYSTEMS[mode].replace(
        "A, B, C, D in order", ", ".join(q.labels) + " in order"
    )


class GGUF:
    def __init__(self, api, budget, ctx, think=True):
        self.api = api
        self.budget = budget
        self.ctx = ctx
        self.think = think  # False: 直接预闭 </think> 的快速受限读出（GPU9-PT 新增）
        self.slots = api("props")["total_slots"]

        def special(s):
            tokens = self.enc(s)
            if len(tokens) != 1:
                raise ValueError(
                    f"Unexpected tokenizer for {s!r}. Check the model revision."
                )
            return tokens[0]

        self.labels = {label: special(" " + label) for label in [*"ABCDE", "YES", "NO"]}
        self.close = special("</think>")
        self.end = special("<|im_end|>")
        special("<|im_start|>")

    def enc(self, s):
        return self.api("tokenize", content=s, add_special=False, parse_special=True)[
            "tokens"
        ]

    def generate(self, p, budget, slot, stops):
        if len(p) + budget > self.ctx:
            raise ValueError(
                f"Need {len(p)+budget} tokens in one slot. Increase --ctx or select a smaller profile."
            )
        x = self.api(
            "completion",
            prompt=p,
            n_predict=budget,
            id_slot=slot,
            temperature=0.0,
            repeat_penalty=1.0,
            seed=42,
            stop=stops,
            cache_prompt=False,
            return_tokens=True,
        )
        if x.get("truncated"):
            raise ValueError("Context overflow")
        return x

    def freeform(self, q, mode, cap):
        p = self.enc(prompt(system_for(q, mode), q.tagged, False))
        row = self.generate(p, cap, 0, [])
        limited = row["stop_type"] == "limit"
        text = row["content"].split("</think>")[-1]
        answer = "" if limited else canonical(q, parse_final(text, q.labels, False))
        return dict(
            answer=answer, generated=row["tokens_predicted"], forced=int(limited)
        )

    def direct(self, q):
        return self.freeform(q, "direct", 12)

    def whole(self, q):
        row = self.freeform(q, q.method, self.budget.whole)
        if row["answer"]:
            return dict(row, fallback=False)
        direct = self.direct(q)
        return dict(
            answer=direct["answer"],
            generated=row["generated"] + direct["generated"],
            forced=row["forced"] + direct["forced"],
            fallback=True,
        )

    def bounded(self, slot, t, cap):
        binary = bool(t["letter"])
        if self.think:
            pr = self.enc(prompt(t["system"], t["q"], True))
            x = self.generate(pr, cap - 12, slot, ["</think>"])
            seq = x["tokens"]
            forced = x["stop_type"] != "word" and self.close not in seq
            if self.close in seq:
                seq = seq[: seq.index(self.close)]
            if self.end in seq:
                seq = seq[: seq.index(self.end)]
            suffix = self.enc("</think>\n\n" + ("VERDICT:" if binary else "ANSWER:"))
        else:
            # 快速模式：不做受限思考，直接以预关闭的 </think> 提示读出下一 token 分布。
            pr = self.enc(prompt(t["system"], t["q"], False))
            seq = []
            forced = False
            suffix = self.enc("VERDICT:" if binary else "ANSWER:")
        labels = ["YES", "NO"] if binary else list(t["labels"])
        if len(pr) + len(seq) + len(suffix) + 1 > self.ctx:
            raise ValueError("Candidate score context overflow")
        # Identical logit offset for legal candidates, no truncation filters.
        # At temperature 1 the log probability ratio equals their raw logit difference.
        bias = [[self.labels[l], 80.0] for l in labels]
        result = self.api(
            "completion",
            prompt=pr + seq + suffix,
            id_slot=slot,
            n_predict=1,
            cache_prompt=True,
            logit_bias=bias,
            n_probs=8,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            repeat_penalty=1.0,
            seed=42,
            post_sampling_probs=True,
        )
        if result.get("truncated"):
            raise ValueError("Candidate score context overflow")
        probs = {
            v["id"]: v["prob"]
            for v in result["completion_probabilities"][0]["top_probs"]
        }
        if any(probs.get(self.labels[l], 0) <= 0 for l in labels):
            raise RuntimeError(
                "Missing candidate probabilities. Check llama.cpp build and tokenizer."
            )
        scores = {l: math.log(probs[self.labels[l]]) for l in labels}
        ordered = sorted(labels, key=scores.get, reverse=True)
        a, b = labels if binary else ordered[:2]
        return dict(
            pick=ordered[0],
            gap=round(scores[a] - scores[b], 5),
            forced=forced,
            generated=len(seq) + len(suffix) + 1,
        )

    def batch(self, tasks, cap):
        with ThreadPoolExecutor(max_workers=self.slots) as pool:
            for k in range(0, len(tasks), self.slots):
                batch = tasks[k : k + self.slots]
                jobs = [
                    pool.submit(self.bounded, i, t, cap) for i, t in enumerate(batch)
                ]
                for t, f in zip(batch, jobs):
                    yield t, f.result()

    def vote(self, q):
        tasks = [
            dict(
                letter=l,
                system=option_system(l) if l else system_for(q, q.method),
                q=q.tagged,
                labels=q.labels,
            )
            for l in (q.labels if q.independent else [""])
        ]
        return {
            t["letter"]: dict(bounded=d["pick"], **d)
            for t, d in self.batch(tasks, self.budget.bounded)
        }

    def review(self, tasks):
        yield {
            task_id(t): d
            for t, d in self.batch(list(tasks.values()), self.budget.review)
        }
