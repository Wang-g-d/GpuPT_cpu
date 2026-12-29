"""Question format, prompt templates and model-output parsing for GpuPT."""

import re
from dataclasses import dataclass

TAGS = {
    "single": "[Select one.]",
    "multi": "[Select all that apply.]",
    "variable": "[Select one or more.]",
}
STRIP = re.compile(r"^\[Select [^]]*\]\s*", re.I)
LABELS = re.compile(r"^([A-E])\.\s*", re.M)
ROUTE = re.compile(
    r"\b(select all|choose all|check all|mark all|which (?:of the following )?"
    r"(?:statements|claims|operations|methods|conditions|actions|factors|options)"
    r"|which .{0,65}\bare\b|all that apply)\b",
    re.I,
)


@dataclass(frozen=True)
class Question:
    uid: str
    split: str
    tagged: str
    kind: str

    @property
    def bare(self):
        return STRIP.sub("", self.tagged)

    @property
    def labels(self):
        return "".join(LABELS.findall(self.bare))

    @property
    def method(self):
        # The prompt family depends on the stem without its type prefix.
        return "options" if ROUTE.search(self.bare.split("\nA.")[0]) else "short"

    @property
    def independent(self):
        return self.kind in ("multi", "variable")


def option_system(label):
    return (
        f"Evaluate ONLY option {label} of the GPU question as an independent yes/no decision. "
        "YES means the option should be selected under the exact wording of the question, "
        "including any negation. NO means it should not. Check all given constraints. "
        "An equivalent answer under another letter does not exclude this option. "
        "Do not assume a fixed number of correct options. Give one concise check for this "
        "option only. End with exactly VERDICT: YES or VERDICT: NO on its own line."
    )


def parse_final(text, labels, option):
    s = text.strip().upper().replace("**", "")
    if not s:
        return ""
    last = s.splitlines()[-1].strip()
    if option:
        m = re.fullmatch(r"(?:VERDICT\s*:\s*)?(YES|NO)[.。]?", last)
        return m[1] if m else ""
    m = re.fullmatch(r"(?:ANSWER\s*:\s*)?([ABCDE](?:[, ]*[ABCDE]){0,4})[.。]?", last)
    if not m:
        return ""
    pred = re.sub("[ ,]", "", m[1])
    if len(set(pred)) != len(pred) or not set(pred) <= set(labels):
        return ""
    return "".join(sorted(pred))


SYSTEMS = {
    "direct": "请解答 GPU 架构与编程选择题。根据题干判断是单选还是多选。逐项核对题目给定的条件，不额外假设。若只问一个最佳答案，只选最符合的一项；若问所有成立的选项，选出全部正确项。只输出按字母顺序排列的连续大写选项字母，不要标点或解释。",
    "short": "Give one concise rule or calculation to solve the GPU question. On the last line write ANSWER: followed only by the correct uppercase letters in alphabetical order. One or more options can be correct.",
    "options": "For A, B, C, D in order, give a brief true/false verdict and check for each statement. On the last line write ANSWER: followed only by all correct uppercase letters in order. One or more may be correct.",
}
