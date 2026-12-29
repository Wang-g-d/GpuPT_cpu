"""Scalar-mask properties and symbolic costs under explicit same-size conventions."""
from fractions import Fraction
import re

from .course_checks import halo, norm

# Remove only the supported qualifiers. The remaining text is checked for
# conflicting conventions and ambiguous requests before calling any formula.
_CONVENTIONS = (
    r"\bstride\s*(?:of|is|=)?\s*1(?!\w|[.]\d| *[-+*/])|\bunit stride\b",
    r"\bcent(?:er|re) alignment\b|\bcent(?:er|re)[ -]aligned\b",
    r"\bzero padding(?: at boundaries)?\b|\bzero[ -]padded\b",
    r"\b(?:mask )?(?:non[ -]?flipping|not flipped|without flipping)\b",
    r"\boutput (?:spatial )?(?:dimensions|size) equal to input (?:dimensions|size)\b"
    r"|\bsame[ -](?:size|length) output\b",
)


def _mask(coeffs, options):
    entries = re.split(r" *, *| +", coeffs.strip())
    if not (3 <= len(entries) <= 31 and len(entries) % 2):
        return
    if any(not re.fullmatch(r"-?\d{1,5}(?:/[1-9]\d{0,4}|\.\d{1,6})?", e) for e in entries):
        return
    values = [Fraction(e) for e in entries]
    r = len(values) // 2
    if values.count(0) == len(values) - 1 and 1 in values:
        offset = values.index(1) - r
        wanted = {-1: "right", 0: "identity", 1: "left"}.get(offset)
        reason = f"掩码不翻转，P[i] 取 N[i{offset:+d}]，输入信号相对输出下标移动 {-offset} 格。"
    elif min(values) >= 0 and sum(values) == 1:
        wanted = "mean"
        reason = "各权重非负且和为 1，输出是窗口内样本的加权平均。"
    elif values == [Fraction(-1, 2), 0, Fraction(1, 2)]:
        wanted = "derivative"
        reason = "单位间距下，(N[i+1]−N[i−1])/2 是一阶导数的中心差分近似。"
    else:
        return
    patterns = {
        "left": r"shift left(?: by one)?", "right": r"shift right(?: by one)?",
        "identity": r"repeat the value|identity", "mean": r"(?:the )?weighted (?:mean|average)",
        "derivative": r"taking a derivative|first derivative|central difference",
    }
    hits = []
    for key, text in options:
        name = next((k for k, p in patterns.items() if re.fullmatch(p, text.rstrip("."))), None)
        if name is None:
            return
        if name == wanted:
            hits.append(key)
    if len(hits) == 1:
        return reason, hits[0]


def solve(text):
    if not text.startswith("[Select one.]") or len(text) > 24000:
        return
    stem, *items = re.split(r"(?m)^([A-E])\. ", text)
    s = norm(stem.removeprefix("[Select one.]"))
    if "convolution" not in s or len(items) < 6:
        return
    # Preserve exponent notation before NFKC maps superscripts to digits.
    opts = [(k, norm(v.replace("²", "^2"))) for k, v in zip(items[::2], items[1::2])]
    for pattern in _CONVENTIONS:
        s, count = re.subn(pattern, " ", s)
        if count != 1:
            return
    s = norm(s)
    relation = r"\bm\s*=\s*2\s*\*?\s*r\s*\+\s*1\b(?!\s*[-+*/])"
    bound = r"\bn\s*(?:≥|>=)\s*r\b(?!\s*[-+*/])"
    explicit = len(re.findall(relation, s)) == len(re.findall(bound, s)) == 1
    s = re.sub(relation + "|" + bound, " ", s)
    s = re.sub(r"\bindexing starts from zero\b", " ", s)
    if re.search(
        r"stride|step|padd|dilat|flip|wrap|shift|reflect|periodic|replicat|mirror|causal|"
        r"align|index|broadcast|separable|channel|offset|even|asymmetr|[=<>≤≥]|"
        r"\b(?:valid|full|reverse|no|without|except|incorrect|false|excluding|instead|"
        r"only|additional|extra|per|each output|different|or|nonzero|circular|skipping|ignore|"
        r"instead|opposite|incorrectly|twice|half|double|tripled|"
        r"batch|batches|filters|figure|diagram|below|above|approximately)\b"
        r"|\bnot\b(?! treated as multiplications)|\b\d+d\b(?! convolution)", s
    ):
        return
    mask = re.search(r"\b1d convolution mask \[([0-9, ./\-]{3,192})\]", s)
    if mask and s.count("[") == 1 and re.search(r"\bdoing\b|\beffect\b|\boperation\b", s):
        result = _mask(mask[1], opts)
        task = "mask"
    elif explicit and len(re.findall(r"\b[12]d convolution\b", s)) == 1:
        tasks = re.findall(
            r"how many halo cells are there in total|how many multiplications are performed|"
            r"what is the size of p|average number of times each input element", s,
        )
        if len(tasks) != 1 or s.count("?") > 1:
            return
        task = tasks[0]
        result = halo(s, s, opts, require_formulas=True)
    else:
        return
    if result and result[1]:
        return dict(answer=result[1], topic="stencil", fields={"operation": task}, reason=result[0])
