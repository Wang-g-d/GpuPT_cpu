# Adapted from Wzhongkai/UCAS-GPU-Study-Flow at b790246f0941.
# Copyright (c) 2026 Wzhongkai. MIT license, see THIRD_PARTY_NOTICES.md.
"""Multiple-choice parsing for the course solver."""
import re
import unicodedata

negative = re.compile(
    r"不正确|错误的|选错项|不准确|不适用|不对的是|不可能|不一致的是|有误的是|以外|哪一项为假|不包含|错误项|哪.{0,6}错误|不成立|不属于|不符合|不恰当|有误|不合适|不包括|不合理|有问题|可能破坏|哪.{0,4}不能|\b(?:false|incorrect|except|wrong|invalid|not\s+(?:(?:a|an)\s+)?(?:true|correct|valid|appropriate))\b",
    re.I,
)
# Select a consecutive answer suffix. Earlier source labels stay in the stem.
_token = r"(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:)\]])[ \t]*"
_rows = re.compile(r"^[ \t]*" + _token, re.M)
_inline = re.compile(r"(?:^|(?<=[\s?:;。]))" + _token, re.M)
_tight = re.compile(_token.replace("A-Ha-h", "A-H"))
_code = re.compile(
    r"(?:if|while|switch|for)\s*\(|else\b|[{}]|(?:goto|return)\b|[A-Za-z_]\w*(?:\[[^]\n]+\])?\s*(?:[+*/-]?=[^=]|\+\+|--)[^\n]*;",
    re.I,
)


def parse(q):
    s = unicodedata.normalize("NFKC", q)
    for pat in (_rows, _inline, _tight):
        found = list(pat.finditer(s))[-8:]

        def letter(m):
            return (m[1] or m[2] or m[3]).upper()

        start = next(
            (j for j in range(len(found) - 1, -1, -1) if letter(found[j]) == "A"), None
        )
        if start is None:
            continue
        matches = found[start:]
        if (
            len(matches) < 2
            or "".join(map(letter, matches)) != "ABCDEFGH"[: len(matches)]
        ):
            continue
        st = s[: matches[0].start()].strip()
        if not st:
            continue
        opts = []
        for i, m in enumerate(matches):
            text = s[
                m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(s)
            ].strip()
            if not text or (m[0].rstrip().endswith(":") and _code.match(text)):
                break
            opts.append(dict(letter=letter(m), text=text))
        if len(opts) != len(matches):
            continue
        return dict(
            stem=st,
            options=opts,
            selectFalse=bool(negative.search(st)),
            multiple=not bool(
                re.search(
                    "单选|单项选择|只有一个正确|single[- ]choice|choose one", st, re.I
                )
            )
            and bool(
                re.search(
                    "多选|多项选择|哪些|(?:正确|错误|符合要求)的有|不定项|所有正确|全部正确选项|choose all|select all|multiple (?:answers|selections)|all that apply",
                    st,
                    re.I,
                )
            ),
        )
    return None
