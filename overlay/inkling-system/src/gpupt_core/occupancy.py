"""Conservative, text-only SM resource accounting for stated classroom limits."""

from fractions import Fraction
import re
import unicodedata


class Unclear(ValueError):
    pass


def _one(values):
    distinct = set(values)
    if len(distinct) > 1:
        raise Unclear("conflicting values for one quantity")
    return next(iter(distinct), None)


def _int(text, *patterns):
    return _one(int(x) for p in patterns for x in re.findall(p, text))


def _scale(unit):
    return 1024 if unit in ("kb", "kib") else 1


def _bytes(text, *patterns):
    return _one(int(x) * _scale(u) for p in patterns for x, u in re.findall(p, text))


def _number(value, unit):
    """Allow simple products/ratios, never execute option text."""
    if re.search(r"\d\s+\d", value) or len(value) > 100:
        raise Unclear("ambiguous or excessive numeric expression")
    val = value.strip().rstrip("。").replace(" ", "").replace("×", "*")
    m = re.fullmatch(
        r"(\d+(?:\.\d+)?(?:[*/]\d+(?:\.\d+)?)*)(%|kib|kb|b|bytes?|字节|registers?|个)?",
        val,
    )
    if not m:
        raise Unclear("non-numeric choice")
    suffix = m[2] or ""
    if (
        suffix
        not in {
            "fraction": ("", "%"),
            "bytes": ("", "kib", "kb", "b", "byte", "bytes", "字节"),
            "count": ("", "个", "register", "registers"),
        }[unit]
    ):
        raise Unclear("incompatible unit")
    parts = re.split(r"([*/])", m[1])
    answer = Fraction(parts[0])
    for i in range(1, len(parts), 2):
        v = Fraction(parts[i + 1])
        answer = answer * v if parts[i] == "*" else answer / v
    return answer / 100 if suffix == "%" else answer * _scale(suffix)


def _match(options, target, unit, nearest=False):
    dist = {k: abs(_number(v, unit) - target) for k, v in options.items()}
    margin = min(dist.values())
    if margin and not nearest:
        return []
    result = [k for k, d in dist.items() if d == margin]
    return result if len(result) == 1 else []


_SM = r"(?:sm\b|simt core|流多处理器)"
_MEM = r"(?:shared? memory|共享内存|共享存储器)"
_UNIT = r"(?<![\d.-])(\d+)\s*[- ]?(kib|kb|bytes?|b|字节)"
_NUM = r"(?<![\d.])(\d+)(?!\d|\.\d)"
_EQ = r"\s*(?:of|is|=|:|为|是)?\s*"
_MAX = r"(?:max(?:imum)?(?: number of)?|at most|up to)"


def _resource(option):
    s = option.strip().strip(".。")
    s = re.sub(r"^(?:the )?(?:total |maximum |max )?(?:amount of |number of )?", "", s)
    s = re.sub(rf" per {_SM}$", "", s)
    s = re.sub(r"^(?:每个?sm的?)?(?:最大|总)?", "", s)
    s = re.sub(r"(?:数量|数|容量|总量)$", "", s)
    for name, pat in (
        ("blocks", r"(?:thread )?blocks?|线程块"),
        ("threads", r"threads?|线程"),
        ("registers", r"registers?|寄存器"),
        ("shared", _MEM),
    ):
        if re.fullmatch(pat, s):
            return name
    return None


def _params(text):
    # A device cap in "up to 512 threads per block" does not set the launch size.
    launch_text = re.sub(rf"{_MAX} {_NUM} threads? per block", "", text)
    t = _int(
        launch_text,
        rf"block size{_EQ}{_NUM}",
        rf"{_NUM} threads? per (?:thread )?block",
        rf"each (?:thread )?block (?:has|contains|includes) {_NUM} threads?",
        rf"每(?:个)?(?:线程块|block)(?:有|包含|含|启动)?\s*{_NUM}\s*个?线程",
        rf"(?:线程块大小|块大小){_EQ}{_NUM}",
    )
    max_b = _int(
        text,
        rf"{_MAX} (?:thread )?blocks? per {_SM}{_EQ}{_NUM}",
        rf"{_MAX} {_NUM} (?:resident )?(?:thread )?blocks? per {_SM}",
        rf"(?:sm|流多处理器).{{0,8}}?最多(?:可)?(?:同时)?(?:驻留|容纳)?\s*{_NUM}\s*个?线程块",
    )
    max_t = _int(
        text,
        rf"{_MAX} (?:active )?threads?(?: per {_SM})?{_EQ}{_NUM}",
        rf"{_MAX} {_NUM} (?:active )?threads? per {_SM}",
        rf"(?:sm|流多处理器).{{0,8}}?最多(?:可)?(?:同时)?(?:驻留|容纳)?\s*{_NUM}\s*个?线程(?!块)",
    )
    # A pair of SM-wide limits in a single clause, in either order.
    for first, unit, second, other in re.findall(
        rf"\bsm (?:has|supports|can accommodate) (?:a maximum of|up to|at most) {_NUM} "
        rf"(?:resident )?(?:thread )?(blocks|threads) (?:and|or) {_NUM} "
        rf"(?:resident )?(?:thread )?(blocks|threads)(?=[.,;]|$)",
        text,
    ):
        if unit == other:
            raise Unclear("ambiguous pair of limits")
        both = {unit: int(first), other: int(second)}
        max_b = _one([both["blocks"]] + ([max_b] if max_b is not None else []))
        max_t = _one([both["threads"]] + ([max_t] if max_t is not None else []))
    max_w = _int(
        text,
        rf"{_MAX} {_NUM} (?:active )?warps?(?: per {_SM}|\b)",
        rf"{_MAX} warps? per {_SM}{_EQ}{_NUM}",
        rf"最多(?:驻留)?\s*{_NUM}\s*个?warp",
    )
    warp = _int(
        text,
        rf"{_NUM} threads? per warp",
        rf"warp size{_EQ}{_NUM}",
        rf"每个?warp(?:有|含|包含)?\s*{_NUM}\s*个?线程",
    )
    block_cap = _int(
        text,
        rf"{_MAX} (?:active )?threads? per block{_EQ}{_NUM}",
        rf"{_MAX} {_NUM} threads? per block",
    )
    shared = _bytes(
        text,
        rf"{_UNIT} (?:of )?{_MEM} per {_SM}",
        rf"{_MEM} per {_SM}{_EQ}{_UNIT}",
        rf"(?:sm|流多处理器)(?:有|具有|拥有|提供)\s*{_UNIT}\s*{_MEM}",
    )
    reg = _int(
        text,
        rf"(?:total )?number of (?:\d+-byte )?registers?(?: per {_SM})?{_EQ}{_NUM}",
        rf"{_NUM} (?:\d+-byte )?registers? per {_SM}",
        rf"(?:sm|流多处理器)(?:有|具有|拥有|提供)\s*{_NUM}\s*个?寄存器",
    )
    per_reg = _int(
        text,
        rf"each thread (?:uses|needs|requires) {_NUM} registers?",
        rf"{_NUM} registers? per thread",
        rf"每个?线程(?:需要|占用|使用)\s*{_NUM}\s*个?寄存器",
    )
    per = {}
    for name, z in [("thread", r"线程(?!块)"), ("block", "线程块")]:
        prefix = rf"each (?:thread )?{name} (?:uses|needs|requires|allocates) (?:an? )?(?:additional |extra )?"
        explicit = _bytes(
            text,
            rf"{prefix}{_UNIT} (?:of )?{_MEM}",
            rf"{_UNIT} (?:of )?{_MEM} per {name}",
            rf"每个?{z}(?:额外|另)?(?:需要|占用|使用)\s*{_UNIT}\s*{_MEM}",
        )
        elements = [
            int(n) * int(width)
            for n, width in re.findall(
                rf"{prefix}(\d+) (\d+)-byte (?:data|elements?|values?|words?) in {_MEM}",
                text,
            )
        ]
        per[name] = _one([*elements, *([] if explicit is None else [explicit])])
    both = re.findall(
        rf"each thread (?:needs|uses|requires) (\d+)-byte data in registers and {_MEM} respectively",
        text,
    )
    if both:
        width = _int(text, r"(\d+)-byte registers")
        if not width:
            raise Unclear("unknown register width")
        per["thread"] = _one(
            [int(v) for v in both]
            + ([per["thread"]] if per["thread"] is not None else [])
        )
        if per["thread"] % width:
            raise Unclear("fractional register")
        per_reg = _one(
            [per["thread"] // width] + ([per_reg] if per_reg is not None else [])
        )
    return dict(
        threads_per_block=t,
        max_blocks=max_b,
        max_threads=max_t,
        max_warps=max_w,
        warp_size=warp,
        max_block_size=block_cap,
        sm_shared_bytes=shared,
        sm_registers=reg,
        shared_per_thread=per["thread"],
        shared_extra_per_block=per["block"],
        registers_per_thread=per_reg,
    )


def _limits(p, n):
    if n <= 0 or (p["max_block_size"] and n > p["max_block_size"]):
        raise Unclear("illegal block size")
    result = {}
    if p["max_blocks"]:
        result["blocks"] = p["max_blocks"]
    if p["max_threads"]:
        result["threads"] = p["max_threads"] // n
    if p["max_warps"]:
        warp = p["warp_size"]
        if not warp:
            raise Unclear("missing warp width")
        result["warps"] = p["max_warps"] // ((n + warp - 1) // warp)
    shared = (p["shared_per_thread"] or 0) * n + (p["shared_extra_per_block"] or 0)
    if shared:
        if not p["sm_shared_bytes"]:
            raise Unclear("unknown shared memory limit")
        result["shared"] = p["sm_shared_bytes"] // shared
    registers = (p["registers_per_thread"] or 0) * n
    if registers:
        if not p["sm_registers"]:
            raise Unclear("unknown register count")
        result["registers"] = p["sm_registers"] // registers
    return result, shared, registers


def solve(q: str) -> dict | None:
    """Return a uniquely validated selection or abstain on unsupported wording."""
    if not isinstance(q, str) or len(q) > 12500:
        return None
    try:
        return _solve(q)
    except (Unclear, ValueError, ZeroDivisionError):
        return None


def _solve(q):
    raw = unicodedata.normalize("NFKC", q).lower()
    parts = re.split(r"(?m)^[ \t]*(?:\()?([a-e])[.、)]\s*", raw)
    opts = {k.upper(): " ".join(v.split()) for k, v in zip(parts[1::2], parts[2::2])}
    if (
        len(opts) < 2
        or len(opts) * 2 + 1 != len(parts)
        or set(opts) != set("ABCDE"[: len(opts)])
    ):
        return None
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", " ".join(parts[0].split()))
    if not re.search(r"occupancy|驻留|占用率|每个?sm|per simt core|per sm\b", s):
        return None
    if re.search(
        r"\b(?:not|except|false|incorrect|invalid|impossible)\b|不可能|不正确|错误|取整粒度|round(?:ed)? up to",
        s,
    ):
        return None
    if re.search(
        r"\d{11}|[−-]\s*\d|\d\.\d|\d[eE][+-]?\d|\d\s*[×*]\s*\d|\d\s*[xX]\s*\d|\d\s*[/]\s*\d",
        s,
    ):
        return None
    multi = bool(re.search(r"select (?:all|one or more)|多选|不定项", s))

    def answer(keys, fields, reason):
        if not keys or (len(keys) != 1 and not multi):
            return None
        return dict(
            answer="".join(sorted(keys)),
            topic="occupancy",
            fields={k: v for k, v in fields.items() if v is not None},
            reason=reason,
        )

    p = _params(s)
    if any(v is not None and v <= 0 for v in p.values()):
        return None
    ask = re.sub(
        r"(?:kb is 1024 b\. |ignore allocation granularity and unlisted resource limits\.)",
        "",
        s,
    ).strip()
    target = re.split(r"[?。]|\.(?=\s|$)", ask.rstrip("?。."))[-1]
    classes = {key: _resource(v) for key, v in opts.items()}
    if re.search(
        r"occupancy (?:per (?:simt core|sm) )?is (?:decided|determined) by|哪些资源决定.*占用率",
        target,
    ):
        if not multi or None in classes.values() or "limit" in target:
            return None
        return answer(
            list(opts),
            {"resources": classes},
            "选项均为驻留线程块数量的硬件上限，实际瓶颈还需给定每块消耗。",
        )
    if re.search(r"possible block sizes|可行的线程块大小", target):
        ignore_unlisted = "ignore allocation granularity and unlisted" in s
        if not multi or not (
            (p["max_block_size"] or ignore_unlisted)
            and p["max_blocks"]
            and p["max_threads"]
            and p["sm_shared_bytes"]
            and p["shared_per_thread"]
            and (
                not p["sm_registers"]
                or p["registers_per_thread"]
                or "ignore allocation granularity and unlisted" in s
            )
        ):
            return None
        if not all(re.fullmatch(r"[1-9]\d{0,8}", v) for v in opts.values()):
            return None
        sizes = {k: int(v) for k, v in opts.items()}
        counts = {
            k: (
                min(_limits(p, n)[0].values())
                if n > 0 and (not p["max_block_size"] or n <= p["max_block_size"])
                else 0
            )
            for k, n in sizes.items()
        }
        return answer(
            [k for k, c in counts.items() if c >= 1],
            dict(p, residency=counts),
            f"按题目列出的约束，各候选块大小的可驻留块数为 {counts}，至少一块即为可行。",
        )
    n = p["threads_per_block"]
    if not n:
        return None
    explicit = _int(
        s,
        rf"allow(?:s)? a maximum of {_NUM} (?:thread )?blocks to reside simultaneously",
        rf"可同时驻留\s*{_NUM}\s*个?线程块",
    )
    if not explicit:
        if not p["max_blocks"] or not (p["max_threads"] or p["max_warps"]):
            return None
        if (
            p["sm_shared_bytes"]
            and p["shared_per_thread"] is None
            and p["shared_extra_per_block"] is None
        ):
            return None
        if (
            p["sm_registers"]
            and p["registers_per_thread"] is None
            and "ignore allocation granularity and unlisted" not in s
        ):
            return None
    limits, shared, registers = _limits(p, n)
    if explicit:
        limits["resident"] = explicit
    if not limits or min(limits.values()) <= 0:
        return None
    blocks = min(limits.values())
    if explicit and explicit != blocks:
        return None
    fields = dict(
        p,
        limits=limits,
        resident_blocks=blocks,
        shared_bytes_per_block=shared,
        registers_per_block=registers,
        active_threads=n * blocks,
    )
    base = f"各资源最多允许 {limits} 块，取最小值 {blocks}。"
    if re.search(
        r"limitation factor|limiting (?:resource|factor)|瓶颈|限制因素", target
    ):
        tight = {k for k, v in limits.items() if v == blocks}
        if None in classes.values() or not tight <= set(classes.values()):
            return None
        return answer(
            [k for k, v in classes.items() if v in tight],
            fields,
            base + "所有并列最小值均为限制因素。",
        )
    resource_request = re.split(r"\b(?=how many|what is|calculate|find)\b", target)[-1]
    if re.search(
        r"\b(?:per|each|one|a|single) (?:thread block|block|thread)\b|\b(?:remaining|remain|unused|free|left)\b|每个?线程|剩余|空闲",
        resource_request,
    ):
        return None
    if re.search(
        r"how many registers|number of registers (?:occupied|used)|占用.*寄存器|寄存器总数",
        target,
    ):
        if not registers or re.search(r"by (?:a|one) block|每个?线程块", target):
            return None
        value, unit = registers * blocks, "count"
        reason = f"{n} × {p['registers_per_thread']} × {blocks} = {value} 个寄存器。"
    elif re.search(
        r"how many bytes of shared memory|total shared memory (?:size|usage)|共享内存总|共享内存用量",
        target,
    ):
        if not shared or re.search(
            r"shared memory[^.,?]{0,40} per block|每个?线程块.*共享内存", target
        ):
            return None
        value, unit = shared * blocks, "bytes"
        reason = f"({n} × {p['shared_per_thread'] or 0} + {p['shared_extra_per_block'] or 0}) × {blocks} = {value} B。"
    elif re.search(
        r"(?:what is (?:the )?(?:(?:maximum|highest|theoretical) )?occupancy|占用率(?:是|为|最|多少))",
        target,
    ):
        if p["max_warps"] and p["warp_size"] and "ratio of active threads" not in s:
            active = ((n + p["warp_size"] - 1) // p["warp_size"]) * blocks
            denominator = p["max_warps"]
        elif p["max_threads"]:
            active = n * blocks
            denominator = p["max_threads"]
        else:
            return None
        value, unit = Fraction(active, denominator), "fraction"
        reason = f"occupancy = {active}/{denominator} = {float(value):.2%}。"
    elif re.search(
        r"how many (?:thread )?blocks (?:can|may) (?:reside|be resident)|最多能驻留多少个?线程块",
        target,
    ):
        value, unit, reason = blocks, "count", ""
    else:
        return None
    fields["result"] = str(value)
    return answer(
        _match(opts, value, unit, bool(re.search(r"closest|最接近", target))),
        fields,
        base + reason,
    )
