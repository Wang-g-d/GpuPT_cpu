"""Strict single-choice calculations for explicit GPU exercise assumptions."""
from fractions import Fraction
import re

from .mapping import mixed_warps, tile_input
from .protocol import TAGS


def _numeric(options, target, unit, topic, reason, **fields):
    # Compare exact rational values. Explicit "approximately" permits rounding
    # to the printed precision but never permits picking an arbitrary nearest value.
    target = Fraction(target)
    winners = []
    for key, text in options.items():
        match = re.fullmatch(
            rf"(?:(?P<approx>(?i:approximately|about|≈)) *)?"
            rf"(?P<n>[0-9]{{1,15}}(?:\.[0-9]{{1,10}})?) *(?:{unit})?[.]?", text
        )
        if not match:
            return
        value = Fraction(match["n"])
        if match["approx"]:
            if unit != "GB/s":
                return
            quantum = Fraction(1, 10 ** len(match["n"].partition(".")[2]))
            if abs(target - value) == quantum / 2:
                return  # Tie-breaking convention unspecified.
            correct = abs(target - value) < quantum / 2
        else:
            correct = value == target
        if correct:
            winners.append(key)
    if len(winners) == 1:
        fields["value"] = str(target)
        return dict(answer=winners[0], topic=topic, fields=fields, reason=reason)


def _convolution(s, options):
    # The course's 2-D kernel launches the input tile and guards the
    # upper-left output square. Other designs require an explicit predicate.
    m = re.fullmatch(
        r"(?:in|for) (?:a )?tiled 2[- ]?d convolution with (?:a )?"
        r"(\d{1,3}) *x *(\d{1,3}) output tiles? and (?:a )?"
        r"(\d{1,3}) *x *(\d{1,3}) mask, how many warps (?:in|per) "
        r"(?:each )?(?:thread )?block (?:will )?(?:have|exhibit) "
        r"(?:control )?divergence(?: at the output guard)?[?.]", s, re.I,
    )
    if not m:
        return
    width, height, kw, kh = map(int, m.groups())
    if width != height or kw != kh or width < 1 or kw % 2 != 1:
        return
    bx, by = tile_input((width, height), (kw, kh))
    if bx * by > 1024:
        return
    n = mixed_warps(bx, by, width, height)
    return _numeric(
        options, n, "warps?", "tile_guard",
        f"Course input-tile layout, unit stride. A {bx}×{by} block tests "
        f"tx < {width} and ty < {height}. Group x-fastest threads by 32 "
        f"and count only warps with both outcomes. {n} mixed warps. "
        "This excludes image-boundary checks.",
        block_width=bx, output_width=width, mask_width=kw, warp=32,
    )


def _reduction(s, options):
    # The names "simple" and "improved" do not specify a lane predicate.
    # Accept only the two explicit power-of-two trees described below.
    m = re.fullmatch(
        r"(?:a |for (?:the |a )?)?(?:(?:simple|improved) )?reduction kernel"
        r"(?:, if the| has| with) block size *(?:is |[=:] *)?(\d{1,4}) "
        r"and (?:the )?warp size *(?:is |[=:] *)?(\d{1,3})\. "
        r"(?:at|in) iteration k \(one[- ]based\), "
        r"(?:a )?thread (?P<tid>tid|t) (?:is active|participates) (?:iff|exactly when) "
        r"(?P=tid) *(?:(% *\( *1 *<< *k *\) *== *0)|< *\( *blockdim\.x *>> *k *\))\. "
        r"how many warps(?: in a block)? (?:will have (?:control )?divergence|diverge) "
        r"(?:during|in) (?:the (\d{1,2})(?:st|nd|rd|th) iteration|iteration (\d{1,2}))[?.]",
        s, re.I,
    )
    if not m:
        return
    block, warp, k = int(m[1]), int(m[2]), int(m[5] or m[6])
    if not (1 <= block <= 1024 and block & (block - 1) == 0 and
            1 <= warp <= 128 and 1 <= k < block.bit_length()):
        return
    if m[4]:
        active = [tid % (1 << k) == 0 for tid in range(block)]
        predicate = f"tid % {1 << k} == 0"
    else:
        active = [tid < (block >> k) for tid in range(block)]
        predicate = f"tid < {block >> k}"
    chunks = (active[i:i+warp] for i in range(0, block, warp))
    mixed = sum(0 < sum(chunk) < len(chunk) for chunk in chunks)
    return _numeric(
        options, mixed, "warps?", "reduction",
        f"Iteration {k} uses {predicate}. {mixed} groups of {warp} contain "
        "both active and inactive threads.",
        block=block, warp=warp, iteration=k, predicate=predicate,
    )


def _mpi(s, options):
    m = re.fullmatch(
        r"(?i:if (?:the mpi call )?)MPI_Send\( *[a-zA-Z_]\w* *, *(\d{1,10}) *, *"
        r"MPI_(?:FLOAT|DOUBLE|INT|BYTE|CHAR|SHORT|LONG|UNSIGNED|INT(?:8|16|32|64)_T) *, *"
        r"\d{1,10} *, *\d{1,10} *, *[a-zA-Z_]\w* *\) "
        r"(?i:(?:resulted in a data transfer of|transferred|sent) "
        r"([1-9]\d{0,14}|[1-9]\d{0,2}(?:,\d{3}){1,4}) (?:payload )?bytes, "
        r"what is the size of each (?:data )?element(?: being sent)?\?)", s,
    )
    if not m:
        return
    count, payload = int(m[1]), int(m[2].replace(",", ""))
    if not count or payload % count:
        return
    size = payload // count
    return _numeric(
        options, size, "bytes?|B", "mpi_payload",
        f"MPI_Send count = {count}. Payload per element = {payload}/{count} = {size} bytes.",
        count=count, payload_bytes=payload,
    )


def _dram(s, options):
    # A physical DRAM burst differs from both useful bytes and the number
    # of burst sections touched by a warp. Ignore code only for this question.
    question = re.search(
        r"\bhow many bytes (?:are|will be) (?:accessed|transferred) (?:in |for )?"
        r"(?:every|each|per) (?:physical )?dram (?:access|burst)\?$", s, re.I,
    )
    if question:
        prefix = s[:question.start()]
        sizes = re.findall(
            r"(?i:\bdr(?:am|ma) burst size) *(?:=|of|is|:) *(\d{1,6}) *(?:B|bytes)\b"
            r"(?!\s*(?:[+*/-]|or\b|per\b))", prefix,
        )
        if (len(sizes) != 1 or not int(sizes[0]) or
                len(re.findall(r"(?i)\bburst\b", prefix)) != 1 or
                re.search(r"(?i)\b(?:useful|effective|payload|partial|compress\w*|"
                          r"sector\w*|override|only|variable|altered|change\w*)\b|\?", prefix)):
            return
        burst = int(sizes[0])
        return _numeric(
            options, burst, "bytes?|B", "dram_access",
            f"Course full-burst DRAM model. A physical access transfers the "
            f"entire {burst}-byte section, including unused bytes.",
            burst_bytes=burst,
        )
    m = re.fullmatch(
        r"(?i:for (?:the |a )?tiled (single|double)-precision matrix multiplication kernel *, "
        r"assume that each thread block is (\d{1,3}) *x *(\d{1,3}) and the system has a "
        r"dram burst size of (\d{1,5}) bytes\. how many dram bursts will be delivered "
        r"to the processor as a result of loading one complete (\d{1,3}) *x *(\d{1,3}) "
        r"[ab]-matrix tile by a thread block \(one k step\)\? "
        r"(?:keep in mind that each (single|double) precision floating point number is "
        r"(four|eight|4|8) bytes\. )?counting by fully loaded tiles, (\d{1,3}) consecutive "
        r"(floats|doubles) per row, row-aligned to (\d{1,6})) (?:bytes|B), "
        r"excluding cache reuse\.", s,
    )
    if not m:
        return
    size = {"single": 4, "double": 8}[m[1].lower()]
    n, burst, align = int(m[2]), int(m[4]), int(m[11])
    if (not 1 <= n <= 32 or not burst or not align or align % burst or
            any(int(m[i]) != n for i in (3, 5, 6, 9)) or
            m[10].lower() != ("floats" if size == 4 else "doubles") or
            m[7] and (m[7].lower() != m[1].lower() or
                      m[8].lower() not in (str(size), "four" if size == 4 else "eight"))):
        return
    count = n * ((n * size + burst - 1) // burst)
    return _numeric(
        options, count, "(?:DRAM )?bursts?", "aligned_tile",
        f"{n} aligned rows × ceil({n} × {size} / {burst}) = {count} bursts.",
        tile=n, element_bytes=size, burst_bytes=burst,
    )


def _effective(s, options):
    # Preserve byte vs bit units and the time scale. Require a complete
    # statement of which matrices are read/written and how often.
    shape = re.findall(r"\b(\d{1,8}) *[xX] *(\d{1,8})\b", s)
    duration = re.findall(r"\b(\d{1,8}(?:\.\d{1,12})?) *(ns|us|µs|μs|ms|s)\b", s)
    if len(shape) != 1 or len(duration) != 1:
        return
    n, k = map(int, shape[0])
    t, unit = duration[0]
    if not n or n != k or not Fraction(t):
        return
    traffic = re.search(
        r"(?i:(?:compute by )?reading each of the two fp(16|32|64) input matrices "
        r"once and writing one fp(16|32|64) output matrix of the same shape once, "
        r"where) GB *= *(?:10\^9|10⁹|1000000000) B\.?$", s,
    )
    if not traffic:
        return
    prompt = s[:traffic.start()]
    if not (re.search(r"(?i)effective bandwidth", prompt) and
            re.search(r"(?i)matrix multiplication", prompt) and
            re.search(r"\bGB/s\? $", prompt) and prompt.count("?") == 1 and
            re.fullmatch(r"[-a-zA-Z0-9 /.,'’?µμ]+", prompt) and
            not re.search(r"(?i)\b(?:batched|batches|batch|average|set of|runs|repetitions)\b", prompt) and
            len(re.findall(r"[0-9]+(?:\.[0-9]+)?", prompt)) == 3):
        return
    size = n * n * (2 * int(traffic[1]) + int(traffic[2])) // 8
    ns = Fraction(t) * {"ns": 1, "us": 1000, "µs": 1000, "μs": 1000,
                        "ms": 10**6, "s": 10**9}[unit]
    result = size / ns
    return _numeric(
        options, result, "GB/s", "effective_bandwidth",
        f"Two inputs read once and one output written once. "
        f"{size} bytes / {ns} ns = {float(result):.8g} decimal GB/s.",
        traffic_bytes=size, nanoseconds=str(ns),
    )


def _peak(s, options):
    m = re.search(
        r"\b(\d{1,7}(?:\.\d{1,6})?) (MHz|GHz) memory clock and (?:an? )?"
        r"(\d{1,6})[ -]bit(?:-wide)? memory interface\. "
        r"(?i:what is the peak theoretical memory bandwidth(?: of [\w '’.-]+)?\? "
        r"expressed in decimal) GB/s at double data rate\.$", s,
    )
    if not m or re.search(r"(?i)hz|clock|channels?|interface|effective|[?]", s[:m.start()]):
        return
    mhz = Fraction(m[1]) * (1000 if m[2] == "GHz" else 1)
    bits = int(m[3])
    if not mhz or not bits or bits % 8:
        return
    value = 2 * mhz * bits / 8000
    return _numeric(
        options, value, "GB/s", "peak_bandwidth",
        f"DDR transfers twice per clock. {mhz} MHz × 2 × {bits}/8 ÷ 1000 "
        f"= {float(value):.8g} decimal GB/s.",
        clock_mhz=str(mhz), bus_bits=bits,
    )


def _roofline(s, options):
    m = re.fullmatch(
        r"(?i:a kernel performs (\d{1,9}) floating-point operations and (\d{1,9}) "
        r"(8|16|32|64)-bit word (?:float )?memory accesses per thread\. "
        r"for (?:a )?device properties of peak flops: )(\d{1,6}(?:\.\d{1,5})?) *"
        r"([GT])FLOPS, (?i:peak memory bandwidth:) (\d{1,6}(?:\.\d{1,5})?) *GB/s, "
        r"(?i:indicate this kernel is)[.:]?", s,
    )
    if not m:
        return
    ops, transfers, bits = map(int, m.groups()[:3])
    peak = Fraction(m[4]) * (1000 if m[5] == "T" else 1)
    gb = Fraction(m[6])
    if not all((ops, transfers, peak, gb)):
        return
    intensity = Fraction(ops, transfers * bits // 8)
    balance = peak / gb
    if intensity == balance:
        return
    expected = "compute" if intensity > balance else "memory"
    replies = {}
    for key, text in options.items():
        opt = re.fullmatch(r"(compute|memory|no)[- ]bound", text, re.I)
        if not opt:
            return
        replies[key] = opt[1].lower()
    if set(replies.values()) >= {"memory", "compute"} and list(replies.values()).count(expected) == 1:
        key = next(k for k, v in replies.items() if v == expected)
        return dict(answer=key, topic="roofline",
                    fields=dict(flops_per_byte=str(intensity), balance=str(balance)),
                    reason=f"Ideal roofline. {intensity} FLOP/byte vs device balance "
                           f"{balance} FLOP/byte, so {expected}-bound.")


def solve(text):
    if not isinstance(text, str) or len(text) > 12000 or not text.startswith(TAGS["single"]):
        return
    body = text.removeprefix(TAGS["single"])
    stem, *items = re.split(r"(?m)^([A-E])\. *", body)
    if "".join(items[::2]) not in ("ABC", "ABCD", "ABCDE"):
        return
    options = {k: v.strip() for k, v in zip(items[::2], items[1::2])}
    s = " ".join(stem.replace("×", "x").split())
    if re.search(
        r"\b(?:not|except|never|incorrect|false|excluding all|instead|wrong|"
        r"figure|diagram|suppose otherwise|no|without|repeat\w*|multiple|"
        r"twice|half|additional|overhead|minus|subtract|ignore|offset)\b"
        r"|\d{16,}|-\d|\d[+*/]\d", s, re.I,
    ):
        return
    lower = s.lower()
    for term, fn in (
        ("convolution", _convolution), ("reduction", _reduction), ("mpi_send", _mpi),
        ("burst", _dram), ("effective bandwidth", _effective),
        ("memory clock", _peak), ("peak flops", _roofline),
    ):
        if term in lower:
            return fn(s, options)
