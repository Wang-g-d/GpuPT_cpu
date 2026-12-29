"""Exact tile and multi-output calculations for conventional CUDA layouts."""

from fractions import Fraction
import re

from .course_checks import norm, polynomial
from .mapping import mixed_warps
from .simt import _number


def max_mixed_loads(side, tile, warp=32):
    """Largest number of mixed warps on a standard square A or B tile load.

    One thread loads one element, x runs along columns. The row and column
    extents each take at most two values, even for very large matrices.
    """
    if side < 1 or not 1 <= tile <= 32 or not 1 <= warp <= 64:
        raise ValueError("invalid tile geometry")
    extents = {min(side, tile), side % tile or tile}
    return max(mixed_warps(tile, tile, x, y, warp) for x in extents for y in extents)


def _pick(options, parse, expected, operation, reason, **fields):
    values = {key: parse(s) for key, s in options.items()}
    if any(value is None for value in values.values()):
        return None
    matches = [key for key, value in values.items() if value == expected]
    if len(matches) == 1:
        return dict(
            answer=matches[0], topic="tiles",
            fields=dict(operation=operation, **fields), reason=reason,
        )


def _numeric(options, value, suffix, operation, reason, **fields):
    def parse(s):
        if "%" in s and operation != "input_fraction":
            return None
        return _number(re.sub(rf"\s*(?:{suffix})\s*$", "", s))

    return _pick(options, parse, value, operation, reason, value=str(value), **fields)


def _index(expr):
    """Compare integer indices algebraically, without evaluating CUDA code."""
    if len(expr) > 200 or re.search(r"\d\s+\d", expr):
        return None
    expr = re.sub(r"\s+", "", expr)
    if not re.fullmatch(r"(?:blockidx\.x|blockdim\.x|threadidx\.x|i|[0-9*()+-])+", expr):
        return None
    if re.search(r"\+\+|--|\*\*|(?<!\d)0\d", expr):
        return None
    for name, token in (("blockidx.x", "b"), ("blockdim.x", "d"), ("threadidx.x", "t")):
        expr = expr.replace(name, token)
    return polynomial(expr, {token: {token: 1} for token in "bdti"})


def _segments(s, options):
    words = {"two": 2, "three": 3, "four": 4}
    match = re.findall(
        r"each block processes (two|three|four|\d{1,3}) consecutive segments,? "
        r"each of length blockdim\.x,? with the same intra-segment offset", s,
    )
    if len(match) != 1:
        return None
    count = words.get(match[0]) or int(match[0])
    if count < 2:
        return None
    counts = re.findall(r"\b(two|three|four|\d+) output elements", s)
    if any((words.get(x) or int(x)) != count for x in counts):
        return None
    first = {"bd": count, "t": 1}
    if "first element" in s and "initializ" in s and "coalesced" in s:
        def initial(option):
            m = re.fullmatch(r"(?:int )?i\s*=\s*([^;]+);?", option)
            return _index(m[1]) if m else None

        return _pick(
            options, initial, first, "first_index",
            f"i = {count} × blockIdx.x × blockDim.x + threadIdx.x", segments=count,
        )

    m = re.search(r"first term i\s*=\s*([^;]+?)[.;] how to handle", s)
    if not m or _index(m[1]) != first or "c=a+b" not in s.replace(" ", ""):
        return None
    term = re.search(r"how to handle the (second|third|fourth) term\?", s)
    if not term:
        return None
    offset = {"second": 1, "third": 2, "fourth": 3}[term[1]]
    if offset >= count:
        return None

    def guarded(option):
        # The bound check and all three subscripts must use the SAME index.
        m = re.fullmatch(
            r"if\(([^<>]+)<n\)c\[([^]]+)\]=a\[([^]]+)\]\+b\[([^]]+)\];?",
            re.sub(r"\s+", "", option) if not re.search(r"\d\s+\d", option) else "",
        )
        if not m:
            return None
        indices = [_index(expr) for expr in m.groups()]
        return indices if None not in indices else None

    return _pick(
        options, guarded, [{"i": 1, "d": offset}] * 4, "guarded_index",
        f"j = i + {offset} × blockDim.x, if (j < n) C[j] = A[j] + B[j]",
        segments=count, offset=offset,
    )


def _requests(s, options):
    # Keep the symbolic grammar intentionally small. T divides N exactly.
    required = (
        "each element", "requested from global memory", "t divides n",
        "once per block per round", "excluding cache",
    )
    if not all(phrase in s for phrase in required):
        return None
    if not (re.search(r"\bn\s*x\s*n\b", s) and re.search(r"\bt\s*x\s*t\b", s)):
        return None

    def monomial(option):
        expr = re.sub(r"\s*times?$", "", option).replace(" ", "")
        m = re.fullmatch(r"(?:(\d{1,4})\*?)?n(?:([*/])t)?", expr)
        return (int(m[1] or 1), m[2]) if m else None

    return _pick(
        options, monomial, (1, "/"), "loads_per_element",
        "Each A element is reused across N/T output block columns, "
        "each B element across N/T block rows. Each block loads it once.",
    )


def _working_set(s, options):
    # x columns, y rows. Each block stages A[y,k] and B[k,x*outputs].
    block = re.findall(r"(\d{1,4})\s*x\s*(\d{1,4}) (?:thread )?block\b", s)
    depth = re.findall(r"\b(?:k tile width|tile_k|bk) (?:is |[=:] ?)?(\d{1,4})\b", s)
    outputs = re.findall(r"each thread computes (\d{1,3}) outputs? along x\b", s)
    if not (len(block) == len(depth) == len(outputs) == 1):
        return None
    x, y = map(int, block[0])
    k, u = int(depth[0]), int(outputs[0])
    if min(x, y, k, u) < 1 or x * y > 1024:
        return None
    if not (
        re.search(r"(?:loads|stores|stages) (?:the )?a and b tiles once", s)
        and "per block" in s and "shared memory" in s
    ):
        return None
    types = set(re.findall(r"\b(float|double|half|fp16|fp32|fp64)\b", s))
    if len(types) != 1 or not re.search(r"how many bytes (?:of |in )?shared memory", s):
        return None
    size = {"float": 4, "double": 8, "half": 2, "fp16": 2, "fp32": 4, "fp64": 8}[types.pop()]
    return _numeric(
        options, (y + x * u) * k * size, "bytes?|b", "shared_bytes",
        f"A[{y},{k}] + B[{k},{x * u}], {size} bytes per element",
        block=(x, y), k=k, outputs=u, element_bytes=size,
    )


def _matrix(s, options):
    if re.search(
        r"\b(?:non-tiled|untiled|transpos\w*|column.major|padded|padding|"
        r"strided|double.buffer\w*|sparse|rectangular|vectorized|misaligned|"
        r"extra|additional|overhead|prefetch\w*|split.k|pitch\w*)\b", s,
    ):
        return None
    if "requested from global memory" in s:
        return _requests(s, options)
    if "outputs along x" in s or "output along x" in s:
        return _working_set(s, options)
    if re.search(r"\b(?:coarsen\w*|(?:per|each) thread(?! block\b)|cache\w*|blockdim)\b", s):
        return None
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    dims = re.findall(r"\b(\d+)\s*x\s*(\d+)\b", s)
    tiles = re.findall(
        r"\b(\d+)\s*x\s*(\d+) tiles?\b|\btile size (?:is |[=:] ?)?(\d+)\s*x\s*(\d+)\b", s,
    )
    if len(tiles) != 1:
        return None
    x, y = (int(t) for t in tiles[0] if t)
    if x != y or not 1 <= x <= 32:
        return None
    if len(dims) == 1 and re.search(r"input matrices a and b\b", s):
        # Remaining traffic and saved traffic are complementary. Only accept
        # the former when the question or options explicitly ask for it.
        relative = r"of (?:the )?original usage"
        if not (
            re.search(r"(?:memory bandwidth usage|global (?:memory )?reads)", s)
            and (all(re.search(relative + "$", v) for v in options.values())
                 or "fraction of the original" in s)
            and not re.search(r"sav(?:e|ed|ing)|decrease by|output|boundary|partial", s)
        ):
            return None
        return _numeric(
            options, Fraction(1, x), relative, "input_fraction",
            f"Full tiles, one load per input element. 2×{x}² / (2×{x}³) = 1/{x}.",
            tile=x,
        )
    if len(dims) == 1 and "dram burst" in s:
        burst = re.findall(r"dram burst size of (\d+) bytes", s)
        types = re.findall(r"\b(single|double|half)-precision\b", s)
        if not (
            len(burst) == len(types) == 1
            and re.search(r"loading one [ab][ -]matrix tile", s)
            and "how many dram bursts" in s and "each row is burst-aligned" in s
            and not re.search(r"boundary|partial|offset", s)
        ):
            return None
        size = {"single": 4, "double": 8, "half": 2}[types[0]]
        b = int(burst[0])
        if b < 1:
            return None
        return _numeric(
            options, x * ((x * size + b - 1) // b), "(?:dram )?bursts?", "row_bursts",
            f"Ideal full-tile reads, {x} rows × ceil({x} × {size} / {b}) bursts.",
            tile=x, element_bytes=size, burst_bytes=b,
        )
    matrix = re.search(r"square matrices of (?:size )?(\d+)\s*x\s*(\d+)\b", s)
    if not (
        len(dims) == 2 and matrix and matrix[1] == matrix[2]
        and "boundary conditions" in s and "divergence" in s
        and re.search(r"(?:maximal|maximum) number of warps", s)
        and "each thread block" in s and re.search(r"loading [ab] tiles\b", s)
    ):
        return None
    if re.search(r"warp size|threads per warp|lanes|last (?:thread )?block|first block", s):
        return None
    side = int(matrix[1])
    return _numeric(
        options, max_mixed_loads(side, x), "warps?", "max_mixed_loads",
        f"Standard row-major {x}×{x} block, 32 lanes. Test valid rows and columns "
        f"for full and boundary tiles (remainder {side % x}). Count mixed warps only.",
        tile=x, side=side, warp=32,
    )


def solve(text):
    if not isinstance(text, str) or len(text) > 12000:
        return None
    parts = re.split(r"(?m)^([A-E])\.\s*", text)
    labels = "".join(parts[1::2])
    if len(labels) < 2 or labels != "ABCDE"[:len(labels)]:
        return None
    s = norm(parts[0]).removeprefix("[select one.] ")
    if re.search(
        r"\[select|select all|multiple answers|\b(?:incorrect|except|false|not|"
        r"never|figure|diagram|picture|unlike|instead)\b|\d{13}|-\d", s,
    ):
        return None
    options = {k: norm(v) for k, v in zip(labels, parts[2::2])}
    try:
        if "vector addition" in s:
            return _segments(s, options)
        if re.search(r"\btiled (?:\w+-precision )?matrix(?:-matrix)? multiplication\b", s) or (
            "matrix multiplication" in s and "tiles of size" in s
        ):
            return _matrix(s, options)
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError, OverflowError):
        return None
