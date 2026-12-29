"""Conservative SIMT calculators. No execution of code from questions or options."""

from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction


def _require(condition):
    if not condition:
        raise ValueError("ambiguous or unsupported SIMT inputs")


def _ceil(n, d):
    return (n + d - 1) // d


def _width(w):
    _require(type(w) is int and 1 <= w <= 128)


def divergent_warps(mask, width=32):
    """Count warps with both branch outcomes. Unlaunched lanes never vote."""
    _width(width)
    _require(0 < len(mask) <= 4096)
    return sum(len(set(mask[i : i + width])) > 1 for i in range(0, len(mask), width))


def grid_divergence(x, y, bx, by, width=32):
    """One rectangular bounds check, x-fastest indexing, ceil-divided launch."""
    _width(width)
    _require(all(type(v) is int and v > 0 for v in (x, y, bx, by)) and bx * by <= 1024)
    full_x, rx = divmod(x, bx)
    full_y, ry = divmod(y, by)
    total = 0
    # Only three boundary block shapes can contribute, irrespective of grid size.
    for nx, ny, copies in ((rx, by, full_y), (bx, ry, full_x), (rx, ry, 1)):
        if nx and ny and copies:
            good = [i % bx < nx and i // bx < ny for i in range(bx * by)]
            total += copies * divergent_warps(good, width)
    return total


def path_utilization(paths, width=32):
    """(active lanes, issued instructions) pairs for one or more warp paths."""
    _width(width)
    work = slots = 0
    for active, count in paths:
        _require(0 <= active <= width and count >= 0)
        if active:
            work += active * count
            slots += width * count
    _require(slots)
    return Fraction(work, slots)


def nested_utilization(active, width, common, outer, inner, mode):
    """Contiguous active prefix. Nested predication with independent data values.

    Max: all full warps take the long path, partial warp does common work.
    Min: a single lane in each warp forces the issue of both extra paths.
    DWF: same one-lane hypothesis, with ideal compaction of matching PCs.
    """
    _width(width)
    _require(active > 0 and common > 0 and outer > 0 and inner > 0)
    full, tail = divmod(active, width)
    issued = _ceil(active, width)
    extra = outer + inner
    if mode == "maximum":
        return Fraction(
            full * width * (common + extra) + tail * common,
            width * (full * (common + extra) + (common if tail else 0)),
        )
    _require(mode in ("minimum", "dwf_one_deep"))
    deep_warps = _ceil(issued, width) if mode == "dwf_one_deep" else issued
    return Fraction(
        active * common + issued * extra, width * (issued * common + deep_warps * extra)
    )


_MATH = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_CMP = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}


def _number(s):
    """Read only small integer/decimal arithmetic, with exact fractional answers."""
    s = re.sub(r"^\([A-E]\)\s*", "", s.strip())
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s).replace("×", "*").replace("÷", "/")
    scale = 100 if s.endswith("%") else 1
    s = s.removesuffix("%").strip()
    _require(len(s) <= 160 and re.fullmatch(r"[\d+\-*/(). ]+", s))
    root = ast.parse(s, mode="eval").body

    def read(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return Fraction(str(node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in _MATH:
            return _MATH[type(node.op)](read(node.left), read(node.right))
        raise ValueError("unsupported numeric option")

    return read(root) / scale


def _result(answer, fields, reason):
    _require(answer)
    return dict(answer=answer, topic="simt", fields=fields, reason=reason)


def _numeric(opts, value, **fields):
    matches = []
    for k, option in opts.items():
        if re.fullmatch(
            r"(?:either|neither) \([A-E]\) (?:or|nor) \([A-E]\)", option, re.I
        ):
            continue
        if _number(option) == value:
            matches.append(k)
    _require(len(matches) == 1)
    fields["value"] = str(value)
    return _result(matches[0], fields, f"{fields['operation']} = {value}")


def _lanes(expr, count, variables=("lane", "threadIdx.x"), env=None):
    """Only a lane name, optional integer modulus, and one comparison."""
    _require(1 <= count <= 1024)
    expr = expr.strip()
    m = re.fullmatch(r"([\w.]+)\s*(?:%\s*(\d+))?\s*(<=|>=|==|!=|<|>)\s*(\w+)", expr)
    _require(m and m[1] in variables)
    rhs = int(m[4]) if m[4].isdigit() else (env or {})[m[4]]
    mod = int(m[2]) if m[2] else count
    _require(mod > 0)
    return {i for i in range(count) if _CMP[m[3]](i % mod, rhs)}


def _simt_pc(stem, opts, width):
    """Structured if/else with PC comments, no arbitrary statements or expressions."""
    _width(width)
    code = re.search(r"__global__[^{]+\{(.*?)\n\s*\}\s*(?=\n[^\s}])", stem, re.S)
    _require(code)
    env = dict(
        (k, int(v)) for k, v in re.findall(r"\bint\s+(\w+)\s*=\s*(\d+)\s*;", stem)
    )
    active = set(range(width))
    names = {"threadIdx.x"}
    stack = []
    masks = {}
    joins = set()
    tests = set()
    waiting = False
    pending = 0
    divergences = 0
    for line in code[1].splitlines():
        op, _, comment = line.partition("//")
        op = op.strip()
        pc = re.search(r"\bPC\s*=\s*([A-Za-z]\w*)\b", comment)
        label = pc[1] if pc else ""
        if not op and not pc:
            continue
        if op == "{":
            pending += 1
            continue
        if op == "}":
            pending -= 1
            _require(pending >= 0 and stack)
            parent, other, mixed, in_else = stack[-1]
            active = parent
            if in_else:
                stack.pop()
                waiting |= mixed
            else:
                _require(not label)
                continue
        elif op == "else":
            parent, other, mixed, in_else = stack.pop()
            _require(not in_else)
            stack.append((parent, other, mixed, True))
            active = other
        if label:
            _require(label not in masks)
            masks[label] = "".join("1" if i in active else "0" for i in range(width))
            if waiting:
                joins.add(label)
                waiting = False
        assignment = re.fullmatch(r"int\s+(\w+)\s*=\s*threadIdx\.x\s*;", op)
        condition = re.fullmatch(r"if\s*\(([^()]+)\)", op)
        if assignment:
            names.add(assignment[1])
        elif condition:
            tests.add(label)
            yes = active & _lanes(condition[1], width, names, env)
            no = active - yes
            mixed = bool(yes and no)
            divergences += int(mixed)
            stack.append((active, no, mixed, False))
            active = yes
        elif op not in ("", "else", "}", "__syncthreads();"):
            return None
    _require(not pending and not stack)
    fields = dict(
        width=width, divergence_count=divergences, masks=masks, joins=sorted(joins)
    )
    if re.search(r"how many instructions lead to divergence", stem, re.I):
        return _numeric(opts, divergences, operation="divergent branches", **fields)
    if re.search(r"which instructions are reconvergence PC", stem, re.I):
        _require(
            not waiting
            and joins
            and joins <= set(opts.values())
            and len(opts) == len(set(opts.values()))
        )
        return _result(
            "".join(k for k, v in opts.items() if v in joins),
            fields,
            "Structured branch reconvergence at " + ", ".join(sorted(joins)),
        )
    m = re.search(r"active mask for instruction\s+(\w+)", stem, re.I)
    if m:
        _require(m[1] not in tests)
        mask = masks[m[1]]
        # Refuse bit-order ambiguity if the reversed value is also a choice.
        _require(mask == mask[::-1] or mask[::-1] not in opts.values())
        labels = [k for k, v in opts.items() if v == mask]
        _require(len(labels) == 1)
        return _result(labels[0], fields, "Lane 0 first: " + mask)


def _solve(stem, opts):
    s = " ".join(stem.split())
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)

    def find(p):
        return re.search(p, s, re.I)

    def number(v, op, **fields):
        return _numeric(opts, v, operation=op, width=w, **fields)

    widths = re.findall(
        r"warp(?: size)?(?: in the GPU)? (?:of|is|=|consists of) (\d+)|"
        r"(\d+)[- ](?:thread|lane) warps?|warps? of width (\d+)|"
        r"(\d+) threads per warp|(?:warp\s*大小|线程束大小)(?:为|是|=)\s*(\d+)",
        s,
        re.I,
    )
    widths = {int("".join(x)) for x in widths}
    _require(len(widths) <= 1)
    w = next(iter(widths), 32)
    _width(w)
    if find(r"SIMT stack") and find(r"//\s*PC\s*="):
        update = find(r"warp size [^,]{0,60}(?:increases|changes|decreases) to (\d+)")
        return _simt_pc(stem, opts, int(update[1]) if update else w)
    nested = find(
        r"(\d+)-thread block, the first (\d+) threads each process one work item\. "
        r"count only the (\d+) instructions? common to all participating threads, "
        r"(\d+) instructions? on the outer true path, and (\d+) instructions? on the inner true path"
    )
    if nested:
        n, active, common, outer, inner = map(int, nested.groups())
        _require(0 < active <= n <= 1024 and widths)
        _require(
            not find(r"(\d+) SIMD lanes") or int(find(r"(\d+) SIMD lanes")[1]) == w
        )
        if find("how many warps will be launched"):
            return number(_ceil(n, w), "ceil(block / width)", block=n)
        if find("how many active threads"):
            return number(active, "active threads", block=n, active=active)
        mode = find(r"(maximum|minimum) possible SIMD utilization")
        _require(mode)
        kind = mode[1].lower()
        if find(r"DWF|dynamic warp formation"):
            _require(
                find(r"per warp exactly one valid thread")
                and find("same warp")
                and kind == "maximum"
            )
            kind = "dwf_one_deep"
        result = nested_utilization(active, w, common, outer, inner, kind)
        return number(
            result,
            "SIMD " + kind,
            active=active,
            common=common,
            outer=outer,
            inner=inner,
        )
    m = find(
        r"(\d+) threads executing (\d+) true-path instructions and (\d+) threads executing "
        r"(\d+) false-path instructions with no other overhead"
    )
    if m and find("percentage of active lane slots"):
        a, t, b, f = map(int, m.groups())
        _require(a + b == w)
        return number(
            path_utilization([(a, t), (b, f)], w),
            "busy lanes / issued slots",
            paths=[[a, t], [b, f]],
        )
    m = find(
        r"(\d+)\s*[×x]\s*(\d+) thread block.*only threads with local x < (\d+) and y < (\d+) are valid"
    )
    if m and find("warps contain both true and false"):
        bx, by, x, y = map(int, m.groups())
        _require(x <= bx and y <= by)
        return number(
            grid_divergence(x, y, bx, by, w),
            "mixed boundary warps",
            block=[bx, by],
            valid=[x, y],
        )
    if (
        find(r"how many warps .{0,35}divergence")
        and find(r"threadIdx\.x")
        and find(r"threadIdx\.y")
    ):
        flat = re.sub(r"\s+", "", s)
        _require(len(re.findall(r"\bif\s*\(", stem)) == 1)
        _require(
            "Row=blockIdx.y*blockDim.y+threadIdx.y;" in flat
            and "Col=blockIdx.x*blockDim.x+threadIdx.x;" in flat
        )
        block = find(
            r"(?:block size of|each block is organized as a 2D) (\d+)[×x](\d+)"
        )
        image = find(r"(\d+) pixels in the x.{0,48}(\d+) pixels in the y")
        matrix = find(r"on a (\d+)[×x](\d+) matrix")
        _require(block)
        if image and "if((Row<m)&&(Col<n))" in flat:
            x, y = map(int, image.groups())
        elif (
            matrix and matrix[1] == matrix[2] and "if((Row<Width)&&(Col<Width))" in flat
        ):
            x, y = map(int, matrix.groups())
        else:
            return None
        bx, by = map(int, block.groups())
        return number(
            grid_divergence(x, y, bx, by, w),
            "mixed grid warps",
            block=[bx, by],
            image=[x, y],
        )
    m = find(
        r"vector length is (\d+).*each thread calculates one output element.*block size is (\d+) threads"
    )
    if m and find(r"how many (?:warps|wraps).*divergence due to the boundary check"):
        n, b = map(int, m.groups())
        return number(
            grid_divergence(n, 1, b, 1, w), "mixed boundary warps", elements=n, block=b
        )
    m = find(
        r"each thread block contains (\d+) threads, and a grid consists of (\d+).*thread blocks"
    )
    if m and find(r"how many warps are formed in total"):
        size, blocks = map(int, m.groups())
        return number(
            blocks * _ceil(size, w),
            "blocks × ceil(block / width)",
            block=size,
            blocks=blocks,
        )
    m = find(r"(\d+)-thread (?:thread )?block")
    if m and find(r"which predicate.*no path divergence"):
        n = int(m[1])
        hits = []
        for label, expr in opts.items():
            local = bool(re.match(r"\s*lane\b", expr))
            lanes = _lanes(expr, w if local else n)
            if not divergent_warps(
                [(i % w if local else i) in lanes for i in range(n)], w
            ):
                hits.append(label)
        _require(len(hits) == 1)
        return _result(
            hits[0], dict(width=w, block=n), "Uniform predicate inside every warp"
        )
    m = find(
        r"only threads with (lane [^,]+) enter the outer branch, among which only threads with (lane [^,]+?) write back"
    )
    if m and find("complete warp") and find("actual number of threads that write back"):
        selected = _lanes(m[1], w) & _lanes(m[2], w)
        return number(
            len(selected), "active predicate intersection", lanes=sorted(selected)
        )
    m = find(r"(\d+)-thread slices.*active lanes are ([\d ,and]+)\.")
    if (
        m
        and find("one non-empty slice per clock cycle")
        and find("how many clock cycles")
    ):
        size = int(m[1])
        lanes = list(map(int, re.findall(r"\d+", m[2])))
        _require(w % size == 0 and lanes and max(lanes) < w)
        return number(
            len({x // size for x in lanes}), "nonempty slices", lanes=lanes, slice=size
        )
    m = find(r"(?:have|containing) ([\d ,and]+) active threads")
    if (
        m
        and widths
        and find(r"arbitrary (?:reordering|reorganization)")
        and find(r"same (?:PC|execution path)")
        and find("minimum number")
    ):
        active = list(map(int, re.findall(r"\d+", m[1])))
        _require(
            active
            and max(active) <= w
            and find(r"minimum number of (?:new warps|instructions)")
        )
        return number(_ceil(sum(active), w), "compact same-PC lanes", active=active)
    m = find(
        r"A mask as ([01]+).*B masks can exactly fill all empty positions without overlap"
    )
    if m:
        wanted = m[1].translate(str.maketrans("01", "10"))
        hit = [k for k, v in opts.items() if v == wanted]
        _require(len(hit) == 1)
        return _result(
            hit[0],
            dict(mask=m[1], complement=wanted),
            "Complement active mask " + wanted,
        )
    m = find(
        r"(?:每个线程块(?:有|包含)|每块)(\d+)个?线程[，, ]*(?:网格中)?共(?:有)?(\d+)个线程块"
    )
    if m and find(r"(?:共有|一共有|总共|总计).*多少个?\s*(?:warp|线程束)"):
        block, blocks = map(int, m.groups())
        return number(
            blocks * _ceil(block, w),
            "blocks × ceil(block / width)",
            block=block,
            blocks=blocks,
        )
    return None


def solve(q: str) -> dict | None:
    if not isinstance(q, str) or len(q) > 16000:
        return None
    try:
        parts = re.split(r"(?m)^[ \t]*([A-E])[.、)．][ \t]*", q)
        labels = parts[1::2]
        _require(2 <= len(labels) <= 5 and len(labels) == len(set(labels)))
        opts = {k: v.strip() for k, v in zip(labels, parts[2::2])}
        ans = _solve(parts[0].strip(), opts)
        if ans:
            ans["answer"] = "".join(sorted(ans["answer"]))
            if re.match(r"^\[Select one\.\]", q, re.I):
                _require(len(ans["answer"]) == 1)
        return ans
    except (
        ValueError,
        ArithmeticError,
        KeyError,
        IndexError,
        SyntaxError,
        RecursionError,
    ):
        return None
