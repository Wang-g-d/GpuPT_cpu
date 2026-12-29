"""Conservative text-to-formula rules for GPU launch geometry and shared memory.

No question IDs, answer keys, code evaluation or external libraries.  Lengths
in bank calculations are 32-bit words; dimensions below are x first.
"""

from collections import defaultdict
from fractions import Fraction
from math import prod, isqrt
import ast
import re

from .simt import _number as read_arithmetic


def _ceil(n, b):
    return (n + b - 1) // b


def launch(width, height, bx, by):
    """One thread per element, minimum rectangular grid."""
    if min(width, height, bx, by) < 1:
        raise ValueError("positive extents required")
    gx, gy = _ceil(width, bx), _ceil(height, by)
    nx, ny = width - (gx - 1) * bx, height - (gy - 1) * by
    return dict(
        grid_x=gx,
        grid_y=gy,
        block_x=bx,
        block_y=by,
        blocks=gx * gy,
        valid_last=nx * ny,
        invalid_last=bx * by - nx * ny,
        extra=gx * gy * bx * by - width * height,
    )


def mixed_warps(bx, by, nx, ny, warp=32):
    """Divergence of a single rectangular validity test, omitting nonexistent lanes."""
    if (
        min(bx, by, warp) < 1
        or bx * by > 65536
        or not (0 <= nx <= bx and 0 <= ny <= by)
    ):
        raise ValueError("invalid extents")
    return sum(
        len(
            {
                i % bx < nx and i // bx < ny
                for i in range(start, min(start + warp, bx * by))
            }
        )
        == 2
        for start in range(0, bx * by, warp)
    )


def tile_input(output, mask, stride=1, dilation=1):
    """Contiguous input extents for an interior convolution tile, including halo."""
    if (
        not output
        or len(output) != len(mask)
        or min(*output, *mask, stride, dilation) <= 0
    ):
        raise ValueError("invalid convolution geometry")
    return tuple(
        (o - 1) * stride + (k - 1) * dilation + 1 for o, k in zip(output, mask)
    )


def bank_profile(words, banks=32):
    """Returns distinct banks and max distinct words per bank for one scalar read."""
    if not 1 <= banks <= 65536:
        raise ValueError("invalid bank count")
    slots = defaultdict(set)
    for word in words:
        slots[word % banks].add(word)
    return len(slots), max(map(len, slots.values()), default=0)


def lane_stride(expr, names):
    """Return (constant if known, exact per-lane increment). Reject nonlinear accesses."""
    if len(expr) > 180 or not re.fullmatch(r"[\w .+*()-]+", expr):
        raise ValueError("Unsupported index expression")

    def walk(t):
        if isinstance(t, ast.Name):
            if t.id not in names:
                raise ValueError("Unknown index")
            return names[t.id]
        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name):
            name = t.value.id + "." + t.attr
            if name in names:
                return names[name]
        if isinstance(t, ast.Constant) and type(t.value) is int:
            return t.value, 0
        if isinstance(t, ast.BinOp):
            a, da = walk(t.left)
            b, db = walk(t.right)
            if isinstance(t.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(t.op, ast.Add) else -1
                return (
                    None if a is None or b is None else a + sign * b
                ), da + sign * db
            if isinstance(t.op, ast.Mult):
                if (da and db) or (da and b is None) or (db and a is None):
                    raise ValueError("Unknown or nonuniform stride")
                return (None if a is None or b is None else a * b), da * (
                    b or 0
                ) + db * (a or 0)
        raise ValueError("Unsupported expression")

    return walk(ast.parse(expr.strip(), mode="eval").body)


def _lane_options(stem, opts):
    """Only for a stated single row of consecutive x lanes and explicit broadcast convention."""
    s = _normalize(stem)
    if not (
        "coalesced access" in s
        and "broadcast does not count" in s
        and "consecutive elements" in s
        and "warp" in s
        and (
            "same row along the x" in s
            or ("x is continuous" in s and "row index is fixed" in s)
        )
    ):
        return None
    if re.search(
        r"only (?:loads|stores|reads|writes)|non.coalesced|not coalesced|__shared__|__constant__",
        s,
    ):
        return None
    code = stem[stem.find("__global__") : stem.rfind("}") + 1]
    if (
        not code
        or code.count("__global__") != 1
        or re.search(r"\b(if|switch|while|return)\b", code)
    ):
        return None
    env = {
        k: (None, 0)
        for k in ("blockDim.x", "blockDim.y", "blockIdx.x", "blockIdx.y", "threadIdx.y")
    }
    env["threadIdx.x"] = (None, 1)
    for sym in re.findall(r"\bint\s+(\w+)\s*[,)]", code):
        env[sym] = (None, 0)
    for name, expr in re.findall(r"\bint\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", code):
        if len(re.findall(r"\b" + name + r"\s*[-+*/%]?=(?!=)", code)) != 1:
            return None
        if expr.isdigit() and re.search(r"for\s*\(\s*int\s+" + name + r"\b", code):
            env[name] = (None, 0)
        else:
            if re.search(
                r"\b" + name + r"\s*(?:\+\+|--)|(?:\+\+|--)\s*" + name + r"\b", code
            ):
                return None
            env[name] = lane_stride(expr, env)
    arrays = set(re.findall(r"\b(?:float|int|double)\s*\*\s*([A-Za-z_]\w*)\b", code))
    for macro in re.findall(r"\b[A-Z][A-Z0-9_]*\b", code):
        env.setdefault(macro, (None, 0))
    strides = {}
    none = []
    for letter, body in opts.items():
        if body.lower().strip(". ") in ("neither", "none", "none of the above"):
            none.append(letter)
            continue
        m = re.fullmatch(r"([A-Za-z_]\w*)\s*\[([^\[\]]+)\]", body.strip())
        if (
            not m
            or m[1] not in arrays
            or re.sub(r"\s+", "", body) not in re.sub(r"\s+", "", code)
        ):
            return None
        strides[letter] = lane_stride(m[2], env)[1]
    if len(strides) < 2 or len(none) > 1:
        return None
    chosen = "".join(k for k, v in strides.items() if abs(v) == 1) or "".join(none)
    if chosen:
        return dict(
            answer=chosen,
            topic="lane_mapping",
            fields=dict(strides=strides),
            reason=f"Adjacent x lanes have element offsets {strides}. Use unit stride and exclude broadcasts.",
        )


def _num(text):
    # Accept only simple numbers, ratios and products, never executable expressions.
    if re.search(r"\d\s+\d", text):
        return None
    s = re.sub(r"\s+", "", text.lower()).replace("×", "*").rstrip(".。")
    if len(s) > 100:
        return None
    if "=" in s:
        lhs, sep, rhs = s.partition("=")
        if "=" in rhs or not re.fullmatch(r"[\d+*/().-]+", lhs):
            return None
        s = rhs
    s = re.sub(
        r"(?:-way|路|个|次|bytes?|kib|b|threads?|elements?|blocks?|rounds?|字节|线程)$",
        "",
        s,
    )
    if not re.fullmatch(r"\d+(?:\.\d+)?(?:[*/]\d+(?:\.\d+)?)*", s):
        return None
    parts = re.split(r"([*/])", s)
    val = Fraction(parts[0])
    for op, token in zip(parts[1::2], parts[2::2]):
        val = val * Fraction(token) if op == "*" else val / Fraction(token)
    return val


def _normalize(s):
    return re.sub(r"\s+", " ", s.lower().replace("×", "x").replace("＊", "*")).strip()


def _solve(q):
    chunks = re.split(r"(?m)^[ \t]*([A-E])[.．、)][ \t]*", q)
    opts = {k: v.strip() for k, v in zip(chunks[1::2], chunks[2::2])}
    if (
        len(opts) < 2
        or len(opts) * 2 + 1 != len(chunks)
        or list(opts) != list("ABCDE"[: len(opts)])
    ):
        return None
    s = _normalize(chunks[0])
    if re.search(
        r"\b(?:except|not true|least likely|incorrect|false statement)\b|不正确|错误的是",
        s,
    ):
        return None

    def find(pattern):
        return re.search(pattern, s)

    def result(winners, topic, fields, reason, multi=False):
        if not winners or (
            len(winners) != 1 and (not multi or "[select one.]" in s or "单选" in s)
        ):
            return None
        return dict(answer="".join(winners), topic=topic, fields=fields, reason=reason)

    def number(value, topic, fields, reason, approx=False):
        units = {
            m[1].lower()
            for v in opts.values()
            if (m := re.search(r"\b(kib|mib|b|bytes?)\s*$", v, re.I))
        }
        if len(units) > 1:
            return None
        parsed = {k: _num(v) for k, v in opts.items()}
        if any(v is None for v in parsed.values()):
            return None
        fields = dict(fields, value=str(value))
        winners = [k for k, v in parsed.items() if value == v]
        if not winners and approx and value > 0:
            winners = [k for k, v in parsed.items() if abs(value - v) <= value / 100]
        # An equality in a winning option must be internally consistent.
        for k in winners:
            if (
                "=" in opts[k]
                and read_arithmetic(opts[k].partition("=")[0]) != parsed[k]
            ):
                return None
        return result(winners, topic, fields, reason)

    def nums(match):
        return tuple(int(x) for x in match.groups())

    if "coalesced access" in s:
        return _lane_options(chunks[0], opts)
    vector = find(
        r"vector length is (\d+).*each thread calculates one output element.*block size is (\d+) threads"
    )
    if (
        vector
        and find(r"minim(?:al|um) number of (?:thread )?blocks")
        and not find(r"grid.stride")
    ):
        n, size = nums(vector)
        if n < 1 or size < 1:
            return None
        blocks = _ceil(n, size)
        fields = dict(n=n, block_threads=size, blocks=blocks)
        if find(r"how many threads (?:will be|are) in the grid"):
            return number(
                blocks * size, "mapping", fields, f"ceil({n}/{size}) × {size}"
            )
        if find(r"how many (?:invalid|inactive|out.of.bounds) threads"):
            return number(
                blocks * size - n, "mapping", fields, f"ceil({n}/{size}) × {size} - {n}"
            )

    # Explicit x/y extents or named image width/height only.  Do not infer
    # axis order from an unlabeled matrix size.
    wh = (
        find(r"(\d+) pixels in the x[^,]*, (\d+) pixels in the y")
        or find(r"width\s*[=:]?\s*(\d+)[,， ]+height\s*[=:]?\s*(\d+)")
        or find(r"宽[度为 ]*(\d+)[ ,，]*高[度为 ]*(\d+)")
    )
    block = find(
        r"(?:2d |each block has |block(?: size| dimensions)?[ =:]+|线程块[大小为 ]*)(\d+)\s*x\s*(\d+)(?: array of threads| threads| 个线程|个线程|\b)"
    )
    wp = find(r"warp (?:size|width)(?: of| is| =)? (\d+)")
    warp = int(wp[1]) if wp else 32
    if wh and (block or ("square" in s and "maximum number of threads per block" in s)):
        width, height = nums(wh)
        if block:
            bx, by = nums(block)
        else:
            cap = find(r"maximum number of threads per block:\s*(\d+)")
            if not cap:
                return None
            max_threads = int(cap[1])
            bx = by = isqrt(max_threads)
            if bx * by != max_threads or "one thread to each pixel" not in s:
                return None
        if find(
            r"(?:multiple|two|[2-9]\d*) (?:pixels|elements) per thread|grid.stride|每线程处理多个"
        ):
            return None
        g = launch(width, height, bx, by)
        g.update(width=width, height=height)
        gx, gy = g["grid_x"], g["grid_y"]
        reason = f"grid=({gx},{gy}), last={g['valid_last']} valid + {g['invalid_last']} invalid"
        if "grid dimensions and block dimensions" in s:
            match = r"grid\s*=\s*\((\d+),\s*(\d+)\),\s*block\s*=\s*\((\d+),\s*(\d+)\)"
            return result(
                [
                    k
                    for k, v in opts.items()
                    if (m := re.fullmatch(match, v, re.I))
                    and nums(m) == (gx, gy, bx, by)
                ],
                "mapping",
                g,
                reason,
            )
        if find(r"last block|最后(?:一|一个)?(?:线程)?块"):
            if "divided" in s or ("有效" in s and "无效" in s):
                return result(
                    [
                        k
                        for k, v in opts.items()
                        if (
                            m := re.fullmatch(
                                r"(\d+)(?:\s+and\s+|[,，、 ]+)(\d+)", v, re.I
                            )
                        )
                        and nums(m) == (g["valid_last"], g["invalid_last"])
                    ],
                    "mapping",
                    g,
                    reason,
                )
            if find(r"invalid threads|无效线程"):
                return number(g["invalid_last"], "mapping", g, reason)
            if find(r"\bvalid threads|有效线程"):
                return number(g["valid_last"], "mapping", g, reason)
        if find(r"how many warps will be generated") and wp:
            return number(gx * gy * _ceil(bx * by, warp), "mapping", g, reason)
        if find(r"(?:invalid|out.of.bounds) threads in total|总计.*无效线程"):
            return number(g["extra"], "mapping", g, reason)
    shape = find(r"(\d+)x(\d+) thread block")
    limits = find(r"(?:local )?x < (\d+) and y < (\d+)")
    if (
        shape
        and limits
        and "both true and false" in s
        and "warps" in s
        and "valid" in s
    ):
        n = mixed_warps(*nums(shape), *nums(limits), warp)
        return number(
            n,
            "mapping",
            dict(block=nums(shape), valid=nums(limits), warp=warp),
            f"{n} mixed x-major warps",
        )
    step = find(r"each thread processes (\d+) (?:consecutive )?items")
    count = find(r"each block contains (\d+) threads")
    goal = find(r"minimum number of blocks required to cover (\d+) items")
    if step and count and goal and "1d" in s:
        n, b, k = int(goal[1]), int(count[1]), int(step[1])
        return number(
            _ceil(n, b * k),
            "mapping",
            dict(n=n, threads=b, items=k),
            f"ceil({n}/({b}*{k}))",
        )
    idx = find(
        r"grid contains (\d+) threads.*?thread (\d+) starts at its own index.*?increments by the total number of threads.*?i < (\d+)"
    )
    if idx and "how many iterations" in s:
        stride, start, stop = nums(idx)
        if start >= stride:
            return None
        return number(
            _ceil(max(0, stop - start), stride),
            "mapping",
            dict(start=start, stop=stop, stride=stride),
            f"range({start},{stop},{stride})",
        )
    image = find(r"producing a (\d+)x(\d+) output")
    tile = find(r"computes a (\d+)x(\d+) output tile")
    if (
        image
        and tile
        and "minimum number of thread blocks" in s
        and "edge masking" in s
    ):
        g = launch(*nums(image), *nums(tile))
        return number(
            g["blocks"], "mapping", g, "ceil(output_x/tile_x) * ceil(output_y/tile_y)"
        )
    # Per-thread local copies in explicit shared buffers, including zero-filled tails.
    arr = find(r"(\d+)x(\d+) array of (\d+)-byte")
    threads = find(r"each block has (\d+)x(\d+) threads")
    if arr and threads and "one element per thread" in s and "on-chip buffer" in s:
        h, w, size = nums(arr)
        buf = prod(nums(threads)) * size
        fields = dict(
            height=h, width=w, item_bytes=size, block=nums(threads), block_bytes=buf
        )
        if "how many bytes are in the input array" in s:
            return number(h * w * size, "tile", fields, f"{h}*{w}*{size} B")
        if "how many bytes of on-chip buffer does each block" in s:
            return number(buf, "tile", fields, f"{prod(nums(threads))}*{size} B")
        cap = find(r"each sm has (\d+) (kib|mib) of shared memory")
        if cap and "only shared memory capacity" in s and "how many blocks" in s:
            capacity = int(cap[1]) * (1024 if cap[2] == "kib" else 1024**2)
            return number(
                capacity // buf,
                "tile",
                dict(fields, capacity=capacity),
                f"floor({capacity}/{buf})",
            )
        resident = find(r"if (\d+) blocks are resident")
        if resident and "how many kib" in s:
            return number(
                Fraction(int(resident[1]) * buf, 1024),
                "tile",
                dict(fields, resident=int(resident[1])),
                f"{resident[1]}*{buf}/1024 KiB",
            )
    tiles = find(
        r"stores (one|two|three|\d+) (\d+)x(\d+) (float|double|half|int) tiles?"
    )
    if (
        tiles
        and "no padding" in s
        and "no double buffering" in s
        and "shared memory" in s
    ):
        if not find(r"how (?:much shared memory|many bytes of shared memory)") or find(
            r"\b(?:[km]i?b|elements|resident)\b"
        ):
            return None
        if "how many bytes" not in s and not all(
            re.search(r"(?:bytes?|(?<![a-z])b)$", v, re.I) for v in opts.values()
        ):
            return None
        if any(re.search(r"[km]i?b$", v, re.I) for v in opts.values()):
            return None
        n = (
            int(tiles[1])
            if tiles[1].isdigit()
            else {"one": 1, "two": 2, "three": 3}[tiles[1]]
        )
        size = {"float": 4, "double": 8, "half": 2, "int": 4}[tiles[4]]
        x, y = int(tiles[2]), int(tiles[3])
        return number(
            n * x * y * size,
            "tile",
            dict(tiles=n, x=x, y=y, item_bytes=size),
            f"{n}*{x}*{y}*{size} B",
        )
    if "convolution" in s or "卷积" in s:
        stride = find(r"stride(?: of| is|=)?\s*(\d+)") or find(r"步长[为 ]*(\d+)")
        dilation = find(r"dilation(?: of| is|=)?\s*(\d+)")
        if ("stride" in s and not stride) or (
            "dilation" in s and not dilation and "no dilation" not in s
        ):
            return None
        st = int(stride[1]) if stride else 1
        dil = int(dilation[1]) if dilation else 1
        if "complete windows" in s and "no padding" in s:
            length = int(find(r"length (\d+)")[1])
            k = int(find(r"window of width (\d+)")[1])
            return number(
                max(0, 1 + (length - 1 - (k - 1) * dil) // st),
                "halo",
                dict(length=length, k=k, stride=st, dilation=dil),
                "floor((N-1-(K-1)*dilation)/stride)+1",
            )
        if find(r"ghost|padding|boundary") and not find(
            r"no padding|do(?:es)? not involve any ghost"
        ):
            return None
        out = find(r"output tile width (?:is )?(\d+)") or find(r"输出块宽[度为 ]*(\d+)")
        mask = find(r"mask width (?:is )?(\d+)") or find(r"卷积核宽[度为 ]*(\d+)")
        square = find(
            r"output tile is a (square|cube) with (\d+) elements on each side"
        )
        kernel = find(r"mask is a (square|cube) with (\d+) elements on each side")
        rect = find(r"(\d+)x(\d+) output tiles?") or find(
            r"output block is (\d+)x(\d+)"
        )
        filt = find(r"(\d+)x(\d+) (?:convolution kernel|mask)") or find(
            r"convolution kernel is (\d+)x(\d+)"
        )
        if out and mask:
            o, k = (int(out[1]),), (int(mask[1]),)
        elif square and kernel and square[1] == kernel[1]:
            dim = 2 if square[1] == "square" else 3
            o, k = (int(square[2]),) * dim, (int(kernel[2]),) * dim
        elif rect and filt:
            o, k = nums(rect), nums(filt)
        else:
            return None
        inp = tile_input(o, k, st, dil)
        fields = dict(output=o, mask=k, stride=st, dilation=dil, input=inp)
        if find(
            r"ratio of global memory reduction|average number of times|on average, how many times"
        ):
            if "shared memory" not in s and "loaded only once" not in s:
                return None
            return number(
                Fraction(prod(o) * prod(k), prod(inp)),
                "halo",
                fields,
                f"{prod(o)}*{prod(k)}/{prod(inp)}",
                True,
            )
        if find(r"what is the input tile width|输入块宽"):
            if len(set(inp)) != 1:
                return None
            return number(inp[0], "halo", fields, f"input width {inp[0]}")
        if find(
            r"how many elements are in (?:each input tile|the minimum contiguous input rectangle)"
        ):
            if len(inp) == 1 and find(r"2d|3d"):
                return None
            return number(prod(inp), "halo", fields, f"input tile {inp}")
    if (
        find(r"broadcast")
        and find(r"read the same 32-bit word")
        and "bank arbitration" in s
        and "how many cycles" in s
    ):
        return number(
            1, "bank", dict(distinct_words=1), "one distinct word, one broadcast"
        )
    banks = find(r"(\d+)[ -]banks?\b") or find(r"(\d+)\s*个存储体")
    if not banks or not find(r"shared|共享|存储体"):
        return None
    b = int(banks[1])
    m = find(r"(\d+) (?:active )?(?:lanes|threads)") or find(r"(\d+)\s*个线程")
    count = (
        int(m[1])
        if m
        else (32 if "thirty-two threads" in s else warp if "warp" in s else 0)
    )
    if not 1 <= count <= 1024:
        return None

    def profile(k):
        return bank_profile((i * k for i in range(count)), b)

    fields = dict(banks=b, lanes=count)
    if (
        "fixed column" in s
        and "adjacent rows" in s
        and "row spacing" in s
        and "different bank" in s
        and "element index modulo" in s
    ):
        pitches = {k: _num(v) for k, v in opts.items()}
        if any(v is None or v.denominator != 1 or v <= 0 for v in pitches.values()):
            return None
        winners = [k for k, v in pitches.items() if profile(int(v))[0] == count]
        return result(
            winners,
            "bank",
            fields,
            f"distinct banks = {count} for consecutive rows",
            True,
        )
    stride = find(r"indices (\d+)\s*[*x]\s*lane") or find(r"步幅[为 ]*(\d+)\s*个字")
    pitch = find(r"row stride is changed from \d+ to (\d+) float elements")
    if pitch and "same column" in s and "adjacent rows" in s:
        stride = pitch
    if not stride or not find(r"32-bit|float|个字"):
        return None
    step = int(stride[1])
    distinct, rounds = profile(step)
    fields.update(word_stride=step, distinct=distinct, rounds=rounds)
    if find(r"how many different banks|不同存储体"):
        return number(
            distinct, "bank", fields, "count distinct (lane * stride) mod banks"
        )
    if find(r"conflict degree|冲突度"):
        return number(rounds, "bank", fields, "max distinct words in any bank")


def solve(q: str) -> dict | None:
    if not isinstance(q, str) or len(q) > 30000:
        return None
    try:
        return _solve(q)
    except (
        ValueError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        SyntaxError,
        RecursionError,
    ):
        return None
