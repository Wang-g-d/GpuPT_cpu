# Adapted from Wzhongkai/UCAS-GPU-Study-Flow at b790246f0941.
# Copyright (c) 2026 Wzhongkai. MIT license, see THIRD_PARTY_NOTICES.md.
"""Bounded checks for introductory GPU exercises. No question IDs or answer keys."""
import ast
import html
import re
import unicodedata
from fractions import Fraction


def norm(s):
    s = html.unescape(unicodedata.normalize("NFKC", s))
    s = re.sub(r"\\(?=[_*]|\s*$)", "", s, flags=re.M)
    return (
        " ".join(s.strip(" \n\r\t●•").split())
        .lower()
        .replace("×", "x")
        .replace("−", "-")
    )


def tight(s):
    return norm(s).replace(" ", "").rstrip(";\\●•")


def number(s):
    """Only small arithmetic expressions, including properly grouped thousands."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s.strip()).replace("x", "*")
    if len(s) > 96 or not re.fullmatch(r"[\d +*/()\-]+", s) or re.search(r"\d{13}", s):
        return None

    def visit(t):
        if isinstance(t, ast.Constant) and type(t.value) is int:
            return Fraction(t.value)
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return -visit(t.operand)
        if isinstance(t, ast.BinOp):
            a, b = visit(t.left), visit(t.right)
            if isinstance(t.op, ast.Add):
                return a + b
            if isinstance(t.op, ast.Sub):
                return a - b
            if isinstance(t.op, ast.Mult):
                return a * b
            if isinstance(t.op, ast.Div):
                return a / b
        raise ValueError

    try:
        return visit(ast.parse(s, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def bind(opts, predicate, proof, multi=False, strict=False):
    hits = [key for key, option in opts if predicate(option)]
    if len(hits) == 1 or (multi and hits):
        return proof, "".join(hits)
    if strict:
        return (
            proof.rstrip("。")
            + ("。存在等价选项" if hits else "。没有匹配的选项，请核对原文"),
            "",
        )


def numeric(opts, result, proof):
    return bind(
        opts,
        lambda s: number(s) == result,
        proof,
        strict=all(number(s) is not None for _, s in opts),
    )


def matrix(s, opts, original):
    code = tight(s)
    if not re.search(r"matrixadd|matrixaddition|矩阵相加|矩阵加法", code):
        return
    if re.search(r"column-major|列主序|转置|transpose|pitch|leadingdimension", code):
        return
    if "i<rows" not in code or "j<cols" not in code:
        return
    sig = re.search(r"matrixadd\w*\(([^)]+)\)", code)
    if not sig:
        return
    names = re.findall(r"\*(\w+)(?:,|$)", sig[1])
    if len(names) != 3 or len(set(names)) != 3:
        return
    out, a, b = names
    if "out" not in out or not all(tight(o).startswith(out + "[") for _, o in opts):
        return
    idx = r"\[(?:i\*cols|cols\*i)\+j\]|\[j\+(?:i\*cols|cols\*i)\]"

    def correct(o):
        t = re.sub(idx, "[]", tight(o))
        return t in (f"{out}[]={a}[]+{b}[]", f"{out}[]={b}[]+{a}[]")

    def spelling(v):
        token = re.search(r"\b" + re.escape(v) + r"\b", original, re.I)
        return token[0] if token else v

    dest, src1, src2 = map(spelling, names)
    proof = (
        "行主序每行有 cols 个元素。令 k=i*cols+j，三个数组的偏移必须一致，"
        + f"{dest}[k]={src1}[k]+{src2}[k]。"
    )
    return bind(opts, correct, proof, strict=True)


def warp_stats(w, h, bx, by, warp=32):
    """Count partial predicates within each physical warp, including a short final warp."""
    if min(w, h, bx, by, warp) <= 0 or bx * by > 1024:
        raise ValueError
    nx, rx = divmod(w, bx)
    ny, ry = divmod(h, by)
    total = (nx + bool(rx)) * (ny + bool(ry)) * ((bx * by + warp - 1) // warp)
    mixed = 0
    for cw, cx in ((bx, nx), (rx, int(bool(rx)))):
        for ch, cy in ((by, ny), (ry, int(bool(ry)))):
            if cx * cy and (cw, ch) != (bx, by):
                for start in range(0, bx * by, warp):
                    lanes = range(start, min(start + warp, bx * by))
                    valid = sum(i % bx < cw and i // bx < ch for i in lanes)
                    mixed += cx * cy * (0 < valid < len(lanes))
    return total, mixed, (rx or bx) * (ry or by)


def grid(s, q, opts):
    if not re.search(r"warps?|wraps?|last block|线程束|最后一个块", q):
        return
    if re.search(
        r"warp size|threads per warp|grid.stride|多个元素|each thread (?:computes|calculates) (?:two|[2-9])",
        s,
    ):
        return
    length = re.search(r"vector length is (\d{1,10})", s)
    block = re.search(r"block size (?:is|of) (\d{1,4}) threads", s)
    xy = re.search(r"(\d{1,9}) pixels in the x.*?(\d{1,9}) pixels in the y", s)
    tile = re.search(r"(\d{1,4})\s*x\s*(\d{1,4}) array of threads", s)
    square = re.search(
        r"block size of (\d{1,4})\s*x\s*(\d{1,4}) on a (\d{1,9})\s*x\s*(\d{1,9}) matrix",
        s,
    )
    code = tight(s)
    zh = re.search(r"(?:向量长度|向量大小)\s*(?:为|是|=)?\s*(\d{1,10})", s)
    zb = re.search(
        r"(?:每(?:个)?(?:线程)?块(?:包含|含有|含|有)?|(?:线程)?块大小(?:为|是|=)?)\s*(\d{1,4})\s*(?:个)?线程",
        s,
    )
    if (
        zh
        and zb
        and re.search(r"每(?:个)?线程.{0,10}(?:一个|1个)元素", s)
        and "边界" in s
    ):
        w, h, bx, by = int(zh[1]), 1, int(zb[1]), 1
    elif length and block and "one output element" in s and "boundary" in s:
        w, h, bx, by = int(length[1]), 1, int(block[1]), 1
    elif xy and tile and "row<m" in code and "col<n" in code:
        w, h, bx, by = map(int, (*xy.groups(), *tile.groups()))
    elif (
        square
        and square[3] == square[4]
        and "row<width" in code
        and "col<width" in code
    ):
        bx, by, w, h = map(int, square.groups())
    else:
        return
    if h > 1 and (
        "&&" not in code
        or code.count("if(") != 1
        or "col=blockidx.x*blockdim.x+threadidx.x" not in code
    ):
        return
    if min(w, h, bx, by) < 1 or bx * by > 1024:
        return
    total, mixed, last = warp_stats(w, h, bx, by)
    why = f"网格 {(w+bx-1)//bx}×{(h+by-1)//by}，每块 {(bx*by+31)//32} 个 warp，共 {total} 个。"
    if "last block" in q and "divided" in q:
        return bind(
            opts,
            lambda o: o == f"{last} and {bx*by-last}",
            why + f"右下角块有效 {last}，越界 {bx*by-last}。",
        )
    if re.search(
        r"(?:warps|wraps).*?diverg|分歧.*(?:线程束|warp)|(?:线程束|warp).*分歧", q
    ):
        return numeric(
            opts,
            mixed,
            why
            + f"按 x 最快排列，只有同一 warp 内边界判断有真有假才分歧，共 {mixed} 个。",
        )
    if re.search(r"warps (?:will be |are )?generated|生成多少.*线程束", q):
        return numeric(opts, total, why)


def dim3(s, opts):
    shape = re.search(r"two (\d{1,6})\s*x\s*(\d{1,6}) matrices", s)
    limit = re.search(r"up to (\d{1,4}) threads per block", s)
    if not (
        shape and limit and shape[1] == shape[2] and "tiled matrix multiplication" in s
    ):
        return
    side, cap = int(shape[1]), int(limit[1])

    def fits(o):
        params = re.fullmatch(
            r"dim3dimgrid\((\d+),(\d+),1\);dim3dimblock\((\d+),(\d+),1\)",
            re.sub(r"\.0+(?=[,)])", "", tight(o)),
        )
        if params and all(len(v) <= 6 for v in params.groups()):
            x, y, a, b = map(int, params.groups())
            return a == b and a * b <= cap and x * a == y * b == side

    return bind(
        opts,
        fits,
        f"方形分块每线程一项，要求两维 grid×block 都为 {side}，且 block.x×block.y ≤ {cap}。",
    )


def polynomial(expr, symbols):
    """Canonical polynomial, with bounded degree. Symbols can also be affine forms."""

    def plus(a, b, sign=1):
        out = a.copy()
        for k, v in b.items():
            out[k] = out.get(k, 0) + sign * v
        return {k: v for k, v in out.items() if v}

    def times(a, b):
        out = {}
        for i, x in a.items():
            for j, y in b.items():
                if len(i) + len(j) > 6:
                    raise ValueError
                k = "".join(sorted(i + j))
                out[k] = out.get(k, 0) + x * y
        return {k: v for k, v in out.items() if v}

    def visit(t):
        if isinstance(t, ast.Name) and t.id in symbols:
            return symbols[t.id]
        if isinstance(t, ast.Constant) and type(t.value) is int and t.value < 10000:
            return {"": Fraction(t.value)} if t.value else {}
        if isinstance(t, ast.BinOp):
            a, b = visit(t.left), visit(t.right)
            if isinstance(t.op, ast.Add):
                return plus(a, b)
            if isinstance(t.op, ast.Sub):
                return plus(a, b, -1)
            if isinstance(t.op, ast.Mult):
                return times(a, b)
            if isinstance(t.op, ast.Pow) and b == {"": 2}:
                return times(a, a)
            if isinstance(t.op, ast.Div) and list(b) == [""]:
                return times(a, {"": 1 / b[""]})
        raise ValueError

    try:
        if len(expr) <= 96 and re.fullmatch("[a-z0-9+*/()^-]+", expr):
            return visit(ast.parse(expr.replace("^", "**"), mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError):
        pass
    return None


def halo(s, q, opts, *, require_formulas=False):
    if ("halo" not in s and not require_formulas) or re.search(
        r"full convolution|valid convolution|stride|padding of|dilat", s
    ):
        return
    if (
        "1d" in s
        and re.search(r"array(?: n)? of size n\b", s)
        and re.search(r"mask(?: m)? of size m\b", s)
    ):
        dim = 1
    elif "2d" in s and "nxn" in tight(s) and "mxm" in tight(s):
        dim = 2
    else:
        return
    symbols = {
        "n": {"n": 1},
        "m": {"m": 1},
        "r": {"m": Fraction(1, 2), "": Fraction(-1, 2)},
    }

    def parse_poly(o):
        if ("[" in o or "]" in o) and not re.fullmatch(r"\[[^][]+\](?:\^2)?", tight(o)):
            return None
        text = tight(o).replace("x", "*").replace("[", "(").replace("]", ")")
        expanded = re.sub(r"(?<=[0-9mnr)])(?=[mnr(])", "*", text)
        return polynomial(expanded, symbols)

    if dim == 1 and "what is the size of p" in q and require_formulas:
        expr = "n"
        reason = "题目指定输出与输入等长。"
    elif "how many halo cells" in q or "halo 元素总数" in q:
        expr = "m-1" if dim == 1 else "(n+m-1)^2-n^2"
        reason = "含 halo 的每轴长度 n+m−1，扣除原输入区域。"
    elif "how many multiplications" in q and "halo cells are" in q:
        if "halo cells are not treated as multiplications" in q:
            expr = "n*m-r*(r+1)" if dim == 1 else "(n*m-r*(r+1))^2"
            reason = "按奇数掩码、n≥r，半径 r=(m−1)/2。跳过补零时每轴两端合计少 r(r+1) 次，二维要将两轴的有效配对数相乘。"
        elif "halo cells are treated as multiplications" in q:
            expr = "n*m" if dim == 1 else "n^2*m^2"
            reason = "每个输出均执行完整掩码的乘法，包含乘零，不能扣除边界。"
        else:
            return
    elif (
        dim == 1
        and "average" in q
        and "shared memory" in q
        and "including the halo" in q
    ):

        def mean(o):
            parts = tight(o).split("/")
            if len(parts) == 1:
                return False if parse_poly(o) is not None else None
            if len(parts) != 2 or not re.fullmatch(r"\([^()]+\)", parts[1]):
                return None
            a, b = map(parse_poly, parts)
            if a is None or not b:
                return None
            # A denominator containing e.g. (n-r) can vanish in the allowed
            # domain. Accept only nonzero constant multiples of n+m-1.
            scale = b.get("n")
            if scale and b == {"n": scale, "m": scale, "": -scale}:
                return a == {"mn": scale}

        if require_formulas and any(mean(o) is None and not _neither(o) for _, o in opts):
            return

        return bind(
            opts,
            mean,
            "长度不变时 n 个输出各读 m 次，含两端 halo 共装入 n+m−1 个位置，平均 nm/(n+m−1) 次。",
        )
    else:
        return
    goal = parse_poly(expr)
    if require_formulas and any(parse_poly(o) is None and not _neither(o) for _, o in opts):
        return
    if goal is not None:
        return bind(
            opts,
            lambda o: parse_poly(o) == goal,
            reason + "结果为 " + expr + "。",
            strict=all(parse_poly(o) is not None for _, o in opts),
        )


def _neither(o):
    return re.fullmatch(r"(?:neither|none of (?:the )?above)\.?", o)


def _unit_stride(s):
    # Remove complete, supported clauses before checking for conflicting settings.
    # In particular, neither "stride 10" nor "stride 1.5" means unit stride.
    rest = re.sub(
        r"(?:\bstride\s*(?:of|is|=|:)?\s*(?:1|one)|步长\s*(?:为|是|等于|=|:)?\s*(?:1|一))"
        r"(?![a-z0-9_]|[.]\d|\s*(?:[+*/-]|\bor\b|或))|\bunit[- ]stride\b",
        " ",
        s,
    )
    return not re.search(r"stride|step size|步长|dilat|膨胀|扩张|空洞", rest)


def _sample_vector(s, name):
    """Read exactly one bounded N or M literal, including next to Han characters."""
    key = rf"(?<![a-z0-9_]){name}\s*=\s*"
    if len(re.findall(key + r"[\[{]", s)) != 1:
        return
    item = re.search(key + r"([\[{])([0-9,、 \-]{1,512})([]}])", s)
    if not item or (item[1], item[3]) not in (("[", "]"), ("{", "}")):
        return
    values = re.split(r" *[,、] *| +", item[2].strip())
    if values and all(re.fullmatch(r"-?\d{1,8}", v) for v in values):
        return [int(v) for v in values]


def _convolution_sample(s, q, opts):
    """Evaluate a single indexed output for a non-reversed, odd-length mask."""
    if not _unit_stride(s) or re.search(r"[23][ -]?d|[二三]维", s):
        return
    modes = [mode for mode in ("有效", "同尺寸", "完全") if mode in s]
    if len(modes) > 1 or not (modes or re.search(r"1[ -]?d|一维", s)):
        return
    indexes = list(re.finditer(r"(?<![a-z0-9_])p\s*\[\s*(\d{1,5})\s*\]", q))
    if len(indexes) != 1 or len(re.findall(r"(?<![a-z0-9_])p\s*\[", s)) != 1:
        return
    index = indexes[0]
    if re.search(r"[+*/\-]\s*$", q[: index.start()]) or re.match(
        r"\s*[+*/\-\^]", q[index.end() :]
    ):
        return
    if re.search(
        r"\b(?:non[- ]?zero|no (?:zero|0)|without (?:zero|0)|off[- ]cent[er]+)"
        r"|不(?:用|做|进行)?(?:补|填充|零填充)|非零|非居中|非中心|不对齐|不居中",
        s,
    ):
        return

    # Both the English and Chinese routes use this guard, so a rejected
    # convention cannot silently fall through to a different sample solver.
    rest, explicit = re.subn(
        r"\b(?:non[ -]?flipp(?:ing|ed)|not flipped|without flipping|do not flip)\b"
        r"|不(?:进行|需要)?(?:翻转|反转|逆序)",
        " ",
        s,
    )
    if not explicit:
        return
    rest = re.sub(
        r"\b(?:zero|0)[ -](?:padding|padded|based(?: indexing| indices| indexes)?)\b"
        r"|\b(?:indexing|indices|indexes|index) (?:starts?|begins?) (?:from|at) (?:zero|0)\b"
        r"|(?:下标|索引)\s*(?:从|由)\s*[0零](?!\d)\s*(?:开始|起)?"
        r"|(?:填充|补)\s*[零0](?!\d)|[零0]填充",
        " ",
        rest,
    )
    if re.search(
        r"flip|revers|翻转|反转|逆序|periodic|replicat|mirror|wrap|reflec|circular"
        r"|循环|复制|镜像|反射|pad(?:d|s|\b)|填充|补|index|indices|based|下标|索引"
        r"|\b(?:valid|full|causal|left|right|shift|offset|anchor|not|except)\b"
        r"|左对齐|右对齐|偏移|改为|不含|不求|不等于",
        rest,
    ):
        return

    data, mask = _sample_vector(s, "n"), _sample_vector(s, "m")
    if not data or not mask or len(mask) % 2 == 0 or len(mask) > 31:
        return
    i = int(index[1])
    mode = modes[0] if modes else "同尺寸"
    pad = {"同尺寸": len(mask) // 2, "有效": 0, "完全": len(mask) - 1}[mode]
    same = re.search(r"中心对齐|居中|中心对准|cent(?:er|re)|\bsame\b|等长", s)
    if (not modes and not same) or (mode != "同尺寸" and same):
        return
    if i >= len(data) + 2 * pad - len(mask) + 1:
        return
    if not modes and (i < pad or i + pad >= len(data)) and not re.search(
        r"\b(?:zero|0)[ -](?:padding|padded)\b|(?:填充|补)\s*[零0]|[零0]填充", s
    ):
        return
    window = [
        data[j] if 0 <= j < len(data) else 0
        for j in range(i - pad, i - pad + len(mask))
    ]
    value = sum(a * b for a, b in zip(window, mask))
    return numeric(
        opts,
        value,
        f"{mode}卷积，步长 1，掩码不翻转，每侧补 {pad} 个零。"
        f"P[{i}] = {window} · {mask} = {value}。",
    )


def convolution(s, q, opts):
    if "convolution" not in s and "卷积" not in s:
        return
    if re.search(r"(?<![a-z0-9_])p\s*\[", q):
        return _convolution_sample(s, q, opts)
    if re.search(
        r"flipp|revers|翻转|stride|dilat|periodic|循环卷积|valid padding|replicat|mirror",
        s,
    ):
        return
    one = re.search(r"1d convolution mask \[([01, ]{3,62})\]", s)
    if one:
        bits = re.split("[, ]+", one[1].strip())
        if bits.count("1") == 1 and len(bits) % 2 == 1:
            offset = bits.index("1") - len(bits) // 2
            label = {-1: "shift right", 0: "repeat the value", 1: "shift left"}.get(
                offset
            )
            return bind(
                opts,
                lambda o: o == label,
                f"同序模板仅取 N[i{offset:+d}]，输出相对于输入平移 {-offset} 格。",
            )
    checked = halo(s, q, opts)
    if checked:
        return checked
    cube = re.search(r"mask is a cube with (\d{1,4}) elements on each side", s)
    if (
        cube
        and "tiled 3d" in s
        and "trend" in q
        and "input tile width" in q
        and int(cube[1]) > 1
    ):
        k = int(cube[1])
        return bind(
            opts,
            lambda o: re.fullmatch(
                rf"increases with the width of (?:the )?tile size with a limit of {k**3}",
                o,
            ),
            f"输入边长 T，对应输出边长 T−{k-1}，平均访问 {k}³×((T−{k-1})/T)³ 次，随 T 增大趋近 {k**3}。",
        )


def address_claims(s, q, opts):
    # Educational convention: a uniform load is broadcast, not a consecutive lane address.
    code = tight(s)
    if not ("coalesc" in q or "judging criterion" in q):
        return
    if (
        "col=blockidx.x*blockdim.x+threadidx.x;" not in code
        or "row=blockidx.y*blockdim.y+threadidx.y;" not in code
    ):
        return
    if re.search(r"column-major|transpose|stride|broadcast|列主序", q):
        return
    access = r"\b[a-z_]\w*\[\s*row\s*\*\s*\w+\s*\+\s*\w+\s*\]|\b[a-z_]\w*\[\s*\w+\s*\*\s*\w+\s*\+\s*col\s*\]"

    def agrees(o):
        seen = set()
        for clause in re.split(r"\bbut\b", o):
            clause = clause.strip()
            items = re.findall(access, clause)
            if not items or not re.search(
                r"\b(?:are|is)(?: (?:both|all|not|coalesced))*[.]?$", clause
            ):
                return False
            contiguous = not re.search(r"\bnot\b", clause)
            for item in items:
                ref = tight(item)
                if (
                    ref not in code
                    or ref in seen
                    or ref.endswith("+col]") != contiguous
                ):
                    return False
                seen.add(ref)
        return len(seen) >= 2

    if all("coalesced" in option for _, option in opts):
        return bind(
            opts,
            agrees,
            "按课堂的连续地址判据，固定行与循环下标。相邻 x 线程的 col 连续增加，末项为 +col 的地址连续，固定地址的读取是广播。",
        )


def memory(s, q, opts, multi):
    code = tight(s)
    if (
        "bank conflict" in q
        and "__shared__float" in code
        and not re.search(r"without|instead|replace|changing|remove|already padded", q)
    ):
        # Classic 32x32 transpose. Do not infer a conflict from a declaration alone.
        targets = []
        for name, width in re.findall(r"__shared__float(\w+)\[(\w+)\]\[\2\];", code):
            if width not in ("tile_dim", "32") or re.search(
                r"tile_dim\s*=?\s*(?!32\b)\d+", s
            ):
                continue
            if name + "[threadidx.x][threadidx.y]=" in code:
                targets.append((name, width))
        if len(targets) == 1:
            name, width = targets[0]
            fix = re.search(r"remed|avoid|eliminat|padding|解决|消除", q)
            target = f"{name}[{width}][{width}+1]" if fix else name
            return bind(
                opts,
                lambda o: tight(o) == target,
                f"按常用的 32 bank、32 列 float 方块，{name}[tx][ty] 跨行写，步长 32 个字，映射到同一 bank 的不同地址。给该数组末维加 1 后步长为 33。",
            )
    if (
        "row-major" in q
        and "coalesced" in q
        and not re.search(r"column-major|transpos|non-coalesced", q)
    ):
        if "which input matrix" in q and "m*n" in code and "multiplication" in q:
            if "tiled" in q and "non-tiled" not in q:
                return bind(
                    opts,
                    lambda o: tight(o) in ("m,n", "n,m", "mandn", "both"),
                    "常规共享内存分块中，加载 M 和 N 的两个子块都由相邻 x 线程按行连续读取。",
                )
            if "simple" in q or "naive" in q:
                return bind(
                    opts,
                    lambda o: o == "n",
                    "朴素乘法固定 k，M[row,k] 同址广播，N[k,col] 随相邻 x 连续变化。",
                )
        if multi and "col=blockidx.x*blockdim.x+threadidx.x;" in code:
            refs = [tight(o) for _, o in opts if o not in ("neither", "none")]
            if refs and all(
                t in code and re.fullmatch(r"\w+\[\w+\*\w+\+\w+\]", t) for t in refs
            ):
                return bind(
                    opts,
                    lambda o: tight(o).endswith("+col]"),
                    "按连续地址判据固定循环下标，threadIdx.x 加一时 col 加一。末项为 +col 的数组连续，只有 row 和循环下标的数组为同址访问。",
                    multi,
                )
    if (
        "two" in s
        and "vector addition" in s
        and ("two sections" in s or "coalesced" in s)
    ):
        if "first element" in q and "two sections" in s:

            def first(o):
                expr = re.sub(r"^(?:int)?i=", "", tight(o))
                for var, token in (
                    ("blockidx.x", "b"),
                    ("blockdim.x", "d"),
                    ("threadidx.x", "t"),
                ):
                    expr = expr.replace(var, token)
                return polynomial(expr, {v: {v: 1} for v in "bdt"}) == {"bd": 2, "t": 1}

            return bind(
                opts,
                first,
                "每块处理两个连续段。块起点为 2×blockIdx.x×blockDim.x，第一段内的偏移是 threadIdx.x。",
            )
        if "second element" in q and "coalesced" in s:
            j = r"i\+blockdim\.x"
            return bind(
                opts,
                lambda o: re.fullmatch(
                    rf"if\({j}<n\)c\[{j}\]=a\[{j}\]\+b\[{j}\]", tight(o)
                ),
                "第一段相邻线程访问连续元素，第二段整体平移 blockDim.x。边界判断和三个数组必须都用平移后的下标。",
            )
    if (
        "local memory" in q
        and "on-chip" in s
        and "software programmable cache" in s
        and "thread-block" in s
    ):
        target = (
            "block"
            if "scope" in q
            else "shared memory" if re.search("resid|located", q) else None
        )
        return bind(
            opts,
            lambda o: o == target,
            "按题干明确定义的片上、块内协作缓存理解，对应 CUDA shared memory，作用域是线程块。CUDA 通常所称 local memory 则是线程私有。",
        )


def runtime(s, q, opts, multi):
    if (
        "cudamemcpyasync" in q
        and "types of copies" in q
        and multi
        and "overlap" not in q
    ):
        if all(
            re.fullmatch(r"from (host|device) to (host|device)", o) for _, o in opts
        ):
            return bind(
                opts,
                lambda o: True,
                "cudaMemcpyAsync 支持 H→H、H→D、D→H 和 D→D。允许该方向不保证与内核实际重叠。",
                True,
            )
    if "concurrent copy" in s and "copy" in q and "cudastreamcreate" in s:

        def valid(o):
            m = re.fullmatch(
                r"cudamemcpyasync\(\w+,\w+,\w+,cudamemcpy(?:hosttodevice|devicetohost),(\w+)\)",
                tight(o),
            )
            return (
                m
                and f"cudastreamcreate(&{m[1]})" in tight(s)
                and f",{m[1]}>>>" not in tight(s)
            )

        return bind(
            opts,
            valid,
            "带 stream 参数的异步拷贝用 cudaMemcpyAsync，独立计算放另一条流。重叠还取决于锁页内存和设备能力。",
        )
    if re.search("allocat", q) and (
        "pinned memory" in q or "host-side global memory" in q
    ):
        size = re.search(r"(\d+) bytes of pinned memory for (\w+)", q)
        count = re.search(r"array of (\w+) (integer|float|double) elements", q)
        if not size and not count:
            return
        dtype = {"integer": "int", "float": "float", "double": "double"}
        need = size[1] if size else f"{count[1]}*sizeof({dtype[count[2]]})"

        def valid(o):
            m = re.fullmatch(
                r"(cudahostalloc|cudamallochost)\((?:\(void\*\*\))?&(\w+),([^,]+)(?:,(\w+))?\)",
                tight(o),
            )
            if not m or (size and m[2] != size[2]) or m[3] != need:
                return False
            return (
                m[4]
                in (
                    "0",
                    "cudahostallocdefault",
                    "cudahostallocmapped",
                    "cudahostallocportable",
                    "cudahostallocwritecombined",
                )
                if m[1] == "cudahostalloc"
                else m[4] is None
            )

        return bind(
            opts,
            valid,
            f"主机锁页分配传入指针的地址 &ptr，字节数为 {need}。cudaMallocHost 接收两参，cudaHostAlloc 还要第三参 flags。映射访问另需平台支持。",
        )
    if "directly access host memory" in q and "management" in q:
        return bind(
            opts,
            lambda o: o in ("zero-copy memory", "zero-copy", "mapped host memory"),
            "GPU 直接访问映射的锁页主机内存对应 zero-copy。统一内存还可能发生页迁移。",
        )
    if "#pragma acc parallel" in s and "how many times" in q:
        m = re.search(
            r"#pragmaaccparallelnum_gangs\((\d{1,6})\)\{(\w+)\(\);#pragmaaccloopgangfor\(inti=0;i<(\w+);i\+\+\)\{(\w+)\(i\);\}\}",
            tight(s),
        )
        if m:
            g, first, n, second = m.groups()
            return bind(
                opts,
                lambda o: tight(o) == f"{first}(){g}times,{second}(){n}times",
                f"按题设启动 {g} 个 gang，循环外的 {first} 每 gang 一次，gang 循环把 {n} 次迭代分配给各 gang，{second} 总计 {n} 次。",
            )


def simt_paths(s, q, opts):
    """Interpret a small, structured if/else subset. Lanes are numbered from zero."""
    import operator

    cmp = {
        "<": operator.lt,
        "<=": operator.le,
        "==": operator.eq,
        ">": operator.gt,
        ">=": operator.ge,
        "!=": operator.ne,
    }
    width = re.search(
        r"warp(?: size| 大小)?.{0,36}?(?:increases to|增至|变为|改为|扩大到)\s*(\d{1,2})(?!\d)",
        q,
    ) or re.search(r"warp\s*(?:size|大小)\s*(?:of|is|=|为|是|:)\s*(\d{1,2})\b", s)

    # Keep PC labels independent of whether the opening brace precedes the comment.
    s = re.sub(r"//\s*(?:程序计数器\s*)?(?:pc\s*[:=]?\s*)?([a-z])\b", r"// pc = \1", s)
    s = re.sub(r"(\)|\belse)\s*\{\s*(// pc = \w+)", r"\1 \2 {", s)
    var = re.search(r"int\s+(\w+)\s*=\s*threadidx\.x\s*;", s)
    if not var or not width or not 0 < int(width[1]) <= 64 or "blockidx" in s:
        return
    if re.search(
        r"partial warp|last warp|second warp|inactive|else\s+if|warp\s+[1-9]", s
    ):
        return
    constants = dict(re.findall(r"int\s+(\w+)\s*=\s*(\d{1,6})\s*;", s))
    for name in constants:
        override = re.search(rf"(?<![a-z0-9_]){re.escape(name)}\s*=\s*(\d{{1,6}})\b", q)
        if override:
            constants[name] = override[1]
    conditional = rf"\bif\s*\(\s*{var[1]}\s*(?:%\s*(?P<mod>\d{{1,6}})\s*)?(?P<op><=|>=|==|!=|<|>)\s*(?P<limit>\w+)\s*\)"
    label = r"//\s*pc\s*=\s*(?P<pc>\w+)"
    event = re.compile(
        conditional + r"|\belse(?=\s*(?://\s*pc\s*=\s*\w+\s*)?\{)|" + label + r"|[{}]"
    )
    code = s[var.end() :]
    # A stem may quote one of the guards. Do not parse that quote as another branch.
    stop = re.search(r"__syncthreads\s*\(\s*\)\s*;\s*(?:// pc = \w+\s*)?\}", code)
    if stop:
        code = code[: stop.end()]
    if re.search(r"instruction \w+ \(the (?:if|else) block\)", q):
        return
    if re.search(rf"\b{var[1]}\s*(?:\+\+|--|[-+*/%]?=(?!=))", code):
        return
    tokens = list(event.finditer(code))
    branches = len(re.findall(r"\bif\s*\(", code))
    if not branches or sum(bool(m["op"]) for m in tokens) != branches:
        return
    live = set(range(int(width[1])))
    masks, stack, joins = {}, [], set()
    awaiting = closed = None
    split = 0
    levels, join_of = {}, {}
    for m in tokens:
        if m["op"]:
            if awaiting is not None:
                return
            limit = constants.get(m["limit"], m["limit"])
            if not re.fullmatch(r"\d{1,6}", limit):
                return
            modulus = int(m["mod"] or width[1])
            if not modulus:
                return
            yes = {lane for lane in live if cmp[m["op"]](lane % modulus, int(limit))}
            no = live - yes
            split += int(bool(yes and no))
            awaiting = (live, yes, no)
            closed = None
        elif m[0] == "else":
            if closed is None:
                return
            live = closed[2]
            awaiting = (closed[0], live, None)
            closed = None
        elif m[0] == "{":
            if awaiting is None:
                return
            stack.append(awaiting)
            live = awaiting[1]
            awaiting = closed = None
        elif m[0] == "}":
            if not stack:
                break
            closed = stack.pop()
            live = closed[0]
        elif m["pc"]:
            pc = m["pc"]
            if pc in masks:
                return
            masks[pc] = live
            if awaiting is not None:
                levels.setdefault(len(stack), []).append(pc)
            if closed and closed[2] is None:
                joins.add(pc)
                for branch in levels.pop(len(stack), []):
                    join_of[branch] = pc
    if stack or awaiting is not None:
        return
    if re.search(
        r"how many (?:instructions|branches).*divergence|分支发散.*(?:多少|数量|几条)",
        q,
    ):
        return numeric(
            opts,
            split,
            f"逐层在当前活跃线程中计算谓词。真假两侧都有线程的分支指令共 {split} 条。",
        )
    if re.search(r"收敛点|汇合点|post[- ]dominator", q) and len(joins) == branches:
        proof = (
            "各对分支的首次汇合位置为 "
            + "，".join(f"{k.upper()}→{v.upper()}" for k, v in join_of.items())
            + "。"
        )
        if all(
            re.fullmatch(r"pc\s*=\s*\w+\s*是.{0,12}(?:收敛点|汇合点)", o)
            for _, o in opts
        ):
            unique = list(dict.fromkeys(join_of.values()))
            if len(unique) == 3 and any(
                re.search("最内层|中间层|全局|最外层", o) for _, o in opts
            ):

                def agrees(o):
                    part = re.fullmatch(
                        r"pc\s*=\s*(\w+)\s*是(最内层|中间层|全局|最外层)的?(?:收敛点|汇合点)",
                        o,
                    )
                    if part:
                        return (
                            part[1]
                            == unique[
                                {"最内层": 0, "中间层": 1, "全局": 2, "最外层": 2}[
                                    part[2]
                                ]
                            ]
                        )

                if all(agrees(o) is not None for _, o in opts):
                    return bind(opts, agrees, proof, multi=True)
        named = re.findall(r"(?:pc\s*=?\s*|instruction\s+|和\s*)([a-z])\b", q)
        if named and all(i in join_of for i in named):
            targets = {join_of[i] for i in named}
            if len(targets) == 1:
                return bind(
                    opts, lambda o: re.sub(r"^pc\s*=?\s*", "", o) in targets, proof
                )
    mask = re.search(r"active mask for instruction (\w+)", q) or re.search(
        r"pc\s*=?\s*([a-z])(?=时|处|的|\s|[,?])", q
    )
    if mask and mask[1] in masks:
        active = masks[mask[1]]
        if "threadidx.x" in q and "活跃" in q and "掩码" not in q:
            if len(active) == 1:
                return numeric(
                    opts,
                    next(iter(active)),
                    f"逐层过滤分支后，{mask[1].upper()} 处仅有线程 {next(iter(active))} 活跃。",
                )
            return
        if not re.search(r"active mask|掩码|mask", q):
            return
        indices = list(range(int(width[1])))
        if re.search(r"(?:lane|thread)\s*0 (?:on the |is )?right|最低位", s):
            indices.reverse()
        bits = "".join("1" if i in active else "0" for i in indices)
        order = "右" if indices[0] else "左"
        return bind(
            opts,
            lambda o: tight(o) == bits,
            f"分支判定指令用进入该分支前的掩码。{mask[1].upper()} 处活跃线程为 {sorted(active)}。线程 0 在{order}，掩码 {bits}。",
        )
    if (
        "reconvergence pc" in q
        and len(joins) == branches
        and joins <= {o for _, o in opts}
    ):
        return bind(
            opts,
            lambda o: o in joins,
            "每个 if/else 取两路径重新合并的共同后继，得到 "
            + "、".join(t.upper() for t in sorted(joins)),
            multi=True,
        )


def execution(s, q, opts, multi):
    if (
        "occupancy" in q
        and multi
        and re.search(r"(?:highest|maximum|limits?|decided by|决定|限制)", q)
    ):
        resource = r"(?:the )?(?:(?:maximum|total) (?:amount|number) of |amount of )?(?:share(?:d)? memory|registers|blocks|threads|warps) per (?:sm|simt core|multiprocessor)"
        if all(re.fullmatch(resource, o) for _, o in opts):
            return bind(
                opts,
                lambda o: True,
                "每 SM 取线程束、线程、块、寄存器、共享内存所允许的最小驻留块数。寄存器或共享内存不足和线程或块数达上限，均能使新增块无法驻留。",
                True,
            )
    threads = re.search(
        r"each thread needs (\d{1,6}) (\d{1,4})-byte data in shared memory", s
    )
    single = re.search(
        r"each thread needs (\d{1,4})-byte data in registers and shared memory respectively",
        s,
    )
    extra = re.search(
        r"each block needs (\d{1,6}) (\d{1,4})- *byte elements in shared memory", s
    )
    capacity = re.search(r"(\d{1,6}) *kb share(?:d)? memory per simt core", s)
    cap = re.search(r"maximum number of threads is (\d{1,6})", s)
    if (
        (threads or single)
        and extra
        and capacity
        and cap
        and multi
        and "possible block sizes" in q
        and "memory" in q
        and all(re.fullmatch(r"\d{1,5}", o) for _, o in opts)
        and not re.search(
            r"registers per thread|threads per block is|at least \d+ blocks", s
        )
    ):
        unit = int(threads[1]) * int(threads[2]) if threads else int(single[1])
        fixed = int(extra[1]) * int(extra[2])
        if not unit:
            return
        reg_cap = re.search(
            r"total number of (\d{1,4})-byte registers is (\d{1,10})", s
        )
        reg_limit = (
            (int(reg_cap[1]) * int(reg_cap[2])) // unit if single and reg_cap else 1024
        )
        limit = int(capacity[1]) * 1024
        return bind(
            opts,
            lambda o: 0 < int(o) <= min(1024, reg_limit, int(cap[1]))
            and unit * int(o) + fixed <= limit,
            f"仅按题给线程与共享内存约束检查单块可行性，{unit}×T+{fixed} ≤ {limit} 字节。每核最大块数是上限，无需每个候选都同时驻留到上限。",
            True,
        )
    if "simd" in s and "each thread executes a single iteration" in s:
        lanes = re.search(r"a warp .*?consists of (\d{1,4}) threads", s)
        loop = re.search(r"for\(i=0;i<(\d{1,10});i\+\+\)", tight(s))
        if lanes and loop and int(lanes[1]) > 0 and int(loop[1]) > 0:
            n, w = int(loop[1]), int(lanes[1])
            warps = (n + w - 1) // w
            proof = f"按题设每次迭代对应一个线程，{n} = {n//w}×{w} + {n%w}，共 {warps} 个 warp。"
            if "how many active threads" in q:
                return numeric(opts, n, proof)
            if "how many warps" in q and "launched" in q:
                return numeric(opts, warps, proof)
            # One unconditional arithmetic instruction, two dependent conditionals,
            # and three gated assignments. Require separate independent sign inputs.
            shape = (
                r"\{(\w+)\[i\]=(\w+)\[i\]\*(\w+)\[i\];if\(\1\[i\]<0\)\{"
                r"\3\[i\]=\1\[i\]\*\2\[i\];if\(\3\[i\]<0\)\{"
                r"\1\[i\]=\1\[i\][+-]\d+;\}\1\[i\]=\1\[i\][+-]\d+;\}\}"
            )
            body = re.search(shape, tight(s))
            if (
                "minimum" in q
                and "6 instructions" in s
                and body
                and len(set(body.groups())) == 3
            ):
                return numeric(
                    opts,
                    Fraction(2 * n + 4 * warps, 6 * w * warps),
                    proof
                    + "每个有效线程都执行前两条。每个 warp 至少让一个线程走到最深分支，即可发射其余四条且只占一个 lane。",
                )
    if (
        ("simt stack" in s or ("warp" in s and "threadidx.x" in s and "//" in s))
        and "if" in s
        and not re.search(
            r"\b(?:return|break|continue|goto)\b|\b(?:switch|for|while)\s*\(", s
        )
    ):
        return simt_paths(s, q, opts)


# Role mapping, not equivalence of physical implementations.
ROLES = {
    "computeunit": {"sm", "streamingmultiprocessor", "multiprocessor"},
    "ndrange": {"grid"},
    "workitem": {"thread"},
    "workgroup": {"threadblock", "block"},
    "clcreatebuffer": {"cudamalloc"},
    "clreleasememobject": {"cudafree"},
    "clenqueuereadbuffer": {"cudamemcpy", "cudamemcpyasync"},
    "clenqueuewritebuffer": {"cudamemcpy", "cudamemcpyasync"},
    "clenqueuefillbuffer": {"cudamemset"},
}
for d, axis in enumerate("xyz"):
    for fn, var in (
        ("local_id", "threadidx"),
        ("local_size", "blockdim"),
        ("group_id", "blockidx"),
        ("num_groups", "griddim"),
    ):
        ROLES[f"get_{fn}({d})"] = {var + "." + axis}
    ROLES[f"get_global_size({d})"] = {
        f"griddim.{axis}*blockdim.{axis}",
        f"blockdim.{axis}*griddim.{axis}",
    }


def compare_cl(q, opts, negative, multi):
    if not ("opencl" in q and "cuda" in q and "compar" in q):
        return
    known = set().union(*ROLES.values()) | {"streamingprocessor", "cudacore", "sp"}
    hits, facts = [], []
    for key, option in opts:
        pair = re.fullmatch(
            r"(?:an? )?(.+?) in opencl is like (?:an? )?(.+?) in cuda\.?", option
        )
        if not pair:
            return
        lhs, rhs = [
            re.sub(r"\(\.*\)$", "", tight(t).replace("-", "")) for t in pair.groups()
        ]
        if lhs not in ROLES or rhs not in known:
            return
        ok = rhs in ROLES[lhs]
        if ok != negative:
            hits.append(key)
        facts.append(
            f"{key} 项，{pair[1]} 对应 {sorted(ROLES[lhs], key=lambda t:(len(t), t))[0]}，类比{'成立' if ok else '不成立'}。"
        )
    if len(hits) == 1 or (hits and multi):
        return "\n".join(facts), "".join(hits)


def separate_material(stem):
    """Also accept material pasted above a labelled question in the same box."""
    if "\n" in stem and len(stem) <= 20000:
        lines = stem.strip().splitlines()
        markers = [
            i
            for i, line in enumerate(lines)
            if re.match(
                r"^\s*(?:[（(](?:单选|多选|单项选择|多项选择)[)）]|(?:问题|提问|question)\s*[:：])",
                line,
                re.I,
            )
        ]
        if len(markers) == 1 and markers[0] > 0:
            block = "\n".join(lines[: markers[0]])
            ask = "\n".join(lines[markers[0] :])
            if (
                len(block) >= 16
                and len(ask.strip()) > 5
                and not re.search(r"[?？]|(?:^|\n)\s*(?:[A-H][.、]|\([A-H]\))\s", block)
            ):
                return block, ask
    return "", stem


# GPU-specific fallback checks from the upstream course_reasoning module.
def unique(pattern, text):
    values = {int(m[1]) for m in re.finditer(pattern, text)}
    return values.pop() if len(values) == 1 else None


def image_grid(s, q, opts):
    if "threadidx.x" not in s or "threadidx.y" not in s or "blockidx.z" in s:
        return
    if re.search(r"grid.stride|每线程处理多个|多像素|第二个元素|转置|transpose", s):
        return
    code = tight(s)
    if not re.search(r"if\(\(*row<m\)*&&\(*col<n\)+\{", code) or code.count("if(") != 1:
        return
    if not all(
        x in code
        for x in (
            "blockidx.x*blockdim.x+threadidx.x",
            "blockidx.y*blockdim.y+threadidx.y",
            "row<m",
            "col<n",
        )
    ):
        return
    h = unique(r"\bm\s*=\s*(\d{1,8})\b", s)
    w = unique(r"\bn\s*=\s*(\d{1,8})\b", s)
    block = re.search(
        r"(\d{1,4})\s*x\s*(\d{1,4})\s*(?:的)?(?:二维)?(?:线程块|array of threads|thread block)",
        s,
    )
    warp = unique(r"warp\s*(?:有|包含|大小为|size\s*(?:of|is|=))\s*(\d{1,3})", s)
    if not block:
        block = re.search(
            r"(?:线程块(?:尺寸|大小)?|blockdim)\s*(?:为|是|=)\s*(\d{1,4})\s*x\s*(\d{1,4})",
            s,
        )
    if not warp:
        warp = unique(
            r"每(?:个)?(?:warp|线程束)\s*(?:包含|为|有)\s*(\d{1,3})", tight(s)
        )
    if not (h and w and block and warp and warp <= 128):
        return
    bx, by = map(int, block.groups())
    size = bx * by
    if not 1 <= size <= 1024:
        return
    nx, ny = (w + bx - 1) // bx, (h + by - 1) // by
    count = nx * ny
    proof = f"宽 {w} 高 {h}，按 x、y 分别向上取整，网格 {nx}×{ny}，共 {count} 块。"
    x = unique(r"blockidx\.x\s*=\s*(\d{1,8})", q)
    y = unique(r"blockidx\.y\s*=\s*(\d{1,8})", q)
    if x is not None and y is not None and "线程" in q:
        if not (x < nx and y < ny):
            return
        cols, rows = min(w - x * bx, bx), min(h - y * by, by)
        active = rows * cols
        idle = bool(re.search(r"无效|不处理|越界", q))
        if not idle and "有效" not in q:
            return
        return numeric(
            opts,
            size - active if idle else active,
            proof
            + f"该块覆盖 {rows} 行、{cols} 列，有效 {active}，无效 {size-active}。",
        )
    if "blockidx." in q or "每块" in q:
        return
    if re.search(r"simd\s*(?:利用率|utilization)", q) and "线程数" in q:
        ratio = Fraction(w * h, count * size)
        return bind(
            opts,
            lambda o: o.endswith("%")
            and number(o[:-1]) == int(ratio * 100 + Fraction(1, 2)),
            proof
            + f"每块 {size} 线程，利用率 {w*h}/{count*size} ≈ {float(ratio):.2%}。",
        )
    if re.search(r"warp|线程束", q) and not re.search(r"有效|活跃|空闲", q):
        total, mixed, _ = warp_stats(w, h, bx, by, warp)
        ans = total
        if re.search("发散|分歧|diverge", q):
            ans = total - mixed if re.search(r"未|不发生|non.diverg", q) else mixed
        return numeric(
            opts,
            ans,
            proof
            + f"每块 {(size+warp-1)//warp} 个 warp，一共 {total} 个，其中 {mixed} 个真假混合。",
        )
    if re.search(r"线程块(?:的)?(?:数量|总数|个数)|多少个?线程块", q):
        return numeric(opts, count, proof)


def residency(s, q, opts, multi):
    # Count explicitly sized words, never treat the SM limits as required usage.
    if not re.search(r"每个?\s*sm", s):
        return
    cap = unique(r"(\d{1,8})\s*个\s*4\s*字节(?:基本存储)?单元", s)
    per = unique(
        r"每个?线程(?:需要|使用|占用)\s*(\d{1,5})\s*个(?:共享内存基本单元|4\s*字节的?共享内存(?:空间|单元))",
        s,
    )
    fixed = unique(
        r"每(?:个?线程)?块(?:另外|额外)?需要(?:额外的?)?\s*(\d{1,6})\s*个基本(?:存储)?单元",
        s,
    )
    max_blocks = unique(r"最多驻留\s*(\d{1,5})\s*个线程块", s)
    max_threads = unique(r"(?:及|最多驻留|最多)\s*(\d{1,7})\s*个线程(?!块)", s)
    regs = unique(r"(\d{1,9})\s*个\s*4\s*字节寄存器", s)
    kb = unique(r"(\d{1,7})\s*(?:kb|kib)\s*共享内存", s)
    if kb and cap and kb * 1024 != cap * 4:
        return
    if (
        not all((cap, per, max_threads, max_blocks, regs))
        or fixed is None
        or fixed >= cap
    ):
        return
    if re.search(r"每线程(?:使用|需要)\s*\d+\s*个寄存器", s):
        return
    limit = min((cap - fixed) // per, max_threads, 1024)
    proof = f"用 4 字节单元计，线程数 T 必须满足 {per}×T+{fixed} ≤ {cap}，单块最多 {limit} 线程。"
    if re.search(r"线程块大小|线程块的大小", q) and "单元" not in q:
        if not all(re.fullmatch(r"\d{1,6}", o) for _, o in opts):
            return
        return bind(opts, lambda o: 0 < int(o) <= limit, proof, multi)
    threads = unique(r"(?:块大小|每块线程数|每块线程数量)\s*(?:为|=|是)\s*(\d{1,5})", s)
    if threads is None:
        choices = re.search(r"候选\s*(\d{1,5}(?:\s*[,、]\s*\d{1,5})+)", s)
        feasible = (
            {int(v) for v in re.findall(r"\d+", choices[1]) if 0 < int(v) <= limit}
            if choices
            else set()
        )
        if len(feasible) != 1:
            return
        threads = feasible.pop()
    if not threads or threads > limit:
        return
    used = threads * per + fixed
    blocks = min(cap // used, max_threads // threads, max_blocks)
    proof += f"选定 {threads} 线程后每块需要 {used} 个单元。"
    if "每个线程" in q and "寄存器" in q and "可能" in q and multi:
        if not all(re.fullmatch(r"\d{1,6}", o) for _, o in opts):
            return
        bound = regs // threads
        return bind(
            opts,
            lambda o: 0 < int(o) <= bound,
            proof
            + f"按题面寄存器总量，单块驻留时每线程至多 {regs}//{threads}={bound} 个。",
            True,
        )
    if "共享内存" in q and "单元" in q and "单块" in q:
        return numeric(opts, used, proof)
    proof += f"驻留块数取 min({cap}//{used}, {max_threads}//{threads}, {max_blocks})={blocks}。"
    if re.search("驻留多少个?线程块|驻留块数|可能的线程块数量", q):
        return numeric(opts, blocks, proof)
    if "占用率" in q and threads % 32 == max_threads % 32 == 0:
        pct = 100 * Fraction(threads * blocks, max_threads)
        return bind(
            opts,
            lambda o: o == f"{float(pct):g}%",
            proof + f"占用率 {blocks}×{threads}/{max_threads}={float(pct):g}%。",
            strict=all(re.fullmatch(r"\d+(\.\d+)?%", o) for _, o in opts),
        )


def convolution_1d(s, q, opts):
    if "卷积" not in s or not _unit_stride(s) or re.search(
        r"二维|跳过|不计|不含|不执行|(?<![a-z0-9_])p\s*\[", s
    ):
        return

    def vector(name):
        m = re.search(
            rf"\b{name}\s*=\s*\{{\s*(-?\d{{1,6}}(?:\s*[,、]\s*-?\d{{1,6}}){{0,255}})\s*\}}",
            s,
        )
        if m:
            return [int(i) for i in re.split("[,、]", m[1])]

    data, mask = vector("n"), vector("m")
    if not data or not mask or len(mask) % 2 == 0 or len(mask) > len(data):
        return
    n, m = len(data), len(mask)
    valid = n - m + 1
    proof = f"信号长 {n}，掩码长 {m}。"
    if "连续" in q and "相同" in q and "有效" in q and "完全" in q and "同尺寸" in q:
        return numeric(
            opts, valid, proof + f"三种模式均包含完全重叠的 {valid} 个输出。"
        )
    modes = {"有效": (valid, 0), "同尺寸": (n, m // 2), "完全": (n + m - 1, m - 1)}
    matches = [mode for mode in modes if mode in q]
    if len(matches) != 1:
        return
    length, pad = modes[matches[0]]
    proof += f"两端各补 {pad} 个，输出长 {length}。"
    if re.search("halo|填充多少|填充.*数量", q) and re.search("单元|格|填充量", q):
        return numeric(opts, pad if re.search(r"每侧|单侧|一侧", q) else 2 * pad, proof)
    if re.search(r"尺寸是多少|长度是多少|的尺寸为", q):
        return numeric(opts, length, proof)
    if ("乘法" in q and "次数" in q) or "多少次乘法" in q:
        return numeric(
            opts, length * m, proof + f"计入补零乘法，{length}×{m}={length*m} 次。"
        )


def triton(s, q, opts):
    if not re.search(r"\btriton\b|\btl\.", s):
        return
    if re.search("改为|禁用|多行|multiple rows|without", q):
        return
    if "softmax" in s and re.search(r"block_size|next_power_of_2", q):
        cols = unique(r"n_cols\s*(?:=|is)\s*(?:n_elements\s*=\s*)?(\d{1,9})", q)
        if (
            cols
            and "next_power_of_2" in s
            and not re.search("smaller|larger|最多|小于", q)
        ):
            size = 1 << (cols - 1).bit_length()
            return numeric(
                opts,
                size,
                f"一块覆盖一整行，{cols} 向上取 2 的幂为 {size}，多余的列用 mask 屏蔽。",
            )
    if "output" in q and "how many times" in q and "tl.arange" in s and "thread" in q:
        size = unique(r"block_size\s*=\s*(\d{1,7})", q)
        warps = unique(r"num_warps\s*=\s*(\d{1,3})", s)
        if (
            warps is None
            and "default" in q
            and "num_warps" in q
            and "num_warps =" not in s
        ):
            warps = 4
        if size and warps and "v100" in s and size % (32 * warps) == 0:
            return numeric(
                opts,
                size // (32 * warps),
                f"每个 program 有 {warps} 个 warp，共 {warps*32} 个线程，完整块平均每线程处理 {size}//{32*warps} 个元素。",
            )
    if "softmax" not in s or not re.search(
        "maximum number of blocks|最多能驻留|最大.*块数", q
    ):
        return
    nwarps = unique(r"num_warps\s*(?:is set as|is|=)\s*(\d{1,3})", q)
    width = unique(r"(\d{1,3}) threads/warp", s)
    wmax = unique(r"(\d{1,4}) warps/sm", s)
    bmax = unique(r"(\d{1,4}) blocks/sm", s)
    if not all((nwarps, width, wmax, bmax)) or nwarps > wmax:
        return
    count = min(bmax, wmax // nwarps)
    proof = f"按 warp 和块数限制，每 SM 最多 min({bmax}, {wmax}//{nwarps})={count} 块。"
    if "maxnreg" in q:
        reg = unique(r"maxnreg[^0-9]{0,110}(\d{1,4})\b", q)
        total = unique(r"(\d{1,8}) 个 32 位寄存器/sm", s)
        if not reg or not total or reg > 255:
            return
        count = min(count, total // (reg * width * nwarps))
        proof += f"按每线程 {reg} 个寄存器计，另受 {total}//({reg}×{width}×{nwarps}) 约束，上限 {count} 块。"
    elif re.search(r"register|shared memory|寄存器|共享内存", q):
        return
    return numeric(opts, count, proof)


def concepts(s, q, opts, multi):
    """Require every option to have a known meaning before making a multi-pick."""

    def classify(positive, negative, proof):
        def verdict(o):
            t = tight(o).rstrip("。.")
            yes = re.fullmatch(positive, t)
            no = re.fullmatch(negative, t)
            if bool(yes) != bool(no):
                return bool(yes)

        if all(verdict(o) is not None for _, o in opts):
            return bind(opts, verdict, proof, multi)

    if "operand collector" in q and "component" in q:
        return classify(
            r"arbit(?:er|rator)s?|register(?:file)?banks?|crossbars?|collectorunits?",
            r"warpschedulers?|(?:l1|l2|data|instruction)cache|dram|tensorcores?|alus?|sm",
            "收集源操作数时，仲裁器协调寄存器分体读取，交叉开关把数据交给收集单元。",
        )
    if re.search(r"tile\s*级|tile.level", q) and re.search(
        "编程语言|programming languages", q
    ):
        return classify(
            r"cutile|triton|tilelang",
            r"python|java|c\+\+|c|fortran",
            "cuTile、Triton 和 TileLang 直接提供 tile 或 block 级抽象。通用宿主语言本身不提供这一抽象。",
        )
    if (
        re.search("programming methods|编程方法", q)
        and "gpu" in s
        and "kernel" in s
        and not re.search("only|仅|层次|high.level|low.level", q)
    ):
        return classify(
            r"ptx|cuda(?:c\+\+)?|sass|triton|opencl|tilelang|hip",
            r"cublas|cudnn|nvdisasm|cuobjdump|nsight(?:compute)?|nvprof|html|sql",
            "可通过 CUDA 等语言、Triton 等 DSL、PTX 中间表示或 SASS 机器指令层次实现 GPU 内核。",
        )
    if (
        re.search(r"tensor\s*core", q)
        and re.search(r"cuda\s*库|libraries", q)
        and not re.search("仅|只|原生|直接|only|特定", q)
    ):
        return classify(
            r"(?:cublas(?:lt)?|cudnn|cutlass|cusparse(?:lt)?|tensorrt)(?:(?:或|/|or)(?:cublas(?:lt)?|cusparse(?:lt)?))?",
            r"nvcc|nvprof|nvlink|nsight|cuobjdump|cudart|ptxas|nvdisasm",
            "矩阵乘、卷积、稀疏运算及推理库可以在硬件、形状和数据类型允许时调用 Tensor Core。编译和检查工具不属于这些算子库。",
        )
    if re.search(r"锁页内存|page.locked|pinned memory", q) and re.search(
        r"目的|用途|作用", q
    ):
        return classify(
            r"(?:从)?(?:设备端?|gpu)直接访问(?:主机端?|cpu)(?:的)?内存|(?:实现|允许|支持)?(?:主机端?和设备端?数据的?)?零(?:中间)?拷贝(?:\(zero-copy\))?|(?:支持|实现)?异步(?:传输|拷贝)",
            r"(?:从)?(?:主机端?|cpu)直接访问(?:设备端?|gpu)(?:的)?内存|以上都不是|增加显存容量",
            "锁页主机内存支持异步 DMA，配合映射可由设备直接访问主机数据，实现零拷贝。它不授权 CPU 直接解引用设备显存。",
        )
    if "寄存器" in q and re.search("优化寄存器|寄存器.*优化", q):
        return classify(
            r"(?:减少|降低)(?:线程块|每线程|每块)(?:使用的)?寄存器(?:总量|数量|用量)|(?:避免|防止|减少)(?:线程的?)?寄存器溢出|复用(?:线程的?)?寄存器|缩短变量生命周期",
            r"线程块(?:使用的)?寄存器总量不超过gpu(?:的)?寄存器总量(?:限制)?|增加寄存器溢出|强制所有变量溢出",
            "复用寄存器、缩短变量生命周期可以降低寄存器压力。受限资源按 SM 或块核算，不能把整张卡的寄存器总数当作单块预算。",
        )
    if re.search(r"cuda\s*编程优化的?(?:方法|手段|方式)", q):
        return classify(
            r"(?:计算(?:kernel|核函数)|访存|内存访问|gpu硬件组成部分的?|原子操作(?:相关)?的?|编译选项)优化|优化(?:计算核函数|访存|寄存器使用|编译选项)(?:,并有效利用cuda性能分析工具)?|减少(?:主机和设备间的数据传输|分支发散)|合并访存|使用性能分析工具",
            r"禁用所有缓存|增加分支发散|频繁分配和释放显存|增加不必要的同步",
            "计算核、数据访问、硬件资源利用、原子争用以及编译和性能分析都是可独立优化的方面。",
        )
    if (
        "t.alloc_" in s
        and re.search("存储|存放|位于", q)
        and "内存" in q
        and not re.search("溢出|spill", q)
    ):
        name = re.search(r"(?:变量\s*)?\b([a-z_]\w*?)\s*(?:存储|存放|位于)", q)
        if name:
            alloc = set(
                re.findall(
                    r"\b" + re.escape(name[1]) + r"\s*=\s*t\.alloc_(fragment|shared)\(",
                    s,
                )
            )
            if len(alloc) == 1:
                target = {"fragment": "寄存器", "shared": "共享内存"}[next(iter(alloc))]
                return bind(
                    opts,
                    lambda o: o == target,
                    f"根据 {name[1]} 的分配表达式判断，fragment 用于寄存器片段，shared 表示共享内存。本变量对应{target}。",
                )


def reason(s, q, opts, multi, negative):
    # This check covers the argument-passing misconception, not arbitrary
    # OpenCL true/false questions, where several statements may be false.
    if negative and not multi and "opencl" in q and "statement" in q:
        matches = [
            k
            for k, o in opts
            if re.search(
                r"(?:input arguments|kernel arguments).*must be passed.*(?:cl|dl)enqueu(?:e)?(?:ndrange)?kernel",
                o,
            )
        ]
        if len(matches) == 1 and all(
            k in matches
            or re.search(r"clcreatebuff|clbuildprogram|__kernel", o)
            and not re.search(r"\b(?:never|not|only|no)\b", o)
            for k, o in opts
        ):
            return (
                "用 clSetKernelArg 绑定参数，入队函数负责配置并提交执行。缓冲区属于 context，物理分配可延后。",
                matches[0],
            )
    if negative or re.search(
        r"\b(?:except|excluding|incorrect|not|false)\b|不正确|不应|不支持|错误的|不包括|不能|不属于",
        q,
    ):
        return
    if multi or "驻留" in q or "单元" in q or "占用率" in q or "线程块大小" in q:
        result = residency(s, q, opts, multi)
        if result:
            return result
    if not multi:
        result = (
            image_grid(s, q, opts) or convolution_1d(s, q, opts) or triton(s, q, opts)
        )
        if result:
            return result
    return concepts(s, q, opts, multi)


def solve(parsed, shared=""):
    if not parsed or not parsed.get("options"):
        return
    stem = parsed["stem"]
    if not shared:
        shared, stem = separate_material(stem)
    q = norm(stem)
    s = norm((shared or "") + "\n" + stem)
    opts = [(o["letter"], norm(o["text"])) for o in parsed["options"]]
    multi = parsed["multiple"]
    if any(len(o) > 1024 for _, o in opts) or len(s) > 20000:
        return
    result = compare_cl(q, opts, parsed["selectFalse"], multi)
    focus = re.split(r"[,?。.]\s+", q.rstrip("?"))[-1]
    if (
        not result
        and not parsed["selectFalse"]
        and not re.search(r"\b(?:except|excluding|not)\b|不考虑|错误的是", focus)
    ):
        if not multi:
            result = (
                matrix(s, opts, (shared or "") + stem)
                or grid(s, q, opts)
                or dim3(s, opts)
                or convolution(s, q, opts)
                or address_claims(s, q, opts)
            )
        result = (
            result
            or memory(s, q, opts, multi)
            or runtime(s, q, opts, multi)
            or execution(s, q, opts, multi)
        )
    if result is None:
        result = reason(s, q, opts, multi, parsed["selectFalse"])
    if result:
        proof, pick = result
        return dict(
            mode="课程验算 · 按题面计算与核对",
            pick=pick,
            answer="【课程验算】\n" + proof + "\n最终答案 " + (pick or "待核对"),
        )
