"""Single-instruction byte footprints and idealized, explicitly shared DRAM bursts.

Counting the sectors touched by a load says nothing about the actual number of
DRAM transfers. The latter calculation has its own, stricter assumptions.
"""

from fractions import Fraction
import re


def sector_profile(first, last, width, offset, stride, sector):
    """Inclusive lane range. All address units are bytes from a sector-aligned base."""
    if (
        not 0 <= first <= last < 32
        or width not in (1, 2, 4, 8, 16)
        or not 1 <= sector <= 4096
        or sector & (sector - 1)
    ):
        raise ValueError("unsupported lane range, word or sector size")
    starts = [offset + stride * lane for lane in range(first, last + 1)]
    if min(starts) < 0:
        raise ValueError("access before the base")
    # Include the entire word, including bytes that spill into the next sector.
    # Repeated bytes from broadcasts or overlapping words only count once.
    touched = {start + j for start in starts for j in range(width)}
    count = len({address // sector for address in touched})
    return dict(
        first_lane=first, last_lane=last, word_bytes=width, offset=offset,
        stride_bytes=stride, sector_bytes=sector, sectors=count,
        total_bytes=count * sector, unique_bytes=len(touched),
        last_offset=starts[-1], percent=100 * len(touched) // (count * sector),
    )


_LOAD = (
    r"from (?:a|an) (\d{1,9})[ -]byte[ -]aligned base,\s*"
    r"lanes? (\d{1,2}) (?:through|to) (\d{1,2}) (?:read|load) one "
    r"(\d{1,2})[ -]byte global(?: memory)? word each at byte offset "
    r"([0-9 +*\-lane]{1,64})\.\s*"
    r"(?:count|how many) (?:distinct|different) aligned (\d{1,4})[ -]byte "
    r"sectors(?: are (?:touched|accessed))?[.?]\s*(.*)"
)
_LOAD_ZH = (
    r"基址按\s*(\d{1,9})\s*字节对齐,\s*lane\s*(\d{1,2})\s*[到至]\s*(\d{1,2})\s*"
    r"各读取一个\s*(\d{1,2})\s*字节的全局内存字,\s*字节偏移为\s*"
    r"([0-9 +*\-lane]{1,64})\.\s*按\s*(\d{1,4})\s*字节对齐的扇区统计,\s*(.*)"
)
_TARGETS = {
    "distinct sectors": "sectors",
    "total sector bytes": "total_bytes",
    "byte offset of final active lane": "last_offset",
    "useful percentage rounded down": "percent",
    "unique bytes": "unique_bytes",
    "共访问多少个不同扇区": "sectors",
    "扇区总字节数": "total_bytes",
    "最后一个活跃lane的字节偏移": "last_offset",
    "有效字节百分比向下取整": "percent",
}


def _affine(expr):
    # Only literal offsets or the two spellings of constant + stride * lane.
    m = re.fullmatch(r"(\d{1,9})(?: *([+-]) *(\d{1,9}) *\* *lane)?", expr)
    if m:
        return int(m[1]), (-1 if m[2] == "-" else 1) * int(m[3] or 0)
    m = re.fullmatch(r"(\d{1,9}) *\* *lane(?: *\+ *(\d{1,9}))?", expr)
    if m:
        return int(m[2] or 0), int(m[1])


def _sector(stem):
    match = re.fullmatch(_LOAD, stem) or re.fullmatch(_LOAD_ZH, stem)
    if not match:
        return None
    alignment, first, last, width = map(int, match.groups()[:4])
    expr, sector, question = match[5].strip(), int(match[6]), match[7].rstrip(".?")
    affine = _affine(expr)
    if not affine or not alignment or not sector or alignment % sector:
        return None
    if question:
        question = re.sub(
            r"^(?:what is the value for |select the correct result for: |find (?:the )?)",
            "", question,
        ).strip('"')
    target = _TARGETS.get(question or "distinct sectors")
    if not target:
        return None
    fields = sector_profile(first, last, width, *affine, sector)
    if target == "percent" and fields["unique_bytes"] != width * (last - first + 1):
        # "Useful" could mean unique or requested bytes for overlapping reads.
        return None
    reason = (
        f"Start(lane) = {affine[0]} + ({affine[1]}) × lane bytes. "
        f"Group every byte of each {width}-byte word by floor(address/{sector}). "
        f"{fields['sectors']} distinct sectors cover {fields['total_bytes']} bytes "
        f"for {fields['unique_bytes']} unique bytes."
    )
    return target, fields[target], fields, reason


_READ = re.compile(
    r"__global__ (?:void )?(?P<name>[A-Za-z_]\w*)\(\) *\{ *"
    r"int (?P<idx>[A-Za-z_]\w*) *= *(?:(?P<step>\d{1,6}) *\* *)?"
    r"blockIdx\.x *\* *blockDim\.x *\+ *threadIdx\.x; *"
    r"(?P<type>float|double|int) [A-Za-z_]\w* *= *"
    r"(?P<array>[A-Za-z_]\w*)\[ *(?P=idx) *\]; *(?:__syncthreads\(\); *)?\}"
)
_UNITS = {"dram burst size": ("B", "bytes"), "peak bandwidth": ("GB/s",)}


def _bandwidth(stem):
    """One contiguous scalar read per thread, aligned independent blocks."""
    # Only recognize a complete, branch-free kernel. Keep identifiers and
    # bandwidth units case sensitive. The surrounding prose can vary.
    prefix, marker, code = stem.partition("__global__")
    read = _READ.match(marker + code)
    if not read:
        return None
    tail = (marker + code)[read.end():].strip()
    if re.search(
        r"\b(?:not|no|except|unless|if|never|without|incorrect|false|untrue|"
        r"cannot|can't|instead|partial|inactive|misaligned|unaligned|figure)\b",
        prefix + tail, re.I,
    ):
        return None
    if not re.search(
        r"\b" + re.escape(read["array"]) + r" is an? " + read["type"]
        + r" array in (?:the )?global memory\b", prefix,
    ):
        return None
    specs = re.findall(
        r"(?i:\b(dr(?:am|ma) burst size|peak bandwidth|warp size|block size)"
        r" *(?:=|of|is) *)(\d{1,6})(?: *(bytes|B|GB/s))?\b", prefix,
    )
    values = {}
    for name, raw, unit in specs:
        name = name.lower().replace("drma", "dram")
        if unit not in _UNITS.get(name, ("",)):
            return None
        if values.setdefault(name, int(raw)) != int(raw):
            return None
    if len(values) != 4 or len(re.findall(r"\b\d+", prefix)) != len(specs):
        return None
    question, _, conditions = tail.partition("?")
    request = re.fullmatch(
        r"(?:what (?:is (?:the )?)?|find (?:the )?)maximum (effective )?throughput"
        r"(?: (?:will \w+(?: \w+)? obtain|\w+(?: \w+)? will obtain|can we achieve))?"
        r"(?: in (?:the )?kernel " + re.escape(read["name"]) + r")?", question, re.I,
    )
    if not request or not re.fullmatch(
        r"(?:assume )?(?:read instructions|loads) are retained, "
        r"(?:initial addresses|block starts) are (?:burst[- ])?aligned, "
        r"adjacent warps (?:can )?share bursts, and sufficient concurrency exists"
        r"(?:; calculate the ideal upper bound)?\.", conditions.strip(), re.I,
    ):
        return None
    burst, peak = values["dram burst size"], values["peak bandwidth"]
    warp, threads = values["warp size"], values["block size"]
    spacing = int(read["step"] or 1)
    useful = threads * (8 if read["type"] == "double" else 4)
    if (
        not 1 <= warp <= 128 or not 1 <= threads <= 1024 or not peak
        or not burst or not spacing or (spacing * useful) % burst
    ):
        return None
    total = ((useful + burst - 1) // burst) * burst
    if total != useful and not request[1]:
        return None  # peak transfer rate and useful throughput differ
    fields = dict(
        peak_GBps=peak, block_threads=threads, warp_size=warp, burst_bytes=burst,
        block_bytes=useful, transferred_bytes=total,
    )
    reason = (
        f"Adjacent warps share aligned bursts. Each block uses {useful} bytes "
        f"in {total // burst} bursts. Ideal useful bandwidth = {peak} × {useful}/{total} GB/s."
    )
    return "bandwidth", Fraction(peak * useful, total), fields, reason


def solve(text: str) -> dict | None:
    if not isinstance(text, str) or len(text) > 24000:
        return None
    parts = re.split(r"(?m)^([A-E])\. *", text)
    letters = "".join(parts[1::2])
    if letters not in ("AB", "ABC", "ABCD", "ABCDE"):
        return None
    stem = re.sub(r"^\[Select one\.\]\s*", "", parts[0].strip())
    stem = re.sub(r"//[^\n]*", "", stem) if "__global__" in stem else stem
    stem = " ".join(stem.split()).translate(str.maketrans("，。？×", ",.?*"))
    try:
        if stem.startswith("["):
            return None
        result = _bandwidth(stem) if "__global__" in stem else _sector(stem.lower())
    except ValueError:
        return None
    if not result:
        return None
    target, value, fields, reason = result
    units = {
        "sectors": r"sectors?|个|个扇区", "percent": "%", "bandwidth": "GB/s",
    }.get(target, r"bytes?|B|字节")
    winners = []
    for letter, option in zip(letters, parts[2::2]):
        m = re.fullmatch(
            r"(\d{1,12}(?:\.\d{1,8})?) *(?:" + units + r")?[.。]?", option.strip()
        )
        if not m:
            return None
        if Fraction(m[1]) == value:
            winners.append(letter)
    if len(winners) == 1:
        fields.update(target=target, value=str(value))
        return dict(
            answer=winners[0], topic="transactions", fields=fields,
            reason=f"{reason} {target} = {value}.",
        )
