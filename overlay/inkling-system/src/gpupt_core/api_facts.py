"""Small verified CUDA Runtime and classic cuBLAS fact sets.

References:
https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html
https://docs.nvidia.com/cuda/cublas/index.html#data-layout

Match complete, unqualified API questions. Never infer an allocator from
a pointer name, infer overlap from a copy direction, or execute CUDA code.
"""
import re

from .protocol import TAGS


_RELEASE = {
    "cudaMalloc": "cudaFree",
    "cudaMallocPitch": "cudaFree",
    "cudaMallocManaged": "cudaFree",
    "cudaMallocAsync": "cudaFree",
    "cudaMallocFromPoolAsync": "cudaFree",
    "cudaMallocHost": "cudaFreeHost",
    "cudaHostAlloc": "cudaFreeHost",
    "cudaMallocArray": "cudaFreeArray",
}
_RELEASE_NAMES = frozenset(_RELEASE.values())
_ASYNC_ALLOC = {"cudaMallocAsync", "cudaMallocFromPoolAsync"}
_CALL = r"(cuda[A-Za-z]+)(?: *\( *\))?"
_CHOICE = r"(?:which|what) (?:of (?:the )?following )?"
_ALLOCATORS = (
    _CHOICE + r"(?:cuda )?(?:api )?(?:functions|calls|allocators|allocation functions) "
    r"(?:(?:allocate|allocated|return) (?:memory|pointers?) "
    r"(?:that |which )?(?:can|may) be (?:freed|released) (?:with|through|by|using|via)"
    r"|(?:are|can be) paired with)"
)
_RELEASER = (
    _CHOICE + r"(?:cuda )?(?:api )?(?:function|call|routine) "
    r"(?:frees|releases|(?:can|should) (?:be used to )?(?:free|release)) "
    r"(?:the )?(?:memory|a pointer|an array|a cuda array) "
    r"(?:allocated|returned) (?:by|with|using|via)"
)


def _api_name(option):
    matched = re.fullmatch(_CALL + r" *[;.]?", option)
    return matched[1] if matched else None


def _allocator(s, options, plural):
    intent = _ALLOCATORS if plural else _RELEASER
    matched = re.fullmatch(rf"(?i:{intent}) {_CALL}", s)
    if not matched:
        return
    api = matched[1]
    names = {k: _api_name(v) for k, v in options.items()}
    if len(set(names.values())) != len(names):
        return
    if plural:
        if api not in _RELEASE_NAMES or not set(names.values()) <= _RELEASE.keys():
            return
        release = api
        selected = [key for key, name in names.items() if _RELEASE[name] == release]
        allocations = [names[key] for key in selected]
    else:
        if api not in _RELEASE or not set(names.values()) <= _RELEASE_NAMES:
            return
        release = _RELEASE[api]
        selected = [key for key, name in names.items() if name == release]
        allocations = [api]
    if not selected:
        return
    reason = f"{release} can release allocations from {', '.join(allocations)}."
    if _ASYNC_ALLOC.intersection(allocations):
        reason += (" For stream-ordered allocations, finish all earlier accesses first. "
                   "cudaFree provides no implicit synchronization for these pointers.")
    return dict(answer="".join(selected), topic="allocation_pair",
                fields=dict(release=release, allocations=allocations), reason=reason)


_DIRECTIONS = {a + "2" + b for a in "HD" for b in "HD"}
_COPY_TYPES = (
    r"(?:types|kinds) of (?:memory )?(?:copies|transfers)|"
    r"(?:(?:memory|data) )?(?:copy|transfer) directions|directions of (?:data )?transfer"
)
_COPY_API = r"(cudaMemcpy(?:Async)?)(?: *\( *\))?"
_DIRECTION_QUESTIONS = (
    rf"(?i:{_CHOICE}(?:{_COPY_TYPES}) can) {_COPY_API} (?i:(?:be used for|support|perform))",
    rf"(?i:{_CHOICE}(?:{_COPY_TYPES}) are supported by) {_COPY_API}",
    rf"(?i:{_CHOICE}(?:{_COPY_TYPES}) does) {_COPY_API} (?i:support)",
    rf"{_COPY_API} *(?:支持|允许)(?:哪些|哪几种)(?:数据|内存)?(?:拷贝|复制|传输)方向",
)


def _direction(text):
    text = text.removesuffix(".")
    if text.upper() in _DIRECTIONS:
        return text.upper()
    match = (re.fullmatch(r"cudaMemcpy(Host|Device)To(Host|Device)", text)
             or re.fullmatch(r"(?:from )?(host|device)(?:[- ]to[- ]| *→ *)(host|device)", text, re.I))
    if match:
        return match[1][0].upper() + "2" + match[2][0].upper()
    cn = re.fullmatch(r"(?:从)?(主机|设备)(?:到|→)(主机|设备)", text)
    if cn:
        return "2".join("H" if item == "主机" else "D" for item in cn.groups())


def _copies(s, options):
    for pattern in _DIRECTION_QUESTIONS:
        m = re.fullmatch(pattern, s)
        if m:
            break
    else:
        return
    directions = {key: _direction(opt) for key, opt in options.items()}
    if len(set(directions.values())) != len(directions) or None in directions.values():
        return
    selected = [key for key, value in directions.items() if value in _DIRECTIONS]
    if selected:
        return dict(
            answer="".join(selected), topic="copy_directions",
            fields=dict(api=m[1], directions=list(directions.values())),
            reason=f"{m[1]} accepts host and device on either side. Supported "
                   "directions alone do not guarantee asynchronous execution or overlap.",
        )


_LAYOUT = r"(?:matrix )?(?:storage (?:order|format|layout)|memory layout|layout)"
_BLAS = r"(?:(?:classic|traditional|standard) )?cublas"
_LAYOUT_QUESTIONS = (
    rf"{_CHOICE}(?:type of )?(?:default )?{_LAYOUT} "
    rf"(?:does {_BLAS} (?:use|assume|require)|(?:requires|is required by|is used by) {_BLAS})"
    r"(?: for (?:dense )?matrices)?(?: by default)?",
    rf"what is the (?:default )?{_LAYOUT} (?:in|of|for) {_BLAS}(?: matrices)?",
    rf"(?:传统|经典)?cublas(?:的矩阵|矩阵)?(?:默认)?(?:使用|采用)(?:什么|哪种)(?:矩阵)?存储(?:顺序|格式|布局)",
)
_LAYOUTS = {
    "column": r"(?:col(?:umn)?[- ]major)(?: (?:order|layout|storage))?|列主序|按列存储",
    "row": r"row[- ]major(?: (?:order|layout|storage))?|行主序|按行存储",
    "diagonal": r"diagonal[- ]major(?: (?:order|layout|storage))?|对角主序",
    "csr": r"csr|compressed (?:sparse )?row(?: storage)?",
    "csc": r"csc|compressed (?:sparse )?column(?: storage)?",
}


def _layout(s, options):
    if not any(re.fullmatch(pattern, s, re.I) for pattern in _LAYOUT_QUESTIONS):
        return
    parsed = {}
    for key, opt in options.items():
        for layout, grammar in _LAYOUTS.items():
            if re.fullmatch(grammar, opt.removesuffix("."), re.I):
                parsed[key] = layout
                break
        else:
            return
    if len(set(parsed.values())) != len(options) or "column" not in parsed.values():
        return
    return dict(answer=next(k for k, v in parsed.items() if v == "column"),
                topic="matrix_storage", fields=dict(api="cuBLAS", layout="column-major"),
                reason="Classic cuBLAS convention for dense matrices is column-major.")


def solve(text):
    if not isinstance(text, str) or len(text) > 4096:
        return
    stem, *parts = re.split(r"(?m)^([A-E])\. +", text)
    if "".join(parts[::2]) not in {"ABC", "ABCD", "ABCDE"}:
        return
    tag = next((t for t in TAGS.values() if stem.startswith(t + " ")), None)
    if not tag:
        return
    s = " ".join(stem[len(tag):].split())
    s = re.sub(r"[?？.。:：]$", "", s).strip()
    options = {k: " ".join(v.split()) for k, v in zip(parts[::2], parts[1::2])}
    plural = tag != TAGS["single"]
    if plural:
        return _copies(s, options) or _allocator(s, options, True)
    return _layout(s, options) or _allocator(s, options, False)
