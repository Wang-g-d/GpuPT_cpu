"""Small, opt-in reference notes. A match supplies context, never an answer."""
import re

BEST = "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html"
SYNC = "https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html"
BINARY = "https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html"

# Each group must have a match. Keep the references independent of slide IDs,
# choice labels, historical exams and the external course index.
CARDS = {
    "block-tuning": (
        BEST + "#thread-and-block-heuristics",
        (r"\b(?:kernel|threads?|warp|cuda)\b|线程|核函数",
         r"\b(?:block size|threads? per block|threads? in a block|smaller (?:thread )?blocks)\b|线程块",
         r"performance|heuristic|guideline|tuning|recommend|best practice|性能|建议"),
        "For CUDA launch tuning, test warp-aligned block sizes, often starting at 128–256 "
        "threads. A 64-thread lower guideline assumes multiple concurrent blocks on the SM. "
        "Several small blocks can hide latency around barriers. These are performance "
        "heuristics, not hardware restrictions. Minimize unnecessary host-device transfers."
    ),
    "optimization": (
        BEST + "#occupancy",
        (r"occupancy|active warps|占用率|驻留率",
         r"\b(?:goal|objective|optimi[sz]ation|performance|faster)\b|性能|优化|目标"),
        "For a fixed correct workload, measure performance by elapsed execution time or "
        "useful throughput. Occupancy is a resource utilization metric. Higher occupancy "
        "can help hide latency, but register pressure, spills and available instruction "
        "parallelism can make a lower-occupancy kernel faster."
    ),
    "pageable-transfer": (
        SYNC,
        (r"\b(?:pageable|pinned|page[- ]?locked)\b|锁页|分页",
         r"\b(?:dma|host|transfer|cudamemcpy\w*)\b|传输"),
        "The usual pageable host-to-device transfer path may stage data in a page-locked "
        "buffer before DMA. API return, staging, and device completion are distinct events. "
        "Pinned host allocations use cudaMallocHost or cudaHostAlloc, while cudaMalloc "
        "allocates device memory. An Async suffix alone does not guarantee overlap."
    ),
    "cuda-binary": (
        BINARY + "#what-is-a-cuda-binary",
        (r"\b(?:cubin|elf)\b", r"\b(?:cuda|ptx|nvcc|cubin)\b"),
        "A cubin is a CUDA device binary in an ELF container. It holds GPU machine code "
        "and may carry other sections for symbols, relocations and debugging metadata. "
        "PTX is a separate intermediate representation."
    ),
}


def references(q):
    if q.kind == "variable":
        return []
    text = q.bare.lower()
    return [(name, note) for name, (_, requirements, note) in CARDS.items()
            if all(re.search(pattern, text) for pattern in requirements)]
