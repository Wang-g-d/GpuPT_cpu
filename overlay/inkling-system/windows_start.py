"""Standalone launcher. No installers, remote providers, or runtime downloads."""
from pathlib import Path
import ctypes
import hashlib
import http.client
import json
import os
import sys
import traceback

ROOT = Path(__file__).resolve().parent
# The embedded interpreter is shared. Always import this instance's application first.
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
Q9 = '--qwen9' in sys.argv
LOG = ROOT.parent / "support" / "inkling_eval" / ("qwen9_startup.log" if Q9 else "startup.log")
if '--port' not in sys.argv:
    sys.argv.extend(['--port', '17651' if Q9 else '17650'])
HEADLESS = "--no-browser" in sys.argv
os.chdir(ROOT)
os.environ.update(
    GPU_KB_OFFLINE_ONLY="1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
    GPU_KB_USE_CALC_TOOL="0", GPU_KB_MULTI_4TF="0", GPU_KB_CTX="8192", GPU_KB_PROC_MODE="auto", GPU_KB_MULTI_AUDIT="1", GPU_WINDOWS_PRELOAD="1",
    GPU_KB_USE_GPU="0",  # GPU9-PT：本版本固定纯 CPU 推理，不探测显卡
    GPU9_PT_REVIEW=os.environ.get("GPU9_PT_REVIEW", "1"),
    GPU9_PT_PROFILE=os.environ.get("GPU9_PT_PROFILE", "cpu"),
    LLAMA_ARG_CACHE_RAM="512", OPENBLAS_NUM_THREADS="2",
)
os.environ.pop("LLAMA_SERVER_PATH", None)
if "--restore" not in sys.argv:
    os.environ.pop("GPU_COURSE_TRANSFER", None)


def running_port():
    instance = hashlib.sha256(os.path.normcase(str(ROOT)).encode()).hexdigest()[:20]
    for port in [int(sys.argv[sys.argv.index('--port') + 1])]:
        h = http.client.HTTPConnection("127.0.0.1", port, timeout=0.35)
        try:
            h.request("GET", "/api/info")
            reply = h.getresponse()
            if reply.status == 200:
                data = json.loads(reply.read(128 * 1024))
                if data.get("app") == "gpu-local-course" and data.get("instance") == instance:
                    return port
        except (OSError, ValueError, http.client.HTTPException, AttributeError):
            pass
        finally:
            h.close()


def start():
    if "--stop" in sys.argv:
        port = running_port()
        if port:
            h = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
            try:
                h.request("POST", "/api/stop", b"{}", {"Content-Type":"application/json"})
                if h.getresponse().status != 200:
                    raise RuntimeError("请在网页点击“退出服务”。")
            finally:
                h.close()
        return
    if sys.stdout is None or sys.stderr is None:
        LOG.parent.mkdir(parents=True,exist_ok=True)
        sys.stderr = sys.stdout = LOG.open("a", encoding="utf8", buffering=1)
    import rag_server
    import build_rag
    import engine
    import windows_ocr
    if not engine.has_model(engine.size) or not rag_server.inkling_local.vision_ready():
        raise RuntimeError(engine.model_name+" 或视觉文件不完整，请检查 models 目录。请运行 01-首次联网部署.cmd。")
    if not build_rag.EMB_MODEL.is_file():
        raise RuntimeError("缺少检索模型，请检查 models\\embeddings 目录。")
    if not (ROOT / "models/runtime-vulkan/llama-server.exe").is_file():
        raise RuntimeError("本地推理引擎缺失，请检查 models\\runtime-vulkan 目录。")
    # The upstream server checks existing instances before opening another page.
    rag_server.main()


if __name__ == "__main__":
    try:
        start()
    except Exception as exc:
        if HEADLESS:
            raise
        if sys.stderr is not None:
            traceback.print_exc()
        ctypes.windll.user32.MessageBoxW(0, str(exc)[:350], "GPU 架构与编程 · 离线助手", 16)
        sys.exit(1)
