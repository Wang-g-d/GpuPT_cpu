"""Portable Windows launcher. setup is the only command that downloads files."""
import argparse
import ctypes
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
APP=ROOT/"inkling-system"
PY=ROOT/"python/python.exe"
PYW=PY.with_name("pythonw.exe")
ENTRY=APP/"windows_start.py"
sys.path.insert(0,str(ROOT))
import ocr_assets
from fetch_models import MODELS

def log(s):
    if sys.stdout is not None:
        print(s,flush=True)

def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh,"sha256").hexdigest()

def environment():
    if os.name!="nt" or sys.maxsize<2**32:
        raise RuntimeError("此版本适用于 Windows x64。")
    for file in [PY,PYW,ENTRY,APP/"models/runtime-vulkan/llama-server.exe", APP/"data/knowledge.sqlite3",
                 ROOT/"support/tesseract/tesseract.exe",APP/"app/main.js"]:
        if not file.is_file():
            raise RuntimeError(f"缺少 {file.relative_to(ROOT)}，请将整个压缩包全部解压后重试。")
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x8000)
    for name in ["msvcp140.dll","msvcp140_1.dll","vcruntime140.dll","vcruntime140_1.dll"]:
        try:
            ctypes.WinDLL(name)
        except OSError:
            raise RuntimeError(f"Windows 缺少 {name}。请从微软安装 Visual C++ x64 运行库后重试。\nhttps://aka.ms/vs/17/release/vc_redist.x64.exe") from None

def manifest():
    table=json.loads((ROOT/"support/files.json").read_text("utf-8"))
    for path,expected in table.items():
        file=ROOT/path
        if not file.is_file() or sha(file)!=expected:
            raise RuntimeError("文件缺失或与发布版不同，请检查或重新解压  "+path)
    log(f"压缩包内的 {len(table)} 个程序及资料文件已通过校验。")

def missing():
    todo=[]
    for model in MODELS:
        path=ROOT/model["path"]
        if not path.is_file() or path.stat().st_size!=model["size"]:
            todo.append(model["path"])
    todo+=[a[0] for a in ocr_assets.ASSETS if not ocr_assets.valid(a,full=False)]
    return todo

def require_weights():
    todo=missing()
    if todo:
        raise RuntimeError(f"有 {len(todo)} 个模型文件尚未就绪。请联网运行“01-首次联网部署.cmd”。\n"+"\n".join(todo))

def models(*args):
    result=subprocess.run([str(PY),"-X","utf8","-B",str(ROOT/"fetch_models.py"),*args],cwd=ROOT)
    if result.returncode:
        raise RuntimeError("模型准备未完成。可以重新运行首次部署，或按 Codex部署.md 选择下载源并校验。")

def setup(source):
    manifest()
    space=shutil.disk_usage(ROOT).free
    log(f"当前磁盘剩余 {space/10**9:.1f} GB。首次完整下载约 7.26 GB，请为模型和运行文件预留 10 GB。")
    log("本步骤联机下载模型。OCR 来自 PyPI、GitHub 或 jsDelivr。大模型使用所选下载源。")
    log("中断后可再次运行，大模型会尝试续传。模型就绪后可使用 02 离线启动。")
    ocr_assets.setup()
    models("--source",source)
    require_weights()

def check():
    manifest()
    require_weights()
    models("--check")
    for item in ocr_assets.ASSETS:
        if not ocr_assets.valid(item):
            raise RuntimeError("OCR 权重损坏，请重新运行首次部署  "+item[0])
    from windows_ocr.page import read_page
    from windows_ocr.english import TESS
    import onnxruntime, cv2, numpy, rapidocr_onnxruntime, PIL
    import base64
    engine=APP/"models/runtime-vulkan/llama-server.exe"
    for exe,args in [(engine,["--version"]),(TESS,["--list-langs"])]:
        out=subprocess.run([str(exe),*args],cwd=exe.parent,env=dict(os.environ,TESSDATA_PREFIX="tessdata"),
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=40,creationflags=subprocess.CREATE_NO_WINDOW)
        if out.returncode or exe==TESS and b"eng" not in out.stdout:
            raise RuntimeError(f"{exe.name} 自检失败，请检查运行库和解压目录。")
    import windows_ocr
    url="data:image/png;base64,"+base64.b64encode((ROOT/"support/sample.png").read_bytes()).decode("ascii")
    text=windows_ocr.recognize(url)
    if "warp" not in text.lower() or "32" not in text:
        raise RuntimeError("OCR 样题未识别到 warp 和 32，请核对 OCR 依赖。")
    log("模型、便携运行库、推理程序及 OCR 样题已通过本机检查。此项未执行模型生成。")

def instance_port():
    """Reuse only the copy launched from this folder. Do not send data to other local apps."""
    identity=hashlib.sha256(os.path.normcase(str(APP.resolve())).encode()).hexdigest()[:20]
    free=None
    for port in range(17651,17660):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            try:
                sock.bind(("127.0.0.1",port))
                if free is None:
                    free=port
                continue
            except OSError:
                pass
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=.65)
        try:
            conn.request("GET","/api/info")
            res=conn.getresponse()
            if res.status==200:
                info=json.loads(res.read(128*1024))
                if (isinstance(info,dict) and info.get("app")=="gpu-local-course" and
                    info.get("instance")==identity and info.get("size")=="9B" and info.get("online") is False):
                    return port,True
        except (OSError,ValueError,http.client.HTTPException):
            pass
        finally:
            conn.close()
    return free,False

def start(action):
    if action!="stop":
        require_weights()
    port,running=instance_port()
    if action=="stop":
        if running:
            subprocess.run([str(PY),"-X","utf8","-B",str(ENTRY),"--qwen9","--stop","--no-browser","--port",str(port)],
                           cwd=APP,check=True,timeout=18)
        else:
            log("当前目录的助手未运行。")
        return
    if not port:
        raise RuntimeError("本机 17651 至 17659 端口均不可用。")
    if running:
        if action=="cpu":
            raise RuntimeError("请先在当前助手里点击“退出服务”，再启动 CPU 模式。")
        os.startfile(f"http://127.0.0.1:{port}/")
        return
    (ROOT/"support/inkling_eval").mkdir(parents=True,exist_ok=True)
    args=[str(PYW),"-X","utf8","-B",str(ENTRY),"--qwen9","--port",str(port)]
    if action=="cpu":
        args.append("--cpu")
    log(f"正在打开 http://127.0.0.1:{port}/ ，首次加载请等页面显示就绪。")
    subprocess.Popen(args,cwd=APP,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)

def shortcut(destination=None):
    require_weights()
    # WSH resolves a redirected desktop correctly. Do not replace another installation.
    script=r"""
$ErrorActionPreference='Stop'
$base=$env:GPU_PORTABLE_BASE
$desk=if($env:GPU_PORTABLE_DEST){$env:GPU_PORTABLE_DEST}else{[Environment]::GetFolderPath('DesktopDirectory')}
$exe=Join-Path $base 'python\pythonw.exe'
$params='-X utf8 -B "'+(Join-Path $base 'boot.py')+'" start'
$shell=New-Object -ComObject WScript.Shell
foreach($n in 0..30){
    $suffix=if($n){" - $n"}else{""}
    $file=Join-Path $desk ("GPU考试小模型（千问4B-PT）"+$suffix+".lnk")
    $link=$shell.CreateShortcut($file)
    if((Test-Path -LiteralPath $file) -and ($link.TargetPath -ne $exe -or $link.Arguments -ne $params)){continue}
    $link.TargetPath=$exe
    $link.Arguments=$params
    $link.WorkingDirectory=$base
    $link.Description='GPU 架构与编程 · 千问 4B · PT 增强版（纯 CPU 离线）'
    $link.IconLocation=(Join-Path $base 'support\GPU.ico')+',0'
    $link.Save()
    $test=$shell.CreateShortcut($file)
    if($test.TargetPath -ne $exe -or $test.Arguments -ne $params){throw 'Shortcut verification failed'}
    Write-Output $file
    exit 0
}
throw 'No free shortcut name'
"""
    ps=Path(os.environ["SystemRoot"])/"System32/WindowsPowerShell/v1.0/powershell.exe"
    subprocess.run([str(ps),"-NoProfile","-NonInteractive","-Command",script],
       env=dict(os.environ,GPU_PORTABLE_BASE=str(ROOT),GPU_PORTABLE_DEST=str(destination or "")),check=True,timeout=30)
    log("桌面快捷方式已创建。移动整个目录后，请再次运行本步骤。")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["setup","start","cpu","check","shortcut","stop","status"])
    parser.add_argument("--source",choices=["auto","mirror","hf","modelscope"],default="auto")
    parser.add_argument("--no-launch",action="store_true")
    args=parser.parse_args()
    environment()
    if args.action=="setup":
        setup(args.source)
        if not args.no_launch:
            start("start")
    elif args.action=="status":
        manifest()
        require_weights()
        log("本机运行文件和模型大小正常。")
    elif args.action=="check":
        check()
    elif args.action=="shortcut":
        shortcut()
    else:
        start(args.action)

if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("已停止。重新运行首次部署即可继续。")
        sys.exit(130)
    except Exception as exc:
        if sys.stderr is not None:
            print(f"\n操作未完成\n{exc}",file=sys.stderr)
        else:
            ctypes.windll.user32.MessageBoxW(0,str(exc)[:800],"GPU 助手 · 千问 4B PT",16)
        sys.exit(1)
