"""把本仓库 overlay/ 中的 GPU9-PT 文件安装到 GPU9-Windows 基础包，并同步完整性清单哈希。

用法（Windows，任意 Python 3.10+）：
    python scripts/apply_to_package.py --target "D:\\GPU9-Windows"
    python scripts/apply_to_package.py --target "D:\\GPU9-Windows" --dry-run

会覆盖目标包中的同名文件：
  boot.py, inkling-system/windows_start.py,
  inkling-system/src/{rag_server.py, server.py, gpupt_bridge.py, note_cards.py},
  inkling-system/src/gpupt_core/**, inkling-system/data/official_cards.jsonl, tools/**
其中既有的 4 个文件（boot.py 等）以及 note_cards.py、official_cards.jsonl 会被更新到 support/files.json 的 SHA-256 清单里；
其余新增文件（gpupt_bridge.py、gpupt_core/**、tools/**）不在清单中，不需要哈希。
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "overlay"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path, help="GPU9-Windows 基础包目录")
    parser.add_argument("--dry-run", action="store_true", help="只列出将要复制的文件")
    args = parser.parse_args()
    target = args.target.resolve()
    manifest_path = target / "support" / "files.json"
    if not manifest_path.is_file():
        sys.exit(f"目标不是 GPU9-Windows 基础包（缺少 support/files.json）：{target}")
    if not OVERLAY.is_dir():
        sys.exit(f"找不到 overlay 目录：{OVERLAY}")

    copied = []
    for src in sorted(OVERLAY.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(OVERLAY)
        if "__pycache__" in rel.parts:
            continue
        dst = target / rel
        copied.append(str(rel).replace("\\", "/"))
        if args.dry_run:
            print("[dry-run]", rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    if args.dry_run:
        print(f"共 {len(copied)} 个文件（dry-run，未写入）")
        return

    table = json.loads(manifest_path.read_text("utf-8"))
    updated = []
    for rel in copied:
        if rel in table:
            new_hash = hashlib.sha256((target / rel).read_bytes()).hexdigest()
            if table[rel] != new_hash:
                table[rel] = new_hash
                updated.append(rel)
    manifest_path.write_bytes(json.dumps(table, ensure_ascii=False, indent=1).encode("utf-8"))
    print(f"已复制 {len(copied)} 个文件到 {target}")
    print(f"已更新清单哈希 {len(updated)} 项：{', '.join(updated) if updated else '（无变化）'}")
    print("下一步：在目标包目录运行  .\\python\\python.exe -X utf8 -B .\\boot.py check  然后  .\\boot.py start")


if __name__ == "__main__":
    main()
