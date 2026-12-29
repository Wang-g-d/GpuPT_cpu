"""Fetch the pinned GGUF and, optionally, a Windows x64 CPU or CUDA server."""

import argparse
import hashlib
import http.client
import os
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PureWindowsPath


MODEL_NAME = "Qwen3.5-4B-Q4_K_M.gguf"
MODEL_SIZE = 2_740_937_888
MODEL_SHA256 = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
MODEL_URL = (
    "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/"
    "e87f176479d0855a907a41277aca2f8ee7a09523/" + MODEL_NAME
)
DEFAULT_MODEL = Path("models") / MODEL_NAME
RELEASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13409/"
WINDOWS_ASSETS = {
    "llama-b13409-bin-win-cuda-12.4-x64.zip": "bca96a6734b4a03e6229bc773047752a70a337951311450c339402c9fee24fba",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
}
WINDOWS_CPU_ASSETS = {
    "llama-b13409-bin-win-cpu-x64.zip": "ad24386308a83f5c28ecb31343afad4c801374958711b6633c139774f0dee8db",
}
CHUNK = 1024 * 1024


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _check(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path}, expected {size} bytes")
    if _sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}, expected {expected}")


def verify_model(path=DEFAULT_MODEL):
    """Verify local GGUF bytes without network access or filesystem changes."""
    _check(Path(path), MODEL_SHA256, MODEL_SIZE)


def _publish(src, dest):
    # Refuse a racing writer too. POSIX rename would silently overwrite dest.
    if os.name == "nt":
        src.rename(dest)
    else:
        os.link(src, dest)
        src.unlink()


def _download(url, dest, expected, size=None):
    if dest.exists() or dest.is_symlink():
        _check(dest, expected, size)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.{expected[:12]}.part")
    if part.is_symlink() or (
        part.exists() and (not part.is_file() or part.stat().st_nlink > 1)
    ):
        raise ValueError(f"Unsafe partial file {part}")
    offset = part.stat().st_size if part.exists() else 0
    if offset and (size is None or offset >= size) and _sha256(part) == expected:
        _publish(part, dest)
        return

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    print(f"Downloading {dest.name} ...", flush=True)
    with urllib.request.urlopen(request, timeout=90) as response:
        if response.status == 206:
            value = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
            if not match or int(match[1]) != offset:
                raise ValueError(f"Bad Content-Range for {dest.name}: {value}")
            total = int(match[3])
        elif response.status == 200:
            # Some mirrors ignore Range and return the complete file.
            offset = 0
            total = int(response.headers.get("Content-Length", 0))
        else:
            raise ValueError(
                f"Unexpected HTTP status {response.status} for {dest.name}"
            )
        if size and total and total != size:
            raise ValueError(f"Wrong download size for {dest.name}: {total}")
        with part.open("ab" if offset else "wb") as out:
            report_at = offset + 64 * CHUNK
            while chunk := response.read(CHUNK):
                out.write(chunk)
                if out.tell() >= report_at:
                    print(f"  {out.tell() // CHUNK} MiB", flush=True)
                    report_at += 64 * CHUNK
    if part.stat().st_size < (size or total):
        raise ValueError(f"Incomplete download for {dest.name}. Rerun to resume.")
    try:
        _check(part, expected, size)
    except ValueError:
        part.unlink()  # A complete corrupt download cannot be resumed.
        raise
    _publish(part, dest)


def _reject_runtime_link(path):
    # lstat catches Windows directory junctions on Python 3.10 and 3.11 too.
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Refusing runtime link {path}")


def _unpack(archives, directory):
    # All archives are hash-checked first. Flatten only the server, its DLLs
    # and license notices, and check all conflicts before publishing any file.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = {}
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    path = PureWindowsPath(entry.filename)
                    if (
                        path.anchor
                        or ".." in path.parts
                        or ":" in entry.filename
                        or stat.S_ISLNK(entry.external_attr >> 16)
                    ):
                        raise ValueError(f"Unsafe archive entry {entry.filename!r}")
                    key = path.name.lower()
                    if entry.is_dir() or not (
                        key == "llama-server.exe"
                        or key.endswith(".dll")
                        or key.startswith("license")
                    ):
                        continue
                    if (
                        key in staged
                        or re.match(r"(con|prn|aux|nul|com\d|lpt\d)\.", key)
                        or not re.fullmatch(r"[a-z0-9_][a-z0-9_.-]*[a-z0-9_-]", key)
                    ):
                        raise ValueError(
                            f"Duplicate or unsafe archive entry {entry.filename!r}"
                        )
                    src = Path(tmp) / path.name
                    with z.open(entry) as data, src.open("xb") as out:
                        shutil.copyfileobj(data, out, CHUNK)
                    staged[key] = src
        if "llama-server.exe" not in staged:
            raise ValueError("Missing llama-server.exe in Windows archive")
        pending = []
        for src in staged.values():
            dest = directory / src.name
            _reject_runtime_link(dest)
            if dest.exists():
                _check(dest, _sha256(src), src.stat().st_size)
            else:
                pending.append((src, dest))
        for src, dest in pending:
            _publish(src, dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="GGUF file path"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="Only verify the local GGUF"
    )
    mode.add_argument(
        "--windows-cuda",
        action="store_true",
        help="Also install CUDA 12.4 server at runtime/llama-server.exe",
    )
    mode.add_argument(
        "--windows-cpu",
        action="store_true",
        help="Also install CPU server at runtime/cpu/llama-server.exe",
    )
    args = parser.parse_args(argv)
    try:
        if args.verify:
            verify_model(args.model)
        else:
            _download(MODEL_URL, args.model, MODEL_SHA256, MODEL_SIZE)
        print(f"Verified {args.model} SHA256 {MODEL_SHA256}")
        if args.windows_cuda or args.windows_cpu:
            runtime = Path("runtime")
            cache = runtime / ".downloads"
            target = runtime / "cpu" if args.windows_cpu else runtime
            assets = WINDOWS_CPU_ASSETS if args.windows_cpu else WINDOWS_ASSETS
            backend = "CPU" if args.windows_cpu else "CUDA 12.4"
            _reject_runtime_link(runtime)
            _reject_runtime_link(cache)
            _reject_runtime_link(target)
            for name, digest in assets.items():
                _reject_runtime_link(cache / name)
                _download(RELEASE_URL + name, cache / name, digest)
            target.mkdir(exist_ok=True)
            _unpack([cache / name for name in assets], target)
            print(f"Installed {target.as_posix()}/llama-server.exe (b13409, {backend})")
    except (OSError, ValueError, http.client.HTTPException, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
