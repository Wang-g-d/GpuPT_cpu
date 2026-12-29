"""GPU9-PT 评测入口：通过本机 HTTP 接口逐题评测，记录答案与耗时。

数据与计分口径来自 GpuPT resources/evaluation（uid/kind/q/gold，完整选项集合匹配）。
用法（在 GPU9-PT 根目录，服务已启动）：
  python tools/bench_gpu9_http.py --input tools/eval/exam171/benchmark.jsonl --output tools/runs/exam171.jsonl --port 17652 --resume
输出：逐题 JSONL（可续跑）+ 同目录同名 .summary.json + 终端汇总。
"""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

FINAL = __import__("re").compile(r"最终答案[ \t:：]*([A-H]+)")


def _request(base, path, payload=None, timeout=300):
    if payload is None:
        return json.loads(urllib.request.urlopen(base + path, timeout=timeout).read())
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def letters_of(text):
    hits = FINAL.findall(text or "")
    return "".join(sorted(set(hits[-1]))) if hits else ""


def run(base, input_path, output, resume):
    done = set()
    if resume and output.exists():
        done = {json.loads(l)["uid"] for l in output.read_text(encoding="utf-8").splitlines() if l.strip()}
    items = [json.loads(l) for l in Path(input_path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    rows = []
    with output.open("a", encoding="utf-8") as fh:
        for n, it in enumerate(items, 1):
            uid = it["uid"]
            if uid in done:
                continue
            gold = "".join(sorted(set(it["gold"].strip().upper())))
            t0 = time.time()
            ans, err, server_s, route = "", "", None, ""
            try:
                r = _request(base, "/api/tasks", {"q": it["q"], "c": 0, "offline": True, "detail": "auto"})
                if "direct" in r:
                    route = "direct:" + str(r["direct"].get("mode", ""))
                    ans = letters_of(r["direct"].get("answer", ""))
                else:
                    tid = r["item"]["id"]
                    while True:
                        if time.time() - t0 > 1800:
                            raise TimeoutError("task timeout")
                        item = (_request(base, "/api/tasks?id=" + tid, timeout=30) or {}).get("item") or {}
                        if item.get("state") in ("done", "failed", "cancelled"):
                            break
                        time.sleep(0.5)
                    route = str(item.get("route", ""))
                    server_s = item.get("seconds")
                    if item.get("state") == "done":
                        ans = letters_of(item.get("answer", ""))
                    else:
                        err = item.get("error") or item.get("state")
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            wall = round(time.time() - t0, 3)
            row = dict(uid=uid, kind=it.get("kind"), gold=gold, answer=ans,
                       correct=ans == gold, seconds=wall, server_seconds=server_s,
                       route=route, error=err)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{n}/{len(items)}] {uid} gold={gold} pred={ans or '?'} "
                  f"{'OK ' if ans == gold else 'MISS'} {wall:.1f}s {route} {err}", flush=True)
    rows = [json.loads(l) for l in output.read_text(encoding="utf-8").splitlines() if l.strip()]
    return summarize(rows, output)


def summarize(rows, output):
    # 同一 uid 只按最后一次记录计分，避免续跑重复。
    latest = {r["uid"]: r for r in rows}
    rows = list(latest.values())
    n = len(rows)
    if not n:
        return {}
    hits = sum(bool(r["correct"]) for r in rows)
    times = sorted(r["seconds"] for r in rows)
    rule = [r for r in rows if str(r.get("route", "")).startswith("direct:")]
    model = [r for r in rows if not str(r.get("route", "")).startswith("direct:")]
    kinds = {}
    for k in ("single", "multi", "variable"):
        sub = [r for r in rows if r.get("kind") == k]
        if sub:
            kinds[k] = dict(n=len(sub), hits=sum(bool(r["correct"]) for r in sub))
    mt = [r["seconds"] for r in model]
    summary = dict(
        n=n, hits=hits, accuracy_pct=round(100 * hits / n, 2), kinds=kinds,
        rule_direct=len(rule), rule_direct_hits=sum(bool(r["correct"]) for r in rule),
        model_n=len(model),
        model_mean_seconds=round(statistics.mean(mt), 2) if mt else None,
        model_median_seconds=round(statistics.median(mt), 2) if mt else None,
        model_p90_seconds=round(mt[max(0, int(0.9 * len(mt)) - 1)], 2) if mt else None,
        mean_seconds=round(statistics.mean(times), 2),
        median_seconds=round(statistics.median(times), 2),
        total_seconds=round(sum(times), 1),
        errors=sum(1 for r in rows if r.get("error")),
    )
    out = dict(summary, output=str(output))
    Path(str(output) + ".summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:17652")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.base, args.input, args.output, args.resume)


if __name__ == "__main__":
    main()
