"""Local training dashboard.

    uv run scripts/dashboard.py            # http://127.0.0.1:8000
    uv run scripts/dashboard.py --port 8080 --runs runs

Reads runs/<name>/{status.json, train.jsonl, log.jsonl, config.json} and the queue runs/queue.json; the page
polls /api/runs and /api/queue every 5 seconds. Standard library only.

runs/queue.json: {"items": [{"run": "run name or none", "title": "what it is", "minutes": 30, "note": "..."}]},
in queue order; the page drops a run from the queue by itself once it has a card and is done.
"""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML = Path(__file__).with_name("dashboard.html")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # the last line may still be being written
    return out


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def bytes_per_token(status: dict | None, config: dict | None) -> float | None:
    """Text bytes per token from the dataset meta.json, to compare runs by amount of text.

    For old runs without status.json, look for data/*-v<vocab>/meta.json.
    """
    candidates = []
    if status and status.get("data"):
        candidates.append(Path(status["data"]) / "meta.json")
    elif config:
        candidates += sorted(Path("data").glob(f"*-v{config['vocab_size']}/meta.json"))
    for path in candidates:
        meta = read_json(path)
        if meta and meta.get("train_bytes_per_token"):
            return meta["train_bytes_per_token"]
    return None


def collect(runs_dir: Path) -> list[dict]:
    runs = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        status, log = read_json(d / "status.json"), read_jsonl(d / "log.jsonl")
        # micro-qwen4: decay-branch evaluations are separate points, not part of the main curve
        evals = [e for e in log if e.get("kind") != "branch"]
        branches = [e for e in log if e.get("kind") == "branch"]
        if status is None and not evals:
            continue
        config = read_json(d / "config.json")
        runs.append({
            "name": d.name,
            "status": status,
            "config": config,
            "bytes_per_token": bytes_per_token(status, config),
            "train": read_jsonl(d / "train.jsonl"),
            "evals": evals,
            "branches": branches,
            "eval": read_json(d / "eval.json"),  # detailed evaluation from scripts/evaluate.py
            "mtime": max(f.stat().st_mtime for f in d.iterdir()),
        })
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    def _finite(x):
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, dict):
            return {k: _finite(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_finite(v) for v in x]
        return x

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/runs":
                data = collect(args.runs) if args.runs.exists() else []
                # NaN/Infinity (a diverged run) is not valid JSON: the browser would fail to parse the whole response
                self._send(json.dumps(_finite(data)).encode(), "application/json")
            elif self.path == "/api/queue":
                q = read_json(args.runs / "queue.json") or {"items": []}
                self._send(json.dumps(_finite(q)).encode(), "application/json")
            elif self.path in ("/", "/index.html"):
                self._send(HTML.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    print(f"dashboard: http://{args.host}:{args.port}  (runs: {args.runs.resolve()})")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
