"""Run python app.py and visit http://127.0.0.1:8765/ (Python 3.10+)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import sys

from corpus import sample
from engine import MODES, answer, parse, train

CASES = list(sample())
MODEL = train()
PAGE = Path(__file__).with_name("index.html").read_bytes()


def solve(data):
    idx = int(data["id"])
    if not 0 <= idx < len(CASES):
        raise ValueError("样例不存在")
    ex = CASES[idx]
    q = data.get("query") or ex.query
    node, links, key = parse(q)
    threshold = float(data.get("threshold", MODEL.threshold))
    if not 0 <= threshold <= 1:
        raise ValueError("阈值超出范围")
    result = answer(q, ex.docs, MODEL, data.get("mode", MODES[-1]), threshold)
    return dict(**result, query=q, start=node, links=links, field=key,
                docs=[vars(d) for d in ex.docs], kind=ex.kind)


class Handler(BaseHTTPRequestHandler):
    def send(self, code, content, mime="application/json"):
        body = content if isinstance(content, bytes) else json.dumps(content).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE, "text/html")
        if self.path == "/cases":
            return self.send(200, dict(modes=MODES, cut=MODEL.threshold,
                                       cases=[(e.kind, e.query.split()[0]) for e in CASES]))
        self.send(404, {})

    def do_POST(self):
        if self.path != "/solve":
            return self.send(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("请求长度无效")
            self.send(200, solve(json.loads(self.rfile.read(size))))
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            self.send(400, {"error": "请检查样例编号、阈值或问题格式，支持一至两个中心关系。"})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv)>1 else 8765
    print(f"PathGuardQA  http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
