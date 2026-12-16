#!/usr/bin/env python3
"""Tiny local webhook around the agent loop in agents.py (standard library only).

Start:  python3 webhook_agent.py
Call:   curl -X POST http://localhost:8080/trigger \
             -H "Content-Type: application/json" \
             -d '{"task": "What is 12 * (3 + 4)?"}'
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from agents import run_agent, MAX_STEPS

HOST = "127.0.0.1"
PORT = 8080
PATH = "/trigger"


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != PATH:
            self._send_json(404, {"error": f"Not found. Use POST {PATH}"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, {"error": "Request body is missing"})
            return

        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Body is not valid JSON"})
            return

        task = data.get("task") if isinstance(data, dict) else None
        if not isinstance(task, str) or not task.strip():
            self._send_json(400, {"error": "JSON body needs a non-empty 'task' field"})
            return

        print(f"\n=== TASK: {task.strip()} ===")
        try:
            answer = run_agent(task.strip())
        except Exception as exc:
            print(f"Agent error: {type(exc).__name__}: {exc}")
            self._send_json(500, {"error": f"Agent failed: {type(exc).__name__}: {exc}"})
            return

        if answer is None:
            self._send_json(200, {
                "answer": None,
                "note": f"No final answer after {MAX_STEPS} steps",
            })
            return

        self._send_json(200, {"answer": answer})

    def do_GET(self):
        self._send_json(405, {"error": f"Use POST {PATH}"})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = HTTPServer((HOST, PORT), Handler)
    print(f"Webhook agent listening. Send POST requests to: http://localhost:{PORT}{PATH}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
