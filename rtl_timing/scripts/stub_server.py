"""A fake OpenAI-compatible server for free end-to-end tests of the rollout pipeline.

It answers each task with, at random: the reference rewrite, the original unchanged, a broken edit,
or no code. Usage: stub_server.py TASKS.jsonl PORT
"""
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

tasks = [json.loads(l) for l in open(sys.argv[1])]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        task = next((t for t in tasks if t["naive"] in user), None)
        rng = random.Random(hash((user[:200], body.get("seed"))))
        pick = rng.random()
        if task is None or pick < 0.15:
            text = "I could not find a faster structure."
        elif pick < 0.50:
            text = "Approach: reference\n```verilog\n" + task["ref"] + "```"
        elif pick < 0.75:
            text = "Approach: unchanged\n```verilog\n" + task["naive"] + "```"
        else:
            text = "Approach: broken\n```verilog\n" + task["naive"].replace(" + ", " - ", 1).replace(" > ", " < ", 1) + "```"
        out = json.dumps({"choices": [{"message": {"content": text, "reasoning": "thinking..."}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 100, "completion_tokens": rng.randrange(300, 3000)}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


HTTPServer(("127.0.0.1", int(sys.argv[2])), H).serve_forever()
