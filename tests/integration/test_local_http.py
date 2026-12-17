"""Use actual NOOA clients with a loopback provider and throwaway credentials."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml


def test_fixed_over_http(tmp_path):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/systemone"):
                name, question = next(iter(request["questions"].items()))
                received.append(name)
                if name == "accept":
                    answer = {"noul": 0.9}
                else:
                    option = next(iter(question["criteria"]))
                    answer = {
                        "choice": option,
                        "probabilities": {option: 1.0},
                        "confidence": 1.0,
                    }
                response = {
                    "model": request["model"],
                    "answers": {name: answer},
                    "usage": {"input_tokens": 10},
                }
            else:
                received.append("chat")
                prompt = request["messages"][-1]["content"]
                if "professional Python programmer" in prompt:
                    text = "def solve(): return 4"
                elif "solution_letter" in prompt:
                    text = "<solution_letter>A</solution_letter>"
                else:
                    text = "3"
                response = {
                    "id": "local",
                    "object": "chat.completion",
                    "created": 1,
                    "model": request["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 2,
                        "total_tokens": 14,
                    },
                }
            payload = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        endpoint = f"http://127.0.0.1:{http.server_port}"
        config = yaml.safe_load(Path(".nooa/llm_config.yaml").read_text())
        for role, settings in config["models"].items():
            if role == "jev":
                settings["endpoint"] = endpoint + "/systemone"
            else:
                settings["api_base"] = endpoint + "/v1"
        file = tmp_path / "llm_config.yaml"
        file.write_text(yaml.safe_dump(config))
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jev_aflow.cli",
                    "fixed",
                    "gsm8k",
                    "--limit",
                    "1",
                ],
                cwd=tmp_path,
                check=True,
                timeout=40,
                env={
                    "PATH": os.environ["PATH"],
                    "HOME": str(tmp_path),
                    "NEMO_OO_LLM_CONFIG": str(file),
                    "OPENCODE_API_KEY": "local-chat",
                    "JEV_API_KEY": "local-jev",
                    "NO_PROXY": "127.0.0.1",
                    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                },
            )
        finally:
            http.shutdown()
    assert sorted(received) == sorted(["chat"] * 4 + ["accept", "route", "best"])
    summary = json.loads(
        (tmp_path / "runs/main/gsm8k/seed_0/fixed/validate/summary.json").read_text()
    )
    assert summary["actual"]["input_tokens"] == 78
    assert summary["actual"]["output_tokens"] == 8
