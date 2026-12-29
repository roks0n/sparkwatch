"""A stand-in vLLM server: its generation counter grows at a fixed rate.
Usage: fake_vllm.py <port> <tok_per_s> [model_id]"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "/root/.cache/huggingface/hub/models--acme--Tiny-7B/snapshots/5d1c0ffee"
CONTEXT = 32768


def serve(port: int, rate: float, model_id: str = MODEL_ID):
    start = time.time()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": model_id, "max_model_len": CONTEXT}]})
            elif self.path == "/metrics":
                tokens = int(rate * (time.time() - start))
                body = "\n".join([
                    "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
                    f'vllm:generation_tokens_total{{engine="0",model_name="tiny"}} {tokens}',
                    'vllm:num_requests_running{engine="0",model_name="tiny"} 3',
                    'vllm:num_requests_waiting{engine="0",model_name="tiny"} 0',
                    "process_cpu_seconds_total 1.0",
                ]) + "\n"
            else:
                self.send_error(404)
                return
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else MODEL_ID)
