#!/usr/bin/env python3
"""Localhost runner and telemetry API for the sparse solver dashboard."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT.parent / "viz.html"
LIBRARIES = {
    "v3": ("--cuda-mp-library", "build/libdlp_collect_mp.so"),
    "v4": ("--cuda-mp8-library", "build/libdlp_collect_mp8.so"),
    "v5": ("--cuda-mp16-library", "build/libdlp_collect_mp16.so"),
    "v6": ("--cuda-mp32-library", "build/libdlp_collect_mp32.so"),
    "v7": ("--cuda-mp64-library", "build/libdlp_collect_mp64.so"),
    "v8": ("--cuda-mp128-library", "build/libdlp_collect_mp128.so"),
    "v9": ("--cuda-mp256-library", "build/libdlp_collect_mp256.so"),
}
INTEGER_OPTIONS = {
    "group_order": ("--group-order", 0),
    "bound": ("--bound", 1),
    "large_prime_bound": ("--large-prime-bound", 0),
    "candidates": ("--candidates", 1),
    "batch_size": ("--batch-size", 1),
    "max_pending": ("--max-pending", 1),
    "max_columns": ("--max-columns", 1),
    "max_relations": ("--max-relations", 1),
    "block_width": ("--block-width", 1),
    "seed": ("--seed", 0),
    "large_prime_max_edges": ("--large-prime-max-edges", 1),
    "large_prime_max_vertices": ("--large-prime-max-vertices", 1),
    "large_prime_max_cycle_length": ("--large-prime-max-cycle-length", 1),
    "large_prime_max_factor_steps": ("--large-prime-max-factor-steps", 1),
}
BOOLEAN_OPTIONS = {
    "native_csr": "--native-csr",
    "until_identifiable": "--until-identifiable",
    "filter_singletons": "--filter-singleton-cofactors",
    "large_prime_promote": "--large-prime-promote",
    "collect_only": "--collect-only",
    "use_dag": "--use-dag",
}


def integer(config, key, minimum):
    value = config.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be an integer") from error
    if result < minimum:
        raise ValueError(f"{key} must be at least {minimum}")
    return result


def read_json(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def read_json_lines(path):
    try:
        with open(path) as handle:
            return [json.loads(line) for line in handle if line.strip()][-10000:]
    except (OSError, ValueError):
        return []


class RunManager:
    def __init__(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="compact-viz-")
        self.directory = Path(self.temporary.name)
        self.event_path = self.directory / "events.json"
        self.event_log_path = self.directory / "events.json.jsonl"
        self.graph_path = self.directory / "events.json.graph.json"
        self.output_path = self.directory / "report.json"
        self.stderr_path = self.directory / "stderr.log"
        self.process = None
        self.stderr_handle = None
        self.started = None
        self.lock = threading.Lock()

    def command(self, config):
        if not isinstance(config, dict):
            raise ValueError("configuration must be a JSON object")
        command = [sys.executable, "scheduler.py", "--mode", "ff-dlp"]
        for key in ("p", "g", "h"):
            value = integer(config, key, 1)
            if value is None:
                raise ValueError(f"{key} is required")
            command.extend((f"--{key}", str(value)))
        for key, (option, minimum) in INTEGER_OPTIONS.items():
            value = integer(config, key, minimum)
            if value is not None:
                command.extend((option, str(value)))
        secret = integer(config, "secret", 0)
        if secret is not None:
            command.extend(("--secret", str(secret)))
        factors = config.get("order_factors", "")
        if factors:
            if not isinstance(factors, str) or not re.fullmatch(r"[0-9]+(,[0-9]+)*", factors):
                raise ValueError("order_factors must be comma-separated integers")
            command.extend(("--order-factors", factors))
        solver = config.get("linear_solver", "gaussian")
        if solver not in ("gaussian", "wiedemann", "block-wiedemann", "matrix-wiedemann"):
            raise ValueError("unsupported linear solver")
        command.extend(("--linear-solver", solver))
        device = config.get("device", "cpu")
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        command.extend(("--device", device))
        if device == "cuda":
            library = config.get("library", "v3")
            if library not in LIBRARIES:
                raise ValueError("unsupported CUDA relation format")
            option, path = LIBRARIES[library]
            if not (ROOT / path).exists():
                raise ValueError(f"CUDA library is not built: {path}")
            command.extend((option, path))
        for key, option in BOOLEAN_OPTIONS.items():
            if config.get(key):
                command.append(option)
        command.extend((
            "--event-output", str(self.event_path),
            "--output", str(self.output_path),
        ))
        return command

    def start(self, config):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise ValueError("a solver run is already active")
            command = self.command(config)
            for path in (self.event_path, self.event_log_path, self.graph_path,
                         self.output_path, self.stderr_path):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            if self.stderr_handle is not None:
                self.stderr_handle.close()
            self.stderr_handle = open(self.stderr_path, "w+")
            environment = dict(os.environ)
            environment["PYTHONPATH"] = "../decomposition/scripts:."
            self.process = subprocess.Popen(
                command, cwd=ROOT, env=environment,
                stdout=self.stderr_handle, stderr=self.stderr_handle,
                start_new_session=True)
            self.started = time.time()
        return self.state()

    def stop(self):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return {"stopped": False, **self.state()}
            os.killpg(self.process.pid, signal.SIGTERM)
            return {"stopped": True, **self.state()}

    def state(self):
        process = self.process
        running = process is not None and process.poll() is None
        returncode = None if process is None else process.poll()
        try:
            self.stderr_handle.flush()
        except (AttributeError, ValueError):
            pass
        try:
            with open(self.stderr_path) as handle:
                stderr = handle.read()[-6000:]
        except OSError:
            stderr = ""
        return {
            "running": running,
            "returncode": returncode,
            "process_state": ("not-started" if process is None else
                              "running" if running else
                              "finished" if returncode == 0 else
                              "stopped" if returncode < 0 else "failed"),
            "started": self.started,
            "event": read_json(self.event_path),
            "events": read_json_lines(self.event_log_path),
            "graph": read_json(self.graph_path),
            "report": read_json(self.output_path),
            "stderr": stderr,
        }

    def close(self):
        process = self.process
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if self.stderr_handle is not None:
            self.stderr_handle.close()
        self.temporary.cleanup()


class VizServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, manager):
        self.manager = manager
        super().__init__(address, VizHandler)


class VizHandler(BaseHTTPRequestHandler):
    def send_json(self, value, status=200):
        payload = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/api/state":
            self.send_json(self.server.manager.state())
            return
        if self.path in ("/", "/viz.html"):
            try:
                payload = HTML_PATH.read_bytes()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 65536:
                raise ValueError("request is too large")
            if self.path == "/api/stop":
                result = self.server.manager.stop()
            elif self.path == "/api/run":
                config = json.loads(self.rfile.read(length) or b"{}")
                result = self.server.manager.start(config)
            else:
                self.send_error(404)
                return
            self.send_json(result)
        except (ValueError, OSError) as error:
            self.send_json({"error": str(error)}, status=400)

    def log_message(self, *_):
        return


def make_server(host="127.0.0.1", port=8765):
    return VizServer((host, port), RunManager())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    args = parser.parse_args()
    if args.host != "127.0.0.1":
        parser.error("the solver dashboard is restricted to 127.0.0.1")
    server = make_server(args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"Sparse solver dashboard: {url}", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.manager.close()
        server.server_close()


if __name__ == "__main__":
    main()
