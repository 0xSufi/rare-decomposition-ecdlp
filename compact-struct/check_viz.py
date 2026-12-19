#!/usr/bin/env python3
"""End-to-end checks for real scheduler telemetry and the localhost dashboard."""

import argparse
import json
from pathlib import Path
import tempfile
import threading
import time
import urllib.error
import urllib.request

from mp_engine import MP_PRIMES
from viz_events import EventWriter
from viz_server import HTML_PATH, make_server


SMALL_CONFIG = {
    "p": "2311", "g": "3", "h": "1142", "secret": "796",
    "group_order": "2310", "order_factors": "2,3,5,7,11",
    "bound": "13", "large_prime_bound": "100",
    "large_prime_max_factor_steps": "1000", "filter_singletons": True,
    "large_prime_promote": True,
    "candidates": "4096", "batch_size": "256", "max_pending": "1",
    "max_columns": "256", "linear_solver": "wiedemann",
}


def event_writer_check():
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "events.json")
        args = argparse.Namespace(p=1 << 80, secret=796, event_output=path, mode="ff-dlp")
        writer = EventWriter(path, args)
        writer.emit("initializing")
        graph = {"vertices": [{"id": 0, "prime": "1"}], "edges": [],
                 "latest_cycle": None, "total_vertices": 1, "total_edges": 0}
        writer.emit("finished", graph=graph, report={"scalar": 796})
        latest = json.loads(Path(path).read_text())
        events = [json.loads(line) for line in Path(path + ".jsonl").read_text().splitlines()]
        sidecar = json.loads(Path(path + ".graph.json").read_text())
        if len(events) != 2 or latest["stage"] != events[-1]["stage"] or latest["report"] != events[-1]["report"]:
            raise SystemExit("latest event and JSONL history diverged")
        if latest["graph"] != graph or sidecar["graph"] != graph or sidecar["sequence"] != 2:
            raise SystemExit("latest graph sidecar is inconsistent")
        if any("graph" in event for event in events):
            raise SystemExit("graph payload was duplicated into JSONL history")
        if latest["parameters"]["p"] != str(1 << 80) or "secret" in latest["parameters"]:
            raise SystemExit("event parameters lost precision or leaked the validation secret")
    print("atomic latest events and complete JSONL history preserve exact parameters")


class Client:
    def __init__(self):
        self.server = make_server(port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as response:
            return json.load(response)

    def post(self, path, config=None):
        request = urllib.request.Request(
            self.base + path, data=json.dumps(config or {}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def wait(self, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.get("/api/state")
            if not state["running"]:
                return state
            time.sleep(0.05)
        raise SystemExit("solver run did not finish before the visualization timeout")

    def close(self):
        self.server.manager.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def small_run(client):
    client.post("/api/run", SMALL_CONFIG)
    state = client.wait()
    report = state["report"]
    stages = {event["stage"] for event in state["events"]}
    expected = {"initializing", "batch-submitted", "batch-intake",
                "projection", "solving", "finished"}
    if not expected.issubset(stages):
        raise SystemExit(f"live history missed stages: {expected - stages}")
    if (report["scalar"] != 796 or not report["match"] or report["false_relations"] or
            report["large_prime"]["cycle_relations"] < 1 or
            report["large_prime"]["promotions"] < 1):
        raise SystemExit(f"visualization changed the small solver result: {report}")
    if state["event"]["report"] != report:
        raise SystemExit("final event and final scheduler report differ")
    if state["event"]["parameters"]["p"] != "2311" or "secret" in state["event"]["parameters"]:
        raise SystemExit("small-run parameters are inaccurate")
    graph = state["graph"]["graph"]
    if (graph["total_edges"] != report["large_prime"]["partial_edges"] or
            graph["total_vertices"] != report["large_prime"]["vertices"] or
            graph["cycle_edges"] < 1 or not graph["latest_cycle"]["closed"]):
        raise SystemExit(f"small-run 3D graph is inconsistent: {graph}")
    vertex_ids = {vertex["id"] for vertex in graph["vertices"]}
    if (any(not isinstance(vertex["prime"], str) for vertex in graph["vertices"]) or
            any(edge["left"] not in vertex_ids or edge["right"] not in vertex_ids
                for edge in graph["edges"])):
        raise SystemExit("3D graph has invalid prime strings or endpoints")
    if (graph["factor_base"][:6] != ["2", "3", "5", "7", "11", "13"] or
            len(graph["factor_base"]) != 6 + report["large_prime"]["promotions"]):
        raise SystemExit("promoted graph factor base is inconsistent")
    for edge in graph["edges"]:
        if (not isinstance(edge["a"], str) or not isinstance(edge["b"], str) or
                not isinstance(edge["coefficients"], list) or
                any(not 0 <= term["column"] < len(graph["factor_base"])
                    for term in edge["coefficients"])):
            raise SystemExit(f"edge algebra is incomplete: {edge}")
    cycle = graph["latest_cycle"]
    if (not cycle["terms"] or any(term["sign"] not in (-1, 1) for term in cycle["terms"]) or
            not isinstance(cycle["a"], str) or not isinstance(cycle["b"], str) or
            "coefficients" not in cycle):
        raise SystemExit(f"signed cycle algebra is incomplete: {cycle}")
    print(f"live API preserved {len(state['events'])} real events and recovered scalar 796 "
          f"from {report['large_prime']['cycle_relations']} graph cycles")


def cuda_run(client):
    p, full_generator = MP_PRIMES[128]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    config = {
        "p": str(p), "g": str(generator), "h": str(pow(generator, 796, p)),
        "secret": "796", "group_order": str(q), "order_factors": str(q),
        "bound": "97", "candidates": "512", "batch_size": "512",
        "max_pending": "1", "max_columns": "537", "device": "cuda",
        "library": "v3", "native_csr": True, "linear_solver": "wiedemann",
    }
    client.post("/api/run", config)
    state = client.wait()
    report = state["report"]
    projection = report["projection"]
    if (report["status"] != "underdetermined" or report["scalar"] is not None or
            projection["matrix_rank"] != 512 or projection["unknowns"] != 538 or
            projection["nonpivot_columns"] != 26 or projection["target_identifiable"]):
        raise SystemExit(f"128-bit visualization changed the solver outcome: {report}")
    if state["event"]["parameters"]["p"] != str(p):
        raise SystemExit("128-bit field prime lost precision in the browser payload")
    if state["event"]["report"] != report:
        raise SystemExit("final 128-bit event/report mismatch")
    if any(event.get("materialized_relation_rows") != 0 for event in state["events"]
           if event["stage"] == "batch-intake"):
        raise SystemExit("native 128-bit intake materialized Python relation rows")
    print("live 128-bit CUDA run reports rank 512/538, 26 DOF, and no fabricated scalar")


def cuda_graph_run(client):
    p, full_generator = MP_PRIMES[128]
    q = (p - 1) // 2
    generator = pow(full_generator, 2, p)
    config = {
        "p": str(p), "g": str(generator), "h": str(pow(generator, 796, p)),
        "secret": "796", "group_order": str(q), "order_factors": str(q),
        "bound": "1000003", "large_prime_bound": "4294967295",
        "candidates": "65536", "batch_size": "65536", "max_pending": "1",
        "max_columns": "65536", "max_relations": "65536", "device": "cuda",
        "library": "v3", "native_csr": True, "filter_singletons": True,
        "linear_solver": "wiedemann",
    }
    client.post("/api/run", config)
    state = client.wait()
    report, graph = state["report"], state["graph"]["graph"]
    if (report["large_prime"]["partial_edges"] == 0 or
            graph["total_edges"] != report["large_prime"]["partial_edges"] or
            graph["total_vertices"] != report["large_prime"]["vertices"] or
            graph["cycle_edges"] != 0 or graph["latest_cycle"] is not None or
            report["large_prime"]["cycle_relations"] != 0 or report["scalar"] is not None):
        raise SystemExit(f"128-bit graph invented connectivity: {graph}")
    vertex_ids = {vertex["id"] for vertex in graph["vertices"]}
    if any(edge["left"] not in vertex_ids or edge["right"] not in vertex_ids
           for edge in graph["edges"]):
        raise SystemExit("128-bit graph has an invalid endpoint")
    if any(not isinstance(edge["a"], str) or not isinstance(edge["b"], str) or
           not isinstance(edge["coefficients"], list) for edge in graph["edges"]):
        raise SystemExit("128-bit tree edge is missing exact algebra")
    print(f"3D 128-bit graph preserves {graph['total_edges']} actual tree edges and zero cycles")


def process_and_html_checks(client):
    with urllib.request.urlopen(client.base + "/", timeout=10) as response:
        html = response.read().decode()
    if "Actual scheduler events only" not in html or "computeState" in html or "BASE_EDGES" in html:
        raise SystemExit("served dashboard still contains simulated telemetry")
    if not all(token in html for token in ("relation3D", "graphRotate", "graphLayout", "graphReset", "latest_cycle", "edgeMath", "graphMath", "graphFlow", "relationEquation", "cycleEquation")):
        raise SystemExit("served dashboard lacks actual 3D graph controls")
    if not all(token in html for token in ("counterAnimations", "animateCounter", "counting", "liveWall")):
        raise SystemExit("measured KPI counter animation is missing")
    if not all(token in html for token in ("DIFFICULTY_PRESETS", "data-preset=\"toy\"", "data-preset=\"medium\"", "data-preset=\"hard\"")):
        raise SystemExit("difficulty presets are missing")
    if "<script src=" in html:
        raise SystemExit("3D dashboard unexpectedly depends on an external renderer")
    try:
        client.post("/api/run", {"g": "3"})
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
    else:
        raise SystemExit("missing field prime was accepted")
    config = dict(SMALL_CONFIG, candidates="1000000000")
    client.post("/api/run", config)
    stopped = client.post("/api/stop")
    if not stopped["stopped"]:
        raise SystemExit("active solver process was not stopped")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = client.get("/api/state")
        if not state["running"]:
            break
        time.sleep(0.05)
    if state["process_state"] != "stopped":
        raise SystemExit(f"stopped process has the wrong state: {state}")
    print("served HTML, input validation, and process-stop behavior passed")


def main():
    event_writer_check()
    client = Client()
    try:
        small_run(client)
        cuda_run(client)
        cuda_graph_run(client)
        process_and_html_checks(client)
    finally:
        client.close()
    print("visualization checks passed")


if __name__ == "__main__":
    main()
