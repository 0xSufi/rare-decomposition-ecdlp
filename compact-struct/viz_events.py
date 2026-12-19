"""Atomic, opt-in scheduler telemetry for the local visualization server."""

import argparse
import json
import os
import threading
import time


def json_parameter(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [json_parameter(item) for item in value]
    return value


class EventWriter:
    def __init__(self, path, args):
        self.path = path
        self.sequence = 0
        self.lock = threading.Lock()
        self.parameters = {
            key: json_parameter(value) for key, value in vars(args).items()
            if key not in ("secret", "event_output")
        } if isinstance(args, argparse.Namespace) else dict(args)

    def emit(self, stage, **payload):
        if not self.path:
            return
        graph = payload.pop("graph", None)
        with self.lock:
            self.sequence += 1
            event = {
                "schema": "compact-struct/viz-event-v1",
                "sequence": self.sequence,
                "timestamp": time.time(),
                "stage": stage,
                "parameters": self.parameters,
                "graph_available": graph is not None,
                **payload,
            }
            if graph is not None:
                graph_event = {
                    "sequence": self.sequence, "timestamp": event["timestamp"],
                    "graph": graph,
                }
                graph_temporary = self.path + ".graph.json.tmp"
                with open(graph_temporary, "w") as handle:
                    json.dump(graph_event, handle, separators=(",", ":"))
                    handle.write("\n")
                os.replace(graph_temporary, self.path + ".graph.json")
            encoded = json.dumps(event, separators=(",", ":")) + "\n"
            with open(self.path + ".jsonl", "a") as handle:
                handle.write(encoded)
            if graph is not None:
                event["graph"] = graph
            encoded = json.dumps(event, separators=(",", ":")) + "\n"
            temporary = self.path + ".tmp"
            with open(temporary, "w") as handle:
                handle.write(encoded)
            os.replace(temporary, self.path)
