"""Recheck two slow p0_ablation_supplement deals via four isolated loopback servers."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
from threading import Thread
from time import perf_counter

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from review import http_mc as http
from review.p0_compare import sources

SEEDS = (9460077, 9460078)
ORIGINAL = SCRIPT.with_name("p0_ablation_supplement.json")


class SeatEvents(Queue):
    """Inspect both trace flags while retaining http_mc's per-request checks."""
    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled

    def get(self, **kwargs):
        event = super().get(**kwargs)
        if event["tail_belief"] is not self.enabled:
            raise ValueError("Unexpected tail model setting")
        if event["event"] == "act":
            d = event["decision"]
            self.tail = d.get("five_card_samples") or 0
            if not self.enabled and self.tail:
                raise ValueError("Tail sampler used in control arm")
            self.limits = []
            for key in ("monte_carlo", "handoff", "continuation", "pressure", "support"):
                item = d.get(key) or {}
                if item.get("status") == "timeout" or item.get("reason") == "budget" or item.get("timeout"):
                    self.limits.append(key)
            if d.get("counter_timeout"):
                self.limits.append("counter_timeout")
        return event


class Seat(http.Instance):
    def __init__(self, version, seat, port):
        self.version = version
        self.name, self.port = f"{version}-{seat}", port
        self.events = SeatEvents(version == "B")
        self.errors = 0
        self.started = perf_counter()
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-s", "-X", "utf8", str(ROOT / "server.py"),
             "--host", http.HOST, "--port", str(port), "--instance", self.name,
             "--profile", "danlm", "--budget", str(http.BUDGET), "--trace-decisions",
             "--tail-belief", "on" if version == "B" else "off"],
            cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=""),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()


def ports():
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in http.SEATS]
        for sock in sockets:
            sock.bind((http.HOST, 0))
        return [s.getsockname()[1] for s in sockets]


def summarize(rows):
    return dict(http.summary(rows), legal_actions=len(rows), valid_callbacks=len(rows),
                history_mismatches=sum(t["history_events"] != t["seq"] - 1 for t in rows),
                five_card_turns=sum(t["tail"] > 0 for t in rows),
                internal_limits=dict(Counter(key for t in rows for key in t["limits"])))


def game(seed, ref):
    south = ref["south"]
    east = "B" if south == "A" else "A"
    number = seed * 2 + (south == "B")
    state = http.ReplayState(http.deal(seed))
    rows, actions = [], []
    with ExitStack() as stack:
        servers = {}
        for seat, port in zip(http.SEATS, ports()):
            server = Seat(south if seat in "SN" else east, seat, port)
            stack.callback(server.close)
            servers[seat] = server
        info = [s.ready() for s in servers.values()]
        if len({s["pid"] for s in info}) != 4:
            raise RuntimeError("Seat processes are not independent")
        while not state.over:
            if state.seq > 432:
                raise RuntimeError("Excessive turns")
            server = servers[state.seat]
            req = dict(state.request(), stage="R1", round=1, game_no=number)
            action, row = server.act(req)
            rows.append(dict(row, version=server.version, seat=state.seat,
                             tail=server.events.tail, limits=server.events.limits))
            actions.append(action)
            state.advance(action)
    sn, ew = state.score()
    path = sha256(json.dumps(actions).encode()).hexdigest()
    result = dict(seed=seed, south=south, steps=len(rows), first=state.finished[0],
                  points={south: sn, east: ew}, path_sha256=path)
    result.update(original_path_sha256=ref["path_sha256"], same_path=path == ref["path_sha256"],
                  same_result=all(result[k] == ref[k] for k in ("steps", "first", "points")),
                  original_over2s={k: v["over2s"] for k, v in ref["calls"].items()},
                  instances=info, server_errors=sum(s.errors for s in servers.values()),
                  summary=summarize(rows), decisions=rows)
    print(seed, south, result["same_path"], result["same_result"], result["summary"], flush=True)
    return result


def hashes():
    files = [ORIGINAL, SCRIPT, SCRIPT.with_name("http_mc.py"), SCRIPT.with_name("replay_mc.py")]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def main():
    start = perf_counter()
    frozen = hashes()
    data = json.loads(ORIGINAL.read_text(encoding="utf8"))
    if data["hashes"] != sources() or data["budget"] != http.BUDGET or data["stage"] != "R1" or data["mirror"]:
        raise ValueError("Expected unmodified R1 ablation code and settings")
    refs = {r["seed"]: r["games"] for r in data["results"]}
    games = [game(seed, ref) for seed in SEEDS for ref in refs[seed]]
    if len(games) != 4 or frozen != hashes() or data["hashes"] != sources():
        raise RuntimeError("Incomplete test or files changed during run")
    rows = [d for g in games for d in g["decisions"]]
    summary = dict(summarize(rows), games=len(games),
                   same_path=sum(g["same_path"] for g in games),
                   same_result=sum(g["same_result"] for g in games),
                   server_errors=sum(g["server_errors"] for g in games))
    out = dict(summary=summary, games=games, seconds=round(perf_counter() - start, 2),
               by_version={k: summarize([r for r in rows if r["version"] == k]) for k in "AB"},
               hashes=frozen, sources_match_original=True, stage="R1", budget=http.BUDGET,
               definitions=[
                   "Four fresh servers per game on 127.0.0.1, one per seat. A off, B on. Sequential games, swapped SN/EW, S leads.",
                   "HTTP time includes the loopback connection and full response, excluding server startup and later trace processing.",
                   "Act and callback traces verified for every move. Invalid action, callback, trace or socket timeout aborts this report.",
                   "Server-side search limits and fallback reasons are separate from measured HTTP latencies. No public network or official matches."])
    with SCRIPT.with_suffix(".json").open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(summary)


if __name__ == "__main__":
    main()
