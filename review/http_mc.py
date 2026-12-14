"""Loopback HTTP timing check for two independent DanLM serving processes."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from http.client import HTTPConnection
import json
from math import ceil
import os
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
from threading import Thread
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from agent import Agent
from review.debug1_branches import ReplayState
from review.evaluate_head import deal
from review.replay_export import recorded_action, signature
from review.replay_mc import EXPORT, complete_batch, load_games, timings
from rules import SEATS, table_target, validate


HOST = "127.0.0.1"
BUDGET = .85
SEEDS = range(8_610_000, 8_610_004)
OUTPUT = ROOT / "review" / "mc_http.json"
KEYS = ("stage", "round", "game_no", "seq", "seat")
CHECK_HAND = "RJ SA SA SK HK CK SQ SQ SJ HJ CJ S10 H10 D10 C10 S7 S7 H7 H7 D7 S6 D6 C6 C5 D3 D3 C3".split()


def fingerprints():
    sources = [p for p in ROOT.glob("*.py") if p.name not in ("simulate.py", "analyze_game.py")]
    sources.extend((ROOT / "vendor" / "danlm").glob("*.py"))
    sources.extend(ROOT / name for name in (
          "models/debug_opponents.json", "models/counter_choices.json", "models/reserve.json", "models/rollout_opponent.json",
        "models/DanLM_v1/dansformer_v1_best_eval.pt", "review/http_mc.py",
        "review/debug1_branches.py", "review/evaluate_head.py", "review/replay_export.py",
        "review/replay_mc.py", "review/build_opponents.py"))
    sources.extend((EXPORT / "manifest.json", EXPORT / "matches.json"))
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}


def ports():
    # Reserve both ephemeral numbers at once so they cannot be identical.
    with socket.socket() as a, socket.socket() as b:
        for sock in (a, b):
            sock.bind((HOST, 0))
        return a.getsockname()[1], b.getsockname()[1]


class Instance:
    def __init__(self, name, port):
        self.name, self.port = name, port
        self.events = Queue()
        self.errors = 0
        self.started = perf_counter()
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "server.py"), "--host", HOST, "--port", str(port),
             "--instance", name, "--profile", "danlm", "--budget", str(BUDGET), "--trace-decisions"],
            cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8"),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        # Drain stderr concurrently. Retain no raw decisions or private hands on disk.
        for line in self.process.stderr:
            if "GUANDAN_TRACE " in line:
                self.events.put(json.loads(line.split("GUANDAN_TRACE ", 1)[1]))
            elif " ERROR " in line or "Traceback (" in line:
                self.errors += 1

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(5)
        self.reader.join(2)
        self.process.stderr.close()

    def call(self, path, data=None, ids=None):
        # Direct sockets, bypassing any system or environment proxy settings.
        headers = {"Content-Type": "application/json", **(ids or {})}
        body = json.dumps(data).encode() if data is not None else None
        conn = HTTPConnection(HOST, self.port, timeout=2)
        try:
            start = perf_counter()
            conn.request("POST" if data is not None else "GET", path, body, headers)
            response = conn.getresponse()
            payload = json.loads(response.read())
            ms = (perf_counter() - start) * 1000
            if response.status != 200:
                raise RuntimeError(f"{self.name} {path} HTTP {response.status}")
            return payload, round(ms, 3)
        finally:
            conn.close()

    def ready(self):
        while perf_counter() - self.started < 40 and self.process.poll() is None:
            try:
                health, _ = self.call("/health")
            except OSError:
                sleep(.05)
                continue
            if health != dict(instance=self.name, profile="danlm", status="ok"):
                raise RuntimeError("Unexpected service identity")
            return dict(**health, pid=self.process.pid, port=self.port,
                        ready_ms=round(1000 * (perf_counter() - self.started), 2))
        raise RuntimeError(f"{self.name} did not start")

    def act(self, req):
        key = {k: req[k] for k in KEYS}
        game = f"local-{req['game_no']}"
        tag = f"{game}-{req['seat']}-{req['seq']}"
        headers = {"X-Trace-Id": tag, "X-Game-Id": game}
        action, ms = self.call("/act", req, headers)
        target, _ = table_target(req["current_trick"])
        error = validate(req["hand"], action, target)
        callback, cb_ms = self.call("/callback", dict(key, success=error is None, reason=error), headers)
        events = [self.events.get(timeout=3) for _ in range(2)]
        expected = dict(key, instance=self.name, game_id=game, trace_id=tag, budget_s=BUDGET, profile="danlm")
        if any(e.get(k) != v for e in events for k, v in expected.items()):
            raise RuntimeError(f"Mismatched trace at {tag}")
        by_kind = {e["event"]: e for e in events}
        act = by_kind["act"]
        inputs = {k: req[k] for k in ("hand", "current_trick", "finished", "level")}
        if (error or callback != {"ok": True} or by_kind["callback"]["success"] is not True
                or act["response"] != action or act["request"] != inputs):
            raise RuntimeError(f"Invalid action, callback or trace at {tag}: {error}")
        decision = act["decision"]
        mc = decision.get("monte_carlo", {})
        if mc.get("status") == "complete":
            if (not complete_batch(mc) or mc["width"] != len(mc["candidates"])
                    or any(validate(req["hand"], c["action"], target) for c in mc["candidates"])):
                raise RuntimeError(f"Incomplete search or illegal candidate at {tag}")
        if mc.get("applied") and mc["selected"] != action:
            raise RuntimeError(f"MC action mismatch at {tag}")
        row = dict(instance=self.name, seq=req["seq"], http_ms=ms, callback_ms=cb_ms,
                   server_ms=act["elapsed_ms"], fallback=act["fallback_reason"],
                   history_events=decision.get("history_events"),
                   truncated=bool(decision.get("truncated") or decision.get("generation_budget_reached")),
                   mc={k: mc[k] for k in ("mode", "status", "applied", "elapsed_ms", "samples", "width")
                       if k in mc})
        return action, row


def summary(rows):
    times = sorted(r["http_ms"] for r in rows)
    searches = [r["mc"] for r in rows if r["mc"]]
    return dict(requests=len(rows), checked_traces=2*len(rows),
                http_ms=dict(timings(times), p99=times[ceil(.99 * len(times))-1]),
                server_ms=timings([r["server_ms"] for r in rows]),
                callback_ms=timings([r["callback_ms"] for r in rows]),
                act_over_2s=sum(t >= 2000 for t in times),
                callbacks_over_2s=sum(r["callback_ms"] >= 2000 for r in rows),
                server_over_budget=sum(r["server_ms"] >= BUDGET*1000 for r in rows),
                fallbacks=dict(Counter(r["fallback"] for r in rows if r["fallback"])),
                truncated=sum(r["truncated"] for r in rows),
                mc_status=dict(Counter(m["status"] for m in searches)),
                mc_applied=sum(bool(m.get("applied")) for m in searches),
                mc_ms=timings([m["elapsed_ms"] for m in searches if "elapsed_ms" in m]))


def play(servers, seed):
    state = ReplayState(deal(seed))
    rivals = {seat: Agent(BUDGET, "balanced") for seat in "EW"}
    rows = []
    while not state.over:
        req = dict(state.request(), game_no=seed)
        if state.seat in servers:
            action, row = servers[state.seat].act(req)
            rows.append(row)
        else:
            trace = {}
            action = rivals[state.seat].act(req, trace)
            if trace.get("fallback_reason"):
                raise RuntimeError(f"Local rival failed at {seed}/{state.seq}")
        state.advance(action)
    return dict(seed=seed, finishers=state.finished, score_SN_EW=state.score(), steps=state.seq-1,
                summary=summary(rows), decisions=rows)


def prefix(servers):
    # Run last: the earlier DEBUG games have larger numbers, so their
    # temporary statistics cannot enter this historical request stream.
    game, = load_games(EXPORT, [10])
    state = ReplayState(game["initialHands"])
    state.seat = game["firstSeat"]
    rows = []
    for step in game["steps"][:33]:
        if (state.seq, state.seat) != (step["seq"], step["seat"]):
            raise RuntimeError("Wrong historical prefix")
        if state.seat in servers:
            req = dict(state.request(), stage=game["stage"], round=game["round"], game_no=10)
            action, row = servers[state.seat].act(req)
            row["same_as_recorded"] = signature(action) == signature(recorded_action(step))
            rows.append(row)
        state.advance(recorded_action(step))
    if state.seq != 34 or rows[-1]["seq"] != 33:
        raise RuntimeError("Incomplete DEBUG 10 prefix")
    return dict(game_no=10, through=33, summary=summary(rows), decisions=rows,
                different_steps=[r["seq"] for r in rows if not r["same_as_recorded"]],
                incomplete_history=[r["seq"] for r in rows if r["history_events"] != r["seq"]-1],
                note="Advance recorded actions even on disagreement. HTTP cannot overwrite proposed moves.")


def run():
    source = fingerprints()
    checks = []
    with ExitStack() as stack:
        servers = {}
        for seat, name, port in zip("SN", "AB", ports()):
            servers[seat] = Instance(name, port)
            stack.callback(servers[seat].close)
        instances = [s.ready() for s in servers.values()]
        if len({i["pid"] for i in instances}) != 2:
            raise RuntimeError("Instances are not independent")
        for seat, server in servers.items():
            i = SEATS.index(seat)
            order = SEATS[i+1:] + SEATS[:i]
            req = dict(round=0, stage="CHECK", game_no=0, seq=0, seat=seat, hand=CHECK_HAND,
                       current_trick=[dict(seat=s, action="pass", cards=None, card_type=None) for s in order],
                       finished=[], level="2")
            checks.append(server.act(req)[1])
        games = [play(servers, seed) for seed in SEEDS]
        historical = prefix(servers)
        for server in servers.values():
            server.ready()
    if source != fingerprints() or any(s.errors or not s.events.empty() for s in servers.values()):
        raise RuntimeError("Source changed, unexpected server errors, or unmatched traces")
    rows = [row for game in games for row in game["decisions"]]
    all_calls = summary(checks + rows + historical["decisions"])
    passed = (not all_calls["act_over_2s"] and not all_calls["callbacks_over_2s"]
              and not all_calls["fallbacks"] and summary(rows)["mc_status"].get("complete", 0) > 0)
    return dict(passed=passed, host=HOST, budget_s=BUDGET, python=sys.version.split()[0],
                hash_seed=0, source_sha256=source, instances=instances, checks=checks,
                note="Local timing only. S/N use separate HTTP DanLM processes, E/W independent balanced agents.",
                games=games, game_summary=summary(rows), debug10=historical, all_calls=all_calls)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Start Python with PYTHONHASHSEED=0")
    report = run()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "game_summary", "all_calls")}))
    if not report["passed"]:
        raise SystemExit("HTTP verification failed")
