"""Local, walk-forward audit of adjacent-seat bomb predictions on a team export."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from counter_model import CounterChoices
from reserve_model import ReserveModel
from review import team_hidden as hidden
from review.arena import FILES, TEAM
from rollout_opponent import RolloutOpponent


def _read_export(path):
    """Check the official manifest. Reading ZIP members never extracts to disk."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        folder = path.parent if path.name == "matches.json" else path
        games = hidden.verified_games(folder)
        return games, sha256((folder / "matches.json").read_bytes()).hexdigest()
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        manifest_name, = [name for name in names if name.split("/")[-1] == "manifest.json"]
        prefix = manifest_name[:-len("manifest.json")]
        manifest = json.loads(archive.read(manifest_name))
        if (len(names) != len(FILES)+1 or set(names) != {prefix + f for f in FILES | {"manifest.json"}}
                or manifest["schemaVersion"] != "arena-match-export/1.0"
                or manifest["team"]["teamId"] != TEAM or not manifest["selection"]["includeSteps"]
                or {f["path"] for f in manifest["files"]} != FILES):
            raise ValueError("Wrong team, schema or missing steps")
        for entry in manifest["files"]:
            data = archive.read(prefix + entry["path"])
            if len(data) != entry["bytes"] or sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Checksum mismatch for {entry['path']}")
            if entry["path"] == "matches.json":
                matches = json.loads(data)["matches"]
                digest = entry["sha256"]
    return [g for match in matches for g in match["games"]], digest


def _models(no, enemies, calibrated):
    reserve, counters = ReserveModel(), CounterChoices()
    opponent = RolloutOpponent(calibrate_bombs=calibrated)
    prior = {}
    # Lock both arms to the same historical training snapshots even after
    # importing the new game on the workstation.
    for key, profile, limit in (("reserve", reserve, 9), ("counter_choices", counters, 9),
                                ("rollout_opponent", opponent, 10)):
        last = min(limit, no - 1)
        profile.games = tuple((k, data) for k, data in profile.games if 1 <= k <= last)
        prior[key] = [k for k, _ in profile.games]
        if prior[key] != list(range(1, last+1)):
            raise ValueError(f"Missing or duplicated earlier games in {key}")
        profile.prepare("DEBUG", no)
    return SimpleNamespace(enemies=enemies, profile=reserve, choices=counters), opponent, prior


def _predict(game, calibrated):
    old, model, prior = _models(game["gameNo"], game["opponentSeats"], calibrated)
    rows = []
    for seat in game["mySeats"]:
        # The predictor only receives this actor's initial cards. It recovers
        # remaining cards from their public plays and stops before first exit.
        rows.extend(hidden.forecasts(seat, game["initialHands"][seat], game["gameNo"],
                                     game["steps"], old, model))
    return sorted(rows, key=lambda r: r["step"]), prior


def paired(game):
    """Freeze both forecast streams before reading the adjacent response labels."""
    before, prior = _predict(game, False)
    after, other = _predict(game, True)
    if prior != other or len(before) != len(after):
        raise ValueError("Paired coverage mismatch")
    rows = []
    fields = ("game", "step", "seat", "kind", "next_seat", "bomb", "left")
    for baseline, candidate in zip(before, after):
        if any(baseline[k] != candidate[k] for k in fields):
            raise ValueError("Paired public position mismatch")
        # The old slot of team_hidden is the much earlier heuristic. Both
        # sides here use its new slot with separate caches and one switch.
        row = {k: baseline[k] for k in fields}
        row.update(old=baseline["new"], new=candidate["new"])
        for key in ("old", "new"):
            p = row[key]
            if len(p) != 3 or not isclose(sum(p), 1.) or any(not 0 <= x <= 1 for x in p):
                raise ValueError("Invalid adjacent-seat distribution")
        rows.append(row)
    hidden.attach(rows, game["steps"])
    for row in rows:
        truth = [int(row["actual"] == label) for label in hidden.CLASSES]
        row["reply_step"] = row["step"] + 1
        for arm in ("old", "new"):
            errors = [p - y for p, y in zip(row[arm], truth)]
            row[arm+"_brier"] = sum(x*x for x in errors)
            row[arm+"_bomb_error"] = errors[2]
            row[arm+"_bomb_brier"] = errors[2]**2
        row["bomb_brier_change"] = row["new_bomb_brier"] - row["old_bomb_brier"]
    return rows, prior


def scores(rows):
    if not rows:
        return dict(n=0, bombs=0, old=None, new=None)
    metrics = hidden.metrics(rows)
    result = dict(n=len(rows), bombs=metrics["observed"].get("bomb", 0), observed=metrics["observed"])
    for name in ("old", "new"):
        m = metrics[name]
        result[name] = dict(brier=m["brier"], bomb_brier=m["by_class"]["bomb"],
                            expected_bombs=m["expected"]["bomb"], expected=m["expected"],
                            by_class=m["by_class"])
    return result


def _team_stats(game, seats):
    steps = [s for s in game["steps"] if s["seat"] in seats]
    registered = [s for s in game.get("scores") or [] if s["seat"] in seats]
    errors = Counter(s.get("violationReason") or "UNKNOWN" for s in steps if s.get("violation"))
    return dict(actions=len(steps), timeouts=sum(s.get("violationReason") == "TIMEOUT" for s in steps),
                violations=sum(errors.values()), violation_reasons=errors,
                fallbacks=sum(s.get("source") != "AGENT" for s in steps),
                max_ms=max((s["latencyMs"] for s in steps if s.get("latencyMs") is not None), default=None),
                reported_by_seat={s["seat"]: {k:s.get(k) for k in ("timeouts", "violations", "forfeited")}
                                  for s in registered})


def game_report(game):
    own, rivals = game["mySeats"], game["opponentSeats"]
    rows = game["steps"]
    first = next((s for s in rows if (s.get("handCountAfter") or {}).get(s["seat"]) == 0), None)
    result = game.get("result") or {}
    report = dict(game=game["gameNo"], game_id=game["gameId"], status=game["status"],
                  end_reason=game["endReason"], our_seats=own, steps=len(rows),
                  points=result.get("myPoints"), against=result.get("opponentPoints"),
                  ranks=sorted(game.get("ranks") or [], key=lambda r:r.get("rank") or 5),
                  head=first["seat"] if first else None, head_step=first["seq"] if first else None,
                  head_ours=first["seat"] in own if first else None,
                  ours=_team_stats(game, own), opponents=_team_stats(game, rivals))
    # Keep service failures in the result report. They are not observations of
    # voluntary card choice and cannot enter the clean 152-position comparison.
    if (not game.get("ranks") or
            any(x.get("forfeited") or x.get("violations") or x.get("timeouts") for x in game.get("scores") or [])
            or hidden.sample(game) is None):
        report.update(eligible=False, reason="Not a complete, clean fixed-baseline DEBUG game")
        return report, []
    forecasts, priors = paired(game)
    report.update(eligible=True, prior_games=priors, scores=scores(forecasts))
    return report, forecasts


def fingerprints():
    sources = ("review/live_bomb_audit.py", "review/team_hidden.py", "review/build_opponents.py",
               "review/build_rollout_opponent.py", "review/replay_export.py", "review/debug1_branches.py",
               "rules.py", "danlm_history.py", "chain_risk.py", "counter_model.py", "reserve_model.py",
               "opponent_model.py", "rollout_opponent.py", "hold_belief.py", "endgame.py",
               "mc_rollout.py", "head_rollout.py", "bomb_belief.py", "models/rollout_opponent.json",
               "models/counter_choices.json", "models/reserve.json")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}


def run(directory=hidden.EXPORT, numbers=None):
    hashes = fingerprints()
    matches, digest = _read_export(directory)
    selected = {}
    wanted = None if numbers is None else set(numbers)
    for g in matches:
        if g["kind"] != "DEBUG" or wanted is not None and g["gameNo"] not in wanted:
            continue
        if g["gameNo"] in selected:
            raise ValueError(f"Ambiguous game number {g['gameNo']}")
        selected[g["gameNo"]] = g
    if not selected or wanted is not None and set(selected) != wanted:
        raise ValueError("Missing selected DEBUG game")
    reports, forecasts = [], []
    for no in sorted(selected):
        info, rows = game_report(selected[no])
        reports.append(info)
        forecasts.extend(rows)
    if hashes != fingerprints():
        raise RuntimeError("Profiles or prediction sources changed during audit")
    groups = dict(all=forecasts, first_five=[r for r in forecasts if r["game"] <= 5],
                  after_five=[r for r in forecasts if 6 <= r["game"] <= 10],
                  last_three_of_ten=[r for r in forecasts if 8 <= r["game"] <= 10],
                  after_ten=[r for r in forecasts if r["game"] > 10],
                  ordinary=[r for r in forecasts if not r["bomb"]],
                  bombs=[r for r in forecasts if r["bomb"]])
    return dict(matches_sha256=digest, source_sha256=hashes, base_draws_per_forecast=128,
                min_extra_draws_per_adjusted_seat=32,
                labels=hidden.CLASSES, protocol=[
                    "Predict only the next adjacent opposing seat after our non-finishing play before first exit. A pass counts even if a later player bombs.",
                    "Old and new are RolloutOpponent with calibrate_bombs disabled and enabled. Use strictly earlier profiles capped at DEBUG 9 for reserve and counters, 10 for rollout.",
                    "Old uses 128 weighted joint deals. New starts with the same 128 and can mix in a retained-bomb stratum of at least 32 additional joint deals per adjusted rival. Both response choice and hidden-menu weights may differ.",
                    "Scores use all eligible responses including non-bombs. Brier is the mean sum of squared errors across three classes. Bomb Brier uses only bomb versus no bomb.",
                    "Expected bombs is the sum of bomb probabilities. Signed errors are probability minus outcome. Negative Brier changes improve the score.",
                    "Games 1-10 influenced development. Later games are separate. Scoring a forecast does not measure a change in team wins."],
                summary={key:scores(rows) for key, rows in groups.items()},
                games=reports, forecasts=forecasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=hidden.EXPORT,
                        help="Verified local export folder, matches.json, or platform ZIP")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--game-no", type=int)
    select.add_argument("--games", type=int, nargs="+")
    parser.add_argument("--output", type=Path, help="Write the full report, including per-turn errors")
    args = parser.parse_args()
    report = run(args.export, [args.game_no] if args.game_no is not None else args.games)
    if args.output:
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Group | moves | actual bombs | expected old/new | 3-class Brier old/new | bomb Brier old/new")
    for label, row in report["summary"].items():
        if row["n"]:
            old, new = row["old"], row["new"]
            print(label, row["n"], row["bombs"], *(f"{old[k]}/{new[k]}" for k in
                                                  ("expected_bombs", "brier", "bomb_brier")), sep=" | ")
    for g in report["games"]:
        print(json.dumps({k:g[k] for k in ("game", "status", "points", "against", "head", "head_step",
                                           "ours", "eligible")}, ensure_ascii=True))
