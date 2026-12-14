"""Paired full games of the team policy with and without bomb-choice calibration."""
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_mc as mc
from review import compare_team as team
from rules import SEATS


DEFAULT_SEED = 4375000
DEFINITIONS = dict(
    team.DEFINITIONS,
    policy="Both sides enable pressure, MC and team search. The three earlier profiles use DEBUG "
           "1-9 and both rollout profiles use DEBUG 1-10. Only the candidate enables "
           "rollout_opponent.calibrate_bombs. Mirror disables calibration on both sides.",
)
EXTRA_REPORT = team.EXTRA_REPORT
setup = team.setup
summarize = team.summarize


def fingerprints():
    hashes = team.fingerprints()
    for name in ("bomb_belief.py", "review/compare_bomb_calibration.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def players(side):
    agents = team.players(SEATS)
    for seat, agent in agents.items():
        model = agent.model
        if not (model.optimize_mc and model.optimize_team and model.optimize_pressure):
            raise ValueError("Both sides must use the preceding team policy")
        profile = model.rollout_opponent
        if not hasattr(profile, "calibrate_bombs"):
            raise ValueError("Missing rollout_opponent.calibrate_bombs switch")
        if profile.key is not None:
            raise ValueError("Calibration must be selected before computing cached reply rates")
        profile.calibrate_bombs = seat in side
    return agents


def game(hands, number, side, mirror):
    bundle = mc.game(hands, number, side, mirror, make_players=players, both_mc=True)
    result, turns, details, _ = bundle
    if any(not item.get("team") for item in result["searches"]):
        raise ValueError("Unexpected non-team search in calibration comparison")
    result["calibrated_seats"] = [] if mirror else list(side)
    for t, detail in zip(turns, details):
        detail["left"] = detail["sizes"][t.seat] - len(detail["action"].get("cards") or [])
    for seat, counts in team.team_counts(turns, details, result["first"]).items():
        result["calls"][mc.version(seat, side)].update(counts)
    return bundle


def pair(task):
    return mc.pair(task, play_game=game)


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
