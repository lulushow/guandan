"""Verify the paired replay protocol and the post-bomb decision in platform game 10."""
from collections import Counter
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from danlm_history import ObservedHistory
from review import replay_mc as mc
from rules import DECK, classify, strength


def fixture():
    hands = dict(S=["S3", "D5", "SA"], E=["S4"], N=["C6"], W=["D7"])
    steps = []
    for seq, (seat, card) in enumerate(zip("SENWS", ["S3", None, None, None, "D5"]), 1):
        move = classify([card]) if card else None
        action = move.response() if move else dict(action="pass")
        steps.append(dict(action, seat=seat, seq=seq, cardType=move.kind if move else None,
                          handCountBefore={s: len(h) - int(seq > 1 and s == "S") for s, h in hands.items()}))
    return dict(gameNo=2, gameId="fixture", initialHands=hands, stage="DEBUG", firstSeat="S",
                round=0, steps=steps, mySeats=["S", "N"])


class Spy:
    budget = .85
    requests = []

    def __init__(self):
        self.model = SimpleNamespace(net=object(), history=ObservedHistory(), optimize_mc=False)
        for name in mc.PROFILES:
            setattr(self.model, name, SimpleNamespace(games=((1, {}), (2, {}), (3, {}))))

    def act(self, req, trace):
        self.requests.append((self.model.optimize_mc, deepcopy(req)))
        self.model.history.update(deepcopy(req))
        # Deliberately mutate this copy. Neither the other agent nor the referee may see it.
        req["hand"].clear()
        if req["seat"] == "N":
            return {"action": "pass"}
        if self.model.optimize_mc:
            trace["monte_carlo"] = dict(status="timeout", mode="endgame", elapsed_ms=5, changed=False,
                                        private_draws=["must-not-be-exported"])
        if req["seq"] == 1 and self.model.optimize_mc:
            return classify(["SA"]).response()
        return classify(["S3" if req["seq"] == 1 else "D5"]).response()

    def _save(self, action):
        self.model.history.remember(action)


class ReplayProtocolTests(unittest.TestCase):
    def test_same_observations_despite_different_predictions_and_private_hands(self):
        game = fixture()
        template = Spy()
        Spy.requests.clear()
        report = mc.replay(game, template)
        observed = list(Spy.requests)
        for i in range(0, len(observed), 2):
            self.assertNotEqual(observed[i][0], observed[i + 1][0])
            self.assertEqual(observed[i][1], observed[i + 1][1])
            self.assertEqual(set(observed[i][1]), {"round", "stage", "game_no", "seq", "seat",
                                                   "hand", "level", "current_trick", "finished"})
        # Step 1 actually played S3. The simulated SA must still be in hand at step 5.
        self.assertCountEqual(observed[-1][1]["hand"], ["SA", "D5"])
        self.assertEqual(report["summary"]["differences"], 1)
        self.assertEqual(report["summary"]["timeouts"], 2)
        self.assertEqual(report["prior_games"], {name: [1] for name in mc.PROFILES})
        self.assertEqual(len(template.model.opponents.games), 3)
        self.assertNotIn("must-not-be-exported", json.dumps(report))
        self.assertNotIn("initialHands", json.dumps(report))
        # Swap hidden enemy hands and alter the final action after the last decision.
        hands = game["initialHands"]
        hands["E"], hands["W"] = hands["W"], hands["E"]
        game["steps"][-1]["cards"] = ["SA"]
        Spy.requests.clear()
        mc.replay(game, template)
        self.assertEqual(Spy.requests, observed)

    def test_illegal_candidate_or_missing_switch_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "Illegal Monte Carlo candidate"):
            mc.search_log(dict(candidates=[dict(action=classify(["C3"]).response())]), ["D4"], None)
        agent = Spy()
        del agent.model.optimize_mc
        with self.assertRaisesRegex(ValueError, "optimize_mc"):
            mc.replay(fixture(), agent)


@unittest.skipUnless((mc.EXPORT / "matches.json").is_file(), "Local game 10 export unavailable")
class RecordedGameTests(unittest.TestCase):
    def test_game_ten_post_bomb_with_enemy_on_one(self):
        game, = mc.load_games(mc.EXPORT, [10])
        # Keep this a strategy regression independent of concurrent CPU load.
        # The separate replay CLI uses unmodified production budgets.
        with patch("mc_search.MAX_SECONDS", 4):
            report = mc.replay(game, mc.Agent(5, "danlm"), through=33)
        turn = report["decisions"][-1]
        self.assertEqual((turn["seq"], turn["seat"], turn["counts"]["W"]), (33, "S", 1))
        self.assertEqual(report["steps"], 33)
        self.assertNotIn("monte_carlo", turn["baseline"])
        for version in mc.VERSIONS:
            self.assertEqual(report["summary"][version]["fallbacks"], 0)
            self.assertEqual(report["summary"][version]["truncated"], 0)
        candidate = turn["candidate"]
        search = candidate["monte_carlo"]
        self.assertTrue(search["single_enemy"] and search["post_bomb"])
        self.assertEqual(search["status"], "complete")
        self.assertGreater(search["samples"], 0)
        self.assertEqual(search["samples"], search["requested"])
        self.assertGreaterEqual(search["elapsed_ms"], 0)
        rows = search["candidates"]
        self.assertIn(len(rows), range(3, 6))
        self.assertGreaterEqual(len({r["kind"] for r in rows} - {"SINGLE", "PASS"}), 2)
        # A guaranteed high single is safe, but lower singles must not feed the rival.
        unseen = Counter(DECK) - Counter(game["initialHands"]["S"])
        for step in game["steps"][:32]:
            if step["seat"] != "S":
                unseen.subtract(step.get("cards") or ())
        highest = max(map(strength, unseen.elements()))
        for row in rows:
            if row["kind"] == "SINGLE":
                self.assertGreaterEqual(strength(row["action"]["cards"][0]), highest)
            for name in ("head", "sweep", "swept", "points", "against", "bomb_cut"):
                self.assertTrue(0 <= row[name] <= (3 if name in ("points", "against") else 1), name)
        self.assertIn(candidate["action"], [row["action"] for row in rows])
        self.assertEqual(turn["different"], mc.signature(turn["baseline"]["action"]) !=
                         mc.signature(candidate["action"]))
