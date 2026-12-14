"""Paired MC replay integrity with a decision spy and no network inference."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from danlm_history import ObservedHistory
from review import replay_team as team
from rules import classify


def fixture():
    hands = dict(S=["S3", "D5", "SA"], E=["S4"], N=["C6"], W=["D7"])
    steps = []
    for i, (s, card) in enumerate(zip("SENWS", ["S3", None, None, None, "D5"]), 1):
        m = classify([card]) if card else None
        action = m.response() if m else dict(action="pass")
        steps.append(dict(action, seat=s, seq=i, cardType=m.kind if m else None))
    return dict(gameNo=2, initialHands=hands, stage="DEBUG", firstSeat="S", round=0, steps=steps,
                mySeats=["S", "N"])


class Spy:
    requests = []
    budget = .85

    def __init__(self):
        self.model = SimpleNamespace(net=object(), history=ObservedHistory(), optimize_mc=False, optimize_team=True)
        for name in team.PROFILES:
            setattr(self.model, name, SimpleNamespace(games=tuple((n, {}) for n in range(1, 13))))

    def act(self, req, trace):
        self.requests.append((self.model.optimize_mc, self.model.optimize_team, deepcopy(req)))
        self.model.history.update(deepcopy(req))
        req["hand"].clear()
        if req["seat"] != "S":
            return dict(action="pass")
        active = self.model.optimize_team
        first = req["seq"] == 1
        response = classify(["SA" if active and first else "S3" if first else "D5"]).response()
        candidate = dict(action=response, invisible=["must not escape"], control=.25)
        options = [candidate]
        if active:
            candidate.update(dict.fromkeys(team.TEAM_FIELDS, .5))
            candidate.update(control_gained=0, control_lost=0)
            if first:
                options = [dict(candidate, action=classify(["S3"]).response()),
                           dict(candidate, control=.75, control_gained=3, control_lost=1)]
        trace["monte_carlo"] = dict(mode="relay", status="complete", team=active, samples=4,
                                    requested=4, width=len(options), candidates=options, elapsed_ms=2,
                                    after_retake=active and not first,
                                    selected=response, applied=active and first, changed=active and first)
        return response

    def _save(self, response):
        self.model.history.remember(response)


class TeamReplayTests(unittest.TestCase):
    def test_strict_prior_filtering_and_independent_switches(self):
        template = Spy()
        players = team.players(template, 11, "SN")
        for s in "SN":
            for version, agent in players[s].items():
                self.assertTrue(agent.model.optimize_mc)
                self.assertEqual(agent.model.optimize_team, version == "candidate")
                for name in team.PROFILES:
                    stop = 11 if name == "rollout_opponent" else 10
                    self.assertEqual([n for n, _ in getattr(agent.model, name).games], list(range(1, stop)))
        self.assertEqual(len(template.model.rollout_opponent.games), 12)
        template.model.rollout_opponent.games = ((1, {}), (3, {}))
        with self.assertRaisesRegex(ValueError, "rollout_opponent"):
            team.players(template, 3, "SN")

    def test_paired_observations_and_report_allowlist(self):
        game = fixture()
        Spy.requests.clear()
        result = team.replay(game, Spy())
        self.assertEqual(result["prior_games"], {k: [1] for k in team.PROFILES})
        self.assertEqual(result["summary"]["differences"], 1)
        self.assertEqual(result["summary"]["team_modes"]["relay"]["applied"], 1)
        calls = list(Spy.requests)
        for a, b in zip(calls[::2], calls[1::2]):
            self.assertTrue(a[0] and b[0])
            self.assertNotEqual(a[1], b[1])
            self.assertEqual(a[2], b[2])
        self.assertCountEqual(calls[-1][2]["hand"], ["SA", "D5"])
        first = result["decisions"][0]
        selected = first["candidate"]["monte_carlo"]["candidates"][1]
        self.assertEqual((selected["control_gained"], selected["control_lost"]), (3, 1))
        self.assertFalse(first["candidate"]["monte_carlo"]["after_retake"])
        self.assertTrue(result["decisions"][-1]["candidate"]["monte_carlo"]["after_retake"])
        self.assertEqual(result["summary"]["after_retake"]["completed"], 1)
        for k in team.TEAM_FIELDS:
            self.assertEqual(first["candidate"]["monte_carlo"]["candidates"][0][k], .5)
            self.assertNotIn(k, first["baseline"]["monte_carlo"]["candidates"][0])
        self.assertNotIn("must not escape", json.dumps(result))
        self.assertNotIn("initialHands", json.dumps(result))
        # Swapping hidden enemy cards does not change a recorded public request.
        game["initialHands"]["E"], game["initialHands"]["W"] = ["D7"], ["S4"]
        Spy.requests.clear()
        team.replay(game, Spy())
        self.assertEqual(Spy.requests, calls)

    def test_confirmation_counts_use_raw_control_and_reject_bad_votes(self):
        source = [dict(control=5, control_gained=0, control_lost=0),
                  dict(control=7, control_gained=3, control_lost=1)]
        rows = [{}, {}]
        team._control_counts(rows, source, 8, rates=False)
        self.assertEqual(rows[1], dict(control_gained=3, control_lost=1))
        for delta in (dict(control_gained=.375), dict(control_lost=-1),
                      dict(control_lost=0), dict(control_gained=6, control_lost=4)):
            with self.assertRaisesRegex(ValueError, "control counts"):
                team._control_counts(rows, [source[0], dict(source[1], **delta)], 8, rates=False)

    def test_missing_switch_is_rejected(self):
        agent = Spy()
        del agent.model.optimize_team
        with self.assertRaisesRegex(ValueError, "optimize_team"):
            team.replay(fixture(), agent)
