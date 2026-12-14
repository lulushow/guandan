"""Separation of public forecasts and retrospective labels."""
import unittest
from unittest.mock import patch

from counter_model import CounterChoices
from reserve_model import ReserveModel
from review.audit_chain import attach_labels, first_associations, labels, predictions, run, summarize
from review.debug1_branches import ReplayState
from rules import DECK, SEATS, classify


def game(hands, cards, no=1):
    state = ReplayState(hands)
    steps = []
    for text in cards:
        move = classify(text.split()) if text else None
        action = move.response() if move else {"action":"pass"}
        steps.append(dict(action, seq=state.seq, seat=state.seat, cardType=move.kind if move else None))
        state.advance(action)
    return dict(initialHands=hands, firstSeat="S", steps=steps, gameNo=no, gameId=str(no),
                opponentSeats=["E", "W"], mySeats=["S", "N"])


def start(no=1):
    hands = {s:list(DECK[i*27:(i+1)*27]) for i, s in enumerate(SEATS)}
    return game(hands, ["S3 S3 H3 H3", "", "", "", "S4", "S7"], no)


class ChainAuditTests(unittest.TestCase):
    def test_lower_bomb_can_cut_without_being_a_declined_counter(self):
        hands = dict(S="SA HA DA CA S2 S3".split(), E=["D6"], N=["S8"],
                     W="CK DK HK SK H3".split())
        match = game(hands, ["SA HA DA CA", "", "", "", "S2", "", "", "CK DK HK SK"])
        truth = labels(match, {1, 5})
        self.assertEqual(truth[1]["outcome"], "free")
        self.assertFalse(truth[1]["bomb_capacity"])
        self.assertFalse(truth[5]["plain_capacity"])
        self.assertTrue(truth[5]["bomb_capacity"])
        self.assertEqual((truth[5]["outcome"], truth[5]["next_step"]), ("bomb", 8))

    def test_emptying_on_first_free_lead_cannot_be_interrupted(self):
        hands = dict(S="SA HA DA CA S2".split(), E=["RJ"], N=["S8"], W=["D3"])
        match = game(hands, ["SA HA DA CA", "", "", "", "S2", "RJ"])
        self.assertEqual(labels(match, {5})[5], dict(outcome="exit"))

    def test_partner_censors_behavior_but_opponent_capability_is_known(self):
        hands = dict(S="SA HA DA CA S2 S3".split(), E=["D6"], N=["BJ"], W=["RJ"])
        match = game(hands, ["SA HA DA CA", "", "", "", "S2", "", "BJ"])
        truth = labels(match, {1, 5})
        self.assertEqual(truth[5]["outcome"], "partner")
        self.assertTrue(truth[5]["plain_capacity"])
        pred = dict(ability=.7, bomb_capacity=.1, plain_capacity=.6)
        row = dict(actual=truth[1], old=dict(capacity=.3, counter_risk=.1),
                   new=dict(capacity=.1, counter_risk=.04), team_first=True, path="partner_take",
                   lead=dict(actual=truth[5], left=1, old=pred, new=pred))
        report = summarize([row])
        self.assertEqual(report["lead"]["ability"]["n"], 1)
        self.assertEqual(report["lead"]["plain_cut"]["n"], 0)
        self.assertEqual(report["lead"]["partner_censored"], 1)

    def test_predictions_are_invariant_to_hidden_assignments_and_future_actions(self):
        first = start()
        # Change who holds what, and change the enemy response after the lead.
        hands = dict(first["initialHands"])
        hands["E"], hands["W"] = hands["W"], hands["E"]
        second = game(hands, ["S3 S3 H3 H3", "", "", "", "S4", "SA"])
        def forecast(match):
            return predictions(match, CounterChoices(), ReserveModel())
        self.assertEqual(forecast(first), forecast(second))
        row, = forecast(first)
        self.assertEqual((row["step"], row["lead"]["step"]), (1, 5))
        self.assertNotIn("actual", row)
        first["ranks"] = [dict(seat="S", rank=1)]
        attach_labels(first, [row])
        self.assertEqual(row["path"], "ordinary_cut")
        self.assertEqual(row["lead"]["actual"]["next_seat"], "E")
        self.assertTrue(row["actual"]["bomb_capacity"])
        self.assertEqual(summarize([row])["bomb"]["declined_legal"], 1)

    def test_joint_audit_uses_public_information_and_a_real_control(self):
        first = start()
        hands = dict(first["initialHands"])
        hands["E"], hands["W"] = hands["W"], hands["E"]
        other = game(hands, ["S3 S3 H3 H3", "", "", "", "S4", "SA"])
        def run_joint(match):
            return predictions(match,CounterChoices(),ReserveModel(),joint=True)
        row, = run_joint(first)
        self.assertEqual([row],run_joint(other))
        self.assertEqual(row["new"]["method"],"joint")
        self.assertNotEqual(row["old"]["method"],"joint")
        first["ranks"] = [dict(seat="S",rank=1)]
        attach_labels(first,[row])
        score = summarize([row],joint=True)["lead"]["bomb_cut"]
        self.assertIn("old",score)
        self.assertIn("new",score)

    def test_another_bomb_on_the_free_lead_starts_a_new_trial(self):
        match = game(start()["initialHands"], ["S3 S3 H3 H3", "", "", "", "S4 S4 H4 H4"])
        first, second = predictions(match, CounterChoices(), ReserveModel())
        self.assertEqual(first["lead"]["step"], second["step"])
        self.assertIsNone(second["lead"])

    def test_associations_separate_exits_and_count_each_game_once(self):
        first = dict(game=1, path="first_exit", team_first=True, lead={"left":0})
        cut = dict(game=1, path="bomb_cut", team_first=True,
                   lead=dict(left=1, actual=dict(next_out=False)))
        loss = dict(game=2, path="ordinary_cut", team_first=False,
                    lead=dict(left=5, actual=dict(next_out=True)))
        summary = first_associations([first, cut, loss], {1:True, 2:False, 3:True})
        self.assertEqual(summary["game_chain"], dict(n=1, team_first=1))
        self.assertEqual(summary["game_no_chain"], dict(n=1, team_first=0))
        self.assertEqual(summary["game_no_bomb"], dict(n=1, team_first=1))
        self.assertEqual(summary["open_cut"], dict(n=1, team_first=1))
        self.assertEqual(summary["open_second"]["n"], 0)

    def test_walk_forward_uses_only_prior_games_and_skips_duplicates(self):
        ordered = []
        def observe(match, choices, profile):
            match["ranks"] = [dict(seat="S", rank=1)]
            ordered.append((match["gameNo"], [n for n, _ in choices.games], [n for n, _ in profile.games]))
            return []
        def verified(match):
            return dict(id=match["gameId"], no=match["gameNo"], rows=[])
        with patch("review.audit_chain.read_export", return_value=[start(3), start(), start()]), \
                patch("review.audit_chain.choice_sample", side_effect=verified), \
                patch("review.audit_chain.reserve_sample", side_effect=verified), \
                patch("review.audit_chain.predictions", side_effect=observe), \
                patch("review.audit_chain.attach_labels"):
            with self.assertRaisesRegex(ValueError, "No eligible bombs"):
                run(None)
        self.assertEqual(ordered, [(1, [], []), (3, [1], [1])])
