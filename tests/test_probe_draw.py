"""The retrospective probe forces exactly one move before reverting all policies."""
from unittest import TestCase
from unittest.mock import Mock, patch

from review import probe_draw as probe
from rules import SEATS, classify


class DrawProbeTests(TestCase):
    def test_empty_set_does_not_impute_success(self):
        data = probe.summary([])
        self.assertEqual(data["net_first"],0)
        self.assertIsNone(data["proposal"]["bomb_control"]["rate"])

    def test_same_bomb_can_have_different_recovery_and_head_outcomes(self):
        rows = []
        for candidate,original in [(True,False),(False,True)]:
            event = dict(left=4,outcome="bomb_cut",plain_answer=False)
            rows.append(dict(proposal=dict(event,control=candidate,first=not candidate,calls={}),
                             original=dict(event,control=original,first=not original,calls={}),
                             held_net=None,flip="lost" if candidate else "gained"))
        data = probe.summary(rows)
        self.assertEqual(data["proposal"]["bomb_cut"]["hits"],2)
        self.assertEqual(data["direct_bombs"]["both"],2)
        self.assertEqual(data["direct_bombs"]["only_proposal"],0)
        self.assertEqual(data["original"]["bomb_control"]["hits"],1)
        self.assertEqual(data["net_first"],0)
        self.assertEqual(data["trials"]["pairs"],0)

    def test_enemy_direct_bomb_exit_closes_branch(self):
        hands = dict(S=["S3","S5"], E=["D6","S6","H6","C6"], N=["D9"], W=["S8"])
        agents = {s:Mock() for s in SEATS}
        agents["E"].act.return_value=classify(hands["E"]).response()
        with patch.object(probe.test,"players",return_value=agents) as players, \
                patch.object(probe.test,"observed_action") as observed:
            result = probe.branch(hands,101,[],"S",classify(["S3"]).response())
        players.assert_called_once_with("")
        observed.assert_called_once()
        self.assertEqual(result["outcome"],"bomb_cut")
        self.assertEqual(result["first_seat"],"E")
        self.assertFalse(result["control"])
        self.assertEqual(result["calls"]["decisions"],1)
        self.assertEqual(result["opportunities"],[dict(seat="E",bomb=True,plain=True,used=True)])

    def test_only_exposed_opponents_count_as_possible_bombers(self):
        hands = dict(S=["S3","C3","S5"], E=["D4","H4"], N=["D9"], W=["S8"]*2+["H8","C8"])
        agents = {s:Mock() for s in SEATS}
        agents["E"].act.return_value=classify(hands["E"]).response()
        with patch.object(probe.test,"players",return_value=agents), \
                patch.object(probe.test,"observed_action"):
            event = probe.branch(hands,102,[],"S",classify(["S3","C3"]).response())
        self.assertEqual(event["opportunities"],[dict(seat="E",bomb=False,plain=True,used=False)])
