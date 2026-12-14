"""Physical allocations, overlapping kinds of replies, and first-exit attribution."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analyze_game import detail_text
from bomb_timing import _trial_adjustment, bomb_timing
from chain_risk import can_follow_plain, make_risk, response_risk
from counter_model import CounterChoices, _COPIES, _strongest
from danlm_history import Event
from head_rollout import PAIRS, _draws, _policy, _race, cards, paired_head
from hold_belief import HoldBelief
from opponent_model import Frequencies
from reserve_model import ReserveModel
from rules import classify, generate, mask


INF = float("inf")
FOUR = classify("SQ CQ DQ HQ".split())
PASS = {"action":"pass"}


def bits(text):
    return sum(sum(_COPIES[c][:n]) for c, n in Counter(text.split()).items())


def fixed(east, west, own=8):
    req = dict(seat="S", stage="R1", game_no=1)
    counts = dict(S=own, N=1, E=len(east.split()), W=len(west.split()))
    risk = make_risk(CounterChoices(), req, counts, Counter((east+" "+west+" C9").split()),
                     [], ReserveModel(), INF)
    a, b = bits(east), bits(west)
    risk.draws = [(_strongest(a), _strongest(b))]
    risk.allocations = [(a,b,1.)]
    return risk


class ChainRiskTests(unittest.TestCase):
    def test_holding_odds_active_even_without_pass_evidence(self):
        req = dict(seat="N",stage="DEBUG",game_no=2)
        profile = ReserveModel()
        profile.games = ((1, dict(hold=[[6,2,2,.1]],choices=[])),)
        pool = Counter("CK DK SK HK D5 C5".split())
        counts = dict(N=9, E=4, S=1, W=1)
        model = make_risk(CounterChoices(),req,counts,pool,[],profile)
        p = model.estimate(FOUR)
        self.assertEqual(p["evidence"], 0)
        self.assertGreater(p["capacity"], p["uniform_capacity"])
        self.assertAlmostEqual(p["uniform_capacity"], 1/15)
        self.assertEqual(model.estimate(classify("CA SA DA HA".split()))["capacity"], 0.)
        official = make_risk(CounterChoices(),dict(req,stage="R1"),counts,pool,[],profile)
        self.assertAlmostEqual(official.estimate(FOUR)["capacity"], 1/15)

    def test_higher_card_in_intact_bomb_is_not_a_loose_single(self):
        events = [Event("S",classify(["S9"]).response(),False), Event("E",PASS,False)]
        belief = HoldBelief(dict(seat="S"),events,protect_groups=True)
        self.assertEqual(belief.weight({"E":bits("HK DK SK CK")}), 1.)
        self.assertLess(belief.weight({"E":bits("HK DK SK CK SA")}), 1.)

    def test_pure_flush_is_not_double_counted_as_ordinary(self):
        lead = classify("D3 C4 D5 S6 D7".split())
        self.assertFalse(can_follow_plain(bits("S7 S8 S9 S10 SJ"),lead))
        self.assertTrue(can_follow_plain(bits("S7 S8 S9 S10 SJ D7"),lead))
        self.assertTrue(can_follow_plain(bits("S7 S8 S9 S10 H2"),lead))

    def test_declining_an_earlier_bomb_does_not_spend_it(self):
        risk = fixed("C8 D8 H8 S8 D3","D6 H6")
        lead = classify(["RJ"])
        p = response_risk(risk, lead, FOUR)
        self.assertEqual((p["bomb_capacity"],p["plain_capacity"]), (1.,0.))
        self.assertEqual((p["bomb_cut"],p["plain_cut"],p["survive"]), (.5,0.,.5))
        self.assertEqual(response_risk(risk,lead,FOUR, classify(["BJ"]))["through"], .25)

    def test_first_responding_seat_and_no_overlap(self):
        # East can either bomb or follow and west can leave immediately.
        risk = fixed("CK DK HK SK D3","SA")
        p = response_risk(risk, classify(["C5"]))
        self.assertEqual((p["bomb_capacity"],p["plain_capacity"]), (1.,1.))
        self.assertEqual((p["bomb_cut"],p["plain_cut"],p["immediate_exit"]), (.5,.5,.25))
        self.assertEqual(p["survive"],0.)
        risk.first = 1
        risk.responses.clear()
        q = response_risk(risk, classify(["C5"]))
        self.assertEqual((q["plain_cut"],q["immediate_exit"]), (1.,1.))

    def test_forced_finish_and_assignment_conservation(self):
        risk = fixed("CK DK HK SK","C7",own=5)
        self.assertEqual(response_risk(risk,classify(["RJ"]))["immediate_exit"], 1.)
        self.assertEqual(response_risk(risk,classify(["RJ"]),FOUR)["survive"], 1.)
        self.assertEqual(Counter(cards(bits("D9 D9 H2 S4"))),Counter("D9 D9 H2 S4".split()))
        for a,b in _draws(risk):
            self.assertFalse(a & b)
            self.assertEqual(len(cards(sum(risk.stock)^a^b)),1)
        risk.cutoff = 0.
        with self.assertRaises(TimeoutError):
            response_risk(risk,classify(["S3"]))

    def test_joint_path_never_multiplies_independent_unconditional_survivals(self):
        risk = fixed("CK DK HK SK","C7")
        small = (bits("S3 D3 H3 C6"),bits("C7"))
        risk.draws.append(tuple(map(_strongest, small)))
        risk.allocations.append((*small,1.))
        # Only the same half of all deals supports either high single.
        p = response_risk(risk, classify(["RJ"]), second=classify(["BJ"]))
        self.assertEqual((p["survive"],p["through"]),(.5,.5))


class RaceTests(unittest.TestCase):
    def test_expensive_counter_is_not_always_declined_with_long_hands(self):
        text = "CK SK DK HK S3 D4 C5 D6 H7 C8 D9"
        hand = text.split()
        risk = fixed(text,"D8 H10")
        counts = dict(S=9,E=len(hand),N=12,W=2)
        args = (generate(hand),mask(hand),"E",FOUR,"S",counts,risk)
        self.assertEqual(_policy(*args,0.1).tier,2)
        self.assertIsNone(_policy(*args,0.9))

    def test_counter_can_give_partner_the_first_exit(self):
        # West has the lead. South spends four queens, East counters with
        # kings, then North can win immediately with four aces.
        hands = dict(S=[*FOUR.cards,"S3"],E="CK SK DK HK H7".split(),
                     N="CA SA HA DA".split(),W="C4 H9".split())
        menus = {s:generate(hand) for s,hand in hands.items()}
        stats = Counter()
        result = _race("S",hands,menus,classify(["C8"]),"W",FOUR,INF,
                       classify(["S3"]), model=fixed("CK SK DK HK H7","C4 H9"),
                       draws=[.1]*8,stats=stats)
        self.assertEqual(result,(True,False))
        self.assertEqual(stats,Counter(countered=1,countered_wins=1,mate_first=1,countered_mate_first=1))

    def test_countered_partner_win_partially_offsets_cost_without_double_penalty(self):
        trial = dict(unique_deals=20,pairs=20,countered=12,countered_wins=9,countered_mate_first=6)
        follow = dict(turns=3,next_play=classify(["C4"]).response())
        for suggestion, expected in ((0.,.015),(-.04,0.),(-.07,-.02)):
            with patch("bomb_timing.paired_head",return_value=dict(trial,adjustment=suggestion)):
                change = _trial_adjustment({},SimpleNamespace(),FOUR,None,follow.copy(),INF,{},-.05)
            self.assertAlmostEqual(change,expected)
        with patch("bomb_timing.paired_head",return_value=dict(trial,adjustment=0.)):
            change = _trial_adjustment({},SimpleNamespace(),FOUR,None,dict(follow,turns=1),INF,{},.06)
            self.assertAlmostEqual(change,.02)

    def test_neutral_stages_ignore_debug_only_prior(self):
        req = dict(seat="S",stage="R1",game_no=99)
        pool = Counter("SK HK DK CK SA S4 C3 D3".split())
        counts = dict(S=7,E=4,N=2,W=2)
        profile = ReserveModel()
        prev = make_risk(CounterChoices(),req,counts,pool,[],profile)
        profile.games = ()
        after = make_risk(CounterChoices(),req,counts,pool,[],profile)
        self.assertEqual(prev.estimate(FOUR),after.estimate(FOUR))
        self.assertEqual(prev.lifts,((1.,0),(1.,0)))

    def test_passing_gives_previous_owner_lead_and_partner_counts_as_team(self):
        hands = dict(S=["D4","C5"], E=["D5"], N=["D6"], W=["D8"])
        menus = {s:generate(hand) for s,hand in hands.items()}
        high = classify(["RJ"])
        self.assertFalse(_race("S",hands,menus,high,"E",None,INF)[0])
        self.assertTrue(_race("S",hands,menus,high,"N",None,INF)[0])

    def test_pairing_uses_identical_draws_and_avoids_absent_support(self):
        risk = fixed("C4 H5","D9 S8",own=6)
        req = dict(seat="S", hand=[*FOUR.cards,"SA","S5"],
                   current_trick=[dict(classify(["D4"]).response(),seat="W")])
        observed = []
        def race(seat,hands,menus,target,owner,choice,cutoff,next_play=None, **kwargs):
            observed.append((hands,choice,kwargs["draws"]))
            return bool(choice), bool(next_play)
        with patch("head_rollout._race",side_effect=race):
            line = paired_head(req,risk,FOUR,None,classify(["SA"]),INF)
        self.assertEqual((line["gained"],line["lost"],line["unique_deals"]),(PAIRS,0,1))
        self.assertEqual(line["adjustment"],0.)
        self.assertEqual(len(observed),PAIRS * 2)
        for a,b in zip(observed[::2],observed[1::2]):
            self.assertIs(a[0],b[0])
            self.assertIs(a[2],b[2])
            self.assertEqual((a[1],b[1]),(FOUR,None))

    def test_cannot_override_protected_reserve_or_short_path(self):
        mock = SimpleNamespace()
        for data, guard in ((dict(guard="late_counter"),"late_counter"),
                            (dict(continuation=.8,uncontested_exit=.1),"fragile_chain")):
            trace = {}
            follow = dict(data,next_play=classify(["S3"]).response())
            with patch("bomb_timing.paired_head",return_value=dict(adjustment=.03)):
                value = _trial_adjustment({},mock,FOUR,None,follow,INF,trace)
            self.assertEqual(value,0.)
            self.assertEqual(follow["guard"],guard)
            self.assertEqual(trace["head_trial"]["applied"],0.)

    def test_rollout_timeout_preserves_completed_reserve_adjustment(self):
        hand = [*FOUR.cards, *"H6 D6 S6 H4 C4 RJ".split()]
        req = dict(hand=hand,seat="S",stage="R1",game_no=1,seq=1,finished=[])
        counts = dict(S=10, E=7, N=7, W=7)
        model = SimpleNamespace(counts=counts,owner="W",prior_games=0,stats=Frequencies())
        pool = Counter("C3 D3 H3 D4 S4 D5 S5 D7 H7 D8 H8 S9 D9 C9 H10 SJ HJ SK CK HK DK".split())
        trace = {}
        with patch("bomb_timing.public_remainder",return_value=(counts,pool)), \
                patch("bomb_timing._reserve_cost",return_value=.06), \
                patch("bomb_timing.paired_head",side_effect=TimeoutError):
            pick = bomb_timing(req,[],model,[(None,.19),(FOUR,.20)],FOUR.response(),INF,trace,
                               choices=CounterChoices(),control=True,profile=ReserveModel())
        self.assertEqual(pick,("hold_bomb",PASS))
        self.assertTrue(trace["head_trial"]["timeout"])
        self.assertAlmostEqual(trace["bomb_timing"]["adjustment"],-.06)

    def test_trial_logs_are_separate_from_actual_head_result(self):
        trace = dict(head_trial=dict(pairs=20,candidate_first=10,alternative_first=17,
                     gained=1,lost=8,adjustment=-.04,applied=0.,action=FOUR.response(),alternative=PASS),
                     post_bomb=dict(selected=classify(["D4"]).response(),
                                    interruption=dict(bomb_cut=.15,plain_cut=.6,survive=.25)))
        output = detail_text({"response":PASS},trace)
        for item in ("成对推演 20 组", "10 / 17", "建议调整 -0.0400", "计入该候选的调整 0.0000",
                     "普通牌截断 0.6000", "用炸截断 0.1500"):
            self.assertIn(item,output)
