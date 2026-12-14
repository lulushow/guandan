from collections import Counter
import unittest
from unittest.mock import patch

from analyze_game import pressure_details
from chain_risk import make_risk
from counter_model import CounterChoices, _COPIES, _strongest
from danlm_history import Event
from pressure import (_advantage, _assessment, _cover, _intact, _post_bomb,
                      _select, compare_ordinary)
from reserve_model import ReserveModel
from rules import DECK, classify, generate, mask


def move(s):
    return classify(s.split())


def fixed(east, west):
    req = dict(stage="R1", game_no=1, seat="S")
    counts = dict(S=10, N=2, E=len(east.split()), W=len(west.split()))
    pool = Counter((east+" "+west+" H3 C7").split())
    model = make_risk(CounterChoices(), req, counts, pool, [], ReserveModel())
    a,b = [sum(sum(_COPIES[c][:n]) for c,n in Counter(s.split()).items()) for s in (east,west)]
    model.draws = [(_strongest(a),_strongest(b))]
    model.allocations = [(a,b,1.)]
    return model


def trial():
    base = dict(early_loss=0, first_bomb=1, enemy_bomb=1, first_bomb_exit=0, first_bomb_retake=1,
                team_lead=11, plain_retake=2, team_bomb=1, first_plain=15,free_lead=4)
    return dict(pairs=20, unique_deals=20, gained=5, lost=1, alternative=base,
                candidate_first=15, alternative_first=11, held_gained=3, held_lost=1,
                held_candidate_first=13, held_alternative_first=11,
                candidate=dict(base,first_bomb=6,enemy_bomb=6,first_bomb_retake=5,team_lead=15))


def position(hand, *, counter=False):
    hand = hand.split()
    preceding = move("C3 D3 H3 S3") if counter else None
    unseen = Counter(DECK) - Counter(hand) - Counter(preceding.cards if preceding else ())
    events = []
    for card in list(unseen.elements())[:27-len(hand)]:
        events.append(Event("S",move(card).response(),False))
        events.extend(Event(s,{"action":"pass"},False) for s in "ENW")
    if preceding:
        events[-3] = Event("E",preceding.response(),False)
    req = dict(seat="S", hand=hand, stage="DEBUG", game_no=10, finished=[], seq=len(events)+1,
               current_trick=[dict(e.response,seat=e.seat) for e in events[-3:]])
    return req,events


class PressureTests(unittest.TestCase):
    def test_strength_must_beat_not_tie_a_rival_pair(self):
        model = fixed("C9 S9 D5","C4 D4 S6")
        small = move("D7 S7")
        beat = _assessment(model,small,move("C10 D10"),None)
        tie = _assessment(model,small,move("H9 D9"),None)
        self.assertGreater(beat["plain_cover"],0.)
        self.assertEqual(tie["plain_cover"],0.)
        self.assertAlmostEqual(beat["plain_cut"]+beat["keep"]+beat["bomb_cut"],1.)

    def test_higher_straight_is_a_reply_but_lone_flush_is_a_bomb(self):
        small = move("S2 D3 H4 C5 D6")
        high = move("D7 C8 S9 S10 HJ")
        above = fixed("S3 S4 S5 S6 D7 C9","H6 D4 C8")
        self.assertGreater(_assessment(above,small,high,None)["plain_cover"],0.)
        suited = fixed("S3 S4 S5 S6 S7 C9","H6 D4 C8")
        self.assertEqual(_assessment(suited,small,high,None)["plain_cover"],0.)

    def test_drawing_bomb_requires_an_intact_larger_reserve(self):
        strong = move("CA DA HA SA")
        small = move("C5 D5 H5 S5")
        model = fixed("C9 D9 S9 H9 C4","D3 S4")
        lucky = _assessment(model,move("RJ"),None,strong)
        weak = _assessment(model,move("RJ"),None,small)
        self.assertGreater(lucky["bomb_cover"],0.)
        self.assertEqual(weak["bomb_cover"],0.)
        # An opponent who can clear all four cards takes priority over our reserve.
        out = fixed("C9 D9 S9 H9","D3 S4")
        risk = _assessment(out,move("RJ"),None,strong)
        self.assertEqual((risk["exit_now"],risk["bomb_cover"]),(1.,0.))

    def test_cannot_budget_one_card_for_both_cover_and_counter(self):
        hand = "D3 S3 CA DA HA SA BJ H6".split()
        lead = move("D3 S3")
        rest = mask(hand)-lead.bits
        moves = generate(hand)
        reserve = _intact(rest,[m for m in moves if m.tier>1])
        self.assertIsNone(_cover(rest,lead,moves,reserve))
        self.assertIsNotNone(_cover(rest,lead,moves,None))

    def test_isolate_post_bomb_and_never_lure_if_opponent_short(self):
        events = [Event("S",move("C6 H6 S6 D6").response(),False)]
        events += [Event(s,{"action":"pass"},False) for s in "ENW"]
        self.assertTrue(_post_bomb(events,"S"))
        self.assertFalse(_post_bomb(events,"N"))
        old = dict(keep=.1,plain_cover=0.,bomb_cut=.02,bomb_cover=.02,exit_now=0.,bomb_near_exit=0.)
        new = dict(old,keep=.3,bomb_cut=.42,bomb_cover=.42)
        self.assertEqual(_advantage(new,old,"lead",7,[9,13])[0],"draw_bomb")
        for mode, left, enemies in (("post_bomb",7,[9,13]),("follow",3,[9,13]),("lead",7,[6,13])):
            self.assertIsNone(_advantage(new,old,mode,left,enemies))
        self.assertIsNone(_advantage(dict(new,exit_now=.02),old,"lead",7,[9,13]))
        self.assertIsNone(_advantage(dict(new,bomb_near_exit=.06),old,"lead",7,[9,13]))

    def test_bomb_count_alone_does_not_justify_a_switch(self):
        data = trial()
        self.assertEqual(_select("draw_bomb",data,.02,"lead"),"draw_bomb")
        for changes in (dict(first_bomb_retake=0),dict(team_lead=9),dict(first_bomb_exit=1),
                        dict(early_loss=1)):
            item = dict(data,candidate=dict(data["candidate"],**changes))
            self.assertNotEqual(_select("draw_bomb",item,.01,"lead"),"draw_bomb")
        self.assertNotEqual(_select("pressure",dict(data,lost=7),.01,"follow"),"pressure")
        self.assertNotEqual(_select("pressure",data,.01,"post_bomb"),"pressure")
        self.assertEqual(_select("draw_bomb",dict(data,held_lost=4),.01,"lead"),"depends_on_bomb")
        more = dict(data,candidate=dict(data["candidate"],team_bomb=9),lost=5,held_lost=3)
        self.assertEqual(_select("draw_bomb",more,.01,"lead"),"depends_on_bomb")
        self.assertEqual(_select("pressure",dict(data,lost=4),.01,"lead",1),"slow_exit")
        later = dict(data,candidate=dict(data["candidate"],first_bomb=0))
        self.assertEqual(_select("pressure",later,.01,"post_bomb"),"post_bomb_risk")

    def test_do_not_overrule_partner_finish_or_incomplete_history(self):
        a, b = move("C8"), move("D9")
        req = dict(seat="S",hand="C8 D9 D3 H4 S5".split(),stage="DEBUG",game_no=2,
                   finished=[],seq=1,current_trick=[dict(move("S7").response(),seat="N")])
        for ctx, budget in ((req,float("inf")),(dict(req,current_trick=[],seq=3),float("inf")),
                            (dict(req,current_trick=[],stage="CHECK"),float("inf")),
                            (dict(req,current_trick=[],finished=[dict(seat="E",rank=1)]),float("inf")),
                            (dict(req,current_trick=[]),0.)):
            trace = {}
            result = compare_ordinary(ctx,[],[(a,.8),(b,.79)],a.response(),budget,
                                      CounterChoices(),ReserveModel(),trace)
            self.assertIsNone(result)
            self.assertFalse(trace)

    def test_complete_ordinary_selection_and_fail_closed_on_timeout(self):
        req, events = position("D5 S2 CK DK HK SK H7 C8")
        low, high, reserve = move("D5"), move("S2"), move("CK DK HK SK")
        scored = [(low,.8),(high,.79),(reserve,-.2)]
        before = dict(keep=.04,plain_cut=.93,bomb_cut=.03,bomb_cover=.03,plain_cover=0.,
                      exit_now=0.,bomb_near_exit=0.)
        after = dict(before,keep=.60,plain_cut=.10,bomb_cut=.30,bomb_cover=.30)
        for response in (trial(),TimeoutError()):
            trace = {}
            with patch("pressure._assessment",side_effect=[before,after]), \
                    patch("pressure.paired_pressure",side_effect=[response]) as paired:
                result = compare_ordinary(req,events,scored,low.response(),float("inf"),
                                          CounterChoices(),ReserveModel(),trace)
            self.assertTrue(paired.call_args.kwargs["hold_test"])
            info = trace["pressure"]
            self.assertEqual(info["proposal"]["reserve"],reserve.response())
            if isinstance(response,TimeoutError):
                self.assertIsNone(result)
                self.assertTrue(info["timeout"])
                self.assertNotIn("trial",info)
            else:
                self.assertEqual(result,("draw_bomb",high.response()))
                text = "\n".join(pressure_details(info))
                self.assertIn("保炸",text)
                self.assertIn("13 / 11",text)
                self.assertIn("本队接回 5 次",text)
                self.assertNotIn("H7",text)

    def test_reclaim_requires_a_safe_follow_up_and_a_short_tail(self):
        bomb = move("CK DK HK SK")
        for extra, reason in (("", "reclaim_bomb"), (" D7 SA C8 D9 H3 SJ", "fragile_chain"),
                              (" D7 S6 C8 D9 H5 SJ C10 D4 S7 D8 DJ SQ", "no_gain")):
            req, events = position("CK DK HK SK D5 S5" + extra,counter=True)
            trace = {}
            with patch("pressure._assessment",return_value=dict(keep=.9,bomb_cut=.1,exit_now=0.)), \
                    patch("pressure.paired_pressure",return_value=trial()) as paired:
                result = compare_ordinary(req,events,[(None,.8),(bomb,.79)],{"action":"pass"},
                                          float("inf"),CounterChoices(),ReserveModel(),trace)
            self.assertEqual(trace["pressure"]["reason"],reason)
            if not extra:
                self.assertEqual(result,("reclaim_bomb",bomb.response()))
                self.assertIsNone(paired.call_args.args[3])
                self.assertEqual(trace["pressure"]["follow_up"]["turns"],1)
            else:
                paired.assert_not_called()
                self.assertIsNone(result)

    def test_long_hand_retains_the_highest_single_and_pair(self):
        req,events = position("C7 D7 BJ RJ CK DJ SQ C8 D3 H4 C4 D9 S10 H5 D6")
        for before,after in (("C7 D7","C8"),("BJ","RJ")):
            low,high = move(before),move(after)
            trace = {}
            result = compare_ordinary(req,events,[(low,.8),(high,.79)],low.response(),
                                      float("inf"),CounterChoices(),ReserveModel(),trace)
            self.assertIsNone(result)
            self.assertEqual(trace["pressure"]["reason"],"preserve_hand")
