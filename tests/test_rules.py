import unittest, random, time
from rules import *
from agent import Agent,History

class RulesTests(unittest.TestCase):
    def test_forfeits_separate_consecutive_transport_and_cumulative_violations(self):
        from simulate import record_result
        violations, consecutive = Counter(), Counter()
        for side, error in [(0, "TIMEOUT"), (0, None), (0, "HTTP_ERROR"),
                            (1, None), (0, "TRANSPORT_FAILURE")]:
            self.assertFalse(record_result(side, error, violations, consecutive))
        self.assertTrue(record_result(0, "TIMEOUT", violations, consecutive))
        for _ in range(4):
            self.assertFalse(record_result(1, "CANNOT_BEAT", violations, consecutive))
        self.assertTrue(record_result(1, "LEADING_PASS", violations, consecutive))

    def test_complete_natural_suit_choices_for_endgame(self):
        from itertools import combinations
        threes = ('S3', 'H3', 'D3', 'C3')
        fours = ('S4', 'H4', 'D4', 'C4')
        fives = ('S5', 'H5')
        expected = {mask(a + b + fives) for a in combinations(threes, 2)
                    for b in combinations(fours, 2)}
        generated = generate(threes + fours + fives, variants=None)
        self.assertEqual({m.bits for m in generated if m.kind == 'TRIPLE_PAIR'}, expected)

    def test_types(self):
        cases={'SINGLE':'S6','PAIR':'S9 C9','TRIPLET':'SQ DQ CQ','TRIPLET_WITH_PAIR':'SQ DQ CQ S6 C6','STRAIGHT':'SA H2 D3 S4 C5','TRIPLE_PAIR':'SA HA S2 H2 S3 H3','STEEL_PLATE':'SK HK DK SA HA DA','BOMB':'SA DA CA HA','STRAIGHT_FLUSH':'S7 S8 S9 S10 SJ','FOUR_JOKERS':'BJ BJ RJ RJ'}
        for k,c in cases.items():self.assertEqual(classify(c.split()).kind,k)
    def test_order(self):
        for c in ['SA HA DA SK HK DK','SJ HQ DK SA C2','S3 S4 S5 S6','S3 H4 D5 C6 S7 H8','S3 S3 H3 S4 H4 D4 S5 H5 D5']:
            with self.assertRaises(ValueError):classify(c.split())
        self.assertEqual(classify('SA HA DA S2 H2 D2'.split()).main,2)
        self.assertEqual(classify('SK HK DK SA HA DA'.split()).main,14)
    def test_wildcard(self):
        cards='S8 S9 S10 H2 H2'.split();m=classify(cards,{'H2':'SJ,SQ'});self.assertEqual((m.kind,m.main),('STRAIGHT_FLUSH',12))
        for w in [{'H2':'SJ,SK'},{'H2':'SJ,RJ'},{'H2':'SJ'}]:
            with self.assertRaises(ValueError):classify(cards,w)
        self.assertIsNone(validate(cards,m.response(),None))
    def test_bombs(self):
        four=classify('SA HA DA CA'.split());five=classify('S3 S3 H3 H3 D3'.split());sf=classify('SA S2 S3 S4 S5'.split());six=classify('S3 S3 H3 H3 D3 D3'.split());j=classify('BJ BJ RJ RJ'.split())
        for a,b in zip([five,sf,six,j],[four,five,sf,six]):self.assertTrue(beats(a,b));self.assertFalse(beats(b,a))
        self.assertFalse(beats(classify(['S9','C9']),classify(['H9','D9'])))
        self.assertTrue(beats(classify('S7 S8 S9 S10 SJ'.split()),classify('H7 H8 H9 H10 HJ'.split())))
    def test_membership_pass(self):
        self.assertEqual(validate(['S3'],{'action':'play','cards':['S3','S3']},None),'CARD_NOT_IN_HAND')
        self.assertEqual(validate(['S3'],{'action':'pass'},None),'LEADING_PASS')
        self.assertIsNone(validate(['S3'],{'action':'pass'},classify(['S4'])))
    def test_masks(self):
        a=mask(['S3','S3','H2']);self.assertTrue(contains(a,mask(['S3','H2'])));self.assertFalse(contains(a,mask(['S3','H3'])));self.assertFalse(contains(a,mask(['H2','H2'])))
    def test_random_generation(self):
        rng=random.Random(17)
        for _ in range(30):
            hand=rng.sample(list(DECK),27)
            moves=generate(hand,time.monotonic()+.25)
            self.assertTrue(moves)
            for m in moves:self.assertIsNone(validate(hand,m.response(),None))
    def test_history_reset(self):
        h=History();req={'round':1,'stage':'R1','game_no':1,'seq':1,'seat':'S','hand':['S3','H3'],'current_trick':[{'seat':s,'action':'pass'} for s in 'ENW'],'finished':[]}
        h.update(req);req.update(seq=5,hand=['H3']);req['current_trick'][2]={'seat':'W','action':'play','cards':['S4']};h.update(req);h.update(req)
        self.assertEqual(h.seen['S']['S3'],1);self.assertEqual(h.seen['W']['S4'],1)
        req.update(game_no=2,seq=1,hand=['S3','H3']);req['current_trick'][2]={'seat':'W','action':'pass'};h.update(req);self.assertEqual(sum(map(lambda x:sum(x.values()),h.seen.values())),0)
    def test_agent(self):
        req={'round':0,'stage':'CHECK','game_no':0,'seq':0,'seat':'S','hand':['S8','S9','S10','H2','H2'],'current_trick':[{'seat':s,'action':'pass'} for s in 'ENW'],'finished':[],'level':'2'}
        a=Agent(.15);r=a.act(req);self.assertIsNone(validate(req['hand'],r,None));self.assertEqual(len(r['cards']),5);self.assertEqual(r,a.act(req))

    def test_checks_never_reuse_a_different_hand_or_reset_the_active_game(self):
        turn = {"seat": "S", "level": "2", "finished": [], "game_no": 1, "seq": 1,
                "hand": ["S3", "D6", "C7"],
                "current_trick": [{"seat": s, "action": "pass"} for s in "ENW"]}
        for profile in ("danlm", "balanced", "greedy"):
            agent = Agent(profile=profile)
            for stage, number in (("DEBUG", 0), ("R1", 1)):
                with self.subTest(profile=profile, stage=stage):
                    game = dict(turn, stage=stage, round=number)
                    first = agent.act(game)
                    self.assertIsNone(validate(game["hand"], first, None))
                    for card in ("SA", "HK"):
                        check = dict(turn, stage="CHECK", round=0, game_no=0, seq=0, hand=[card])
                        self.assertEqual(agent.act(check), {"action": "play", "cards": [card]})

                    retry = {}
                    self.assertEqual(agent.act(game, retry), first)
                    self.assertEqual(retry["reason"], "duplicate_request")
                    # Three passes return the lead to South.
                    hand = [card for card in game["hand"] if card not in first["cards"]]
                    following = agent.act(dict(game, seq=5, hand=hand))
                    self.assertIsNone(validate(hand, following, None))
                    self.assertEqual(agent.history.seen["S"], Counter(first["cards"]))
                    if agent.model is not None:
                        self.assertTrue(agent.model.history.complete)
                        self.assertEqual(len(agent.model.history.events), 4)
                        self.assertEqual(agent.model.history.events[0].response, first)
if __name__=='__main__':unittest.main()
