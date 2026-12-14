"""Reconstruct DEBUG 8/9 from the frozen seven-game release and action summaries."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Agent
from bomb_timing import _counter_risk
from endgame import public_remainder
from headrace import _threats
from opponent_model import Frequencies
from review.build_opponents import sample
from review.debug1_branches import ReplayState
from review.evaluate_opponents import counter_predictions
from review.replay_export import read_export, recorded_action, signature
from rules import DECK, POWER, SEATS, SUITS, WINDOW, beats, classify, generate, rank


EXPORT = ROOT / "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947"
OLD = ROOT / "guandan-opponents-20261213.zip"
JOURNAL = ROOT / "review/games_8_9_service.json"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def alternatives(state, seat, bomb):
    """Only used to audit the outcome afterwards. Never sent to the policy."""
    return {s: sorted({m.kind + "/" + str(m.n) + "/" + str(m.main)
                       for m in generate(state.hands[s], variants=None) if beats(m, bomb)})
            for s in SEATS if s not in seat}


def capacity(stock, east, west, bomb):
    """Exact uniform probability that E or W can beat our natural four-card bomb.

    This diagnostic applies after both H2 cards are accounted for. Treat each
    physical card as distinct. Enumerate minimal counters and use inclusion-
    exclusion on required subsets in each hand, enforcing disjointness.
    """
    # Bound the combinatorial work to the late positions under investigation.
    if bomb.tier != 2 or stock["H2"] or stock.total() > 40:
        return None
    cards = list(stock.elements())
    n = len(cards)
    suits, ranks = defaultdict(list), defaultdict(list)
    for i, card in enumerate(cards):
        suits[card].append(1 << i)
        ranks[rank(card)].append(1 << i)
    counters = {sum(group) for r, copies in ranks.items()
                for group in combinations(copies, 4 if POWER[r] > bomb.main else 5)}
    for suit in SUITS:
        for i in range(len(WINDOW) - 4):
            counters.update(sum(parts) for parts in product(*(suits[suit+r] for r in WINDOW[i:i+5])))
    if len(suits["RJ"] + suits["BJ"]) == 4:
        counters.add(sum(suits["RJ"] + suits["BJ"]))
    if len(counters) > 32:
        return None
    # Terms for the indicator that a seat holds none of these subsets.
    terms = {0: 1}
    for subset in sorted(counters):
        if len(terms) > 4096:
            return None
        for union, coeff in list(terms.items()):
            merged = union | subset
            if merged.bit_count() <= max(east, west):
                terms[merged] = terms.get(merged, 0) - coeff
                if terms[merged] == 0:
                    del terms[merged]
    groups = Counter()
    for a, x in terms.items():
        if a.bit_count() > east:
            continue
        for b, y in terms.items():
            if b.bit_count() <= west and not (a & b):
                groups[a.bit_count(), b.bit_count()] += x * y
    total = comb(n, east) * comb(n-east, west)
    safe = sum(c * comb(n-i-j, east-i) * comb(n-east-j, west-j)
               for (i,j),c in groups.items())
    assert 0 <= safe <= total
    return dict(unseen=n, east=east, west=west, layouts=total, capable=total-safe,
                probability=(total-safe)/total)


def counter_event(game, state, model, stock, counts, move, trace):
    risks = counter_predictions(state, stock, counts, move, model.stats, Frequencies())
    response = next((r for r in game["steps"][state.seq:state.seq+3] if r["action"] == "play"), None)
    actual = bool(response and response["seat"] not in game["mySeats"])
    legal = alternatives(state, game["mySeats"], move)
    if actual:
        assert legal[response["seat"]]
    return dict(seq=state.seq, seat=state.seat, cards=move.cards, kind=move.kind,
                left=counts[state.seat] - move.n, risk=risks, counter=actual, legal=legal,
                capacity=capacity(stock - Counter(state.hands[state.seat]), counts["E"], counts["W"], move),
                compared=bool(trace.get("bomb_timing")), override=trace.get("override"))


def game_report(game, live, control, log):
    assert sample(game) and game["mySeats"] == ["S", "N"]
    no = game["gameNo"]
    state = ReplayState(game["initialHands"])
    stock = Counter(DECK)
    decisions, bombs, opportunities = [], [], Counter()
    for row in game["steps"]:
        seat, seq = state.seat, state.seq
        action = recorded_action(row)
        move = classify(action["cards"], action.get("wildcard")) if action["action"] == "play" else None
        if seat in live:
            req = dict(state.request(), game_no=no, round=game["round"], stage=game["stage"])
            counts = row["handCountBefore"]
            jseat, size, jaction, ms = log[no, seq]
            assert (jseat, size, jaction) == (seat, counts[seat], action["action"])
            trace, old = {}, {}
            pick = live[seat].act(req, trace)
            original = control[seat].act(req, old)
            for t in (trace, old):
                assert not any(t.get(k) for k in ("fallback_reason", "truncated", "generation_budget_reached"))
            model = live[seat].model.opponents
            assert model.valid and model.prior_games == no - 1 and model.counts == counts
            assert signature(pick) == signature(action)
            decision = dict(seq=seq, seat=seat, count=size, platform_ms=row["latencyMs"], server_ms=ms,
                            actual=action, same_as_control=signature(original) == signature(pick),
                            control=original, prior_games=model.prior_games, raw=trace["top_candidates"][:2],
                            timing=trace.get("bomb_timing"), override=trace.get("override"))
            if not state.finished:
                choices = [m for m in generate(req["hand"], variants=None)
                           if m.tier > 1 and beats(m, state.target)]
                if choices and state.owner in game["opponentSeats"]:
                    label = "pass" if not move else "bomb" if move.tier > 1 else "ordinary"
                    opportunities[label] += 1
                    decision["available_bombs"] = sorted({(m.kind, m.n, m.main) for m in choices})
                if move and move.tier > 1 and move.n < size:
                    bombs.append(counter_event(game, state, model, stock, counts, move, trace))
                if no == 9 and seq in (61, 63, 77):
                    assert len(choices) == 1 and move is None
                    _, pool = public_remainder(req, live[seat].model.history.events)
                    assert pool == stock - Counter(req["hand"])
                    risk, n = _counter_risk(model, seat, counts, choices[0], _threats(pool, max(counts.values())))
                    decision["hypothetical_bomb"] = dict(cards=choices[0].cards, risk=risk, similar=n,
                            capacity=capacity(pool, counts["E"], counts["W"], choices[0]),
                            legal=alternatives(state, game["mySeats"], choices[0]))
            decisions.append(decision)
            for agent in (live[seat], control[seat]):
                agent._save(action)
        if move:
            stock.subtract(move.cards)
        state.advance(action)
    assert len(decisions) == sum(x == no for x, _ in log)
    first = next(r for r in game["steps"] if r["handCountAfter"][r["seat"]] == 0)
    brier = {k: sum((b["risk"][k] - b["counter"])**2 for b in bombs) / len(bombs)
             for k in ("model", "cold")} if bombs else None
    return dict(game=no, game_id=game["gameId"], result=game["result"], first=first["seat"],
                head_step=first["seq"], ranks=[r["seat"] for r in sorted(game["ranks"],key=lambda r:r["rank"])],
                matched=len(decisions), changed=[d["seq"] for d in decisions if not d["same_as_control"]],
                opportunities=opportunities, nonfinishing_bombs=bombs, counter_brier=brier, decisions=decisions)


def conditional_8(game):
    """Change #47 then hold #48–66 fixed. Verify legality, not opponent policy."""
    state = ReplayState(game["initialHands"])
    for row in game["steps"][:66]:
        state.advance(classify("D3 H4 C5 S6 D7".split()).response() if row["seq"] == 47
                      else recorded_action(row))
    assert state.seat == "N" and state.seq == 67
    state.advance(classify("D10 S10 HJ SJ CQ DQ".split()).response())
    for seat in "WSE":
        assert seat == state.seat
        assert not any(beats(m, state.target) for m in generate(state.hands[seat], variants=None))
        state.advance({"action":"pass"})
    assert state.seat == "N" and state.seq == 71
    state.advance(classify("DK HK".split()).response())
    assert state.finished == ["N"]
    return dict(fixed_steps=[48,66], first="N", seq=71)


def main():
    assert sha(OLD) == "dccb8169c8caac9b2f260e58d9e6bf434ab7beb690e5e775189141f12a5d57ed"
    with ZipFile(OLD) as archive:
        for f in archive.namelist():
            if "/" not in f:
                assert (ROOT / f).read_bytes() == archive.read(f)
        frozen = json.loads(archive.read("models/debug_opponents.json"))["games"]
    prior = tuple((g["no"], g["rows"]) for g in frozen)
    assert [n for n,_ in prior] == list(range(1,8))
    rows = json.loads(JOURNAL.read_bytes())["rows"]
    logs = {(g,seq): values for g,seq,*values in rows}
    assert len(logs) == len(rows) == 94
    games = {g["gameNo"]:g for g in read_export(EXPORT) if g["kind"] == "DEBUG"}
    live, control = ({s: Agent(.85) for s in "SN"} for _ in range(2))
    for seat in "SN":
        live[seat].model.opponents.games = prior
        live[seat].model.opponents.carry_debug = True
        control[seat].model.optimize_bombs = False
    data = [game_report(games[i], live, control, logs) for i in (8,9)]
    report = dict(release=sha(OLD), export=sha(EXPORT / "matches.json"), journal=sha(JOURNAL),
                  method="Server actions matched to official replay. Risk estimates recomputed locally "
                         "using only the frozen DEBUG 1–7 frequencies plus each seat's confirmed prefix. "
                         "Control disables optimize_bombs. Hidden hands only label legality after each choice.",
                  capacity="Uniform physical allocations including partner. No conditioning on prior preferences. "
                           "Ability only. A player may pass even when a counter is legal.",
                  games=data, conditional_line=conditional_8(games[8]))
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    for entry in data:
        print({k:v for k,v in entry.items() if k != "decisions"})
        for d in entry["decisions"]:
            if d.get("hypothetical_bomb"):
                print(d["seq"],d["hypothetical_bomb"])


if __name__ == "__main__":
    main()
