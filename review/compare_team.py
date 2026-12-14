"""Paired complete games comparing team search against the preceding MC policy."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from review import compare_mc as mc
from review.compare_pressure import ordinary_events
from rules import PARTNER, SEATS


DEFAULT_SEED = 3501000
EXTRA_REPORT = {"rollout_debug_prior": list(range(1, 11))}
METRICS = {
    "ordinary_cut": ("ordinary", "Rival directly answered our non-finishing ordinary play with an ordinary play."),
    "plain_answer": ("ordinary_cut", "Our next non-pass response was ordinary in that same trick."),
    "partner_answer": ("plain_answer", "Partner made the ordinary response."),
    "partner_answer_control": ("partner_answer", "The team retained the trick after partner answered."),
    "answer_control": ("plain_answer", "Team won the next free lead or went out first in this trick."),
    "answer_exit": ("plain_answer", "Team went out first before any new free lead."),
    "answer_lead": ("plain_answer", "Team won the next free lead, including a lead that went out."),
    "answer_chain": ("answer_lead", "After regaining a lead, team won another lead or went out first."),
    "plain_retake": ("plain_answer", "Team gained control without either side bombing that exchange."),
    "plain_retake_lead": ("plain_answer", "Team gained a free lead without a bomb in the exchange."),
    "plain_chain": ("plain_retake_lead", "A bomb-free recovery led to another lead or first exit."),
    "chain_lead": ("answer_lead", "Team led freely again before anyone went out."),
    "chain_exit": ("answer_lead", "Team went out first on the regained lead or a reply in its trick."),
    "chain_handoff": ("answer_chain", "The other teammate led again or went out after the regained lead."),
    "chain_first": ("answer_chain", "Team took first place in a game containing this continuation."),
    "partner_take": ("ordinary", "Partner directly beat our ordinary play, including with a bomb."),
    "partner_control": ("partner_take", "Team won that trick or went out first after partner took over."),
    "partner_exit": ("partner_take", "Partner went out immediately by beating our play."),
    "yield_pass": ("yield_chances", "Passed voluntarily with a live partner on top and a legal reply."),
    "yield_lead": ("yield_pass", "Partner retained the free lead after a voluntary pass."),
    "short_yield_lead": ("short_yields", "Partner retained the lead with at most three cards left."),
    "receive_wind": ("wind_chances", "Partner led the next play freely after we went out."),
    "feed_exit": ("feed_chances", "One-card partner at the next seat immediately finished after our lead."),
    "cover": ("cover_chances", "Beat a rival while partner held 1-3 cards and a reply was legal."),
    "cover_control": ("cover", "Team won a free lead or went out first after the cover."),
    "cover_first": ("cover", "Partner went out first on their next turn after the cover."),
}
DEFINITIONS = dict(
    mc.DEFINITIONS,
    policy="Both sides enable pressure and MC. Only the candidate enables optimize_team and uses "
           "the rollout profile for DEBUG 1-10. All earlier priors use DEBUG 1-9. Mirror disables "
           "team search on both sides.",
    team=METRICS,
    team_scope="Ordinary exchanges, takeovers and covers stop at first place. Yield, wind and feed "
               "use the same full-game opportunities as control. Each event is counted from the "
               "original actor's perspective. A trick ends at the next free lead or first exit. "
               "An exit before the regained lead earns control but cannot count as a continuation. "
               "If that next free lead also exits, classify it as a lead, then a chain exit on "
               "the regained play, or a chain lead when it is the second free lead. Multiple "
               "exchanges may share a continuation and final result. Misses equal total minus hits.",
)


def fingerprints():
    hashes = mc.fingerprints()
    for name in ("mc_team.py", "rollout_opponent.py", "models/rollout_opponent.json", "review/compare_team.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def setup(budget):
    mc.setup(budget)
    model = mc.control.template.model
    model.optimize_mc = True
    profile = model.rollout_opponent
    profile.games = tuple(x for x in profile.games if 1 <= x[0] <= 10)
    if sorted(x[0] for x in profile.games) != EXTRA_REPORT["rollout_debug_prior"]:
        raise ValueError("Expected one rollout profile for each of DEBUG 1 through 10")


def players(side):
    agents = mc.players(SEATS)
    for seat, agent in agents.items():
        agent.model.optimize_team = seat in side
        agent.model.optimize_support = False  # Preserve the earlier comparison.
    return agents


def _settle(turns, start):
    """Next free lead or exit after start, skipping passes."""
    return next(t for t in turns[start+1:] if t.played and (t.owner is None or t.out))


def team_counts(turns, details, first):
    """Audit the completed game. No hidden actions or future counts enter the policy."""
    counts = {s: Counter() for s in SEATS}
    for i, t in enumerate(turns):
        if not t.before_first:
            break
        mate = PARTNER[t.seat]
        if (t.can_reply and t.owner not in (None, t.seat, mate) and not t.owner_out
                and 1 <= t.mate_left <= 3 and t.played and not t.out):
            counts[t.seat]["cover_control"] += _settle(turns, i).seat in (t.seat, mate)

    for e in ordinary_events(turns, details, first):
        seat = e["seat"]
        mate = PARTNER[seat]
        c = counts[seat]
        c["ordinary"] += 1
        if e["outcome"] == "partner_take":
            c["partner_take"] += 1
            c["partner_control"] += e["control"]
            c["partner_exit"] += turns[e["reply"]-1].out
        if e["outcome"] != "ordinary_cut":
            continue
        c["ordinary_cut"] += 1
        if not e["plain_answer"]:
            continue
        c["plain_answer"] += 1
        # Event steps are one-based. Start immediately after the rival response.
        answer = next(t for t in turns[e["reply"]:] if t.played)
        if answer.seat == mate:
            c["partner_answer"] += 1
            c["partner_answer_control"] += e["control"]
        if not e["control"]:
            continue
        c["answer_control"] += 1
        index = e["settled"] - 1
        regained = turns[index]
        # A bomb on a new free lead belongs to the next trick. A bomb that
        # finishes the current trick belongs to this exchange instead.
        stop = index + int(regained.owner is not None)
        plain = not any(t.bomb for t in turns[e["reply"]:stop])
        c["plain_retake"] += plain
        if regained.owner is not None:
            c["answer_exit"] += 1
            continue
        c["answer_lead"] += 1
        c["plain_retake_lead"] += plain
        next_result = regained if regained.out else _settle(turns, index)
        if next_result.seat in (seat, mate):
            c["answer_chain"] += 1
            c["plain_chain"] += plain
            c["chain_handoff"] += next_result.seat != regained.seat
            c["chain_first"] += e["first"]
            if regained.out or next_result.owner is not None:
                c["chain_exit"] += 1
            else:
                c["chain_lead"] += 1
    return counts


def team_rates(counts):
    if (counts["answer_control"] != counts["answer_exit"] + counts["answer_lead"]
            or counts["answer_chain"] != counts["chain_exit"] + counts["chain_lead"]):
        raise ValueError("Inconsistent lead and exit attribution")
    result = {}
    for name, (denominator, _) in METRICS.items():
        hits, total = counts[name], counts[denominator]
        if hits > total:
            raise ValueError(f"Invalid opportunities for {name}")
        result[name] = dict(mc.ratio(hits, total), misses=total-hits)
    return result


def game(hands, number, side, mirror):
    bundle = mc.game(hands, number, side, mirror, make_players=players, both_mc=True)
    result, turns, details, _ = bundle
    for item in result["searches"]:
        if (item.get("team") or item.get("override", {}).get("reason") == "team_search") and (
                mirror or item["seat"] not in side):
            raise ValueError("Team search reached a baseline seat")
    for t, detail in zip(turns, details):
        detail["left"] = detail["sizes"][t.seat] - len(detail["action"].get("cards") or [])
    for seat, counts in team_counts(turns, details, result["first"]).items():
        result["calls"][mc.version(seat, side)].update(counts)
    return bundle


def pair(task):
    return mc.pair(task, play_game=game)


def summarize(rows, times):
    result = mc.summarize(rows, times)
    result["team"] = {v: team_rates(result["calls"][v]) for v in mc.VERSIONS}
    return result


if __name__ == "__main__":
    mc.main(runner=sys.modules[__name__])
