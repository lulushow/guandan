"""Optional retained-bomb stratum for joint, physically possible DEBUG deals."""
from itertools import combinations
from math import comb, prod
from random import Random
from time import perf_counter

from counter_model import _COPIES, _FLUSHES, _JOKERS, _RANKS, _WILD, _strongest
from reserve_model import hold_band


def _bits(value):
    while value:
        bit = value & -value
        yield bit
        value -= bit


def _templates(stock, size):
    """Return minimum natural/wild rank groups and feasible flush windows."""
    groups = []
    if size < 4:
        return groups
    if stock & _JOKERS == _JOKERS:
        groups.append((4,tuple(_bits(_JOKERS)),1))
    for _, mask in _RANKS:
        available = stock & mask
        if available.bit_count() >= 4:
            groups.append((4,tuple(_bits(available)),comb(available.bit_count(),4)))
    if size >= 5:
        wild = tuple(_bits(stock & _WILD))
        for _, _, faces in _FLUSHES:
            run = [bits for card in faces if (bits := stock & sum(_COPIES[card]) & ~_WILD)]
            variants = []
            for k in range(5-len(run),len(wild)+1):
                for naturals in combinations(run,5-k):
                    multiplicity = comb(len(wild),k)*prod(x.bit_count() for x in naturals)
                    variants.append((naturals,k,multiplicity))
            if variants:
                groups.append((5,(variants,wild),sum(x[2] for x in variants)))
    return groups


def _sample_group(template, rng):
    required, group, _ = template
    if required == 4:
        return sum(group if len(group) == 4 else rng.sample(group,4))
    variants,wild = group
    natural,k,_ = rng.choices(variants,weights=[v[2] for v in variants])[0]
    return sum(rng.choice(tuple(_bits(x))) for x in natural) + sum(rng.sample(wild,k))


def _stratum_weights(patterns, size, pool, draws):
    # A four-card core has many more ways to complete a five-card hand
    # than a fixed straight flush. Correct for cycling over windows, too.
    return [copies * comb(pool-k, size-k) / (1+(draws-1-i)//len(patterns))
            for i,(k,_,copies) in enumerate(patterns)]


def _retention(model, size, spent):
    """Shrink earlier per-seat hold observations towards a short-hand prior."""
    band = hold_band(size)
    if band not in (6, 12, 18):
        return 0.
    _, game_no = model.profile.key
    n = held = 0
    for no, game in model.profile.games:
        if no < game_no:
            for upper, total, hits, _ in game["hold"]:
                if upper == band:
                    n += total
                    held += hits
    prior = {6: .40, 12: .65, 18: .80}[band]
    rate = (held + 8 * prior) / (n + 8)
    # Approaching the finish without showing a single bomb is evidence
    # for a saved group. Multiple bombs already spent push the other way.
    # These are soft odds, never evidence that a card is physically absent.
    if size <= 12:
        rate = max(rate, prior) if spent < 2 else rate
        odds = 2. if not spent else 1. if spent == 1 else .4
        rate = rate * odds / (1.-rate + rate * odds)
    return rate


def retained_allocations(model, cutoff):
    """Mix a protected-group proposal into the weighted random deals.

    Each proposal is an entire joint deal and is independent of the root
    action. Keep the original posterior intact for the non-MC consumers.
    """
    base = model.allocations
    key = getattr(getattr(model, "profile", None), "key", None)
    if not key or key[0] != "DEBUG" or not model.draws or len(base) != model.SAMPLES:
        return base
    if hasattr(model, "_retained"):
        return model._retained
    stock = sum(model.stock)
    mass = sum(w for _,_,w in base)
    if mass <= 0:
        return base
    mixes, batches = [], []
    for i, n in enumerate(model.sizes):
        target = _retention(model, n, model.belief.spent.get(model.enemies[i],0))
        if not target:
            continue
        held = sum(a[2] for a,d in zip(base,model.draws) if d[i][0]) / mass
        if held >= target:
            continue
        patterns = _templates(stock,n)
        if not patterns:
            continue
        # Only address missing mass. Do not multiply the existing odds
        # a second time for a seat already forced to have a bomb.
        mix = min(.8, (target - held) / (1. - held))
        rng = Random(stock ^ (n << 112) ^ ((i+1) << 120))
        rng.shuffle(patterns)
        batch = []
        draws = max(32,len(patterns))
        weights = _stratum_weights(patterns,n,len(model.stock),draws)
        for j in range(draws):
            if perf_counter() >= cutoff:
                raise TimeoutError
            index = j % len(patterns)
            forced = _sample_group(patterns[index],rng)
            rest = [bit for bit in model.stock if not forced & bit]
            rng.shuffle(rest)
            split = n - forced.bit_count()
            own = forced | sum(rest[:split])
            other = sum(rest[split:split+model.sizes[1-i]])
            a,b = (other,own) if i else (own,other)
            weight = model.belief.weight({model.enemies[0]:a, model.enemies[1]:b,
                                          model.mate:stock ^ a ^ b})
            if _strongest(other)[0]:
                weight *= model.lifts[1-i][0]
            batch.append((a,b,weight*weights[index]))
        mixes.append(mix)
        batches.append(batch)
    if not batches:
        model._retained = base
        return base
    scale = min(1., .8/sum(mixes))
    combined = [(a,b,w * (1. - scale * sum(mixes))) for a,b,w in base]
    for batch, mix in zip(batches,mixes):
        factor = mass * scale * mix / sum(w for _,_,w in batch)
        combined.extend((a,b,w*factor) for a,b,w in batch)
    model._retained = combined
    return combined
