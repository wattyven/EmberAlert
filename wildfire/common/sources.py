"""Source dataset of an image, from its cleaned file name.

prepare_data.py names every cleaned image "<source>__<rest>": for the organizer data that is the
original file name (which already starts with "<source>__<split>__"), for external datasets
"<dataset name>__<relative path>". Older cleaned folders used an "org__train__images__" prefix;
it is stripped so those names still resolve to the right source.
"""
import re
from pathlib import PurePath

_LEGACY = re.compile(r"^org__(?:train|valid|val|validation|test)__images__")


def source_of(name):
    name = _LEGACY.sub("", PurePath(str(name)).name)
    return name.split("__", 1)[0] if "__" in name else "unknown"


def allocate(counts, total, alpha=0.5, max_repeat=1.0):
    """Images to draw per source: k_s = min(c * n_s**alpha, max_repeat * n_s), with c chosen so that
    sum(k_s) = total. alpha=1: proportional to source size; alpha=0: equal per source (as far as each
    source's cap allows). max_repeat=1 means sampling without replacement."""
    cap = {s: max_repeat * n for s, n in counts.items()}
    total = min(float(total), sum(cap.values()))

    def k(c):
        return {s: min(c * n ** alpha, cap[s]) for s, n in counts.items()}

    lo, hi = 0.0, float(total)
    for _ in range(100):  # bisection on c
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(k(mid).values()) < total else (lo, mid)
    return k(hi)


def balanced_subset(names, total, alpha=0.5, seed=0):
    """Indices of a fixed source-balanced subset of `names` (no repeats), sorted."""
    import random
    from collections import defaultdict
    by_src = defaultdict(list)
    for i, n in enumerate(names):
        by_src[source_of(n)].append(i)
    k = allocate({s: len(v) for s, v in by_src.items()}, total, alpha, 1.0)
    rng, out = random.Random(seed), []
    for s in sorted(by_src):
        out += rng.sample(by_src[s], min(len(by_src[s]), int(round(k[s]))))
    return sorted(out)
