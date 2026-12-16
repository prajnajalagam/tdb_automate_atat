"""Which unary, binary, ternary ... subsystems of a target system does each TDB file describe?"""
from __future__ import annotations

import itertools
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore", message=".*type definition character.*")
from pycalphad import Database  # noqa: E402
from .sanitize import read_tdb

IGNORE = {"VA", "*", "/-", "", None}


def param_system(p):
    """Chemical system of a parameter: its constituents plus, for mobility parameters, the diffusing species."""
    names = {s.name for sub in p["constituent_array"] for s in sub}
    ds = getattr(p.get("diffusing_species"), "name", None)
    if ds:
        names.add(ds)
    return frozenset(names - IGNORE)


def systems_in(db):
    """{frozenset(elements): number of parameters} for one Database."""
    out = defaultdict(int)
    for p in db._parameters.all():
        out[param_system(p)] += 1
    return dict(out)


def coverage(elements, paths):
    """Map every subsystem of `elements` (orders 1..n) to the files that hold parameters for it.

    Returns (rows, dbs) where rows = [(system tuple, {path: n_params})], ordered by system size then name."""
    els = sorted(e.upper() for e in elements)
    dbs = {p: read_tdb(p) for p in paths}
    found = {p: systems_in(db) for p, db in dbs.items()}
    rows = []
    for k in range(1, len(els) + 1):
        for combo in itertools.combinations(els, k):
            s = frozenset(combo)
            rows.append((combo, {p: f[s] for p, f in found.items() if s in f}))
    return rows, dbs


def coverage_lines(rows, max_order=3):
    """Table up to ternaries (higher orders summarized: their number grows as 2^n)."""
    L = ["| Subsystem | Files with parameters for it |", "|---|---|"]
    high = [r for r in rows if len(r[0]) > max_order]
    for combo, hits in [r for r in rows if len(r[0]) <= max_order]:
        if hits:
            src = "; ".join(f"{p.split('/')[-1]} ({n})" for p, n in hits.items())
        else:
            src = ("MISSING" if len(combo) <= 2 else
                   "no ternary-or-higher terms in any file (not assessed, or assessed without them)")
        L.append(f"| {'-'.join(combo)} | {src} |")
    if high:
        cov = [("-".join(c), list(h)) for c, h in high if h]
        L.append("")
        L.append(f"Order > {max_order}: {len(high)} subsystems, {len(cov)} with parameters: " +
                 (", ".join(f"{c} ({'; '.join(p.split('/')[-1] for p in h)})" for c, h in cov) or "none"))
    return L


def missing(rows, order=None):
    return [combo for combo, hits in rows if not hits and (order is None or len(combo) == order)]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Which subsystems of your system do your TDB files cover?")
    ap.add_argument("--elements", nargs="+", required=True)
    ap.add_argument("--tdb", nargs="+", required=True, help="TDB files")
    ap.add_argument("--max-order", type=int, default=3)
    a = ap.parse_args(argv)
    rows, _ = coverage([e.upper() for e in a.elements], a.tdb)
    print("\n".join(coverage_lines(rows, a.max_order)))
    miss = ["-".join(c) for c in missing(rows) if len(c) <= 2]
    print("\nMissing unaries/binaries:", ", ".join(miss) if miss else "none")


if __name__ == "__main__":
    main()
