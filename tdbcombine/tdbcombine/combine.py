#!/usr/bin/env python3
"""
combine.py -- assemble a multicomponent database from assessed subsystems held in many TDB files.

    python3 -m tdbcombine.combine --base NI CO CR --solutes AL W RE NB TI C --pairs NB-C TI-C W-C \
        --tdb Liu.tdb CoCrW.tdb ... cost507.tdb -o GRX810.tdb

How it works
  1. Coverage: for every subsystem of the requested elements, list the files that hold parameters for it.
  2. Selection: each subsystem is taken from ONE file, the first in --tdb order that covers it (put the files you trust
     most first). With --solutes (dilute mode) only subsystems with at most one solute are used, plus the solute pairs
     named in --pairs (e.g. carbide formers with C); solute-solute interactions are left at zero (Muggianu).
     Without --solutes every subsystem is used.
  3. Harmonization: the first definition of a phase wins. A later source whose phase has the same sublattice sites
     but different model hints (e.g. no ordered L12 partner) is aligned to the first definition; a later source whose
     phase has different sites is dropped for that phase, and reported.
  4. Splicing (splice.py): numeric unary comparison, conflicts, duplicates, orphans, source tags.
  5. Report: coverage table, choices, harmonization actions, splice report, pure-element check.
Mobility parameters (MQ, MF, DQ, DF) are not combined here.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import warnings

warnings.filterwarnings("ignore")
from pycalphad import Database  # noqa: E402

from .coverage import coverage, coverage_lines, param_system  # noqa: E402
from .extract import extract  # noqa: E402
from . import splice as sp  # noqa: E402
from .merge import rename_phase  # noqa: E402
from .sanitize import read_tdb

KINETIC = {"MQ", "MF", "DQ", "DF"}


def wanted_subsystems(elements, base=None, solutes=None, pairs=()):
    els = sorted(elements)
    if not solutes:
        return [c for k in range(1, len(els) + 1) for c in itertools.combinations(els, k)]
    sol = set(solutes)
    extra = [frozenset(p) for p in pairs]
    out = []
    for k in range(1, len(els) + 1):
        for c in itertools.combinations(els, k):
            s = set(c) & sol
            if len(s) <= 1 or any(frozenset(s) <= e for e in extra):
                out.append(c)
    return out


def harmonize(paths, registry, report):
    """Align phase definitions of extract files to the first definition seen (registry: name -> (sites, hints))."""
    for path in paths:
        db = read_tdb(path)
        changed = False
        for name in list(db.phases):
            ph = db.phases[name]
            if name not in registry:
                registry[name] = (tuple(ph.sublattices), dict(ph.model_hints), path)
                continue
            sites, hints, first = registry[name]
            if tuple(ph.sublattices) != sites:
                report.append(f"dropped {name} from {os.path.basename(path)}: sites {ph.sublattices} vs {sites} "
                              f"in {os.path.basename(first)}")
                del db.phases[name]
                for p in list(db._parameters.all()):
                    if p["phase_name"] == name:
                        db._parameters.remove(doc_ids=[p.doc_id])
                changed = True
            elif dict(ph.model_hints) != hints:
                report.append(f"aligned model hints of {name} in {os.path.basename(path)} to "
                              f"{os.path.basename(first)}: {dict(ph.model_hints)} -> {hints}")
                ph.model_hints.clear(); ph.model_hints.update(hints)
                changed = True
        # an ordered phase whose disordered partner was dropped cannot stand alone
        for name in list(db.phases):
            dis = db.phases[name].model_hints.get("disordered_phase")
            if dis and dis != name and dis not in db.phases:
                db.phases[name].model_hints.pop("disordered_phase", None)
                db.phases[name].model_hints.pop("ordered_phase", None)
        if changed:
            db.to_file(path, if_exists="overwrite")
            text = sp.mark_functions(open(path).read(), list(db.symbols))
            open(path, "w").write(text)


def _key(p):
    return (p["parameter_type"], p["phase_name"], p["parameter_order"],
            tuple(tuple(sorted(x.name for x in sub)) for sub in p["constituent_array"]))


def combine(elements, tdbs, out, base=None, solutes=None, pairs=(), workdir=None, check=True, merges=()):
    els = sorted(e.upper() for e in elements)
    workdir = workdir or os.path.splitext(out)[0] + "_parts"
    os.makedirs(workdir, exist_ok=True)
    rows, dbs = coverage(els, tdbs)
    want = set(map(tuple, wanted_subsystems(els, base, solutes, pairs)))
    lines = ["# tdbcombine report", "", f"Elements: {'-'.join(els)}" +
             (f" (base {'-'.join(base)}, dilute solutes {'-'.join(solutes)}, solute pairs kept: "
              f"{', '.join('-'.join(p) for p in pairs) or 'none'})" if solutes else ""), "",
             "## Coverage (number of parameters per file)", ""] + coverage_lines(rows)
    choice, parts, skipped, missing = [], [], [], []
    supp = set()          # gap-filling parts for a unary file: they must not claim phase definitions
    for combo, hits in rows:
        if combo not in want:
            if hits:
                skipped.append("-".join(combo))
            continue
        if not hits:
            missing.append("-".join(combo))
            continue
        src = next(p for p in tdbs if p in hits)          # first file in priority order
        part = os.path.join(workdir, f"{'-'.join(combo)}__{os.path.basename(src).replace(' ', '_')}")
        db = dbs[src]
        if any(p["parameter_type"] in KINETIC for p in db._parameters.all() if param_system(p) == frozenset(combo)) \
                and all(p["parameter_type"] in KINETIC for p in db._parameters.all()
                        if param_system(p) == frozenset(combo)):
            missing.append("-".join(combo) + " (only mobility data found)")
            continue
        extract(db, combo, els, part)
        # drop kinetic parameters from the part
        pdb = Database(part)
        kin = [p.doc_id for p in pdb._parameters.all() if p["parameter_type"] in KINETIC]
        if kin:
            pdb._parameters.remove(doc_ids=kin); sp.normalize(pdb); pdb.to_file(part, if_exists="overwrite")
            text = sp.mark_functions(open(part).read(), list(pdb.symbols)); open(part, "w").write(text)
        parts.append(part)
        choice.append(f"| {'-'.join(combo)} | {os.path.basename(src)} | {hits[src]} |")
        if len(combo) == 1:
            # a unary file (e.g. SGTE unary 5.0 listed first) sets the pure-element values, but it lacks terms that
            # other files need: ordered-phase endmembers (G(L12_FCC,NI:NI)), vacancy terms (L(BCC_A2,NI,VA:VA)).
            # Take only those missing terms from the next files, in priority order.
            have = {_key(p) for p in Database(part)._parameters.all()}
            for other in [t for t in tdbs if t in hits and t != src]:
                sp_path = os.path.join(workdir, f"{combo[0]}__{os.path.basename(other).replace(' ', '_')}")
                extract(dbs[other], combo, els, sp_path)
                sdb = Database(sp_path)
                drop = [p.doc_id for p in sdb._parameters.all() if _key(p) in have or p["parameter_type"] in KINETIC]
                keep = [p for p in sdb._parameters.all() if p.doc_id not in drop]
                if not keep:
                    os.remove(sp_path)
                    continue
                sdb._parameters.remove(doc_ids=drop); sp.normalize(sdb); sdb.to_file(sp_path, if_exists="overwrite")
                text = sp.mark_functions(open(sp_path).read(), list(sdb.symbols)); open(sp_path, "w").write(text)
                parts.append(sp_path)
                supp.add(sp_path)
                have |= {_key(p) for p in keep}
                choice.append(f"| {combo[0]} (terms missing above) | {os.path.basename(other)} | {len(keep)} |")
    missing_high = [m for m in missing if m.count("-") >= 3]
    missing = [m for m in missing if m.count("-") < 3] + ([f"+ {len(missing_high)} quaternary or higher"] if missing_high else [])
    lines += ["", "## Source chosen per subsystem", "", "| Subsystem | Source | Parameters |", "|---|---|---|"] + choice
    lines += ["", f"## Not used (dilute mode: two or more solutes) ({len(skipped)})", "",
              ", ".join(skipped) or "none",
              "", f"## Missing: no source holds these ({len(missing)})", "", ", ".join(missing) or "none"]
    # phase definitions are claimed by the first part that defines them: put base-element subsystems first, then the
    # rest by file priority, so a dilute solute's file (e.g. a 5-sublattice sigma from a Re assessment) cannot claim a
    # phase before the base system and the trusted files do
    sol = set(solutes or [])
    prio = {os.path.basename(t).replace(" ", "_"): i for i, t in enumerate(tdbs)}
    def rank(part):
        sub, src = os.path.basename(part).split("__", 1)
        return (part in supp, len(set(sub.split("-")) & sol), prio.get(src, 99), len(sub.split("-")))
    from .merge import normalize_names
    renamed = []
    for part in parts:
        normalize_names(part, renamed)
    if renamed:
        lines += ["", "## Phase names mapped to the standard ones (SGTE-collection convention)", ""] + [f"- {r}" for r in renamed]
    parts.sort(key=rank)
    # a unary-only file (e.g. SGTE unary 5.0) gives pure-element VALUES, not phase MODELS: where it defines a phase
    # with other sublattices than an assessment does (sigma, mu, Laves), drop its version of that phase
    unary_only = {os.path.basename(t).replace(" ", "_") for t in tdbs
                  if not any(len(param_system(p)) >= 2 for p in dbs[t]._parameters.all())}
    defs = {}
    for part in parts:
        if part.split("__", 1)[1] in unary_only:
            continue
        for n, ph in Database(part).phases.items():
            defs.setdefault(n, set()).add(tuple(ph.sublattices))
    unary_dropped = []
    for part in parts:
        if part.split("__", 1)[1] not in unary_only:
            continue
        pdb = Database(part)
        bad = [n for n, ph in pdb.phases.items() if n in defs and tuple(ph.sublattices) not in defs[n]]
        if bad:
            for n in bad:
                pdb._parameters.remove(doc_ids=[p.doc_id for p in pdb._parameters.all() if p["phase_name"] == n])
                del pdb.phases[n]
            sp.normalize(pdb); pdb.to_file(part, if_exists="overwrite")
            text = sp.mark_functions(open(part).read(), list(pdb.symbols)); open(part, "w").write(text)
            unary_dropped += [f"{n} ({os.path.basename(part)})" for n in bad]
    if unary_dropped:
        lines += ["", "## Phases dropped from the unary file (an assessment models them differently)", "",
                  ", ".join(unary_dropped)]
    # explicit merges: OLD=NEW, the OLD phase is renamed and its sublattices reordered to NEW's sites
    merged = []
    for old_name, new_name in merges:
        target = None
        for part in parts:
            pdb = Database(part)
            if new_name in pdb.phases:
                target = tuple(pdb.phases[new_name].sublattices)
                break
        if target is None:
            merged.append(f"{old_name}={new_name}: {new_name} not defined by any source, nothing merged")
            continue
        for part in parts:
            perm = rename_phase(part, old_name, new_name, target)
            if perm is not None:
                merged.append(f"{old_name} in {os.path.basename(part)} -> {new_name}, sublattice order {perm}")
    db, rep, tags = sp.splice(parts, harmonize=True)
    inter = []
    sp.align_interstitials(db, inter)
    harm = rep["harmonized"] + rep["phase_dropped"] + inter
    sp.write(db, out, tags)
    lines += [""] + sp.report_lines(rep, tags)[2:]
    sugg = []
    for a_name, a_src, b_name, b_src in rep["phase_alias"]:
        pa, pb = db.phases.get(a_name), db.phases.get(b_name)
        if pa is not None and pb is not None:
            from .merge import permutation
            perm = permutation(pa.sublattices, pb.sublattices)
            if perm is not None:
                sugg.append(f"{a_name} {tuple(pa.sublattices)} and {b_name} {tuple(pb.sublattices)}: same sites in another "
                            f"order -> consider --merge {a_name}={b_name} (check the shared endmembers in the report)")
            else:
                sugg.append(f"{a_name} {tuple(pa.sublattices)} and {b_name} {tuple(pb.sublattices)}: different models; "
                            "cannot be merged automatically, decide which to keep")
    lines += ["", f"## Merge suggestions ({len(sugg)})", ""] + [f"- {m}" for m in sugg or ["none"]]
    lines += ["", f"## Phase merges ({len(merged)})", ""] + [f"- {m}" for m in merged or ["none"]]
    lines += ["", f"## Order/disorder interstitial sublattices aligned ({len(inter)})", ""] + [f"- {i}" for i in inter or ["none"]]
    if check:
        lines += ["", "## Pure-element check (most stable phase in the combined file)"]
        for el, T, best in sp.pure_element_check(out):
            lines.append(f"- {el} at {T:.0f} K: {best[0]} ({best[1]:.1f} J/mol)" if best else f"- {el} at {T:.0f} K: ?")
    rp = os.path.splitext(out)[0] + ".report.md"
    open(rp, "w").write("\n".join(lines) + "\n")
    return out, rp, dict(missing=missing, skipped=skipped, harmonized=harm, splice=rep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--elements", nargs="+", help="all elements (default: base + solutes)")
    ap.add_argument("--base", nargs="+", default=[], help="major elements (dilute mode)")
    ap.add_argument("--solutes", nargs="+", default=[], help="dilute elements; subsystems with >1 solute are skipped")
    ap.add_argument("--pairs", nargs="+", default=[], help="solute pairs to keep anyway, e.g. NB-C TI-C")
    ap.add_argument("--tdb", nargs="+", required=True, help="source files in priority order (most trusted first)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--merge", nargs="+", default=[], metavar="OLD=NEW",
                    help="same phase under two names: rename OLD to NEW, reordering its sublattices to NEW's")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args(argv)
    els = [e.upper() for e in (a.elements or a.base + a.solutes)]
    pairs = [tuple(p.upper().split("-")) for p in a.pairs]
    merges = [tuple(m.upper().split("=")) for m in a.merge]
    out, rp, info = combine(els, a.tdb, a.out, [b.upper() for b in a.base], [s.upper() for s in a.solutes], pairs,
                            check=not a.no_check, merges=merges)
    print(f"wrote {out} and {rp}; missing subsystems: {', '.join(info['missing']) or 'none'}")


if __name__ == "__main__":
    sys.exit(main())
