#!/usr/bin/env python3
"""
splice_tdb.py -- combine assessed TDB files (binaries, or any lower-order systems) into one database.

    python3 splice_tdb.py CoNi.tdb NiPt.tdb CoPt.tdb -o NiCoPt.tdb [--rename CoPt.tdb:L12=L12_FCC] [--report r.md]

Rebuilt 15 Dec 2026 from the splicing rules of thesis Ch. 5 (sec:ht-splice), learned on the Ni-Co-Pt case (2025):
  1. Unary parameters must appear exactly once. Every source file carries its own pure-element parameters; they are
     compared numerically (not as text: GHSERCO# and its written-out expression are the same thing) and kept once.
     A parameter defined twice inside ONE source file is reported: pycalphad sums such duplicates silently, which
     made pure liquid Co 37 kJ/mol too stable in Ni-Co-Pt_wLIQUID.tdb.
  2. Phase names and models must be harmonized. A phase present in several files must have the same sublattice
     sites and model hints (magnetic factors, order/disorder partner) or the splice stops. Phases that look like the
     same physical phase under different names (same disordered partner, or same sites) are reported; rename them
     with --rename FILE:OLD=NEW.
  3. Unary conventions must be shared. Unaries that differ numerically between files are reported as conflicts; the
     file listed first wins (list the file whose unary convention you want first). Each binary must then be checked
     against its own invariants.
  4. Every parameter needs a source. Each written parameter carries the tag of the file it came from (S1, S2, ...;
     the original reference tag is kept in the report), and the output header maps tags to files.

No ternary (or higher) interaction parameters are created: the result is the Muggianu extrapolation of the sources.
Conflicting interaction parameters (same phase, constituents and order in two files, different values) are kept
from the first file and reported.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from collections import defaultdict

import numpy as np
import symengine

warnings.filterwarnings("ignore", message=".*type definition character.*")
from pycalphad import Database, variables as v  # noqa: E402

T_GRID = np.arange(300.0, 3001.0, 50.0)   # temperatures at which expressions are compared (K)
TOL = 1e-6                                # relative + absolute tolerance for "the same value"


# ---------------------------------------------------------------- reading
def load(path, renames=()):
    """Database of one source file; renames = [(old, new)] applied to phase names in the text before parsing."""
    text = open(path, errors="replace").read()
    for old, new in renames:
        text = re.sub(rf"(?<![\w]){re.escape(old)}(?![\w])", new, text)
    from .sanitize import read_tdb
    return read_tdb(text, os.path.basename(path))


def ckey(arr):
    """Constituent array -> hashable key, species sorted within each sublattice."""
    return tuple(tuple(sorted(s.name for s in sub)) for sub in arr)


def pkey(p):
    return (p["parameter_type"], p["phase_name"], ckey(p["constituent_array"]), p["parameter_order"],
            getattr(p.get("diffusing_species"), "name", None))


def chem(key):
    """Chemical elements a parameter belongs to (vacancies and wildcards excluded). For mobility parameters (MQ, MF)
    the diffusing species counts too: MQ(FCC_A1&W,CO,CR:VA) is Co-Cr-W information."""
    return ({s for sub in key[2] for s in sub} | ({key[4]} if key[4] else set())) - {"VA", "*", "/-", None}


def is_unary(key):
    """A pure-element (or vacancy-only) endmember: one species per sublattice and at most one element."""
    return all(len(sub) == 1 for sub in key[2]) and len(chem(key)) <= 1


def numeric(expr, db):
    """Values of a parameter expression on T_GRID, with the file's own FUNCTIONs substituted."""
    e = symengine.sympify(expr)
    for _ in range(20):                      # functions may call functions
        free = [s for s in e.free_symbols if s.name in db.symbols]
        if not free:
            break
        e = e.subs({s: db.symbols[s.name] for s in free})
    e = e.subs({v.P: 101325.0})
    return np.array([float(e.subs({v.T: t})) for t in T_GRID])


def same(a, b):
    return np.allclose(a, b, rtol=TOL, atol=TOL)


# ---------------------------------------------------------------- splicing
def splice(paths, renames=None, harmonize=False):
    """Returns (merged Database, report lines, sources {tag: path}). Raises SystemExit on a phase-model conflict."""
    renames = renames or {}
    dbs = [load(p, renames.get(p, ())) for p in paths]
    tags = {f"S{i + 1}": p for i, p in enumerate(paths)}
    rep = {"dup_in_file": [], "unary_dup": 0, "unary_conflict": [], "inter_conflict": [], "func_conflict": [],
           "phase_alias": [], "orphan": [], "harmonized": [], "phase_dropped": [], "kept": defaultdict(int)}
    dropped = defaultdict(set)   # source index -> phases skipped for that source (harmonize=True)

    out = Database()
    # elements, species
    for db in dbs:
        out.elements |= set(db.elements)
        out.species |= set(db.species)

    # phases: same sites and model hints, or stop (rule 2)
    for i, db in enumerate(dbs):
        for name, ph in db.phases.items():
            if name not in out.phases:
                out.add_phase(name, dict(ph.model_hints), ph.sublattices)
                out.add_phase_constituents(name, [[s.name for s in sub] for sub in ph.constituents])
                out.phases[name].src = f"S{i + 1}"
                continue
            o = out.phases[name]
            if harmonize and tuple(o.sublattices) != tuple(ph.sublattices):
                rep["phase_dropped"].append((name, f"S{i + 1}", tuple(ph.sublattices), o.src, tuple(o.sublattices)))
                dropped[i].add(name)
                continue
            if harmonize and dict(o.model_hints) != dict(ph.model_hints):
                rep["harmonized"].append((name, f"S{i + 1}", dict(ph.model_hints), o.src, dict(o.model_hints)))
                # order/disorder links are additive: a unary file defines FCC_A1 alone, a later file links it to
                # L12_FCC; keeping only the first definition would cut gamma-prime off from gamma
                for k in ("ordered_phase", "disordered_phase"):
                    if k not in o.model_hints and k in ph.model_hints:
                        o.model_hints[k] = ph.model_hints[k]
            elif tuple(o.sublattices) != tuple(ph.sublattices) or dict(o.model_hints) != dict(ph.model_hints):
                sys.exit(f"splice_tdb: phase {name} differs between {tags[o.src]} and {paths[i]}:\n"
                         f"  sites {o.sublattices} vs {ph.sublattices}\n  hints {o.model_hints} vs {ph.model_hints}\n"
                         f"Harmonize the model or rename one with --rename FILE:OLD=NEW (thesis Ch. 5, rule 2).")
            merged = [set(a) | set(b) for a, b in zip(o.constituents, ph.constituents)]
            o.constituents = tuple(frozenset(m) for m in merged)
    # same physical phase under two names? (same disordered partner, or same sites and hints)
    names = list(out.phases)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pa, pb = out.phases[names[a]], out.phases[names[b]]
            if getattr(pa, "src", None) == getattr(pb, "src", None):
                continue
            da, db_ = pa.model_hints.get("disordered_phase"), pb.model_hints.get("disordered_phase")
            stem = lambda n: n.split("_")[0].split("#")[0]
            if (da and da == db_ and pa.model_hints.get("ordered_phase") != pb.model_hints.get("ordered_phase")) or \
               (tuple(pa.sublattices) == tuple(pb.sublattices) and len(pa.sublattices) > 2) or \
               (stem(names[a]) == stem(names[b]) and len(stem(names[a])) >= 3):
                rep["phase_alias"].append((names[a], tags[pa.src], names[b], tags[pb.src]))

    # functions: union; same name, different values -> first file wins (reported)
    fvals = {}
    for i, db in enumerate(dbs):
        for name, expr in db.symbols.items():
            val = numeric(expr, db)
            if name not in out.symbols:
                out.symbols[name] = expr
                fvals[name] = (val, f"S{i + 1}")
            elif not same(val, fvals[name][0]):
                rep["func_conflict"].append((name, fvals[name][1], f"S{i + 1}",
                                             float(np.max(np.abs(val - fvals[name][0])))))

    # parameters (rules 1, 3, 4)
    kept = {}   # key -> (values, tag, record)
    for i, db in enumerate(dbs):
        tag = f"S{i + 1}"
        seen_here = {}
        for p in db._parameters.all():
            if p.get("_generated_by_symmetry_option"):
                continue        # regenerated from the phase's permutation option (FCC_4SL:F) when read again
            k = pkey(p)
            if p["phase_name"] in dropped[i]:     # phase model incompatible with the first definition (harmonize)
                continue
            if p["phase_name"] not in db.phases:   # parameter for a phase this file never defines (often an old name)
                rep["orphan"].append((tag, k))
                continue
            val = numeric(p["parameter"], db)
            if k in seen_here:   # defined twice in one source: pycalphad would sum them
                rep["dup_in_file"].append((tag, k, same(val, seen_here[k])))
                continue
            seen_here[k] = val
            if k in kept:
                if same(val, kept[k][0]):
                    if is_unary(k):
                        rep["unary_dup"] += 1
                    continue
                diff = float(np.max(np.abs(val - kept[k][0])))
                (rep["unary_conflict"] if is_unary(k) else rep["inter_conflict"]).append((k, kept[k][1], tag, diff))
                continue
            kept[k] = (val, tag, p)
            rep["kept"][tag] += 1
    # a FUNCTION defined differently by two sources: the first keeps the name; every later source gets its own copy
    # under NAME_Sk, and that source's parameters (and its other renamed functions) point to the copy
    conflicted = {c[0] for c in rep["func_conflict"]}
    renames = {}
    for _, (_, tag, _) in kept.items():
        if tag != "S1" and conflicted and tag not in renames:
            src = dbs[int(tag[1:]) - 1]
            mine = {n for n in conflicted if n in src.symbols and fvals.get(n, (None, None))[1] != tag}
            renames[tag] = {n: f"{n}_{tag}" for n in mine}
    for tag, rmap in renames.items():
        src = dbs[int(tag[1:]) - 1]
        sub = {symengine.Symbol(o): symengine.Symbol(n) for o, n in rmap.items()}
        for o, n in rmap.items():
            out.symbols[n] = symengine.sympify(src.symbols[o]).subs(sub)
    for k, (_, tag, p) in kept.items():
        expr = p["parameter"]
        rmap = renames.get(tag)
        if rmap:
            expr = symengine.sympify(expr).subs({symengine.Symbol(o): symengine.Symbol(n) for o, n in rmap.items()})
        ref = f"{tag}" + (f"_{p['reference']}" if p.get("reference") else "")
        out.add_parameter(p["parameter_type"], p["phase_name"], [[s.name for s in sub] for sub in p["constituent_array"]],
                          p["parameter_order"], expr, ref=re.sub(r"\W", "_", ref),
                          diffusing_species=p.get("diffusing_species"), force_insert=True)
    rep["func_renamed"] = [(o, n) for rmap in renames.values() for o, n in rmap.items()]
    return out, rep, tags


def align_interstitials(db, report=None):
    """pycalphad needs an ordered phase and its disordered partner to share the interstitial sublattice. When sources
    add an interstitial (e.g. C in BCC_A2 / FCC_A1) that the ordered phase (BCC_B2 / L12_FCC) lacks, copy it over."""
    for name, ph in db.phases.items():
        dis = ph.model_hints.get("disordered_phase")
        if not dis or dis == name or dis not in db.phases:
            continue
        d = db.phases[dis]
        if len(ph.constituents) > len(d.constituents) - 1 and ph.sublattices[-1] == d.sublattices[-1]:
            if set(ph.constituents[-1]) != set(d.constituents[-1]):
                if report is not None:
                    report.append(f"{name}: interstitial sublattice {sorted(s.name for s in ph.constituents[-1])} -> "
                                  f"{sorted(s.name for s in d.constituents[-1])} (as in {dis})")
                ph.constituents = tuple(ph.constituents[:-1]) + (frozenset(d.constituents[-1]),)
        # substitutional sublattices: the ordered phase must allow every species of the disordered one (and vice
        # versa); a species added by another file (e.g. Re in BCC_A2) gets no ordering energy, which is correct
        nsub = len(ph.constituents) - (1 if len(ph.constituents) > len(d.constituents) - 1 and
                                       ph.sublattices[-1] == d.sublattices[-1] and len(d.constituents) > 1 else 0)
        dsub = len(d.constituents) - (1 if len(d.constituents) > 1 and d.sublattices[-1] == ph.sublattices[-1] else 0)
        species = set().union(*[set(c) for c in ph.constituents[:nsub]], *[set(c) for c in d.constituents[:dsub]])
        new_o = tuple(frozenset(species) if i < nsub else c for i, c in enumerate(ph.constituents))
        new_d = tuple(frozenset(species) if i < dsub else c for i, c in enumerate(d.constituents))
        if new_o != tuple(ph.constituents) or new_d != tuple(d.constituents):
            if report is not None:
                report.append(f"{name}/{dis}: substitutional species made the same: {sorted(s.name for s in species)}")
            ph.constituents, d.constituents = new_o, new_d


def fmt_key(k):
    return f"{k[0]}({k[1]},{':'.join(','.join(s) for s in k[2])};{k[3]})"


def report_lines(rep, tags):
    L = ["# splice_tdb report", "", "Sources:"] + [f"- {t}: {p}" for t, p in tags.items()]
    L += ["", f"Parameters kept per source: " + ", ".join(f"{t} {n}" for t, n in rep["kept"].items()),
          f"Identical unary copies dropped (rule 1): {rep['unary_dup']}"]
    def block(title, rows, f):
        L.extend(["", f"## {title} ({len(rows)})"] + ([f"- {f(r)}" for r in rows] or ["- none"]))
    block("Defined twice inside one source file (pycalphad would SUM these; first kept)", rep["dup_in_file"],
          lambda r: f"{r[0]}: {fmt_key(r[1])}" + (" (identical copies)" if r[2] else " (DIFFERENT values)"))
    block("Unary conflicts between files (rule 3; first file kept)", rep["unary_conflict"],
          lambda r: f"{fmt_key(r[0])}: {r[1]} kept, {r[2]} differs by up to {r[3]:.4g}")
    block("Interaction conflicts between files (first file kept)", rep["inter_conflict"],
          lambda r: f"{fmt_key(r[0])}: {r[1]} kept, {r[2]} differs by up to {r[3]:.4g}")
    block("FUNCTION name clashes with different values (later sources use a renamed copy, NAME_Sk)",
          rep["func_conflict"], lambda r: f"{r[0]}: {r[1]} vs {r[2]}, up to {r[3]:.4g}")
    block("Harmonized: same sites, model hints taken from the first definition", rep.get("harmonized", []),
          lambda r: f"{r[0]} in {r[1]} {r[2]} -> {r[3]} {r[4]}")
    block("Dropped: phase sites differ from the first definition (its parameters from that source are not used)",
          rep.get("phase_dropped", []), lambda r: f"{r[0]} in {r[1]} sites {r[2]} vs {r[3]} {r[4]}")
    block("Parameters for phases the source never defines (ignored by pycalphad; dropped here)", rep["orphan"],
          lambda r: f"{r[0]}: {fmt_key(r[1])}")
    block("Possibly the same physical phase under two names (rule 2; consider --rename)", rep["phase_alias"],
          lambda r: f"{r[0]} ({r[1]}) and {r[2]} ({r[3]})")
    return L


def mark_functions(text, names):
    """pycalphad 0.12 writes function references without the TDB '#' marker, and its reader then parses names such as
    NI3PT as chemistry and fails. Put the marker back on every reference (not on the FUNCTION declaration itself)."""
    pat = re.compile(r"(?<![\w#])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(?![\w#])",
                     re.I) if names else re.compile(r"(?!x)(x)")   # matches nothing, but has a group
    lead = re.compile(r"^(\s*[-+]?[\d.]+(?:[Ee][-+]?\d+)?\s+)([A-Za-z])")   # first range: "298.15 NAME" -> "+NAME"
    after_y = re.compile(r"(\bY\s+)([A-Za-z])")                               # later ranges: "Y NAME" -> "Y +NAME"
    def signs(rest):
        return after_y.sub(r"\1+\2", lead.sub(r"\1+\2", rest))
    out = []
    for cmd in text.split("!"):
        m = re.match(r"(\s*FUNCTION\s+\S+)(.*)", cmd, re.S | re.I)
        if m:
            cmd = m.group(1) + signs(pat.sub(r"\1#", m.group(2)))
        else:
            m = re.match(r"(\s*PARAMETER\s+[^)]*\))(.*)", cmd, re.S | re.I)
            if m:
                cmd = m.group(1) + signs(pat.sub(r"\1#", m.group(2)))
        out.append(cmd)
    return "!".join(out)


def close_ranges(expr, tmax=6000.0):
    """pycalphad 0.12 writes a Piecewise branch whose condition has no upper temperature limit (e.g. 298.15 <= T) as
    raw PIECEWISE(...), which its reader rejects. Give such branches an explicit upper limit."""
    e = symengine.sympify(expr)
    if not isinstance(e, symengine.Piecewise):
        return expr
    a = e.args
    pairs = []
    for k in range(0, len(a), 2):
        val, cond = a[k], a[k + 1]
        if type(cond).__name__ in ("LessThan", "StrictLessThan") and v.T in cond.free_symbols:
            cond = symengine.And(cond, symengine.StrictLessThan(v.T, tmax))
        pairs.append((val, cond))
    return symengine.Piecewise(*pairs)


def normalize(db):
    for p in db._parameters.all():
        new = close_ranges(p["parameter"])
        if new is not p["parameter"]:
            db._parameters.update({"parameter": new}, doc_ids=[p.doc_id])
    for k, val in list(db.symbols.items()):
        db.symbols[k] = close_ranges(val)


def write(db, path, tags):
    normalize(db)
    db.to_file(path, if_exists="overwrite")
    head = "".join(f"$ splice_tdb.py source {t}: {p}\n" for t, p in tags.items())
    body = mark_functions(open(path).read(), list(db.symbols))
    open(path, "w").write(head + body)


def pure_element_check(path, temps=(298.15, 1000.0)):
    """Most stable phase of each pure element at a few temperatures (thesis Ch. 5: check unaries before anything)."""
    from pycalphad import calculate
    db = Database(path)
    rows = []
    for el in sorted(db.elements - {"VA", "/-"}):
        for T in temps:
            best = None
            for ph, rec in db.phases.items():
                if not any(any(s.name == el for s in sub) for sub in rec.constituents):
                    continue
                try:
                    r = calculate(db, [el, "VA"], ph, T=T, P=101325, N=1, output="GM", pdens=50)
                    g = float(np.nanmin(r.GM.values))
                except Exception:
                    continue
                if np.isfinite(g) and (best is None or g < best[1]):
                    best = (ph, g)
            rows.append((el, T, best))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tdbs", nargs="+", help="source TDB files; the first one wins every conflict")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--rename", action="append", default=[], metavar="FILE:OLD=NEW",
                    help="rename a phase in one source before splicing (repeatable)")
    ap.add_argument("--report", help="write the report here (default: <out>.report.md)")
    ap.add_argument("--no-check", action="store_true", help="skip the pure-element stability check")
    a = ap.parse_args(argv)
    ren = defaultdict(list)
    for r in a.rename:
        f, pair = r.rsplit(":", 1)
        old, new = pair.split("=")
        ren[f].append((old, new))
    db, rep, tags = splice(a.tdbs, ren)
    write(db, a.out, tags)
    lines = report_lines(rep, tags)
    if not a.no_check:
        lines += ["", "## Pure-element check (most stable phase in the spliced file)"]
        for el, T, best in pure_element_check(a.out):
            lines.append(f"- {el} at {T:.0f} K: {best[0] if best else '?'} ({best[1]:.1f} J/mol)" if best else
                         f"- {el} at {T:.0f} K: no phase computed")
    rp = a.report or a.out + ".report.md"
    open(rp, "w").write("\n".join(lines) + "\n")
    serious = len(rep["dup_in_file"]) + len(rep["unary_conflict"]) + len(rep["inter_conflict"])
    print(f"wrote {a.out} and {rp}; {serious} item(s) need attention" + (" -- read the report" if serious else ""))
    return 1 if serious else 0


if __name__ == "__main__":
    sys.exit(main())
