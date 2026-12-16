"""Are the pure-element (unary) descriptions of the source files consistent?

Only *relative* phase stabilities of a pure element matter for equilibria: if a file's G of element A is shifted by the
same function f(T) in every phase (a different reference, e.g. H298 offset), nothing changes. What does matter is a
different *lattice stability*, i.e. G(A, phase) - G(A, reference phase), between files. A binary A-B taken from file S2
was fitted with S2's lattice stabilities; combined with S1's unaries its phase boundaries move. This module measures
that difference for every element, phase and pair of files.
"""
from __future__ import annotations

import itertools
import os
import re

import numpy as np

T_GRID = np.arange(300.0, 2001.0, 50.0)
TOL_J = 100.0       # J/mol: differences below this are treated as the same unary set
SMALL_J = 500.0     # J/mol: differences below this are reported but do not mark subsystems as affected


def pure_energies(db, element, temps=T_GRID):
    """{phase: G(T) array} of pure `element` in every phase that can hold it (J/mol of atoms)."""
    from pycalphad import calculate
    out = {}
    comps = [element, "VA"]
    for name, ph in db.phases.items():
        cons = [{s.name for s in sub} for sub in ph.constituents]
        if not all(element in c or "VA" in c for c in cons) or not any(element in c for c in cons):
            continue
        try:
            r = calculate(db, comps, name, T=temps, P=101325, N=1, pdens=20, output="GM")
            g = np.nanmin(r.GM.values.squeeze().reshape(len(temps), -1), axis=1)
            if np.all(np.isfinite(g)):
                out[name] = g
        except Exception:
            continue
    return out


def compare(paths, elements, temps=T_GRID, tol=TOL_J):
    """Rows (element, phase, file_kept, other_file, max |difference of lattice stability| J/mol, at T, kind).
    The first file that describes an element is the one kept (as in the combine step)."""
    from .sanitize import read_tdb
    dbs = {p: read_tdb(p) for p in paths}
    rows = []
    for el in elements:
        have = [(p, pure_energies(db, el, temps)) for p, db in dbs.items()]
        have = [(p, g) for p, g in have if g]
        if len(have) < 2:
            continue
        p0, g0 = have[0]
        for p1, g1 in have[1:]:
            common = sorted(set(g0) & set(g1))
            if not common:
                continue
            ref = min(common, key=lambda ph: g0[ph][0])            # the stable phase near room temperature
            shift = g1[ref] - g0[ref]
            for ph in common:
                d = (g1[ph] - g1[ref]) - (g0[ph] - g0[ref])
                i = int(np.argmax(np.abs(d)))
                if abs(d[i]) > tol:
                    rows.append((el, ph, os.path.basename(p0), os.path.basename(p1), float(abs(d[i])), float(temps[i]),
                                 "lattice stability differs" if abs(d[i]) >= SMALL_J else "small difference"))
            if np.max(np.abs(shift)) > tol and not any(r[0] == el and r[3] == os.path.basename(p1) for r in rows):
                rows.append((el, ref, os.path.basename(p0), os.path.basename(p1), float(np.max(np.abs(shift))),
                             float(temps[int(np.argmax(np.abs(shift)))]), "reference shift only (harmless)"))
    return rows


def chosen_sources(report_path):
    """{subsystem 'A-B': file} from a combine report's 'Source chosen per subsystem' table."""
    out, on = {}, False
    for line in open(report_path):
        if line.startswith("## Source chosen"):
            on = True
            continue
        if on and line.startswith("## "):
            break
        m = re.match(r"\|\s*([A-Z]+(?:-[A-Z]+)*)\s*\|\s*([^|]+?)\s*\|", line)
        if on and m:
            out[m.group(1)] = m.group(2)
    return out


def summary_lines(rows, report_path=None):
    bad = [r for r in rows if r[6] == "lattice stability differs"]
    L = ["| Element | Phase | Kept from | Differs in | Max difference (J/mol) | at T (K) | Kind |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.0f} | {r[5]:.0f} | {r[6]} |" for r in rows] or ["| - | - | - | - | - | - | all consistent |"]
    if bad and report_path:
        ch = chosen_sources(report_path)
        hit = sorted({sub for sub, f in ch.items() for r in bad
                      if len(sub.split("-")) >= 2 and r[0] in sub.split("-") and os.path.basename(f) == r[3]})
        if hit:
            L += ["", "**Affected subsystems** (taken from a file whose lattice stabilities differ from the ones kept; "
                  "their phase boundaries can shift): " + ", ".join(hit),
                  "", "Fix: list the file whose unaries you trust first, take these subsystems from files that use the "
                  "same unary set (e.g. all SGTE unary 5), or refit them with `tdbcombine unary-correct`."]
    return L


# ---------------------------------------------------------------- correction ("renormalization")
def _solution_phases(db, a, b):
    """Phases with one substitutional sublattice holding a and b (+ optional interstitial VA sublattices)."""
    out = []
    for n, ph in db.phases.items():
        cons = [{s.name for s in sub} for sub in ph.constituents]
        main = [i for i, c in enumerate(cons) if {a, b} <= c]
        rest = [c for i, c in enumerate(cons) if i not in main]
        if len(main) == 1 and all(c == {"VA"} for c in rest):
            out.append((n, main[0], len(cons)))
    return out


def _G(db, phase, a, b, main, nsub, xs, T):
    """GM of `phase` at x_b = xs (pure substitutional mixing; interstitials VA), J/mol of formula."""
    from pycalphad import calculate
    comps = sorted([a, b]) + ["VA"]
    order = sorted(s.name for s in db.phases[phase].constituents[main] if s.name in (a, b, "VA"))
    pts = []
    for x in xs:
        y = []
        for i in range(nsub):
            if i == main:
                frac = {a: 1 - x, b: x, "VA": 0.0}
                y += [frac[s] for s in order]
            else:
                y += [1.0]
        pts.append(y)
    r = calculate(db, comps, phase, T=T, P=101325, N=1, points=np.array(pts), output="GM")
    return r.GM.values.squeeze()


def correction_terms(combined_tdb, source_tdb, pair, temps=None, xgrid=None, stable_weight=1.0, other_weight=0.1):
    """Correction (dL0 = a0 + b0*T, dL1 = a1 + b1*T) for each solution phase of binary `pair`, so that the binary,
    with the unaries kept in combined_tdb, has (in the least-squares sense) the same relative phase energies as in
    source_tdb with its own unaries. The part of the difference that is common to all phases (a change of reference)
    is removed first; points where the phase is stable in the source get the most weight."""
    from pycalphad import equilibrium, variables as v
    from .sanitize import read_tdb
    a, b = sorted(e.upper() for e in pair)
    temps = np.array(temps if temps is not None else np.arange(500.0, 2001.0, 100.0))
    xs = np.array(xgrid if xgrid is not None else np.linspace(0.02, 0.98, 25))
    src, comb = read_tdb(source_tdb), read_tdb(combined_tdb)
    clay = {n: (m, k) for n, m, k in _solution_phases(comb, a, b)}
    phases = [p for p in _solution_phases(src, a, b) if p[0] in clay]
    # reference shift per element and T: difference of the stable pure phase (same in both files)
    ref = {}
    for el in (a, b):
        gs, gc = pure_energies(src, el, temps), pure_energies(comb, el, temps)
        common = [p for p in gs if p in gc]
        refp = min(common, key=lambda p: gs[p][0])
        ref[el] = gc[refp] - gs[refp]
    # where is each phase stable in the source?
    stable = {}
    try:
        comps = [a, b, "VA"]
        eq = equilibrium(src, comps, [p[0] for p in phases] + [p for p in src.phases if p not in [q[0] for q in phases]],
                         {v.T: temps, v.P: 101325, v.N: 1, v.X(b): xs})
        ph = eq.Phase.values.squeeze()          # (T, x, vertex)
        for n, _, _ in phases:
            stable[n] = np.any(ph == n, axis=-1)
    except Exception:
        pass
    out = {}
    for n, main, nsub in phases:
        rows, rhs, w = [], [], []
        for it, T in enumerate(temps):
            gs = _G(src, n, a, b, main, nsub, xs, T)
            gc = _G(comb, n, a, b, clay[n][0], clay[n][1], xs, T)
            r = (gc - gs) - ((1 - xs) * ref[a][it] + xs * ref[b][it])    # residual after removing the reference shift
            xx = (1 - xs) * xs
            for k, x in enumerate(xs):
                d = (1 - x) - x
                rows.append([xx[k], xx[k] * T, xx[k] * d, xx[k] * d * T])
                rhs.append(-r[k])
                w.append(stable_weight if (n in stable and stable[n][it, k]) else other_weight)
        A, y, W = np.array(rows), np.array(rhs), np.sqrt(np.array(w))
        ok = np.isfinite(y)
        coef, *_ = np.linalg.lstsq(A[ok] * W[ok, None], y[ok] * W[ok], rcond=None)
        resid_before = np.sqrt(np.average(y[ok] ** 2, weights=W[ok] ** 2))
        resid_after = np.sqrt(np.average((y[ok] - A[ok] @ coef) ** 2, weights=W[ok] ** 2))
        out[n] = dict(L0=(coef[0], coef[1]), L1=(coef[2], coef[3]), rms_before=float(resid_before),
                      rms_after=float(resid_after), main=clay[n][0], nsub=clay[n][1])
    return out


def apply_corrections(combined_tdb, pair, corr, out_tdb, min_rms=10.0):
    """Add the corrections to the binary's L0/L1 terms in the combined database and write out_tdb."""
    import symengine
    from pycalphad import variables as v
    from .espei_bridge import _add_inside, _find
    from .sanitize import read_tdb
    from .splice import mark_functions
    a, b = sorted(e.upper() for e in pair)
    db = read_tdb(combined_tdb)
    done = []
    for n, c in corr.items():
        if c["rms_before"] < min_rms:
            continue
        nsub = c["nsub"]
        arr = [[a, b] if i == c["main"] else ["VA"] for i in range(nsub)]
        for order, (p0, p1) in ((0, c["L0"]), (1, c["L1"])):
            extra = p0 + p1 * v.T
            old = _find(db, "L", n, arr, order)
            if old:
                db._parameters.update({"parameter": _add_inside(old[0]["parameter"], extra)}, doc_ids=[old[0].doc_id])
            else:
                db.add_parameter("L", n, arr, order, symengine.Piecewise((extra, symengine.And(v.T >= 298.15, v.T < 6000)), (0, True)),
                                 force_insert=True)
        done.append(n)
    db.to_file(out_tdb, if_exists="overwrite")
    txt = mark_functions(open(out_tdb).read(), list(db.symbols))
    txt = (f"$ TDBCOMBINE_UNARY_CORRECTED {a}-{b}: L0/L1 of {', '.join(done) or 'no phase'} adjusted to the kept "
           "unaries (tdbcombine unary-correct)\n" + txt)
    open(out_tdb, "w").write(txt)
    return done
