"""Where is an assembled database extrapolating, and how much should a result be trusted?

Three layers, all computed from what the database actually contains:

1. Gap weight (per phase, at that phase's own composition). A missing binary i-j can shift a phase's Gibbs energy by
   about L_bin * x_i * x_j, a missing ternary i-j-k by about L_ter * x_i * x_j * x_k (Redlich-Kister / Muggianu form).
   sigma_G = sqrt(sum of squares) is an order-of-magnitude uncertainty (J/mol of atoms). L_bin and L_ter are
   "typical interaction sizes" (defaults 20 and 30 kJ/mol; change them to match the chemistry).
2. Decision margin. The equilibrium is only as firm as the gap between the stable phases and their nearest competitor:
   margin = -(largest driving force among phases that did not form). If margin < 2 * sigma_G, a missing description
   could plausibly change the phase assemblage.
3. Phase-model completeness. For each phase and element: is the element described in that phase by assessed
   interaction parameters with the base elements ("assessed"), only by an endmember ("endmember only"), or not at all
   ("absent")? This catches cases (e.g. Nb missing from the MC carbide, Re missing from the liquid) that layer 1
   cannot, because a phase that cannot hold an element never shows it in its composition.

Confidence classes per point: high (margin >= 4 sigma), medium (2-4 sigma), low (< 2 sigma).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .calc import driving_forces
from .coverage import param_system

L_BIN, L_TER = 20000.0, 100000.0
CHECK_ORDERING = False   # True = slower in-phase ordering check


FITTED_FACTOR = 0.5   # terms fitted by tdbcombine's ESPEI step count as half known (constrained only by your data)


def assessed_systems(db):
    """{subsystem (frozenset): remaining uncertainty factor}: 0 = assessed in a source file,
    FITTED_FACTOR = only fitted with `tdbcombine espei-fit`. Subsystems not listed count fully (factor 1)."""
    from .sanitize import FITTED
    out = {}
    for p in db._parameters.all():
        s = param_system(p)
        out[s] = FITTED_FACTOR if s in FITTED else 0.0
    return out


def _factor(assessed, system):
    if isinstance(assessed, dict):
        return assessed.get(system, 1.0)
    return 0.0 if system in assessed else 1.0


def sigma_g(xphase, assessed, l_bin=L_BIN, l_ter=L_TER, floor=1e-4):
    """Gap-weight uncertainty (J/mol) of one phase at composition xphase {element: x}."""
    els = [e for e, val in xphase.items() if val > floor and e not in ("VA",)]
    var, gaps = 0.0, []
    for a, b in itertools.combinations(sorted(els), 2):
        f = _factor(assessed, frozenset((a, b)))
        if f > 0:
            w = f * l_bin * xphase[a] * xphase[b]
            var += w * w
            gaps.append((f"{a}-{b}", w))
    for a, b, c in itertools.combinations(sorted(els), 3):
        f = _factor(assessed, frozenset((a, b, c)))
        if f > 0:
            w = f * l_ter * xphase[a] * xphase[b] * xphase[c]
            var += w * w
            gaps.append((f"{a}-{b}-{c}", w))
    gaps.sort(key=lambda t: -t[1])
    return math.sqrt(var), gaps


def classify(margin, sigma):
    if not np.isfinite(margin):
        return "unknown"
    if sigma <= 0:
        return "high"
    r = margin / sigma
    return "high" if r >= 4 else "medium" if r >= 2 else "low"


def point_confidence(db, eq, x, phases, table, assessed=None, l_bin=L_BIN, l_ter=L_TER, df_pdens=300):
    """Confidence of one equilibrium. table = calc.phase_table(db, eq, x).
    Returns dict(sigma, margin, nearest, cls, gaps)."""
    assessed = assessed or assessed_systems(db)
    present = set(str(p) for p in eq.Phase.values.squeeze() if p)
    sig, gaps = 0.0, []
    for lab, frac, comp in table:          # the largest uncertainty among the phases present (and the alloy itself)
        s, g = sigma_g(comp, assessed, l_bin, l_ter)
        if s > sig:
            sig, gaps = s, g
    s_alloy, g_alloy = sigma_g(x, assessed, l_bin, l_ter)
    if s_alloy > sig:
        sig, gaps = s_alloy, g_alloy
    # an ordered phase and its disordered partner are one phase: neither competes with the other
    same = set(present)
    for p in present:
        h = db.phases[p].model_hints
        same |= {h.get("disordered_phase"), h.get("ordered_phase")} - {None}
    absent = [p for p in phases if p not in same]
    df = driving_forces(db, eq, x, absent, pdens=df_pdens) if absent else {}
    finite = {p: val for p, val in df.items() if np.isfinite(val)}
    if finite:
        nearest = max(finite, key=finite.get)
        margin = -finite[nearest]
    else:
        nearest, margin = None, float("inf")
    # ordering decisions inside one phase (slow; opt-in)
    for p, dg in (ordering_margins(db, eq, x) if CHECK_ORDERING else {}).items():
        if dg < margin:
            margin, nearest = dg, f"{p} ordering"
    return dict(sigma=sig, margin=margin, nearest=nearest, cls=classify(margin, sig), gaps=gaps[:3])


def ordering_margins(db, eq, x, tol=0.02, pdens=2000):
    """For each stable set of an order/disorder phase: Gibbs-energy gap (J/mol) between its state and the best state
    of the other kind (ordered vs disordered) at nearly the same composition."""
    from pycalphad import calculate
    from .calc import _site_fractions
    comps = sorted(x) + ["VA"]
    T = float(eq.T.values.squeeze())
    names = list(eq.component.values)
    out = {}
    ph, f = eq.Phase.values.squeeze(), eq.NP.values.squeeze()
    X, Y, G = eq.X.values.squeeze(), eq.Y.values.squeeze(), eq.GM.values.squeeze()
    cache = {}
    for i, p in enumerate(ph):
        p = str(p)
        if not p or not f[i] > 1e-6:
            continue
        h = db.phases[p].model_hints
        if not h.get("disordered_phase") or h.get("disordered_phase") == p:
            continue
        if p not in cache:
            r = calculate(db, comps, p, T=T, P=101325, N=1, pdens=pdens)
            xs = r.X.values.squeeze(); gs = r.GM.values.squeeze(); ys = r.Y.values.squeeze()
            ordd = np.array([max(abs(a - sf[1].get(k, a)) for k, a in sf[0].items()) if len(sf) > 1 else 0.0
                             for sf in (_site_fractions(db, p, comps, y) for y in ys)])
            cache[p] = (xs, gs, ordd)
        xs, gs, ordd = cache[p]
        near = np.all(np.abs(xs - X[i][None, :len(names)]) < tol, axis=1)
        sfi = _site_fractions(db, p, comps, Y[i])
        is_ord = len(sfi) > 1 and max(abs(a - sfi[1].get(k, a)) for k, a in sfi[0].items()) > 0.05
        other = near & ((ordd <= 0.05) if is_ord else (ordd > 0.05))
        if other.any():
            g_set = float(np.dot(X[i][:len(names)], eq.MU.values.squeeze()))   # set's G on the tangent plane
            out[p] = float(np.nanmin(gs[other]) - g_set)
    return out


def completeness(db, elements, base):
    """{phase: {element: 'assessed' | 'endmember only' | 'absent'}} for the elements that matter."""
    base = set(base)
    out = {}
    for name, ph in db.phases.items():
        allowed = {s.name for sub in ph.constituents for s in sub}
        sys_by_el = {e: set() for e in elements}
        for p in db._parameters.all():
            if p["phase_name"] != name:
                continue
            s = param_system(p)
            for e in s:
                if e in sys_by_el:
                    sys_by_el[e].add(s)
        row = {}
        for e in elements:
            if e not in allowed:
                row[e] = "absent"
            elif any(len(s) > 1 and (s - {e}) & base for s in sys_by_el[e]) or (e in base and any(len(s) > 1 for s in sys_by_el[e])):
                row[e] = "assessed"
            elif sys_by_el[e]:
                row[e] = "endmember only"
            else:
                row[e] = "absent"
        out[name] = row
    return out


def completeness_lines(comp, phases, elements):
    sym = {"assessed": "A", "endmember only": "e", "absent": "-"}
    L = ["| Phase | " + " | ".join(elements) + " |", "|---|" + "---|" * len(elements)]
    for p in phases:
        if p in comp:
            L.append(f"| {p} | " + " | ".join(sym[comp[p][e]] for e in elements) + " |")
    L.append("")
    L.append("A = described with assessed interactions with a base element; e = endmember only; - = cannot enter the "
             "phase in this database.")
    return L
