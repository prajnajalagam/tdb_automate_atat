"""Equilibrium calculations on an assembled database, made robust for many components.

What this session learned and builds in:
  * pycalphad's solver can return NaN for a 9-17 component system with the default starting grid; several starting
    grids (pdens) are tried and the converged result with the lowest Gibbs energy is kept.
  * Composition sets are labelled by their chemistry, not their phase name: an FCC set rich in an interstitial is a
    carbide/nitride (MC), an L12 set with the gamma-prime former enriched on the 0.25 sublattice is gamma prime,
    and an FCC/L12 set without either is the disordered matrix.
  * A phase that does not form is reported with its driving force (kJ/mol; > 0 means it should form), so "missing"
    phases can be judged quantitatively.
"""
from __future__ import annotations

import csv
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from pycalphad import Database, calculate, equilibrium, variables as v

INTERSTITIALS = ("C", "N", "B", "O", "H")
PDENS = (300, 500, 1000, 2000)


def conditions(x, T, dependent=None):
    """x: {element: mole fraction}; the dependent (balance) element defaults to the largest."""
    dep = dependent or max(x, key=x.get)
    c = {v.T: float(T), v.P: 101325.0, v.N: 1.0}
    c.update({v.X(e): float(val) for e, val in x.items() if e != dep})
    return c


def robust_equilibrium(db, x, T, phases, pdens=PDENS, dependent=None):
    """Lowest-GM converged equilibrium over several starting grids. Returns the pycalphad Dataset or None."""
    comps = sorted(x) + ["VA"]
    best = None
    for pd in pdens:
        try:
            eq = equilibrium(db, comps, phases, conditions(x, T, dependent), calc_opts={"pdens": pd})
        except Exception:
            continue
        g = float(eq.GM.values.squeeze())
        if np.isfinite(g) and (best is None or g < best[0] - 1e-6):
            best = (g, eq)
    return best[1] if best else None


_LAYOUT = {}


def _site_fractions(db, phase, comps, y):
    """Map the flat Y vector of one composition set to [{species: y} per sublattice]. The layout is taken from
    pycalphad's own Model: for an ordered phase it extends the sublattices to its disordered partner's constituents,
    so the database's constituent lists would misalign."""
    from pycalphad import Model
    key = (id(db), phase, tuple(comps))
    if key not in _LAYOUT:   # Model.site_fractions is in the same order as the Y vector (Model.constituents is a set)
        _LAYOUT[key] = [(sf.sublattice_index, sf.species.name) for sf in Model(db, comps, phase).site_fractions]
    nsub = 1 + max(i for i, _ in _LAYOUT[key])
    out = [dict() for _ in range(nsub)]
    for k, (i, name) in enumerate(_LAYOUT[key]):
        out[i][name] = float(y[k])
    return out


def label_set(db, phase, comps, y, xset, formers=("AL", "TI", "TA", "NB", "GA")):
    """Physical label of one composition set (see module docstring)."""
    sites = _site_fractions(db, phase, comps, y)
    inter = [e for e in INTERSTITIALS if e in comps]
    if inter and len(sites) >= 2:
        last = sites[-1]
        top = max(inter, key=lambda e: last.get(e, 0.0))
        if last.get(top, 0.0) > 0.2:
            return f"M{top} ({phase})"
    hints = db.phases[phase].model_hints
    dis = hints.get("disordered_phase") or ""
    if dis and not any(k in dis for k in ("FCC", "BCC")):
        return phase                                  # e.g. SIGMA_D8B with its disordered part DIS_SIG
    if hints.get("disordered_phase") and hints.get("disordered_phase") != phase and len(sites) >= 2:
        a, b = sites[0], sites[1]
        if "BCC" in hints["disordered_phase"] or "B2" in phase:      # ordered bcc
            if max(abs(a[e] - b.get(e, a[e])) for e in a) > 0.05:
                return f"B2 ({phase})"
            return f"{hints['disordered_phase']} (disordered)"
        f = [e for e in formers if e in a and e in b]
        if f and max(b[e] - a[e] for e in f) > 0.05:
            return f"L12 gamma-prime ({phase})"
        if max(abs(a[e] - b.get(e, a[e])) for e in a) > 0.05:
            return f"ordered, not gamma-prime ({phase})"
        return f"{hints['disordered_phase']} (disordered)"
    return phase


def phase_table(db, eq, x):
    """[(label, mole fraction, {element: x in that set})] for one equilibrium."""
    comps = sorted(x) + ["VA"]
    names = list(eq.component.values)
    ph, f = eq.Phase.values.squeeze(), eq.NP.values.squeeze()
    X, Y = eq.X.values.squeeze(), eq.Y.values.squeeze()
    rows = {}
    for i, p in enumerate(ph):
        if not p or not f[i] > 1e-7:
            continue
        lab = label_set(db, str(p), comps, Y[i], X[i])
        r = rows.setdefault(lab, [0.0, {}])
        r[0] += float(f[i])
        r[1] = {n: float(X[i][j]) for j, n in enumerate(names) if X[i][j] > 0.01}
    return [(k, val[0], val[1]) for k, val in rows.items()]


def driving_forces(db, eq, x, phases, pdens=3000):
    """Driving force (J/mol of atoms; > 0 = should form) of each phase at the chemical potentials of `eq`."""
    comps = sorted(x) + ["VA"]
    mu = eq.MU.values.squeeze()
    T = float(eq.T.values.squeeze())
    out = {}
    for p in phases:
        try:
            r = calculate(db, comps, p, T=T, P=101325, N=1, pdens=pdens)
            out[p] = float(np.nanmax(r.X.values.squeeze() @ mu - r.GM.values.squeeze()))
        except Exception:
            out[p] = float("nan")
    return out


def sweep(db, x, temperatures, phases=None, csv_out=None, log=print):
    """Phase fractions vs temperature (K). Writes T, label, fraction, composition rows."""
    if isinstance(db, str):
        db = Database(db)
    phases = phases or [p for p in db.phases if "gas" not in db.phases[p].model_hints and p != "GAS"]
    rows = []
    for T in temperatures:
        eq = robust_equilibrium(db, x, T, phases)
        if eq is None:
            rows.append(dict(T_K=T, phase="SOLVER FAILED", mole_fraction=float("nan"), composition=""))
            log(f"{T:.0f} K: solver failed at every starting grid")
            continue
        tab = phase_table(db, eq, x)
        for lab, fr, comp in tab:
            rows.append(dict(T_K=T, phase=lab, mole_fraction=fr,
                             composition=", ".join(f"{k} {val:.3f}" for k, val in comp.items())))
        log(f"{T:.0f} K: " + "; ".join(f"{lab} {fr:.4g}" for lab, fr, _ in tab))
    if csv_out:
        with open(csv_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["T_K", "phase", "mole_fraction", "composition"])
            w.writeheader()
            w.writerows(rows)
    return rows


# standard atomic weights (IUPAC 2021, abridged to alloying elements)
MASS = {"H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "MG": 24.305, "AL": 26.982, "SI": 28.085,
        "P": 30.974, "S": 32.06, "CA": 40.078, "SC": 44.956, "TI": 47.867, "V": 50.942, "CR": 51.996, "MN": 54.938,
        "FE": 55.845, "CO": 58.933, "NI": 58.693, "CU": 63.546, "ZN": 65.38, "GA": 69.723, "GE": 72.630,
        "Y": 88.906, "ZR": 91.224, "NB": 92.906, "MO": 95.95, "RU": 101.07, "RH": 102.906, "PD": 106.42,
        "AG": 107.868, "SN": 118.71, "LA": 138.905, "CE": 140.116, "HF": 178.49, "TA": 180.948, "W": 183.84,
        "RE": 186.207, "OS": 190.23, "IR": 192.217, "PT": 195.084, "AU": 196.967}


def wt_to_mole(wt, masses=MASS):
    """{element: wt%} with one element given as "bal" -> {element: mole fraction}."""
    wt = {e.upper(): val for e, val in wt.items()}
    bal = [e for e, val in wt.items() if isinstance(val, str) and val.lower().startswith("bal")]
    fixed = {e: float(val) for e, val in wt.items() if e not in bal}
    if bal:
        fixed[bal[0]] = 100.0 - sum(fixed.values())
    n = {e: fixed[e] / masses[e] for e in fixed}
    s = sum(n.values())
    return {e: n[e] / s for e in n}
