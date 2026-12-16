"""Refine a combined database with experimental or literature data, using ESPEI.

Workflow (one missing subsystem at a time, e.g. Al-Cr-Ni):

  1. tdbcombine espei-setup results/MySystem.tdb --system AL CR NI -o fit_AlCrNi
       -> fit_AlCrNi/input.tdb         the subsystem, with the missing terms as free parameters VV0001, VV0002, ...
          fit_AlCrNi/phase_models.json the phases, in ESPEI's format
          fit_AlCrNi/espei-in.yaml     ready-to-run ESPEI input (MCMC)
          fit_AlCrNi/datasets/         put your data here (one JSON file per figure or table; an example is included)
          fit_AlCrNi/HOW_TO_ADD_DATA.md
  2. add your data files to datasets/ and check them:   espei --check-datasets fit_AlCrNi/datasets
  3. fit, either
       tdbcombine espei-fit fit_AlCrNi          quick: maximum-likelihood fit (minutes), good for a first look
       cd fit_AlCrNi && espei --input espei-in.yaml   full ESPEI MCMC (hours; gives uncertainties)
  4. tdbcombine espei-merge fit_AlCrNi/fitted.tdb results/MySystem.tdb -o results/MySystem_refined.tdb
       -> the fitted terms put back into the full database (everything else unchanged)

Only the terms of the chosen subsystem are free; everything already assessed is kept fixed.
"""
from __future__ import annotations

import itertools
import json
import os
import shutil

import numpy as np

from .coverage import param_system

VV_START = 1000.0    # J/mol starting value of each free term (ESPEI's MCMC cannot start from exactly 0)


# ---------------------------------------------------------------- 1. set up
def free_terms(db, system, phases=None, orders=(0,), ordered_too=False):
    """Interaction terms of `system` (2 or 3 elements) to free: one per phase and order.
    Ordered phases of an order/disorder pair are skipped by default: the term of their disordered partner
    (e.g. FCC_A1 for L12) already enters them."""
    system = sorted(e.upper() for e in system)
    out = []
    for name, ph in db.phases.items():
        if phases and name not in phases:
            continue
        h = ph.model_hints
        if not ordered_too and h.get("disordered_phase") and h.get("disordered_phase") != name:
            continue
        cons = [sorted(s.name for s in sub) for sub in ph.constituents]
        mixing = [i for i, c in enumerate(cons) if set(system) <= set(c)]
        if not mixing:
            continue
        i = mixing[0]                       # first sublattice that can hold all of them
        arr = []
        for j, c in enumerate(cons):
            if j == i:
                arr.append(list(system))
            elif "VA" in c:
                arr.append(["VA"])
            else:
                arr.append([c[0]])          # rare; reported so the user can check it
        for order in orders:
            out.append((name, arr, order))
    return out


def setup(tdb, system, outdir, phases=None, orders=(0,), with_T=False, ordered_too=False, correction=False):
    """correction=True: also free terms that already exist, as extra terms added to them (pycalphad sums repeated
    parameters). Used to re-adjust a subsystem to a different set of unaries."""
    from pycalphad import Database
    from .extract import extract
    from .sanitize import read_tdb
    from .splice import mark_functions

    os.makedirs(os.path.join(outdir, "datasets"), exist_ok=True)
    system = [e.upper() for e in system]
    full = read_tdb(tdb)
    part = os.path.join(outdir, "subsystem.tdb")
    extract(full, system, system, part, include_subsystems=True)
    db = Database(part)
    existing = {(p["phase_name"], tuple(tuple(s.name for s in sub) for sub in p["constituent_array"]),
                 p["parameter_order"]) for p in db._parameters.all() if p["parameter_type"] == "L"}
    terms, k = [], 0
    for name, arr, order in free_terms(db, system, phases, orders, ordered_too):
        if not correction and (name, tuple(tuple(s) for s in arr), order) in existing:
            continue                        # already assessed: stays fixed
        k += 1
        a = f"VV{k:04d}"
        db.symbols[a] = 0.0 if correction else VV_START
        expr = __import__("symengine").Symbol(a)
        names = [a]
        if with_T:
            k += 1
            b = f"VV{k:04d}"
            db.symbols[b] = 0.0
            expr = expr + __import__("symengine").Symbol(b) * __import__("pycalphad").variables.T
            names.append(b)
        old = _find(db, "L", name, arr, order)
        if old:                             # correction: existing value + free correction
            db._parameters.update({"parameter": _add_inside(old[0]["parameter"], expr)}, doc_ids=[old[0].doc_id])
            for extra in old[1:]:
                db._parameters.remove(doc_ids=[extra.doc_id])
        else:
            db.add_parameter("L", name, arr, order, expr, force_insert=True)
        terms.append(dict(phase=name, constituents=arr, order=order, symbols=names, correction=bool(old)))
    path = os.path.join(outdir, "input.tdb")
    db.to_file(path, if_exists="overwrite")
    _txt = mark_functions(open(path).read(), list(db.symbols)); open(path, "w").write(_txt)
    comps = sorted(system) + (["VA"] if "VA" in {s.name for s in db.species} else [])
    pm = {"components": comps, "phases": {
        n: {"sublattice_model": [sorted(s.name for s in sub) for sub in p.constituents],
            "sublattice_site_ratios": [float(r) for r in p.sublattices]} for n, p in db.phases.items()}}
    json.dump(pm, open(os.path.join(outdir, "phase_models.json"), "w"), indent=2)
    open(os.path.join(outdir, "espei-in.yaml"), "w").write(
        "# Full ESPEI MCMC fit of the free terms (VV...) in input.tdb. Run:  espei --input espei-in.yaml\n"
        "system:\n  phase_models: phase_models.json\n  datasets: datasets\n"
        "output:\n  output_db: fitted.tdb\n  verbosity: 1\n"
        "mcmc:\n  iterations: 500\n  input_db: input.tdb\n  chains_per_parameter: 4\n"
        "  chain_std_deviation: 1.0       # starting spread, relative to the starting value (1 kJ/mol)\n")
    shown = []
    for t in terms:      # ESPEI uses the ordered name for both forms of an order/disorder phase
        nm = db.phases[t["phase"]].model_hints.get("ordered_phase") or t["phase"]
        if nm not in shown:
            shown.append(nm)
    _example_dataset(outdir, system, shown or list(db.phases))
    shutil.copy(os.path.join(os.path.dirname(__file__), "data", "HOW_TO_ADD_DATA.md"), outdir)
    json.dump(dict(source_tdb=os.path.abspath(tdb), system=system, terms=terms),
              open(os.path.join(outdir, "free_terms.json"), "w"), indent=2)
    return terms


def _example_dataset(outdir, system, phases):
    a, b = system[0], system[1]
    other = [e for e in system if e not in (a, b)]
    ex = {
        "components": sorted(system) + ["VA"], "phases": phases[:2],
        "conditions": {"P": 101325, "T": [1273.15]},
        "output": "ZPF",
        "values": [[[phases[0], [a, b], [0.10, 0.05]], [phases[min(1, len(phases) - 1)], [a, b], [0.25, 0.02]]]],
        "reference": "EXAMPLE - replace with: Author, Journal (year), Fig. N",
        "comment": f"Example tie-line at 1000 C: compositions are mole fractions of {a} and {b} "
                   f"({other[0] if other else 'the rest'} by difference). Delete this file once you add real data.",
        "disabled": True}
    json.dump(ex, open(os.path.join(outdir, "datasets", "EXAMPLE_tieline.json"), "w"), indent=2)


def _add_inside(base, extra):
    """base + extra, with extra added inside each valid branch when base is a Piecewise (the TDB writer cannot write
    a Piecewise nested in a sum)."""
    import symengine
    if isinstance(base, symengine.Piecewise):
        a = base.args
        pairs = []
        for e, c in zip(a[0::2], a[1::2]):
            pairs.append((e if c == symengine.true and e == 0 else e + extra, c))
        return symengine.Piecewise(*pairs)
    return base + extra


def _find(db, ptype, phase, arr, order):
    want = tuple(tuple(sorted(c)) for c in arr)
    return [p for p in db._parameters.all()
            if p["parameter_type"] == ptype and p["phase_name"] == phase and p["parameter_order"] == order
            and tuple(tuple(sorted(s.name for s in sub)) for sub in p["constituent_array"]) == want]


# ---------------------------------------------------------------- 3. quick fit (maximum likelihood)
def quick_fit(fitdir, maxiter=150, step=10000.0, log=print):
    """Maximum-likelihood fit of the VV terms to the phase-boundary (ZPF) data in datasets/. Writes fitted.tdb.

    The models are rebuilt with the trial values at every step. That is slower than ESPEI's symbolic parameters,
    but it is correct for order/disorder phases (L12, B2): there, pycalphad 0.12 takes the disordered part's
    terms as fixed numbers, so ESPEI's own fitting would not see them change."""
    from pycalphad import Database
    from scipy.optimize import minimize
    from espei.datasets import load_datasets, recursive_glob
    from espei.error_functions.zpf_error import ZPFResidual
    from espei.phase_models import PhaseModelSpecification
    from .splice import mark_functions

    dbf = Database(os.path.join(fitdir, "input.tdb"))
    ds = load_datasets(recursive_glob(os.path.join(fitdir, "datasets"), "*.json"))
    pm = PhaseModelSpecification(**json.load(open(os.path.join(fitdir, "phase_models.json"))))
    names = sorted(k for k in dbf.symbols if k.startswith("VV"))
    from espei.utils import unpack_piecewise
    x0 = np.array([float(unpack_piecewise(dbf.symbols[k])) for k in names])
    none = np.array([])

    def nll(x):
        for k, val in zip(names, x):
            dbf.symbols[k] = float(val)
        r = ZPFResidual(dbf, ds, pm, symbols_to_fit=[])
        val = -r.get_likelihood(none)
        return val if np.isfinite(val) else 1e12

    start = nll(x0)
    log(f"fitting {', '.join(names)} to {len(ds)} dataset(s); start -lnL = {start:.1f}")
    info = os.path.join(fitdir, "free_terms.json")
    tsyms = {t["symbols"][1] for t in json.load(open(info))["terms"] if len(t["symbols"]) > 1} if os.path.exists(info) else set()
    steps = np.array([step / 1000.0 if n in tsyms else step for n in names])     # J/mol/K vs J/mol
    simplex = np.vstack([x0] + [x0 + steps[i] * np.eye(len(x0))[i] for i in range(len(x0))])
    res = minimize(nll, x0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "initial_simplex": simplex, "xatol": 1.0, "fatol": 0.5})
    nll(res.x)
    log(f"done: -lnL {start:.1f} -> {res.fun:.1f}; values (J/mol): " +
        ", ".join(f"{n}={v:.0f}" for n, v in zip(names, res.x)))
    out = os.path.join(fitdir, "fitted.tdb")
    dbf.to_file(out, if_exists="overwrite")
    _txt = mark_functions(open(out).read(), list(dbf.symbols)); open(out, "w").write(_txt)
    json.dump(dict(zip(names, map(float, res.x))), open(os.path.join(fitdir, "fitted_values.json"), "w"), indent=2)
    return dict(zip(names, res.x)), start, res.fun


# ---------------------------------------------------------------- 4. merge back
def _num(expr):
    """Number held by a FUNCTION read from a TDB (a one-branch Piecewise)."""
    try:
        return float(expr)
    except Exception:
        return float(expr.args[0])


def merge(fitted_tdb, full_tdb, out, system=None):
    """Copy the fitted terms of the subsystem (VV symbols replaced by their numbers) into the full database."""
    from pycalphad import Database
    from .sanitize import read_tdb
    from .splice import mark_functions
    fit = Database(fitted_tdb)
    full = read_tdb(full_tdb)
    vv = {s: _num(v) for s, v in fit.symbols.items() if s.startswith("VV")}
    system = frozenset(e.upper() for e in system) if system else None
    added, keys = 0, []
    for p in fit._parameters.all():
        free = {str(s) for s in p["parameter"].free_symbols} & set(vv)
        if not free or (system and param_system(p) != system):
            continue
        expr = p["parameter"].subs({__import__("symengine").Symbol(s): vv[s] for s in free})
        arr0 = [[s.name for s in sub] for sub in p["constituent_array"]]
        for old in _find(full, p["parameter_type"], p["phase_name"], arr0, p["parameter_order"]):
            full._parameters.remove(doc_ids=[old.doc_id])   # replaced by the fitted (or corrected) term
        full.add_parameter(p["parameter_type"], p["phase_name"],
                           [[s.name for s in sub] for sub in p["constituent_array"]], p["parameter_order"],
                           expr, ref="tdbcombine espei fit", force_insert=True)
        added += 1
        arr = ":".join(",".join(s.name for s in sub) for sub in p["constituent_array"])
        keys.append(f"{p['parameter_type']}({p['phase_name']},{arr};{p['parameter_order']})")
    full.to_file(out, if_exists="overwrite")
    _txt = mark_functions(open(out).read(), list(full.symbols))
    # tag the fitted terms so the confidence step knows they come from a fit, not an assessment
    sysname = "-".join(sorted(system)) if system else "unknown"
    _txt = (f"$ TDBCOMBINE_FIT {sysname}: terms fitted to data with tdbcombine espei-fit ({os.path.basename(fitted_tdb)}); "
            "the confidence step counts them as partly known\n" + _txt)
    open(out, "w").write(_txt)
    return added


# ---------------------------------------------------------------- testing helper
def synthetic_zpf(ref_tdb, system, T, outdir, step=0.1, phases=None, label="reference database"):
    """Tie-lines calculated from a trusted database, in ESPEI's ZPF format (to test the workflow)."""
    from pycalphad import Database, equilibrium, variables as v
    db = Database(ref_tdb)
    els = sorted(e.upper() for e in system)
    comps = els + ["VA"]
    phases = phases or [p for p in db.phases if set(els) & {s.name for sub in db.phases[p].constituents for s in sub}]
    a, b = els[0], els[1]
    values, n = [], 0
    grid = np.arange(step, 1, step)
    for xa, xb in itertools.product(grid, grid):
        if xa + xb >= 1 - 1e-9:
            continue
        eq = equilibrium(db, comps, phases, {v.T: T, v.P: 101325, v.N: 1, v.X(a): xa, v.X(b): xb})
        ph = eq.Phase.values.squeeze()
        X = eq.X.values.squeeze()
        cn = list(eq.component.values)
        live = [i for i, p in enumerate(ph) if p]
        if len(live) != 2:
            continue
        # keep pycalphad's names: ESPEI drops a disordered partner (FCC_A1) when its ordered phase is present
        values.append([[str(ph[i]), [a, b],
                        [round(float(X[i][cn.index(a)]), 4), round(float(X[i][cn.index(b)]), 4)]] for i in live])
        n += 1
    used = sorted({r[0] for reg in values for r in reg})
    ds = {"components": comps, "phases": used, "conditions": {"P": 101325, "T": [float(T)] * len(values)},
          "output": "ZPF", "values": values, "reference": f"calculated from {label}",
          "comment": f"{n} two-phase tie-lines at {T} K (synthetic test data)"}
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"zpf_{int(T)}K.json")
    json.dump(ds, open(path, "w"), indent=1)
    return path, n


def synthetic_zpf_binary(ref_tdb, system, temps, outdir, step=0.02, phases=None, label="reference database"):
    """Two-phase tie-lines of a binary over a range of temperatures, in ESPEI's ZPF format."""
    from pycalphad import Database, equilibrium, variables as v
    from .sanitize import read_tdb
    db = read_tdb(ref_tdb)
    a, b = sorted(e.upper() for e in system)
    comps = [a, b, "VA"]
    phases = phases or [p for p in db.phases
                        if {a, b} & {s.name for sub in db.phases[p].constituents for s in sub}]
    values, Ts = [], []
    for T in temps:
        eq = equilibrium(db, comps, phases, {v.T: T, v.P: 101325, v.N: 1, v.X(b): (step, 1 - step / 2, step)})
        ph, X = eq.Phase.values.squeeze(), eq.X.values.squeeze()
        cn = list(eq.component.values)
        seen = set()
        for k in range(ph.shape[0]):
            live = [i for i, p in enumerate(ph[k]) if p]
            if len(live) != 2:
                continue
            key = tuple(sorted(str(ph[k][i]) for i in live))
            if key in seen:
                continue
            seen.add(key)
            values.append([[str(ph[k][i]), [b], [round(float(X[k][i][cn.index(b)]), 4)]] for i in live])
            Ts.append(float(T))
    used = sorted({r[0] for reg in values for r in reg})
    ds = {"components": comps, "phases": used, "conditions": {"P": 101325, "T": Ts}, "output": "ZPF",
          "values": values, "reference": f"calculated from {label}",
          "comment": f"{len(values)} two-phase tie-lines of {a}-{b} (one per phase pair and temperature)"}
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"zpf_{a}-{b}.json")
    json.dump(ds, open(path, "w"), indent=1)
    return path, len(values)


def _rename_to_fit_phases(fitdir, dataset_path):
    """Use the fit database's names: its ordered name for an order/disorder pair (ESPEI drops the disordered
    partner), and drop tie-lines with a phase the fit database does not have."""
    from pycalphad import Database
    db = Database(os.path.join(fitdir, "input.tdb"))
    ren = {n: (p.model_hints.get("ordered_phase") or n) for n, p in db.phases.items()}
    ds = json.load(open(dataset_path))
    keep_v, keep_T = [], []
    for reg, T in zip(ds["values"], ds["conditions"]["T"]):
        if all(r[0] in ren for r in reg):
            keep_v.append([[ren[r[0]]] + r[1:] for r in reg])
            keep_T.append(T)
    ds["values"], ds["conditions"]["T"] = keep_v, keep_T
    ds["phases"] = sorted({r[0] for reg in keep_v for r in reg})
    json.dump(ds, open(dataset_path, "w"), indent=1)


def unary_correct(combined_tdb, source_tdb, pair, outdir, temps=None, phases=None, log=print):
    """Re-adjust binary `pair` (taken from source_tdb) to the unaries kept in combined_tdb: add a correction term
    dL0 = a + b*T to each phase so that the binary's phase boundaries, computed with the kept unaries,
    match the source's own phase diagram. Returns the path of fitted.tdb (merge it with espei-merge)."""
    temps = temps or list(np.arange(600.0, 2001.0, 50.0))
    terms = setup(combined_tdb, pair, outdir, phases, orders=(0,), with_T=True, correction=True)
    log(f"{len(terms)} correction terms on {'-'.join(pair)}: " + ", ".join(sorted({t['phase'] for t in terms})))
    path, n = synthetic_zpf_binary(source_tdb, pair, temps, os.path.join(outdir, "datasets"),
                                   label=f"{os.path.basename(source_tdb)} with its own unaries")
    for f in os.listdir(os.path.join(outdir, "datasets")):
        if f.startswith("EXAMPLE"):
            os.remove(os.path.join(outdir, "datasets", f))
    _rename_to_fit_phases(outdir, path)
    log(f"target: {n} tie-lines from {os.path.basename(source_tdb)}")
    quick_fit(outdir, maxiter=400, step=2000.0, log=log)
    return os.path.join(outdir, "fitted.tdb")


def boundary_error(tdb, ref_tdb, pair, temps, step=0.02):
    """Mean |difference| (mole fraction) of two-phase boundary compositions between tdb and ref_tdb, over the
    phase pairs and temperatures both show. A quick yardstick for unary corrections."""
    import tempfile
    d = tempfile.mkdtemp()
    p1, _ = synthetic_zpf_binary(tdb, pair, temps, os.path.join(d, "a"), step)
    p2, _ = synthetic_zpf_binary(ref_tdb, pair, temps, os.path.join(d, "b"), step)
    def index(p):
        ds = json.load(open(p)); out = {}
        for reg, T in zip(ds["values"], ds["conditions"]["T"]):
            key = (T, tuple(sorted(r[0] for r in reg)))
            out[key] = sorted(r[2][0] for r in reg)
        return out
    a, b = index(p1), index(p2)
    common = set(a) & set(b)
    if not common:
        return float("nan"), 0, len(b)
    errs = [abs(x - y) for k in common for x, y in zip(a[k], b[k])]
    return float(np.mean(errs)), len(common), len(b)
