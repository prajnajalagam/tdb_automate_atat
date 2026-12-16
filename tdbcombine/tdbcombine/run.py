"""One command for any multicomponent system: assemble, report gaps, write the search prompt, compute, compare.

    python3 -m tdbcombine.run examples/grx810/grx810.yaml

Config keys (YAML):
  name, outdir
  base: [major elements]            solutes: [dilute elements]   (omit solutes to use every subsystem)
  pairs: [NB-C, ...]                merges: [SIGMA_SGTE=SIGMA, ...]
  sources: [TDB paths, most trusted first]
  composition: {wt: {NI: bal, CO: 33, ...}}  or  {x: {NI: 0.32, ...}}
  temperatures_C: {start: 750, stop: 1450, step: 25}   or a list
  phases: [optional subset; default all condensed phases]
  check_phases: [phases whose driving force to report, e.g. SIGMA, MU_PHASE]
  check_temperatures_C: [750, 1093]
  reference: {csv: path, label: "Thermo-Calc TCNI8", T_column: T_C, phase_column: phase, value_column: mole_fraction,
              phase_map: {carbide_MC: MC, liquid: LIQUID}}
  purpose: one line for the search prompt
"""
from __future__ import annotations

import csv
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import yaml
from pycalphad import Database

from .confidence import assessed_systems, point_confidence, completeness, completeness_lines
from .calc import phase_table, driving_forces, robust_equilibrium, sweep, wt_to_mole
from .combine import combine
from .search_prompt import build_prompt


def _temps(spec):
    if isinstance(spec, dict):
        return list(np.arange(spec["start"], spec["stop"] + 1e-9, spec["step"]))
    return list(spec)


def _family(label):
    """Collapse labels to families for plotting and comparison."""
    l = label.upper()
    if l.startswith("MC ") or l.startswith("MN ") or l.startswith("MB "):
        return "MC"
    if "GAMMA-PRIME" in l:
        return "GAMMA_PRIME"
    if l.startswith("FCC") or "FCC_A1 (DISORDERED)" in l:
        return "FCC"
    if l.startswith("SIGMA"):
        return "SIGMA"
    if l.startswith("MU"):
        return "MU"
    if l.startswith("LAVES"):
        return "LAVES"
    return l.split(" ")[0]


def plot(rows, ref, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "no-latex"])
    except Exception:
        pass
    fam = {}
    for r in rows:
        if r["phase"] != "SOLVER FAILED":
            fam.setdefault(_family(r["phase"]), {}).setdefault(r["T_K"] - 273.15, 0.0)
            fam[_family(r["phase"])][r["T_K"] - 273.15] += r["mole_fraction"]
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    names = sorted(set(fam) | set(ref))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, n in enumerate(names):
        c = colours[i % len(colours)]
        if n in fam:
            t = sorted(fam[n]); ax.plot(t, [fam[n][k] for k in t], "-", lw=2, color=c, label=n)
        if n in ref:
            pts = sorted(ref[n]); ax.plot([p[0] for p in pts], [p[1] for p in pts], "--", lw=1.3, color=c,
                                          label=None if n in fam else f"{n} (reference only)")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.3)
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Mole fraction"); ax.set_title(title, fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def run(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    here = os.path.dirname(os.path.abspath(cfg_path))
    def rel(p):
        if p.startswith("pycalphad:"):          # databases bundled with pycalphad (handy for demos)
            import pycalphad
            return os.path.join(os.path.dirname(pycalphad.__file__), "tests", "databases", p.split(":", 1)[1])
        return p if os.path.isabs(p) else os.path.join(here, p)
    out = rel(cfg.get("outdir", "out")); os.makedirs(out, exist_ok=True)
    name = cfg.get("name", "system")
    base = [e.upper() for e in cfg.get("base", [])]
    sol = [e.upper() for e in cfg.get("solutes", [])]
    els = sorted(set(base + sol + [e.upper() for e in cfg.get("elements", [])]))
    pairs = [tuple(p.upper().split("-")) for p in cfg.get("pairs", [])]
    merges = [tuple(m.upper().split("=")) for m in cfg.get("merges", [])]
    srcs = [rel(s) for s in cfg["sources"]]
    gone = [s for s in srcs if not os.path.exists(s)]
    if gone:
        raise SystemExit("These source files listed in the config were not found (paths are relative to the config "
                         f"file, {here}):\n  " + "\n  ".join(gone) +
                         "\nDownload them (see SOURCES.md next to the config) or remove them from sources:.")
    log = []
    say = lambda s: (print(s, flush=True), log.append(s))
    t0 = time.time()
    tdb, report, info = combine(els, srcs, os.path.join(out, f"{name}.tdb"), base, sol, pairs, merges=merges)
    say(f"combined {len(els)} elements from {len(srcs)} sources in {time.time() - t0:.0f} s; "
        f"missing: {', '.join(info['missing']) or 'none'}")
    from .splice import load as _l  # noqa: F401  (keeps import graph simple)
    try:
        rep_txt = open(report).read()
        if "phase dropped" in rep_txt.lower() or "## Phase dropped" in rep_txt:
            say("WARNING: some phases were dropped from a source because their sublattice model differs; "
                f"see {os.path.basename(report)}")
    except Exception:
        pass
    prompt = build_prompt(els, info["missing"], cfg.get("purpose", ""))
    open(os.path.join(out, "search_prompt.md"), "w").write(prompt)
    comp = cfg["composition"]
    x = wt_to_mole(comp["wt"]) if "wt" in comp else {e.upper(): float(val) for e, val in comp["x"].items()}
    x = {e: val for e, val in x.items() if e in els}
    s = sum(x.values()); x = {e: val / s for e, val in x.items()}
    db = Database(tdb)
    from .sanitize import FITTED
    if FITTED:
        say("note: terms fitted with tdbcombine espei-fit are counted as partly known for "
            + ", ".join("-".join(sorted(f)) for f in FITTED))
    phases = cfg.get("phases") or [p for p in db.phases if p != "GAS" and "gas" not in db.phases[p].model_hints]
    absent = [p for p in phases if p not in db.phases]
    if absent:
        say(f"WARNING: these phases are not in the combined database and were skipped: {', '.join(absent)} "
            f"(available: {', '.join(sorted(db.phases))})")
        phases = [p for p in phases if p in db.phases]
    rows = sweep(db, x, [t + 273.15 for t in _temps(cfg["temperatures_C"])], phases,
                 csv_out=os.path.join(out, "phase_fractions.csv"), log=say)
    dfl, conf = [], []
    assessed = assessed_systems(db)
    for tc in cfg.get("check_temperatures_C", []):
        eq = robust_equilibrium(db, x, tc + 273.15, phases)
        if eq is None:
            continue
        try:
            c = point_confidence(db, eq, x, phases, phase_table(db, eq, x), assessed)
            conf.append((tc, "+".join(sorted({lab for lab, _, _ in phase_table(db, eq, x)})), c))
        except Exception as e:
            say(f"confidence skipped at {tc} C: {e}")
        chk = [p for p in cfg.get("check_phases", []) if p in db.phases]
        for p, val in driving_forces(db, eq, x, chk).items():
            dfl.append((tc, p, val / 1000))
    ref = {}
    rc = cfg.get("reference")
    if rc:
        pm = rc.get("phase_map", {})
        for r in csv.DictReader(open(rel(rc["csv"]))):
            fam = pm.get(r[rc.get("phase_column", "phase")], r[rc.get("phase_column", "phase")]).upper()
            ref.setdefault(fam, []).append((float(r[rc.get("T_column", "T_C")]),
                                             float(r[rc.get("value_column", "mole_fraction")])))
    title = f"{name}: solid = assembled database" + (f"; dashed = {rc['label']}" if rc else "")
    try:
        plot(rows, ref, os.path.join(out, "phase_fractions.png"), title)
    except Exception as e:
        say(f"plot skipped: {e}")
    S = [f"# {name}: tdbcombine run", "", f"Elements: {'-'.join(els)}; composition (mole fraction): " +
         ", ".join(f"{e} {val:.4f}" for e, val in sorted(x.items(), key=lambda t: -t[1])), "",
         f"Database: {os.path.basename(tdb)} (report: {os.path.basename(report)}); search prompt for the gaps: "
         "search_prompt.md", "", "## Missing subsystems", "", ", ".join(info["missing"]) or "none", "",
         "## Driving forces of phases that did not form (kJ/mol; > 0 means it should form)", "",
         "| T (°C) | Phase | Driving force |", "|---|---|---|"] + [f"| {t:.0f} | {p} | {d:+.2f} |" for t, p, d in dfl]
    try:
        from .unaries import compare as _ucmp, summary_lines as _ulines
        urows = _ucmp(srcs, els)
        if any(r[6] == "lattice stability differs" for r in urows):
            say("WARNING: the source files use different pure-element (unary) descriptions; see summary.md")
        S += ["", "## Unary (pure-element) consistency between source files", ""] + _ulines(urows, report)
    except Exception as e:
        say(f"unary check skipped: {e}")
    S += ["", "## Confidence at the check temperatures (rough: margin of the phase decision vs. the energy the missing "
          "subsystems could add)", "", "| T (°C) | Phases | Margin (kJ/mol) | Gap σ (kJ/mol) | Class | Largest gaps |",
          "|---|---|---|---|---|---|"] + [
        f"| {t:.0f} | {ph} | {c['margin'] / 1000:.2f} | {c['sigma'] / 1000:.2f} | {c['cls']} | "
        f"{', '.join(g[0] if isinstance(g, (tuple, list)) else str(g) for g in c['gaps'])} |" for t, ph, c in conf]
    try:
        S += ["", "## Phase-model completeness (which phases are described in which subsystems)", ""] + \
             completeness_lines(completeness(db, els, base or els), phases, els)
    except Exception as e:
        say(f"completeness table skipped: {e}")
    sec = cfg.get("section")
    if sec:
        from .section import section as _section, plot as _splot
        refdb = Database(rel(sec["reference_tdb"])) if sec.get("reference_tdb") else None
        rows_s = _section(db, [e.upper() for e in sec["elements"]], sec["T_C"] + 273.15, sec.get("step", 0.1),
                          {k.upper(): v for k, v in sec.get("fixed", {}).items()}, phases, refdb)
        _splot(rows_s, [e.upper() for e in sec["elements"]], sec["T_C"] + 273.15, os.path.join(out, "section.png"),
               f"{name}: {'-'.join(sec['elements'])} at {sec['T_C']} °C")
        S += ["", "Isothermal section with confidence markers: section.png"]
        if refdb is not None:
            from .section import calibration as _cal
            S += ["", "Check against the reference database (confidence class: points, of which disagree): " +
                  ", ".join(f"{k} {v[0]} ({v[1]})" for k, v in _cal(rows_s).items())]
    from .sanitize import LAST_FIXES
    if LAST_FIXES:
        S += ["", "## Source files repaired on reading (Thermo-Calc syntax pycalphad cannot parse; Gibbs energies "
              "untouched)", ""] + [f"- {f}: " + ", ".join(f"{k} {v}" for k, v in n.items()) for f, n in LAST_FIXES.items()]
    S += ["", "## Log", ""] + [f"- {l}" for l in log]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(S) + "\n")
    print(f"done in {time.time() - t0:.0f} s; see {out}/summary.md")
    return out


if __name__ == "__main__":
    run(sys.argv[1])
