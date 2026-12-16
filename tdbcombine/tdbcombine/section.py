"""Isothermal section of a ternary (or a ternary cut of a multicomponent alloy with the other elements fixed), with
every grid point labelled by phase assemblage and confidence class, and optional comparison with a reference
database (to check that low-confidence regions are where the answer is actually uncertain).

    python3 -m tdbcombine.section DB.tdb --elements NI AL CR --T 1273 --step 0.05 [--fixed CO=0.1] \
        [--reference REF.tdb] -o section.png
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from pycalphad import Database

from .calc import phase_table, robust_equilibrium
from .confidence import assessed_systems, point_confidence


def grid(step, fixed_total=0.0):
    n = int(round((1 - fixed_total) / step))
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            pts.append((i * step, j * step))          # (x_B, x_C); x_A = rest
    return pts


def assemblage(table):
    fam = sorted(lab.split(" (")[0] for lab, f, _ in table if f > 1e-3)
    return " + ".join(fam)


def section(db, elements, T, step=0.05, fixed=None, phases=None, reference=None, l_bin=20000.0, l_ter=100000.0,
            log=print):
    A, B, C = [e.upper() for e in elements]
    fixed = {k.upper(): float(v) for k, v in (fixed or {}).items()}
    ft = sum(fixed.values())
    phases = phases or [p for p in db.phases if p != "GAS" and "gas" not in db.phases[p].model_hints]
    rphases = None
    if reference is not None:   # same phase list as the test database wherever the reference has those phases
        rphases = [p for p in phases if p in reference.phases]
    assessed = assessed_systems(db)
    rows = []
    for xb, xc in grid(step, ft):
        xa = 1 - ft - xb - xc
        if min(xa, xb, xc) < 1e-3:                    # skip the pure edges' corners
            continue
        x = {A: xa, B: xb, C: xc, **fixed}
        eq = robust_equilibrium(db, x, T, phases, pdens=(500, 1000))
        if eq is None:
            rows.append(dict(xA=xa, xB=xb, xC=xc, assemblage="FAILED", cls="unknown", sigma=np.nan, margin=np.nan))
            continue
        tab = phase_table(db, eq, x)
        conf = point_confidence(db, eq, x, phases, tab, assessed, l_bin, l_ter)
        r = dict(xA=xa, xB=xb, xC=xc, assemblage=assemblage(tab), cls=conf["cls"], sigma=conf["sigma"],
                 margin=conf["margin"], nearest=conf["nearest"],
                 gaps="; ".join(f"{g} {w:.0f}" for g, w in conf["gaps"]))
        if reference is not None:
            req = robust_equilibrium(reference, x, T, rphases, pdens=(500, 1000))
            r["reference"] = assemblage(phase_table(reference, req, x)) if req is not None else "FAILED"
            r["agrees"] = r["reference"] == r["assemblage"]
        rows.append(r)
    log(f"{len(rows)} points")
    return rows


def calibration(rows):
    out = {}
    for c in ("high", "medium", "low", "unknown"):
        sel = [r for r in rows if r["cls"] == c and "agrees" in r]
        if sel:
            out[c] = (len(sel), sum(1 for r in sel if not r["agrees"]))
    return out


def plot(rows, elements, T, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "no-latex"])
    except Exception:
        pass
    A, B, C = elements
    tri = lambda xb, xc: (xb + 0.5 * xc, np.sqrt(3) / 2 * xc)     # A at the origin, B right, C top
    ass = sorted({r["assemblage"] for r in rows})
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"] + ["#777777", "#bbbbbb", "#5a3d8a", "#2f6f4f"]
    cmap = {a: cols[i % len(cols)] for i, a in enumerate(ass)}
    ncol = 2 if any("agrees" in r for r in rows) else 1
    fig, axes = plt.subplots(1, ncol, figsize=(7.6 * ncol, 4.6))
    axes = np.atleast_1d(axes)
    for ax in axes:
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="k", lw=0.8)
        ax.set_aspect("equal"); ax.axis("off")
        ax.text(-0.04, -0.04, A, ha="right"); ax.text(1.04, -0.04, B); ax.text(0.5, np.sqrt(3) / 2 + 0.03, C, ha="center")
    ms = {"high": ("o", 1.0), "medium": ("o", 0.45), "low": ("x", 1.0), "unknown": ("s", 0.3)}
    for r in rows:
        px, py = tri(r["xB"], r["xC"])
        m, al = ms[r["cls"]]
        axes[0].scatter(px, py, s=30, marker=m, color=cmap[r["assemblage"]], alpha=al, linewidths=1.2)
    for a in ass:
        axes[0].scatter([], [], color=cmap[a], label=a, s=30)
    for c, (m, al) in ms.items():
        if c != "unknown":
            axes[0].scatter([], [], color="k", marker=m, alpha=al, label=f"{c} confidence", s=30)
    axes[0].legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[0].set_title(f"Assemblage and confidence, {T:.0f} K", fontsize=9)
    if ncol == 2:
        for r in rows:
            if "agrees" not in r:
                continue
            px, py = tri(r["xB"], r["xC"])
            axes[1].scatter(px, py, s=30, marker="o" if r["agrees"] else "x",
                            color="#2f6f4f" if r["agrees"] else "#c0392b")
        axes[1].scatter([], [], color="#2f6f4f", marker="o", label="same assemblage as reference")
        axes[1].scatter([], [], color="#c0392b", marker="x", label="different from reference")
        axes[1].legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        axes[1].set_title("Check against the reference database", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tdb")
    ap.add_argument("--elements", nargs=3, required=True, help="A B C (A is the balance)")
    ap.add_argument("--T", type=float, required=True, help="temperature (K)")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--fixed", nargs="*", default=[], help="other elements at fixed mole fraction, e.g. CO=0.1")
    ap.add_argument("--phases", nargs="*")
    ap.add_argument("--reference", help="reference TDB to compare against")
    ap.add_argument("--l-bin", type=float, default=20000.0)
    ap.add_argument("--l-ter", type=float, default=100000.0)
    ap.add_argument("-o", "--out", default="section.png")
    a = ap.parse_args(argv)
    els = [e.upper() for e in a.elements]
    fixed = dict(f.split("=") for f in a.fixed)
    from .sanitize import read_tdb
    rows = section(read_tdb(a.tdb), els, a.T, a.step, fixed, a.phases,
                   Database(a.reference) if a.reference else None, a.l_bin, a.l_ter)
    base = a.out.rsplit(".", 1)[0]
    with open(base + ".csv", "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    cal = calibration(rows)
    if cal:
        json.dump(cal, open(base + "_calibration.json", "w"), indent=1)
        print("confidence class: points, disagreements with reference ->", cal)
    plot(rows, els, a.T, a.out)
    print(f"wrote {a.out}, {base}.csv")


if __name__ == "__main__":
    main()
