"""One command for everything:  tdbcombine <command> ...

  tdbcombine demo                    try it: builds Ni-Al-Cr from binaries only and checks it (about 10 s)
  tdbcombine run my_system.yaml      full pipeline (combine, gaps, search prompt, phase fractions, confidence)
  tdbcombine new my_system.yaml      write a commented template config to fill in
  tdbcombine coverage ...            only list which subsystems your TDB files cover
  tdbcombine section ...             isothermal section with confidence markers
  tdbcombine combine ...             only build the combined TDB
  tdbcombine fix FILE.tdb ...        repair Thermo-Calc-exported TDBs so pycalphad can read them (-o outdir)
  tdbcombine split FULL.tdb OUTDIR   cut a database into binary-only files (for testing)

Pure-element (unary) consistency:
  tdbcombine unary-correct results/X.tdb --source CrNi-21Hao-3g.tdb --pair CR NI -o results/X_fixed.tdb
      re-adjust a binary taken from a file with different unaries (seconds)

Binaries from the open SGTE collection (Hallstedt, Calphad 2025):
  tdbcombine sgte-pick --collection mmc3.zip --unary mmc4.zip --elements NI AL CR -o databases/sgte

Refining with your own experimental / literature data (ESPEI), one missing subsystem at a time:
  tdbcombine espei-setup results/X.tdb --system AL CR NI -o fit_AlCrNi   free the missing terms, write ESPEI files
      (then put your data in fit_AlCrNi/datasets/ -- see fit_AlCrNi/HOW_TO_ADD_DATA.md)
  tdbcombine espei-fit fit_AlCrNi                                        quick fit to the data (minutes)
  tdbcombine espei-merge fit_AlCrNi results/X.tdb -o results/X_refined.tdb   put the fitted terms back
"""
import os
import shutil
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(__doc__); return
    cmd, rest = sys.argv[1], sys.argv[2:]
    sys.argv = [f"tdbcombine {cmd}"] + rest
    if cmd == "run":
        from .run import run
        if not rest:
            sys.exit("usage: tdbcombine run my_system.yaml")
        run(rest[0])
    elif cmd == "new":
        dst = rest[0] if rest else "my_system.yaml"
        if os.path.exists(dst):
            sys.exit(f"{dst} already exists; pick another name")
        shutil.copy(os.path.join(os.path.dirname(__file__), "data", "template.yaml"), dst)
        print(f"wrote {dst}: fill in the parts marked EDIT, then run  tdbcombine run {dst}")
    elif cmd == "demo":
        import pycalphad
        from .extract import split
        from .run import run
        os.makedirs("tdbcombine_demo", exist_ok=True)
        full = os.path.join(os.path.dirname(pycalphad.__file__), "tests", "databases", "alcrni.tdb")
        split(full, os.path.join("tdbcombine_demo", "binaries"))
        cfg = os.path.join("tdbcombine_demo", "demo.yaml")
        shutil.copy(os.path.join(os.path.dirname(__file__), "data", "demo.yaml"), cfg)
        run(cfg)
        print("\nOpen tdbcombine_demo/demo_out/summary.md first, then section.png and phase_fractions.png")
    elif cmd == "unary-correct":
        import argparse
        from .unaries import apply_corrections, correction_terms
        ap = argparse.ArgumentParser(prog="tdbcombine unary-correct")
        ap.add_argument("tdb", help="combined database")
        ap.add_argument("--source", required=True, help="the file the binary was taken from (with its own unaries)")
        ap.add_argument("--pair", nargs=2, required=True)
        ap.add_argument("-o", "--out", required=True)
        a = ap.parse_args(rest)
        c = correction_terms(a.tdb, a.source, a.pair)
        for n, d in c.items():
            print(f"  {n}: dL0 = {d['L0'][0]:.0f} {d['L0'][1]:+.3f}*T, dL1 = {d['L1'][0]:.0f} {d['L1'][1]:+.3f}*T; "
                  f"energy mismatch {d['rms_before']:.0f} -> {d['rms_after']:.0f} J/mol")
        done = apply_corrections(a.tdb, a.pair, c, a.out)
        print(f"wrote {a.out} (corrected: {', '.join(done) or 'nothing needed'})")
    elif cmd == "sgte-pick":
        import argparse
        from .sgte import pick
        ap = argparse.ArgumentParser(prog="tdbcombine sgte-pick")
        ap.add_argument("--collection", required=True, help="mmc3.zip of Hallstedt 2025 (or the unzipped folder)")
        ap.add_argument("--unary", help="mmc4.zip (unary50_bengt.tdb): recommended, listed first")
        ap.add_argument("--elements", nargs="+", required=True)
        ap.add_argument("--prefer", nargs="*", default=[], metavar="CR-NI=CrNi-06Hal.tdb")
        ap.add_argument("-o", "--outdir", required=True)
        a = ap.parse_args(rest)
        files, lines = pick(a.elements, a.collection, a.outdir, dict(p.split("=") for p in a.prefer), unary=a.unary)
        print("\n".join(lines[-(len(lines) - lines.index("| Binary | Chosen | Other datasets in the collection |")):]))
        print("\nPaste into your config under sources: (most trusted first):")
        for f in files:
            print(f"  - {f}")
    elif cmd.startswith("espei-"):
        _espei(cmd, rest)
    elif cmd == "fix":
        from .sanitize import main as fix_main
        sys.exit(fix_main(rest))
    elif cmd == "split":
        from .extract import split
        if len(rest) < 2:
            sys.exit("usage: tdbcombine split FULL.tdb OUTDIR")
        for f in split(rest[0], rest[1]):
            print("wrote", f)
    elif cmd in ("coverage", "section", "combine"):
        mod = __import__(f"tdbcombine.{cmd}", fromlist=["main"])
        if hasattr(mod, "main"):
            mod.main()
        else:
            import runpy; runpy.run_module(f"tdbcombine.{cmd}", run_name="__main__")
    else:
        sys.exit(f"unknown command '{cmd}'. Try: tdbcombine help")


def _espei(cmd, rest):
    import argparse
    import json
    from . import espei_bridge as eb
    if cmd == "espei-setup":
        ap = argparse.ArgumentParser(prog="tdbcombine espei-setup")
        ap.add_argument("tdb")
        ap.add_argument("--system", nargs="+", required=True, help="the 2 or 3 elements whose terms are missing")
        ap.add_argument("-o", "--outdir", required=True)
        ap.add_argument("--phases", nargs="+", help="only these phases (default: every phase that can hold them)")
        ap.add_argument("--orders", nargs="+", type=int, default=[0], help="interaction orders to free (default 0)")
        ap.add_argument("--with-T", action="store_true", help="also free a temperature term (a + b*T)")
        a = ap.parse_args(rest)
        terms = eb.setup(a.tdb, a.system, a.outdir, a.phases, tuple(a.orders), a.with_T)
        if not terms:
            print("Nothing to free: every term of this subsystem is already in the database.")
            return
        print(f"Free terms ({len(terms)}):")
        for t in terms:
            arr = ":".join(",".join(c) for c in t["constituents"])
            print(f"  L({t['phase']},{arr};{t['order']}) = {' + '.join(t['symbols'])}")
        print(f"\nNext: put your data in {a.outdir}/datasets/ (see {a.outdir}/HOW_TO_ADD_DATA.md), then\n"
              f"  tdbcombine espei-fit {a.outdir}")
    elif cmd == "espei-fit":
        ap = argparse.ArgumentParser(prog="tdbcombine espei-fit")
        ap.add_argument("fitdir")
        ap.add_argument("--maxiter", type=int, default=150)
        a = ap.parse_args(rest)
        eb.quick_fit(a.fitdir, a.maxiter)
        print(f"\nNext: tdbcombine espei-merge {a.fitdir} YOUR_COMBINED.tdb -o YOUR_COMBINED_refined.tdb")
    elif cmd == "espei-merge":
        ap = argparse.ArgumentParser(prog="tdbcombine espei-merge")
        ap.add_argument("fitdir", help="folder from espei-setup (or a fitted .tdb)")
        ap.add_argument("tdb", help="the full combined database")
        ap.add_argument("-o", "--out", required=True)
        a = ap.parse_args(rest)
        fitted = a.fitdir if a.fitdir.endswith(".tdb") else os.path.join(a.fitdir, "fitted.tdb")
        info = os.path.join(os.path.dirname(fitted), "free_terms.json")
        system = json.load(open(info))["system"] if os.path.exists(info) else None
        n = eb.merge(fitted, a.tdb, a.out, system)
        print(f"wrote {a.out}: {n} fitted terms added; everything else unchanged.\n"
              "Run your config again with this file first under sources: to see the new results and confidence.")
    elif cmd == "espei-testdata":
        ap = argparse.ArgumentParser(prog="tdbcombine espei-testdata")
        ap.add_argument("reference_tdb")
        ap.add_argument("--system", nargs=3, required=True)
        ap.add_argument("--T", type=float, required=True, help="K")
        ap.add_argument("-o", "--outdir", required=True)
        ap.add_argument("--step", type=float, default=0.1)
        a = ap.parse_args(rest)
        path, n = eb.synthetic_zpf(a.reference_tdb, a.system, a.T, a.outdir, a.step)
        print(f"wrote {path}: {n} tie-lines calculated from {a.reference_tdb}")
    else:
        sys.exit(f"unknown command '{cmd}'. Try: tdbcombine help")


if __name__ == "__main__":
    main()
