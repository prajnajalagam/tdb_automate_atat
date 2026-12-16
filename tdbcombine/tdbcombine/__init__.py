"""tdbcombine: assemble a multicomponent CALPHAD database from assessed subsystems, map what is missing,
set up ESPEI to fill the gaps, and pick the next data point by active learning. Prototype, Dec 2026."""
__version__ = "0.1.0a5"


# pycalphad 0.12 reads NEVER_DISORDER (e.g. ordered sigma/mu models in SGTE files) but cannot write it back.
# Patch Database.to_file: write without the hint, then append the TYPE_DEFINITION lines that restore it.
def _patch_never_disorder():
    from pycalphad import Database
    if getattr(Database.to_file, "_tdbcombine", False):
        return
    orig = Database.to_file

    def to_file(self, fname, *args, **kwargs):
        saved, pairs = {}, []
        for name, ph in self.phases.items():
            if ph.model_hints.get("never_disorder"):
                saved[name] = dict(ph.model_hints)
                ph.model_hints.pop("never_disorder")
                o, d = saved[name].get("ordered_phase"), saved[name].get("disordered_phase")
                if o == name and d and d in self.phases:
                    pairs.append((o, d))
        try:
            orig(self, fname, *args, **kwargs)
        finally:
            for name, h in saved.items():
                self.phases[name].model_hints.clear()
                self.phases[name].model_hints.update(h)
        # permutation options of 4-sublattice ordered models (PHASE FCC_4SL:F / :B), also dropped by the writer
        sym = {n: ("F" if ph.model_hints.get("symmetry_FCC_4SL") else "B")
               for n, ph in self.phases.items()
               if ph.model_hints.get("symmetry_FCC_4SL") or ph.model_hints.get("symmetry_BCC_4SL")}
        if sym and isinstance(fname, str):
            import re as _re
            txt = open(fname).read()
            for n, c in sym.items():
                txt = _re.sub(rf"^(\s*(?:PHASE|CONSTITUENT)\s+){_re.escape(n)}(\s)", rf"\g<1>{n}:{c}\g<2>", txt, flags=_re.M)
            open(fname, "w").write(txt)
        if pairs and isinstance(fname, str):
            with open(fname, "a") as f:
                for i, (o, d) in enumerate(sorted(set(pairs))):
                    f.write(f"\n TYPE_DEFINITION {chr(ord('A') + i % 26)}{i // 26 or ''} GES A_P_D {o} NEVER_DIS {d} !\n")
    to_file._tdbcombine = True
    Database.to_file = to_file


_patch_never_disorder()
