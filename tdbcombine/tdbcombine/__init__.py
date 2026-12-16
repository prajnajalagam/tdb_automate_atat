"""tdbcombine: assemble a multicomponent CALPHAD database from assessed subsystems, map what is missing,
set up ESPEI to fill the gaps, and pick the next data point by active learning. Prototype, Dec 2026."""
__version__ = "0.1.0a6"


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
            _restore_never_disorder(fname, sorted(set(pairs)))
    to_file._tdbcombine = True
    Database.to_file = to_file


def _restore_never_disorder(fname, pairs):
    """Turn the pair's DISORDERED_PART type definition into NEVER_DISORDER, in place.

    The writer gives each ordered/disordered pair one type character, put on both PHASE lines, with a
    DISORDERED_PART definition. NEVER_DISORDER carries the same pair link plus the never-disorder flag, so
    swapping the keyword on that same line restores the model with a character the phases already use.
    (Before 0.1.0a6 a new TYPE_DEFINITION was appended at the end of the file with characters A, B, ... that no
    phase used. pycalphad still applied it by phase name, but warned "not used by any phase", and the
    character could repeat one already in the file.)
    """
    import re as _re
    txt = open(fname).read()
    for o, d in pairs:
        pat = _re.compile(rf"^(\s*TYPE_DEFINITION\s+\S+\s+GES\s+AMEND_PHASE_DESCRIPTION\s+{_re.escape(o)}\s+)"
                          rf"DISORDERED_PART(\s+{_re.escape(d)}\s*!)", _re.M)
        txt, n = pat.subn(r"\g<1>NEVER_DISORDER\g<2>", txt, count=1)
        if n == 0:
            # no DISORDERED_PART line for this pair (not expected): add one with a character the file does not use
            used = set(_re.findall(r"^\s*TYPE_DEFINITION\s+(\S+)", txt, _re.M))
            char = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if c not in used)
            txt = _re.sub(rf"^(\s*PHASE\s+(?:{_re.escape(o)}|{_re.escape(d)})(?::\S+)?\s+%\S*)",
                          rf"\g<1>{char}", txt, flags=_re.M)
            line = f"TYPE_DEFINITION {char} GES AMEND_PHASE_DESCRIPTION {o} NEVER_DISORDER {d} !\n"
            txt = _re.sub(r"^(\s*PHASE\s)", lambda m: line + m.group(1), txt, count=1, flags=_re.M)
    open(fname, "w").write(txt)


_patch_never_disorder()
