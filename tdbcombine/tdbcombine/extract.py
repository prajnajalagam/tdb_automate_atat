"""Write the part of a database that belongs to one subsystem: its own parameters only, plus the phases and
functions they need. Splicing such extracts means every parameter comes from exactly one chosen source."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", message=".*type definition character.*")
from pycalphad import Database  # noqa: E402

from .coverage import param_system, IGNORE
from .splice import mark_functions, normalize


def extract(db, system, keep_elements, path, include_subsystems=False):
    """Parameters whose chemical system == `system` (or, with include_subsystems, any part of it);
    phases restricted to `keep_elements` (+VA)."""
    system = frozenset(e.upper() for e in system)
    keep = {e.upper() for e in keep_elements} | {"VA", "/-", "*"}
    out = Database()
    out.elements = {e for e in db.elements if e in keep}
    out.species = {s for s in db.species if s.name in keep}
    out.symbols = dict(db.symbols)
    # parameters that pycalphad generated from a permutation option (FCC_4SL:F) are re-generated when the file is
    # read again; copying them would count them twice
    params = [p for p in db._parameters.all() if not p.get("_generated_by_symmetry_option")
              and (param_system(p) <= system if include_subsystems else param_system(p) == system
                   or (len(system) == 1 and not param_system(p)))]   # pure-vacancy terms, e.g. G(BCC_A2,VA:VA)
    for name in sorted({p["phase_name"] for p in params}):
        ph = db.phases.get(name)
        if ph is None:          # orphan parameter: reported by the splice step, skipped here
            continue
        cons = [[s.name for s in sub if s.name in keep] for sub in ph.constituents]
        if not all(cons):
            continue
        out.add_phase(name, dict(ph.model_hints), ph.sublattices)
        out.add_phase_constituents(name, cons)
    for p in params:
        if p["phase_name"] in out.phases:
            out.add_parameter(p["parameter_type"], p["phase_name"],
                              [[s.name for s in sub] for sub in p["constituent_array"]], p["parameter_order"],
                              p["parameter"], ref=p.get("reference"), diffusing_species=p.get("diffusing_species"),
                              force_insert=True)
    # the partner of an order/disorder pair must exist too
    for name in list(out.phases):
        for hint in ("disordered_phase", "ordered_phase"):
            other = out.phases[name].model_hints.get(hint)
            if other and other not in out.phases and other in db.phases:
                ph = db.phases[other]
                out.add_phase(other, dict(ph.model_hints), ph.sublattices)
                out.add_phase_constituents(other, [[s.name for s in sub if s.name in keep] for sub in ph.constituents])
    normalize(out)
    out.to_file(path, if_exists="overwrite")
    text = mark_functions(open(path).read(), list(out.symbols))
    open(path, "w").write(text)
    return path


def split(path, outdir, order=2, elements=None):
    """Write one file per subsystem of the given order (default: binaries), each with its unaries.
    Useful to test the combiner: split a full assessment, recombine the pieces, compare with the original."""
    import itertools, os
    from .sanitize import read_tdb
    db = read_tdb(path)
    els = sorted(elements or [e for e in db.elements if e not in ("VA", "/-")])
    os.makedirs(outdir, exist_ok=True)
    out = []
    for sub in itertools.combinations(els, order):
        f = os.path.join(outdir, "-".join(sub) + ".tdb")
        out.append(extract(db, sub, sub, f, include_subsystems=True))
    return out
