"""Merge two names for the same physical phase whose models differ only in sublattice order
(e.g. Liu's SIGMA_SGTE (8:18:4) and SGTE's SIGMA (8:4:18))."""
from __future__ import annotations

import os

import warnings

warnings.filterwarnings("ignore")
from pycalphad import Database  # noqa: E402

from .splice import mark_functions, normalize


def permutation(src_sites, dst_sites):
    """Index map p with dst[i] = src[p[i]]; None if the site lists are not a permutation or are ambiguous."""
    src, dst = list(map(float, src_sites)), list(map(float, dst_sites))
    if sorted(src) != sorted(dst) or len(set(src)) != len(src):
        return None
    return [src.index(d) for d in dst]


def rename_phase(path, old, new, dst_sites):
    """Rewrite one TDB file so that phase `old` becomes `new` with sublattices reordered to `dst_sites`.
    Returns the permutation used, or None if `old` is not in the file."""
    db = Database(path)
    if old not in db.phases:
        return None
    ph = db.phases[old]
    p = permutation(ph.sublattices, dst_sites)
    if p is None:
        raise ValueError(f"{old} sites {ph.sublattices} are not an unambiguous reordering of {dst_sites}")
    cons = [[s.name for s in ph.constituents[i]] for i in p]
    hints = dict(ph.model_hints)
    params = [q for q in db._parameters.all() if q["phase_name"] == old and not q.get("_generated_by_symmetry_option")]
    del db.phases[old]
    db._parameters.remove(doc_ids=[q.doc_id for q in params])
    db.add_phase(new, hints, [ph.sublattices[i] for i in p])
    db.add_phase_constituents(new, cons)
    for q in params:
        arr = [[s.name for s in q["constituent_array"][i]] for i in p]
        db.add_parameter(q["parameter_type"], new, arr, q["parameter_order"], q["parameter"],
                         ref=q.get("reference"), diffusing_species=q.get("diffusing_species"), force_insert=True)
    normalize(db)
    db.to_file(path, if_exists="overwrite")
    text = mark_functions(open(path).read(), list(db.symbols))
    open(path, "w").write(text)
    return p


# SGTE-collection convention (Hallstedt 2025): a binary with an ordered phase also defines a copy of the disordered
# phase under another name (A2_BCC next to BCC_A2, A1_FCC next to FCC_A1) as the disordered part of the ordered model
# (B2_BCC, FCC_4SL, BCC_4SL). Combined with files that use the standard names, one bcc or fcc solution would become
# two separate phases. Map them onto the standard names.
DUPLICATE_OF = {"A2_BCC": "BCC_A2", "A1_FCC": "FCC_A1", "A3_HCP": "HCP_A3"}
STANDARD_ORDERED = {"B2_BCC": "BCC_B2"}


def normalize_names(path, report=None):
    """Rewrite one source part in place: drop the duplicate disordered phase, point its ordered partner at the
    standard disordered phase, and rename B2_BCC to BCC_B2. Returns the list of changes."""
    from pycalphad import Database
    from .splice import mark_functions, normalize
    db = Database(path)
    changes = []
    for dup, std in DUPLICATE_OF.items():
        if dup not in db.phases:
            continue
        if std not in db.phases:
            # only the duplicate is defined: simply rename it
            _rename_in_db(db, dup, std)
            changes.append(f"{dup} -> {std}")
            continue
        if tuple(db.phases[dup].sublattices) != tuple(db.phases[std].sublattices):
            continue
        ordered = db.phases[dup].model_hints.get("ordered_phase")
        # the standard phase takes over the role of disordered part (keep its own parameters; the duplicate's are
        # the same by construction; add any it lacks)
        have = {(p["parameter_type"], p["parameter_order"], tuple(tuple(sorted(s.name for s in c)) for c in p["constituent_array"]))
                for p in db._parameters.search(lambda d: d["phase_name"] == std)}
        for p in db._parameters.search(lambda d: d["phase_name"] == dup):
            k = (p["parameter_type"], p["parameter_order"], tuple(tuple(sorted(s.name for s in c)) for c in p["constituent_array"]))
            if k not in have:
                db._parameters.update({"phase_name": std}, doc_ids=[p.doc_id])
            else:
                db._parameters.remove(doc_ids=[p.doc_id])
        cons = [frozenset(set(a) | set(b)) for a, b in zip(db.phases[std].constituents, db.phases[dup].constituents)]
        db.phases[std].constituents = tuple(cons)
        del db.phases[dup]
        if ordered and ordered in db.phases:
            db.phases[std].model_hints.update(ordered_phase=ordered, disordered_phase=std)
            db.phases[ordered].model_hints.update(ordered_phase=ordered, disordered_phase=std)
        changes.append(f"{dup} merged into {std}" + (f" (disordered part of {ordered})" if ordered else ""))
    for old, new in STANDARD_ORDERED.items():
        if old in db.phases and new not in db.phases:
            _rename_in_db(db, old, new)
            changes.append(f"{old} -> {new}")
    if changes:
        normalize(db)
        db.to_file(path, if_exists="overwrite")
        txt = mark_functions(open(path).read(), list(db.symbols)); open(path, "w").write(txt)
        if report is not None:
            report.extend(f"{os.path.basename(path)}: {c}" for c in changes)
    return changes


def _rename_in_db(db, old, new):
    ph = db.phases.pop(old)
    ph.name = new
    db.phases[new] = ph
    for p in db._parameters.search(lambda d: d["phase_name"] == old):
        db._parameters.update({"phase_name": new}, doc_ids=[p.doc_id])
    for other in db.phases.values():
        for k in ("ordered_phase", "disordered_phase"):
            if other.model_hints.get(k) == old:
                other.model_hints[k] = new
