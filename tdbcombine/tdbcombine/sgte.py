"""Use the SGTE collection of binary datasets (Hallstedt, Calphad 89 (2025) 102833, open access, CC BY 4.0).

The collection holds 2773 datasets for 1238 binary systems. All but a few are written for the SGTE unary data
version 5.0 (Dinsdale 1991), so binaries picked from it are consistent with each other. The enriched unary file
(unary50_bengt.tdb, supplementary file mmc4) should be listed FIRST in `sources:` so every element uses it.

Get the files: https://doi.org/10.1016/j.calphad.2025.102833 -> Supplementary data:
  mmc3.zip  (datasets/datasets/*.tdb, the binaries)      mmc4.zip  (unary50_bengt.tdb)

File names are  <System>-<YY><Aut>[-flags].tdb , e.g. CrNi-06Hal.tdb, NiC-06Hal.tdb, WC-22He-3g.tdb:
  -3g   written for the 3rd-generation unaries (NOT compatible with SGTE 5.0): skipped by default
  -LB   the version in the Landolt-Boernstein volumes;  -orig / -old / -incomplete: earlier or partial versions
"""
from __future__ import annotations

import os
import re
import shutil
import zipfile

EXCLUDE = ("3g", "old", "orig", "incomplete")
NAME = re.compile(r"^(?P<sys>[A-Z][a-z]?[A-Z][a-z]?)-(?P<yy>\d\d)(?P<aut>[A-Za-z]+)(?P<rest>(?:-[\w]+)*)\.tdb$")


def _elements(sysname):
    return tuple(e.upper() for e in re.findall(r"[A-Z][a-z]?", sysname))


def _year(yy):
    y = int(yy)
    return 1900 + y if y >= 50 else 2000 + y


def _files(collection):
    """(name, opener) for every .tdb in a folder or a zip (mmc3.zip, possibly nested)."""
    if os.path.isdir(collection):
        for root, _, fs in os.walk(collection):
            for f in fs:
                if f.endswith(".tdb"):
                    yield f, os.path.join(root, f)
    else:
        z = zipfile.ZipFile(collection)
        for n in z.namelist():
            if n.endswith(".tdb"):
                yield os.path.basename(n), (z, n)


def index(collection):
    """{frozenset(A, B): [dict(file, year, author, flags, src)]}, newest first."""
    out = {}
    for f, src in _files(collection):
        m = NAME.match(f)
        if not m:
            continue
        els = _elements(m.group("sys"))
        if len(els) != 2:
            continue
        flags = [x for x in m.group("rest").split("-") if x]
        out.setdefault(frozenset(els), []).append(dict(file=f, year=_year(m.group("yy")), author=m.group("aut"),
                                                       flags=flags, src=src))
    for v in out.values():
        v.sort(key=lambda d: (-d["year"], d["file"]))
    return out


def pick(elements, collection, outdir, prefer=None, exclude=EXCLUDE, unary=None):
    """Copy one dataset per binary of `elements` into outdir. Default choice: the newest dataset without an
    excluded flag; `prefer` = {"CR-NI": "CrNi-06Hal.tdb"} overrides. Returns (chosen files in order, report lines)."""
    import itertools
    els = sorted(e.upper() for e in elements)
    idx = index(collection)
    prefer = {frozenset(k.upper().split("-")): v for k, v in (prefer or {}).items()}
    os.makedirs(outdir, exist_ok=True)
    chosen, L = [], ["| Binary | Chosen | Other datasets in the collection |", "|---|---|---|"]
    missing = []
    for a, b in itertools.combinations(els, 2):
        key = frozenset((a, b))
        cands = idx.get(key, [])
        ok = [c for c in cands if not set(c["flags"]) & set(exclude)]
        sel = None
        if key in prefer:
            sel = next((c for c in cands if c["file"] == prefer[key]), None)
        sel = sel or (ok[0] if ok else None)
        if sel is None:
            missing.append(f"{a}-{b}")
            L.append(f"| {a}-{b} | (not in the collection) | {', '.join(c['file'] for c in cands) or '-'} |")
            continue
        dst = os.path.join(outdir, sel["file"])
        _copy(sel["src"], dst)
        chosen.append(dst)
        others = [c["file"] for c in cands if c is not sel]
        L.append(f"| {a}-{b} | {sel['file']} | {', '.join(others) or '-'} |")
    if unary:
        u = _extract_unary(unary, outdir)
        chosen.insert(0, u)
    head = ["# Binaries picked from the SGTE collection",
            "", "Hallstedt, B. The SGTE collection of binary datasets. Calphad 89 (2025) 102833, "
            "https://doi.org/10.1016/j.calphad.2025.102833 (open access, CC BY 4.0). Cite it, and the original "
            "assessment of each dataset (its reference is inside the file).", "",
            "Rule used: newest dataset, skipping " + ", ".join(f"-{x}" for x in exclude) +
            " versions. Change a choice with `prefer:` in the config or `--prefer CR-NI=CrNi-06Hal.tdb`.", ""]
    if missing:
        head += [f"Not in the collection: {', '.join(missing)}", ""]
    open(os.path.join(outdir, "SGTE_PICKS.md"), "w").write("\n".join(head + L) + "\n")
    return chosen, head + L


def _copy(src, dst):
    if isinstance(src, tuple):
        z, n = src
        with z.open(n) as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.copy(src, dst)


def _extract_unary(unary, outdir):
    """unary50_bengt.tdb from mmc4.zip (or the .tdb itself)."""
    dst = os.path.join(outdir, "unary50_bengt.tdb")
    if unary.endswith(".zip"):
        z = zipfile.ZipFile(unary)
        tdbs = [n for n in z.namelist() if n.endswith(".tdb")]
        hits = [n for n in tdbs if "unary" in os.path.basename(n).lower()]
        if len(tdbs) != 1 and not hits:
            raise SystemExit(f"--unary {unary}: this zip holds {len(tdbs)} .tdb files and none is a unary file. "
                             "Use mmc4.zip (it contains unary50_bengt.tdb); mmc3.zip is the binaries (--collection).")
        _copy((z, (hits or tdbs)[0]), dst)
    else:
        shutil.copy(unary, dst)
    from .sanitize import read_tdb
    from .coverage import param_system
    db = read_tdb(dst)
    if any(len(param_system(q)) >= 2 for q in db._parameters.all()) or len(db.elements) < 20:
        os.remove(dst)
        raise SystemExit(f"--unary {unary}: that file is not the SGTE unary file (it holds binary terms or few "
                         "elements). Use mmc4.zip.")
    return dst
