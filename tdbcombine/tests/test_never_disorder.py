"""NEVER_DISORDER survives a write/read round trip, on the PHASE lines' own type character, with no warning."""
import re
import warnings

import numpy as np
from pycalphad import Database, calculate

import tdbcombine  # noqa: F401  (installs the to_file patch)

TDB = """
ELEMENT VA VACUUM 0 0 0 !
ELEMENT CO BLANK 0 0 0 !
ELEMENT RE BLANK 0 0 0 !
TYPE_DEFINITION % SEQ * !
TYPE_DEFINITION A GES AMEND_PHASE_DESCRIPTION DIS_SIG MAGNETIC -3.0 0.28 !
TYPE_DEFINITION F GES AMEND_PHASE_DESCRIPTION SIGMA_D8B DISORDERED_PART DIS_SIG !
PHASE DIS_SIG %AF 1 1.0 !
CONSTITUENT DIS_SIG :CO,RE: !
PHASE SIGMA_D8B %F 5 2 4 8 8 8 !
CONSTITUENT SIGMA_D8B :CO,RE:CO,RE:CO,RE:CO,RE:CO,RE: !
PARAMETER G(DIS_SIG,CO;0) 1 6010.18+0.5*T; 6000 N !
PARAMETER G(DIS_SIG,RE;0) 1 9315.75-1.205*T; 6000 N !
PARAMETER TC(DIS_SIG,CO;0) 1 1426.61; 6000 N !
PARAMETER BMAGN(DIS_SIG,CO;0) 1 1.62; 6000 N !
PARAMETER G(SIGMA_D8B,CO:RE:*:*:*;0) 1 -44235.0; 6000 N !
PARAMETER G(SIGMA_D8B,RE:CO:*:*:*;0) 1 41040.99; 6000 N !
TYPE_DEFINITION Z GES A_P_D SIGMA_D8B NEVER_DIS DIS_SIG !
"""


def _load(path):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        db = Database(path)
    return db, [str(x.message) for x in w if "type definition" in str(x.message).lower()]


def _gm(db):
    r = calculate(db, ["CO", "RE", "VA"], "SIGMA_D8B", T=[1023, 1273], P=101325, N=1, pdens=50)
    return r.GM.values


def test_never_disorder_round_trip(tmp_path):
    src = tmp_path / "src.tdb"
    src.write_text(TDB)
    db, _ = _load(str(src))
    assert db.phases["SIGMA_D8B"].model_hints.get("never_disorder")

    out = tmp_path / "out.tdb"
    db.to_file(str(out), if_exists="overwrite")
    txt = out.read_text()
    db2, warns = _load(str(out))

    assert warns == [], warns                                   # no "not used by any phase"
    for p in ("SIGMA_D8B", "DIS_SIG"):
        assert db2.phases[p].model_hints == db.phases[p].model_hints
    # the NEVER_DISORDER line uses a character that both PHASE lines carry, and no character is defined twice
    m = re.search(r"TYPE_DEFINITION\s+(\S+)\s+GES\s+AMEND_PHASE_DESCRIPTION\s+SIGMA_D8B\s+NEVER_DISORDER\s+DIS_SIG", txt)
    assert m, txt
    for p in ("SIGMA_D8B", "DIS_SIG"):
        assert re.search(rf"^PHASE {p} %\S*{re.escape(m.group(1))}", txt, re.M)
    chars = re.findall(r"^\s*TYPE_DEFINITION\s+(\S+)", txt, re.M)
    assert len(chars) == len(set(chars)), chars
    np.testing.assert_allclose(_gm(db2), _gm(db), atol=1e-6)
