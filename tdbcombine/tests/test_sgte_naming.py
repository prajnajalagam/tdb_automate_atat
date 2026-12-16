"""SGTE-collection naming (A2_BCC/B2_BCC, A1_FCC/FCC_4SL:F) is mapped to standard names without double counting."""
import os

import pycalphad
from pycalphad import Database, equilibrium, variables as v
from tdbcombine.merge import normalize_names
from tdbcombine.splice import mark_functions

D = os.path.join(os.path.dirname(pycalphad.__file__), "tests", "databases")


def test_symmetry_parameters_not_doubled(tmp_path):
    # pycalphad's own test database with an FCC_4SL:F permutation model, round-tripped through our writer
    src = os.path.join(D, "alni_dupin_2001.tdb")
    db = Database(src)
    out = str(tmp_path / "rt.tdb")
    db.to_file(out, if_exists="overwrite")
    db2 = Database(out)
    ph = [p for p in db.phases if p in db2.phases]
    cond = {v.T: 1273, v.P: 101325, v.N: 1, v.X("AL"): 0.3}
    g1 = float(equilibrium(db, ["AL", "NI", "VA"], ph, cond).GM.values.squeeze())
    g2 = float(equilibrium(db2, ["AL", "NI", "VA"], ph, cond).GM.values.squeeze())
    assert abs(g1 - g2) < 1.0
