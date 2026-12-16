# Source databases used for the GRX-810 example

Put these files in `examples/grx810/sources/` under the names below. Order = priority (first wins a subsystem).
Most are supplementary files of published assessments and are not redistributed with this prototype.

| File name | System | Origin |
|---|---|---|
| AlCoCrNi_Liu2016.tdb | Al-Co-Cr-Ni | Liu et al. 2016 Al-Co-Cr-Ni assessment (journal supplementary TDB) |
| CoCrW.tdb | Co-Cr-W | journal supplementary TDB (mmc7) |
| MoNiW.tdb | Mo-Ni-W | journal supplementary TDB/EXP files |
| CrMoNiRe.tdb | Cr-Mo-Ni-Re | journal supplementary TDB (mmc1) |
| CoCrTi.tdb | Co-Cr-Ti | published assessment TDB |
| CoCrC.tdb | Co-Cr-C | published assessment TDB (2014) |
| COST507.tdb | light-alloy database (Al, C, Cr, Nb, Ni, Ti, W ...) | COST 507 (Ansara, Dinsdale, Rand, 1998); the copy distributed with pycalphad's test suite |

The 17-component example also uses Co-Mo-Ni and Fe-Ni-V assessments (CoMoNi.tdb, FeNiV.tdb).
