# Example: GRX-810 (NASA ODS superalloy, Smith et al., Nature 617, 513 (2023))

Three configs, all compared with the paper's Thermo-Calc TCNI8 phase fractions (Fig. 1a, digitized in `fig1a_digitized.csv`):

| Config | Sources | Needs |
|---|---|---|
| `grx810_sgte_only.yaml` | SGTE binary collection only | `mmc3.zip` + `mmc4.zip` (open access) — **start here** |
| `grx810_sgte.yaml` | SGTE unary file + 7 published assessments (ternaries) + 8 SGTE binaries | the above + the 7 files in `SOURCES.md` |
| `grx810.yaml` | 7 published assessments only (8 binaries missing) | the 7 files in `SOURCES.md` |

Run everything **from this folder** (paths in a config are relative to the config file):

```bash
cd tdbcombine_starter_kit/examples/grx810
tdbcombine sgte-pick --collection PATH/TO/mmc3.zip --unary PATH/TO/mmc4.zip --elements NI CO CR W AL NB RE TI C -o sources/sgte
tdbcombine run grx810_sgte_only.yaml
```

`--collection` is **mmc3.zip** (the 2773 binaries); `--unary` is **mmc4.zip** (`unary50_bengt.tdb`). Results go to `run_sgte_only/`.

The published assessments are journal supplementary files, so they are not included; `SOURCES.md` lists where to download them. Put them in `sources/` under the names used in the configs.
