# tdbcombine (prototype, Dec 2026)

Assemble a multicomponent CALPHAD database from published assessments of its subsystems, show exactly what is
missing, and keep a record of where every parameter came from. Built on pycalphad 0.12.

Status: working prototype for **database assembly and checking**. Gap filling (ESPEI) and active learning are designed
(see Roadmap) but not implemented yet.

## What it does

```
python3 -m tdbcombine.combine --base NI CO CR --solutes AL W RE NB TI C --pairs NB-C TI-C W-C \
    --tdb Liu2016.tdb CoCrW.tdb MoNiW.tdb CrMoNiRe.tdb CoCrTi.tdb CoCrC.tdb COST507.tdb -o GRX810.tdb
```

1. **Coverage map.** For every unary, binary, ternary ... subsystem of the requested elements, which files hold
   parameters for it, and which subsystems no file covers.
2. **One source per subsystem.** Each subsystem is taken from the first file (in `--tdb` order) that covers it, so no
   parameter is ever counted twice. **Dilute mode** (`--solutes`): only subsystems with at most one solute are used,
   plus solute pairs named in `--pairs` (e.g. carbide formers with C); solute-solute terms stay zero (Muggianu).
3. **Harmonization.** The first definition of a phase wins. A later source with the same sublattice sites but other
   model settings is aligned to it; one with different sites is dropped for that phase. Ordered phases get the same
   interstitial sublattice as their disordered partner (pycalphad requires it). Phases that look like the same
   physical phase under two names (e.g. SIGMA and SIGMA_SGTE) are flagged.
4. **Splice with checks** (`splice.py`): parameters compared numerically (not as text), unaries kept once, conflicts,
   parameters defined twice in one file (pycalphad would add them), parameters for undefined phases, clashing
   FUNCTION names (later sources get a renamed copy), source tag on every parameter.
5. **Report** (`<out>.report.md`): coverage, choices, harmonization, splice findings, pure-element check.

It also works around two pycalphad 0.12 writer bugs: function references written without `#`/`+`, and open-ended
temperature ranges written as raw `PIECEWISE(...)`; both make pycalphad unable to read its own output.

## Test case: GRX-810 vs the published Thermo-Calc prediction

GRX-810 (Smith et al., *Nature* 617, 513 (2023)), nominal wt%: Ni bal., Co 33, Cr 29, W 3.0, Re 1.5, Nb 0.75, Al 0.3,
Ti 0.25, C 0.05. Combined from 7 open sources (9 components, 45 phases, 13 s). Phase fractions vs temperature
(`examples/grx810/compute_grx810.py`, several starting grids per point, lowest Gibbs energy kept) compared with
Fig. 1a of the paper (Thermo-Calc 2020b, TCNI8), digitized from the figure (`paper/fig1a_digitized.csv`):

![GRX-810](examples/grx810/grx810_vs_TCNI8.png)

| | Combined open databases | Thermo-Calc TCNI8 (paper) | Experiment (paper) |
|---|---|---|---|
| Phases, 810-1340 °C | FCC + MC carbide | FCC + MC carbide | FCC + Ti/Nb-rich MC carbides (after HIP) |
| MC carbide, 1093 °C | 0.0049 (TiC) | 0.0039 ((Nb,Ti)C) | present |
| MC carbide, 1185 °C | 0.0047 | 0.0032 | |
| sigma, 750 °C | none (driving force -0.9 kJ/mol) | 0.064, gone at ~808 °C | |
| mu, 750 °C | none | 0.0017, gone at ~798 °C | |
| Solidus / liquidus | ~1388 °C / >1460 °C | ~1339 °C / ~1412 °C | |

Why they differ, from the coverage report: no open source here describes **C-Nb, Co-Nb, Cr-Nb, Nb-Ni**, so the carbide
is TiC only and Nb stays in the matrix; no source puts **Re in the liquid**, so Re keeps FCC alive far above the
liquidus (the long FCC tail); sigma and mu in TCNI8 involve W, Nb and Co-Cr descriptions that differ from or are
absent in these sources.

## Scaling: 17 components

Ni-Co-Cr + Al, W, Re, Nb, Ti, C, Mo, Ta, Fe, Mn, Si, V, Zr, Hf from 9 sources: combine 13 s (1,137 parameters);
one equilibrium at 1093 °C with the 18 relevant phases: 3 s (FCC + (Ti,Hf)C). With all 64 phases the solver did not
converge; at this size, select phases and use several starting grids. 28 binaries involving a base element or C are
not covered by these sources (listed in the report).

## Layout

```
tdbcombine/coverage.py   which subsystems each file covers
tdbcombine/extract.py    one subsystem's parameters (plus the phases/functions they need) from one file
tdbcombine/splice.py     splice with the checks above
tdbcombine/combine.py    the CLI that ties it together
examples/grx810/         composition, digitized paper data, sweep script, results CSV, figure, report
examples/scale17/        17-component report
tests/                   end-to-end tests (skip if the source TDBs are absent; see examples/grx810/SOURCES.md)
```

## Roadmap

1. **Gap filling.** For each missing subsystem: DFT/MLIP energies (ATAT sqs2tdb, or PhaseForge) and experimental data
   as ESPEI datasets (ORCHID provides ESPEI-ready binary datasets and an MCP server), fitted with ESPEI with the
   assembled database held fixed.
2. **Active learning.** Use the ESPEI posterior of the new terms to pick the next calculation or measurement that most
   reduces the uncertainty of a target (e.g. a solvus, a carbide fraction).
3. **Validation layer.** Binary-only vs ternary sensitivity (gamma/gamma-prime tests showed errors of 0.2-1.0 in phase
   fraction without ternary terms), checks against experimental phase fractions.

Related work: pycalphad, ESPEI, ORCHID (Arróyave, Saal, Shin), PhaseForge / PhaseForge+, XTDB (an XML database format
for merging assessments). None of these assembles assessed subsystems into a checked multicomponent database.

Contact: Prajna Jalagam (Brown University / NASA Ames).

## Non-dilute systems and confidence maps (added 16 Dec 2026)

- **Non-dilute use.** Leave out `solutes` (and `pairs`) in the config, and every subsystem the sources provide is used. Example: `examples/nialcr/nialcr_nondilute.yaml` (Ni-20Al-10Cr from the Ni-Al-Cr binaries only). Run with `python3 -m tdbcombine.run examples/nialcr/nialcr_nondilute.yaml` (about 20 s).
- **Confidence (rough, by design).** For each equilibrium we compare two numbers:
  - the *decision margin*: how far (J/mol) the nearest competing phase is from forming;
  - the *gap σ*: how much energy the missing subsystems could plausibly add, σ² = Σ (L_bin·x_i·x_j)² over missing binaries + Σ (L_ter·x_i·x_j·x_k)² over missing ternaries, at the phase compositions. Defaults: L_bin = 20 kJ/mol, L_ter = 100 kJ/mol.
  - Class: high if margin ≥ 4σ, medium 2–4σ, low < 2σ. These are screening flags, not error bars.
- `run.py` writes the classes at `check_temperatures_C` and a phase-model completeness table to `summary.md`. An optional `section:` block draws an isothermal section with confidence markers (● high, faded ● medium, × low).
- `python3 -m tdbcombine.section DB.tdb --elements A B C --T 1273 --step 0.1 [--reference FULL.tdb]` draws a section; with a reference database it also reports how often each class agrees.
- **Check (Ni-Al-Cr, 1273 K, step 0.1):** binaries-only splice vs Liu's full assessment. Low-confidence points: 28, of which 17 disagree. Medium: 6, of which 3 disagree. High: 2, of which 1 disagrees. Most of the section is flagged low, which is right: the missing Al-Cr-Ni ternary moves the γ/γ′/β boundaries.
- **Known limits.** σ ignores missing *phase descriptions* (see the completeness table) and errors in the ordering energy. `CHECK_ORDERING = True` in `confidence.py` adds a slower in-phase ordering check.
