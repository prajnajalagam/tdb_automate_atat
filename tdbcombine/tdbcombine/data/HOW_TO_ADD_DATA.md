# How to add your data

Put one JSON file per figure or table in `datasets/`. The file name can be anything ending in `.json`.

Check the files before fitting:

```bash
espei --check-datasets datasets
```

## The most common kind: phase boundaries (tie-lines)

Use this for an isothermal section or isopleth from a paper, or EPMA compositions of coexisting phases. Each region lists the phases that coexist and the composition of each phase.

```json
{
  "components": ["AL", "CR", "NI", "VA"],
  "phases": ["FCC_A1", "B2"],
  "conditions": {"P": 101325, "T": [1273.15, 1273.15]},
  "output": "ZPF",
  "values": [
    [["FCC_A1", ["AL", "CR"], [0.12, 0.20]], ["B2", ["AL", "CR"], [0.30, 0.08]]],
    [["FCC_A1", ["AL", "CR"], [0.15, 0.10]], ["B2", ["AL", "CR"], [0.33, 0.04]]]
  ],
  "reference": "Author, Journal vol, page (year), Fig. 3",
  "comment": "EPMA, 1000 C, 1000 h anneal"
}
```

How to fill it in:

- `T` needs one temperature (in K) per region, so the list is as long as `values`.
- **Compositions are mole fractions.** Give all elements except one; the last element is by difference.
  - Convert wt.% first.
  - The order of the elements must match the list just before the numbers (`["AL", "CR"]` above).
- **Only one phase's composition known?** If you know which phases coexist but have the composition of only one of them, write `null` for the unknown one. ESPEI still uses the boundary.

  ```json
  [["FCC_A1", ["AL", "CR"], [0.12, 0.20]], ["B2", ["AL", "CR"], [null, null]]]
  ```

- **Phase names** must be the names in `input.tdb` (see `phase_models.json`).
  - When a phase also has an ordered form, use the **ordered** name for both forms. ESPEI describes both with one model.
  - Example: γ and γ′ are both `L12_FCC`, and β and α-Cr are both `B2`. A γ + γ′ tie-line is written `L12_FCC` + `L12_FCC`.
  - A phase with no ordered form keeps its own name (e.g. `LIQUID`, `SIGMA`).

## Other kinds of data

ESPEI also takes the following. See the ESPEI documentation, "Making ESPEI datasets", for their formats.

- Enthalpies of formation or mixing, from DFT or calorimetry (`"output": "HM_MIX"` or `"HM_FORM"`).
- Activities and chemical potentials (`"output": "ACR_AL"`).
- Heat capacities and entropies.

DFT formation energies (for example from the Materials Project, or your own calculations) go in as `HM_FORM`. They need the sublattice configuration of the structure.

## Tips

- **Keep the `reference` field filled.** It is how the fit stays traceable.
- **Weight trustworthy data more.** Use the `data_weights` option in `espei-in.yaml`, or `"weight": 2.0` in a file.
- **Start with the quick fit.** Run `tdbcombine espei-fit .` and check the result. Only then run the full MCMC, which is slow but gives uncertainties.
- **When the fit doesn't improve,** the free terms are too few or the data are inconsistent.
  - Re-run setup with `--with-T` (adds a temperature term) or `--orders 0 1 2`.
  - Or remove one dataset at a time to find the inconsistent one.
