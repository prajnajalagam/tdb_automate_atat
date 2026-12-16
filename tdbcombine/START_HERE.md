# tdbcombine: build a multicomponent CALPHAD database from the pieces you have

**In one sentence:** you give it the `.tdb` files you have (binaries, ternaries, assessments from papers). It combines them into one database for your alloy and tells you three things:

- which subsystems are missing;
- how far each calculated result can be trusted;
- what to search for to fill the gaps.

It is a prototype (version 0.1.0a5). The results are a starting point for an assessment, not a replacement for one.

---

## 1. Install (once, about 2 minutes)

You need Python 3.9 or newer.

**On your own computer (Mac/Linux terminal, or Windows with Anaconda Prompt):**

```bash
unzip tdbcombine_starter_kit.zip
cd tdbcombine_starter_kit
python3 -m venv venv && source venv/bin/activate      # optional but recommended (Windows: venv\Scripts\activate)
pip install .                                          # add  ".[espei]"  instead of  .  if you want the data-fitting step
```

This installs the `tdbcombine` command together with pycalphad, numpy, matplotlib and pyyaml.

**On Google Colab (nothing to install locally):**

1. Open `tdbcombine_colab.ipynb` in Colab (File → Upload notebook).
2. Upload `tdbcombine_starter_kit.zip` with the folder icon on the left.
3. Run the cells from the top. In Colab, commands start with `!`, e.g. `!tdbcombine demo`.

Colab files disappear when the session ends; the last cell downloads your results.

## 2. Try the demo (about 10 seconds)

```bash
tdbcombine demo
```

What the demo does:

1. Takes the Al-Cr-Ni assessment that ships with pycalphad.
2. Cuts it into its three binaries only.
3. Rebuilds Ni-Al-Cr from those binaries.
4. Compares the result with the full assessment.

Open `tdbcombine_demo/demo_out/summary.md`, then `section.png`. The low-confidence points (×) are the ones where the missing Al-Cr-Ni ternary matters.

## 3. Use it for your own system (4 steps)

1. **Collect your databases.** Put your `.tdb` files in a folder, e.g. `my_alloy/databases/`. Files exported from Thermo-Calc are fine.
   - **For binaries, start with the open SGTE collection** (Hallstedt, *Calphad* 89 (2025) 102833, https://doi.org/10.1016/j.calphad.2025.102833). It has 2773 datasets for 1238 binary systems, all on the same SGTE unary 5.0 basis.
   - Download the supplementary files `mmc3.zip` (datasets) and `mmc4.zip` (unary file), then:

     ```bash
     tdbcombine sgte-pick --collection mmc3.zip --unary mmc4.zip --elements NI AL CR -o my_alloy/databases/sgte
     ```

   - This copies the newest suitable dataset for every binary, lists the alternatives in `SGTE_PICKS.md`, and prints the lines to paste under `sources:`. Put your own ternary or higher-order assessments *before* them.
2. **Make a config file:**

   ```bash
   tdbcombine new my_alloy/my_alloy.yaml
   ```

3. **Edit the lines marked `EDIT`** in that file:
   - your elements;
   - your `.tdb` files, most trusted first;
   - the composition, in wt.% or mole fractions;
   - the temperatures.

   Every option is explained in comments.
4. **Run it:**

   ```bash
   tdbcombine run my_alloy/my_alloy.yaml
   ```

## 4. What you get (in the `results/` folder)

| File | What it is |
|---|---|
| `summary.md` | **Read this first.** Missing subsystems, confidence at your check temperatures, which phases are described for which elements, and any warnings. |
| `<name>.tdb` | The combined database. Load it in pycalphad (or Thermo-Calc) like any other. |
| `<name>.report.md` | Which file each subsystem came from, conflicts between files, and what was renamed or dropped. |
| `phase_fractions.csv` / `.png` | Phase fractions vs temperature for your composition. |
| `section.png` | (If you asked for one) isothermal section with confidence markers. |
| `search_prompt.md` | A ready-made prompt listing the missing subsystems and the trusted places to look for them. Paste it into an AI assistant or use it as a checklist. Then add the files you find to `sources:` and run again. |

## 5. How to read the confidence flags

For every calculated point, two numbers are compared:

- **margin:** how close the nearest competing phase is to forming (kJ/mol);
- **gap:** how much energy the *missing* subsystems could plausibly change things (kJ/mol).

| Flag | Meaning | What to do |
|---|---|---|
| **high** (● solid) | The result would survive the missing data. | Use it. |
| **medium** (● faded) | It could go either way at the edges. | Use with care; check against experiments. |
| **low** (×) | You are extrapolating. | Find the subsystem named under "Largest gaps". |

The flags are deliberately rough, for screening. They are not error bars.

## 6. Refine with your own data (experiments, literature, DFT)

Use this when `summary.md` says a subsystem is missing and you have data for it: a published isothermal section, EPMA tie-lines, or formation energies. The data fixes the missing terms. Everything already assessed stays as it is.

One-time install of the optional fitting package (ESPEI):

```bash
pip install -e ".[espei]"
```

Then, for each missing subsystem (example: Al-Cr-Ni):

```bash
# 1. Free the missing terms and create a folder for your data
tdbcombine espei-setup results/MySystem.tdb --system AL CR NI -o fit_AlCrNi

# 2. Put your data in fit_AlCrNi/datasets/ (one JSON file per figure or table).
#    fit_AlCrNi/HOW_TO_ADD_DATA.md shows the format with an example; then check the files:
espei --check-datasets fit_AlCrNi/datasets

# 3. Fit (a few minutes)
tdbcombine espei-fit fit_AlCrNi

# 4. Put the fitted terms back into your full database
tdbcombine espei-merge fit_AlCrNi results/MySystem.tdb -o results/MySystem_refined.tdb
```

Then list `results/MySystem_refined.tdb` first under `sources:` and run again.

- Fitted terms are counted as only *partly* known in the confidence flags. They are constrained only by the data you gave.
- For a full uncertainty analysis, run ESPEI's MCMC with the ready-made input file: `cd fit_AlCrNi && espei --input espei-in.yaml`. It takes hours and gives a distribution of values. Note that in this version its fit does not reach ordered phases (L12, B2); `espei-fit` does.

## 7. Other commands

```bash
tdbcombine help                          # list of commands
tdbcombine fix old/*.tdb -o fixed/       # only repair Thermo-Calc TDBs so pycalphad reads them
tdbcombine coverage --elements NI AL CR --tdb a.tdb b.tdb    # only: which subsystems do my files cover?
tdbcombine split full.tdb pieces/        # cut a database into binaries (to test the method yourself)
```

## 8. Common problems

- **"phases are not in the combined database and were skipped".** A phase name in `phases:` is spelled differently in your files (e.g. `FCC_L12` vs `L12_FCC`). The warning lists the names that are available.
- **"solver failed at every starting grid".** Usually a phase whose description is incomplete for some element. Try listing only the phases you care about under `phases:`.
- **Two files use different names for the same phase** (e.g. `SIGMA` and `SIGMA_SGTE`). Add `merges: [SIGMA_SGTE=SIGMA]`. `summary.md` suggests these when it spots them.
- **"the source files use different pure-element (unary) descriptions".** Every run compares the pure-element phase stabilities of all your files. `summary.md` lists the differences and the subsystems they affect.
  - **Best fix:** take those subsystems from files on the same basis, e.g. all SGTE unary 5.0. Avoid `-3g` files unless all your files are 3rd generation.
  - **Otherwise:**

    ```bash
    tdbcombine unary-correct results/X.tdb --source the_other_file.tdb --pair CR NI -o results/X_fixed.tdb
    ```

    This adjusts the binary's interaction terms so its phase diagram, computed with the kept unaries, matches the original. It takes a few seconds. In a test (3rd-generation Cr-Ni combined with SGTE files), the average error in the phase-boundary compositions dropped from 0.21 to 0.03 mole fraction.

## 9. Where good databases come from

`tdbcombine/data/trusted_sources.yaml` lists the sources we trust and the rules for using them, for example:

- the TDBDB index;
- NIST;
- journal supplementary files;
- the SGTE unary data.

Please respect each source's licence. Do not redistribute TDB files you got from journal supplements; share the reference instead.

---
Contact: Prajna Jalagam (Brown University / NASA Ames), prajna_jalagam@brown.edu
