"""Write a literature/database search prompt for the subsystems a combine report lists as missing.

    python3 -m tdbcombine.search_prompt GRX810.report.md --elements NI CO CR AL W RE NB TI C -o search_prompt.md

The prompt is meant for an agent with web search (or for a person). It lists each missing subsystem, the trusted
sources to search in order (data/trusted_sources.yaml), what to record, and what not to do (no scraping of sites
that forbid it, no downloading of paywalled files)."""
from __future__ import annotations

import argparse
import os
import re

import yaml

HERE = os.path.dirname(__file__)


def missing_from_report(report_path):
    t = open(report_path).read()
    m = re.search(r"## Missing: no source holds these \(\d+\)\n\n(.*)\n", t)
    if not m or m.group(1).strip() == "none":
        return []
    return [s.strip() for s in m.group(1).split(",") if s.strip() and not s.strip().startswith("+")]


def build_prompt(elements, missing, purpose="", sources_yaml=None, max_order=3):
    src = yaml.safe_load(open(sources_yaml or os.path.join(HERE, "data", "trusted_sources.yaml")))
    want = [m for m in missing if m.count("-") + 1 <= max_order]
    binaries = [m for m in want if m.count("-") == 1]
    ternaries = [m for m in want if m.count("-") == 2]
    L = [f"# Find CALPHAD assessments and data for the {'-'.join(elements)} system", ""]
    if purpose:
        L += [f"Purpose: {purpose}", ""]
    L += ["We are assembling a multicomponent CALPHAD database from published assessments. The subsystems below are "
          "not covered by any database we have. For each, find the most reliable published thermodynamic assessment "
          "that provides a TDB file (or full parameter tables), and the key experimental data.", "",
          f"## Missing binaries ({len(binaries)}) - highest priority", "", ", ".join(binaries) or "none", "",
          f"## Missing ternaries ({len(ternaries)}) - only those relevant to the purpose", "",
          ", ".join(ternaries) or "none", "", "## Where to search, in this order", ""]
    for i, s in enumerate(src["tdb_sources"], 1):
        L.append(f"{i}. **{s['name']}** ({s['url']}): {s['what']}. Access: {s['access']}.")
    L += ["", "For experimental data (phase boundaries, invariants, enthalpies, activities):", ""]
    for s in src["experimental_data"]:
        L.append(f"- **{s['name']}** ({s['url']}): {s['what']}. Access: {s['access']}.")
    L += ["", "If no assessment exists, say so and name the computed data that could fill the gap:", ""]
    for s in src["computed_data"]:
        L.append(f"- **{s['name']}**: {s['what']}.")
    L += ["", "## Rules", ""] + [f"- {r}" for r in src["rules"]]
    L += ["- Do not scrape or bulk-download from sites whose terms forbid it; give the link and let the user download.",
          "- Do not invent DOIs or parameter values. If a source cannot be opened, say so.",
          "", "## Report one row per subsystem", "",
          "| Subsystem | Best assessment (authors, year, journal, DOI) | TDB available where | Unary convention | "
          "Phases and models (names, sublattices) | Key experimental data | Confidence and why |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {m} | | | | | | |" for m in binaries + ternaries]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report", help="a tdbcombine report (<out>.report.md)")
    ap.add_argument("--elements", nargs="+", required=True)
    ap.add_argument("--purpose", default="")
    ap.add_argument("--sources", help="alternative trusted_sources.yaml")
    ap.add_argument("-o", "--out", default="search_prompt.md")
    a = ap.parse_args(argv)
    text = build_prompt([e.upper() for e in a.elements], missing_from_report(a.report), a.purpose, a.sources)
    open(a.out, "w").write(text)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
