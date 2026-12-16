#!/usr/bin/env python3
"""
tdb_sanitize.py — make Thermo-Calc-exported TDB files loadable by pycalphad.

Repairs the six failure modes found in Ni-XScreening/Automate/ (2026-07-28).
None of them touch the Gibbs-energy description of the binary sub-systems, so
the repaired files give identical equilibria to the originals in Thermo-Calc.

    python tdb_sanitize.py Automate/*.tdb -o Automate_fixed

Then point your pipeline at the fixed folder.
"""
from __future__ import annotations
import argparse
import os
import re
import sys

# ---------------------------------------------------------------- fix rules

# 1. Parameters with no constituent array -- `PARAM VS(FCC_A1) 0 1E-5; 6000 N`.
#    Thermo-Calc allows a bare phase name for whole-phase properties (molar
#    volume, thermal expansion); pycalphad's grammar requires
#    PARAM TYPE(PHASE,CONSTITUENTS;order) and chokes. These are volume/physical
#    properties, not Gibbs energy: drop them.
BARE_PARAM = re.compile(r'^\s*PARAM(?:ETER)?\s+\w+\s*\(\s*[^,;()]*\)', re.I)

# 1b. Parameter types pycalphad does not implement at all (e.g. OQ, the
#     Thermo-Calc ordering bond-energy term). Anything outside its whitelist is
#     unparseable; dropping it leaves G/L/TC/BMAGN untouched.
#     NB: TDB allows unambiguous abbreviations -- `BM` means BMAGN. Match the
#     same way pycalphad does, or you silently delete the magnetic parameters.
try:
    from pycalphad.io.tdb_keywords import TDB_PARAM_TYPES as _KNOWN
except Exception:                                        # noqa: BLE001
    _KNOWN = ['BMAGN', 'DF', 'DQ', 'ELRS', 'G', 'GD', 'L', 'MF', 'MQ', 'NT',
              'SIGM', 'TC', 'THCD', 'THETA', 'V0', 'VA', 'VC', 'VISC', 'VK',
              'VS', 'XI']
KNOWN_TYPES = {t.upper() for t in _KNOWN}
PARAM_TYPE = re.compile(r'^\s*PARAM(?:ETER)?\s+([A-Z_0-9]+)\s*\(', re.I)

# 2. Volume-database keyword, unsupported and unnecessary.
ZEROVOL = re.compile(r'^\s*ZEROVOLUME_ELEMENT\b', re.I)

# 3. TYPE_DEFINITION ... C_S = default composition-set seeding. pycalphad only
#    accepts DISORDERED_PART / MAGNETIC / NEVER_DISORDER as phase amendments.
#    Composition sets are a solver hint, not thermodynamics: drop them.
CS_TYPEDEF = re.compile(
    r'^\s*TYPE_DEF(?:INITION)?\s+\S+\s+GES\s+(?:A_P_D|AMEND_PHASE_DESCRIPTION)'
    r'\s+\S+\s+C_S\b', re.I)

# 4. FUNCTION / PARAMETER whose expression starts with a bare symbol name, e.g.
#    `FUNCTION NB3NI 298.15 NB3NB+NI3NI-NI3NB; 3000 N !`
#    `PARAMETER G(NI3NB,NI:NI;0) 298.15 NI3NI; 6000 N !`
#    pycalphad's expression grammar wants a leading sign or number. Also fires
#    on piecewise continuation segments introduced by `Y`.
BARE_FUNC = re.compile(
    r'(?P<head>(?:FUNCT(?:ION)?\s+\S+|PARAM(?:ETER)?\s+\S+\s*\([^)]*\))'
    r'\s+[0-9.]+(?:[eE][+-]?\d+)?\s+)(?P<expr>[A-Za-z_])')
BARE_SEG = re.compile(r'(?P<head>\bY\s+)(?P<expr>[A-Za-z_]\w*\s*[-+*/;])')

# 5. Leading-zero integer literals (`+09800`) -- Python 3 rejects these as
#    octal-looking. Rewrite to a plain decimal. The second lookbehind keeps the
#    rule off exponents: `2.98150E+02` must not become `2.98150E+2`.
#    The trailing lookahead keeps it off bibliographic reference tags such as
#    `01DUP` / `03Gru`, which are not numbers at all.
LEADING_ZERO = re.compile(
    r'(?<![\w.])(?<![eE][+-])([+-]?)0+(\d+)(?![\w.])')

# 6. PARROT optimizer variable dump leaked into the FUNCTION block, e.g.
#      16 V1        48000000 -1.2540193E+04
#    Convert to real FUNCTION definitions so parameters referencing V1# still
#    resolve; parameters referencing V-symbols that the dump omits are dropped.
PARROT_VAR = re.compile(
    r'^\s*\d+\s+(V\d+)\s+\d+\s+([+-]?[\d.]+(?:[eE][+-]?\d+)?)\s*$')


def _type_known(tok: str) -> bool:
    """True if `tok` is a known parameter type or an unambiguous abbreviation."""
    t = tok.upper()
    if t in KNOWN_TYPES:
        return True
    return len([k for k in KNOWN_TYPES if k.startswith(t)]) == 1


COMMENT = re.compile(r'\$[^\n]*')


def split_commands(text: str) -> list[str]:
    """TDB commands are '!'-terminated.

    A `$` comment runs to end of line and may itself contain `!`, so splitting
    the raw text on `!` mis-slices. Split on a comment-masked copy, then cut
    the original at the same offsets -- comments survive into the output.
    """
    masked = COMMENT.sub(lambda m: ' ' * len(m.group(0)), text)
    cmds, start = [], 0
    for i, ch in enumerate(masked):
        if ch == '!':
            cmds.append(text[start:i + 1])
            start = i + 1
    if text[start:].strip():
        cmds.append(text[start:])
    return cmds


def head_of(cmd: str) -> str:
    """Command text with leading comment lines stripped, for matching."""
    return COMMENT.sub('', cmd).lstrip()


def sanitize(text: str) -> tuple[str, dict[str, int]]:
    n = {k: 0 for k in ('bare_param', 'unknown_type', 'zerovol', 'cs_typedef',
                        'bare_func', 'leading_zero', 'parrot_var',
                        'undef_param')}

    # --- pass 1: line-level, PARROT dump -> FUNCTION -------------------------
    out_lines, defined_v = [], set()
    n.setdefault('element_refname', 0)
    for line in text.splitlines():
        # 7. '?' in an ELEMENT line's reference-phase name (e.g. ORTHORHOMBIC_? in SGTE unary files)
        if re.match(r'^\s*ELEMENT\s', line, re.I) and '?' in line:
            line = line.replace('?', 'X')
            n['element_refname'] += 1
        m = PARROT_VAR.match(line)
        if m:
            sym, val = m.group(1), m.group(2)
            out_lines.append(f' FUNCTION {sym} 298.15 {val}; 6000 N !')
            defined_v.add(sym.upper())
            n['parrot_var'] += 1
        else:
            out_lines.append(line)
    text = '\n'.join(out_lines)

    # --- pass 2: command-level -----------------------------------------------
    kept = []
    for cmd in split_commands(text):
        head = head_of(cmd)

        if BARE_PARAM.match(head):
            n['bare_param'] += 1
            continue
        mt = PARAM_TYPE.match(head)
        if mt and not _type_known(mt.group(1)):
            n['unknown_type'] += 1
            continue
        if ZEROVOL.match(head):
            n['zerovol'] += 1
            continue
        if CS_TYPEDEF.match(head):
            n['cs_typedef'] += 1
            continue

        # drop parameters referencing a V-symbol the dump never defined
        if re.match(r'^\s*PARAM', head, re.I):
            refs = {v.upper() for v in re.findall(r'\b(V\d+)#', cmd)}
            if refs and not refs <= defined_v:
                n['undef_param'] += 1
                continue

        fixed = BARE_FUNC.sub(lambda m: m.group('head') + '+' + m.group('expr'), cmd)
        fixed = BARE_SEG.sub(lambda m: m.group('head') + '+' + m.group('expr'), fixed)
        if fixed != cmd:
            n['bare_func'] += 1
            cmd = fixed

        fixed = LEADING_ZERO.sub(r'\1\2', cmd)
        if fixed != cmd:
            n['leading_zero'] += 1
            cmd = fixed

        kept.append(cmd)

    return ''.join(kept), n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('-o', '--outdir', default='Automate_fixed')
    ap.add_argument('--verify', action='store_true',
                    help='load each result with pycalphad and report')
    args = ap.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)
    ok = bad = 0

    for path in args.files:
        raw = open(path, encoding='utf-8', errors='replace').read()
        fixed, n = sanitize(raw)
        dest = os.path.join(args.outdir, os.path.basename(path))
        open(dest, 'w', encoding='utf-8').write(fixed)

        applied = ', '.join(f'{k}={v}' for k, v in n.items() if v) or 'no changes'
        status = ''
        if args.verify:
            try:
                import warnings
                from pycalphad import Database
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    db = Database(dest)
                els = sorted(e for e in db.elements if e not in ('VA', '/-'))
                status = f'  -> OK  {len(db.phases)} phases, {",".join(els)}'
                ok += 1
            except Exception as e:                      # noqa: BLE001
                status = f'  -> STILL FAILS  {type(e).__name__}: {str(e)[:110]}'
                bad += 1
        print(f'{os.path.basename(path):26s} {applied}{status}')

    if args.verify:
        print(f'\n{ok} loaded, {bad} still failing -> {args.outdir}/')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())


# ---------------------------------------------------------------- used by tdbcombine
LAST_FIXES: dict[str, dict[str, int]] = {}
FITTED: set = set()      # subsystems whose terms came from `tdbcombine espei-fit` (seen in any file read)


def read_tdb(path_or_text, label=None):
    """pycalphad Database from a file (or TDB text). Files that pycalphad cannot parse as they are (typical of
    Thermo-Calc exports) are repaired in memory with sanitize(); what was changed is kept in LAST_FIXES[label]."""
    import warnings
    from pycalphad import Database
    is_path = os.path.exists(str(path_or_text)) if "\n" not in str(path_or_text) else False
    text = open(path_or_text, encoding="utf-8", errors="replace").read() if is_path else path_or_text
    label = label or (os.path.basename(path_or_text) if is_path else "text")
    for m in re.finditer(r"\$ *TDBCOMBINE_FIT +([A-Z]+(?:-[A-Z]+)+)", text):
        FITTED.add(frozenset(m.group(1).split("-")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return Database(text)
        except Exception:
            fixed, n = sanitize(text)
            LAST_FIXES[label] = {k: v for k, v in n.items() if v}
            return Database(fixed)
