"""Single-line mutation bugs from the HumanEval+ and MBPP+ reference solutions.

Downloads the EvalPlus releases (HumanEval+ v0.1.10, MBPP+ v0.2.0). Visible tests run the base inputs and hidden
tests the base inputs plus up to 200 extra inputs, each checked against the reference solution. For each problem whose
reference is one function, code lines are visited in a fixed random order and the first mutation that parses and fails
both the visible and the hidden tests is kept: an arithmetic or comparison operator or and/or swapped, an integer
constant changed by one, or a 'not' removed (270 bugs).
  python scripts/prepare_mutations.py --out data/mutations.json
"""
import argparse
import ast
import gzip
import json
import os
import random
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rtr.execution import FENCE_CLOSE, FENCE_OPEN, passes  # noqa: E402

RELEASES = [('humaneval+', 'https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz'),
            ('mbpp+', 'https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz')]
HARNESS = '''
import copy, math
def _eq(a, b, atol):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=max(atol, 1e-9)) or (math.isnan(float(a)) and math.isnan(float(b)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(_eq(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k], atol) for k in a)
    return a == b
_ns = {}
exec(_REF, _ns)
_ref = _ns[_ENTRY]
def check(candidate):
    for inp in _INPUTS:
        exp = _ref(*copy.deepcopy(inp))
        got = candidate(*copy.deepcopy(inp))
        assert _eq(got, exp, _ATOL), ('mismatch on', str(inp)[:200])
check(%s)
'''
SWAPS = [('arith', r'(?<![=<>!+\-*/])\+(?![=+])', '-'), ('arith', r'(?<![=<>!+\-*/])-(?![=\->])', '+'), ('arith', r'(?<![*/])\*(?![*=])', '//'),
         ('compare', r'<(?![=<])', '<='), ('compare', r'<=', '<'), ('compare', r'>(?![=>])', '>='), ('compare', r'>=', '>'),
         ('compare', r'==', '!='), ('compare', r'!=', '=='), ('bool', r'\band\b', 'or'), ('bool', r'\bor\b', 'and')]


def make_test(ref, entry, inputs, atol):
    return (f'inf = float("inf"); nan = float("nan")\n_REF = {ref!r}\n_ENTRY = {entry!r}\n_ATOL = {float(atol or 0)!r}\n'
            f'_INPUTS = {inputs!r}\n' + HARNESS % entry)


def problems(plus_cap=200):
    for ds, url in RELEASES:
        with urllib.request.urlopen(url) as resp:
            for line in gzip.decompress(resp.read()).decode().splitlines():
                r = json.loads(line)
                ref = r['prompt'] + r['canonical_solution'] if ds == 'humaneval+' else r['canonical_solution']
                plus = r['plus_input'] if isinstance(r['plus_input'], list) else []
                if len(plus) > plus_cap:
                    plus = random.Random(0).sample(plus, plus_cap)
                yield {'id': r['task_id'], 'ds': ds, 'question': r['prompt'], 'entry': r['entry_point'], 'ref': ref,
                       'visible': make_test(ref, r['entry_point'], r['base_input'], r['atol']),
                       'full': make_test(ref, r['entry_point'], r['base_input'] + plus, r['atol'])}


def mutants(line, rng):
    code, _, comment = line.partition('#')
    out = []
    for kind, pat, rep in SWAPS:
        for m in re.finditer(pat, code):
            out.append((kind, code[:m.start()] + rep + code[m.end():]))
    for m in re.finditer(r'(?<![\w.])(\d+)(?![\w.])', code):
        v = int(m.group(1)); out.append(('constant', code[:m.start()] + str(v + rng.choice([1, -1]) if v > 0 else 1) + code[m.end():]))
    for m in re.finditer(r'\bnot\s+', code):
        out.append(('negation', code[:m.start()] + code[m.end():]))
    rng.shuffle(out)
    return [(k, c + ('#' + comment if comment else '')) for k, c in out if c != code]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='data/mutations.json')
    a = ap.parse_args()
    rows = []
    for p in problems():
        ref = p['ref']
        try:
            tree = ast.parse(ref)
        except SyntaxError:
            continue
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(defs) != 1 or defs[0].name != p['entry']:
            continue
        lines = ref.splitlines(keepends=True); d = defs[0].lineno - 1
        imports, body = ''.join(lines[:d]), lines[d + 1:]
        if p['ds'] == 'humaneval+':
            prompt = p['question']; canon = ref[len(prompt):] if ref.startswith(prompt) else ''.join(body)
            body = canon.splitlines(keepends=True); imports = ''
        else:
            text = p['question'].strip().strip('"').strip()
            prompt = lines[d] + '    """\n' + ''.join('    ' + l + '\n' for l in text.splitlines()) + '    """\n'; canon = ''.join(body)
        base = {'import': imports, 'test_setup': '', 'entry_point': p['entry'], 'test': p['full'], 'example_test': p['visible']}
        rng = random.Random(p['id'])
        order = [i for i, l in enumerate(body) if l.strip() and not l.strip().startswith(('#', '"""', "'''"))]; rng.shuffle(order)
        found = None
        for i in order:
            for kind, new in mutants(body[i], rng):
                buggy = ''.join(body[:i]) + new + ''.join(body[i + 1:])
                try:
                    ast.parse(imports + prompt + buggy)
                except SyntaxError:
                    continue
                row = dict(base, buggy_solution=buggy, canonical_solution=canon, prompt=prompt)
                prog = FENCE_OPEN + prompt + buggy + FENCE_CLOSE
                if not passes(prog, row, visible=True) and not passes(prog, row):
                    found = (kind, row); break
            if found:
                break
        if found and passes(FENCE_OPEN + prompt + canon + FENCE_CLOSE, found[1]):
            rows.append(dict(found[1], task_id=f"Mut/{p['id']}", bug_type=found[0]))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(rows, f)
    print(f'{len(rows)} mutation bugs written to {a.out}')


if __name__ == '__main__':
    main()
