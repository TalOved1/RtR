"""QuixBugs (Python) as benchmark rows.

Clones QuixBugs at a fixed commit (or uses --src). For each program with JSON test cases, the prompt is the 'def'
line with the program's specification as a docstring; the buggy and correct programs give buggy_solution and
canonical_solution. The hidden tests run every JSON case, the visible tests the first two. A program is kept when the
correct version passes and the buggy one fails (27 programs).
  python scripts/prepare_quixbugs.py --out data/quixbugs.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rtr.execution import FENCE_CLOSE, FENCE_OPEN, passes  # noqa: E402

REPO, COMMIT = 'https://github.com/jkoppel/QuixBugs.git', '4257f44b0ff1181dedaedee6a447e133219fcebf'
CHECK = '''
def check(candidate):
    import types
    for args, expected in CASES:
        out = candidate(*args)
        if isinstance(out, types.GeneratorType):
            out = list(out)
        if isinstance(expected, float) or isinstance(out, float):
            assert abs(out - expected) <= 1e-2 * max(1.0, abs(expected)), (args, out, expected)
        else:
            assert out == expected, (args, out, expected)
'''


def split(src):
    """(lines before the def, def line, code after the def line, specification docstring or '')."""
    m = re.search(r'\n\s*"""(.*?)"""\s*$', src, re.S)
    spec = m.group(1).strip() if m else ''
    code = src[:m.start()] if m else src
    lines = code.rstrip('\n').splitlines(keepends=True)
    d = next(i for i, l in enumerate(lines) if l.startswith('def '))
    return ''.join(lines[:d]), lines[d], ''.join(lines[d + 1:]).rstrip('\n') + '\n', spec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='data/quixbugs.json'); ap.add_argument('--src', help='an existing QuixBugs checkout')
    a = ap.parse_args()
    src = a.src
    if not src:
        src = os.path.join(tempfile.mkdtemp(), 'QuixBugs')
        subprocess.run(['git', 'clone', '-q', REPO, src], check=True)
        subprocess.run(['git', '-C', src, 'checkout', '-q', COMMIT], check=True)
    rows, skipped = [], []
    for f in sorted(os.listdir(f'{src}/json_testcases')):
        name = f[:-5]
        try:
            bsrc = open(f'{src}/python_programs/{name}.py').read(); csrc = open(f'{src}/correct_python_programs/{name}.py').read()
        except FileNotFoundError:
            skipped.append(name); continue
        cases = [json.loads(l) for l in open(f'{src}/json_testcases/{f}') if l.strip()]
        bi, bdef, bbody, spec = split(bsrc); ci, cdef, cbody, _ = split(csrc)
        if bdef.strip() != cdef.strip():
            skipped.append(name); continue
        entry = bdef.split('(')[0][4:].strip()
        doc = '    """\n' + ''.join('    ' + l + '\n' if l.strip() else '\n' for l in spec.splitlines()) + '    """\n'
        row = {'task_id': f'QuixBugs/{name}', 'bug_type': 'quixbugs', 'prompt': bdef + doc, 'buggy_solution': bbody,
               'canonical_solution': cbody, 'import': bi + ci, 'test_setup': '', 'entry_point': entry,
               'test': f'CASES = {json.dumps(cases)}\n' + CHECK + f'\ncheck({entry})\n',
               'example_test': f'CASES = {json.dumps(cases[:2])}\n' + CHECK + f'\ncheck({entry})\n'}
        if passes(FENCE_OPEN + row['prompt'] + cbody + FENCE_CLOSE, row) and not passes(FENCE_OPEN + row['prompt'] + bbody + FENCE_CLOSE, row):
            rows.append(row)
        else:
            skipped.append(name)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(rows, f, indent=1)
    print(f'{len(rows)} QuixBugs programs written to {a.out} ({len(skipped)} skipped)')


if __name__ == '__main__':
    main()
