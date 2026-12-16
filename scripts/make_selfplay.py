"""Self-play data for the filler: bugs a diffusion model makes in its own correct programs.

1. The model answers AceCode-87K problems (greedy); answers that pass the problem's unit tests are its own programs.
2. In each program up to --lines code lines are masked one at a time (the line's tokens plus U[0, slack] spare masks)
   and re-sampled at --temperature. A re-sample that breaks the unit tests is a self-play bug.

The output is a JSONL file with one program per line; scripts/train_filler.py trains on it. Split long runs with
--part k/n and pass all parts to the trainer.
  python scripts/make_selfplay.py --model Dream-org/Dream-Coder-v0-Instruct-7B --out selfplay.jsonl
"""
import argparse
import ast
import json
import os
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402

from rtr.execution import KEEP, extract_code  # noqa: E402


def acecode_problems(n, fits=lambda q: True, seed=0):
    """The first n shuffled AceCode-87K problems with unit tests, a passing reference answer and a prompt that fits,
    as (index, question, test code)."""
    from datasets import load_dataset
    ace = load_dataset('TIGER-Lab/AceCode-87K', split='train')
    order = list(range(len(ace))); random.Random(seed).shuffle(order)
    out = []
    for i in order:
        row = ace[i]
        q, tests = (row['question'] or '').strip(), row['test_cases'] or []
        if not 40 <= len(q) <= 1500 or not tests:
            continue
        if not any((x.get('pass_rate') or 0) >= 0.999 for x in row['inferences'] or []):
            continue
        test_fn = 'def test_acecode():\n' + '\n'.join('    ' + line for t in tests for line in t.splitlines())
        if len(test_fn) <= 2800 and fits(q):
            out.append((i, q, test_fn))
            if len(out) == n:
                break
    return out


def passes_acecode(text, test_fn, timeout=10):
    try:
        tree = ast.parse(extract_code(text))
    except SyntaxError:
        return False
    prog = ast.unparse(ast.Module(body=[n for n in tree.body if isinstance(n, KEEP)], type_ignores=[]))
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(prog + '\n\n' + test_fn + '\n\ntest_acecode()\n')
    try:
        return subprocess.run([sys.executable, f.name], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              cwd=tempfile.gettempdir()).returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(f.name)


def code_lines(text):
    """(start, end) character spans of the lines a bug may sit on, inside the first ```python block."""
    i = text.find('```python\n')
    if i < 0:
        return []
    j = text.find('```', i + 10); j = len(text) if j < 0 else j
    out, pos = [], i + 10
    for line in text[i + 10:j].splitlines(keepends=True):
        st = line.strip()
        if st and not st.startswith(('def ', 'import ', 'from ', '@', 'class ', '#')):
            out.append((pos, pos + len(line)))
        pos += len(line)
    return out


def main():
    from rtr.dlm import DLM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--kind', choices=['llada', 'dream', 'diffucoder'])
    ap.add_argument('--base-adapter', default='', help='LoRA merged into the backbone (as in evaluate.py)')
    ap.add_argument('--out', required=True); ap.add_argument('--part', default='0/1')
    ap.add_argument('--problems', type=int, default=10000, help='AceCode problems to answer')
    ap.add_argument('--max-prompt', type=int, default=250, help='skip problems whose prompt is longer (tokens)')
    ap.add_argument('--lines', type=int, default=3, help='re-sampled lines per program')
    ap.add_argument('--slack', type=int, default=12); ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--gen', type=int, default=512, help='answer length when the model writes its programs')
    ap.add_argument('--canvas', type=int, default=256, help='answer length when a line is re-sampled')
    a = ap.parse_args()
    m = DLM(a.model, kind=a.kind, base_adapter=a.base_adapter, gen=a.gen)
    k, n = map(int, a.part.split('/'))
    probs = acecode_problems(a.problems, lambda q: len(m.prompt(q)) <= a.max_prompt)[k::n]
    t0, n_prog, n_bug, n_try = time.time(), 0, 0, 0
    with open(a.out, 'w') as f:
        for c, (idx, question, tests) in enumerate(probs):
            P = m.prompt(question)
            m.gen = a.gen
            text, _ = m.generate(P)
            if not passes_acecode(text, tests):
                continue
            m.gen = a.canvas
            rng = random.Random(idx); spans = code_lines(text); rng.shuffle(spans)
            rec = {'idx': idx, 'question': question, 'text': text, 'lines': []}
            for j, (s0, s1) in enumerate(spans[:a.lines]):
                before, orig, after = text[:s0], text[s0:s1], text[s1:]
                K = len(m.enc(orig)) + rng.randint(0, a.slack)
                x, s = m.canvas(P, before, K, after)
                g = torch.Generator(device=m.device).manual_seed(idx * 7919 + j)
                m.fill(x, allow_eos=True, temperature=a.temperature, generator=g)
                fill = m.dec(x[0, s:s + K].tolist())
                bug = fill.strip() != orig.strip() and not passes_acecode(before + fill + after, tests)
                rec['lines'].append({'s0': s0, 's1': s1, 'orig': orig, 'fill': fill, 'bug': bug})
                n_bug += bug; n_try += 1
            f.write(json.dumps(rec) + '\n'); n_prog += 1
            if c % 100 == 0:
                print(f'{c + 1}/{len(probs)} problems: {n_prog} own programs, {n_bug} bugs in {n_try} re-sampled lines '
                      f'({time.time() - t0:.0f}s)', flush=True)
    print(f'wrote {n_prog} programs ({n_bug} self-play bugs in {n_try} re-sampled lines) to {a.out}')


if __name__ == '__main__':
    main()
