"""Evaluate RtR and its baselines on a repair benchmark.

Diffusion model (edits use the self-play filler when given; rewrites use the model without it):
  python scripts/evaluate.py --model Dream-org/Dream-Coder-v0-Instruct-7B --filler <filler dir> --benchmark humanevalfix
Autoregressive model (FIM edits by the base model, rewrites by the instruct model):
  python scripts/evaluate.py --fim-model Qwen/Qwen2.5-Coder-7B --chat-model Qwen/Qwen2.5-Coder-7B-Instruct \
      --fim-format qwen --benchmark humanevalfix

Writes one record per bug (--out, JSON) and prints repair rate (hidden tests), mean sequential steps and seconds for:
edits only, rewriting with tests, RtR (edits, then one rewrite) and RtR with up to --rewrites rewrites.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rtr import combine, evaluate, load_benchmark  # noqa: E402


def summary(recs, edits, rewrites):
    n = len(recs)
    rows = [('Edits only', edits, 0), ('Rewrite with tests', 0, rewrites), ('RtR (one rewrite)', edits, 1)]
    if rewrites > 1:
        rows.append((f'RtR ({rewrites} rewrites)', edits, rewrites))
    print(f'\n{n} bugs, {edits} edits, {rewrites} rewrites')
    print(f'{"method":24s} {"repaired":>9s} {"steps":>8s} {"seconds":>8s}')
    for name, e, r in rows:
        res = [combine(x, e, r) for x in recs]
        print(f'{name:24s} {100 * sum(a for a, _, _ in res) / n:8.1f}% {sum(s for _, s, _ in res) / n:8.1f} {sum(t for _, _, t in res) / n:8.2f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--benchmark', default='humanevalfix', help="'humanevalfix' or a JSON file of rows")
    ap.add_argument('--out', default='results.json')
    ap.add_argument('--edits', type=int, default=5, help='lines tried by the edit arm (k)')
    ap.add_argument('--rewrites', type=int, default=5, help='rewrites tried by the rewrite arm')
    ap.add_argument('--feedback', action='store_true', help='add the visible-test error message to the rewrite prompt')
    ap.add_argument('--limit', type=int, default=0, help='first N bugs only')
    ap.add_argument('--part', default='0/1', help='k/n: every n-th bug starting at k (to split a run over GPUs)')
    g = ap.add_argument_group('diffusion model')
    g.add_argument('--model', help='Hugging Face id or path of a LLaDA, Dream or DiffuCoder model')
    g.add_argument('--kind', choices=['llada', 'dream', 'diffucoder'], help='model family (inferred for known ids)')
    g.add_argument('--filler', default='', help='self-play filler LoRA (scripts/train_filler.py), used for edits')
    g.add_argument('--base-adapter', default='', help='LoRA merged into the backbone before anything else')
    g.add_argument('--slack', type=int, default=12, help='spare masks per edited line')
    g = ap.add_argument_group('autoregressive model')
    g.add_argument('--fim-model', help='base model with fill-in-the-middle, for localization and edits')
    g.add_argument('--chat-model', help='instruct model for rewrites (default: the FIM model)')
    g.add_argument('--fim-format', default='qwen', choices=['qwen', 'deepseek', 'starcoder'])
    g.add_argument('--prompt-lookup', type=int, default=0, help='prompt-lookup decoding draft tokens (0: off)')
    a = ap.parse_args()

    if bool(a.model) == bool(a.fim_model):
        ap.error('give either --model (diffusion) or --fim-model (autoregressive)')
    if a.model:
        from rtr.dlm import DLM
        model = DLM(a.model, kind=a.kind, base_adapter=a.base_adapter, filler=a.filler, slack=a.slack)
    else:
        from rtr.ar import ARModel
        model = ARModel(a.fim_model, a.chat_model, a.fim_format, prompt_lookup=a.prompt_lookup)

    rows = load_benchmark(a.benchmark)[: a.limit or None]
    k, n = map(int, a.part.split('/')); rows = rows[k::n]
    recs, t0 = [], time.time()
    for i, row in enumerate(rows):
        recs.append(evaluate(model, row, a.edits, a.rewrites, a.feedback))
        if i % 20 == 0 or i == len(rows) - 1:
            done = sum(combine(r, a.edits, 1)[0] for r in recs)
            print(f'{i + 1}/{len(rows)} bugs, RtR repaired {done} ({time.time() - t0:.0f}s)', flush=True)
    with open(a.out, 'w') as f:
        json.dump(recs, f)
    summary(recs, a.edits, a.rewrites)
    print(f'\nrecords written to {a.out}')


if __name__ == '__main__':
    main()
