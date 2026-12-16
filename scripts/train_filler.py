"""Train the self-play filler: a LoRA adapter that fills a span of |line| + U[0, slack] masks with the model's own line
followed by end tokens, so a span with spare masks can hold a fix of any length up to its size.

Every re-sampled line of scripts/make_selfplay.py is an example; self-play bug lines are weighted --bug-weight times.
Programs whose AceCode index is divisible by 20 are held out.
  python scripts/train_filler.py --model Dream-org/Dream-Coder-v0-Instruct-7B --data 'selfplay*.jsonl' --out filler/
"""
import argparse
import glob
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main():
    from peft import LoraConfig, get_peft_model
    from rtr.dlm import DLM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--kind', choices=['llada', 'dream', 'diffucoder'])
    ap.add_argument('--base-adapter', default='', help='LoRA merged into the backbone (as in evaluate.py)')
    ap.add_argument('--data', required=True, help='JSONL file(s) from make_selfplay.py (a glob pattern)')
    ap.add_argument('--out', required=True, help='output adapter directory')
    ap.add_argument('--epochs', type=float, default=2); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--rank', type=int, default=64); ap.add_argument('--micro', type=int, default=4)
    ap.add_argument('--accum', type=int, default=8); ap.add_argument('--slack', type=int, default=12)
    ap.add_argument('--canvas', type=int, default=256); ap.add_argument('--bug-weight', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    m = DLM(a.model, kind=a.kind, base_adapter=a.base_adapter, train=True)

    ex = []
    for path in sorted(glob.glob(a.data)):
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            if r['idx'] % 20 == 0:  # held out
                continue
            P, t = m.prompt(r['question']), r['text']
            for ln in r['lines']:
                item = (P, m.enc(t[:ln['s0']]), m.enc(ln['orig']), m.enc(t[ln['s1']:]))
                ex += [item] * (a.bug_weight if ln['bug'] else 1)
    if not ex:
        sys.exit(f'no training lines in {a.data}')

    model = get_peft_model(m.model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, target_modules=m.targets, bias='none'))
    model.print_trainable_parameters(); model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    n_micro = int(a.epochs * len(ex) / a.micro); steps = n_micro // a.accum
    print(f'{len(ex)} examples, {steps} optimizer steps', flush=True)
    order, t0, running = [], time.time(), 0.0
    for step in range(n_micro):
        while len(order) < a.micro:
            order += rng.sample(range(len(ex)), len(ex))
        idx, order = order[:a.micro], order[a.micro:]
        xs, ys = [], []
        for i in idx:
            P, before, line, after = ex[i]; K = len(line) + rng.randint(0, a.slack)
            ids = P + before + [m.MASK] * K + after
            ids += [m.EOS] * max(0, len(P) + a.canvas - len(ids)); s = len(P) + len(before)
            y = torch.full((len(ids),), -100, dtype=torch.long)
            y[s:s + K] = torch.tensor(line + [m.EOS] * (K - len(line)))  # the line, then end tokens in the spare slots
            xs.append(torch.tensor(ids)); ys.append(y)
        L = max(len(x) for x in xs)
        x = torch.stack([F.pad(v, (0, L - len(v)), value=m.EOS) for v in xs]).to(m.device)
        y = torch.stack([F.pad(v, (0, L - len(v)), value=-100) for v in ys]).to(m.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = m.logits(x, model)
            loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), y.view(-1), ignore_index=-100)
        (loss / a.accum).backward(); running += float(loss)
        if (step + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            st = (step + 1) // a.accum
            if st % 20 == 0 or st == steps:
                print(f'step {st}/{steps} loss {running / (20 * a.accum):.4f} ({time.time() - t0:.0f}s)', flush=True)
                running = 0.0
    model.save_pretrained(a.out)
    print(f'saved the filler to {a.out}')


if __name__ == '__main__':
    main()
