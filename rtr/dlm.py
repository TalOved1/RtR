"""Masked diffusion language models (LLaDA, Dream, DiffuCoder) as RtR repair models.

A ``DLM`` gives the three repair operators RtR needs:
  localize(row)        lines of the buggy function, most suspicious first (each line masked in turn and scored by the
                       mean log-probability of its tokens; all lines in one batched forward);
  edit(row, line)      remask the line with ``|line| + slack`` masks and refill them in parallel; positions filled with
                       the end token are dropped, so the fix may be shorter than the span;
  rewrite(row, k)      write the whole function again from the problem and the buggy function.
Edits use the self-play filler adapter when one is given; rewrites always use the model without it.
"""
import contextlib
import math

import torch
import torch.nn.functional as F

from .execution import FENCE_CLOSE, FENCE_OPEN, error_message

CODE_SUFFIX = '\n\nWrite a complete Python solution. Put your code in a ```python code block.'
FIX = '\n\nThe function above has a bug. Fix it.'
LLADA_CODE = 'GSAI-ML/LLaDA-8B-Instruct'  # model code for LLaDA checkpoints that ship weights only
LORA_TARGETS = {'llada': r'.*\.blocks\.\d+\.(q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)',
                'dream': r'.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'}
LORA_TARGETS['diffucoder'] = LORA_TARGETS['dream']
KINDS = {'GSAI-ML/LLaDA-8B-Instruct': 'llada', 'sengi/dUltra-coding': 'llada',
         'Dream-org/Dream-Coder-v0-Instruct-7B': 'dream', 'apple/DiffuCoder-7B-Instruct': 'diffucoder'}


def _load_llada(model_id):
    from transformers import AutoConfig, AutoModel
    try:
        return AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
    except (OSError, ValueError):  # weights without their own model code: use the LLaDA reference implementation
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cfg_cls = get_class_from_dynamic_module('configuration_llada.LLaDAConfig', LLADA_CODE)
        model_cls = get_class_from_dynamic_module('modeling_llada.LLaDAModelLM', LLADA_CODE)
        return model_cls.from_pretrained(model_id, config=cfg_cls.from_pretrained(model_id), torch_dtype=torch.bfloat16)


class DLM:
    def __init__(self, model_id, kind=None, base_adapter='', filler='', slack=12, gen=512, block=None, factor=0.95,
                 train=False, device='cuda'):
        """model_id: a Hugging Face id or path. kind: 'llada', 'dream' or 'diffucoder' (inferred for known ids).
        base_adapter: LoRA merged into the backbone (for example a fast-decoding adapter). filler: the self-play filler
        LoRA, used for edits only. gen: answer length in tokens. block: decode rewrites with the multi-block decoder
        and blocks of this many tokens (default 32 for LLaDA; 0, the whole answer at once, for Dream models). factor: the commit rule."""
        from transformers import AutoModel, AutoTokenizer
        self.kind = kind or KINDS.get(model_id)
        if self.kind not in LORA_TARGETS:
            raise ValueError(f'unknown model kind for {model_id}: pass kind="llada", "dream" or "diffucoder"')
        self.device, self.slack, self.gen, self.factor = device, slack, gen, factor
        self.block = block if block is not None else (32 if self.kind == 'llada' else 0)
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.kind == 'llada':
            model = _load_llada(model_id)
            self.MASK = getattr(model.config, 'mask_token_id', None) or 126336
            self.EOS = self.tok.convert_tokens_to_ids('<|endoftext|>')
        else:
            model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
            self.MASK = self.tok.mask_token_id
            # DiffuCoder ends its answers with <|dlm_pad|>, which therefore marks an empty slot
            self.EOS = self.tok.convert_tokens_to_ids('<|dlm_pad|>') if self.kind == 'diffucoder' else self.tok.eos_token_id
        model = model.to(device)
        if base_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, base_adapter).merge_and_unload()
        self.has_filler = bool(filler)
        if filler:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, filler)
        self.model = model if train else model.eval()
        self.targets = LORA_TARGETS[self.kind]

    # ----- tokens and logits -------------------------------------------------------------------------------------
    def enc(self, text):
        return self.tok(text, add_special_tokens=False)['input_ids']

    def dec(self, ids):
        return self.tok.decode([t for t in ids if t < len(self.tok) and t not in (self.EOS, self.MASK)], skip_special_tokens=True)

    def offsets(self, text):
        """(token ids, character span of each token); prefix decoding when the tokenizer has no offset mapping."""
        if getattr(self.tok, 'is_fast', False):
            o = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            return o['input_ids'], o['offset_mapping']
        ids = self.enc(text)
        cut = [len(self.tok.decode(ids[:i], skip_special_tokens=False, clean_up_tokenization_spaces=False)) for i in range(len(ids) + 1)]
        return ids, list(zip(cut[:-1], cut[1:]))

    def prompt(self, question):
        text = self.tok.apply_chat_template([{'role': 'user', 'content': question + CODE_SUFFIX}], add_generation_prompt=True, tokenize=False)
        return self.enc(text)

    def logits(self, x, model=None):
        m = model or self.model
        out = m(x) if self.kind == 'llada' else m(x, 'full', None)
        lg = (out[0] if isinstance(out, tuple) else out).logits
        # Dream models predict position i from the output at i - 1
        return lg if self.kind == 'llada' else torch.cat([lg[:, :1], lg[:, :-1]], dim=1)

    def _without_filler(self):
        return self.model.disable_adapter() if self.has_filler else contextlib.nullcontext()

    # ----- parallel fill -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def fill(self, x, allow_eos=False, temperature=0.0, generator=None):
        """Fill the masked positions of x in place. Each forward ranks the
        masked positions by confidence and commits the largest j whose confidence is at least 1 - factor / (j + 2),
        at least one. temperature > 0 draws the tokens. Returns the number of forwards."""
        nfe = 0
        while True:
            m = (x[0] == self.MASK).nonzero().squeeze(1)
            if m.numel() == 0:
                return nfe
            lg = self.logits(x)[0, m].float(); nfe += 1
            if not allow_eos:
                lg[:, self.EOS] = -math.inf
            lg[:, self.MASK] = -math.inf
            if temperature > 0:
                p = F.softmax(lg / temperature, -1)
                t = torch.multinomial(p, 1, generator=generator).squeeze(1)
                c = p.gather(-1, t[:, None]).squeeze(1).double()
            else:
                c, t = F.softmax(lg.double(), -1).max(-1)
            order = torch.argsort(c, descending=True); ranked = c[order]; n = len(order); k = 0
            for k in range(1, n):
                if float(ranked[k]) < 1.0 - self.factor / (k + 2):
                    break
            if k == 0 or k == n - 1:
                k += 1
            sel = order[:max(1, min(k, n))]
            x[0, m[sel]] = t[sel]

    def canvas(self, P, before, n_mask, after):
        """Prompt + before + n_mask masks + after, padded with end tokens to the answer length; (x, first mask)."""
        ids = P + self.enc(before) + [self.MASK] * n_mask + self.enc(after)
        x = torch.tensor(ids + [self.EOS] * max(0, len(P) + self.gen - len(ids)), device=self.device)[None]
        return x, len(P) + len(self.enc(before))

    @torch.no_grad()
    def generate(self, P, temperature=0.0, generator=None):
        """A whole answer after prompt ids P; returns (text, forwards)."""
        if self.block:
            x, nfe = self._multi_block(P, temperature, generator)
        else:
            x = torch.tensor(P + [self.MASK] * self.gen, device=self.device)[None]
            nfe = self.fill(x, allow_eos=True, temperature=temperature, generator=generator)
        resp = x[0, len(P):].tolist()
        return self.dec(resp[:resp.index(self.EOS)] if self.EOS in resp else resp), nfe

    @torch.no_grad()
    def _multi_block(self, P, temperature=0.0, generator=None, add_threshold=0.5, active_threshold=0.5):
        """Multi-block parallel decoding (LLaDA rewrites). Answer blocks of ``self.block`` tokens open left to right:
        a new block opens once the newest is half decoded, and a block becomes active once its predecessor is half
        decoded. Each forward commits, over the masked positions up to the rightmost active block, the largest j whose
        confidence is at least 1 - factor / (j + 2), and the first active block commits at least one position. Once an
        end token is decoded, everything after it becomes an end token. Returns (sequence, forwards)."""
        MASK, EOS, B = self.MASK, self.EOS, self.block
        L = len(P); T = L + self.gen; nb = self.gen // B
        x = torch.full((1, T), MASK, dtype=torch.long, device=self.device); x[0, :L] = torch.tensor(P, device=self.device)
        new = lambda s, e, act: {'start': s, 'end': e, 'mask': int((x[:, s:e] == MASK).sum()), 'total': e - s, 'active': act}
        done = lambda b: 1.0 - b['mask'] / b['total']
        blocks = {0: {'start': 0, 'end': L, 'mask': 0, 'total': L, 'active': True}, 1: new(L, min(L + B, T), True)}
        nxt, nfe = 2, 0
        while nfe <= 10000:
            mask_index = x == MASK
            if mask_index[:, L:].sum() == 0 and nxt > nb:
                break
            first = self._end_after_eos(x, blocks, L)
            if first is not None:
                while nxt <= nb:
                    s = L + (nxt - 1) * B
                    if s <= first:
                        break
                    e = min(s + B, T); blocks[nxt] = {'start': s, 'end': e, 'mask': 0, 'total': e - s, 'active': True}; nxt += 1
                if (x == MASK)[:, L:].sum() == 0:
                    break
            for bid in sorted(blocks):
                if bid > 0 and not blocks[bid]['active'] and done(blocks[bid - 1]) >= active_threshold:
                    blocks[bid]['active'] = True
            if nxt <= nb and first is None:
                last = blocks[max(blocks)]
                if done(last) >= add_threshold or last['mask'] == 0:
                    s = L + (nxt - 1) * B; e = min(s + B, T)
                    if e > s:
                        blocks[nxt] = new(s, e, done(blocks[nxt - 1]) >= active_threshold); nxt += 1
            right = max((bid for bid, b in blocks.items() if b['active'] or b['mask'] > 0), default=0)
            if right == 0:
                break
            lg = self.logits(x); nfe += 1
            dm = mask_index.clone(); dm[:, blocks[right]['end']:] = False
            if temperature > 0:
                p = F.softmax(lg[0].float() / temperature, -1)
                x0 = torch.multinomial(p, 1, generator=generator).squeeze(-1).unsqueeze(0)
                conf = p.gather(-1, x0[0].unsqueeze(-1)).squeeze(-1).unsqueeze(0).double()
            else:
                x0 = lg.argmax(-1)
                conf = F.softmax(lg.to(torch.float64), -1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            conf = torch.where(dm, conf, torch.full_like(conf, float('-inf')))
            tr = torch.zeros_like(dm); n = int(dm.sum())
            if n > 0:
                ranked = torch.sort(conf[dm], descending=True)[0]; k = 0
                for k in range(1, n):
                    if float(ranked[k]) < 1.0 - self.factor / (k + 2):
                        break
                if k == 0 or k == n - 1:
                    k += 1
                tr[0, torch.topk(conf[0], k=min(k, n)).indices] = True
            fa = next((bid for bid in sorted(blocks) if bid > 0 and blocks[bid]['active'] and blocks[bid]['mask'] > 0), None)
            if fa is not None:
                s, e = blocks[fa]['start'], blocks[fa]['end']
                if not tr[:, s:e].any():  # commit at least one position of the first active block
                    if temperature > 0:
                        tr[0, s + int(conf[0, s:e].argmax())] = True
                    else:
                        q = F.softmax(lg[:, s:e].to(torch.float64), -1)
                        ent = torch.where(dm[:, s:e], -(q * torch.log(q + 1e-12)).sum(-1), torch.inf)
                        tr[0, s + int(ent[0].argmin())] = True
            x[tr] = x0[tr]
            for bid in sorted(blocks):
                b = blocks[bid]
                if bid > 0 and b['mask'] > 0:
                    b['mask'] -= int(tr[:, b['start']:b['end']].sum())
        return x, nfe

    def _end_after_eos(self, x, blocks, L):
        """After the first decoded end token, every position becomes an end token; returns its index or None."""
        is_eos = x[:, L:] == self.EOS
        if not is_eos.any():
            return None
        first = L + int(is_eos[0].nonzero()[0])
        x[:, first + 1:] = self.EOS
        for bid in sorted(blocks):
            b = blocks[bid]
            if bid == 0:
                continue
            if b['start'] > first:
                if b['mask'] != 0:
                    b['mask'], b['active'] = 0, True
            elif b['start'] <= first < b['end']:
                rem = int((x[:, b['start']:first + 1] == self.MASK).sum())
                if rem != b['mask']:
                    b['mask'] = rem
                    if rem == 0:
                        b['active'] = True
        return first

    # ----- repair operators --------------------------------------------------------------------------------------
    def _lines(self, row):
        return row['buggy_solution'].splitlines(keepends=True)

    @torch.no_grad()
    def localize(self, row, batch=8):
        """Line indices of the buggy solution, most suspicious first (one batched forward, counted as one step)."""
        head, lines = FENCE_OPEN + row['prompt'], self._lines(row)
        P = self.prompt(row['prompt'])
        ids, offs = self.offsets(head + row['buggy_solution'] + FENCE_CLOSE)
        x = torch.tensor(P + ids + [self.EOS] * max(0, self.gen - len(ids)), device=self.device)[None]
        spans, pos = [], len(head)
        for li, line in enumerate(lines):
            s, e = pos, pos + len(line); pos = e
            tk = [len(P) + k for k, (u, v) in enumerate(offs) if u < e and v > s and line.strip()]
            if tk:
                spans.append((li, tk))
        scores = []
        for c in range(0, len(spans), batch):
            chunk = spans[c:c + batch]; Y = x.repeat(len(chunk), 1)
            for r, (_, tk) in enumerate(chunk):
                Y[r, tk] = self.MASK
            lg = self.logits(Y).float()
            scores += [(float(torch.log_softmax(lg[r, tk], -1).gather(-1, x[0, tk].unsqueeze(-1)).mean()), li)
                       for r, (li, tk) in enumerate(chunk)]
        return [li for _, li in sorted(scores)]

    def edit(self, row, line):
        """Remask one line of the buggy solution and refill it; returns (candidate answer, forwards)."""
        lines = self._lines(row)
        before = FENCE_OPEN + row['prompt'] + ''.join(lines[:line])
        after = ''.join(lines[line + 1:]) + FENCE_CLOSE
        n = len(self.enc(lines[line])) + self.slack
        x, s = self.canvas(self.prompt(row['prompt']), before, n, after)
        nfe = self.fill(x, allow_eos=True)
        return before + self.dec(x[0, s:s + n].tolist()) + after, nfe

    def rewrite(self, row, attempt=0, feedback=False):
        """Rewrite the function: greedy first, then samples at temperature 0.7 with fixed seeds; (answer, forwards)."""
        question = row['prompt'] + row['buggy_solution']
        if feedback:
            err = error_message(FENCE_OPEN + row['prompt'] + row['buggy_solution'] + FENCE_CLOSE, row)
            question += '\n\nIt fails a test with this error:\n' + err
        P = self.prompt(question + FIX)
        g = None if attempt == 0 else torch.Generator(device=self.device).manual_seed(1009 * attempt + 7)
        with self._without_filler():
            return self.generate(P, temperature=0.0 if attempt == 0 else 0.7, generator=g)
