"""Autoregressive code models as RtR repair models.

RtR needs an edit operator, a localizer and a rewrite. For an autoregressive model these are:
  localize(row)        lines ranked by the mean log-probability of their tokens given the left context (one forward);
  edit(row, line)      fill-in-the-middle with the base model at that line;
  rewrite(row, k)      the instruct model writes the whole function again.
"""
import torch

from .dlm import CODE_SUFFIX, FIX
from .execution import FENCE_CLOSE, FENCE_OPEN, error_message

# (prefix, suffix, middle) markers and extra end tokens of each model family's fill-in-the-middle format
FIM_FORMATS = {
    'qwen': ('<|fim_prefix|>', '<|fim_suffix|>', '<|fim_middle|>', ('<|endoftext|>', '<|fim_pad|>', '<|file_sep|>', '<|repo_name|>')),
    'deepseek': ('<｜fim▁begin｜>', '<｜fim▁hole｜>', '<｜fim▁end｜>', ('<|EOT|>',)),
    'starcoder': ('<fim_prefix>', '<fim_suffix>', '<fim_middle>', ('<file_sep>', '<fim_pad>')),
}
CHAT_ENDS = ('<|im_end|>', '<|endoftext|>', '<|EOT|>')


def _stops(tok, names):
    vocab = tok.get_vocab()
    return [tok.eos_token_id] + [vocab[t] for t in names if t in vocab]


class ARModel:
    def __init__(self, fim_model, chat_model=None, fim_format='qwen', max_fim_tokens=96, max_new_tokens=768,
                 prompt_lookup=0, device='cuda'):
        """fim_model: a base model with fill-in-the-middle (edits and localization). chat_model: an instruct model for
        rewrites (default: the FIM model). prompt_lookup: draft tokens per step for prompt-lookup decoding (0: off)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        load = lambda m: AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.bfloat16).to(device).eval()
        self.device, self.max_fim, self.max_new, self.pld = device, max_fim_tokens, max_new_tokens, prompt_lookup
        self.fim_tok, self.fim_model = AutoTokenizer.from_pretrained(fim_model), load(fim_model)
        if chat_model and chat_model != fim_model:
            self.chat_tok, self.chat_model = AutoTokenizer.from_pretrained(chat_model), load(chat_model)
        else:
            self.chat_tok, self.chat_model = self.fim_tok, self.fim_model
        self.FP, self.FS, self.FM, ends = FIM_FORMATS[fim_format]
        vocab = self.fim_tok.get_vocab()
        assert all(t in vocab for t in (self.FP, self.FS, self.FM)), f'{fim_model} has no {fim_format} FIM tokens'
        self.fim_stops, self.chat_stops = _stops(self.fim_tok, ends), _stops(self.chat_tok, CHAT_ENDS)

    def _generate(self, model, tok, ids, stops, max_new, **kw):
        if self.pld:
            kw['prompt_lookup_num_tokens'] = self.pld
        g = model.generate(ids, max_new_tokens=max_new, eos_token_id=stops, pad_token_id=tok.eos_token_id, **kw)
        return g[0, ids.shape[1]:].tolist()

    @torch.no_grad()
    def localize(self, row):
        code, lines = row['prompt'] + row['buggy_solution'], row['buggy_solution'].splitlines(keepends=True)
        o = self.fim_tok(code, return_offsets_mapping=True); ids, offs = o['input_ids'], o['offset_mapping']
        lp = torch.log_softmax(self.fim_model(torch.tensor([ids], device=self.device)).logits[0].float(), -1)
        tl = lp[:-1].gather(-1, torch.tensor(ids[1:], device=self.device).unsqueeze(-1)).squeeze(-1)  # log p(t | < t)
        scores, pos = [], len(row['prompt'])
        for li, line in enumerate(lines):
            s, e = pos, pos + len(line); pos = e
            tk = [k for k, (u, v) in enumerate(offs) if k > 0 and u < e and v > s and line.strip()]
            if tk:
                scores.append((float(tl[[k - 1 for k in tk]].mean()), li))
        return [li for _, li in sorted(scores)]

    @torch.no_grad()
    def _fim(self, prefix, suffix, max_lines):
        """Greedy fill-in-the-middle, cut at an end token, after max_lines lines, or where it repeats the suffix's
        first line; returns (middle, steps = 1 prefill + generated tokens)."""
        ids = self.fim_tok(self.FP + prefix + self.FS + suffix + self.FM, return_tensors='pt').input_ids.to(self.device)
        new = self._generate(self.fim_model, self.fim_tok, ids, self.fim_stops, self.max_fim, do_sample=False)
        first = next((l.strip() for l in suffix.splitlines() if l.strip()), None)
        text, used = '', 0
        for k, t in enumerate(new):
            used = k + 1
            if t in self.fim_stops:
                break
            text = self.fim_tok.decode(new[:k + 1], skip_special_tokens=True)
            done = text.split('\n')
            if len(done) > max_lines:
                text = '\n'.join(done[:max_lines]) + '\n'; break
            if first and any(l.strip() == first for l in done[:-1]):
                text = '\n'.join(done[:[l.strip() for l in done].index(first)]); text += '\n' if text else ''; break
        return text, 1 + used

    def edit(self, row, line):
        lines = row['buggy_solution'].splitlines(keepends=True)
        pre, suf = row['prompt'] + ''.join(lines[:line]), ''.join(lines[line + 1:])
        mid, steps = self._fim(pre, suf, 2)
        return FENCE_OPEN + pre + mid + suf + FENCE_CLOSE, steps

    @torch.no_grad()
    def rewrite(self, row, attempt=0, feedback=False):
        question = row['prompt'] + row['buggy_solution']
        if feedback:
            err = error_message(FENCE_OPEN + row['prompt'] + row['buggy_solution'] + FENCE_CLOSE, row)
            question += '\n\nIt fails a test with this error:\n' + err
        text = self.chat_tok.apply_chat_template([{'role': 'user', 'content': question + FIX + CODE_SUFFIX}],
                                                 add_generation_prompt=True, tokenize=False)
        ids = self.chat_tok(text, return_tensors='pt', add_special_tokens=False).input_ids.to(self.device)
        if attempt:
            torch.manual_seed(1009 * attempt + 7)
        kw = dict(do_sample=False) if attempt == 0 else dict(do_sample=True, temperature=0.7, top_p=1.0, top_k=0)
        new = self._generate(self.chat_model, self.chat_tok, ids, self.chat_stops, self.max_new, **kw)
        n = next((i + 1 for i, t in enumerate(new) if t in self.chat_stops), len(new))
        return self.chat_tok.decode(new[:n], skip_special_tokens=True), 1 + n
