# Remask to Repair (RtR)

Official implementation of the paper **Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion
and Autoregressive Models** by Tal Oved and Lior Wolf (Tel Aviv University).
[Paper (arXiv:2612.26721)](https://arxiv.org/abs/2612.26721) · [Project page](https://taloved1.github.io/RtR/), with a replay
of real repairs and interactive results.

RtR repairs a failing function by editing its most suspicious lines first and rewriting the whole function only when
no edit passes the visible tests. It works on top of any code model that can edit a span and rewrite a function:
masked diffusion language models (LLaDA, Dream-Coder, DiffuCoder) and autoregressive models with fill-in-the-middle
(Qwen2.5-Coder, DeepSeek-Coder, StarCoder2).

![RtR](assets/rtr.png)

1. **Localize.** Each line is masked in turn and scored by how well the model reconstructs it, all lines in one
   batched forward pass (for autoregressive models: the likelihood of each line given the code before it).
2. **Remask and refill.** The most suspicious line is remasked with spare slots and refilled in parallel. The
   self-play filler, which the model learns from bugs in its own correct programs, fills unused slots with an end token,
   so a fix can be shorter or longer than the line it replaces.
3. **Test.** The first edit that passes the visible tests is returned. Otherwise the next suspect line is tried, and
   after five edits the function is rewritten. Hidden tests are only used to grade the result.

## Results

HumanEvalFix, repair rate (hidden tests) and seconds per bug on one A100 GPU, against test-gated rewriting by the same
model with five attempts:

| Model | Rewrite with tests | RtR | RtR, five rewrites |
|---|---|---|---|
| LLaDA-8B (dUltra-coding) | 58.5% (22.9 s) | 71.3% (**4.0 s**) | **73.2%** (10.8 s) |
| Dream-Coder-v0-Instruct-7B | 75.0% (2.8 s) | 78.0% (**1.6 s**) | **82.3%** (2.1 s) |
| DiffuCoder-7B-Instruct | 61.6% (6.3 s) | 72.6% (**2.5 s**) | **77.4%** (3.5 s) |
| Qwen2.5-Coder-7B | 93.3% (14.9 s) | 91.5% (**4.0 s**) | **93.9%** (5.7 s) |
| DeepSeek-Coder-6.7B | 87.2% (13.0 s) | 83.5% (**4.1 s**) | **88.4%** (6.5 s) |

The paper also reports QuixBugs, single-line mutation bugs and localized failures of AI-written code.

## Install

```bash
git clone https://github.com/TalOved1/RtR.git && cd RtR
pip install -r requirements.txt   # install PyTorch for your CUDA version first
```

Models and HumanEvalFix download from the Hugging Face Hub on first use. A 7B or 8B model needs one GPU with about
20 GB of memory; an autoregressive setup with separate base and instruct models needs about 35 GB.

## Repair a function

```python
from rtr import DLM, remask_to_repair

model = DLM('Dream-org/Dream-Coder-v0-Instruct-7B', filler='path/to/filler')   # filler: optional, see below
bug = {
    'prompt': 'def add(a, b):\n    """Return the sum of a and b."""\n',
    'buggy_solution': '    return a - b\n',
    'example_test': 'assert add(2, 3) == 5\n',   # visible tests: the only tests RtR runs
}
result = remask_to_repair(model, bug, edits=5, rewrites=1)
print(result.source, result.steps)   # 'edit', 'rewrite' or 'none'; sequential forward passes
print(result.code)
```

For an autoregressive model, use `ARModel` with the same call:

```python
from rtr import ARModel
model = ARModel('Qwen/Qwen2.5-Coder-7B', chat_model='Qwen/Qwen2.5-Coder-7B-Instruct', fim_format='qwen')
```

Any model with three methods, `localize(row)`, `edit(row, line)` and `rewrite(row, attempt)`, works with
`remask_to_repair` (see `rtr/dlm.py` and `rtr/ar.py`).

## Evaluate on a benchmark

```bash
# diffusion model
python scripts/evaluate.py --model Dream-org/Dream-Coder-v0-Instruct-7B --filler path/to/filler --benchmark humanevalfix

# autoregressive model: FIM edits by the base model, rewrites by the instruct model
python scripts/evaluate.py --fim-model Qwen/Qwen2.5-Coder-7B --chat-model Qwen/Qwen2.5-Coder-7B-Instruct \
    --fim-format qwen --benchmark humanevalfix
```

The script prints the repair rate, mean sequential steps and seconds of edits only, rewriting with tests, RtR, and RtR
with up to `--rewrites` rewrites, and writes one record per bug to `--out`. Useful options: `--limit 20` for a quick
check, `--part k/n` to split a benchmark over GPUs, `--feedback` to add the visible-test error to the rewrite prompt
(self-repair with feedback), `--prompt-lookup 10` for prompt-lookup decoding of autoregressive models, and `--kind`
for diffusion checkpoints whose family is not recognized from their name.

Other benchmarks:

```bash
python scripts/prepare_quixbugs.py --out data/quixbugs.json     # 27 programs
python scripts/prepare_mutations.py --out data/mutations.json   # 270 bugs from HumanEval+ and MBPP+
python scripts/evaluate.py --model ... --benchmark data/quixbugs.json
```

A benchmark is a JSON list of rows with `task_id`, `prompt` (signature and docstring), `buggy_solution`,
`canonical_solution`, `test` (hidden tests), `example_test` (visible tests) and optionally `import` and `test_setup`,
the layout of HumanEvalPack.

## Train the self-play filler

The filler is a LoRA adapter that teaches a diffusion model to fill a span with spare slots. Its training data come from
the model itself: it answers AceCode-87K problems, keeps the answers that pass the unit tests, re-samples lines of those
programs, and the unit tests mark the re-samples that break them. No human repairs are needed.

```bash
python scripts/make_selfplay.py --model Dream-org/Dream-Coder-v0-Instruct-7B --out selfplay.jsonl   # add --part k/n to shard
python scripts/train_filler.py --model Dream-org/Dream-Coder-v0-Instruct-7B --data 'selfplay*.jsonl' --out filler/
```

Training a 7B filler fits on one 80 GB GPU. The defaults are the paper's settings: 10,000 problems, up to three re-sampled lines per program at temperature one,
spans of the line length plus up to 12 spare masks, LoRA rank 64, learning rate 2e-5, two epochs, self-play bug lines
weighted twice.

## Models

| Family | Models | Notes |
|---|---|---|
| LLaDA | `GSAI-ML/LLaDA-8B-Instruct`, `sengi/dUltra-coding` | rewrites use a multi-block decoder (blocks of 32 tokens) |
| Dream | `Dream-org/Dream-Coder-v0-Instruct-7B`, `apple/DiffuCoder-7B-Instruct` | |
| Autoregressive | Qwen2.5-Coder, DeepSeek-Coder, StarCoder2 | `--fim-format qwen`, `deepseek` or `starcoder` |

`--base-adapter` merges a LoRA into a diffusion backbone before anything else, for example an adapter for faster
parallel decoding.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{oved2026remask,
  title         = {Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models},
  author        = {Oved, Tal and Wolf, Lior},
  journal       = {arXiv preprint arXiv:2612.26721},
  year          = {2026},
  eprint        = {2612.26721},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.26721}
}
```

GitHub's "Cite this repository" button (from `CITATION.cff`) gives the same reference in other formats.

## License

MIT, see [LICENSE](LICENSE).
