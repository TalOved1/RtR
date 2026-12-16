"""Benchmarks as lists of rows in the HumanEvalPack layout (see rtr/execution.py)."""
import difflib
import json

FIELDS = ('task_id', 'bug_type', 'prompt', 'buggy_solution', 'canonical_solution', 'import', 'test_setup', 'test',
          'example_test', 'entry_point')


def load_benchmark(name):
    """``humanevalfix`` (HumanEvalPack, Python, 164 bugs) or the path of a JSON list of rows (for example the output of
    scripts/prepare_quixbugs.py or scripts/prepare_mutations.py)."""
    if name.lower() == 'humanevalfix':
        from datasets import load_dataset
        ds = load_dataset('bigcode/humanevalpack', 'python', split='test')
        return [{k: r.get(k, '') for k in FIELDS} for r in ds]
    with open(name) as f:
        return json.load(f)


def bug_region(buggy, canonical):
    """(i1, i2, j1, j2): buggy lines [i1, i2) became canonical lines [j1, j2) (the span of all differing blocks)."""
    a, b = buggy.splitlines(keepends=True), canonical.splitlines(keepends=True)
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != 'equal']
    return ops[0][1], ops[-1][2], ops[0][3], ops[-1][4]
