"""Remask to Repair: test-gated, edit-first repair over any model with ``localize``, ``edit`` and ``rewrite``.

RtR edits the most suspicious lines one at a time and returns the first candidate that passes the visible tests. Only
when no edit passes does it rewrite the function, again checked by the visible tests. The hidden tests never enter a
decision; they only grade the returned candidate.
"""
import time
from dataclasses import dataclass
from typing import Optional

import torch

from .execution import passes


@dataclass
class Repair:
    code: Optional[str]  # the accepted candidate answer, or None when nothing passed the visible tests
    source: str          # 'edit', 'rewrite' or 'none'
    attempts: int        # candidates tried
    steps: int           # sequential forward passes, the localizer included
    seconds: float       # wall-clock time, visible test runs included


def _timed(fn, *args, **kw):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter(); out = fn(*args, **kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def remask_to_repair(model, row, edits=5, rewrites=1, feedback=False):
    """Repair one bug. ``row`` needs ``prompt``, ``buggy_solution`` and the visible tests (``example_test``)."""
    lines, sec = _timed(model.localize, row)
    steps, tried = 1, 0
    for line in lines[:edits]:
        (cand, n), dt = _timed(model.edit, row, line); steps += n; tried += 1
        ok, dt2 = _timed(passes, cand, row, True); sec += dt + dt2
        if ok:
            return Repair(cand, 'edit', tried, steps, sec)
    for k in range(rewrites):
        (cand, n), dt = _timed(model.rewrite, row, k, feedback); steps += n; tried += 1
        ok, dt2 = _timed(passes, cand, row, True); sec += dt + dt2
        if ok:
            return Repair(cand, 'rewrite', tried, steps, sec)
    return Repair(None, 'none', tried, steps, sec)


def evaluate(model, row, edits=5, rewrites=5, feedback=False):
    """Benchmark record for one bug: the edit arm (localizer, then up to ``edits`` edits) and the rewrite arm (up to
    ``rewrites`` rewrites), each stopping at its first visible pass. Per budget k it stores whether a candidate passed
    the visible tests, whether that candidate passes the hidden tests, and cumulative steps and seconds. ``combine``
    turns the two arms into RtR at any budget, exactly as running the cascade would."""
    rec = {'task_id': row['task_id'], 'bug_type': row.get('bug_type', '')}
    lines, sec = _timed(model.localize, row)
    arms = (('edit', edits, lambda k: model.edit(row, lines[k]) if k < len(lines) else None, 1, sec),
            ('rewrite', rewrites, lambda k: model.rewrite(row, k, feedback), 0, 0.0))
    for name, budget, attempt, steps, sec in arms:
        found = ok = False; out = []
        for k in range(budget):
            if not found:
                res, dt = _timed(attempt, k); sec += dt
                if res is not None:
                    cand, n = res; steps += n
                    vis, dt = _timed(passes, cand, row, True); sec += dt
                    if vis:
                        found, ok = True, passes(cand, row)
            out.append({'visible': found, 'hidden': ok, 'steps': steps, 'seconds': sec})
        rec[name] = out
    return rec


def combine(rec, edits, rewrites):
    """(repaired by hidden tests, steps, seconds) of RtR with ``edits`` edits and then ``rewrites`` rewrites (0 rewrites:
    edits only; 0 edits: rewriting with tests, without the localizer)."""
    if edits == 0:
        r = rec['rewrite'][rewrites - 1]; return r['hidden'], r['steps'], r['seconds']
    e = rec['edit'][edits - 1]
    if e['visible'] or rewrites == 0:
        return e['hidden'], e['steps'], e['seconds']
    r = rec['rewrite'][rewrites - 1]
    return r['hidden'], e['steps'] + r['steps'], e['seconds'] + r['seconds']
