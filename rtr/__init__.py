"""Remask to Repair (RtR): test-gated, edit-first code repair for diffusion and autoregressive language models."""
from .data import bug_region, load_benchmark
from .execution import error_message, extract_code, passes
from .repair import Repair, combine, evaluate, remask_to_repair

__all__ = ['DLM', 'ARModel', 'Repair', 'remask_to_repair', 'evaluate', 'combine', 'load_benchmark', 'bug_region',
           'passes', 'error_message', 'extract_code']


def __getattr__(name):  # the model wrappers import torch / transformers only when used
    if name == 'DLM':
        from .dlm import DLM
        return DLM
    if name == 'ARModel':
        from .ar import ARModel
        return ARModel
    raise AttributeError(name)
