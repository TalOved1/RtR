"""Run a candidate program against a benchmark row's tests in a subprocess.

A row follows the HumanEvalPack layout: ``prompt`` (signature and docstring), ``buggy_solution``,
``canonical_solution``, ``import``, ``test_setup``, ``test`` (hidden tests, used for grading) and ``example_test``
(visible tests, the only tests a repair method may run).
"""
import ast
import os
import subprocess
import sys
import tempfile

FENCE_OPEN, FENCE_CLOSE = '```python\n', '```'
KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign)


def extract_code(text):
    """The first ```python block of a model answer, or the text itself."""
    return text.split('```python', 1)[1].split('```')[0] if '```python' in text else text


def _program(text, row, test):
    code = extract_code(text)
    tree = ast.parse(code)  # raises SyntaxError
    body = ast.unparse(ast.Module(body=[n for n in tree.body if isinstance(n, KEEP)], type_ignores=[]))
    return row.get('import', '') + '\n' + body + '\n\n' + row.get('test_setup', '') + '\n' + test + '\n'


def _run(program, timeout):
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(program)
    try:
        return subprocess.run([sys.executable, f.name], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              cwd=tempfile.gettempdir())
    finally:
        os.unlink(f.name)


def passes(text, row, visible=False, timeout=10):
    """True if the program in ``text`` passes the row's hidden tests (or its visible tests with ``visible=True``).
    A row without visible tests passes the visible check."""
    test = row.get('example_test', '') if visible else row['test']
    if visible and not test.strip():
        return True
    try:
        return _run(_program(text, row, test), timeout).returncode == 0
    except SyntaxError:
        return False
    except subprocess.TimeoutExpired:
        return False


def error_message(text, row, timeout=10):
    """The last 400 characters of the visible tests' error output ('' if they pass), for self-repair with feedback."""
    try:
        r = _run(_program(text, row, row.get('example_test', '')), timeout)
    except SyntaxError as e:
        return f'SyntaxError: {e}'
    except subprocess.TimeoutExpired:
        return 'Timeout: the program did not finish within the time limit.'
    return '' if r.returncode == 0 else r.stderr.decode(errors='replace')[-400:]
