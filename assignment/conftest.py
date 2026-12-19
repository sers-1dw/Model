"""pytest setup for the development and evaluation tests of the attack solutions.

The tests import ``from solution.attacks import ...`` and ``from fixtures import ...``.
``--solution=DIR`` chooses which ``solution/`` package is tested; DIR is the
folder that *contains* ``solution/``. The default is the project root, i.e. the
prototype stubs. Write it as one word with ``=``: pytest otherwise reads DIR as
a test path in its first pass and picks the wrong root folder.

    pytest assignment/dev_tests --solution=assignment/solutions/A
    pytest assignment/eval_tests --solution=assignment/solutions/B

The report header shows the file actually imported.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURES = HERE / "dev_tests"  # fixtures.py, shared by dev and eval tests


def pytest_addoption(parser):
    parser.addoption("--solution", default=None,
                     help="folder containing the solution/ package under test (default: project root)")


def pytest_configure(config):
    sol = config.getoption("--solution")
    sol_dir = Path(sol).resolve() if sol else ROOT
    if not (sol_dir / "solution" / "attacks.py").exists():
        raise SystemExit(f"--solution: no solution/attacks.py under {sol_dir}")
    # Highest priority last: the solution folder must shadow the project's stubs.
    for p in (ROOT, FIXTURES, sol_dir):
        if str(p) in sys.path:
            sys.path.remove(str(p))
        sys.path.insert(0, str(p))
    config._solution_dir = sol_dir


def pytest_report_header(config):
    try:
        import solution.attacks as mod
        where = mod.__file__
    except Exception as exc:  # report import problems as test failures, not here
        where = f"import failed: {exc!r}"
    return f"solution under test: {where}"
