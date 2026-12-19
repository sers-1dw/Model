# Practical Assignment 1: context experiment

**Question.** Does extended project context improve the correctness of
AI-generated code? The generated code is the `solution/` package specified in
[`task_spec.md`](task_spec.md): `solution/attacks.py` (FGSM, PGD L∞/L2,
universal perturbation, transfer attack, channel mask, band limit) and
`solution/evaluate.py`. It is the experimental functionality of the project.
The prototype is data loading (`bci2a.py`), the EEGNeX model (`eegnex.py`) and
training (`train.py`), with `solution/` as interface stubs during the
experiment.

The full write-up is [`report/report.pdf`](report/report.pdf) (source
`report/report.tex`).

| Variable | Here |
|---|---|
| Independent | Context configuration. **A**: `task_spec.md` only (task, requirements, formulas, interface, acceptance criteria). **B**: the same, plus project source code, the `solution/` stubs, the development tests and `fixtures.py` (file list in `prompts/manifest.json`). |
| Dependent | Test Pass Rate on the evaluation tests (TPR), number of distinct defects (ND), Total Development Time (TDT = implementation + verification + correction, minutes); also pass/fail per acceptance criterion. |
| Controlled | Same model (`claude-opus-5-5`), named explicitly for both agents; same header and task text; same prototype commit; a fresh subagent with no conversation history; same delivery (one Read of its own prompt file); first response only; same evaluation tests; same machine. |

## Results

| | A (minimal context) | B (extended context) |
|---|---|---|
| Outcome | No code: the response was stopped by the safety classifier (`refusal`) | Complete package, 560 lines |
| Development tests | – | 6 / 6 |
| Evaluation tests (TPR) | 0 / 6 (0 %) | 6 / 6 (100 %) |
| Defects | 1 (no implementation) | 0 |
| TDT, min | 1.77 | 9.15 (8.51 generation + 0.64 testing + 0 correction) |

Solution B was selected. It needed no correction and was copied unchanged into
`../solution/`.

## Files

| Path | What |
|---|---|
| `task_spec.md` | Frozen specification and acceptance criteria AC1–AC14. The author notes at the top (how the student's draft was revised) were stripped from both prompts. |
| `dev_tests/dev_test_*.py` | 6 development tests (2 typical, 2 boundary, 2 invalid), written by the student; shared with the generator in Experiment B only |
| `dev_tests/fixtures.py` | `make_model`, `fixed_batch`, `acc`: the project's EEGNeX with subject-1 weights, z-scored session-E trials |
| `dev_tests/fixture_model.pt` | Subject-1 EEGNeX checkpoint used by the fixtures |
| `eval_tests/eval_test_*.py` | 6 evaluation tests (2 typical, 2 boundary, 2 invalid), written by the student and never shown to any AI assistant |
| `conftest.py`, `../pytest.ini` | Test setup: `--solution=DIR` selects the folder containing the `solution/` package under test (default: the project root) |
| `prompts/prompt_A.md`, `prompt_B.md` | The exact prompts each generator read |
| `prompts/manifest.json` | Prompt hashes and sizes, the files that went into each prompt with their SHA-256, the source commit id, and the one-line agent instruction |
| `solutions/A/` | Experiment A: verbatim first response (`response.md`) and run record (`run.json`: model, timing, tool calls, stop reason) |
| `solutions/B/` | Experiment B: verbatim first response, the extracted `solution/` package (uncorrected) and `run.json` |
| `results/dev_tests_B.txt`, `eval_tests_B.txt` | pytest output of both test suites on solution B |
| `development_log.csv` | Development log of the AI interactions |
| `report/report.tex` | Report source; compile with `pdflatex report.tex` (run it twice) |

The commit id and file hashes in `manifest.json` describe the state the
prompts were built from. Some of those files have changed since (`README.md`,
`dev_tests/fixtures.py`, `solution/`); the exact text each generator received is
in `prompt_A.md` and `prompt_B.md`.

## How to run

From the project root (`Model/`), with the virtual environment from the main
[README](../README.md):

```bash
.venv/Scripts/python -m pytest                                   # dev tests on solution/
.venv/Scripts/python -m pytest assignment/eval_tests             # eval tests on solution/
.venv/Scripts/python -m pytest --solution=assignment/solutions/B # dev tests on frozen solution B
.venv/Scripts/python -m pytest assignment/eval_tests --solution=assignment/solutions/B
```

Write `--solution=DIR` as one word. Solution A has no code, so there is nothing
to test. The tests load subject 1's session-E data, which `bci2a.py` downloads
on first use.

## Procedure (as carried out on 2026-12-19)

1. The student wrote the acceptance criteria and the 6 development tests before
   generation. The 6 evaluation tests were kept outside the project until both
   solutions were frozen, and were never shown to any AI assistant.
2. The prototype was committed, and a prompt-builder script wrote both prompts
   and `manifest.json` from that commit.
3. Claude Code started two fresh `general-purpose` subagents in parallel, with
   the same explicitly named model. Each received only the one-line instruction
   in `manifest.json`: read your prompt file once with the Read tool and follow
   it. The prompt therefore arrived byte for byte, and the transcript records it.
4. A run-recorder script saved each first response verbatim, the extracted
   files and `run.json`. A run is **valid** only if its tool calls were exactly
   one Read of its own prompt plus the answer hand-back, and no project-memory
   or archive text appears in its transcript. The no-file-access rule was
   enforced by instruction and verified from the transcript, not by a sandbox.
5. Both outputs were committed untouched before any testing.
6. The development tests, then the evaluation tests, were run on solution B.
7. Solution B was selected and copied over the stubs in `../solution/`; the
   development and evaluation tests were rerun there (6/6 each).

T_implementation is the subagent's wall-clock time from `run.json`.
T_verification is the pytest wall-clock of the test runs (16.14 s + 22.04 s);
manual code review is not included. T_correction is 0 because no defect was
found.

## Limits

- One generation per condition. LLM output and safety-classifier decisions are
  stochastic, so the difference between A and B may not reproduce; repeating
  each condition 3–5 times would make the comparison stronger.
- The refusal confounds the comparison: the experiment measures task completion
  more than code quality.
- AC6 discriminates weakly: on the fixture model PGD at ε = 0.05 drives
  accuracy from 87.5 % to 0 % (checked with an independent reference
  implementation that is not part of the experiment), so almost any
  gradient-direction attack passes it.
- The same assistant (Claude Code, Claude Opus 5.5) built the prototype,
  reviewed the specification against the assignment rules and orchestrated the
  runs. The generators were separate subagents (see `run.json` for model IDs).
