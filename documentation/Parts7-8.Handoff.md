# Parts 7 and 8: handoff for the report writer

## Completed work

Part 7 reuses Cisba's exact logistic-regression contributions and implements a
plain-language interface, with both deterministic explanations and actual local
Qwen LLM generations. Two prompts were tested on eight illustrative examples.
Part 8 investigates calibration, high-confidence errors and unequal deferral across
real age/sex groups, using the baseline plus three private-model noise seeds.

| Deliverable | Location |
|---|---|
| Part 7 implementation and command-line interface | `src/responsible_ai/llm_explainability.py` |
| Part 7 method, commands and qualitative review | `documentation/7.LLMExplainability.md` |
| Initial LLM prompt, evidence and outputs | `results/step7_initial/` |
| Revised LLM prompt, evidence and outputs | `results/step7/` |
| Part 8 implementation | `src/responsible_ai/exploration.py` |
| Part 8 methods and numerical findings | `documentation/8.FreeExploration.md` |
| Part 8 CSVs, metadata and two figures | `results/step8/` |
| Dataset/model URLs, revision and checksums | `results/parts78_provenance.json` |
| Focused correctness tests | `tests/test_parts78.py` |

## Main points to explain

**Part 7:** We know exactly how the logistic model adds up its input contributions.
We asked a small local LLM to explain those facts in plain English. It sometimes
invented or reversed information. A grounded prompt helped but did not eliminate
errors. We preserve both runs and provide a deterministic explanation beside the
experimental LLM draft. Arithmetic fidelity and language fidelity are different.

**Part 8:** Overall confidence looks reasonably calibrated, but this hides group
differences. At confidence >=0.8, the first private run has 2.47% error among
retained predictions for women under 40 versus 10.39% for men aged 40+. The same
rule retains 88.46% versus 46.67% of those groups' predictions. Thus deferral can
create unequal review burdens. Validation-only calibration did not clearly help.

## Validation and limitations

- Four tests pass: exact score/probability reconstruction including unseen
  categories; excluding audit labels from prompts; rejecting remote LLM endpoints;
  calibration-bin boundaries/known Brier values; validation-only fitting checks
  are grouped into the four test methods.
- Both full experiments completed. The baseline accuracy matches the existing
  team result (85.33%), and the first private run matches 85.18%.
- The figures were visually inspected, and the CSV denominators are explicit.
- Qwen's actual generated drafts are retained, including failures. The review
  is assistant-authored, not a human participant study. The prompt comparison
  reuses its eight selected examples and is not an independent benchmark.
- Windows Application Control blocked this machine's project Python executable.
  Execution used the existing bundled Python 3.12.14 with separately installed
  dependencies; versions are recorded in result metadata. The repository's
  Python >=3.13 requirement was not changed. These runs therefore do not certify
  this machine's original `.venv` or constitute a Python 3.13 execution test.
- `uv.lock` includes the optional LLM dependency; normal team reproduction uses
  `uv sync --extra llm`. Model weights and raw data are excluded from Git.

The remaining team task is integrating these methods, results, figures and
limitations into the final report, alongside Parts 1-6. Avoid claiming a new
fairness guarantee, an LLM reliability guarantee, or a clear calibration benefit.
