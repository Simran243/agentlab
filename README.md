# agentlab: a small tool-using agent with an eval harness

A compact, fully tested project that shows how an agent is built *and* how you measure
whether a change to it made things better.

## What it contains
- **Agent loop** (`agentlab/agent.py`): plan -> act -> observe -> recover -> stop.
  - Strict JSON action parsing and tool-argument validation
  - Recoverable vs. fatal errors (an error budget decides when to stop and hand back)
  - State checkpointing after every step, and resume from a checkpoint
  - Context compaction: older steps are folded into a summary that keeps results
  - Structured JSONL trace for every step (debugging surface and audit record)
- **Tools** (`agentlab/tools.py`): safe calculator (AST-based, no `eval`), fact lookup, CSV stats.
- **Eval harness** (`agentlab/evals.py`, `tasks.py`):
  - Task suite with deterministic verifiers
  - Parallel runs over many seeds
  - Pass rate with 95% Wilson confidence intervals, pass@k, average steps (cost)
  - Failure taxonomy: `wrong_answer`, `error_budget`, `max_steps`
  - A regression gate that blocks a change if pass rate drops meaningfully
- **Tests** (`tests/`): safety, validation, checkpoint resume, stats helpers, and a check
  that error recovery beats no recovery under noise.

## Run it
```bash
pip install pytest
python -m pytest -q
python run_evals.py      # writes report.md
```

## Results (12 tasks x 20 seeds per row)
See `report.md`. With injected model mistakes (malformed JSON, unknown tool, bad arguments,
premature answers), the recovery agent keeps a far higher pass rate than a no-recovery
baseline (for example ~92% vs ~59% at 20% noise). Recovery fixes format and tool errors but
cannot fix a confident wrong answer, which shows up as `wrong_answer`. That needs
verifiers or a critic step, a natural next experiment.

## Honest limitations
- The demo uses `ScriptedLLM`, a scripted policy with injected failures, so the harness can
  be tested offline and deterministically. The results show harness behaviour, not model quality.
- `GeminiLLM` is a plug-in backend (needs `google-genai` and `GEMINI_API_KEY`). It has not been
  run in this demo, so try it with your own key and expect to adjust the prompt.
- No sandboxing, concurrency control inside a run, or timeouts yet.

## Ideas to extend (good talking points)
1. Run the same suite with real Gemini and compare against the scripted baseline.
2. Add a model-graded rubric for open-ended tasks and measure grader agreement.
3. Add a critic step to catch `wrong_answer` failures, and gate on cost as well as quality.
4. Add trace replay and run-to-run diffing.
