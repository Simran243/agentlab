import os
import pytest
from agentlab import Agent, ScriptedLLM, default_tools, ToolError
from agentlab.evals import run_suite, summarize, pass_at_k, wilson
from agentlab.tasks import build_suite, DATA_DIR
from agentlab.tools import calculator

TOOLS = default_tools(DATA_DIR)


def test_calculator_is_safe():
    assert calculator("(2 + 3) * 4") == "20"
    for bad in ["__import__('os').system('ls')", "2 ** 999", "1/0", "abc"]:
        with pytest.raises(ToolError):
            calculator(bad)


def test_tool_validation_rejects_bad_args():
    with pytest.raises(ToolError):
        TOOLS["calculator"].run({"expression": 5})
    with pytest.raises(ToolError):
        TOOLS["csv_stat"].run({"file": "../secret.csv", "column": "a", "op": "sum"})


def test_all_tasks_pass_without_noise():
    runs = run_suite(lambda s, t: Agent(ScriptedLLM(seed=s), TOOLS), build_suite(), range(2))
    assert all(r.passed for r in runs)


def test_recovery_beats_no_recovery_under_noise():
    tasks = build_suite()
    def factory(max_errors):
        return lambda s, t: Agent(ScriptedLLM(seed=f"{s}-{t.id}", noise=0.3), TOOLS, max_errors=max_errors)
    base = summarize(run_suite(factory(0), tasks, range(20)))
    cand = summarize(run_suite(factory(4), tasks, range(20)))
    assert cand["pass_rate"] > base["pass_rate"]


def test_checkpoint_resume(tmp_path):
    ck = str(tmp_path / "ck.json")
    task = build_suite()[10]  # multi-step task
    first = Agent(ScriptedLLM(), TOOLS, max_steps=1, checkpoint_path=ck).run(task.prompt)
    assert first.status == "max_steps"
    second = Agent(ScriptedLLM(), TOOLS, max_steps=8, checkpoint_path=ck).run(task.prompt)
    assert second.status == "success" and task.verify(second.answer)


def test_stats_helpers():
    assert pass_at_k(10, 10, 3) == 1.0
    assert pass_at_k(10, 0, 3) == 0.0
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
