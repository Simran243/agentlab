"""Compare a no-recovery baseline against an agent with error recovery, across noise levels."""
import os
from agentlab import Agent, ScriptedLLM, default_tools
from agentlab.evals import run_suite, summarize, regression_gate
from agentlab.tasks import build_suite, DATA_DIR

SEEDS = range(20)
NOISE_LEVELS = [0.0, 0.2, 0.4]


def make_factory(noise, max_errors):
    tools = default_tools(DATA_DIR)
    return lambda seed, task: Agent(ScriptedLLM(seed=f"{seed}-{task.id}-{noise}", noise=noise),
                                    tools, max_errors=max_errors)


def main():
    tasks = build_suite()
    lines = ["# Eval report", "",
             f"{len(tasks)} tasks x {len(SEEDS)} seeds per cell. 95% Wilson CI in brackets.", "",
             "| noise | agent | pass rate | pass@1 | pass@3 | avg steps | failures |",
             "|---|---|---|---|---|---|---|"]
    gate_input = {}
    for noise in NOISE_LEVELS:
        for name, max_errors in [("no-recovery", 0), ("recovery", 4)]:
            s = summarize(run_suite(make_factory(noise, max_errors), tasks, SEEDS))
            gate_input[(noise, name)] = s
            lines.append(f"| {noise} | {name} | {s['pass_rate']:.1%} "
                         f"[{s['ci_low']:.1%}, {s['ci_high']:.1%}] | {s['pass@1']:.3f} | "
                         f"{s['pass@3']:.3f} | {s['avg_steps']:.2f} | {s['failures']} |")
    lines += ["", "## Regression gate (candidate = recovery, baseline = no-recovery)", ""]
    for noise in NOISE_LEVELS:
        g = regression_gate(gate_input[(noise, "no-recovery")], gate_input[(noise, "recovery")])
        lines.append(f"- noise {noise}: {'PASS' if g['ok'] else 'BLOCK'} "
                     f"(pass-rate delta {g['pass_rate_delta']:+.1%}, extra steps {g['cost_delta_steps']:+.2f})")
    report = "\n".join(lines)
    print(report)
    with open("report.md", "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
