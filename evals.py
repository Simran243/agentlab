"""Eval harness: runs a task suite in parallel over many seeds, scores with deterministic
verifiers, and reports pass rate with confidence intervals, pass@k, cost and failure types."""
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class EvalRun:
    task_id: str
    kind: str
    seed: int
    passed: bool
    failure: str | None   # None | wrong_answer | max_steps | error_budget
    steps: int
    errors: int


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a pass rate."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def pass_at_k(n, c, k):
    """Unbiased pass@k estimator given c successes out of n runs."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def run_suite(agent_factory, tasks, seeds, workers=8):
    """agent_factory(seed, task) -> Agent. Returns a list of EvalRun."""
    def one(job):
        task, seed = job
        res = agent_factory(seed, task).run(task.prompt, run_id=f"{task.id}-s{seed}")
        ok = res.status == "success" and task.verify(res.answer)
        failure = None if ok else ("wrong_answer" if res.status == "success" else res.status)
        return EvalRun(task.id, task.kind, seed, ok, failure, res.steps, res.errors)

    jobs = [(t, s) for t in tasks for s in seeds]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, jobs))


def summarize(runs, ks=(1, 3)):
    n = len(runs)
    passed = sum(r.passed for r in runs)
    lo, hi = wilson(passed, n)
    by_task = {}
    for r in runs:
        by_task.setdefault(r.task_id, []).append(r.passed)
    out = {
        "runs": n, "pass_rate": passed / n, "ci_low": lo, "ci_high": hi,
        "avg_steps": sum(r.steps for r in runs) / n,
        "avg_errors": sum(r.errors for r in runs) / n,
        "failures": dict(Counter(r.failure for r in runs if r.failure)),
    }
    for k in ks:
        vals = [pass_at_k(len(v), sum(v), k) for v in by_task.values() if len(v) >= k]
        out[f"pass@{k}"] = sum(vals) / len(vals) if vals else float("nan")
    return out


def regression_gate(baseline, candidate, tolerance=0.02):
    """Block a change if the candidate's pass rate is meaningfully worse, or if its
    confidence interval lies entirely below the baseline's point estimate."""
    drop = baseline["pass_rate"] - candidate["pass_rate"]
    significant = candidate["ci_high"] < baseline["pass_rate"]
    ok = not (drop > tolerance or significant)
    return {"ok": ok, "pass_rate_delta": -drop,
            "cost_delta_steps": candidate["avg_steps"] - baseline["avg_steps"]}
