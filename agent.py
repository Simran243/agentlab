"""Agent loop: plan -> act -> observe -> recover -> stop, with checkpointing and
context compaction. Every step emits a structured trace event."""
import json
import os
import re
import time
from dataclasses import dataclass, field

from .tools import ToolError

SYSTEM = """You are a tool-using agent. Reply with ONE JSON object only:
{{"thought": "...", "action": "<tool name or final_answer>", "args": {{...}}}}
Use action "final_answer" with args {{"answer": "<value>"}} when finished.
Tools:
{tools}"""


class ParseError(Exception):
    pass


def parse_action(raw):
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        raise ParseError("response was not valid JSON")
    if not isinstance(obj, dict) or "action" not in obj or "args" not in obj:
        raise ParseError("JSON must contain 'action' and 'args'")
    return obj


@dataclass
class RunResult:
    run_id: str
    status: str            # success | max_steps | error_budget
    answer: str | None
    steps: int
    tool_calls: int
    errors: int
    trace: list = field(default_factory=list)


class Agent:
    def __init__(self, llm, tools, max_steps=8, max_errors=3, keep_last=2,
                 trace_path=None, checkpoint_path=None):
        self.llm, self.tools = llm, tools
        self.max_steps, self.max_errors, self.keep_last = max_steps, max_errors, keep_last
        self.trace_path, self.checkpoint_path = trace_path, checkpoint_path

    # ---- state, checkpointing, compaction ----
    def _new_state(self, task):
        return {"task": task, "summary": [], "history": [], "steps": 0,
                "tool_calls": 0, "errors": 0}

    def _save(self, state):
        if self.checkpoint_path:
            with open(self.checkpoint_path, "w") as f:
                json.dump(state, f)

    def _load(self):
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            with open(self.checkpoint_path) as f:
                return json.load(f)

    def _compact(self, state):
        """Keep the last N (action, observation) pairs verbatim; fold older ones into
        a summary that preserves successful results."""
        h = state["history"]
        while len(h) > self.keep_last * 2:
            old_action, old_obs = h.pop(0), h.pop(0)
            if not old_obs["content"].startswith("OBSERVATION: ERROR"):
                state["summary"].append(f"[earlier] {old_obs['content']}")

    def _messages(self, state):
        sys_msg = SYSTEM.format(tools="\n".join(t.spec() for t in self.tools.values()))
        msgs = [{"role": "system", "content": sys_msg},
                {"role": "user", "content": f"TASK: {state['task']}"}]
        if state["summary"]:
            msgs.append({"role": "user", "content": "SUMMARY OF EARLIER STEPS:\n" + "\n".join(state["summary"])})
        return msgs + state["history"]

    # ---- tracing ----
    def _emit(self, trace, run_id, step, kind, **payload):
        event = {"ts": round(time.time(), 3), "run_id": run_id, "step": step, "type": kind, **payload}
        trace.append(event)
        if self.trace_path:
            with open(self.trace_path, "a") as f:
                f.write(json.dumps(event) + "\n")

    # ---- main loop ----
    def run(self, task, run_id="run"):
        state = self._load() or self._new_state(task)
        trace, answer, status = [], None, "max_steps"
        while state["steps"] < self.max_steps:
            raw = self.llm.generate(self._messages(state))
            state["steps"] += 1
            step = state["steps"]
            self._emit(trace, run_id, step, "llm_output", raw=raw)
            state["history"].append({"role": "assistant", "content": raw})
            feedback = None
            try:
                action = parse_action(raw)
                name, args = action["action"], action["args"]
                if name == "final_answer":
                    answer = str(args.get("answer", ""))
                    status = "success"
                    self._emit(trace, run_id, step, "final", answer=answer)
                    break
                tool = self.tools.get(name)
                if tool is None:
                    raise ToolError(f"unknown tool '{name}'. Available: {sorted(self.tools)}")
                state["tool_calls"] += 1
                result = tool.run(args)
                self._emit(trace, run_id, step, "tool_ok", tool=name, args=args, result=result)
                feedback = f"OBSERVATION: {result}"
            except (ParseError, ToolError) as e:
                state["errors"] += 1
                self._emit(trace, run_id, step, "error", error_type=type(e).__name__, message=str(e))
                feedback = f"OBSERVATION: ERROR: {e}. Fix it and reply with valid JSON."
                if state["errors"] > self.max_errors:
                    status = "error_budget"
                    state["history"].append({"role": "user", "content": feedback})
                    self._save(state)
                    break
            state["history"].append({"role": "user", "content": feedback})
            self._compact(state)
            self._save(state)
        return RunResult(run_id, status, answer, state["steps"], state["tool_calls"],
                         state["errors"], trace)
