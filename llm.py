"""LLM backends. ScriptedLLM lets the whole system run offline and deterministically,
with controllable failure injection, so the harness itself can be tested."""
import json
import os
import random
import re


class BaseLLM:
    def generate(self, messages):
        raise NotImplementedError


def _good_observations(messages):
    obs = []
    for m in messages:
        for line in m["content"].splitlines():
            hit = re.search(r"OBSERVATION: (.+)", line)
            if hit and not hit.group(1).startswith("ERROR"):
                obs.append(hit.group(1).strip())
    return obs


def _plan(task):
    """Return a list of step functions; each maps observations so far -> (tool, args)."""
    t = task.strip()
    if m := re.fullmatch(r"Compute (.+)", t):
        return [lambda o: ("calculator", {"expression": m.group(1)})]
    if m := re.fullmatch(r"What is the (\w+) of (\w+) in (\S+\.csv)\?", t):
        op, col, f = m.groups()
        return [lambda o: ("csv_stat", {"file": f, "column": col, "op": op})]
    if m := re.fullmatch(r"What is the (capital|currency) of (\w+)\?", t):
        kind, place = m.groups()
        return [lambda o: ("lookup", {"key": f"{kind}:{place.lower()}"})]
    if m := re.fullmatch(r"Add the (\w+) of (\w+) to the (\w+) of (\w+) in (\S+\.csv)", t):
        op1, c1, op2, c2, f = m.groups()
        return [
            lambda o: ("csv_stat", {"file": f, "column": c1, "op": op1}),
            lambda o: ("csv_stat", {"file": f, "column": c2, "op": op2}),
            lambda o: ("calculator", {"expression": f"{o[0]} + {o[1]}"}),
        ]
    return []


class ScriptedLLM(BaseLLM):
    """Follows a fixed plan, but with probability `noise` makes a realistic mistake."""

    def __init__(self, seed=0, noise=0.0):
        self.rng = random.Random(seed)
        self.noise = noise

    def generate(self, messages):
        task = messages[1]["content"].replace("TASK: ", "", 1)
        obs = _good_observations(messages)
        steps = _plan(task)
        if self.rng.random() < self.noise:
            kind = self.rng.choices(
                ["malformed", "unknown_tool", "bad_args", "premature_final"],
                weights=[4, 2, 2, 2])[0]
            if kind == "malformed":
                return "Sure! I will use the calculator to work this out."
            if kind == "unknown_tool":
                return json.dumps({"thought": "search it", "action": "web_search", "args": {"q": task}})
            if kind == "bad_args":
                return json.dumps({"thought": "compute", "action": "calculator", "args": {"expression": 5}})
            return json.dumps({"thought": "I know this", "action": "final_answer",
                               "args": {"answer": str(self.rng.randint(1, 999))}})
        if len(obs) >= len(steps):
            answer = obs[-1] if obs else "unknown"
            return json.dumps({"thought": "done", "action": "final_answer", "args": {"answer": answer}})
        tool, args = steps[len(obs)](obs)
        return json.dumps({"thought": f"step {len(obs) + 1}", "action": tool, "args": args})


class GeminiLLM(BaseLLM):
    """Optional real backend (needs `pip install google-genai` and GEMINI_API_KEY).
    NOTE: written against the public SDK but not exercised in the offline demo."""

    def __init__(self, model="gemini-2.0-flash", api_key=None):
        from google import genai
        self.client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.model = model

    def generate(self, messages):
        text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        return self.client.models.generate_content(model=self.model, contents=text).text
