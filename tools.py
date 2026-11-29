"""Tool registry with schema validation. Every tool call is validated before it runs."""
import ast
import csv
import operator
import os
from dataclasses import dataclass
from typing import Callable


class ToolError(Exception):
    """A recoverable error: the agent should see it and can try again."""


@dataclass
class Tool:
    name: str
    description: str
    params: dict  # arg name -> python type
    fn: Callable

    def validate(self, args):
        if not isinstance(args, dict):
            raise ToolError("args must be a JSON object")
        missing = [p for p in self.params if p not in args]
        extra = [a for a in args if a not in self.params]
        if missing:
            raise ToolError(f"missing args: {missing}")
        if extra:
            raise ToolError(f"unexpected args: {extra}")
        for key, typ in self.params.items():
            if not isinstance(args[key], typ):
                raise ToolError(f"arg '{key}' must be {typ.__name__}")

    def run(self, args):
        self.validate(args)
        return self.fn(**args)

    def spec(self):
        params = ", ".join(f"{k}: {t.__name__}" for k, t in self.params.items())
        return f"- {self.name}({params}): {self.description}"


def fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ToolError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError("unsupported expression")


def calculator(expression: str):
    try:
        return fmt(_eval(ast.parse(expression, mode="eval")))
    except ZeroDivisionError:
        raise ToolError("division by zero")
    except SyntaxError:
        raise ToolError("invalid expression syntax")


FACTS = {
    "capital:france": "Paris",
    "capital:india": "New Delhi",
    "capital:japan": "Tokyo",
    "currency:india": "Indian Rupee",
}


def lookup(key: str):
    if key not in FACTS:
        raise ToolError(f"unknown key '{key}'. Known keys: {sorted(FACTS)}")
    return FACTS[key]


def make_csv_stat(data_dir):
    def csv_stat(file: str, column: str, op: str):
        if os.sep in file or ".." in file:
            raise ToolError("file must be a plain file name")
        path = os.path.join(data_dir, file)
        if not os.path.exists(path):
            raise ToolError(f"file not found: {file}")
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or column not in rows[0]:
            raise ToolError(f"unknown column '{column}'. Columns: {list(rows[0]) if rows else []}")
        try:
            vals = [float(r[column]) for r in rows]
        except ValueError:
            raise ToolError(f"column '{column}' is not numeric")
        ops = {"mean": lambda v: sum(v) / len(v), "sum": sum, "max": max, "min": min,
               "count": len}
        if op not in ops:
            raise ToolError(f"unknown op '{op}'. Use one of {sorted(ops)}")
        return fmt(ops[op](vals))
    return csv_stat


def default_tools(data_dir):
    tools = [
        Tool("calculator", "evaluate an arithmetic expression", {"expression": str}, calculator),
        Tool("lookup", "look up a fact by key such as 'capital:france'", {"key": str}, lookup),
        Tool("csv_stat", "compute mean/sum/max/min/count of a numeric CSV column",
             {"file": str, "column": str, "op": str}, make_csv_stat(data_dir)),
    ]
    return {t.name: t for t in tools}
