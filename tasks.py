"""Task suite. Each task has a prompt and a deterministic verifier computed from the data."""
import csv
import os
from dataclasses import dataclass
from typing import Callable

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


@dataclass
class Task:
    id: str
    kind: str
    prompt: str
    verify: Callable[[str], bool]


def _close(expected):
    def check(answer):
        try:
            return abs(float(answer) - expected) < 1e-3
        except (TypeError, ValueError):
            return False
    return check


def _exact(expected):
    return lambda answer: (answer or "").strip().lower() == expected.lower()


def _col(name):
    with open(os.path.join(DATA_DIR, "sales.csv")) as f:
        return [float(r[name]) for r in csv.DictReader(f)]


def build_suite():
    units, revenue = _col("units"), _col("revenue")
    mean = lambda v: sum(v) / len(v)
    return [
        Task("calc-1", "calc", "Compute (12 + 8) * 3 - 4 / 2", _close((12 + 8) * 3 - 4 / 2)),
        Task("calc-2", "calc", "Compute 2 ** 8 + 15 % 4", _close(2 ** 8 + 15 % 4)),
        Task("calc-3", "calc", "Compute -(7 + 3) * 2.5", _close(-(7 + 3) * 2.5)),
        Task("calc-4", "calc", "Compute 1000 / 8 / 5", _close(1000 / 8 / 5)),
        Task("csv-1", "csv", "What is the mean of units in sales.csv?", _close(mean(units))),
        Task("csv-2", "csv", "What is the sum of revenue in sales.csv?", _close(sum(revenue))),
        Task("csv-3", "csv", "What is the max of units in sales.csv?", _close(max(units))),
        Task("csv-4", "csv", "What is the min of revenue in sales.csv?", _close(min(revenue))),
        Task("fact-1", "lookup", "What is the capital of France?", _exact("Paris")),
        Task("fact-2", "lookup", "What is the currency of India?", _exact("Indian Rupee")),
        Task("multi-1", "multi", "Add the mean of units to the sum of revenue in sales.csv",
             _close(mean(units) + sum(revenue))),
        Task("multi-2", "multi", "Add the max of units to the min of revenue in sales.csv",
             _close(max(units) + min(revenue))),
    ]
