from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace


def load_tasks():
    path = Path(__file__).with_name("data") / "tasks.json"
    return [SimpleNamespace(**row) for row in json.loads(path.read_text())]


DIRECT_SYSTEM_PROMPT = (
    "You solve small Python programming problems. "
    "Return only the complete Python "
    "solution, with no explanation. The code must "
    "define the function requested by "
    "the problem and pass the supplied assertions."
)

PLAN_THEN_CODE_SYSTEM_PROMPT = (
    "You are one Python programming agent. First "
    "analyze the problem and make a short "
    "implementation plan. When asked to code, "
    "use your plan and return only the complete "
    "Python solution."
)

PLANNER_SYSTEM_PROMPT = (
    "You are the planner in a two-agent Python "
    "team. Produce a short, concrete plan for "
    "solving the problem. Do not write the final code."
)

STRICT_PLANNER = (
    "You are the planner in a two-agent Python "
    "team. Write only a numbered list "
    "of at most five short English sentences. Describe the required behavior, "
    "the algorithm and any important edge cases in plain language. "
    "Never include code, pseudocode, function "
    "signatures, variable assignments, "
    "programming syntax, test cases, backticks or code blocks. "
    "Do not repeat the examples. Stop after the last step."
)

CODER_SYSTEM_PROMPT = (
    "You are the coder in a two-agent Python team. "
    "Use the planner's plan to solve the "
    "problem. Return only the complete executable "
    "Python solution, with no explanation."
)


SYSTEM_PROMPT = DIRECT_SYSTEM_PROMPT


def build_problem_context(task) -> str:
    tests = "\n".join(task.tests)
    return f"Problem:\n{task.prompt}\n\nPublic tests:\n{tests}"


def build_direct_prompt(task) -> str:
    return (
        f"{build_problem_context(task)}\n\nReturn only executable Python code."
    )


def build_planning_prompt(task) -> str:
    return (
        f"{build_problem_context(task)}\n\n"
        "Write a short implementation plan. Mention "
        "the required function behavior and "
        "important edge cases. Do not write the final code."
    )


def build_coding_prompt(task, plan: str) -> str:
    return (
        f"{build_problem_context(task)}\n\n"
        f"Plan:\n{plan.strip()}\n\n"
        "Write the solution now. Return only executable Python code."
    )


_FENCED_BLOCK = re.compile(
    r"```(?:python|py)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL
)


def extract_python(text: str) -> str:
    blocks = [block.strip() for block in _FENCED_BLOCK.findall(text)]
    if blocks:
        return max(blocks, key=len)

    cleaned = text.strip()
    if cleaned.lower().startswith("python\n"):
        cleaned = cleaned.split("\n", 1)[1]
    return cleaned
