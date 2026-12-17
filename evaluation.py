import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from settings import ROOT

os.environ["MBPP_OVERRIDE_PATH"] = str(ROOT / "data/MbppPlus-v0.2.0.jsonl.gz")
os.environ["EVALPLUS_MAX_MEMORY_BYTES"] = "-1"

from evalplus.data import get_mbpp_plus
from evalplus.eval import PASS, untrusted_check
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.gen.util import trusted_exec


def public_inputs(task, name):
    inputs = []
    for test in task["tests"]:
        #read the arguments without running the test
        for node in ast.walk(ast.parse(test)):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == name
            ):
                inputs.append(
                    tuple(ast.literal_eval(arg) for arg in node.args)
                )
    return inputs


def prepare_mbpp_plus(task, problem):
    name = problem["entry_point"]
    #skip inputs the model already saw
    seen = public_inputs(task, name)
    inputs = [
        args for args in problem["plus_input"] if tuple(args) not in seen
    ]
    if not seen or not inputs:
        raise ValueError(f"Check the tests for {name}")

    #run the reference solution for comparison
    reference = problem["prompt"] + problem["canonical_solution"]
    expected, times = trusted_exec(
        reference,
        inputs,
        name,
        record_time=True,
        output_not_none=name in MBPP_OUTPUT_NOT_NONE_TASKS,
    )
    return inputs, name, expected, problem["atol"], times


def check_public(code, task):
    program = "\n".join([code] + task["test_imports"] + task["tests"])
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", program],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0, result.stderr[-8000:]
    except subprocess.TimeoutExpired:
        return False, "Timeout (5 seconds)"


def evaluate(path):
    tasks = {
        t["task_id"]: t
        for t in json.loads((ROOT / "data/tasks.json").read_text())
    }
    problems = get_mbpp_plus()
    extra = {}
    rows = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if "both_passed" in row:
            rows.append(row)
            continue
        number = row["task_id"]
        task = tasks[number]
        code = row["code"]
        row["passed"], row["stderr"] = check_public(code, task)

        #prepare tests once per task
        if number not in extra:
            extra[number] = prepare_mbpp_plus(task, problems[f"Mbpp/{number}"])
        tests = extra[number]
        status, _ = untrusted_check("mbpp", code, *tests, fast_check=True)
        row["hidden_status"] = status
        row["hidden_cases"] = len(tests[0])
        row["both_passed"] = row["passed"] and status == PASS
        rows.append(row)

    output = Path(path).with_suffix(".tmp")
    with output.open("w") as file:
        for row in rows:
            print(json.dumps(row), file=file)
    output.replace(path)
    return rows
