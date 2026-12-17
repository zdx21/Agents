import json
import os
import sys
import time

from settings import CACHE, experiments, run_folder

os.environ.update(
    HF_HOME=str(CACHE), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import prompts


def load_model(size, device):
    name = f"Qwen/Qwen2.5-Coder-{size}B-Instruct"
    if not (CACHE / ("models--" + name.replace("/", "--"))).exists():
        raise FileNotFoundError(f"Run prepare.py {size} first")
    tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=CACHE)
    model = AutoModelForCausalLM.from_pretrained(
        name, cache_dir=CACHE, torch_dtype="auto", low_cpu_mem_usage=True
    )
    return tokenizer, model.to(device).eval()


def message(role, text):
    return {"role": role, "content": text}


#only the tokens after the prompt belong to the answer

def generate(agent, messages, seed, limit, phase, logs):
    tokenizer, model = agent
    torch.manual_seed(seed)
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    prompt_length = inputs["input_ids"].shape[-1]
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=limit,
            do_sample=True,
            temperature=0.2,
            pad_token_id=tokenizer.eos_token_id,
        )
    if model.device.type == "mps":
        torch.mps.synchronize()
    seconds = time.perf_counter() - start
    eos = model.generation_config.eos_token_id
    ended = output[0, -1].item() in (eos if isinstance(eos, list) else [eos])
    answer = tokenizer.decode(
        output[0, prompt_length:], skip_special_tokens=True
    ).strip()
    logs.append(
        dict(
            name=phase,
            eos=ended,
            hit_limit=len(output[0]) - prompt_length == limit,
            messages=messages,
            response=answer,
            seed=seed,
            input_tokens=prompt_length,
            output_tokens=len(output[0]) - prompt_length,
            elapsed_seconds=seconds,
        )
    )
    return answer


def direct(task, coder, seed, logs):
    chat = [
        message("system", prompts.DIRECT_SYSTEM_PROMPT),
        message("user", prompts.build_direct_prompt(task)),
    ]
    return generate(coder, chat, seed, 512, "code", logs)


def plan_then_code(task, coder, seed, limit, logs):
    chat = [
        message("system", prompts.PLAN_THEN_CODE_SYSTEM_PROMPT),
        message("user", prompts.build_planning_prompt(task)),
    ]
    plan = generate(coder, chat, seed, limit, "plan", logs)
    conversation = chat + [
        message("assistant", plan),
        message(
            "user",
            "Now write the solution. Return only executable Python code.",
        ),
    ]
    answer = generate(coder, conversation, seed + 1, 512, "code", logs)
    return plan, answer


def planner_and_coder(task, coder, planner, seed, config, logs):
    role = (
        prompts.STRICT_PLANNER
        if config.strict
        else prompts.PLANNER_SYSTEM_PROMPT
    )
    chat = [
        message("system", role),
        message("user", prompts.build_planning_prompt(task)),
    ]
    plan = generate(planner, chat, seed, config.limit, "planner", logs)

    role = prompts.CODER_SYSTEM_PROMPT
    chat = [
        message("system", role),
        message("user", prompts.build_coding_prompt(task, plan)),
    ]
    answer = generate(coder, chat, seed + 1, 512, "coder", logs)
    return plan, answer


def solve(task, setup, coder, planner, seed, config):
    logs = []
    if setup == "A":
        plan = None
        answer = direct(task, coder, seed, logs)
    elif setup == "B":
        plan, answer = plan_then_code(task, coder, seed, config.limit, logs)
    elif setup == "C":
        plan, answer = planner_and_coder(
            task, coder, planner, seed, config, logs
        )
    else:
        raise ValueError(f"Unknown setup {setup}")
    return {
        "plan": plan,
        "raw_response": answer,
        "code": prompts.extract_python(answer),
        "phase_logs": logs,
        "input_tokens": sum(call["input_tokens"] for call in logs),
        "output_tokens": sum(call["output_tokens"] for call in logs),
        "generation_seconds": sum(call["elapsed_seconds"] for call in logs),
    }


def read_results(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def choose_device(config):
    if config.device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("This batch requires an Apple GPU (MPS).")
    return config.device


def remaining_tasks(name, path):
    config = experiments[name]
    tasks = prompts.load_tasks()
    if name == "demo":
        tasks = [task for task in tasks if task.task_id == 14]
    done = {
        (row["run_id"], row["setup_code"], row["task_id"])
        for row in read_results(path)
    }
    for repeat in config.runs:
        for setup in config.setups:
            for task in tasks:
                if (repeat, setup, task.task_id) not in done:
                    yield repeat, setup, task


def run(name, folder):
    config = experiments[name]
    folder.mkdir(exist_ok=True)
    path = folder / (name + ".jsonl")
    jobs = list(remaining_tasks(name, path))
    if not jobs:
        return
    device = choose_device(config)
    coder = load_model(config.coder, device)
    planner = coder
    if config.planner:
        planner = load_model(config.planner, device)

    for index, (repeat, setup, task) in enumerate(jobs, 1):
        seed = 2026 + 10000 * repeat + task.task_id
        row = solve(task, setup, coder, planner, seed, config)
        row.update(
            task_id=task.task_id,
            setup_code=setup,
            seed=seed,
            run_id=repeat,
            model=coder[1].name_or_path,
            planner_model=(
                f"Qwen/Qwen2.5-Coder-{config.planner}B-Instruct"
                if config.planner
                else None
            ),
            max_plan_tokens=config.limit,
            max_new_tokens=512,
            temperature=0.2,
            generation_device=device,
        )
        
        #save each attempt immediately so a stopped batch can resume

        with path.open("a") as out:
            print(json.dumps(row), file=out)
        print(
            f"{name} {index}/{len(jobs)} | {setup} | "
            f"task {task.task_id} | seed {seed}",
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], run_folder())
