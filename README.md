# Single Agent vs. Agent Team

I used 20 Python tasks to compare three ways of generating code with
Qwen2.5-Coder. In A, the model writes code straight away. In B, it makes
a plan first. In C, a separate chat gets the plan, the task and the public tests.

## Results

[Analysis.ipynb](analysis/Analysis.ipynb) contains the tables and graphs
from my report. 

I saved the model responses in `results/`. For example, `a15.jsonl` contains
all 60 attempts for setup A with the 1.5B model (20 tasks, three seeds each).
In each entry, `passed` means the code passed the public MBPP tests.
`both_passed` means it also passed the extra MBPP+ tests.

## Before you start

I used Python 3.14 on a Mac with Apple Silicon. 
Run these commands once to install the packages and
download the 1.5B model.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps evalplus==0.3.1
python prepare.py 1.5
```

`run.py` executes the code written by the model.
The demo can run on CPU. The longer runs require an Apple GPU (MPS).

## Run the demo

```bash
python run.py demo
```

This runs A, B and C once each on task 14. Open `demo.jsonl` in the
folder printed in the terminal to see the three answers and their scores.

## Run one setup (60 attempts)

```bash
python run.py a15
```

This runs setup A with the 1.5B model on 20 tasks, three times each.
For B or C with the same model and a 1,024-token plan limit, replace
`a15` with `b1024` or `c15_1024`. All options are in [settings.py](settings.py).

## Run the full experiment (840 attempts)

```bash
python prepare.py 3 7
python run.py full
```

The first command downloads the 3B and 7B models. The second runs all
14 configurations, with 60 attempts each.

Each run creates a new folder in `results/`. 