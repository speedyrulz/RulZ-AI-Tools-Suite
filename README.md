# RulZ Music Trainer

RulZ Music Trainer is a LoRA trainer for music and audio models. It is a sister app of RulZ AI Trainer and carries its own copies of the model-agnostic modules it shares with it, so it installs and runs on its own.

Status: in development, milestone M1, nothing released yet.

## Run the tests

From this folder:

```
python -m pytest tests -q
```

The tests run on the CPU. The copied-module drift test checks that the modules under `rulzmusic/common/` still match the RulZ AI Trainer files they were copied from.
