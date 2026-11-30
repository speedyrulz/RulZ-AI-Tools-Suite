import torch
import os

# RulZ edit: the global torch._dynamo settings made here upstream are left out (they changed every
# torch.compile in the process); compiling stays off unless ENABLE_TORCH_COMPILE=1.

# Get torch.compile flag from environment variable ENABLE_TORCH_COMPILE

enable_torch_compile = os.environ.get("ENABLE_TORCH_COMPILE", "0") == "1"

def compile(function, *args, **kwargs):
    
    if enable_torch_compile:
        try:
            return torch.compile(function, *args, **kwargs)
        except RuntimeError:
            return function

    return function
