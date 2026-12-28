"""Export of a trained LoRA: PEFT folder (written by rulzllm.model.peft_io), GGUF adapter, logits check."""
from .gguf import (ExportError, ExportRefused, LlamaCpp, base_gguf, check_adapter, find_llama_cpp, gguf_tensors,
                   to_gguf, unique_path)

__all__ = ["ExportError", "ExportRefused", "LlamaCpp", "base_gguf", "check_adapter", "find_llama_cpp",
           "gguf_tensors", "logits_check", "to_gguf", "unique_path"]


def __getattr__(name: str):
    if name == "logits_check":  # on first use: it loads numpy, which the WebUI's start has no use for
        from .logits import logits_check
        return logits_check
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
