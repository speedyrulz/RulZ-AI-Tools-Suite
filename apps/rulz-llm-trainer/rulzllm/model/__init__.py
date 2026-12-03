"""The model stack of RulZ LLM Trainer (M1 contract 4.2): load (with quantization and the prepared base), LoRA,
PEFT import/export, the memory settings (seam checkpointing, activation offload, kept layers, tiled MLP, block swap)
and the loss head.

    loaded = load(cfg.model, cfg.memory, device, log=log)
    lora = inject_lora(loaded.model, cfg.lora, loaded.info)
    mem = apply_memory(loaded.model, cfg.memory, loaded.info)
    h = hidden_states(loaded.model, input_ids, None)
    loss, n = loss_sum(loaded.model, loaded.info, h, labels)
    save_peft(lora, loaded.info, cfg.model.path, out_dir)
"""
from .load import Loaded, LoadError, ModelInfo, load
from .lora import LoraEmbedding, LoraLinear, LoraSet, inject_lora, lora_scale
from .loss import hidden_states, loss_sum
from .memory import MemoryState, apply_memory, calibrate, set_kept_blocks, shrink_kept_blocks
from .peft_io import load_peft, save_peft
from .prepared import PreparedBaseError

__all__ = [
    "Loaded", "LoadError", "ModelInfo", "load",
    "LoraEmbedding", "LoraLinear", "LoraSet", "inject_lora", "lora_scale",
    "hidden_states", "loss_sum",
    "MemoryState", "apply_memory", "calibrate", "set_kept_blocks", "shrink_kept_blocks",
    "load_peft", "save_peft",
    "PreparedBaseError",
]
