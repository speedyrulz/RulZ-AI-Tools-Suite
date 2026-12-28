"""mqo - Model Quantization Optimizer.

Measures, layer by layer, what quantizing a ComfyUI diffusion model to ``int8_convrot``, ``w6a8``
or ``nvfp4`` costs in quality and gains in speed, and writes a mixed-precision ``.safetensors``
file that ComfyUI's stock loader opens. See ``docs/CONTRACTS.md`` and ``docs/LAYOUT.md``.
"""

__version__ = "0.7.0"
SCHEMA = "mqo/1"
