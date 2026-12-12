---
id: model-files
title: Model files, downloads and links
group: Models
families:
- all
settings:
- model_source
- model_path
- model_arch
- models_dir
- transformer_file
- transformer_file_2
- transformer_link
- text_encoder_file
- vae_file
- tokenizer_path
- model_file_quant
- text_encoder_file_quant
replaces: []
dropped: []
summary: 'Where a model comes from: single ComfyUI-style files or a Hugging Face repo, your own files, a Civitai or Hugging Face link, or an automatic download.'
---
A run needs a diffusion model, a text encoder and a VAE. This page says where they come from and how to give your own. Quantizing them on load is a different job: see [Quantization](topic:quantization).

## Model source

[Model source](setting:model_source) has two values:

- **files** (default): single ComfyUI-style `.safetensors` files.
- **hf**: a Hugging Face repo id or a diffusers folder.

Some families allow only one. LTX-2.5 needs `hf`; `files` is refused. LTX-2.3 takes single files only. Wan 2.2 A14B takes either.

Under **Single files**, any file you leave empty is downloaded for the model you picked. Picking another model puts the target layers and blocks back to that model's defaults.

## Your own files

- [Diffusion model file](setting:transformer_file): a ComfyUI `diffusion_models/*.safetensors` file (bf16, fp8, int8 or nvfp4).
- [Text encoder file](setting:text_encoder_file) and [VAE file](setting:vae_file): the ComfyUI text encoder and VAE files.
- [Tokenizer folder](setting:tokenizer_path): a folder with `tokenizer_config.json`.

All of them download when left empty.

## A link instead of a file

[Or a link (Civitai / Hugging Face)](setting:transformer_link) takes a link to the diffusion model, used instead of a file. It downloads into `models/linked/` when the run starts. For SDXL it is the all-in-one checkpoint.

## Automatic download format

When no file is set, the file in general comes from Comfy-Org's ComfyUI repackage of the model. SDXL is the exception: it downloads Stability AI's all-in-one checkpoint, and its text encoders and VAE default to that file. [Diffusion model download](setting:model_file_quant) and [Text encoder download](setting:text_encoder_file_quant) choose the format. The formats are `int8_convrot` (default, half the size of bf16), `bf16`, and `fp8_scaled`. The choices and the effective default vary by family: `fp8_scaled` is offered by several families (for example Krea 2, FLUX.2 Klein, Ideogram 4 and Wan 2.2), not all, and some families also offer NVFP4 formats. FLUX.2 Klein 9B, for one, defaults to `fp8_scaled`.

## Hugging Face repos

[Custom path or HF repo id](setting:model_path) is for a model not in the list. It can be a local folder with `transformer/`, `text_encoder/` and `vae/`. [Model download folder](setting:models_dir) is where Hugging Face models are downloaded (default `models`). [Model type](setting:model_arch) normally follows the model you pick.

## Family notes

- **Wan 2.2 A14B** has two experts. Under Single files, [Diffusion model file](setting:transformer_file) holds the high-noise expert and [Low-noise expert file](setting:transformer_file_2) the low-noise one. Give both or neither, because the untrained expert still renders its half of every sample. See [Wan 2.2 A14B](topic:wan-2-2-a14b).
- **LTX-2.3** takes the all-in-one `ltx-2.3-22b-dev.safetensors` or the fp8 file. The nvfp4 file is refused. See [LTX-2.3](topic:ltx-2-3).
- **LTX-2.5** needs the gated Hugging Face repo. See [LTX-2.5](topic:ltx-2-5).
