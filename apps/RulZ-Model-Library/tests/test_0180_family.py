"""0.18.0: base model and kind. family.py (what a text names, the order of the sources), the layer rules and rz_ keys of
headers.compact(), the one re-read after the update, overrides.json and what the Library makes of it all.

LAYERS below holds a few layer names and shapes of real public files each, cut down to what decides: no weights."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

from rulz_model_library import backups, family, headers, inbox, notes, overrides, scan, service, sources, wsl
from rulz_model_library import workflows
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.overrides import OverridesStore
from rulz_model_library.service import Library

from test_0170_repair import lab  # noqa: F401

ARCHS_PY = Path(__file__).resolve().parents[2] / 'RulzTrainer' / 'rulztrainer' / 'archs.py'
POSIX = not sys.platform.startswith('win')
A, B, C = 'a' * 64, 'b' * 64, 'c' * 64

LAYERS = [
    ('sd15', 'SD 1.5', {
        'model.diffusion_model.input_blocks.0.0.weight': [320, 4, 3, 3],
        'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight': [320, 768],
        'model.diffusion_model.out.2.weight': [4, 320, 3, 3]}),
    ('sd21', 'SD 2.x', {
        'model.diffusion_model.input_blocks.0.0.weight': [320, 4, 3, 3],
        'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight': [320, 1024],
        'model.diffusion_model.out.2.weight': [4, 320, 3, 3]}),
    ('sdxl_base', 'SDXL', {
        'model.diffusion_model.input_blocks.0.0.weight': [320, 4, 3, 3],
        'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight': [640, 2048],
        'model.diffusion_model.label_emb.0.0.weight': [1280, 2816],
        'model.diffusion_model.out.2.weight': [4, 320, 3, 3]}),
    ('sdxl_unet_diffusers', 'SDXL', {
        'add_embedding.linear_1.weight': [1280, 2816], 'conv_in.weight': [320, 4, 3, 3],
        'conv_out.weight': [4, 320, 3, 3],
        'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight': [640, 2048]}),
    ('sd35_large', 'SD 3.5 Large', {
        'model.diffusion_model.x_embedder.proj.weight': [2432, 16, 2, 2],
        'model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight': [7296, 2432]}),
    ('sd35_medium_aio', 'SD 3.5 Medium', {
        'model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight': [4608, 1536],
        'model.diffusion_model.joint_blocks.0.x_block.attn2.qkv.weight': [4608, 1536],
        'model.diffusion_model.x_embedder.proj.weight': [1536, 16, 2, 2]}),
    ('hunyuan_t2v', 'Hunyuan Video', {
        'model.model.img_in.proj.weight': [3072, 16, 1, 2, 2],
        'model.model.txt_in.individual_token_refiner.blocks.0.self_attn.qkv.weight': [9216, 3072]}),
    ('hunyuan_i2v', 'Hunyuan Video', {
        'double_blocks.0.img_attn_qkv.weight': [9216, 3072], 'img_in.proj.weight': [3072, 16, 1, 2, 2]}),
    ('chroma1_hd', 'Chroma', {
        'distilled_guidance_layer.in_proj.weight': [5120, 64], 'double_blocks.0.img_attn.qkv.weight': [9216, 3072],
        'txt_in.weight': [3072, 4096]}),
    ('flux1_dev', 'FLUX.1', {
        'double_blocks.0.img_attn.qkv.weight': [9216, 3072], 'double_blocks.18.img_attn.qkv.weight': [9216, 3072],
        'img_in.weight': [3072, 64], 'single_blocks.37.linear1.weight': [21504, 3072], 'txt_in.weight': [3072, 4096],
        'vector_in.in_layer.weight': [3072, 768]}),
    ('flux1_kontext', 'FLUX.1', {
        'double_blocks.0.img_attn.qkv.weight': [9216, 3072], 'double_blocks.18.img_attn.qkv.weight': [9216, 3072],
        'img_in.weight': [3072, 64], 'single_blocks.37.linear1.weight': [21504, 3072], 'txt_in.weight': [3072, 4096],
        'vector_in.in_layer.weight': [3072, 768]}),
    ('flux1_schnell_aio', 'FLUX.1', {
        'model.diffusion_model.double_blocks.0.img_attn.qkv.weight': [9216, 3072],
        'model.diffusion_model.double_blocks.18.img_attn.qkv.weight': [9216, 3072],
        'model.diffusion_model.img_in.weight': [3072, 64],
        'model.diffusion_model.single_blocks.37.linear1.weight': [21504, 3072],
        'model.diffusion_model.txt_in.weight': [3072, 4096],
        'model.diffusion_model.vector_in.in_layer.weight': [3072, 768]}),
    ('flux1_canny', 'FLUX.1', {
        'double_blocks.0.img_attn.qkv.weight': [9216, 3072], 'double_blocks.18.img_attn.qkv.weight': [9216, 3072],
        'img_in.weight': [3072, 128], 'single_blocks.37.linear1.weight': [21504, 3072], 'txt_in.weight': [3072, 4096],
        'vector_in.in_layer.weight': [3072, 768]}),
    ('flux1_fill', 'FLUX.1 Fill', {
        'double_blocks.0.img_attn.qkv.weight': [9216, 3072], 'double_blocks.18.img_attn.qkv.weight': [9216, 3072],
        'img_in.weight': [3072, 384], 'single_blocks.37.linear1.weight': [21504, 3072], 'txt_in.weight': [3072, 4096],
        'vector_in.in_layer.weight': [3072, 768]}),
    ('flux2_dev', 'FLUX.2 dev', {
        'double_blocks.0.img_attn.qkv.weight': [18432, 6144], 'double_stream_modulation_img.lin.weight': [36864, 6144],
        'txt_in.weight': [6144, 15360]}),
    ('klein9b', 'FLUX.2 Klein 9B', {
        'double_blocks.0.img_attn.qkv.weight': [12288, 4096], 'double_stream_modulation_img.lin.weight': [24576, 4096],
        'txt_in.weight': [4096, 12288]}),
    ('klein4b', 'FLUX.2 Klein 4B', {
        'double_blocks.0.img_attn.qkv.weight': [9216, 3072], 'double_stream_modulation_img.lin.weight': [18432, 3072],
        'txt_in.weight': [3072, 7680]}),
    ('hidream_i1', 'HiDream', {
        'caption_projection.0.linear.weight': [2560, 4096],
        'double_stream_blocks.0.block.attn1.to_q_t.weight': [2560, 2560]}),
    ('wan21_t2v_1_3b', 'Wan 2.1 1.3B', {
        'model.diffusion_model.blocks.0.cross_attn.k.weight': [1536, 1536],
        'model.diffusion_model.blocks.0.self_attn.q.weight': [1536, 1536],
        'model.diffusion_model.patch_embedding.weight': [1536, 16, 1, 2, 2],
        'model.diffusion_model.text_embedding.0.weight': [1536, 4096]}),
    ('wan21_t2v_14b', 'Wan 14B T2V', {
        'patch_embedding.weight': [5120, 16, 1, 2, 2], 'blocks.0.cross_attn.k.weight': [5120, 5120],
        'blocks.0.self_attn.q.weight': [5120, 5120], 'text_embedding.0.weight': [5120, 4096]}),
    ('wan21_i2v_14b', 'Wan 2.1 14B I2V', {
        'patch_embedding.weight': [5120, 36, 1, 2, 2], 'blocks.0.cross_attn.k.weight': [5120, 5120],
        'blocks.0.self_attn.q.weight': [5120, 5120], 'img_emb.proj.1.weight': [1280, 1280],
        'text_embedding.0.weight': [5120, 4096]}),
    ('wan22_5b', 'Wan 2.2 5B', {
        'blocks.0.cross_attn.k.weight': [3072, 3072], 'blocks.0.self_attn.q.weight': [3072, 3072],
        'patch_embedding.weight': [3072, 48, 1, 2, 2], 'text_embedding.0.weight': [3072, 4096]}),
    ('wan22_t2v_high', 'Wan 14B T2V', {
        'patch_embedding.weight': [5120, 16, 1, 2, 2], 'blocks.0.cross_attn.k.weight': [5120, 5120],
        'blocks.0.self_attn.q.weight': [5120, 5120], 'text_embedding.0.weight': [5120, 4096]}),
    ('wan22_i2v_high', 'Wan 2.2 14B I2V', {
        'patch_embedding.weight': [5120, 36, 1, 2, 2], 'blocks.0.cross_attn.k.weight': [5120, 5120],
        'blocks.0.self_attn.q.weight': [5120, 5120], 'text_embedding.0.weight': [5120, 4096]}),
    ('qwen_image', 'Qwen-Image', {
        'img_in.weight': [3072, 64], 'transformer_blocks.0.img_mod.1.weight': [18432, 3072],
        'txt_in.weight': [3072, 3584], 'txt_norm.weight': [3584]}),
    ('qwen21', 'Qwen-Image 2.1', {
        'modulation.1.weight': [16384, 4096], 'transformer_blocks.0.img_mlp.gate_up.weight': [24576, 4096],
        'txt_in.in_layer.weight': [4096, 4096]}),
    ('zimage_turbo', 'Z-Image', {
        'cap_embedder.0.weight': [2560], 'cap_pad_token': [1, 3840], 'layers.0.attention.out.weight': [3840, 3840],
        'noise_refiner.0.attention.qkv.weight': [11520, 3840]}),
    ('lumina2_aio', 'Lumina 2', {
        'model.diffusion_model.cap_embedder.0.weight': [2304],
        'model.diffusion_model.layers.0.attention.out.weight': [2304, 2304],
        'model.diffusion_model.noise_refiner.0.attention.qkv.weight': [3840, 2304]}),
    ('anima', 'Anima', {
        'net.blocks.0.adaln_modulation_cross_attn.1.weight': [256, 2048],
        'net.llm_adapter.blocks.0.cross_attn.q_proj.weight': [1024, 1024]}),
    ('cosmos_2b', 'Cosmos Predict2', {
        'net.blocks.0.adaln_modulation_cross_attn.1.weight': [256, 2048], 'net.x_embedder.proj.1.weight': [2048, 68]}),
    ('krea2', 'Krea 2', {
        'txtfusion.projector.weight': [1, 12]}),
    ('moss', 'MOSS-Image', {
        'shared_block_modulation.weight': [18432, 3072], 'text_embedder.blocks.0.qkv.weight': [9216, 3072]}),
    ('fibo2', 'FIBO 2.0', {
        'perceiver.latent_queries': [512, 3584]}),
    ('ideogram4', 'Ideogram 4', {
        'embed_image_indicator.weight': [2, 4608], 'llm_cond_proj.weight': [4608, 53248]}),
    ('h3', 'MiniMax H3', {
        'audio_patch_proj.weight': [5376, 32], 'condition_proj.weight': [5376, 5120],
        'video_patch_proj.weight': [5376, 96], 'adaln_t_table': [1025, 8]}),
    ('h3_full', 'MiniMax H3', {
        'audio_patch_proj.weight': [5376, 32], 'condition_proj.weight': [5376, 5120],
        'video_patch_proj.weight': [5376, 96], 'time_embedder.proj_out.weight': [2688, 5376]}),
    ('ltx_2b', 'LTX-Video 2B', {
        'model.diffusion_model.adaln_single.linear.weight': [12288, 2048],
        'model.diffusion_model.patchify_proj.weight': [2048, 128],
        'model.diffusion_model.transformer_blocks.0.attn2.to_k.weight': [2048, 2048]}),
    ('ltx_13b', 'LTX-Video 13B', {
        'model.diffusion_model.adaln_single.linear.weight': [24576, 4096],
        'model.diffusion_model.patchify_proj.weight': [4096, 128],
        'model.diffusion_model.transformer_blocks.0.attn2.to_k.weight': [4096, 4096]}),
    ('ltx2_19b', 'LTX-2', {
        'model.diffusion_model.adaln_single.linear.weight': [24576, 4096],
        'model.diffusion_model.audio_patchify_proj.weight': [2048, 128],
        'model.diffusion_model.patchify_proj.weight': [4096, 128],
        'model.diffusion_model.transformer_blocks.0.attn2.to_k.weight': [4096, 4096]}),
    ('ltx23', 'LTX-2.3', {
        'model.diffusion_model.adaln_single.linear.weight': [36864, 4096],
        'model.diffusion_model.audio_patchify_proj.weight': [2048, 128],
        'model.diffusion_model.patchify_proj.weight': [4096, 128],
        'model.diffusion_model.prompt_adaln_single.linear.weight': [8192, 4096],
        'model.diffusion_model.transformer_blocks.0.attn2.to_k.weight': [4096, 4096]}),
    ('ltx25', 'LTX-2.5', {
        'model.diffusion_model.adaln_single.linear.weight': [36864, 4096],
        'model.diffusion_model.audio_patchify_proj.weight': [2048, 128],
        'model.diffusion_model.keyframes_abs_pos_embedding': [1, 4096],
        'model.diffusion_model.patchify_proj.weight': [4096, 128],
        'model.diffusion_model.transformer_blocks.0.attn2.to_k.weight': [4096, 4096]}),
    ('L_sd15_lcm', 'SD 1.5', {
        'lora_unet_up_blocks_3_attentions_2_transformer_blocks_0_attn2_to_k.lora_down.weight': [64, 768]}),
    ('L_sdxl_lcm', 'SDXL', {
        'lora_unet_up_blocks_1_attentions_2_transformer_blocks_1_attn2_to_k.lora_down.weight': [64, 2048]}),
    ('L_sdxl_pixel', 'SDXL', {
        'lora_unet_output_blocks_5_1_transformer_blocks_1_attn2_to_k.lora_down.weight': [32, 2048]}),
    ('L_sd35_a', 'SD 3.5 Large', {
        'transformer.transformer_blocks.37.attn.to_k.lora_A.weight': [16, 2432]}),
    ('L_sd35_b', 'SD 3.5 Large', {
        'lora_unet_joint_blocks_37_x_block_attn_qkv.lora_down.weight': [32, 2432]}),
    ('L_flux_kohya', 'FLUX.1', {
        'lora_unet_single_blocks_37_linear1.lora_down.weight': [2, 3072],
        'lora_unet_single_blocks_37_modulation_lin.lora_up.weight': [9216, 2]}),
    ('L_flux_hyper', 'FLUX.1', {
        'transformer.single_transformer_blocks.37.proj_out.lora_B.weight': [3072, 64],
        'transformer.transformer_blocks.18.attn.to_v.lora_A.weight': [64, 3072],
        'transformer.transformer_blocks.18.norm1.linear.lora_B.weight': [18432, 64]}),
    ('L_flux_depth', 'FLUX.1', {
        'single_blocks.37.linear1.lora_A.weight': [128, 3072], 'txt_in.lora_A.weight': [128, 4096],
        'double_blocks.0.img_mod.lin.lora_A.weight': [128, 3072]}),
    ('L_flux2_ai', 'FLUX.2 dev', {
        'diffusion_model.single_blocks.47.linear1.lora_A.weight': [32, 6144]}),
    ('L_flux2_turbo_comfy', 'FLUX.2 dev', {
        'diffusion_model.single_blocks.47.linear1.lora_A.weight': [256, 6144]}),
    ('L_klein9b', 'FLUX.2 Klein 9B', {
        'diffusion_model.single_blocks.23.linear1.lora_A.weight': [16, 4096],
        'diffusion_model.single_blocks.23.linear1.lora_B.weight': [36864, 16]}),
    ('L_klein9b_tryoff', 'FLUX.2 Klein 9B', {
        'transformer.single_transformer_blocks.23.attn.to_qkv_mlp_proj.lora_B.weight': [36864, 16],
        'transformer.transformer_blocks.7.attn.to_v.lora_A.weight': [16, 4096]}),
    ('L_klein4b_comfy', 'FLUX.2 Klein 4B', {
        'lora_unet_single_blocks_19_linear1.lora_down.weight': [32, 3072],
        'lora_unet_single_blocks_19_linear1.lora_up.weight': [27648, 32]}),
    ('L_klein4b_diff', 'FLUX.2 Klein 4B', {
        'transformer.single_transformer_blocks.19.attn.to_qkv_mlp_proj.lora_B.weight': [27648, 64],
        'transformer.transformer_blocks.4.attn.to_v.lora_A.weight': [64, 3072]}),
    ('L_hunyuan', 'Hunyuan Video', {
        'transformer.context_embedder.token_refiner.refiner_blocks.1.attn.to_v.lora_B.weight': [3072, 128],
        'transformer.transformer_blocks.19.attn.to_q.lora_A.weight': [128, 3072]}),
    ('L_hidream', 'HiDream', {
        'lycoris_double_stream_blocks_15_block_attn1_to_q_t.lokr_w2': [160, 160]}),
    ('L_wan21_1_3b', 'Wan 2.1 1.3B', {
        'diffusion_model.blocks.29.cross_attn.k.lora_B.weight': [1536, 16],
        'diffusion_model.blocks.29.self_attn.q.lora_A.weight': [16, 1536]}),
    ('L_wan21_14b', 'Wan 14B', {
        'diffusion_model.blocks.39.cross_attn.k.lora_B.weight': [5120, 32],
        'diffusion_model.blocks.39.self_attn.q.lora_A.weight': [32, 5120]}),
    ('L_wan21_i2v', 'Wan 2.1 14B I2V', {
        'diffusion_model.blocks.39.cross_attn.k_img.lora_B.weight': [5120, 32],
        'diffusion_model.blocks.39.self_attn.q.lora_A.weight': [32, 5120]}),
    ('L_wan22_5b', 'Wan 2.2 5B', {
        'diffusion_model.blocks.29.cross_attn.k.lora_B.weight': [3072, 32],
        'diffusion_model.blocks.29.self_attn.q.lora_A.weight': [32, 3072]}),
    ('L_wan22_light', 'Wan 14B', {
        'diffusion_model.blocks.39.cross_attn.k.lora_up.weight': [5120, 64],
        'diffusion_model.blocks.39.self_attn.q.lora_down.weight': [64, 5120]}),
    ('L_zimage', 'Z-Image', {
        'diffusion_model.layers.29.attention.to_k.lora_A.weight': [32, 3840]}),
    ('L_krea2', 'Krea 2', {
        'transformer.text_fusion.refiner_blocks.1.ff.up.lora_B.weight': [6912, 32]}),
    ('L_qwen_ai', 'Qwen-Image', {
        'transformer.transformer_blocks.59.attn.to_k.lora.down.weight': [64, 3072]}),
    ('L_qwen_light', 'Qwen-Image', {
        'transformer_blocks.59.attn.to_k.lora_down.weight': [64, 3072]}),
    ('L_ltx2', 'LTX-2.x', {
        'diffusion_model.transformer_blocks.47.attn1.to_k.lora_A.weight': [384, 4096],
        'diffusion_model.transformer_blocks.47.video_to_audio_attn.to_v.lora_B.weight': [2048, 384]}),
    ('sdxl_refiner', '', {
        'model.diffusion_model.input_blocks.0.0.weight': [384, 4, 3, 3],
        'model.diffusion_model.out.2.weight': [4, 384, 3, 3], 'conditioner.embedders.0.model.ln_final.bias': [1280],
        'conditioner.embedders.0.model.ln_final.weight': [1280], 'conditioner.embedders.0.model.logit_scale': []}),
    ('wan22_animate', '', {
        'motion_encoder.enc.net_app.convs.7.conv1.0.weight': [512, 512, 3, 3],
        'motion_encoder.enc.net_app.convs.7.conv1.1.bias': [1, 512, 1, 1],
        'motion_encoder.enc.net_app.convs.7.conv2.0.kernel': [4, 4],
        'motion_encoder.enc.net_app.convs.7.conv2.1.weight': [512, 512, 3, 3],
        'motion_encoder.enc.net_app.convs.7.conv2.2.bias': [1, 512, 1, 1],
        'motion_encoder.enc.net_app.convs.7.skip.0.kernel': [4, 4],
        'motion_encoder.enc.net_app.convs.7.skip.1.weight': [512, 512, 1, 1],
        'motion_encoder.enc.net_app.convs.8.weight': [512, 512, 4, 4]}),
    ('wan22_s2v', '', {
        'audio_injector.injector_adain_layers.2.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.3.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.4.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.5.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.6.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.7.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.8.linear.weight': [10240, 5120],
        'audio_injector.injector_adain_layers.9.linear.weight': [10240, 5120]}),
    ('N_kolors_unet', '', {
        'add_embedding.linear_1.weight': [1280, 5632], 'conv_in.weight': [320, 4, 3, 3],
        'conv_out.weight': [4, 320, 3, 3], 'add_embedding.linear_1.bias': [1280],
        'add_embedding.linear_2.bias': [1280]}),
    ('N_cn_flux', '', {
        'double_blocks.0.img_attn.qkv.weight': [9216, 3072], 'txt_in.weight': [3072, 4096],
        'vector_in.in_layer.weight': [3072, 768], 'controlnet_blocks.0.bias': [3072],
        'controlnet_blocks.0.weight': [3072, 3072], 'controlnet_blocks.1.bias': [3072]}),
    ('N_cn_sd15', '', {
        'input_blocks.0.0.weight': [320, 4, 3, 3], 'input_blocks.0.0.bias': [320],
        'input_blocks.1.0.emb_layers.1.bias': [320]}),
    ('N_cn_zimage', '', {
        'control_all_x_embedder.2-1.bias': [3840], 'control_all_x_embedder.2-1.weight': [3840, 64],
        'control_layers.0.adaLN_modulation.0.bias': [15360]}),
    ('N_auraflow', '', {
        'model.cond_seq_linear.weight': [3072, 2048], 'model.double_layers.0.attn.w1k.weight': [3072, 3072],
        'model.double_layers.0.attn.w1o.weight': [3072, 3072]}),
    ('N_te_t5', '', {
        'encoder.block.0.layer.0.SelfAttention.k.weight': [4096, 4096],
        'encoder.block.0.layer.0.SelfAttention.o.weight': [4096, 4096],
        'encoder.block.0.layer.0.SelfAttention.q.weight': [4096, 4096]}),
    ('N_vae_flux2', '', {
        'bn.num_batches_tracked': [], 'bn.running_mean': [128], 'bn.running_var': [128]}),
    ('L_chroma', '', {
        'diffusion_model.single_blocks.37.linear1.lora_A.weight': [32, 3072],
        'diffusion_model.single_blocks.37.linear1.lora_B.weight': [21504, 32],
        'diffusion_model.single_blocks.37.linear2.lora_A.weight': [32, 15360],
        'diffusion_model.single_blocks.37.linear2.lora_B.weight': [3072, 32],
        'diffusion_model.double_blocks.18.img_attn.proj.lora_A.weight': [32, 3072],
        'diffusion_model.double_blocks.18.img_attn.proj.lora_B.weight': [3072, 32],
        'diffusion_model.double_blocks.18.img_attn.qkv.lora_A.weight': [32, 3072],
        'diffusion_model.double_blocks.18.img_attn.qkv.lora_B.weight': [9216, 32]}),
    ('L_anima', '', {
        'diffusion_model.blocks.27.adaln_modulation_cross_attn.1.lora_A.weight': [16, 2048],
        'diffusion_model.blocks.27.adaln_modulation_cross_attn.1.lora_B.weight': [256, 16],
        'diffusion_model.blocks.27.adaln_modulation_cross_attn.2.lora_A.weight': [16, 256],
        'diffusion_model.blocks.27.adaln_modulation_cross_attn.2.lora_B.weight': [6144, 16],
        'diffusion_model.blocks.27.adaln_modulation_mlp.1.lora_A.weight': [16, 2048],
        'diffusion_model.blocks.27.adaln_modulation_mlp.1.lora_B.weight': [256, 16],
        'diffusion_model.blocks.27.adaln_modulation_mlp.2.lora_A.weight': [16, 256],
        'diffusion_model.blocks.27.adaln_modulation_mlp.2.lora_B.weight': [6144, 16]}),
    ('L_ltxv13b', '', {
        'diffusion_model.transformer_blocks.47.attn1.to_k.lora_A.weight': [128, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_k.lora_B.weight': [4096, 128],
        'diffusion_model.transformer_blocks.47.attn1.to_out.0.lora_A.weight': [128, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_out.0.lora_B.weight': [4096, 128],
        'diffusion_model.transformer_blocks.47.attn1.to_q.lora_A.weight': [128, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_q.lora_B.weight': [4096, 128],
        'diffusion_model.transformer_blocks.47.attn1.to_v.lora_A.weight': [128, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_v.lora_B.weight': [4096, 128]}),
    ('L_ltx23', '', {
        'diffusion_model.transformer_blocks.47.attn1.to_k.lora_A.weight': [16, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_k.lora_B.weight': [4096, 16],
        'diffusion_model.transformer_blocks.47.attn1.to_out.0.lora_A.weight': [16, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_out.0.lora_B.weight': [4096, 16],
        'diffusion_model.transformer_blocks.47.attn1.to_q.lora_A.weight': [16, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_q.lora_B.weight': [4096, 16],
        'diffusion_model.transformer_blocks.47.attn1.to_v.lora_A.weight': [16, 4096],
        'diffusion_model.transformer_blocks.47.attn1.to_v.lora_B.weight': [4096, 16]}),
    ('L_flux_lokr', '', {
        'lycoris_single_transformer_blocks_37_attn_to_k.lokr_w1': [16, 16],
        'lycoris_single_transformer_blocks_37_attn_to_k.lokr_w2': [192, 192],
        'lycoris_single_transformer_blocks_37_attn_to_q.lokr_w1': [16, 16],
        'lycoris_single_transformer_blocks_37_attn_to_q.lokr_w2': [192, 192],
        'lycoris_single_transformer_blocks_37_attn_to_v.lokr_w1': [16, 16],
        'lycoris_single_transformer_blocks_37_attn_to_v.lokr_w2': [192, 192],
        'lycoris_transformer_blocks_18_attn_add_k_proj.lokr_w1': [16, 16],
        'lycoris_transformer_blocks_18_attn_add_k_proj.lokr_w2': [192, 192]}),
    ('L_flux_xlabs_comfy', '', {
        'diffusion_model.double_blocks.18.img_attn.proj.lora_down.weight': [32, 3072],
        'diffusion_model.double_blocks.18.img_attn.proj.lora_up.weight': [3072, 32],
        'diffusion_model.double_blocks.18.img_attn.qkv.lora_down.weight': [32, 3072],
        'diffusion_model.double_blocks.18.img_attn.qkv.lora_up.weight': [9216, 32],
        'diffusion_model.double_blocks.18.txt_attn.proj.lora_down.weight': [32, 3072],
        'diffusion_model.double_blocks.18.txt_attn.proj.lora_up.weight': [3072, 32],
        'diffusion_model.double_blocks.18.txt_attn.qkv.lora_down.weight': [32, 3072],
        'diffusion_model.double_blocks.18.txt_attn.qkv.lora_up.weight': [9216, 32]}),
]


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


# ---------------------------------------------------------------- family.match

@pytest.mark.parametrize('text, label', [
    ('stable-diffusion-xl-v1-base/lora', 'SDXL'), ('stable-diffusion-xl-v1-base/textual-inversion', 'SDXL'),
    ('sdxl_base_v1-0', 'SDXL'), ('sdxl_base_v0-9', 'SDXL'), ('stable-diffusion-xl-v1-refiner', 'SDXL Refiner'),
    ('stable-diffusion-v1', 'SD 1.5'), ('sd_v1_v', 'SD 1.5'), ('stable-diffusion-v2-768-v', 'SD 2.x'),
    ('stable-diffusion-3-medium', 'SD 3'), ('stable-diffusion-3-5-large', 'SD 3.5 Large'),
    ('stable-diffusion-v3.5-medium', 'SD 3.5 Medium'), ('SD3', 'SD 3.x'),
    ('flux-1-dev/lora', 'FLUX.1 dev'), ('Flux.1-schnell', 'FLUX.1 schnell'), ('flux1', 'FLUX.1'),
    ('Flux.1-canny-dev', 'FLUX.1'), ('flux_kontext', 'FLUX.1 Kontext'), ('flux1-dev-kontext_fp8', 'FLUX.1 Kontext'),
    ('flux_2_dev', 'FLUX.2 dev'), ('flux2', 'FLUX.2'), ('flux2_klein', 'FLUX.2 Klein'),
    ('Flux.2-klein-4b/lora', 'FLUX.2 Klein 4B'), ('flux-2-klein-base-4b.safetensors', 'FLUX.2 Klein 4B'),
    ('flux2_klein_9b', 'FLUX.2 Klein 9B'), ('Qwen-Image-Edit-2511', 'Qwen-Image'), ('qwen_image21', 'Qwen-Image 2.1'),
    ('hunyuan-video', 'Hunyuan Video'), ('hunyuan_video_1_5', 'Hunyuan Video 1.5'),
    ('hunyuan-image-2.1', 'HunyuanImage 2.1'), ('anima-preview', 'Anima'), ('Krea-2', 'Krea 2'),
    ('ltx-2.3-22b-dev', 'LTX-2.3'), ('ltx-2-19b-dev-fp8', 'LTX-2'), ('ltxv-13b-0.9.8', 'LTX-Video 13B'),
    ('ponyDiffusionV6XL_v6StartWithThisOne.safetensors', 'Pony'), ('Illustrious-XL-v0.1', 'Illustrious'),
    ('NoobAI-XL-v1.1', 'NoobAI'), ('pony_sdxl', 'Pony'), ('black-forest-labs/FLUX.1-dev', 'FLUX.1 dev'),
    ('C:\\models\\sd_xl_base_1.0.safetensors', 'SDXL'), ('sdxl_lora_000002', 'SDXL'),
    # Wan: no more than the text says
    ('wan', 'Wan'), ('Wan 2.2', 'Wan 2.2'), ('wan_2.1', 'Wan 2.1'), ('wan21', 'Wan 2.1'),
    ('wan_2.2_14b', 'Wan 2.2 14B'),
    ('wan2.2_i2v_high_noise', 'Wan 2.2'), ('Wan2.2-TI2V-5B', 'Wan 2.2 5B'),
    ('Wan-AI/Wan2.2-I2V-A14B', 'Wan 2.2 14B I2V'),
    ('wan2.2_t2v_high_noise_14B_fp8', 'Wan 2.2 14B T2V'), ('Wan2.1-I2V-14B-480P', 'Wan 2.1 14B I2V'),
    ('Wan Video 1.3B t2v', 'Wan 2.1 1.3B'), ('wan14b', 'Wan 14B'),
])
def test_what_a_text_names(text, label):
    assert family.match(text) == label and label in family.FAMILIES


@pytest.mark.parametrize('text', [
    'my_flux_notes_sdxl.safetensors',  # two families
    'flux1-dev flux1-schnell', 'illustrious noobai', 'obi_wan_sdxl',
    'wan2114', 'Wan 2.9', 'Krea 2.5', 'Ideogram 4.7', 'Chroma 2',  # another number is another model
    'chromatic', 'panther2', 'fluxgym', 'swan21', 'sdxlish',  # inside another word
    '/home/flux/models/sdxl/foo.safetensors',  # a folder of the path
    'flux', 'lumina', 'qwen', 'Tiny Llama', 'llama', '', ' ', '/', '\\', '/lora', '...',
])
def test_what_no_text_names(text):
    assert family.match(text) == ''


ODD = [None, 5, 1.5, True, [], ['sdxl'], {'a': 1}, b'sdxl', '\udcff', 'x' * 10 ** 6, '-' * 10 ** 6]


@pytest.mark.parametrize('odd', ODD, ids=range(len(ODD)))
def test_odd_input_never_raises(odd):
    for f in (family.match, family.from_civitai, family.from_modelspec, family.from_arch):
        assert f(odd) == ''
    keys = {k: odd for k in ('modelspec.architecture', 'ss_base_model', 'general.name', 'rz_family')}
    override = '' if isinstance(odd, str) else odd
    label, source = family.derive('lora', keys, {'base_model': odd}, {'arch': odd}, override)
    assert isinstance(label, str) and source in ('', 'raw', 'civitai')
    assert family.derive(odd, odd, odd, odd, None) == ('', '')


def test_only_the_first_500_characters_count():
    assert family.match('sdxl ' + 'x ' * 10 ** 6) == 'SDXL'
    assert family.match('x ' * 300 + 'sdxl') == ''
    assert family.match('x' * 494 + ' wan2114') == ''  # cut to "wan21": a name cut in two is left out


def test_every_label_matches_itself_and_is_known():
    assert len(set(family.FAMILIES)) == len(family.FAMILIES)
    for f in family.FAMILIES:
        assert family.match(f) == family.from_civitai(f) == f and family.match(f.upper()) == f
        assert family.spelling(f.lower()) == f and len(f) <= overrides.MAX_BASE_MODEL
    assert family.spelling('My Own') == 'My Own'


CIVITAI = {
    'SD 1.4': 'SD 1.4', 'SD 1.5': 'SD 1.5', 'SD 1.5 LCM': 'SD 1.5', 'SD 1.5 Hyper': 'SD 1.5', 'SD 2.0': 'SD 2.x',
    'SD 2.0 768': 'SD 2.x', 'SD 2.1': 'SD 2.x', 'SD 2.1 768': 'SD 2.x', 'SD 2.1 Unclip': 'SD 2.x', 'SD 3': 'SD 3',
    'SD 3.5': 'SD 3.5', 'SD 3.5 Large': 'SD 3.5 Large', 'SD 3.5 Large Turbo': 'SD 3.5 Large',
    'SD 3.5 Medium': 'SD 3.5 Medium', 'SDXL 0.9': 'SDXL', 'SDXL 1.0': 'SDXL', 'SDXL 1.0 LCM': 'SDXL',
    'SDXL Lightning': 'SDXL', 'SDXL Hyper': 'SDXL', 'SDXL Turbo': 'SDXL', 'Pony': 'Pony', 'Pony V7': 'Pony V7',
    'Illustrious': 'Illustrious', 'NoobAI': 'NoobAI', 'Flux.1 S': 'FLUX.1 schnell', 'Flux.1 D': 'FLUX.1 dev',
    'Flux.1 Krea': 'FLUX.1 Krea', 'Flux.1 Kontext': 'FLUX.1 Kontext', 'Flux.2 D': 'FLUX.2 dev',
    'Flux.2 Klein 9B': 'FLUX.2 Klein 9B', 'Flux.2 Klein 9B-base': 'FLUX.2 Klein 9B',
    'Flux.2 Klein 4B-base': 'FLUX.2 Klein 4B', 'Flux.3 Klein-base': 'FLUX 3 Klein', 'Flux 3 Video': 'FLUX 3 Video',
    'Wan Video': 'Wan', 'Wan Video 1.3B t2v': 'Wan 2.1 1.3B', 'Wan Video 14B t2v': 'Wan 2.1 14B T2V',
    'Wan Video 14B i2v 480p': 'Wan 2.1 14B I2V', 'Wan Video 2.2 TI2V-5B': 'Wan 2.2 5B',
    'Wan Video 2.2 I2V-A14B': 'Wan 2.2 14B I2V', 'Wan Video 2.2 T2V-A14B': 'Wan 2.2 14B T2V',
    'Wan Video 2.5 T2V': 'Wan 2.5', 'Wan Image 2.7': 'Wan Image 2.7', 'Hunyuan Video': 'Hunyuan Video',
    'Hunyuan 1': 'Hunyuan-DiT 1', 'Qwen': 'Qwen-Image', 'Qwen 2': 'Qwen-Image 2', 'Qwen 2.1 Turbo': 'Qwen-Image 2.1',
    'ZImageTurbo': 'Z-Image', 'ZImageBase': 'Z-Image', 'HiDream-O1': 'HiDream-O1', 'LTXV': 'LTX-Video',
    'LTXV2': 'LTX-2', 'LTXV 2.3': 'LTX-2.3', 'LTXV 2.5': 'LTX-2.5', 'Lumina': 'Lumina 2', 'Krea 2 Turbo': 'Krea 2',
    'Ideogram 4.0': 'Ideogram 4', 'Ideogram 4.6': 'Ideogram 4.6', 'MiniMax H3 Image': 'MiniMax-H3-Image',
    'PixArt a': 'PixArt-alpha', 'PixArt E': 'PixArt-Sigma', 'SVD XT': 'SVD', 'Mochi': 'Mochi',
}


def test_civitai_names():
    assert {t: family.from_civitai(t) for t in CIVITAI} == CIVITAI


# ---------------------------------------------------------------- the order of the sources

# families that no layer rule can prove wrong, so only the order decides
FULL = {'modelspec.architecture': 'Kolors', 'rz_family': 'SD 1.5', 'ss_base_model_version': 'sdxl_base_v1-0',
        'ss_base_model': 'anima.safetensors', 'general.architecture': 'wan', 'general.name': 'chroma'}


def test_each_level_in_order():
    def got(meta, civ=None, run=None, override='', kind='lora'):
        return family.derive(kind, meta, civ, run, override)

    meta, civ, run = dict(FULL), {'base_model': 'Pony'}, {'arch': 'moss_image'}
    assert got(meta, civ, run, 'Mine') == ('Mine', 'you')
    assert got(meta, civ, run) == ('Pony', 'civitai')
    assert got(meta, None, run) == ('Kolors', 'modelspec')
    del meta['modelspec.architecture']
    assert got(meta, None, run) == ('MOSS-Image', 'run')
    assert got(meta) == ('SD 1.5', 'layers')
    del meta['rz_family']
    for key, label in (('ss_base_model_version', 'SDXL'), ('ss_base_model', 'Anima'), ('general.architecture', 'Wan'),
                       ('general.name', 'Chroma')):
        assert got(meta) == (label, 'header')
        del meta[key]
    assert got(meta) == ('', '')
    assert got({'general.name': 'Odd thing'}) == ('Odd thing', 'raw')
    assert family.derive('lora', {}, None, None, '', 'stored text') == ('stored text', 'raw')


def _of(layers='', spec='', arch='', **ss):
    meta = {k: v for k, v in {'rz_family': layers, 'modelspec.architecture': spec, **ss}.items() if v}
    return family.derive('lora', meta, None, {'arch': arch} if arch else None, '')


def test_layers_that_prove_a_header_wrong_win():
    assert _of('SD 3.5 Large', 'stable-diffusion-xl-v1-base/lora') == ('SD 3.5 Large', 'layers')
    assert _of('Wan 2.2 5B', ss_base_model_version='sd_1.5') == ('Wan 2.2 5B', 'layers')
    assert _of('FLUX.2 Klein 4B', 'flux-2-klein-9b') == ('FLUX.2 Klein 4B', 'layers')
    assert _of('Wan 2.2 5B', 'Wan 14B') == ('Wan 2.2 5B', 'layers')
    assert _of('SD 1.5', arch='sdxl') == ('SD 1.5', 'layers')
    assert _of('SDXL', 'wan22_14b') == ('SDXL', 'layers')
    # a header that was passed over does not hide a right one below it
    assert _of('SDXL', 'stable-diffusion-v1', ss_base_model='ponyDiffusionV6XL.safetensors') == ('Pony', 'header')


@pytest.mark.parametrize('layers, spec, want', [
    ('SDXL', 'Kolors', 'Kolors'), ('Hunyuan Video', 'framepack', 'FramePack'), ('FLUX.1', 'chroma', 'Chroma'),
    ('MiniMax H3', 'P-H3-Image', 'P-H3-Image'), ('FLUX.2 Klein 9B', 'flux-3-klein', 'FLUX 3 Klein'),
    ('LTX-2.x', 'ltx-2.5', 'LTX-2.5'), ('SD 1.5', 'sd_1.4', 'SD 1.4')])
def test_a_family_without_a_layer_rule_is_never_proven_wrong(layers, spec, want):
    assert _of(layers, spec) == (want, 'modelspec')


def test_two_of_one_family_give_the_more_specific_one():
    assert _of('Wan 2.2 5B', 'wan2.1') == ('Wan 2.2 5B', 'layers')
    assert _of('Wan 14B', ss_base_model_version='wan_2.2_14b') == ('Wan 2.2 14B', 'header')
    assert _of('Wan 14B T2V', ss_base_model='Wan-AI/Wan2.2') == ('Wan 2.2 14B T2V', 'header')
    assert _of('Wan 14B', ss_base_model_version='wan_2.1') == ('Wan 2.1 14B', 'header')
    assert _of('FLUX.1', ss_base_model_version='flux.1_kontext') == ('FLUX.1 Kontext', 'header')
    assert _of('SDXL', 'stable-diffusion-xl-v1-base/lora') == ('SDXL', 'modelspec')
    assert _of('', 'flux-1-dev', ss_base_model_version='flux_kontext') == ('FLUX.1 dev', 'modelspec')  # no step down


def test_joined_labels_are_known_and_the_order_of_the_two_does_not_matter():
    for a in family.FAMILIES:
        assert not family._disproved(a, a)
        for b in family.FAMILIES:
            label = family._joined(a, b)
            assert label == family._joined(b, a) and (not label or label in family.FAMILIES)


def test_every_label_that_can_be_proven_wrong_is_known():
    assert set(family._PROVABLE) <= set(family.FAMILIES)


def test_a_lora_with_wan_animate_layers_is_not_called_2_1():
    shapes = {'diffusion_model.blocks.0.%s.lora_A.weight' % x: [16, 5120]
              for x in ('self_attn.q', 'cross_attn.k', 'cross_attn.k_img')}
    assert headers.layer_family(_tensors(shapes)) == 'Wan 2.1 14B I2V'
    shapes['diffusion_model.face_adapter.fuser_blocks.0.linear1_kv.lora_A.weight'] = [16, 5120]
    assert headers.layer_family(_tensors(shapes)) == ''


def test_a_level_that_matches_no_rule_falls_to_the_next():
    meta = dict(FULL, **{'modelspec.architecture': 'something/lora', 'rz_family': 'not a label'})
    assert family.derive('lora', meta, None, {'arch': 'new_thing'}, '') == ('SDXL', 'header')
    meta['ss_base_model_version'] = 'odd'
    assert family.derive('lora', meta, None, None, '') == ('Anima', 'header')


@pytest.mark.parametrize('text, want', [
    ('Other', ('Kolors', 'modelspec')), ('unknown', ('Kolors', 'modelspec')), ('', ('Kolors', 'modelspec')),
    (' ', ('Kolors', 'modelspec')), ('Ernie Turbo', ('Ernie Turbo', 'civitai')),
    ('Upscaler', ('Upscaler', 'civitai')),
    ('Chroma 2', ('Chroma 2', 'civitai'))])
def test_a_civitai_answer_without_a_rule_is_shown_unless_it_says_nothing(text, want):
    assert family.derive('lora', FULL, {'base_model': text}, None, '') == want


def test_an_llm_keeps_its_raw_text_unless_the_user_sets_one():
    meta = {'general.name': 'Wan helper', 'general.architecture': 'wan'}
    assert family.derive('llm', meta, {'base_model': 'Pony'}, None, '') == ('Wan helper', 'raw')
    assert family.derive('llm', meta, None, None, 'SDXL') == ('SDXL', 'you')
    assert family.derive('diffusion_model', meta, None, None, '') == ('Wan', 'header')


def test_values_that_are_only_clear_in_their_own_key():
    def of(**meta):
        return family.derive('lora', {k.replace('__', '.'): v for k, v in meta.items()}, None, None, '')

    assert of(ss_base_model_version='medium') == ('SD 3', 'header')
    assert of(ss_base_model_version='5-large') == ('SD 3.5 Large', 'header')
    assert of(ss_base_model='medium') == ('medium', 'raw')
    assert of(modelspec__architecture='wan2.1') == ('Wan', 'modelspec')  # written for Wan 2.2 trainings too
    assert of(ss_base_model_version='wan_2.1') == ('Wan 2.1', 'header')
    assert of(ss_base_model_version='ltx2') == ('LTX-2.x', 'header')
    # GGUF: FLUX.1 and FLUX.2 files both say 'flux'
    assert of(general__architecture='flux') == ('flux', 'raw')
    assert of(general__architecture='flux', general__name='FLUX.2-klein-9B') == ('FLUX.2 Klein 9B', 'header')


TRAINER = {
    'moss_image': 'MOSS-Image', 'fibo2': 'FIBO 2.0', 'krea2': 'Krea 2', 'qwen_image21': 'Qwen-Image 2.1',
    'flux3_klein': 'FLUX 3 Klein', 'flux2_klein': 'FLUX.2 Klein 9B', 'flux2_klein4b': 'FLUX.2 Klein 4B',
    'ideogram4': 'Ideogram 4', 'ideogram46': 'Ideogram 4.6', 'minimax_h3': 'MiniMax H3', 'p_h3_image': 'P-H3-Image',
    'minimax_h3_image': 'MiniMax-H3-Image', 'pan2': 'PAN 2', 'wan22_5b': 'Wan 2.2 5B', 'wan22_14b': 'Wan 2.2 14B T2V',
    'wan22_14b_i2v': 'Wan 2.2 14B I2V', 'ltx2': 'LTX-2.3', 'ltx25': 'LTX-2.5', 'sdxl': 'SDXL', 'zimage': 'Z-Image',
    'anima': 'Anima', 'ostris_mgit': 'Ostris MGIT'}


def test_every_model_of_the_trainer_has_its_label():
    """Reads the Trainer's source as text: a new model there without a label here fails."""
    if not ARCHS_PY.is_file():
        pytest.skip('RulZ AI Trainer is not next to this app')
    text = ARCHS_PY.read_text(encoding='utf-8')
    found = {}
    for block in re.split(r'(?m)^class ', text)[1:]:
        both = re.search(r'(?m)^    name = modelspec = ["\'](\w+)["\']', block)
        name = both or re.search(r'(?m)^    name = ["\'](\w+)["\']', block)
        spec = both or re.search(r'(?m)^    modelspec = ["\']([^"\']+)["\']', block)
        if name:
            assert spec, name.group(1)
            found[name.group(1)] = spec.group(1)
    assert len(found) >= 22
    for name, spec in found.items():
        assert name in TRAINER, 'a new Trainer model without a label: ' + name
        assert family.ARCHS[name] == family.from_arch(name) == TRAINER[name] and TRAINER[name] in family.FAMILIES
        assert family.from_modelspec(spec) == family.from_modelspec(spec + '/lora') == TRAINER[name], spec


# ---------------------------------------------------------------- the layer rules

def _tensors(shapes, prefix=''):
    return {prefix + n: {'dtype': 'F16', 'shape': list(s)} for n, s in shapes.items()}


@pytest.mark.parametrize('name, label, shapes', LAYERS, ids=[x[0] for x in LAYERS])
def test_the_layers_of_real_files(name, label, shapes):
    got = headers.compact({'metadata': {}, 'tensors': _tensors(shapes)}, 'safetensors')
    assert got['metadata'].get('rz_family', '') == label
    assert ('rz_family' in got['metadata']) == bool(label) and got['metadata']['rz_v'] == headers.FAMILY_RULES
    assert not label or label in family.FAMILIES
    if name[:2] not in ('L_', 'N_') and not any(n.startswith(headers.MODEL_PREFIXES) for n in shapes):
        assert headers.layer_family(_tensors(shapes, 'model.diffusion_model.')) == label  # as a checkpoint has them


def test_every_label_the_rules_can_give_is_known():
    source = Path(headers.__file__).read_text(encoding='utf-8')
    rules = source[source.index('def _model_family'):source.index('def inspect_file')]
    labels = {x for x in re.findall(r"'([^'\n]*)'", rules) if x in family.FAMILIES}
    assert labels == {x[1] for x in LAYERS} - {''}  # and each has a real sample above


def test_shared_or_odd_layers_give_nothing():
    def of(shapes):
        return headers.layer_family(_tensors(shapes))

    flux = {'double_blocks.18.img_attn.qkv.lora_A.weight': [16, 3072],
            'single_blocks.37.linear1.lora_A.weight': [16, 3072]}
    assert of(flux) == ''  # Chroma has the same ones
    assert of(dict(flux, **{'double_blocks.18.img_mod.lin.lora_A.weight': [16, 3072]})) == 'FLUX.1'
    assert of(dict(flux, **{'double_blocks.18.img_mod.lin.lora_A.weight': [16, 3072],
                            'single_blocks.39.linear1.lora_A.weight': [16, 3072]})) == ''  # more blocks than FLUX.1
    assert of({'lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight': [4, 768]}) == ''
    assert of({}) == ''
    names = ('double_blocks.0.img_attn.qkv.weight', 'a.lora_A.weight', 'img_in.proj.weight', 'conv_in.weight',
             'lora_unet_down_blocks_0_attn2_to_k.lora_down.weight', 'video_patch_proj.weight', 'adaln_t_table')
    for bad in (None, 'x', [None], [1, '2'], [[1]], {}, [True], 5):
        for info in ({'shape': bad}, {}, None):
            assert headers.layer_family({n: info for n in names}) == ''
            assert headers.layer_family({n: info for n in names[2:]}) == ''


def test_a_header_with_100000_tensors_is_quick():
    for name in ('x.%d.w', 'diffusion_model.transformer_blocks.%d.attn.to_k.lora_A.weight'):
        tensors = {name % i: {'dtype': 'F16', 'shape': [4, 3072]} for i in range(100000)}
        start = time.process_time()
        assert headers.layer_family(tensors) == ''
        assert time.process_time() - start < 3


# ---------------------------------------------------------------- compact: sig and rz_ keys

def old_sig(header, fmt):
    """The signature as every version before wrote it."""
    meta = dict(header.get('metadata') or {})
    if fmt == 'gguf':
        body = [meta, int(header.get('tensor_count') or 0)]
        return hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode('utf-8')).hexdigest()
    body = [[n, t.get('dtype'), t.get('shape')] for n, t in sorted(header['tensors'].items())]
    return hashlib.sha1(json.dumps([meta, body], default=str).encode('utf-8')).hexdigest()


@pytest.mark.parametrize('meta', [{}, {'ss_seed': '1', 'é': 'ü'},
                                  {'rz_v': 9, 'rz_family': 'SDXL', 'rz_x': 'y', 'a': 'b'}])
def test_sig_is_the_old_one_and_the_files_own_rz_keys_are_dropped(meta):
    st = {'metadata': dict(meta), 'tensors': _tensors(dict(LAYERS[0][2]))}
    gguf = {'metadata': dict(meta), 'tensor_count': 7}
    for header, fmt in ((st, 'safetensors'), (gguf, 'gguf')):
        before = json.dumps(header)
        got = headers.compact(header, fmt)
        assert got['sig'] == old_sig(header, fmt)
        assert got['metadata'] is not header['metadata'] and json.dumps(header) == before
        own = {k: v for k, v in meta.items() if not k.startswith('rz_')}
        want = dict(own, rz_v=headers.FAMILY_RULES, **({'rz_family': 'SD 1.5'} if fmt == 'safetensors' else {}))
        assert got['metadata'] == want and headers.file_meta(got['metadata']) == own


def test_a_file_that_calls_itself_something_in_rz_family_is_not_believed(tmp_path, make_st, make_gguf):
    p = make_st(tmp_path / 'a.safetensors', metadata={'rz_family': 'SDXL', 'rz_v': '1'})
    assert headers.inspect_file(p, 'safetensors')[0]['metadata'] == {'rz_v': headers.FAMILY_RULES}
    g = make_gguf(tmp_path / 'a.gguf', {'rz_family': 'SDXL', 'general.name': 'x'})
    assert headers.inspect_file(g, 'gguf')[0]['metadata'] == {'general.name': 'x', 'rz_v': headers.FAMILY_RULES}


# ---------------------------------------------------------------- kinds of folders

NEW_FOLDERS = {'style_models': 'style_model', 'model_patches': 'model_patch',
               'latent_upscale_models': 'latent_upscaler',
               'audio_encoders': 'audio_encoder', 'hypernetworks': 'hypernetwork', 'gligen': 'gligen',
               'photomaker': 'photomaker', 'ipadapter': 'ipadapter'}


def test_folder_kind():
    for folder, kind in NEW_FOLDERS.items():
        assert headers.folder_kind(folder + '/x.safetensors') == kind
        assert headers.folder_kind('ComfyUI\\' + folder.upper() + '\\sub\\x.pt') == kind
        assert headers.classify(folder + '/x.pt', 'pt', None)[0] == kind and kind in overrides.KINDS
    assert headers.folder_kind('loras/ipadapter/x.safetensors') == 'lora'  # the first one decides
    assert headers.folder_kind('x.safetensors') == headers.folder_kind('stuff/loras.safetensors') == ''


def test_the_model_folders_of_workflows_are_the_same_as_before():
    assert workflows.MODEL_DIRS == {
        'loras', 'lora', 'checkpoints', 'diffusion_models', 'unet', 'vae', 'text_encoders', 'clip', 'clip_vision',
        'controlnet', 'upscale_models', 'embeddings', 'llm', 'style_models', 'gligen', 'hypernetworks', 'photomaker',
        'ipadapter', 'instantid', 'pulid', 'insightface', 'sams', 'ultralytics', 'model_patches', 'audio_encoders',
        'latent_upscale_models', 'vae_approx', 'diffusers', 'configs'}
    assert not set(workflows.EXTRA_MODEL_DIRS) & set(headers.FOLDER_KINDS)
    rec = {'key': 'k', 'side': 'win', 'path': 'C:/ComfyUI/models/style_models/a.safetensors', 'root_id': 'r'}
    index = workflows.RecordIndex([rec])
    assert index.find({'name': 'a.safetensors', 'directory': 'style_models'}) == ([rec], [])
    assert index.find({'name': 'a.safetensors', 'directory': 'gligen'}) == ([], [rec])


def test_a_backup_of_an_older_version_is_still_offered():
    def found(kind):
        return {'a.pt': [{'sha256': A, 'name': 'a.pt', 'size': 1, 'state': 'ok', 'copied_at': 1.0, 'checked_at': 1.0,
                          'folder': 'f', 'kind': kind}]}

    for folder, kind in NEW_FOLDERS.items():
        for stored in ('other', 'lora', 'checkpoint', kind):  # what an older version stored for such a file
            assert backups.for_missing(found(stored), 'a.pt', folder), (folder, stored)
    assert backups.for_missing(found('other'), 'a.pt', 'loras')  # as before
    assert backups.for_missing(found('vae'), 'a.pt', 'loras') is None


# ---------------------------------------------------------------- the one re-read after the update

def forget_rules(ix, **fields):
    """The index as the version before left it: no rz_ keys, and those fields."""
    conn = ix._conn()
    for key, meta in conn.execute('SELECT key, meta FROM files').fetchall():
        conn.execute('UPDATE files SET meta=? WHERE key=?', (json.dumps(headers.file_meta(json.loads(meta))), key))
        for name, value in fields.items():
            conn.execute('UPDATE files SET %s=? WHERE key=?' % name, (value, key))
    conn.commit()
    ix._bump()


@pytest.fixture
def reads(monkeypatch):
    """The names of the files whose header this process reads."""
    seen = []
    real = headers.inspect_file

    def inspect(path, fmt, size=-1):
        seen.append(Path(path).name)
        return real(path, fmt, size)

    monkeypatch.setattr(headers, 'inspect_file', inspect)
    return seen


SIDES = ['win', pytest.param('wsl', marks=pytest.mark.skipif(not POSIX, reason='the real helper runs on POSIX paths'))]


@pytest.fixture
def tree(tmp_path, make_st, make_gguf):
    root = tmp_path / 'models'
    make_st(root / 'loras' / 'a.safetensors', {'x.lora_A.weight': ('F32', [2])}, {'ss_seed': '1'})
    make_st(root / 'style_models' / 's.sft', {'w': ('F32', [3])})
    make_gguf(root / 'llm' / 'g.gguf')
    (root / 'hypernetworks').mkdir()
    (root / 'hypernetworks' / 'h.ckpt').write_bytes(b'\x80\x02' + b'0' * 40)
    return root


@pytest.fixture(params=SIDES)
def scanned(request, tree, tmp_path, monkeypatch):
    """(index, scan again -> [paths whose header was read], key of a file name) for one root on either side."""
    side = request.param
    asked = []
    if side == 'wsl':
        monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, '-B', str(wsl.AGENT), *args])
        real = wsl.run_agent

        def run(distro, args, on_line, *a, **k):
            if args[0] == 'scan-headers':
                asked.extend(Path(json.loads(x)['path']).name for x in k['input_data'].decode().splitlines())
            return real(distro, args, on_line, *a, **k)

        monkeypatch.setattr(wsl, 'run_agent', run)
    else:
        inspect = headers.inspect_file
        monkeypatch.setattr(headers, 'inspect_file',
                            lambda path, *a: asked.append(Path(path).name) or inspect(path, *a))
    root = Root('r', 'R', side, str(tree), 'comfyui')
    ix = Index(tmp_path / 'i.sqlite')

    def again():
        asked.clear()
        recs, errors = [], []
        assert scan.scan_root(root, 'd', recs.append, errors, known=ix.get) and not errors
        sid = ix.begin_scan()
        ix.upsert_files(recs, sid)
        ix.finish_root('r', sid)
        return sorted(asked)

    again()
    yield ix, again, lambda name: next(r['key'] for r in ix.all_files() if r['name'] == name)
    ix.close()


def test_each_header_is_read_once_more_and_everything_known_is_kept(scanned):
    ix, again, key = scanned
    assert again() == []
    for i, r in enumerate(ix.all_files()):
        assert ix.set_hash(r['side'], r['real_path'], '%064x' % i, r['size'], r['mtime'])
        ix.put_civitai('%064x' % i, {'model': 'm%d' % i})
    a = ix.get(key('a.safetensors'))
    ix.put_verify(a['side'], a['real_path'], a['size'], a['mtime'], a['sha256'], B, 'changed', None)
    ix.set_runs({a['key']: {'run_id': '1', 'arch': 'sdxl', 'how': 'folder'}})
    forget_rules(ix)
    ix._conn().execute("UPDATE files SET kind='other' WHERE name IN ('s.sft', 'h.ckpt')")
    ix._conn().commit()
    before = {r['key']: r for r in ix.all_files()}
    civ, checks = ix.civitai_map(), ix.verify_map()

    assert again() == ['a.safetensors', 'g.gguf', 's.sft']  # not the .ckpt: it has no header metadata
    after = {r['key']: r for r in ix.all_files()}
    assert after.keys() == before.keys()
    for k, r in after.items():
        old = before[k]
        assert {f: v for f, v in r.items() if f not in ('meta', 'kind', 'seen_scan')} == \
            {f: v for f, v in old.items() if f not in ('meta', 'kind', 'seen_scan')}
        assert headers.file_meta(r['meta']) == old['meta'] and r['hash_state'] == 'done'
    assert after[key('s.sft')]['kind'] == 'style_model' and after[key('h.ckpt')]['kind'] == 'hypernetwork'
    assert ix.civitai_map() == civ and ix.verify_map() == checks
    assert ix.get(a['key'])['run']['run_id'] == '1' and not ix.unhashed_files()
    revision = ix.revision
    assert again() == [] and ix.revision == revision  # the next scan reads nothing and changes nothing


def test_another_rule_version_reads_again(scanned):
    ix, again, _key = scanned
    ix._conn().execute("UPDATE files SET meta=json_set(meta, '$.rz_v', 0) WHERE name='a.safetensors'")
    ix._conn().commit()
    assert again() == ['a.safetensors'] and again() == []


def test_a_file_that_is_damaged_now_is_said_to_be(scanned, tree):
    ix, again, key = scanned
    forget_rules(ix)
    p = tree / 'loras' / 'a.safetensors'
    st = os.stat(p)
    p.write_bytes(b'\xff' * st.st_size)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))  # same size and time: only the read can tell
    again()
    assert ix.get(key('a.safetensors'))['header_ok'] is False


def test_a_file_in_use_during_the_re_read_keeps_its_row(tree, tmp_path, monkeypatch):
    root = Root('r', 'R', 'win', str(tree), 'comfyui')
    first = []
    assert scan.scan_root(root, '', first.append, [])
    rows = {r['key']: dict(r, meta=headers.file_meta(r['meta'])) for r in first}
    real = headers.inspect_file
    monkeypatch.setattr(headers, 'inspect_file', lambda *a: (None, headers.UNREADABLE + 'in use'))
    got, errors = [], []
    assert scan.scan_root(root, '', got.append, errors, known=rows.get) and not errors
    assert {r['key']: r for r in got} == rows  # as if it had not been tried
    changed = {k: dict(r, size=r['size'] + 1) for k, r in rows.items()}
    got = []
    scan.scan_root(root, '', got.append, [], known=changed.get)
    assert not any(r['header_ok'] for r in got)  # a file that did change: as always
    monkeypatch.setattr(headers, 'inspect_file', real)
    got = []
    scan.scan_root(root, '', got.append, [], known=rows.get)
    assert {r['key']: r for r in got} == {r['key']: r for r in first}  # the next scan reads them


def test_wsl_a_file_in_use_keeps_its_row_and_an_answer_without_rules_ends(monkeypatch):
    root = Root('w', 'W', 'wsl', '/m', 'comfyui')
    path = '/m/loras/a.safetensors'
    line = {'type': 'file', 'root': '/m', 'path': path, 'size': 5, 'mtime': 9.5, 'is_link': False, 'real_path': path,
            'format': 'safetensors', 'error': ''}
    old = scan.build_record(root, path, 5, 9.5, 'safetensors', False, path,
                            {'metadata': {'a': 'b'}, 'tensor_count': 1, 'tensor_hints': {}, 'sig': 's'}, '')
    calls, answer = [], {}

    def run(distro, args, on_line, *a, **k):
        calls.append(args[0])
        on_line(dict(line, **answer) if args[0] == 'scan-headers' else dict(line))
        on_line({'type': 'done', 'count': 1})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', run)
    for answer in ({'header': None, 'error': headers.UNREADABLE + 'busy'},
                   {'header': {'metadata': {'a': 'b'}, 'tensor_count': 1, 'tensor_hints': {}, 'sig': 's'}}):
        calls.clear()
        got = []
        assert scan.scan_root(root, 'd', got.append, [], known={old['key']: old}.get, has_known=lambda: True)
        assert calls == ['scan-list', 'scan-headers'] and got == [old]


# ---------------------------------------------------------------- overrides.json

def test_store_round_trip(tmp_path):
    s = OverridesStore(tmp_path)
    assert s.status() == {'state': 'missing', 'detail': '', 'read_only': False, 'backup_ok': False}
    assert s.get(A) == {'kind': '', 'base_model': '', 'updated_at': 0.0} and s.revision == 0
    assert not (tmp_path / 'overrides.json').exists()
    e = s.set(A.upper(), kind='lora')
    assert (e['kind'], e['base_model']) == ('lora', '') and e['updated_at'] > 0 and s.revision == 1
    assert s.set(A, kind='lora') == e and s.revision == 1  # nothing new: nothing written
    s.set(A, base_model='  My model  ')
    assert s.get(A)['kind'] == 'lora' and s.get(A)['base_model'] == 'My model' and s.revision == 2
    data = json.loads((tmp_path / 'overrides.json').read_text('utf-8'))
    assert data == {'version': 1, 'items': {A: s.get(A)}}
    assert json.loads((tmp_path / 'overrides.json.bak').read_text('utf-8'))['items'][A]['base_model'] == ''
    assert OverridesStore(tmp_path).items() == s.items()
    s.set(A, kind='')
    s.set(A, base_model='')
    assert s.items() == {} and json.loads((tmp_path / 'overrides.json').read_text('utf-8'))['items'] == {}
    s.set(B, kind='vae')
    s.items()[B]['kind'] = 'x'
    s.get(B)['kind'] = 'x'
    assert s.get(B)['kind'] == 'vae'  # copies


def test_store_copy_to(tmp_path):
    s = OverridesStore(tmp_path)
    s.set(A, kind='vae')
    rev = s.revision
    assert s.copy_to(A, B) == 'copied' and s.get(B)['kind'] == s.get(A)['kind'] == 'vae' and s.revision == rev + 1
    s.set(C, kind='lora')
    rev = s.revision
    assert s.copy_to(A, C) == 'exists' and s.get(C)['kind'] == 'lora'
    assert s.copy_to('d' * 64, C) == s.copy_to(A, A) == s.copy_to(None, A) == 'none' and s.revision == rev


@pytest.mark.parametrize('bad', [{'kind': 'nonsense'}, {'kind': 5}, {'base_model': 5}, {'base_model': 'x' * 61},
                                 {'base_model': 'a\nb'}, {'base_model': 'a\tb'}, {'base_model': '\udcff'},
                                 {'base_model': 'a\u202eb'}])
def test_store_refuses_bad_values(tmp_path, bad):
    s = OverridesStore(tmp_path)
    with pytest.raises(ValueError, match=r'\.$'):
        s.set(A, **bad)
    with pytest.raises(ValueError, match='checksum'):
        s.set('not a hash', kind='vae')
    assert s.revision == 0 and not list(tmp_path.glob('overrides*'))
    assert s.set(A, base_model='x' * 60)['base_model'] == 'x' * 60


ENTRY = {'kind': 'vae', 'base_model': '', 'updated_at': 1.0}


DAMAGED = [
    'garbage', '', '[]', '{"items": {}}', '{"version": true, "items": {}}',
    json.dumps({'version': 2, 'items': {}}),  # a newer version of the app
    json.dumps({'version': 1, 'items': {'x': ENTRY}}), json.dumps({'version': 1, 'items': {A: {'kind': 'vae'}}}),
    json.dumps({'version': 1, 'items': {A: dict(ENTRY, more=1)}}),
    json.dumps({'version': 1, 'items': {A: dict(ENTRY, kind='new kind')}}),
    json.dumps({'version': 1, 'items': {A: dict(ENTRY, base_model='x' * 61)}}),
    json.dumps({'version': 1, 'items': {A: dict(ENTRY, updated_at='now')}}), '[' * 100000]


@pytest.mark.parametrize('content', DAMAGED, ids=range(len(DAMAGED)))
def test_a_damaged_or_newer_file_is_never_overwritten(tmp_path, content):
    p = tmp_path / 'overrides.json'
    p.write_text(content, encoding='utf-8')
    s = OverridesStore(tmp_path)
    st = s.status()
    assert st['state'] == 'damaged' and st['read_only'] and not st['backup_ok']
    assert 'base models and kinds' in st['detail']
    s._items = {A: dict(ENTRY)}
    for act in (lambda: s.set(A, kind='lora'), lambda: s.copy_to(A, B)):
        with pytest.raises(ValueError, match='read-only'):
            act()
    with pytest.raises(ValueError, match='no clean backup'):
        s.restore_backup()
    assert p.read_text(encoding='utf-8') == content
    assert [x.name for x in tmp_path.glob('overrides*')] == ['overrides.json']


def test_store_restore_backup_keeps_the_damaged_file(tmp_path):
    s = OverridesStore(tmp_path)
    s.set(A, kind='vae')
    s.set(A, kind='lora')
    with pytest.raises(ValueError, match='not damaged'):
        s.restore_backup()
    (tmp_path / 'overrides.json').write_text('garbage')
    s = OverridesStore(tmp_path)
    assert s.status()['backup_ok']
    s.restore_backup()
    assert s.get(A)['kind'] == 'vae' and s.status()['state'] == 'ok' and s.revision == 1
    assert [p.read_text() for p in tmp_path.glob('overrides.json.broken-*')] == ['garbage']


def test_store_that_cannot_be_read_or_written(tmp_path, monkeypatch):
    s = OverridesStore(tmp_path)
    s.set(A, kind='vae')
    before = (tmp_path / 'overrides.json').read_bytes()
    real_write, real_read = notes.config._write_atomic, Path.read_bytes

    def fail_on(name):
        def write(path, raw):
            if Path(path).name == name:
                raise PermissionError(13, 'no')
            return real_write(path, raw)
        return write

    for name in ('overrides.json.bak', 'overrides.json'):
        with monkeypatch.context() as m:
            m.setattr(notes.config, '_write_atomic', fail_on(name))
            with pytest.raises(ValueError, match='could not be saved'):
                s.set(A, kind='lora')
        assert s.get(A)['kind'] == 'vae' and s.revision == 1 and (tmp_path / 'overrides.json').read_bytes() == before

    def locked(self):
        if self.name == 'overrides.json':
            raise PermissionError(13, 'in use')
        return real_read(self)

    monkeypatch.setattr(notes, 'READ_DELAY', 0)
    with monkeypatch.context() as m:
        m.setattr(Path, 'read_bytes', locked)
        s = OverridesStore(tmp_path)
    assert s.status()['state'] == 'unreadable'
    with pytest.raises(ValueError, match='read-only'):
        s.set(A, kind='lora')
    assert (tmp_path / 'overrides.json').read_bytes() == before


# ---------------------------------------------------------------- the Library

@pytest.fixture
def libs(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    made = []

    def make(root, **kw):
        lib = Library(Settings(roots=[Root('r1', 'Models', 'win', str(root), 'comfyui')], hash_auto=False,
                               civitai_auto=False, holding_days=0, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        assert lib._ready.wait(10)
        return lib

    yield make
    for lib in made:
        lib.close()


def rescan(lib):
    lib.rescan(None)
    wait_until(lambda: not lib.scan_status()['running'])
    lib._scan_thread.join(10)


def hash_all(lib):
    lib.start_hashing(None)
    wait_until(lambda: not lib.hash_status()['running'])


@pytest.fixture
def world(libs, tmp_path, make_st, make_gguf):
    root = tmp_path / 'models'
    make_st(root / 'loras' / 'one.safetensors', {'x.lora_A.weight': ('F32', [2])},
            {'ss_base_model_version': 'sdxl_base_v1-0'})
    (root / 'loras' / 'copy').mkdir()
    (root / 'loras' / 'copy' / 'two.safetensors').write_bytes((root / 'loras' / 'one.safetensors').read_bytes())
    make_st(root / 'misc' / 'plain.safetensors', {'w': ('F32', [5])}, {'ss_x': '1', 'ss_base_model': 'Odd Name'})
    make_gguf(root / 'llm' / 'tiny.gguf')
    lib = libs(root)
    rescan(lib)
    return lib


def named(lib, name):
    return next(r for r in lib.files() if r['name'] == name)


def test_records_say_what_and_why(world):
    one, plain, tiny = named(world, 'one.safetensors'), named(world, 'plain.safetensors'), named(world, 'tiny.gguf')
    fields = ('kind', 'kind_auto', 'kind_from', 'base_model', 'base_model_auto', 'base_model_raw', 'base_model_from',
              'override_ok')
    assert [one[f] for f in fields] == ['lora', 'lora', 'folder', 'SDXL', 'SDXL', 'sdxl_base_v1-0', 'header', False]
    assert [plain[f] for f in fields] == ['lora', 'lora', 'header', 'Odd Name', 'Odd Name', 'Odd Name', 'raw', False]
    assert [tiny[f] for f in fields] == ['llm', 'llm', 'folder', 'Tiny Llama', 'Tiny Llama', 'Tiny Llama', 'raw', False]
    assert world.facets()['base_models'] == {'SDXL': 2, 'Odd Name': 1, 'Tiny Llama': 1}
    assert {r['name'] for r in world.files(base_model='SDXL')} == {'one.safetensors', 'two.safetensors'}
    assert len(world.files(search='sdxl_base_v1-0')) == len(world.files(search='SDXL')) == 2  # the raw text too


def test_civitai_counts_only_while_the_hash_is_current(world):
    hash_all(world)
    one = named(world, 'one.safetensors')
    world._index.put_civitai(one['sha256'], {'base_model': 'Illustrious', 'type': 'LORA'})
    one = named(world, 'one.safetensors')
    assert (one['base_model'], one['base_model_from']) == ('Illustrious', 'civitai')
    assert one['base_model_raw'] == 'sdxl_base_v1-0'
    world._index._conn().execute("UPDATE files SET hash_state='stale' WHERE key=?", (one['key'],))
    world._index.commit()
    one = named(world, 'one.safetensors')
    assert (one['base_model'], one['base_model_from'], one['override_ok']) == ('SDXL', 'header', False)


def test_set_override(world, tmp_path):
    key = named(world, 'one.safetensors')['key']
    with pytest.raises(ValueError, match='^Hash this file first: '):
        world.set_override(key, kind='vae')
    with pytest.raises(ValueError, match='not in the library'):
        world.set_override('win:nope', kind='vae')
    hash_all(world)
    world.set_notes(key, note='mine')
    kept = (tmp_path / 'data' / 'notes.json').read_bytes()
    version = world.view_version()
    entry = world.set_override(key, kind='checkpoint', base_model=' wan 2.2 ')
    assert (entry['kind'], entry['base_model']) == ('checkpoint', 'Wan 2.2')  # a known label's own spelling
    assert world.view_version() != version
    version = world.view_version()
    for name in ('one.safetensors', 'two.safetensors'):  # the copy shares it
        r = named(world, name)
        assert (r['kind'], r['kind_auto'], r['kind_from']) == ('checkpoint', 'lora', 'you')
        assert (r['base_model'], r['base_model_auto'], r['base_model_from']) == ('Wan 2.2', 'SDXL', 'you')
        assert r['base_model_raw'] == 'sdxl_base_v1-0' and r['override_ok'] is True and r['note'] == 'mine'
    assert world.facets()['kinds'] == {'checkpoint': 2, 'lora': 1, 'llm': 1}
    assert world.facets()['base_models']['Wan 2.2'] == 2 and 'SDXL' not in world.facets()['base_models']
    assert len(world.files(kind='checkpoint', base_model='Wan 2.2')) == 2 and world.files(base_model='SDXL') == []
    assert b'"checkpoint","Wan 2.2"' in world.export_csv(search='one')
    assert {e['base_model'] for e in world.space()['by_base']} >= {'Wan 2.2'}
    assert world._index.get(key)['kind'] == 'lora' and world._index.get(key)['base_model'] == 'sdxl_base_v1-0'

    world.set_override(key, base_model='')  # None leaves the kind
    r = named(world, 'one.safetensors')
    assert (r['kind'], r['base_model'], r['base_model_from']) == ('checkpoint', 'SDXL', 'header')
    world.set_override(key, kind='')
    assert named(world, 'one.safetensors')['kind_from'] == 'folder' and world.view_version() != version
    with pytest.raises(ValueError, match='at most 60'):
        world.set_override(key, base_model='x' * 61)
    assert (tmp_path / 'data' / 'notes.json').read_bytes() == kept


def test_an_llm_choice_and_its_way_back(world):
    hash_all(world)
    key = named(world, 'tiny.gguf')['key']
    world._index.put_civitai(named(world, 'tiny.gguf')['sha256'], {'base_model': 'Flux.1 D'})
    assert named(world, 'tiny.gguf')['base_model'] == 'Tiny Llama'
    world.set_override(key, kind='diffusion_model')  # the final kind decides
    assert named(world, 'tiny.gguf')['base_model'] == 'FLUX.1 dev'


def test_the_choice_survives_a_rename_and_a_new_index(world, libs, tmp_path):
    hash_all(world)
    world.set_override(named(world, 'plain.safetensors')['key'], kind='vae', base_model='Mine')
    world.close()
    os.rename(tmp_path / 'models' / 'misc' / 'plain.safetensors', tmp_path / 'models' / 'loras' / 'new.safetensors')
    for p in (tmp_path / 'data').glob('index.sqlite*'):
        p.unlink()
    lib = libs(tmp_path / 'models')
    rescan(lib)
    assert named(lib, 'new.safetensors')['base_model'] == 'Odd Name'  # not hashed yet
    hash_all(lib)
    r = named(lib, 'new.safetensors')
    assert (r['kind'], r['base_model']) == ('vae', 'Mine')


def test_family_choices(world):
    first = world.family_choices()
    assert first[0] == 'SDXL' and sorted(first) == sorted(family.FAMILIES)  # no raw texts
    hash_all(world)
    world.set_override(named(world, 'plain.safetensors')['key'], base_model='My own')
    assert world.family_choices()[:3] == ['SDXL', 'My own', 'SD 1.4']


def test_a_damaged_file_is_said_and_can_be_put_back(world, libs, tmp_path):
    hash_all(world)
    key = named(world, 'one.safetensors')['key']
    world.set_override(key, kind='vae')
    world.set_override(key, kind='lora')
    assert not [n for n in world.notices() if n['id'] == 'overrides-problem']
    world.close()
    p = tmp_path / 'data' / 'overrides.json'
    p.write_text('garbage')
    lib = libs(tmp_path / 'models')
    note = next(n for n in lib.notices() if n['id'] == 'overrides-problem')
    assert note['state'] == lib.overrides_status()['state'] == 'damaged'
    assert note['backup_ok'] and note['kind'] == 'warn'
    with pytest.raises(ValueError, match='read-only'):
        lib.set_override(key, kind='vae')
    assert p.read_text() == 'garbage' and named(lib, 'one.safetensors')['kind_from'] == 'folder'
    lib.set_notes(key, note='still works')
    lib.dismiss_notice('overrides-problem')
    assert not [n for n in lib.notices() if n['id'] == 'overrides-problem']
    version = lib.view_version()
    lib.restore_overrides_backup()
    assert lib.view_version() != version and named(lib, 'one.safetensors')['kind'] == 'vae'
    assert not lib.overrides_status()['read_only']


def make_changed(lib, name, found):
    row = lib._index.get(named(lib, name)['key'])
    lib._index.put_verify(row['side'], row['real_path'], row['size'], row['mtime'], row['sha256'], found,
                          'changed', None)
    lib._index._bump()
    return row


def test_accept_copies_the_choice(world):
    hash_all(world)
    row = make_changed(world, 'plain.safetensors', B)
    world.set_override(row['key'], kind='vae', base_model='Mine')
    r = named(world, 'plain.safetensors')
    assert r['flags'] and r['kind'] == 'vae'  # it holds for the file while it is said to be changed
    got = world.accept_new_contents(row['key'])
    assert got['ok'] and got['notes'] == 'none' and 'could not' not in got['message']
    r = named(world, 'plain.safetensors')
    assert (r['sha256'], r['kind'], r['base_model']) == (B, 'vae', 'Mine')
    assert world._overrides.get(row['sha256'])['kind'] == 'vae'  # the old contents keep theirs
    world._overrides.set(C, kind='lora')
    row = make_changed(world, 'plain.safetensors', C)
    world.accept_new_contents(row['key'])
    assert named(world, 'plain.safetensors')['kind'] == 'lora'  # the new hash had its own


@pytest.mark.parametrize('error', [ValueError('read-only'), OSError('disk')])
def test_accept_works_when_the_choice_cannot_be_copied(world, monkeypatch, error):
    hash_all(world)
    row = make_changed(world, 'plain.safetensors', B)
    monkeypatch.setattr(world._overrides, 'copy_to', lambda *a: (_ for _ in ()).throw(error))
    got = world.accept_new_contents(row['key'])
    assert got['ok'] and 'base model and kind you set could not be copied' in got['message']
    assert named(world, 'plain.safetensors')['sha256'] == B


def test_the_update_queues_nothing_and_keeps_links(world, monkeypatch, reads, tmp_path):
    hash_all(world)
    run = {'run_id': 'x', 'job': 'j', 'job_dir': str(tmp_path / 'models' / 'loras'), 'started': 1.0, 'arch': 'zimage',
           'trigger_word': ''}
    monkeypatch.setattr(service.runs, 'load_runs', lambda dirs: [run])
    world._relink()
    one = named(world, 'one.safetensors')
    assert (one['base_model'], one['base_model_from']) == ('Z-Image', 'run')
    make_changed(world, 'plain.safetensors', B)
    before = {r['key']: r for r in world.files()}
    forget_rules(world._index)
    reads.clear()
    queued = []
    monkeypatch.setattr(world._hash, 'start', lambda *a, **k: queued.append(a) or 0)
    rescan(world)
    assert sorted(reads) == ['one.safetensors', 'plain.safetensors', 'tiny.gguf', 'two.safetensors']
    assert {r['key']: r for r in world.files()} == before and not world._index.unhashed_files()
    assert 'copies differ' not in one['flags'] and named(world, 'plain.safetensors')['verify']['state'] == 'changed'
    reads.clear()
    rescan(world)
    assert reads == []


def test_a_repair_leaves_the_choice_in_force(lab):  # noqa: F811
    lib = lab.flagged()
    lib.set_override(lab.key, kind='vae', base_model='Mine')
    assert lab.repair()['ok'], lib.action_status()
    lab.is_repaired()
    r = lab.row()
    assert (r['kind'], r['base_model'], r['base_model_from']) == ('vae', 'Mine', 'you')


# ---------------------------------------------------------------- inbox

def test_a_kind_the_user_set_wins_in_the_inbox_suggestion():
    civ = {'type': 'LORA'}
    rec = {'civitai': civ, 'kind': 'vae', 'kind_from': 'you', 'format': 'safetensors', 'path': '',
           'size': 0, 'mtime': 0}
    assert inbox.suggest_kind(None, rec) == ('vae', 'you')
    assert inbox.suggest_kind(None, dict(rec, kind_from='header')) == ('loras', 'civitai')
    for folder, kind in NEW_FOLDERS.items():
        assert inbox.suggest_kind(None, dict(rec, kind=kind)) == (folder, 'you')
    assert inbox.suggest_kind(None, dict(rec, kind='checkpoint')) == ('checkpoints', 'you')  # as it is
    for kind in ('other', 'llm'):  # no folder of their own to suggest
        assert inbox.suggest_kind(None, dict(rec, kind=kind)) == ('', '')


def test_after_a_move_the_row_has_the_kind_of_its_new_folder(world):
    key = named(world, 'plain.safetensors')['key']
    inbox._set_kind(world, key, 'model_patches/x')
    assert world._index.get(key)['kind'] == 'model_patch'
