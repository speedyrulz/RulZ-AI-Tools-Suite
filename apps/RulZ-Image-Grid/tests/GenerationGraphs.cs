// The graphs of RulZ Studio's recipes as ComfyUI gets them, for GenerationTests: their nodes and links, without prompts
// and without options that have nothing to do with the settings. A line is a node: its id, class and inputs, where @ is
// a link, /1 its output (0 when there is none) and ~ a space.
static class GenerationGraphs
{
    /// <summary>The name, the settings it must give (- for one that must be left out), and the graph.</summary>
    public static readonly (string Name, string Settings, string Graph)[] Recipes =
    {
        ("ideogram46-t2i", "0 | 12 | - | euler | Ideogram4 | ideogram_4.6_int8_convrot | no LoRA", @"
            18 SaveImage images=@14
            1 UNETLoader unet_name=ideogram_4.6_int8_convrot.safetensors
            2 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            3 VAELoader vae_name=flux2-vae.safetensors
            9 CLIPTextEncode text= clip=@2
            10 KSamplerSelect sampler_name=euler
            11 RandomNoise noise_seed=0
            12 BasicGuider model=@1 conditioning=@9
            13 SamplerCustomAdvanced noise=@11 guider=@12 sampler=@10 sigmas=@15 latent_image=@17
            14 VAEDecode samples=@13 vae=@3
            15 Ideogram4Scheduler steps=12
            17 EmptyFlux2LatentImage"),
        ("krea2-turbo-i2i", "594361197674106 | 8 | 1 | euler | simple | krea2_turbo_int8_convrot | no LoRA", @"
            29 SaveImage images=@30:8
            30:6 CLIPTextEncode text= clip=@30:11
            30:3 KSampler seed=594361197674106 steps=8 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@30:10 positive=@30:6 negative=@30:13 latent_image=@30:42
            30:8 VAEDecode samples=@30:3 vae=@30:12
            30:10 UNETLoader unet_name=krea2/krea2_turbo_int8_convrot.safetensors
            30:11 CLIPLoader clip_name=qwen3_vl_4b_instruct_nvfp4.safetensors
            30:12 VAELoader vae_name=qwen_image_vae.safetensors
            30:13 ConditioningZeroOut conditioning=@30:6
            30:40 LoadImage image=
            30:41 ImageScale image=@30:40
            30:42 VAEEncode pixels=@30:41 vae=@30:12"),
        ("krea2-turbo-inpaint", "594361197674106 | 8 | 1 | euler | simple | krea2_turbo_int8_convrot | no LoRA", @"
            29 SaveImage images=@30:45
            30:6 CLIPTextEncode text= clip=@30:11
            30:3 KSampler seed=594361197674106 steps=8 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@30:10 positive=@30:6 negative=@30:13 latent_image=@30:44
            30:8 VAEDecode samples=@30:3 vae=@30:12
            30:10 UNETLoader unet_name=krea2/krea2_turbo_int8_convrot.safetensors
            30:11 CLIPLoader clip_name=qwen3_vl_4b_instruct_nvfp4.safetensors
            30:12 VAELoader vae_name=qwen_image_vae.safetensors
            30:13 ConditioningZeroOut conditioning=@30:6
            30:40 LoadImage image=
            30:41 LoadImageMask image=
            30:42 InpaintCropImproved image=@30:40 mask=@30:41
            30:43 VAEEncode pixels=@30:42/1 vae=@30:12
            30:44 SetLatentNoiseMask samples=@30:43 mask=@30:42/2
            30:45 InpaintStitchImproved stitcher=@30:42 inpainted_image=@30:8"),
        ("krea2-turbo-t2i", "594361197674106 | 8 | 1 | euler | simple | krea2_turbo_int8_convrot | no LoRA", @"
            29 SaveImage images=@30:8
            30:6 CLIPTextEncode text= clip=@30:11
            30:5 EmptyLatentImage
            30:3 KSampler seed=594361197674106 steps=8 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@30:10 positive=@30:6 negative=@30:13 latent_image=@30:5
            30:8 VAEDecode samples=@30:3 vae=@30:12
            30:10 UNETLoader unet_name=krea2/krea2_turbo_int8_convrot.safetensors
            30:11 CLIPLoader clip_name=qwen3_vl_4b_instruct_nvfp4.safetensors
            30:12 VAELoader vae_name=qwen_image_vae.safetensors
            30:13 ConditioningZeroOut conditioning=@30:6"),
        ("krea2-turbo-upscale", "594361197674106 | 8 | 1 | euler | simple | krea2_turbo_int8_convrot | no LoRA", @"
            29 SaveImage images=@30:8
            30:6 CLIPTextEncode text= clip=@30:11
            30:3 KSampler seed=594361197674106 steps=8 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@30:10 positive=@30:6 negative=@30:13 latent_image=@30:44
            30:8 VAEDecode samples=@30:3 vae=@30:12
            30:10 UNETLoader unet_name=krea2/krea2_turbo_int8_convrot.safetensors
            30:11 CLIPLoader clip_name=qwen3_vl_4b_instruct_nvfp4.safetensors
            30:12 VAELoader vae_name=qwen_image_vae.safetensors
            30:13 ConditioningZeroOut conditioning=@30:6
            30:40 LoadImage image=
            30:41 UpscaleModelLoader model_name=4x-UltraSharpV2.safetensors
            30:42 ImageUpscaleWithModel upscale_model=@30:41 image=@30:40
            30:43 ImageScale image=@30:42
            30:44 VAEEncode pixels=@30:43 vae=@30:12"),
        ("minimax-h3-image-i2i", "42 | 6 | 1 | euler | simple | minimax_h3_image_pruned_int8_convrot | no LoRA", @"
            9 SaveImage images=@23:8
            23:1 UNETLoader unet_name=minimax_h3_image_pruned_int8_convrot.safetensors
            23:2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            23:3 VAELoader vae_name=minimax_h3_image_vae_fp16.safetensors
            23:5 MiniMaxH3ImageConditioning prompt= clip=@23:2 vae=@23:3
            23:6 ConditioningZeroOut conditioning=@23:5
            23:7 KSampler seed=42 steps=6 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@23:1 positive=@23:5 negative=@23:6 latent_image=@23:42
            23:8 VAEDecode samples=@23:7 vae=@23:3
            23:40 LoadImage image=
            23:41 ImageScale image=@23:40
            23:42 VAEEncode pixels=@23:41 vae=@23:3"),
        ("minimax-h3-image-inpaint", "42 | 6 | 1 | euler | simple | minimax_h3_image_pruned_int8_convrot | no LoRA", @"
            9 SaveImage images=@23:45
            23:1 UNETLoader unet_name=minimax_h3_image_pruned_int8_convrot.safetensors
            23:2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            23:3 VAELoader vae_name=minimax_h3_image_vae_fp16.safetensors
            23:5 MiniMaxH3ImageConditioning prompt= clip=@23:2 vae=@23:3
            23:6 ConditioningZeroOut conditioning=@23:5
            23:7 KSampler seed=42 steps=6 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@23:1 positive=@23:5 negative=@23:6 latent_image=@23:44
            23:8 VAEDecode samples=@23:7 vae=@23:3
            23:40 LoadImage image=
            23:41 LoadImageMask image=
            23:42 InpaintCropImproved image=@23:40 mask=@23:41
            23:43 VAEEncode pixels=@23:42/1 vae=@23:3
            23:44 SetLatentNoiseMask samples=@23:43 mask=@23:42/2
            23:45 InpaintStitchImproved stitcher=@23:42 inpainted_image=@23:8"),
        ("minimax-h3-image-t2i", "42 | 6 | 1 | euler | simple | minimax_h3_image_pruned_int8_convrot | no LoRA", @"
            9 SaveImage images=@23:8
            23:1 UNETLoader unet_name=minimax_h3_image_pruned_int8_convrot.safetensors
            23:2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            23:3 VAELoader vae_name=minimax_h3_image_vae_fp16.safetensors
            23:5 MiniMaxH3ImageConditioning prompt= clip=@23:2 vae=@23:3
            23:6 ConditioningZeroOut conditioning=@23:5
            23:7 KSampler seed=42 steps=6 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@23:1 positive=@23:5 negative=@23:6 latent_image=@23:5/1
            23:8 VAEDecode samples=@23:7 vae=@23:3"),
        ("minimax-h3-image-upscale", "42 | 6 | 1 | euler | simple | minimax_h3_image_pruned_int8_convrot | no LoRA", @"
            9 SaveImage images=@23:8
            23:1 UNETLoader unet_name=minimax_h3_image_pruned_int8_convrot.safetensors
            23:2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            23:3 VAELoader vae_name=minimax_h3_image_vae_fp16.safetensors
            23:5 MiniMaxH3ImageConditioning prompt= clip=@23:2 vae=@23:3
            23:6 ConditioningZeroOut conditioning=@23:5
            23:7 KSampler seed=42 steps=6 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@23:1 positive=@23:5 negative=@23:6 latent_image=@23:44
            23:8 VAEDecode samples=@23:7 vae=@23:3
            23:40 LoadImage image=
            23:41 UpscaleModelLoader model_name=4x-UltraSharpV2.safetensors
            23:42 ImageUpscaleWithModel upscale_model=@23:41 image=@23:40
            23:43 ImageScale image=@23:42
            23:44 VAEEncode pixels=@23:43 vae=@23:3"),
        ("minimax-h3-video-extend", "0 | - | - | - | - | minimax_h3_ref2va_pruned_int8_convrot | pika_h3_flex_ref2va_v1_bf16 1", @"
            1 UNETLoader unet_name=minimax_h3_ref2va_pruned_int8_convrot.safetensors
            2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            3 VAELoader vae_name=minimax_h3_sol_vae_int8_convrot.safetensors
            4 VAELoader vae_name=minimax_h3_audio_vae_fp32.safetensors
            5 WASPikaH3FlexLoRA model=@1 lora_name=h3video/pika_h3_flex_ref2va_v1_bf16.safetensors strength=1 mode=bypass
            7 WASPikaH3FlexSampling knots=1000,~750,~500,~250,~100,~40,~0
            8 RandomNoise noise_seed=0
            9 MiniMaxH3ReferenceToVideo clip=@2 vae=@3 audio_vae=@4 prompt=
            10 BasicGuider model=@5 conditioning=@30
            11 SamplerCustomAdvanced noise=@8 guider=@10 sampler=@7 sigmas=@7/1 latent_image=@9/1
            12 VAEDecode samples=@11 vae=@3
            13 VAEDecodeAudio samples=@11 vae=@4
            14 CreateVideo images=@33 audio=@34
            15 SaveVideo video=@35
            16 Video~Slice video=@20
            20 LoadVideo
            21 GetVideoComponents video=@16
            22 ImageFromBatch image=@21
            23 TrimAudioDuration audio=@21/1
            30 MiniMaxH3AddGuide positive=@9 latent=@9/1 vae=@3 audio_vae=@4 image=@22 audio=@23
            31 ImageFromBatch image=@12
            32 EmptyImage
            33 ImageBlend image1=@31 image2=@32
            34 TrimAudioDuration audio=@13
            35 ConcatenateVideo videos.video0=@20 videos.video1=@14"),
        ("minimax-h3-video-r2v", "0 | - | - | - | - | minimax_h3_ref2va_pruned_int8_convrot | pika_h3_flex_ref2va_v1_bf16 1", @"
            1 UNETLoader unet_name=minimax_h3_ref2va_pruned_int8_convrot.safetensors
            2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            3 VAELoader vae_name=minimax_h3_sol_vae_int8_convrot.safetensors
            4 VAELoader vae_name=minimax_h3_audio_vae_fp32.safetensors
            5 WASPikaH3FlexLoRA model=@1 lora_name=h3video/pika_h3_flex_ref2va_v1_bf16.safetensors strength=1 mode=bypass
            7 WASPikaH3FlexSampling knots=1000,~750,~500,~250,~100,~40,~0
            8 RandomNoise noise_seed=0
            9 MiniMaxH3ReferenceToVideo clip=@2 vae=@3 audio_vae=@4 prompt= ref_images.ref_image_0=@20
            10 BasicGuider model=@5 conditioning=@9
            11 SamplerCustomAdvanced noise=@8 guider=@10 sampler=@7 sigmas=@7/1 latent_image=@9/1
            12 VAEDecode samples=@11 vae=@3
            13 VAEDecodeAudio samples=@11 vae=@4
            14 CreateVideo images=@12 audio=@13
            15 SaveVideo video=@14
            20 LoadImage image="),
        ("minimax-h3-video-t2v", "0 | - | - | - | - | minimax_h3_ref2va_pruned_int8_convrot | pika_h3_flex_ref2va_v1_bf16 1", @"
            1 UNETLoader unet_name=minimax_h3_ref2va_pruned_int8_convrot.safetensors
            2 CLIPLoader clip_name=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
            3 VAELoader vae_name=minimax_h3_sol_vae_int8_convrot.safetensors
            4 VAELoader vae_name=minimax_h3_audio_vae_fp32.safetensors
            5 WASPikaH3FlexLoRA model=@1 lora_name=h3video/pika_h3_flex_ref2va_v1_bf16.safetensors strength=1 mode=bypass
            7 WASPikaH3FlexSampling knots=1000,~750,~500,~250,~100,~40,~0
            8 RandomNoise noise_seed=0
            9 MiniMaxH3ReferenceToVideo clip=@2 vae=@3 audio_vae=@4 prompt=
            10 BasicGuider model=@5 conditioning=@9
            11 SamplerCustomAdvanced noise=@8 guider=@10 sampler=@7 sigmas=@7/1 latent_image=@9/1
            12 VAEDecode samples=@11 vae=@3
            13 VAEDecodeAudio samples=@11 vae=@4
            14 CreateVideo images=@12 audio=@13
            15 SaveVideo video=@14"),
        ("moss-image-t2i", "0 | 25 | 2.5 | er_sde | simple | moss_image_sft_int8_convrot | no LoRA", @"
            9 SaveImage images=@18:8
            18:1 UNETLoader unet_name=moss_image_sft_int8_convrot.safetensors
            18:2 CLIPLoader clip_name=qwen3.5_9b_w4a8_gptq.safetensors
            18:3 VAELoader vae_name=flux2-vae_small.safetensors
            18:4 CLIPTextEncode text= clip=@18:2
            18:5 CLIPTextEncode text= clip=@18:2
            18:6 EmptyFlux2LatentImage
            18:7 KSampler seed=0 steps=25 cfg=2.5 sampler_name=er_sde scheduler=simple denoise=1 model=@18:15 positive=@18:4 negative=@18:5 latent_image=@18:6
            18:8 VAEDecode samples=@18:7 vae=@18:3
            18:15 SkipLayerGuidanceDiTSimple model=@18:1"),
        ("qwen21-edit", "447606998181262 | 25 | 1 | euler | simple | qwen_image_2.1_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453 vae=@459:454 images.image_1=@459:500
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:458 vae=@459:454
            459:458 KSampler seed=447606998181262 steps=25 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@459:480 positive=@459:452 negative=@459:452/1 latent_image=@459:452/2
            459:480 QwenImage21Cache model=@459:451
            459:500 LoadImage image="),
        ("qwen21-i2i", "447606998181262 | 25 | 1 | euler | simple | qwen_image_2.1_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:458 vae=@459:454
            459:458 KSampler seed=447606998181262 steps=25 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@459:480 positive=@459:452 negative=@459:452/1 latent_image=@459:502
            459:480 QwenImage21Cache model=@459:451
            459:500 LoadImage image=
            459:501 ImageScale image=@459:500
            459:502 VAEEncode pixels=@459:501 vae=@459:454"),
        ("qwen21-inpaint", "447606998181262 | 25 | 1 | euler | simple | qwen_image_2.1_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:505
            459:451 UNETLoader unet_name=qwen_image_2.1_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:458 vae=@459:454
            459:458 KSampler seed=447606998181262 steps=25 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@459:480 positive=@459:452 negative=@459:452/1 latent_image=@459:504
            459:480 QwenImage21Cache model=@459:451
            459:500 LoadImage image=
            459:501 LoadImageMask image=
            459:502 InpaintCropImproved image=@459:500 mask=@459:501
            459:503 VAEEncode pixels=@459:502/1 vae=@459:454
            459:504 SetLatentNoiseMask samples=@459:503 mask=@459:502/2
            459:505 InpaintStitchImproved stitcher=@459:502 inpainted_image=@459:457"),
        ("qwen21-t2i", "447606998181262 | 25 | 1 | euler | simple | qwen_image_2.1_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:456 EmptyLatentImage
            459:457 VAEDecode samples=@459:458 vae=@459:454
            459:458 KSampler seed=447606998181262 steps=25 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@459:480 positive=@459:452 negative=@459:452/1 latent_image=@459:456
            459:480 QwenImage21Cache model=@459:451"),
        ("qwen21-turbo-edit", "531123706903762 | 8 | 1 | euler | - | qwen_image_2.1_turbo_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_turbo_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453 vae=@459:454 images.image_1=@459:500
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:486 vae=@459:454
            459:484 ManualSigmas sigmas=1.0,~0.978453,~0.95418,~0.926626,~0.89508,~0.845148,~0.704534,~0.414568,~0
            459:486 SamplerCustomAdvanced noise=@459:488 guider=@459:489 sampler=@459:487 sigmas=@459:484 latent_image=@459:452/2
            459:487 KSamplerSelect sampler_name=euler
            459:488 RandomNoise noise_seed=531123706903762
            459:489 CFGGuider cfg=1 model=@459:490 positive=@459:452 negative=@459:452/1
            459:490 QwenImage21Cache model=@459:451
            459:500 LoadImage image="),
        ("qwen21-turbo-i2i", "531123706903762 | - | 1 | euler | - | qwen_image_2.1_turbo_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_turbo_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:486 vae=@459:454
            459:484 ManualSigmas sigmas=1.0,~0.978453,~0.95418,~0.926626,~0.89508,~0.845148,~0.704534,~0.414568,~0
            459:486 SamplerCustomAdvanced noise=@459:488 guider=@459:489 sampler=@459:487 sigmas=@459:503/1 latent_image=@459:502
            459:487 KSamplerSelect sampler_name=euler
            459:488 RandomNoise noise_seed=531123706903762
            459:489 CFGGuider cfg=1 model=@459:490 positive=@459:452 negative=@459:452/1
            459:490 QwenImage21Cache model=@459:451
            459:500 LoadImage image=
            459:501 ImageScale image=@459:500
            459:502 VAEEncode pixels=@459:501 vae=@459:454
            459:503 SplitSigmasDenoise sigmas=@459:484 denoise=0.6"),
        ("qwen21-turbo-inpaint", "531123706903762 | - | 1 | euler | - | qwen_image_2.1_turbo_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:506
            459:451 UNETLoader unet_name=qwen_image_2.1_turbo_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:486 vae=@459:454
            459:484 ManualSigmas sigmas=1.0,~0.978453,~0.95418,~0.926626,~0.89508,~0.845148,~0.704534,~0.414568,~0
            459:486 SamplerCustomAdvanced noise=@459:488 guider=@459:489 sampler=@459:487 sigmas=@459:505/1 latent_image=@459:504
            459:487 KSamplerSelect sampler_name=euler
            459:488 RandomNoise noise_seed=531123706903762
            459:489 CFGGuider cfg=1 model=@459:490 positive=@459:452 negative=@459:452/1
            459:490 QwenImage21Cache model=@459:451
            459:500 LoadImage image=
            459:501 LoadImageMask image=
            459:502 InpaintCropImproved image=@459:500 mask=@459:501
            459:503 VAEEncode pixels=@459:502/1 vae=@459:454
            459:504 SetLatentNoiseMask samples=@459:503 mask=@459:502/2
            459:505 SplitSigmasDenoise sigmas=@459:484 denoise=1
            459:506 InpaintStitchImproved stitcher=@459:502 inpainted_image=@459:457"),
        ("qwen21-turbo-t2i", "531123706903762 | 8 | 1 | euler | - | qwen_image_2.1_turbo_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_turbo_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:456 EmptyLatentImage
            459:457 VAEDecode samples=@459:486 vae=@459:454
            459:484 ManualSigmas sigmas=1.0,~0.978453,~0.95418,~0.926626,~0.89508,~0.845148,~0.704534,~0.414568,~0
            459:486 SamplerCustomAdvanced noise=@459:488 guider=@459:489 sampler=@459:487 sigmas=@459:484 latent_image=@459:456
            459:487 KSamplerSelect sampler_name=euler
            459:488 RandomNoise noise_seed=531123706903762
            459:489 CFGGuider cfg=1 model=@459:490 positive=@459:452 negative=@459:452/1
            459:490 QwenImage21Cache model=@459:451"),
        ("qwen21-turbo-upscale", "531123706903762 | - | 1 | euler | - | qwen_image_2.1_turbo_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_turbo_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:486 vae=@459:454
            459:484 ManualSigmas sigmas=1.0,~0.978453,~0.95418,~0.926626,~0.89508,~0.845148,~0.704534,~0.414568,~0
            459:486 SamplerCustomAdvanced noise=@459:488 guider=@459:489 sampler=@459:487 sigmas=@459:505/1 latent_image=@459:504
            459:487 KSamplerSelect sampler_name=euler
            459:488 RandomNoise noise_seed=531123706903762
            459:489 CFGGuider cfg=1 model=@459:490 positive=@459:452 negative=@459:452/1
            459:490 QwenImage21Cache model=@459:451
            459:500 LoadImage image=
            459:501 UpscaleModelLoader model_name=4x-UltraSharpV2.safetensors
            459:502 ImageUpscaleWithModel upscale_model=@459:501 image=@459:500
            459:503 ImageScale image=@459:502
            459:504 VAEEncode pixels=@459:503 vae=@459:454
            459:505 SplitSigmasDenoise sigmas=@459:484 denoise=0.3"),
        ("qwen21-upscale", "447606998181262 | 25 | 1 | euler | simple | qwen_image_2.1_int8_convrot | no LoRA", @"
            461 SaveImage images=@459:457
            459:451 UNETLoader unet_name=qwen_image_2.1_int8_convrot.safetensors
            459:452 TextEncodeQwenImage21 prompt= negative_prompt= clip=@459:453
            459:453 CLIPLoader clip_name=qwen3vl_8b_int8_convrot.safetensors
            459:454 VAELoader vae_name=qwen_image_2.1_vae_bf16.safetensors
            459:457 VAEDecode samples=@459:458 vae=@459:454
            459:458 KSampler seed=447606998181262 steps=25 cfg=1 sampler_name=euler scheduler=simple denoise=1 model=@459:480 positive=@459:452 negative=@459:452/1 latent_image=@459:504
            459:480 QwenImage21Cache model=@459:451
            459:500 LoadImage image=
            459:501 UpscaleModelLoader model_name=4x-UltraSharpV2.safetensors
            459:502 ImageUpscaleWithModel upscale_model=@459:501 image=@459:500
            459:503 ImageScale image=@459:502
            459:504 VAEEncode pixels=@459:503 vae=@459:454"),
        ("upscale-model", "- | - | - | - | - | - | -", @"
            1 LoadImage image=
            2 UpscaleModelLoader model_name=4x-UltraSharpV2.safetensors
            3 ImageUpscaleWithModel upscale_model=@2 image=@1
            4 ImageScale image=@3
            5 SaveImage images=@4"),
    };
}
