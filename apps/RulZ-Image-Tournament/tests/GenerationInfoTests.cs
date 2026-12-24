using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using RulZ.ImageTournament;

// Tests for GenerationInfo. The PNG files are built here, and every prompt and name is made up.
static class GenerationInfoTests
{
    static Action<bool, string> check;

    public static void Run(Action<bool, string> checker)
    {
        check = checker;
        NotPng();
        A1111();
        TextBlocks();
        Damaged();
        Comfy();
        ComfyCustomSampler();
        ComfyLoraStyles();
        ComfyLinks();
        ComfyOddGraphs();
        BothBlocks();
        Limits();
        Comparing();
        FirstDifferences();
    }

    // ---- building PNG files ----

    static void Chunk(Stream png, string type, byte[] data)
    {
        int n = data.Length;
        png.Write(new[] { (byte)(n >> 24), (byte)(n >> 16), (byte)(n >> 8), (byte)n }, 0, 4);
        png.Write(Encoding.ASCII.GetBytes(type), 0, 4);
        png.Write(data, 0, n);
        png.Write(new byte[4], 0, 4); // the CRC is not checked
    }

    static byte[] Join(params byte[][] parts)
    {
        var all = new MemoryStream();
        foreach (byte[] part in parts) all.Write(part, 0, part.Length);
        return all.ToArray();
    }

    static byte[] Z(byte[] data)
    {
        var packed = new MemoryStream();
        packed.WriteByte(0x78);
        packed.WriteByte(0x9C);
        using (var deflate = new DeflateStream(packed, CompressionMode.Compress, true))
            deflate.Write(data, 0, data.Length);
        packed.Write(new byte[4], 0, 4); // Adler-32, not read
        return packed.ToArray();
    }

    static byte[] U(string text) { return Encoding.UTF8.GetBytes(text); }
    static byte[] Latin(string text) { return Encoding.GetEncoding(28591).GetBytes(text); }

    static KeyValuePair<string, byte[]> TextRaw(string keyword, byte[] text)
    {
        return new KeyValuePair<string, byte[]>("tEXt", Join(U(keyword), new byte[1], text));
    }

    static KeyValuePair<string, byte[]> Text(string keyword, string text) { return TextRaw(keyword, U(text)); }

    static KeyValuePair<string, byte[]> ZText(string keyword, byte[] text)
    {
        return new KeyValuePair<string, byte[]>("zTXt", Join(U(keyword), new byte[2], Z(text)));
    }

    static KeyValuePair<string, byte[]> IText(string keyword, string text, bool compressed)
    {
        byte[] head = { 0, (byte)(compressed ? 1 : 0), 0 };
        byte[] tags = Join(U("en"), new byte[1], U(keyword), new byte[1]);
        return new KeyValuePair<string, byte[]>("iTXt",
            Join(U(keyword), head, tags, compressed ? Z(U(text)) : U(text)));
    }

    static byte[] Build(KeyValuePair<string, byte[]>[] before, params KeyValuePair<string, byte[]>[] after)
    {
        var png = new MemoryStream();
        png.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }, 0, 8);
        Chunk(png, "IHDR", new byte[] { 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0 });
        foreach (var chunk in before) Chunk(png, chunk.Key, chunk.Value);
        Chunk(png, "IDAT", Z(new byte[4]));
        foreach (var chunk in after) Chunk(png, chunk.Key, chunk.Value);
        Chunk(png, "IEND", new byte[0]);
        return png.ToArray();
    }

    static byte[] Png(params KeyValuePair<string, byte[]>[] chunks) { return Build(chunks); }

    // Graphs are written with ' for " to stay readable.
    static string Q(string json) { return json.Replace('\'', '"'); }

    static byte[] Graph(string json) { return Png(Text("prompt", Q(json))); }

    static GenerationInfo ReadGraph(string json)
    {
        return GenerationInfo.Read(Graph(json)) ?? new GenerationInfo { Problem = "(null)" };
    }

    static void Equal(string actual, string expected, string what)
    {
        check(actual == expected, what + ": expected [" + expected + "], got [" + actual + "]");
    }

    static void Loras(GenerationInfo info, string expected, string what)
    {
        Equal(string.Join("; ", info.Loras.ToArray()), expected.Replace('*', '\u00d7'), what);
    }

    // ---- the tests ----

    static void NotPng()
    {
        check(GenerationInfo.Read(null) == null, "null bytes give null");
        check(GenerationInfo.Read(new byte[0]) == null, "no bytes give null");
        check(GenerationInfo.Read(U("GIF89a, not a PNG at all")) == null, "another format gives null");
        check(GenerationInfo.Read(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }) == null, "a bare signature");
        check(GenerationInfo.Read(Png()) == null, "a PNG without text blocks gives null");
        check(GenerationInfo.Read(Png(Text("Comment", "Steps: 1"))) == null, "another keyword gives null");
        check(GenerationInfo.Read(Png(Text("parameters", "{'a': 1}"))) == null, "unknown parameters give null");
        check(GenerationInfo.Read(Png(Text("prompt", "just some words"))) == null, "a prompt that isn't JSON");
        check(GenerationInfo.Read(Graph("{'1': {'class_type': 'LoadImage', 'inputs': {}}}")) == null,
            "a graph without a sampler gives null");
        check(GenerationInfo.Read(Graph("[1, 2]")) == null, "a JSON list gives null");
    }

    const string Parameters =
        "a red apple on a wooden table <lora:soft_light:0.8>,\nmorning sun <lora:detail-v1.5:1.0> <lora:off:0>"
        + " <lora:plain>\nNegative prompt: blurry, <lora:ignored:1>\n"
        + "Steps: 20, Sampler: Euler a, Schedule type: Karras, CFG scale: 7, Seed: 123456789, Size: 512x768, "
        + "Model hash: abc, Model: orchard_v2, Lora hashes: \"soft_light: 12, detail-v1.5: 34\", "
        + "Hashes: {\"model\": \"abc\", \"x, Seed: 9\": \"d\"}, Version: v1";

    static void A1111()
    {
        GenerationInfo info = GenerationInfo.Read(Png(Text("parameters", Parameters)));
        check(info != null, "A1111 parameters are read");
        if (info == null) return;
        Equal(info.Model, "orchard_v2", "A1111 model");
        Equal(info.Seed, "123456789", "A1111 seed");
        Equal(info.Steps, "20", "A1111 steps");
        Equal(info.Cfg, "7", "A1111 CFG");
        Equal(info.Sampler, "Euler a", "A1111 sampler");
        Equal(info.Scheduler, "Karras", "A1111 scheduler");
        check(info.Prompt.StartsWith("a red apple") && info.Prompt.Contains("\nmorning sun")
            && !info.Prompt.Contains("blurry"), "A1111 prompt keeps its lines and leaves the negative out");
        Loras(info, "soft_light * 0.8; detail-v1.5 * 1; plain * 1", "A1111 LoRAs");
        Equal(string.Join("|", info.LoraNames.ToArray()), "soft_light|detail-v1.5|plain", "A1111 LoRA names");
        check(info.Problem == null, "no problem");

        info = GenerationInfo.Read(Png(Text("parameters",
            "a blue boat\r\nSteps: 4, Sampler: LCM, CFG scale: 1.5, Seed: 5, Model: C:\\m\\harbor.safetensors")));
        check(info != null && info.Prompt == "a blue boat" && info.Model == "harbor" && info.Cfg == "1.5"
            && info.Scheduler == null && info.Loras.Count == 0, "A1111 without a negative prompt or schedule");

        info = GenerationInfo.Read(Png(Text("parameters", "a green hill\nNegative prompt: fog")));
        check(info != null && info.Prompt == "a green hill" && info.Steps == null, "A1111 without a settings line");

        info = GenerationInfo.Read(Png(Text("parameters", "Steps: 8, Seed: 2")));
        check(info != null && info.Prompt == null && info.Seed == "2", "A1111 with an empty prompt");
    }

    static void TextBlocks()
    {
        const string tail = "\nSteps: 1, Seed: 3";
        Func<KeyValuePair<string, byte[]>, string> prompt = chunk =>
        {
            GenerationInfo info = GenerationInfo.Read(Png(chunk));
            return info == null ? null : info.Prompt;
        };
        const string accented = "caf\u00e9 terrace";
        Equal(prompt(TextRaw("parameters", U(accented + tail))), accented, "UTF-8 in tEXt");
        Equal(prompt(TextRaw("parameters", Latin(accented + tail))), accented, "Latin-1 in tEXt");
        Equal(prompt(ZText("parameters", U(accented + tail))), accented, "zTXt");
        Equal(prompt(IText("parameters", accented + tail, false)), accented, "iTXt");
        Equal(prompt(IText("parameters", accented + tail, true)), accented, "compressed iTXt");

        GenerationInfo after = GenerationInfo.Read(Build(new KeyValuePair<string, byte[]>[0],
            Text("parameters", "after the pixels" + tail)));
        check(after != null && after.Prompt == "after the pixels", "text after IDAT");

        byte[] late = Join(Png(), Png(Text("parameters", "too late" + tail)));
        check(GenerationInfo.Read(late) == null, "nothing after IEND is read");
    }

    static void Damaged()
    {
        byte[] good = Png(Text("parameters", "a tall tree\nSteps: 1, Seed: 3"));
        byte[] huge = Join(good);
        Array.Resize(ref huge, huge.Length - 12); // drop IEND
        huge = Join(huge, new byte[] { 255, 255, 255, 255 }, U("tEXt"), U("abc"));
        check(GenerationInfo.Read(huge) != null, "a corrupt length later on keeps what was read");

        byte[] broken = Join(good);
        broken[8] = 255; // the IHDR length
        check(GenerationInfo.Read(broken) == null, "a corrupt first length gives null");

        for (int length = 0; length < good.Length; length++)
        {
            var cut = new byte[length];
            Array.Copy(good, cut, length);
            GenerationInfo.Read(cut); // must not throw
        }
        check(true, "every cut-off length is handled");

        var bad = new KeyValuePair<string, byte[]>("zTXt", Join(U("parameters"), new byte[2], U("xx not zlib")));
        check(GenerationInfo.Read(Png(bad)) == null, "bad compressed data gives null");
        var empty = new KeyValuePair<string, byte[]>("iTXt", Join(U("prompt"), new byte[1]));
        check(GenerationInfo.Read(Png(empty)) == null, "a short iTXt gives null");
    }

    const string Basic = @"{
      '4': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'sdxl\\orchard_v2.safetensors'}},
      '10': {'class_type': 'LoraLoader', 'inputs': {'lora_name': 'style/first.safetensors',
             'strength_model': 0.8, 'strength_clip': 0.5, 'model': ['4', 0], 'clip': ['4', 1]}},
      '11': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'lora_name': 'second.safetensors',
             'strength_model': 1.0, 'model': ['10', 0]}},
      '12': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'lora_name': 'zero.safetensors',
             'strength_model': 0, 'model': ['11', 0]}},
      '13': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'lora_name': 'None',
             'strength_model': 1, 'model': ['12', 0]}},
      '6': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'a red apple', 'clip': ['10', 1]}},
      '7': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'blurry', 'clip': ['10', 1]}},
      '5': {'class_type': 'EmptyLatentImage', 'inputs': {'width': 512, 'height': 512, 'batch_size': 1}},
      '3': {'class_type': 'KSampler', 'inputs': {'seed': 18446744073709551615, 'steps': 25, 'cfg': 7.0,
             'sampler_name': 'dpmpp_2m', 'scheduler': 'karras', 'denoise': 1, 'model': ['13', 0],
             'positive': ['6', 0], 'negative': ['7', 0], 'latent_image': ['5', 0]}},
      '8': {'class_type': 'VAEDecode', 'inputs': {'samples': ['3', 0], 'vae': ['4', 2]}},
      '9': {'class_type': 'SaveImage', 'inputs': {'filename_prefix': 'out', 'images': ['8', 0]}}
    }";

    static void Comfy()
    {
        GenerationInfo info = ReadGraph(Basic);
        check(info.Problem == null, "the basic graph is read");
        Equal(info.Model, "orchard_v2", "model without folder and extension");
        Equal(info.Seed, "18446744073709551615", "a 64-bit seed stays exact");
        Equal(info.Steps, "25", "steps");
        Equal(info.Cfg, "7", "cfg");
        Equal(info.Sampler, "dpmpp_2m", "sampler");
        Equal(info.Scheduler, "karras", "scheduler");
        Equal(info.Prompt, "a red apple", "positive prompt");
        Loras(info, "first * 0.8; second * 1", "LoRA chain in the order applied, disabled ones left out");

        GenerationInfo zipped = GenerationInfo.Read(Png(ZText("prompt", U(Q(Basic)))));
        check(zipped != null && zipped.Steps == "25", "a compressed graph");

        info = ReadGraph(@"{
          '1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'harbor.gguf'}},
          '2': {'class_type': 'CLIPTextEncodeFlux', 'inputs': {'clip_l': 'a blue boat', 't5xxl': 'a blue boat',
                 'guidance': 3.5}},
          '3': {'class_type': 'ConditioningZeroOut', 'inputs': {'conditioning': ['2', 0]}},
          '4': {'class_type': 'KSamplerAdvanced', 'inputs': {'add_noise': 'enable', 'noise_seed': 1.5e3,
                 'steps': 8, 'cfg': NaN, 'sampler_name': 'euler', 'scheduler': 'simple', 'model': ['1', 0],
                 'positive': ['2', 0], 'negative': ['3', 0], 'extra': [Infinity, -Infinity, 1e999]}},
          '5': {'class_type': 'KSamplerAdvanced', 'inputs': {'add_noise': 'disable', 'noise_seed': 0,
                 'steps': 8, 'cfg': 1, 'sampler_name': 'euler', 'scheduler': 'simple', 'model': ['1', 0],
                 'positive': ['2', 0], 'negative': ['3', 0], 'latent_image': ['4', 0]}},
          '6': {'class_type': 'VAEDecode', 'inputs': {'samples': ['5', 0]}},
          '7': {'class_type': 'PreviewImage', 'inputs': {'images': ['6', 0]}}
        }");
        Equal(info.Seed, "1500", "noise_seed of the first pass, without an exponent");
        Equal(info.Cfg, "1", "cfg of the last pass");
        Equal(info.Prompt, "a blue boat", "clip_l and t5xxl joined once");
        Equal(info.Model, "harbor", "unet_name");

        info = ReadGraph(@"{'1': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 2, 'cfg': NaN}},
          '2': {'class_type': 'SaveImage', 'inputs': {'images': ['1', 0]}}}");
        check(info.Cfg == null && info.Steps == "2", "NaN is read and not shown");
    }

    static void ComfyCustomSampler()
    {
        GenerationInfo info = ReadGraph(@"{
          '1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'meadow.safetensors'}},
          '2': {'class_type': 'DualCLIPLoader', 'inputs': {'clip_name1': 'a.safetensors'}},
          '3': {'class_type': 'CLIPTextEncode', 'inputs': {'text': ['20', 0], 'clip': ['2', 0]}},
          '20': {'class_type': 'PrimitiveStringMultiline', 'inputs': {'value': 'a quiet meadow'}},
          '4': {'class_type': 'FluxGuidance', 'inputs': {'guidance': 3.5, 'conditioning': ['3', 0]}},
          '5': {'class_type': 'BasicGuider', 'inputs': {'model': ['11', 0], 'conditioning': ['4', 0]}},
          '6': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': 42}},
          '7': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'res_multistep'}},
          '8': {'class_type': 'BasicScheduler', 'inputs': {'scheduler': 'beta', 'steps': ['21', 0],
                 'denoise': 1, 'model': ['11', 0]}},
          '21': {'class_type': 'PrimitiveInt', 'inputs': {'value': 30}},
          '9': {'class_type': 'SplitSigmas', 'inputs': {'sigmas': ['8', 0], 'step': 1}},
          '10': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['6', 0], 'guider': ['5', 0],
                  'sampler': ['7', 0], 'sigmas': ['9', 1], 'latent_image': ['13', 0]}},
          '11': {'class_type': 'ModelSamplingFlux', 'inputs': {'model': ['1', 0]}},
          '13': {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': 8}},
          '14': {'class_type': 'VAEDecode', 'inputs': {'samples': ['10', 0]}},
          '15': {'class_type': 'SaveImage', 'inputs': {'images': ['14', 0]}}
        }");
        Equal(info.Seed, "42", "custom sampler seed");
        Equal(info.Steps, "30", "steps through the sigmas and a primitive");
        Equal(info.Scheduler, "beta", "scheduler through the sigmas");
        Equal(info.Sampler, "res_multistep", "sampler through its selector");
        Equal(info.Model, "meadow", "model through the guider");
        Equal(info.Prompt, "a quiet meadow", "prompt through the guider and a primitive");
        check(info.Cfg == null, "a basic guider has no cfg");

        info = ReadGraph(@"{
          '1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'm.ckpt'}},
          '2': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'a kite'}},
          '3': {'class_type': 'CFGGuider', 'inputs': {'model': ['1', 0], 'positive': ['2', 0], 'cfg': 4.5}},
          '4': {'class_type': 'DisableNoise', 'inputs': {}},
          '5': {'class_type': 'SamplerCustom', 'inputs': {'noise_seed': 7, 'cfg': 2, 'model': ['1', 0],
                 'positive': ['2', 0], 'sampler': ['6', 0], 'sigmas': ['7', 0]}},
          '6': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
          '7': {'class_type': 'BasicScheduler', 'inputs': {'scheduler': 'normal', 'steps': 12}},
          '8': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['4', 0], 'guider': ['3', 0],
                 'sampler': ['6', 0], 'sigmas': ['7', 0], 'latent_image': ['5', 0]}},
          '9': {'class_type': 'SaveImage', 'inputs': {'images': ['8', 0]}}
        }");
        check(info.Cfg == "4.5" && info.Seed == "7" && info.Steps == "12" && info.Prompt == "a kite"
            && info.Model == "m", "CFGGuider, and the seed from the pass before a noiseless one");
    }

    static void ComfyLoraStyles()
    {
        GenerationInfo info = ReadGraph(@"{
          '1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'base.safetensors'}},
          '2': {'class_type': 'Power Lora Loader (rgthree)', 'inputs': {
                 'PowerLoraLoaderHeaderWidget': {'type': 'PowerLoraLoaderHeaderWidget'},
                 'lora_1': {'on': true, 'lora': 'x\\warm.safetensors', 'strength': 0.6},
                 'lora_2': {'on': false, 'lora': 'cold.safetensors', 'strength': 1},
                 'lora_3': {'on': true, 'lora': 'None', 'strength': 1},
                 'lora_4': {'on': true, 'lora': 'flat.safetensors', 'strength': 0},
                 'lora_5': {'on': true, 'lora': 'grain.safetensors', 'strength': -0.25},
                 'model': ['1', 0]}},
          '3': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 1, 'model': ['2', 0]}},
          '4': {'class_type': 'SaveImage', 'inputs': {'images': ['3', 0]}}
        }");
        Loras(info, "warm * 0.6; grain * -0.25", "power LoRA loader");
        Equal(info.Model, "base", "model behind a power LoRA loader");

        info = ReadGraph(@"{
          '1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'base.safetensors'}},
          '2': {'class_type': 'LoRA Stacker', 'inputs': {'input_mode': 'simple', 'lora_count': 2,
                 'lora_name_1': 'one.safetensors', 'lora_wt_1': 0.5, 'model_str_1': 9,
                 'lora_name_2': 'None', 'lora_wt_2': 1,
                 'lora_name_3': 'beyond.safetensors', 'lora_wt_3': 1}},
          '3': {'class_type': 'CR LoRA Stack', 'inputs': {'switch_1': 'On', 'lora_name_1': 'two.safetensors',
                 'model_weight_1': 0.7, 'switch_2': 'Off', 'lora_name_2': 'no.safetensors',
                 'model_weight_2': 1, 'lora_stack': ['2', 0]}},
          '4': {'class_type': 'CR Apply LoRA Stack', 'inputs': {'model': ['1', 0], 'lora_stack': ['3', 0]}},
          '5': {'class_type': 'Lora Loader Stack (rgthree)', 'inputs': {'lora_01': 'three.safetensors',
                 'strength_01': 0.4, 'lora_02': 'None', 'strength_02': 1, 'model': ['4', 0]}},
          '6': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 1, 'model': ['5', 0]}},
          '7': {'class_type': 'SaveImage', 'inputs': {'images': ['6', 0]}}
        }");
        Loras(info, "one * 0.5; two * 0.7; three * 0.4", "LoRA stacks");

        info = ReadGraph(@"{
          '1': {'class_type': 'WanVideoLoraSelect', 'inputs': {'lora': 'early.safetensors', 'strength': 1}},
          '2': {'class_type': 'WanVideoLoraSelect', 'inputs': {'lora': 'late.safetensors', 'strength': 0.5,
                 'prev_lora': ['1', 0]}},
          '3': {'class_type': 'WanVideoModelLoader', 'inputs': {'model': 'sea.safetensors', 'lora': ['2', 0]}},
          '4': {'class_type': 'WanVideoTextEncode', 'inputs': {'positive_prompt': 'waves',
                 'negative_prompt': 'still'}},
          '5': {'class_type': 'WanVideoSampler', 'inputs': {'seed': 6, 'steps': 7, 'model': ['3', 0],
                 'text_embeds': ['4', 0]}},
          '6': {'class_type': 'VHS_VideoCombine', 'inputs': {'images': ['5', 0]}}
        }");
        Loras(info, "early * 1; late * 0.5", "LoRAs hanging off a loader");
        check(info.Model == "sea" && info.Prompt == "waves", "a video loader and its text encoder");

        info = ReadGraph(@"{
          '1': {'class_type': 'PrimitiveString', 'inputs': {'value': 'dune.safetensors'}},
          '2': {'class_type': 'DiffusionModelLoaderKJ', 'inputs': {'model_name': ['1', 0]}},
          '3': {'class_type': 'PatchModel', 'inputs': {'model_name': 'helper.pth', 'model': ['2', 0]}},
          '4': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 1, 'model': ['3', 0]}},
          '5': {'class_type': 'SaveImage', 'inputs': {'images': ['4', 0]}}
        }");
        Equal(info.Model, "dune", "a patch node's own model is not the model");
    }

    static void ComfyLinks()
    {
        GenerationInfo info = ReadGraph(@"{
          '1': {'class_type': 'Seed (rgthree)', 'inputs': {'seed': 99}},
          '2': {'class_type': 'PrimitiveFloat', 'inputs': {'value': 2.5}},
          '3': {'class_type': 'Int Literal', 'inputs': {'int': 6}},
          '4': {'class_type': 'PrimitiveString', 'inputs': {'value': 'a paper boat'}},
          '5': {'class_type': 'StringConcatenate', 'inputs': {'string_a': ['4', 0], 'string_b': 'on a pond',
                 'delimiter': ', '}},
          '6': {'class_type': 'CLIPTextEncode', 'inputs': {'text': ['5', 0]}},
          '7': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'soft clouds'}},
          '8': {'class_type': 'ConditioningCombine', 'inputs': {'conditioning_1': ['6', 0],
                 'conditioning_2': ['7', 0]}},
          '9': {'class_type': 'ConditioningCombine', 'inputs': {'conditioning_1': ['8', 0],
                 'conditioning_2': ['7', 0]}},
          '10': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'noise'}},
          '11': {'class_type': 'ControlNetApplyAdvanced', 'inputs': {'positive': ['9', 0],
                  'negative': ['10', 0]}},
          '12': {'class_type': 'KSampler', 'inputs': {'seed': ['1', 0], 'steps': ['3', 0], 'cfg': ['2', 0],
                  'positive': ['11', 0], 'negative': ['11', 1]}},
          '13': {'class_type': 'SaveImage', 'inputs': {'images': ['12', 0]}}
        }");
        Equal(info.Seed, "99", "seed through a link");
        Equal(info.Steps, "6", "int through a link");
        Equal(info.Cfg, "2.5", "float through a link");
        Equal(info.Prompt, "a paper boat, on a pond\nsoft clouds", "joined strings and combined conditioning");

        info = ReadGraph(@"{
          '1': {'class_type': 'Efficient Loader', 'inputs': {'ckpt_name': 'lake.safetensors',
                 'lora_name': 'tint.safetensors', 'lora_model_strength': 0.3, 'positive': 'a calm lake',
                 'negative': 'rain'}},
          '2': {'class_type': 'KSampler (Efficient)', 'inputs': {'seed': 4, 'steps': 9, 'model': ['1', 0],
                 'positive': ['1', 1], 'negative': ['1', 2]}},
          '3': {'class_type': 'SaveImage', 'inputs': {'images': ['2', 5]}}
        }");
        check(info.Prompt == "a calm lake" && info.Model == "lake" && info.Seed == "4",
            "a custom sampler with a seed and steps, and a loader holding the prompt");
        Loras(info, "tint * 0.3", "the loader's own LoRA");
    }

    static void ComfyOddGraphs()
    {
        GenerationInfo info = ReadGraph(@"{
          '1': {'class_type': 'Loop', 'inputs': {'model': ['2', 0], 'value': ['2', 0], 'text': ['2', 0],
                 'conditioning': ['2', 0]}},
          '2': {'class_type': 'Loop', 'inputs': {'model': ['1', 0], 'value': ['1', 0], 'text': ['1', 0],
                 'conditioning': ['1', 0]}},
          '3': {'class_type': 'KSampler', 'inputs': {'seed': ['1', 0], 'steps': 3, 'model': ['1', 0],
                 'positive': ['1', 0], 'latent_image': ['3', 0], 'add_noise': 'disable'}},
          '4': {'class_type': 'SaveImage', 'inputs': {'images': ['3', 0]}}
        }");
        check(info.Steps == "3" && info.Seed == null && info.Model == null && info.Prompt == null,
            "loops end");

        check(GenerationInfo.Read(Graph("{'1': {'class_type': 'A', 'inputs': {'images': ['2', 0]}},"
            + "'2': {'class_type': 'B', 'inputs': {'images': ['1', 0]}}}")) == null, "a loop without a sampler");

        info = ReadGraph(@"{
          '1': {'class_type': 'KSampler', 'inputs': {'seed': 11, 'steps': 1}},
          '2': {'class_type': 'SaveLatent', 'inputs': {'samples': ['1', 0]}}
        }");
        Equal(info.Seed, "11", "no image output: found from the end of the graph");

        info = ReadGraph(@"{
          '1': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'steps': 1}},
          '2': {'class_type': 'KSampler', 'inputs': {'seed': 2, 'steps': 1}},
          '3': {'class_type': 'PreviewImage', 'inputs': {'images': ['1', 0]}},
          '4': {'class_type': 'SaveImage', 'inputs': {'images': ['2', 0]}}
        }");
        Equal(info.Seed, "2", "a saved image counts before a preview");
    }

    static void BothBlocks()
    {
        var parameters = Text("parameters", "from the parameters\nSteps: 1, Seed: 3");
        GenerationInfo info = GenerationInfo.Read(Png(parameters, Text("prompt", Q(Basic))));
        check(info != null && info.Steps == "25", "the ComfyUI graph wins");
        info = GenerationInfo.Read(Png(Text("prompt", "{}"), parameters));
        check(info != null && info.Prompt == "from the parameters", "an empty graph falls back to the parameters");
        info = GenerationInfo.Read(Png(Text("prompt", "{broken"), parameters));
        check(info != null && info.Seed == "3", "a broken graph falls back to the parameters");
        info = GenerationInfo.Read(Png(Text("prompt", new string('[', 300)), parameters));
        check(info != null && info.Seed == "3" && info.Problem == null, "a too deep graph falls back too");
    }

    static void Limits()
    {
        const string tooLarge = "too large to read";
        Func<KeyValuePair<string, byte[]>, string> problem = chunk =>
        {
            GenerationInfo info = GenerationInfo.Read(Png(chunk));
            return info == null ? null : info.Problem;
        };
        Equal(problem(Text("prompt", new string('[', 201) + new string(']', 201))), tooLarge, "nesting over 200");
        check(GenerationInfo.Read(Png(Text("prompt", new string('[', 200) + new string(']', 200)))) == null,
            "nesting of 200 is read");
        var deep = new StringBuilder();
        for (int i = 0; i < 100000; i++) deep.Append("{\"a\":");
        Equal(problem(Text("prompt", deep.ToString())), tooLarge, "very deep nesting");

        string big = "{\"a\": \"" + new string('x', 17 * 1024 * 1024) + "\"}";
        Equal(problem(Text("prompt", big)), tooLarge, "more than 16 MB of JSON");
        Equal(problem(ZText("prompt", U(big))), tooLarge, "more than 16 MB of compressed JSON");
        var bomb = new byte[40 * 1024 * 1024];
        Equal(problem(ZText("prompt", bomb)), tooLarge, "a zTXt bomb");
        Equal(problem(ZText("parameters", bomb)), tooLarge, "a zTXt bomb in the parameters");

        var many = new StringBuilder();
        for (int i = 0; i < 1000; i++) many.Append("<lora:n" + i + ":1>");
        GenerationInfo lots = GenerationInfo.Read(Png(Text("parameters", many + "\nSteps: 1")));
        check(lots != null && lots.Loras.Count == 100, "the LoRA list is capped");

        // A long chain must not overflow the stack.
        var chain = new StringBuilder("{'s': {'class_type': 'KSampler', 'inputs': {'seed': ['n0', 0], 'steps': 1,"
            + "'positive': ['n0', 0], 'model': ['n0', 0]}}, 'o': {'class_type': 'SaveImage',"
            + "'inputs': {'images': ['s', 0]}}");
        for (int i = 0; i < 100000; i++)
            chain.Append(",'n" + i + "': {'class_type': 'X', 'inputs': {'value': ['n" + (i + 1)
                + "', 0], 'conditioning': ['n" + (i + 1) + "', 0], 'text': ['n" + (i + 1)
                + "', 0], 'model': ['n" + (i + 1) + "', 0]}}");
        chain.Append('}');
        check(ReadGraph(chain.ToString()).Steps == "1", "a very long chain");
    }

    static void Comparing()
    {
        var a = new GenerationInfo { Model = "m", Seed = "1", Steps = "20", Prompt = "a red apple" };
        var b = new GenerationInfo { Model = "m", Seed = "2", Cfg = "7", Prompt = "a red apple" };
        a.Loras.Add("x \u00d7 1");
        a.Loras.Add("y \u00d7 1");
        b.Loras.Add("y \u00d7 1");
        b.Loras.Add("x \u00d7 1");
        Func<List<KeyValuePair<string, string[]>>, string> show = rows =>
        {
            var parts = new List<string>();
            foreach (var row in rows) parts.Add(row.Key + "=" + string.Join("/", row.Value));
            return string.Join(";", parts.ToArray()).Replace('\u00d7', '*');
        };
        Equal(show(GenerationInfo.Compare(a, b)),
            "Model=m/m/;LoRAs=x * 1, y * 1/y * 1, x * 1/;Seed=1/2/1;Steps=20//1;CFG=/7/1;"
            + "Prompt=a red apple/a red apple/", "compare rows");
        Equal(show(GenerationInfo.Compare(null, new GenerationInfo { Sampler = "euler", Scheduler = "beta" })),
            "Sampler=/euler/1;Scheduler=/beta/1", "compare with one side missing");
        check(GenerationInfo.Compare(null, null).Count == 0, "compare nothing");
        b.Loras.RemoveAt(0);
        check(GenerationInfo.Compare(a, b)[1].Value[2] == "1", "different LoRAs differ");
    }

    static void FirstDifferences()
    {
        const string mark = "\u2026";
        Equal(GenerationInfo.FirstDifference("a short one", "a short two", 40), "a short one", "short text is whole");
        string left = new string('a', 100) + "LEFT" + new string('b', 100);
        string right = new string('a', 100) + "RIGHT" + new string('b', 100);
        string part = GenerationInfo.FirstDifference(left, right, 40);
        Equal(part, mark + new string('a', 10) + "LEFT" + new string('b', 26) + mark, "around the difference");
        Equal(GenerationInfo.FirstDifference(left, left, 8), "aaaaaaaa" + mark, "equal texts give the start");
        Equal(GenerationInfo.FirstDifference("abcdefghij", "abcdefghijklm", 8), mark + "ij", "a is the shorter one");
        Equal(GenerationInfo.FirstDifference(null, "x", 8), "", "no text");
        Equal(GenerationInfo.FirstDifference("abc", null, 2), "ab" + mark, "nothing to compare with");
        Equal(GenerationInfo.FirstDifference("abc", "abd", 0), "", "no room");

        var pairs = new StringBuilder();
        for (int i = 0; i < 30; i++) pairs.Append("\ud83c\udf4e");
        string apples = pairs.ToString();
        bool whole = true;
        foreach (string a in new[] { apples, "x" + apples })
            for (int length = 1; length < 30; length++)
                for (int at = 0; at <= a.Length; at++)
                {
                    string cut = GenerationInfo.FirstDifference(a, a.Substring(0, at) + "?", length).Trim('\u2026');
                    for (int i = 0; i < cut.Length; i++)
                        if (char.IsHighSurrogate(cut[i])) whole &= ++i < cut.Length && char.IsLowSurrogate(cut[i]);
                        else if (char.IsLowSurrogate(cut[i])) whole = false;
                    whole &= cut.Length > 0;
                }
        check(whole, "no surrogate pair is cut");
    }
}
