// Tests for 1.12.0 that need no window: the texts in a PNG, and the settings in ComfyUI graphs, RulZ Studio files and
// Automatic1111 texts. Run from ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using RulZImageGrid;

static class GenerationTests
{
    static Action<bool, string> Check;

    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        PngKinds();
        PngOrder();
        PngDamage();
        PngBombs();
        Recipes();
        Samplers();
        TwoSamplers();
        SaveNodes();
        LinkedValues();
        UnknownNodes();
        Sigmas();
        Guiders();
        Models();
        Loras();
        PowerLoras();
        Hostile();
        Numbers();
        Studio();
        Automatic1111();
        Automatic1111Loras();
        Sources(Path.Combine(dir, "generation"));
        Plans();
    }

    // ───────────────────────── PNG files ─────────────────────────

    static readonly byte[] Signature = { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };

    static byte[] Big(long v) => new[] { (byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8), (byte)v };
    static byte[] Bytes(string s) => Encoding.UTF8.GetBytes(s);
    static byte[] Join(params byte[][] parts) => parts.SelectMany(p => p).ToArray();

    /// <summary>A chunk; its checksum is wrong on purpose, as nothing may depend on it.</summary>
    internal static byte[] Chunk(string type, params byte[][] data) => Join(Big(data.Sum(d => d.Length)), Bytes(type), Join(data), new byte[] { 1, 2, 3, 4 });

    static byte[] Pack(byte[] plain)
    {
        uint a = 1, b = 0;
        foreach (byte x in plain)
        {
            a = (a + x) % 65521;
            b = (b + a) % 65521;
        }
        var packed = new MemoryStream();
        using (var deflate = new DeflateStream(packed, CompressionMode.Compress, true)) deflate.Write(plain, 0, plain.Length);
        return Join(new byte[] { 0x78, 0x9C }, packed.ToArray(), Big(b << 16 | a));
    }

    internal static byte[] TextChunk(string name, string text) => Chunk("tEXt", Bytes(name + "\0" + text));
    static byte[] Zip(string name, byte[] packed) => Chunk("zTXt", Bytes(name + "\0\0"), packed);
    static readonly byte[] Header = Chunk("IHDR", new byte[13]), Picture = Chunk("IDAT", new byte[5000]), End = Chunk("IEND");

    static byte[] Png(params byte[][] chunks) => Join(Signature, Header, Join(chunks), End);

    static string PngText(byte[] file, string name = "prompt") =>
        RulZImageGrid.PngText.Read(new MemoryStream(file), "prompt", "parameters").TryGetValue(name, out string t) ? t : null;

    static void PngKinds()
    {
        const string text = "caf\u00E9 \u65E5\u672C";
        Check(PngText(Png(TextChunk("prompt", "hello"))) == "hello", "tEXt");
        Check(PngText(Png(Chunk("tEXt", Bytes("prompt\0"), new byte[] { (byte)'a', 0xE9 }))) == "a\u00E9", "tEXt in Latin-1, as the standard says");
        Check(PngText(Png(TextChunk("prompt", text))) == text, "tEXt in UTF-8, as programs write it");
        Check(PngText(Png(Zip("prompt", Pack(Bytes(text))))) == text, "zTXt");
        Check(PngText(Png(Chunk("iTXt", Bytes("prompt\0\0\0en\0name\0" + text)))) == text, "iTXt");
        Check(PngText(Png(Chunk("iTXt", Bytes("prompt\0\u0001\0\0\0"), Pack(Bytes(text))))) == text, "packed iTXt");
        var both = Png(TextChunk("prompt", "one"), TextChunk("parameters", "two"), TextChunk("workflow", "three"));
        Check(PngText(both) == "one" && PngText(both, "parameters") == "two", "each by its name");
        Check(RulZImageGrid.PngText.Read(new MemoryStream(both), "prompt").Count == 1, "and only those asked for");
        Check(PngText(Png(TextChunk("Prompt", "x"))) == null, "names are exact");
    }

    /// <summary>Counts what is read of a file.</summary>
    sealed class Counted : MemoryStream
    {
        public long Bytes;
        public Counted(byte[] data) : base(data) { }
        public override int Read(byte[] buffer, int offset, int count)
        {
            int n = base.Read(buffer, offset, count);
            Bytes += n;
            return n;
        }
    }

    static void PngOrder()
    {
        Check(PngText(Png(Picture, Picture, TextChunk("prompt", "late"))) == "late", "a text after the picture counts");
        Check(PngText(Join(Signature, Header, Picture, End, TextChunk("prompt", "x"))) == null, "one after the end of the picture file doesn't");
        Check(PngText(Png(TextChunk("prompt", "a"), Picture, TextChunk("prompt", "a"))) == "a", "the same text twice is that text");
        Check(PngText(Png(TextChunk("prompt", "a"), TextChunk("prompt", "b"), TextChunk("prompt", "a"))) == null, "two texts of one name: neither");

        var s = new Counted(Png(TextChunk("workflow", new string('w', 3000000)), Chunk("IDAT", new byte[5000000]), TextChunk("prompt", "x")));
        Check(RulZImageGrid.PngText.Read(s, "prompt")["prompt"] == "x" && s.Bytes < 1000, $"the picture and other texts aren't read ({s.Bytes} bytes were)");
    }

    static void PngDamage()
    {
        var good = Png(TextChunk("parameters", "first"), TextChunk("prompt", "hello"));
        int all = good.Length - End.Length; // the end of the last text's chunk
        for (int n = 0; n < good.Length; n++)
        {
            string p = PngText(good.Take(n).ToArray());
            Check(n < all - 4 ? p == null : p == "hello", $"cut off after {n} bytes: {p}");
        }
        Check(PngText(good.Take(all - 10).ToArray(), "parameters") == "first", "what came before the cut is still right");
        Check(PngText(new byte[0]) == null && PngText(Bytes("GIF89a............")) == null, "not a PNG");
        Check(PngText(Join(Signature, Header, Big(0xFFFFFFFF), Bytes("tEXt"), Bytes("prompt\0x"))) == null, "a length past the end");
        Check(PngText(Png(Chunk("tEXt", Bytes("prompt")), Chunk("tEXt"), Chunk("tEXt", Bytes("\0x")), TextChunk("prompt", "ok"))) == "ok", "chunks without a name or a text are skipped");

        var packed = Pack(Bytes("hello hello hello"));
        Check(PngText(Png(Zip("prompt", packed))) == "hello hello hello", "a whole packed text");
        for (int n = 0; n < packed.Length; n++) Check(PngText(Png(Zip("prompt", packed.Take(n).ToArray()))) == null, $"a packed text cut off after {n} bytes isn't used");
        for (int i = 0; i < packed.Length; i++)
        {
            var bad = (byte[])packed.Clone();
            bad[i] ^= 0x10;
            string p = PngText(Png(Zip("prompt", bad)));
            Check(p == null || p == "hello hello hello", $"a packed text with byte {i} wrong isn't used: {p}");
        }
        Check(PngText(Png(Chunk("zTXt", Bytes("prompt\0\u0001"), packed))) == null, "an unknown way of packing");
        Check(PngText(Png(Chunk("iTXt", Bytes("prompt\0\0\0en")))) == null && PngText(Png(Chunk("iTXt", Bytes("prompt\0\0")))) == null && PngText(Png(Chunk("iTXt", Bytes("prompt\0\0\0\0")))) == null, "iTXt that stops early");
    }

    static void PngBombs()
    {
        int most = RulZImageGrid.PngText.MaxText;
        var bomb = Pack(new byte[most + 1]);
        Check(bomb.Length < 100000, "the bomb is small");
        Check(PngText(Png(Zip("prompt", bomb), TextChunk("parameters", "x")), "prompt") == null, "a text that unpacks to too much isn't used");
        Check(PngText(Png(Zip("prompt", bomb), TextChunk("parameters", "x")), "parameters") == "x", "and the others still are");
        Check(PngText(Png(Zip("prompt", Pack(new byte[most])))).Length == most, "the most there can be");
        Check(PngText(Png(TextChunk("prompt", new string('x', RulZImageGrid.PngText.MaxChunk)))) == null, "a chunk that is too big is skipped");
        // Each is allowed, and together they are too much: the reading stops.
        var many = Enumerable.Repeat(Zip("prompt", Pack(new byte[most])), 8).Concat(new[] { TextChunk("parameters", "x") }).ToArray();
        var s = new Counted(Png(many));
        var found = RulZImageGrid.PngText.Read(s, "prompt", "parameters");
        Check(!found.ContainsKey("prompt") || found["prompt"].Length == most, "no part of a text");
        var big = Enumerable.Repeat(TextChunk("prompt", new string('x', 7 << 20)), 5).ToArray();
        s = new Counted(Png(big));
        RulZImageGrid.PngText.Read(s, "prompt");
        Check(s.Bytes <= RulZImageGrid.PngText.MaxTotal + 1000, $"no more than the limit is read of one file ({s.Bytes:N0})");
    }

    // ───────────────────────── ComfyUI graphs ─────────────────────────

    static string Quote(string s) => "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";

    /// <summary>A graph as JSON, from the short form that GenerationGraphs explains. A value in braces or brackets is JSON already.</summary>
    internal static string Graph(params string[] nodes) => "{" + string.Join(",", nodes.SelectMany(n => n.Split('\n')).Select(n => n.Trim()).Where(n => n.Length > 0).Select(n =>
    {
        var parts = n.Split(' ');
        string Value(string v)
        {
            if (v.StartsWith("{") || v.StartsWith("[")) return v;
            if (v.StartsWith("@")) return $"[{Quote(v.Substring(1).Split('/')[0])},{(v.Contains("/") ? v.Split('/')[1] : "0")}]";
            return Regex.IsMatch(v, @"^(-?[0-9.]+(e[0-9]+)?|true|false|null|NaN|-?Infinity)$") ? v : Quote(v);
        }
        var inputs = parts.Skip(2).Select(p => p.Replace('~', ' ')).Select(p => Quote(p.Substring(0, p.IndexOf('='))) + ":" + Value(p.Substring(p.IndexOf('=') + 1)));
        return $"{Quote(parts[0])}:{{\"class_type\":{Quote(parts[1].Replace('~', ' '))},\"inputs\":{{{string.Join(",", inputs)}}}}}";
    })) + "}";

    static string Shown(GenerationSettings g) => g == null ? "nothing" : string.Join(" | ", GenerationSettings.All.Select(s => g[s] ?? "-"));
    static string Read(params string[] nodes) => Shown(ComfyGraph.Read(GenerationSettings.ParseJson(Graph(nodes))));
    static string One(Setting s, params string[] nodes) => ComfyGraph.Read(GenerationSettings.ParseJson(Graph(nodes)))[s] ?? "-";

    static void Is(string found, string expected, string what) => Check(found == expected, $"{what}: {found} (expected {expected})");

    const string Nothing = "- | - | - | - | - | - | -";
    const string Loader = "1 UNETLoader unet_name=sub\\m.safetensors", Save = "9 SaveImage images=@8", Decode = "8 VAEDecode samples=@5 vae=@3\n0 EmptyLatentImage width=64";
    const string Settings = "seed=42 steps=25 cfg=1 sampler_name=euler scheduler=simple ";
    const string Sampler = "5 KSampler " + Settings + "model=@1 positive=@2 negative=@2 latent_image=@0";
    const string All = "42 | 25 | 1 | euler | simple | m | no LoRA";

    static void Recipes()
    {
        Check(GenerationGraphs.Recipes.Length == 24, "every recipe is here");
        foreach (var (name, settings, graph) in GenerationGraphs.Recipes) Is(Read(graph), settings, name);
        // As Studio adds LoRAs: its own files first.
        string krea = GenerationGraphs.Recipes.Single(r => r.Name == "krea2-turbo-t2i").Graph.Replace("model=@30:10", "model=@studio_lora_2");
        Is(Read(krea, "studio_lora_1 RulZOFTLoRALoader model=@30:10 lora_name=me\\a.safetensors strength_oft=0.65 strength_lora=0.65 strength_lokr=0.65",
            "studio_lora_2 LoraLoaderModelOnly model=@studio_lora_1 lora_name=b.v1.safetensors strength_model=1"),
            "594361197674106 | 8 | 1 | euler | simple | krea2_turbo_int8_convrot | a 0.65, b.v1 1", "with LoRAs");
    }

    static void Samplers()
    {
        Is(Read(Loader, Sampler, Decode, Save), All, "KSampler");
        Is(Read(Loader, "5 KSampler seed=0 steps=1 cfg=0 sampler_name=euler scheduler=simple model=@1", Decode, Save), "0 | 1 | 0 | euler | simple | m | no LoRA", "0 is a value");
        string Advanced(string noise) => Read(Loader, $"5 KSamplerAdvanced add_noise={noise} noise_seed=7 steps=20 cfg=3.50 sampler_name=euler scheduler=beta start_at_step=0 end_at_step=10000 return_with_leftover_noise=disable model=@1", "77 PickOne x=1", Decode, Save);
        Is(Advanced("enable"), "7 | 20 | 3.5 | euler | beta | m | no LoRA", "KSamplerAdvanced");
        Is(Advanced("disable"), "- | 20 | 3.5 | euler | beta | m | no LoRA", "its seed does nothing when it adds no noise");
        Is(Advanced("@77"), "- | 20 | 3.5 | euler | beta | m | no LoRA", "or when that isn't known");
        string Custom(string noise) => Read(Loader, $"5 SamplerCustom model=@1 add_noise={noise} noise_seed=8 cfg=2 sampler=@6 sigmas=@7 latent_image=@0", "6 KSamplerSelect sampler_name=heun", "7 BasicScheduler model=@1 scheduler=karras steps=12 denoise=1", Decode, Save);
        Is(Custom("true"), "8 | 12 | 2 | heun | karras | m | no LoRA", "SamplerCustom");
        Is(Custom("false"), "- | 12 | 2 | heun | karras | m | no LoRA", "without noise it has no seed either");
        Is(Read("5 KSampler seed=1", Decode, Save), Nothing, "a sampler with most of it missing");
        Is(Read(Loader, "5 KSampler seed=-1 steps=0 cfg=NaN sampler_name=5 scheduler=true model=@1", Decode, Save), "- | - | - | - | - | m | no LoRA", "values that can't be");
        Is(Read(Loader, "5 KSampler seed=true steps=\"25\" cfg={} sampler_name=[] scheduler=None model=@1".Replace("\"25\"", "[\"25\"]"), Decode, Save), "- | - | - | - | - | m | no LoRA", "or are of the wrong kind");
    }

    static void TwoSamplers()
    {
        // Hires fix: the first picture is made bigger and sampled again.
        string Hires(string second) => Read(Loader, "4 KSampler " + Settings + "model=@1", "6 LatentUpscale samples=@4", "5 KSampler " + second + " model=@1 latent_image=@6", Decode, Save);
        Is(Hires(Settings.Trim()), All, "two that agree");
        Is(Hires("seed=42 steps=10 cfg=1 sampler_name=heun scheduler=simple"), "42 | - | 1 | - | simple | m | no LoRA", "what they disagree on is left out");
        Is(Read(Loader, "4 KSampler " + Settings + "model=@1", "6 VAEDecode samples=@4", "7 ImageUpscaleWithModel upscale_model=@20 image=@6", "20 UpscaleModelLoader model_name=4x.pth", "10 VAEEncode pixels=@7",
            "5 KSampler seed=43 steps=25 cfg=1 sampler_name=euler scheduler=simple model=@1 latent_image=@10", Decode, Save), "- | 25 | 1 | euler | simple | m | no LoRA", "also through the picture");
        // A refiner: the second half of the steps, by another model.
        Is(Read(Loader, "2 CheckpointLoaderSimple ckpt_name=refiner.safetensors",
            "4 KSamplerAdvanced add_noise=enable noise_seed=5 steps=20 cfg=6 sampler_name=euler scheduler=normal model=@1",
            "5 KSamplerAdvanced add_noise=disable noise_seed=0 steps=20 cfg=6 sampler_name=euler scheduler=normal model=@2 latent_image=@4", Decode, Save),
            "5 | 20 | 6 | euler | normal | - | no LoRA", "the one that adds no noise has no say in the seed");
        // One that has no CFG doesn't agree with one that has.
        Is(One(Setting.Cfg, Loader, "4 KSampler " + Settings + "model=@1", "5 SamplerCustomAdvanced noise=@11 guider=@12 sampler=@13 sigmas=@14 latent_image=@4", "11 RandomNoise noise_seed=42", "12 BasicGuider model=@1", "13 KSamplerSelect sampler_name=euler",
            "14 BasicScheduler scheduler=simple steps=25", Decode, Save), "-", "no CFG isn't the same CFG");
        // Two pictures in one.
        string blend = Read(Loader, Sampler, Decode, "15 KSampler seed=42 steps=30 cfg=1 sampler_name=euler scheduler=simple model=@1", "18 VAEDecode samples=@15", "7 ImageBlend image1=@8 image2=@18", "9 SaveImage images=@7");
        Is(blend, "42 | - | 1 | euler | simple | m | no LoRA", "an input of any name can bring a picture");
        // A picture that was only looked at for the prompt isn't in it.
        Is(Read(Loader, "15 KSampler seed=1 steps=2 cfg=3 sampler_name=heun scheduler=beta model=@1", "18 VAEDecode samples=@15", "2 TextEncodeQwenImage21 prompt= image1=@18", Sampler, Decode, Save), All, "the samplers of a picture for the prompt don't count");
    }

    static void SaveNodes()
    {
        Is(Read(Loader, Sampler, Decode, "9 PreviewImage images=@8"), All, "a preview when there is nothing else");
        string other = "15 KSampler seed=43 steps=25 cfg=1 sampler_name=euler scheduler=simple model=@1\n18 VAEDecode samples=@15";
        Is(Read(Loader, Sampler, Decode, other, Save, "19 PreviewImage images=@18"), All, "but not beside a save node");
        string Named(string name, params string[] nodes) => Shown(ComfyGraph.Read(GenerationSettings.ParseJson(Graph(nodes)), name));
        Is(Named("ComfyUI_temp_abcde_00001_.png", Loader, Sampler, Decode, other, Save, "19 PreviewImage images=@18"), "- | 25 | 1 | euler | simple | m | no LoRA", "unless its file is a preview that was saved by hand: either can have made it");
        Is(Named("ComfyUI_temp_abcde_00001_.png", Loader, Sampler, Decode, Save, "19 PreviewImage images=@8"), All, "which is no matter when both show the same");
        Is(Named("ComfyUI_00001_.png", Loader, Sampler, Decode, other, Save, "19 PreviewImage images=@18"), All, "any other name is from the save node");
        Is(Read(Loader, Sampler, Decode, other, Save, "19 ImageScale image=@18"), All, "a loose end isn't one either");
        Is(Read(Loader, Sampler, Decode, other, Save, "19 SaveImage images=@18"), "- | 25 | 1 | euler | simple | m | no LoRA", "two that save: either can have written it");
        Is(Read(Loader, Sampler, Decode, Save, "19 SaveImage images=@20", "20 LoadImage image=x.png"), Nothing, "one of them saves a picture nobody made here");
        Is(Read(Loader, Sampler, Decode, "9 My~Image~Output image=@8"), All, "an unknown node at the end");
        Is(Read(Loader, Sampler, Decode, "9 Image~Saver images=@8 seed=1 steps=2 cfg=3 sampler_name=x scheduler=y"), All, "a save node's own copies of the settings aren't used");
        Is(Read(Loader, Sampler, Decode), Nothing, "nothing that saves");
        Is(Read(Loader, Sampler, Decode, "9 SaveImage images=@88"), Nothing, "a link to nowhere");
        Is(Read(Loader, Sampler.Replace("@0", "@77"), Decode, Save), Nothing, "a part of the graph is missing: another sampler can have been in it");
        Is(Read("9 SaveImage images=@8", "8 LoadImage image=x.png"), Nothing, "no sampler");
    }

    static void LinkedValues()
    {
        string Seed(string input, params string[] more) => One(Setting.Seed, new[] { Loader, $"5 KSampler seed={input} steps=25 cfg=1 sampler_name=euler scheduler=simple model=@1", Decode, Save }.Concat(more).ToArray());
        Is(Seed("@20", "20 PrimitiveInt value=77 control_after_generate=randomize"), "77", "a primitive");
        Is(Seed("@20", "20 Reroute a=@21", "21 Reroute b=@22", "22 INTConstant value=78"), "78", "through reroutes");
        Is(Seed("@20", "20 Seed~(rgthree) seed=79"), "79", "a seed node");
        Is(Seed("@20", "20 easy~seed seed=80 control_after_generate=fixed show=true"), "80", "with a switch");
        Is(Seed("@20", "20 Seed~(rgthree) seed=-1"), "-", "-1 is no seed");
        Is(Seed("@20", "20 SeedPlus seed=79 add=2"), "-", "a seed something is added to");
        Is(Seed("@20/1", "20 Seed~(rgthree) seed=79"), "-", "another output of it");
        Is(Seed("@20", "20 MathInt a=1 b=2 operation=add"), "-", "a sum");
        Is(Seed("@20", "20 IntToSomething value=5"), "-", "an unknown node with one value may do anything with it");
        Is(Seed("@20", "20 PrimitiveInt value=@21", "21 MathInt a=1 b=2"), "-", "a sum behind a primitive");
        Is(Seed("@20", "20 Reroute a=@21", "21 Reroute b=@20"), "-", "in a circle");
        Is(Seed("@20"), "-", "to nowhere");
        Is(Read(Loader, "5 KSampler seed=1 steps=@20 cfg=@21 sampler_name=@22 scheduler=@23 model=@24", "20 PrimitiveInt value=9", "21 PrimitiveFloat value=1.5", "22 PrimitiveString value=heun", "23 Reroute x=@25", "25 String~Literal string=beta",
            "24 Reroute m=@1", Decode, Save), "1 | 9 | 1.5 | heun | beta | m | no LoRA", "every setting can be linked");
        Is(One(Setting.Steps, Loader, "5 KSampler seed=1 steps=@20 cfg=1 sampler_name=euler scheduler=simple model=@1", "20 Seed~(rgthree) seed=79", Decode, Save), "-", "a seed node isn't a number of steps");
    }

    static void UnknownNodes()
    {
        Is(Read(Loader, Sampler, Decode, "9 SaveImage images=@20", "20 Whatever thing=@21 amount=3", "21 Else stuff=@8"), All, "unknown nodes that pass the picture on");
        Is(Read(Loader, "5 FaceDetailer " + Settings + "model=@1 image=@20 guide_size=512", "20 LoadImage image=x.png", "9 SaveImage images=@5"), All, "one with all of a sampler's inputs is one");
        Is(Read(Loader, Sampler, Decode, "20 FaceDetailer seed=9 steps=25 cfg=1 sampler_name=euler scheduler=simple image=@8 model=@1", "9 SaveImage images=@20"), "- | 25 | 1 | euler | simple | m | no LoRA", "also after another");
        foreach (var may in new[] { "20 WanVideoSampler model=@1 seed=1 steps=5 image=@8", "20 X guider=@1 image=@8", "20 X basic_pipe=@1 image=@8", "20 X steps=4 image=@8", "20 X model=@1 image=@8", "20 ImageToImageApi prompt=x seed=3 image=@8" })
            Is(Read(Loader, Sampler, Decode, may, "9 SaveImage images=@20"), Nothing, "one that may have sampled again: " + may);
        Is(Read(Loader, Sampler, Decode, "20 FilmGrain seed=9 image=@8", "9 SaveImage images=@20"), "- | 25 | 1 | euler | simple | m | no LoRA", "a second seed: neither");
        Is(Read(Loader, Sampler.Replace("KSampler", "KSampler~(Efficient)") + " script=@30", "30 HighRes-Fix~Script hires_steps=9", Decode, Save), Nothing, "a sampler with a script");
        Is(Read(Loader, "5 Mystery seed=1 steps=2 cfg=3 model=@1", Decode, Save), Nothing, "not enough to be sure it is a sampler");
        Is(Read(Loader, "5 Two " + Settings + "noise_seed=3 model=@1", Decode, Save), Nothing, "two seeds are too many");
    }

    static string Custom(string sigmas, params string[] more) => Read(new[] { Loader, "5 SamplerCustomAdvanced noise=@11 guider=@12 sampler=@13 sigmas=" + sigmas, "11 RandomNoise noise_seed=42", "12 CFGGuider cfg=1 model=@1", "13 KSamplerSelect sampler_name=euler", Decode, Save }.Concat(more).ToArray());

    static void Sigmas()
    {
        Is(Custom("@20", "20 BasicScheduler model=@1 scheduler=simple steps=25 denoise=1"), All, "BasicScheduler");
        Is(Custom("@20", "20 KarrasScheduler steps=10 sigma_max=14"), "42 | 10 | 1 | euler | Karras | m | no LoRA", "a scheduler of its own");
        Is(Custom("@20", "20 BasicScheduler steps=10"), "42 | - | 1 | euler | - | m | no LoRA", "BasicScheduler isn't the name of one");
        Is(Custom("@20", "20 ManualSigmas sigmas=1.0,~0.5,~0.25,~0"), "42 | 3 | 1 | euler | - | m | no LoRA", "typed levels: a step from each to the next, and no scheduler");
        Is(Custom("@20", "20 ManualSigmas sigmas=1.0,~1e-3,~0"), "42 | - | 1 | euler | - | m | no LoRA", "levels in a form that isn't plain");
        Is(Custom("@21/1", "20 BasicScheduler scheduler=simple steps=25", "21 SplitSigmasDenoise sigmas=@20 denoise=0.5"), "42 | - | 1 | euler | simple | m | no LoRA", "a part of the levels: the steps aren't known");
        Is(Custom("@21", "20 BasicScheduler scheduler=simple steps=25", "21 FlipSigmas sigmas=@20"), "42 | - | 1 | euler | - | m | no LoRA", "changed levels");
        Is(Custom("@21", "20 BasicScheduler scheduler=simple steps=25", "21 ExtendScheduler sigmas=@20 steps=2"), "42 | - | 1 | euler | - | m | no LoRA", "a scheduler that changes another's levels");
        Is(Custom("@20", "20 SplitSigmas sigmas=@21", "21 SplitSigmas sigmas=@20"), "42 | - | 1 | euler | - | m | no LoRA", "in a circle");
        Is(Custom("@20/1", "20 WASPikaH3FlexSampling knots=1000,~0"), "42 | - | 1 | euler | - | m | no LoRA", "an unknown node");
    }

    static void Guiders()
    {
        string Guided(string guider, string noise = "RandomNoise noise_seed=42") => Read(Loader, "2 UNETLoader unet_name=n.safetensors", "5 SamplerCustomAdvanced noise=@11 guider=@12 sampler=@13 sigmas=@14", "11 " + noise, "12 " + guider, "13 KSamplerSelect sampler_name=euler", "14 BasicScheduler scheduler=simple steps=25", Decode, Save);
        Is(Guided("CFGGuider cfg=1 model=@1"), All, "CFGGuider");
        Is(Guided("BasicGuider model=@1"), "42 | 25 | - | euler | simple | m | no LoRA", "BasicGuider has no CFG");
        Is(Guided("DualCFGGuider cfg_conds=8 cfg_cond2_negative=8 model=@1"), "42 | 25 | - | euler | simple | m | no LoRA", "two CFGs are not one");
        Is(Guided("BadModelGuider cfg=1 model=@1 bad_model=@2"), "42 | 25 | 1 | euler | simple | - | -", "a guider with two models");
        Is(Guided("CFGGuider cfg=1 model=@1", "DisableNoise"), "- | 25 | 1 | euler | simple | m | no LoRA", "no noise, no seed");
        Is(Guided("CFGGuider cfg=1 model=@1", "MixedNoise noise_seed=42 other=@11"), "- | 25 | 1 | euler | simple | m | no LoRA", "noise from an unknown node");
    }

    /// <summary>The model and the LoRAs when node 6 is what the sampler gets its model from.</summary>
    static string ModelOf(params string[] nodes) => Read(new[] { Sampler.Replace("model=@1", "model=@6"), Decode, Save }.Concat(nodes).ToArray()).Replace("42 | 25 | 1 | euler | simple | ", "");

    static void Models()
    {
        Is(ModelOf("6 CheckpointLoaderSimple ckpt_name=a/b\\sd_xl_1.0.ckpt"), "sd_xl_1.0 | no LoRA", "a checkpoint, without its folder and extension");
        Is(ModelOf("6 UNETLoader unet_name=qwen_image_2.1"), "qwen_image_2.1 | no LoRA", "what isn't an extension stays");
        Is(ModelOf("6 UnetLoaderGGUF unet_name=x-Q4.gguf"), "x-Q4 | no LoRA", "an unknown loader with one model file");
        Is(ModelOf("6 BigLoader ckpt_name=x.safetensors vae_name=v.safetensors clip_name1=c.safetensors"), "x | no LoRA", "with other files next to it");
        Is(ModelOf("6 BigLoader ckpt_name=x.safetensors lora_name=None"), "x | -", "that may add a LoRA");
        Is(ModelOf("6 TwoLoader model_a=x.safetensors model_b=y.safetensors"), "- | -", "two model files");
        Is(ModelOf("6 TwoLoader file_a=x.safetensors file_b=@7", "7 PickOne list=x"), "- | -", "one that is known and one that isn't");
        Is(ModelOf("6 ModelMergeSimple model1=@1 model2=@2 ratio=0.5", Loader, "2 UNETLoader unet_name=n.safetensors"), "- | -", "a merge");
        Is(ModelOf("6 MergeFromFile model=@1 ckpt_name=n.safetensors", Loader), "- | -", "a merge with a file");
        Is(ModelOf("6 Any~Switch any_01=@1 any_02=@2", Loader, "2 UNETLoader unet_name=n.safetensors"), "- | -", "a switch");
        Is(ModelOf("6 ModelSamplingFlux model=@7 max_shift=1.15", "7 PatchIt model=@1 upscale_model=@30", Loader, "30 X"), "m | no LoRA", "nodes that change the model");
        Is(ModelOf("6 PatchIt model=@6"), "- | -", "a model from itself");
        Is(ModelOf("6 CheckpointLoaderSimple ckpt_name=@7", "7 PrimitiveString value=p.safetensors"), "p | no LoRA", "a linked name");
        Is(ModelOf("6 CheckpointLoaderSimple ckpt_name=@7", "7 PickOne list=x"), "- | -", "one that is worked out");
    }

    static void Loras()
    {
        Is(ModelOf("6 LoraLoader model=@7 clip=@1/1 lora_name=x/second.safetensors strength_model=0.80 strength_clip=1", "7 LoraLoaderModelOnly model=@1 lora_name=first.safetensors strength_model=-0.5", Loader), "m | first -0.5, second 0.8", "in the order they are applied");
        Is(ModelOf("6 LoraLoaderModelOnly model=@1 lora_name=a.safetensors strength_model=0", Loader), "m | no LoRA", "strength 0 isn't used");
        Is(ModelOf("6 LoraLoader model=@1 lora_name=a.safetensors strength_model=0 strength_clip=1", Loader), "m | -", "unless it is for the prompt");
        Is(ModelOf("6 LoraLoaderModelOnly model=@1 lora_name=a.safetensors strength_model=@7", "7 PrimitiveFloat value=0.30000000000000004", Loader), "m | a 0.3", "a linked strength");
        Is(ModelOf("6 LoraLoaderModelOnly model=@1 lora_name=a.safetensors strength_model=@7", "7 Sum a=1", Loader), "m | -", "one that is worked out");
        Is(ModelOf("6 WASPikaH3FlexLoRA model=@1 lora_name=h3/p.safetensors strength=1 mode=bypass", Loader), "m | p 1", "the video recipes' one");
        Is(ModelOf("6 RulZOFTLoRALoader model=@1 lora_name=a.safetensors strength_oft=1 strength_lora=1", Loader), "m | a 1", "RulZOFTLoRALoader without its last strength");
        Is(ModelOf("6 RulZOFTLoRALoader model=@1 lora_name=a.safetensors strength_oft=1 strength_lora=0.5 strength_lokr=1", Loader), "m | -", "its parts at two strengths");
        Is(ModelOf("6 NunchakuLoraLoader model=@1 lora_name=a.safetensors lora_strength=0.7", Loader), "m | a 0.7", "an unknown one with one name and strength");
        Is(ModelOf("6 LoraStack model=@1 lora_name_1=a.safetensors strength_1=1", Loader), "m | -", "one that can't be read");
        Is(ModelOf("6 ApplyStack model=@1 lora_stack=@7", "7 Stacker lora_name=a.safetensors", Loader), "m | -", "a list from another node");
        Is(ModelOf("6 ApplyStack model=@1 stack=@7", "7 Lora~Stacker name=a", Loader), "m | -", "whatever the link is called");
        Is(ModelOf("6 Speedup model=@1 file=turbo.safetensors", Loader), "m | -", "a file put on the model may be one");
        Is(ModelOf("6 ColorAdjustModel model=@1 color=red", Loader), "m | no LoRA", "a colour isn't one");
        Is(Read(Loader, "6 LoraLoader model=@1 clip=@1/1 lora_name=a.safetensors strength_model=1 strength_clip=1", "2 CLIPTextEncode text= clip=@6/1", Sampler, Decode, Save), "42 | 25 | 1 | euler | simple | m | -", "one for the prompt only: not none, and not on the model");
        Is(Read(Loader, "6 LoraLoaderModelOnly model=@1 lora_name=a.safetensors strength_model=1", Sampler, Decode, Save), All, "one that is linked to nothing did nothing");
        // The Impact Pack's detailers load the LoRAs of tags in a text.
        string Detailer(string wildcard, params string[] more) => Read(new[] { Loader, Sampler, Decode, $"6 FaceDetailer image=@8 {Settings}model=@1 wildcard={wildcard}", "9 SaveImage images=@6" }.Concat(more).ToArray());
        Is(Detailer("a~face"), All, "a detailer without a tag");
        Is(Detailer("<lora:face:0.8>~a~face"), All.Replace("no LoRA", "-"), "with one");
        Is(Detailer("__faces__"), All.Replace("no LoRA", "-"), "a line of a file can have one");
        Is(Detailer("@7", "7 PrimitiveString value=<LoRA:face:1>"), All.Replace("no LoRA", "-"), "a tag in a linked text");
        Is(Detailer("@7", "7 PrimitiveString value=a~face"), All, "a linked text without one");
        Is(Detailer("@7", "7 Join~Texts a=1"), All.Replace("no LoRA", "-"), "a text that is put together");
        Is(ModelOf("6 LoraLoaderModelOnly model=@1 lora_name=a.safetensors strength_model=1 wildcard=<lora:b:1>", Loader), "m | -", "a tag beside a LoRA that is read");
    }

    static void PowerLoras()
    {
        string Power(string rows) => ModelOf("6 Power~Lora~Loader~(rgthree) model=@1 PowerLoraLoaderHeaderWidget={\"type\":\"x\"} " + rows, Loader);
        string Row(int n, string on, string lora, string strength, string more = "") => $"lora_{n}={{\"on\":{on},\"lora\":{lora},\"strength\":{strength}{more}}} ";
        Is(Power((Row(10, "true", "\"c.safetensors\"", "0.5") + Row(2, "true", "\"b.safetensors\"", "1") + Row(1, "false", "\"a.safetensors\"", "1")).Trim()), "m | b 1, c 0.5", "the rows that are on, in their order");
        Is(Power(Row(1, "false", "\"a.safetensors\"", "1").Trim()), "m | no LoRA", "none on");
        Is(Power("model=@1"), "m | no LoRA", "no rows");
        Is(Power(Row(1, "\"yes\"", "\"a.safetensors\"", "1").Trim()), "m | -", "neither on nor off");
        Is(Power(Row(1, "true", "5", "1").Trim()), "m | -", "without a name");
        Is(Power(Row(1, "true", "\"a.safetensors\"", "0", ",\"strengthTwo\":1").Trim()), "m | -", "on for the prompt only");
        Is(Power("lora_1=[1,2]"), "m | -", "a row that isn't one");
    }

    static void Hostile()
    {
        var time = Stopwatch.StartNew();
        // Round and round.
        Is(Read(Loader, Sampler.Replace("@0", "@5"), Decode, Save), All, "a sampler that is its own source");
        Is(Read("9 SaveImage images=@8", "8 A image=@7", "7 B image=@8"), Nothing, "a circle without a sampler");
        Is(Read("9 SaveImage images=@9"), Nothing, "a save node of its own picture");
        // Long ways: as recursion these would end the program.
        int n = ComfyGraph.MaxNodes - 10;
        var deep = Enumerable.Range(0, n / 2).Select(i => $"p{i} Patch model=@" + (i == 0 ? "1" : "p" + (i - 1))).Concat(Enumerable.Range(0, n / 2).Select(i => $"i{i} Blur image=@" + (i == 0 ? "8" : "i" + (i - 1))));
        Is(Read(deep.Concat(new[] { Loader, Sampler.Replace("model=@1", $"model=@p{n / 2 - 1}"), Decode, $"9 SaveImage images=@i{n / 2 - 1}" }).ToArray()), All, "a very deep graph is read");
        Is(Read(Enumerable.Range(0, ComfyGraph.MaxNodes).Select(i => $"x{i} A").Concat(new[] { Loader, Sampler, Decode, Save }).ToArray()), Nothing, "one with too many nodes isn't");
        // Many samplers, each with the whole way to the model to go.
        var many = Enumerable.Range(0, 5000).Select(i => $"p{i} Patch model=@" + (i == 0 ? "1" : "p" + (i - 1))).Concat(Enumerable.Range(0, 4000).Select(i => $"s{i} KSampler {Settings}model=@p4999 latent_image=@" + (i == 0 ? "0" : "s" + (i - 1))));
        Is(Read(many.Concat(new[] { Loader, Decode.Replace("@5", "@s3999"), Save }).ToArray()), Nothing, "nor one with too many samplers");
        Is(Read(Enumerable.Range(0, ComfyGraph.MaxSaves + 1).Select(i => $"s{i} SaveImage images=@8").Concat(new[] { Loader, Sampler, Decode }).ToArray()), Nothing, "or save nodes");
        Is(Custom("@14", "14 ManualSigmas sigmas=" + new string('1', 400000) + "x"), "42 | - | 1 | euler | - | m | no LoRA", "a very long number that isn't one");
        Check(time.ElapsedMilliseconds < 20000, $"in a short time ({time.ElapsedMilliseconds} ms)");

        string nested = string.Concat(Enumerable.Repeat("[", 200000));
        foreach (var bad in new[] { null, "", "{", "[]", "{}", "5", "\"x\"", "null", "{\"1\":5}", "{\"1\":{}}", "{\"1\":{\"class_type\":5}}", "{\"nodes\":[],\"links\":[]}", nested, "{\"a\":" + nested, "a cat, Steps: 20", "\"\\/Date(1)\\/\"" })
            Check(ComfyGraph.Read(GenerationSettings.ParseJson(bad)) == null, "not a graph: " + (bad == null ? "null" : bad.Substring(0, Math.Min(40, bad.Length))));
        foreach (var odd in new[] { "{\"1\":{\"class_type\":\"SaveImage\"}}", "{\"1\":{\"class_type\":\"SaveImage\",\"inputs\":[1]}}", "{\"1\":{\"class_type\":\"\",\"inputs\":null}}", "{\"1\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[null,0]}}}",
            "{\"1\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"1\",\"0\"]}}}", "{\"1\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"1\",0,0]}}}" })
            Is(Shown(ComfyGraph.Read(GenerationSettings.ParseJson(odd))), Nothing, "a graph that says nothing: " + odd);
    }

    static void Numbers()
    {
        var usual = Thread.CurrentThread.CurrentCulture;
        try
        {
            foreach (var culture in new[] { "en-US", "de-DE", "ar-SA" })
            {
                Thread.CurrentThread.CurrentCulture = new CultureInfo(culture);
                Is(Read(Loader, "6 LoraLoaderModelOnly model=@1 lora_name=a.safetensors strength_model=-0.80", "5 KSampler seed=18446744073709551615 steps=1000 cfg=7.50 sampler_name=euler scheduler=simple model=@6", Decode, Save),
                    "18446744073709551615 | 1000 | 7.5 | euler | simple | m | a -0.8", "numbers are written the same way everywhere: " + culture);
            }
        }
        finally { Thread.CurrentThread.CurrentCulture = usual; }
        Is(One(Setting.Seed, Loader, "5 KSampler seed=18446744073709551616 steps=1 cfg=1 sampler_name=a scheduler=b model=@1", Decode, Save), "-", "more than a seed can be");
        Is(One(Setting.Cfg, Loader, "5 KSampler seed=1 steps=1 cfg=Infinity sampler_name=a scheduler=b model=@1", Decode, Save), "-", "no number");
        Is(One(Setting.Steps, Loader, "5 KSampler seed=1 steps=4.5 cfg=1 sampler_name=a scheduler=b model=@1", Decode, Save), "-", "half a step");
        Is(Read(Loader, Sampler + " denoise=NaN", Decode, Save), All, "NaN elsewhere in the graph is no reason to stop");
        Is(One(Setting.Sampler, Loader, Sampler.Replace("euler", "a\\nb"), Decode, Save), "a\\nb", "a name as it is");
        Check(GenerationSettings.NameText("a\nb") == null && GenerationSettings.NameText("a\u2028b") == null && GenerationSettings.NameText(new string('x', 300)) == null && GenerationSettings.NameText(" none ") == null, "names that can't be one");
        var g = new GenerationSettings { [Setting.Lora] = new string('x', GenerationSettings.LongestValue + 1) };
        Check(!g.Any && GenerationSettings.All.Length * (GenerationSettings.LongestValue + 20) < GridFile.MaxText, "a text made of the longest values fits a grid file");
    }

    // ───────────────────────── RulZ Studio's files ─────────────────────────

    /// <summary>A settings file as Studio writes it, for the picture 101500_krea2_42.png.</summary>
    internal static string StudioJson(string apiPrompt = "{}", string file = "D:\\\\Pictures\\\\2026-12-10\\\\101500_krea2_42.png", string kind = "image", string settings = null) =>
        "{\"id\":\"20261210-101500-ab12-1\",\"file\":\"" + file + "\",\"sidecar\":\"x.json\",\"kind\":\"" + kind + "\",\"width\":40,\"height\":30,\"jobId\":\"20261210-101500-ab12\",\"settings\":" + (settings ??
        "{\"recipeId\":\"krea2\",\"values\":{\"prompt\":\"\",\"seed\":42,\"steps\":8,\"guidance\":1.5,\"sampler\":\"euler\",\"scheduler\":\"simple\"},\"models\":{\"diffusion\":\"krea2/k.safetensors\",\"vae\":\"v.safetensors\"}," +
        "\"loras\":[{\"file\":\"me\\\\a.safetensors\",\"strength\":0.8,\"triggers\":[]},{\"file\":\"off.safetensors\",\"strength\":0}]}") + ",\"apiPrompt\":" + apiPrompt + "}";

    internal const string StudioName = "101500_krea2_42.png";

    static void Studio()
    {
        string From(string json, string name = StudioName) => Shown(StudioFile.Read(json, name));
        const string settings = "42 | 8 | 1.5 | euler | simple | k | a 0.8";
        Is(From(StudioJson()), settings, "the settings, when what was sent isn't there");
        Is(From(StudioJson("null")), settings, "or is empty");
        Is(From(StudioJson(Graph(Loader, Sampler, Decode, Save))), All, "what was sent comes first");
        Is(From(StudioJson(Graph("9 SaveImage images=@8", "8 LoadImage image="))), Nothing, "also when it says less: the settings aren't put in its gaps");
        Is(From(StudioJson("{\"1\":5}")), Nothing, "or can't be read at all");
        Is(From(StudioJson(file: "/home/x/101500_KREA2_42.PNG")), settings, "a library on another system, and capitals");
        Is(From(StudioJson(settings: "{\"recipeId\":\"krea2\",\"values\":{\"seed\":0},\"models\":{},\"loras\":[]}")), "0 | - | - | - | - | - | no LoRA", "few settings");
        Is(From(StudioJson(settings: "{\"values\":{\"seed\":\"42\",\"steps\":true},\"models\":5,\"loras\":[5]}")), Nothing, "settings of the wrong kind");
        Is(From(StudioJson(settings: "{\"recipeId\":\"workflow\",\"workflow\":{},\"values\":{\"seed\":42},\"models\":{},\"loras\":[]}")), Nothing, "a workflow's settings are only notes");
        Is(From(StudioJson(settings: "{\"recipeId\":\"mine\",\"workflow\":{},\"values\":{\"seed\":42}}")), Nothing, "whatever its name");
        Is(From(StudioJson(kind: "grid")), Nothing, "the picture of a test shows many settings");

        foreach (var (json, why) in new[]
        {
            (StudioJson(file: "D:\\\\Pictures\\\\other.png"), "a file about another picture"),
            (StudioJson().Replace("ab12-1", "ab12"), "a number that isn't Studio's"),
            (StudioJson().Replace("\"jobId\"", "\"job\""), "no job"),
            (StudioJson(kind: "song"), "another kind"),
            (StudioJson(settings: "5"), "no settings"),
            (StudioJson(settings: "{}"), "no values"),
            (StudioJson().Substring(0, 200), "a damaged file"),
            ("{\"seed\":42,\"steps\":8}", "another program's file"),
            ("[]", "a list"), ("", "an empty file"), (null, "no text"),
        }) Is(From(json), "nothing", why);
    }

    // ───────────────────────── Automatic1111 ─────────────────────────

    const string Line = "Steps: 20, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 7.0, Seed: 123, Size: 512x512, Model hash: abc, Model: sd_xl_1.0, Version: v1.10.1";
    const string FromLine = "123 | 20 | 7 | DPM++ 2M | Karras | sd_xl_1.0 | ";

    static string A(string text) => Shown(A1111Text.Read(text));

    static void Automatic1111()
    {
        Is(A("a cat\nNegative prompt: a dog\n" + Line), FromLine + "no LoRA", "the usual form");
        Is(A(Line), FromLine + "no LoRA", "without a prompt");
        Is(A("a cat\r\n" + Line + "\r\n"), FromLine + "no LoRA", "Windows line ends");
        Is(A("a cat\n" + Line.Replace("Schedule type: Karras, ", "")), FromLine.Replace("Karras", "-") + "no LoRA", "an older version");
        Is(A("a cat\n" + Line.Replace("Model: sd_xl_1.0", "Model: \"a, b: c\"")), FromLine.Replace("sd_xl_1.0", "a, b: c") + "no LoRA", "a value in quotes");
        Is(A("a cat\n" + Line + ", TI: \"x: 1, Seed: 9, Steps: 8\", Hashes: {\"vae\": \"1, Seed: 5\", \"model\": [1, 2]}, Extra: "), FromLine + "no LoRA", "settings inside other values");

        // Words that look like settings.
        Is(A("Steps: 99, Sampler: fake, CFG scale: 99, Seed: 99\nNegative prompt: Steps: 98, Seed: 1\nSteps: 97, Sampler: fake, CFG scale: 97, Seed: 97\n" + Line), FromLine + "no LoRA", "a prompt that looks like settings");
        foreach (var words in new[] { "a cat", "", "Steps: 20", "Steps: walk to the door, Sampler: a man, Seed: a plant, CFG scale: none", "how to: \nSteps: 20, Sampler: Euler and, Seed: 5", "a cat, Steps: 20, Sampler: a, CFG scale: 7, Seed: 1",
            Line + "\nSteps: one, two, three", "Steps: 20, Sampler: \"Euler\" x, CFG scale: 7, Seed: 1" })
            Is(A(words), "nothing", "only words: " + words);
        Is(A(null), "nothing", "no text");

        // Two values.
        Is(A("a\n" + Line + ", Steps: 21"), "nothing", "steps that are there twice");
        Is(A("a\n" + Line + ", Model: other"), FromLine.Replace("sd_xl_1.0", "-") + "no LoRA", "a model that is there twice");
        Is(A("a\n" + Line + ", Hires upscale: 2, Hires steps: 10, Hires upscaler: Latent, Hires sampler: Euler, Hires CFG Scale: 7, Denoising strength: 0.5"), "123 | - | 7 | - | Karras | sd_xl_1.0 | no LoRA", "a second pass with other values");
        Is(A("a\n" + Line + ", Hires upscale: 2, Hires steps: 0"), FromLine + "no LoRA", "or with the same");
        Is(A("a\n" + Line + ", Hires upscale: 2, Hires CFG Scale: 7, Distilled CFG Scale: 3.5, Hires Distilled CFG Scale: 3"), FromLine + "no LoRA", "Forge's other CFG has a second pass too");
        Is(A("a\n" + Line + ", Script: X/Y/Z plot, X Type: CFG Scale, X Values: \"1, 2\""), Nothing, "the picture of a test with many settings");
        Is(A("a\n" + Line + ", Refiner: other [abc], Refiner switch at: 0.8"), FromLine.Replace("sd_xl_1.0", "-") + "no LoRA", "a refiner");
        Is(A("a\n" + Line + ", Distilled CFG Scale: 3.5"), FromLine + "no LoRA", "Forge's other CFG is another thing");
        Is(A("a\n" + Line.Replace("Seed: 123", "Seed: -1")), FromLine.Replace("123", "-") + "no LoRA", "no seed");
        // ADetailer's switches only say that a value of its own follows.
        string Own(string steps, string cfg, string sampler, string model) => A("a\n" + Line + $", ADetailer use separate steps: True, ADetailer steps: {steps}, ADetailer use separate CFG scale: True, ADetailer CFG scale: {cfg}, "
            + $"ADetailer use separate sampler: True, ADetailer sampler: {sampler}, ADetailer scheduler: Use same scheduler, ADetailer use separate checkpoint: True, ADetailer checkpoint: {model}");
        var line = FromLine.Split(new[] { " | " }, StringSplitOptions.None);
        Is(Own(line[1], line[2], line[3], line[5]), FromLine + "no LoRA", "ADetailer with the same values");
        Is(Own("9", "2", "Other", "other"), $"{line[0]} | - | - | - | {line[4]} | - | no LoRA", "and with others");
        var time = Stopwatch.StartNew();
        A("Steps: " + new string('{', 2000000));
        A(string.Concat(Enumerable.Repeat("<lora:", 200000)) + "\n" + Line);
        Is(A(string.Concat(Enumerable.Range(0, 100000).Select(i => $"<lora:a{i}:1>")) + "\n" + Line), FromLine + "-", "more LoRAs than a prompt can have");
        Check(time.ElapsedMilliseconds < 5000, $"texts made to be slow aren't ({time.ElapsedMilliseconds} ms)");
    }

    static void Automatic1111Loras()
    {
        string L(string prompt, string line = Line) => A(prompt + "\n" + line).Replace(FromLine, "");
        Is(L("a cat <lora:my one:0.80>, <lora:two.v2:-1>\nmore <lora:off:0>"), "my one 0.8, two.v2 -1", "tags in the prompt");
        Is(L("a cat\nNegative prompt: <lora:x:1>"), "no LoRA", "one in the negative prompt does nothing");
        Is(L("a cat <lora:x>"), "-", "without a strength");
        Is(L("a cat <lora:x:1:0.5>"), "-", "with two");
        Is(L("a cat <lora:x:high>"), "-", "with one that isn't a number");
        Is(L("a cat <lora:x:1> <lora:x:0.5>"), "-", "the same one twice");
        Is(L("a cat <lora:x:1>\nNegative prompt: a\nNegative prompt: b"), "-", "two negative prompts: one is a line of a prompt");
        Is(L("a cat <lora:x:1>", Line + ", Lora hashes: \"x: 1234\""), "x 1", "the list of those that were loaded agrees");
        Is(L("a cat <lora:x:1> <lora:gone:1>", Line + ", Lora hashes: \"x: 1234\""), "-", "or doesn't");
        Is(L("a cat", Line + ", Lora hashes: \"x: 1234\""), "-", "one that came another way");
        Is(L("a cat", Line + ", Hires prompt: \"b <lora:x:1>\""), "-", "one in the second pass");
        Is(L("a cat", Line + ", AddNet Enabled: True"), "-", "an extension that adds them");
        Is(L("a cat", Line.Replace("Version: v1.10.1", "Version: ComfyUI")), "-", "a program that may not list them");
        Is(L("a cat", Line.Replace("v1.10.1", "f2.0.1v1.10.1")), "no LoRA", "Forge");
    }

    // ───────────────────────── files ─────────────────────────

    static void Sources(string dir)
    {
        Directory.CreateDirectory(dir);
        string png = Path.Combine(dir, StudioName), json = Path.ChangeExtension(png, ".json");
        string At() => Shown(GenerationSettings.Of(png));
        void Texts(params byte[][] chunks) => File.WriteAllBytes(png, Png(chunks));
        var graph = TextChunk("prompt", Graph(Loader, Sampler, Decode, Save));
        var parameters = TextChunk("parameters", "a cat\n" + Line);

        Is(At(), "nothing", "a file that isn't there");
        Texts();
        Is(At(), "nothing", "a PNG without texts");
        Texts(parameters);
        Is(At(), FromLine + "no LoRA", "an Automatic1111 text");
        Texts(parameters, graph);
        Is(At(), All, "ComfyUI's graph comes before it");
        Texts(TextChunk("prompt", "a cat"), parameters);
        Is(At(), FromLine + "no LoRA", "a prompt that isn't a graph is no source");
        Texts(TextChunk("prompt", Graph("9 SaveImage images=@8", "8 LoadImage image=")), parameters);
        Is(At(), "nothing", "a graph that says nothing is one");

        Texts(graph);
        File.WriteAllText(json, StudioJson());
        Is(At(), "42 | 8 | 1.5 | euler | simple | k | a 0.8", "Studio's file comes first");
        File.WriteAllText(json, StudioJson(), new UTF8Encoding(true));
        Is(At(), "42 | 8 | 1.5 | euler | simple | k | a 0.8", "with a mark at its start as well");
        File.WriteAllText(json, StudioJson(file: "other.png"));
        Is(At(), All, "one about another picture is passed over");
        File.WriteAllBytes(json, new byte[] { 0x7B, 0xFF, 0xFE });
        Is(At(), All, "and a damaged one");
        using (var file = new FileStream(json, FileMode.Create)) file.SetLength(RulZImageGrid.PngText.MaxText + 1L);
        Is(At(), All, "and one that is too big");
        var open = Disk.OpenShared;
        var big = new Counted(new byte[RulZImageGrid.PngText.MaxText + 1]);
        Disk.OpenShared = p => p == json ? big : open(p);
        try { At(); }
        finally { Disk.OpenShared = open; }
        Check(big.Bytes == 0, "which isn't even read");
        File.Delete(json);

        using (new FileStream(png, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete)) Is(At(), All, "a file another program is writing to can be read");
        using (Disk.OpenShared(png))
        {
            using (new FileStream(png, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete)) { }
            File.Delete(png);
        }
        Check(!File.Exists(png), "and reading it keeps no program from changing or deleting it");
        string jpg = Path.ChangeExtension(png, ".jpg");
        File.WriteAllBytes(jpg, Png(graph));
        Is(Shown(GenerationSettings.Of(jpg)), "nothing", "texts are read from PNGs only");
        File.WriteAllText(json, StudioJson(file: Path.GetFileName(jpg)));
        Is(Shown(GenerationSettings.Of(jpg)), "42 | 8 | 1.5 | euler | simple | k | a 0.8", "Studio's file goes with any picture");
        Is(Shown(GenerationSettings.Of("bad\0name.png")), "nothing", "a path that can't be");
    }

    // ───────────────────────── texts and labels ─────────────────────────

    /// <summary>Slots from texts: "-" is an empty slot, "?" an image without settings, and "seed cfg [steps]" the others, with _ for one not known.</summary>
    internal static SettingsPlan Plan(int columns, params string[] slots) => new SettingsPlan(slots.Select(s => s != "-"), slots.Select(s =>
    {
        if (s == "-" || s == "?") return null;
        var v = s.Split(' ').Select(x => x == "_" ? null : x).ToArray();
        return new GenerationSettings { [Setting.Seed] = v[0], [Setting.Cfg] = v[1], [Setting.Steps] = v.Length > 2 ? v[2] : null };
    }), columns);

    static void Plans()
    {
        var full = new GenerationSettings { [Setting.Seed] = "42", [Setting.Steps] = "25", [Setting.Cfg] = "1", [Setting.Sampler] = "euler", [Setting.Scheduler] = "simple", [Setting.Model] = "model name", [Setting.Lora] = "lora-name 0.8" };
        string Text(GenerationSettings g, params Setting[] ticked) => new SettingsPlan(new[] { true }, new[] { g }, 1).Apply(ticked.Length == 0 ? GenerationSettings.All : ticked, false).Texts[0];
        Is(Text(full), "seed 42 · 25 steps · CFG 1 · euler · simple · model name · lora-name 0.8", "the whole text");
        Is(Text(full, Setting.Lora, Setting.Seed), "seed 42 · lora-name 0.8", "in the same order whatever was ticked first");
        Is(Text(new GenerationSettings { [Setting.Steps] = "1", [Setting.Lora] = GenerationSettings.NoLora }), "1 step · no LoRA", "what isn't known is left out, and no LoRA is known");
        Check(Text(new GenerationSettings { [Setting.Steps] = "1" }, Setting.Seed) == null, "nothing to write: the text stays");

        string Names(IEnumerable<Setting> l) => string.Join(",", l);
        Is(Names(Plan(2, "1 7", "2 7").Start()), "Seed", "those that differ are ticked at first");
        Is(Names(Plan(2, "1 7", "1 7", "?").Start()), "Seed,Cfg", "or all there are when none does");
        Is(Names(Plan(2, "1 7", "1 _").Start()), "Seed,Cfg", "one that isn't known doesn't differ");
        var p = Plan(2, "1 7", "-", "_ 7", "?");
        Check(p.Images == 3 && p.WithSettings == 2 && p.Count(Setting.Seed) == 1 && p.Count(Setting.Cfg) == 2 && p.Count(Setting.Steps) == 0, "the counts");
        Check(p.Example(-1) == 0 && p.Example(1) == 0 && p.Example(2) == 2 && p.Example(3) == 0, "the example is the selected image, if it has settings");
        Check(Plan(2, "-", "?", "1 1").Example(-1) == 2, "or the first that has");

        string Labels(SettingsPlan q, params Setting[] ticked)
        {
            var r = q.Apply(ticked.Length == 0 ? GenerationSettings.All : ticked, true);
            string Row(string[] l) => l == null ? "none" : string.Join("/", l.Select(x => x ?? "keep"));
            return $"{Row(r.ColLabels)} | {Row(r.RowLabels)} | {Row(r.Texts)}";
        }
        Is(Labels(Plan(2, "1 7", "1 8", "2 7", "2 8")), "CFG 7/CFG 8 | Seed 1/Seed 2 | keep/keep/keep/keep", "columns and rows");
        Is(Labels(Plan(2, "1 7 5", "1 8 5", "2 7 5", "2 8 5"), Setting.Seed, Setting.Cfg, Setting.Steps), "CFG 7/CFG 8 | Seed 1/Seed 2 | 5 steps/5 steps/5 steps/5 steps", "one that is the same everywhere stays in the text");
        Is(Labels(Plan(2, "1 7", "1 8", "2 7", "2 8"), Setting.Cfg), "CFG 7/CFG 8 | none | keep/keep/keep/keep", "only what is ticked");
        Is(Labels(Plan(2, "1 7", "2 7", "3 8", "4 8")), "none | CFG 7/CFG 8 | seed 1/seed 2/seed 3/seed 4", "rows only");
        Is(Labels(Plan(2, "1 7 5", "1 8 6"), Setting.Cfg, Setting.Steps), "5 steps · CFG 7/6 steps · CFG 8 | none | keep/keep", "two in one label");
        Is(Labels(Plan(2, "1 7", "1 8", "2 7", "2 9")), "none | Seed 1/Seed 2 | CFG 7/CFG 8/CFG 7/CFG 9", "one image that is different");
        Is(Labels(Plan(2, "1 7", "1 8", "1 7", "1 _")), "none | none | seed 1 · CFG 7/seed 1 · CFG 8/seed 1 · CFG 7/seed 1", "or not known");
        Is(Labels(Plan(2, "1 7", "1 8", "1 7", "?")), "none | none | seed 1 · CFG 7/seed 1 · CFG 8/seed 1 · CFG 7/keep", "or without any");
        Is(Labels(Plan(3, "1 7", "-", "1 8", "-", "-", "1 8")), "CFG 7/keep/CFG 8 | none | seed 1/keep/seed 1/keep/keep/seed 1", "empty slots say nothing, and a column of them keeps its label");
        Is(Labels(Plan(2, "1 7", "-", "-", "2 8")), "Seed 1 · CFG 7/Seed 2 · CFG 8 | none | keep/keep/keep/keep", "never for both sides");
        Is(Labels(Plan(3, "1 7", "1 8", "1 7", "1 7")), "CFG 7/CFG 8/CFG 7 | none | seed 1/seed 1/seed 1/seed 1", "a short last row");
        Is(Labels(Plan(2, "1 7", "2 7", "3 8")), "none | CFG 7/CFG 8 | seed 1/seed 2/seed 3", "that is a row like the others");
        Is(Labels(Plan(2, "1 7", "1 7")), "none | none | seed 1 · CFG 7/seed 1 · CFG 7", "nothing differs");
    }
}
