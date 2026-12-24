using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

namespace RulZImageGrid
{
    /// <summary>
    /// Reads the settings out of the graph that ComfyUI ran and stored in its PNG: every node by its id, with its class and
    /// inputs, where an input is a value or a link ["id", output]. It starts at the node that saved the picture and goes back
    /// along the links to the samplers. There are thousands of node classes, so most are unknown here: what an unknown one
    /// could have changed is left out. The graph can be damaged or made to hurt, so nothing here calls itself, every walk
    /// remembers where it has been, and the sizes are limited.
    /// </summary>
    sealed class ComfyGraph
    {
        internal const int MaxNodes = 10000, MaxSamplers = 50, MaxSaves = 20;
        /// <summary>
        /// True when a text of the node can load a LoRA with a tag such as "lora:name:0.8" in angle brackets, as the Impact
        /// Pack's detailers do with their "wildcard". There __name__ stands for a line of a file, which can have a tag too.
        /// </summary>
        bool MayHaveLoraTag(Node n)
        {
            foreach (var key in n.Inputs.Keys)
            {
                bool wildcard = key.IndexOf("wildcard", StringComparison.OrdinalIgnoreCase) >= 0;
                object v = Plain(n, key);
                if (v == null && wildcard && Linked(n, key)) return true; // put together by other nodes
                if (v is string text && (text.IndexOf("<lora:", StringComparison.OrdinalIgnoreCase) >= 0
                    || text.IndexOf("<lyco:", StringComparison.OrdinalIgnoreCase) >= 0 || (wildcard && text.Contains("__")))) return true;
            }
            return false;
        }

        const int LongestDetour = 100; // the most reroutes in a row that are followed

        sealed class Node
        {
            public string Class;
            public Dictionary<string, object> Inputs;

            public bool Has(string input) => Inputs.ContainsKey(input);
            public bool ClassHas(string word) => Class.IndexOf(word, StringComparison.OrdinalIgnoreCase) >= 0;

            // "ColorAdjust" has the four letters too.
            static readonly Regex Lora = new Regex("(?<!co)lora", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
            bool? aboutLoras;
            public static bool IsAboutLoras(string name) => Lora.IsMatch(name);
            public bool AboutLoras => (aboutLoras ?? (aboutLoras = IsAboutLoras(Class) || Inputs.Keys.Any(IsAboutLoras))).Value;
        }

        /// <summary>What one sampler says about itself.</summary>
        sealed class Sample
        {
            public readonly GenerationSettings Values = new GenerationSettings();
            /// <summary>It adds no noise of its own (the second half of a split run), so it has no seed to disagree with.</summary>
            public bool NoSeed;
            /// <summary>The LoRA nodes whose LoRAs are in the value.</summary>
            public readonly HashSet<Node> LorasRead = new HashSet<Node>();
        }

        /// <summary>What one node on a model's way does.</summary>
        sealed class ModelStep
        {
            public bool Loads;     // it is the end of the way
            public string Model;   // what it loads, if that is certain
            public List<(string name, string strength)> Loras; // what it adds, in order; null: not certain
            public Node Before;    // where it gets the model from; null when that is nowhere, or more than one place
        }

        readonly Dictionary<string, Node> nodes = new Dictionary<string, Node>();
        // What was worked out before: many samplers can share a part of the graph.
        readonly Dictionary<Node, Sample> samples = new Dictionary<Node, Sample>(); // null: not a sampler
        readonly Dictionary<Node, ModelStep> modelSteps = new Dictionary<Node, ModelStep>();
        int samplers;
        bool maybePreview; // the picture can be from a preview although the graph has a save node

        ComfyGraph() { }

        /// <summary>The settings; null when <paramref name="json"/> isn't such a graph, and empty when it is one that leaves everything open.</summary>
        public static GenerationSettings Read(object json, string imageName = null)
        {
            if (!(json is Dictionary<string, object> all) || all.Count == 0) return null;
            var graph = new ComfyGraph
            {
                // PreviewImage calls its files ComfyUI_temp_…; one that was saved by hand has the whole graph in it as well.
                maybePreview = imageName != null && imageName.IndexOf("_temp_", StringComparison.OrdinalIgnoreCase) >= 0,
            };
            foreach (var p in all)
            {
                if (!(p.Value is Dictionary<string, object> d) || !d.TryGetValue("class_type", out object c) || !(c is string name)) return null;
                graph.nodes[p.Key] = new Node { Class = name, Inputs = d.TryGetValue("inputs", out object i) && i is Dictionary<string, object> inputs ? inputs : new Dictionary<string, object>() };
            }
            return graph.nodes.Count > MaxNodes ? new GenerationSettings() : graph.Read();
        }

        GenerationSettings Read()
        {
            // With several nodes that save, the picture can be from any of them: what they all agree on is certain.
            var saves = Saves();
            GenerationSettings found = null;
            foreach (var save in saves.Count > MaxSaves ? new List<Node>() : saves)
            {
                var one = FromSave(save);
                if (found == null) found = one;
                else foreach (var s in GenerationSettings.All) if (found[s] != one[s]) found[s] = null;
            }
            return found ?? new GenerationSettings();
        }

        // ───────────────────────── links ─────────────────────────

        static bool IsLink(object v, out string id, out int output)
        {
            id = null;
            output = -1;
            if (!(v is object[] a) || a.Length != 2 || !(a[0] is string to) || !(a[1] is int n)) return false;
            id = to;
            output = n;
            return true;
        }

        static bool IsLink(object v) => IsLink(v, out _, out _);
        static bool Linked(Node n, string input) => n.Inputs.TryGetValue(input, out object v) && IsLink(v);

        Node Find(string id) => nodes.TryGetValue(id, out var n) ? n : null;

        /// <summary>A node that hands on its one input as it is. (ComfyUI's own never get this far: its web page leaves them out.)</summary>
        static bool IsReroute(Node n) => n.Class.StartsWith("Reroute", StringComparison.OrdinalIgnoreCase) && n.Inputs.Count == 1;

        /// <summary>The node an input is linked to, past any reroutes; null when there is none.</summary>
        Node Target(Node n, string input, out int output)
        {
            output = -1;
            if (!n.Inputs.TryGetValue(input, out object v)) return null;
            for (int step = 0; step <= LongestDetour; step++)
            {
                if (!IsLink(v, out string id, out output)) return null;
                var to = Find(id);
                if (to == null || !IsReroute(to)) return to;
                v = to.Inputs.Values.First();
            }
            return null; // too many, or they go round in a circle
        }

        /// <summary>
        /// The value of an input: its own, or the one a link ends at when that is a node that only holds a value. Null for a
        /// link to anything that works its value out.
        /// </summary>
        object Plain(Node n, string input, bool seed = false)
        {
            if (!n.Inputs.TryGetValue(input, out object v)) return null;
            for (int step = 0; step <= LongestDetour; step++)
            {
                if (!IsLink(v, out string id, out int output)) return v;
                var to = Find(id);
                string held = to == null || output != 0 ? null : IsReroute(to) ? to.Inputs.Keys.First() : HeldInput(to, seed);
                if (held == null) return null;
                v = to.Inputs[held];
            }
            return null;
        }

        static readonly HashSet<string> ValueNodes = new HashSet<string> { "easy int", "easy float", "easy string" };

        /// <summary>The input of a node that is there to hold one value, such as PrimitiveInt or INTConstant; null for all others, which may do sums with theirs.</summary>
        static string HeldInput(Node n, bool seed)
        {
            // "fixed", "randomize": what the web page does to the value after this run.
            var inputs = n.Inputs.Where(p => p.Key != "control_after_generate" && p.Key != "control_before_generate").ToList();
            bool holds = n.Class.StartsWith("Primitive", StringComparison.Ordinal) || n.ClassHas("Constant") || n.ClassHas("Literal") || ValueNodes.Contains(n.Class);
            if (holds && inputs.Count == 1) return inputs[0].Key;
            // Seed nodes have a few switches beside their seed. A second number could be added to it.
            bool seedNode = seed && n.ClassHas("seed") && n.Has("seed") && !inputs.Any(p => p.Key != "seed" && (IsLink(p.Value) || GenerationSettings.IsNumber(p.Value, out _)));
            return seedNode ? "seed" : null;
        }

        // ───────────────────────── from the saved picture to its samplers ─────────────────────────

        static readonly string[] Pictures = { "images", "image", "video" };

        /// <summary>
        /// The nodes that can have written the picture: the ones that save; without those, the ones at the end that take a
        /// picture; and only then a preview, whose picture can be saved by hand. A loose end next to a real save node was
        /// never run, and a preview is not what was saved, so neither counts then.
        /// </summary>
        List<Node> Saves()
        {
            var used = new HashSet<string>();
            foreach (var n in nodes.Values)
                foreach (var v in n.Inputs.Values)
                    if (IsLink(v, out string id, out _)) used.Add(id);
            bool Picture(Node n) => Linked(n, "images") || Linked(n, "image");
            var ends = nodes.Where(p => !used.Contains(p.Key)).Select(p => p.Value).ToList();
            if (maybePreview) return nodes.Values.Where(n => n.ClassHas("save") && Picture(n)).Union(ends.Where(Picture)).ToList();
            return new[]
            {
                nodes.Values.Where(n => n.ClassHas("save") && Picture(n)),
                nodes.Values.Where(n => n.ClassHas("save") && Linked(n, "video")),
                ends.Where(n => !n.ClassHas("preview") && Picture(n)),
                ends.Where(n => n.ClassHas("preview") && Picture(n)),
            }.Select(g => g.ToList()).FirstOrDefault(g => g.Count > 0) ?? new List<Node>();
        }

        /// <summary>
        /// Inputs that a picture doesn't come in by. All others are followed, whatever they are called: following one too many
        /// can only find a sampler too many, which leaves values out, and one too few would hide a sampler that disagrees.
        /// </summary>
        static readonly HashSet<string> NotPictures = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "model", "clip", "vae", "audio_vae", "positive", "negative", "conditioning", "noise", "guider", "sampler", "sigmas",
            "mask", "upscale_model", "control_net", "clip_vision", "clip_vision_output", "audio", "text", "prompt", "negative_prompt",
            "seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "width", "height", "batch_size", "filename_prefix",
        };

        GenerationSettings FromSave(Node save)
        {
            var nothing = new GenerationSettings();
            var found = new List<Sample>();
            bool otherSeed = false;
            var seen = new HashSet<Node>();
            var next = new Stack<Node>();
            // Of a save node only the picture: some also take the seed, the steps and so on, to write them in the file's name.
            if (!save.ClassHas("save") && SampleOf(save) != null) next.Push(save);
            else
                foreach (var input in Pictures)
                    if (save.Inputs.TryGetValue(input, out object v) && IsLink(v, out string id, out _))
                    {
                        var from = Find(id);
                        if (from == null) return nothing;
                        next.Push(from);
                    }
            while (next.Count > 0)
            {
                var n = next.Pop();
                if (!seen.Add(n)) continue;
                var sample = SampleOf(n);
                if (sample != null) found.Add(sample);
                else if (MaySample(n)) return nothing; // it can have redone the picture with settings of its own
                else if (n.Has("seed") || n.Has("noise_seed")) otherSeed = true; // adds grain, say: then there are two seeds
                foreach (var p in n.Inputs)
                {
                    if (!IsLink(p.Value, out string id, out _) || NotPictures.Contains(p.Key)) continue;
                    var from = Find(id);
                    if (from == null) return nothing; // a part of the graph is missing
                    next.Push(from);
                }
            }
            if (found.Count == 0 || samplers > MaxSamplers) return nothing;

            var all = new GenerationSettings();
            foreach (var s in GenerationSettings.All)
            {
                var values = found.Where(f => s != Setting.Seed || !f.NoSeed).Select(f => f.Values[s]).Distinct().ToList();
                if (values.Count == 1) all[s] = values[0]; // one that doesn't know its own disagrees as well
            }
            if (otherSeed) all[Setting.Seed] = null;
            if (all[Setting.Lora] != null && LoraElsewhere(save, new HashSet<Node>(found.SelectMany(f => f.LorasRead)))) all[Setting.Lora] = null;
            return all;
        }

        /// <summary>True for a node that isn't read as a sampler and yet has inputs that only sampling needs.</summary>
        static bool MaySample(Node n) => n.Has("steps")
            || new[] { "model", "guider", "sampler", "sigmas", "noise" }.Any(i => Linked(n, i))
            || n.Inputs.Any(p => p.Key.IndexOf("pipe", StringComparison.OrdinalIgnoreCase) >= 0 && IsLink(p.Value))
            // The nodes of online services: a picture goes in and a new one comes out.
            || ((n.Has("seed") || n.Has("noise_seed")) && (n.Has("prompt") || n.Has("model")));

        // ───────────────────────── one sampler ─────────────────────────

        Sample SampleOf(Node n)
        {
            if (samples.TryGetValue(n, out var known)) return known;
            var sample = samplers > MaxSamplers ? null : ReadSample(n);
            if (sample != null) samplers++;
            return samples[n] = sample;
        }

        /// <summary>What a sampler says; null when the node isn't one.</summary>
        Sample ReadSample(Node n)
        {
            bool custom = n.Class == "SamplerCustom", advanced = n.Class == "SamplerCustomAdvanced";
            // An unknown node is a sampler when it has every setting of ComfyUI's own.
            bool usual = new[] { "steps", "cfg", "sampler_name", "scheduler" }.All(n.Has) && (n.Has("seed") != n.Has("noise_seed"));
            if (!custom && !advanced && !usual) return n.Class == "KSampler" || n.Class == "KSamplerAdvanced" ? new Sample() : null;

            var one = new Sample();
            if (Linked(n, "script")) return one; // the Efficiency nodes' way to add a second pass with settings of its own
            if (advanced)
            {
                var noise = Target(n, "noise", out _);
                one.NoSeed = noise?.Class == "DisableNoise";
                if (noise?.Class == "RandomNoise") one.Values[Setting.Seed] = GenerationSettings.SeedText(Plain(noise, "noise_seed", true));
            }
            else
            {
                object adds = n.Has("add_noise") ? Plain(n, "add_noise") : true;
                one.NoSeed = Equals(adds, "disable") || Equals(adds, false);
                if (Equals(adds, "enable") || Equals(adds, true))
                    one.Values[Setting.Seed] = GenerationSettings.SeedText(Plain(n, n.Has("seed") ? "seed" : "noise_seed", true));
            }
            var guide = advanced ? Target(n, "guider", out _) : n;
            // BasicGuider has no CFG, and that is not the same as CFG 1.
            if (guide != null) one.Values[Setting.Cfg] = GenerationSettings.NumberText(Plain(guide, "cfg"));
            if (custom || advanced)
            {
                var sampler = Target(n, "sampler", out int output);
                if (sampler != null && output == 0 && !Linked(sampler, "sampler")) one.Values[Setting.Sampler] = GenerationSettings.NameText(Plain(sampler, "sampler_name"));
                ReadSigmas(n, one.Values);
            }
            else
            {
                one.Values[Setting.Steps] = GenerationSettings.StepsText(Plain(n, "steps"));
                one.Values[Setting.Sampler] = GenerationSettings.NameText(Plain(n, "sampler_name"));
                one.Values[Setting.Scheduler] = GenerationSettings.NameText(Plain(n, "scheduler"));
            }
            if (guide != null) ReadModel(guide, one);
            return one;
        }

        /// <summary>The scheduler and the steps of a sampler that gets its noise levels from another node.</summary>
        void ReadSigmas(Node sampler, GenerationSettings into)
        {
            var from = Target(sampler, "sigmas", out int output);
            bool part = false; // only some of the levels are used: how many is a sum
            for (int step = 0; from != null && (from.Class == "SplitSigmas" || from.Class == "SplitSigmasDenoise"); step++)
            {
                if (step > LongestDetour) return;
                part = true;
                from = Target(from, "sigmas", out output);
            }
            if (from == null || output != 0) return;
            if (from.Class == "ManualSigmas")
            {
                // Typed noise levels have no scheduler. A sampler goes from each to the next, always, so the steps are certain.
                if (!part && Plain(from, "sigmas") is string typed) into[Setting.Steps] = StepsBetween(typed);
                return;
            }
            const string Ending = "Scheduler";
            bool named = from.Has("scheduler"), own = from.Class.EndsWith(Ending, StringComparison.Ordinal) && from.Class != "BasicScheduler" && from.Class.Length > Ending.Length;
            if (Linked(from, "sigmas") || (!named && !own)) return; // it changes levels it is given, or isn't known
            // KarrasScheduler and the like are a scheduler of their own: that is their name.
            into[Setting.Scheduler] = GenerationSettings.NameText(named ? Plain(from, "scheduler") : from.Class.Substring(0, from.Class.Length - Ending.Length));
            if (!part) into[Setting.Steps] = GenerationSettings.StepsText(Plain(from, "steps"));
        }

        static readonly Regex Level = new Regex(@"^(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)$", RegexOptions.CultureInvariant);

        static string StepsBetween(string typed)
        {
            var levels = typed.Split(new[] { ',', ' ', '\n', '\r', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            return levels.All(Level.IsMatch) ? GenerationSettings.StepsText(levels.Length - 1) : null;
        }

        // ───────────────────────── the model and its LoRAs ─────────────────────────

        /// <summary>
        /// Goes from a sampler or guider up its "model" link, through the nodes that change the model, to the one that loads it.
        /// </summary>
        void ReadModel(Node from, Sample into)
        {
            var loras = new List<List<(string, string)>>(); // from the sampler to the loader
            var way = new HashSet<Node>();
            bool known = true;
            for (var n = ModelSource(from); n != null && way.Add(n);)
            {
                var step = StepOf(n);
                known &= step.Loras != null;
                loras.Add(step.Loras);
                n = step.Before;
                if (!step.Loads) continue;
                into.Values[Setting.Model] = step.Model;
                if (!known || step.Model == null) return; // a merge can have LoRAs in either half
                loras.Reverse(); // the node nearest to the loader is applied first
                into.Values[Setting.Lora] = GenerationSettings.LoraText(loras.SelectMany(l => l));
                into.LorasRead.UnionWith(way);
                return;
            }
        }

        ModelStep StepOf(Node n)
        {
            if (modelSteps.TryGetValue(n, out var step)) return step;
            bool loads = !Linked(n, "model");
            return modelSteps[n] = new ModelStep { Loads = loads, Model = loads ? LoadedModel(n) : null, Loras = LorasOf(n, loads), Before = loads ? null : ModelSource(n) };
        }

        /// <summary>The node that a node gets its model from; null when it has none, or a second one (a merge, a refiner, a guide of its own).</summary>
        Node ModelSource(Node n)
        {
            bool second = n.Inputs.Any(p => IsLink(p.Value) && p.Key != "model" && p.Key.IndexOf("model", StringComparison.OrdinalIgnoreCase) >= 0 && !Helpers.Contains(p.Key))
                || (Linked(n, "model") && (n.Has("ckpt_name") || n.Has("unet_name")));
            return second ? null : Target(n, "model", out _);
        }

        /// <summary>Links that say "model" and don't bring another one for making the picture.</summary>
        static readonly HashSet<string> Helpers = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            { "upscale_model", "model_patch", "clip_vision_model", "sam_model", "sam_model_opt", "strength_model" };

        static readonly string[] OtherFiles = { "vae", "clip", "lora", "text", "config", "control", "upscale" };

        /// <summary>The name of the model a node loads; null unless it is one model from one file.</summary>
        string LoadedModel(Node n)
        {
            if (n.Class == "UNETLoader") return GenerationSettings.ModelText(Plain(n, "unet_name"));
            if (n.Class == "CheckpointLoaderSimple" || n.Class == "CheckpointLoader") return GenerationSettings.ModelText(Plain(n, "ckpt_name"));
            string only = null;
            foreach (var key in n.Inputs.Keys)
            {
                if (OtherFiles.Any(o => key.IndexOf(o, StringComparison.OrdinalIgnoreCase) >= 0)) continue;
                object v = Plain(n, key);
                if (v == null && Linked(n, key)) return null; // it can be another model
                if (!GenerationSettings.IsModelFile(v)) continue;
                if (only != null) return null;
                only = (string)v;
            }
            return GenerationSettings.ModelText(only);
        }

        static readonly Regex PowerRow = new Regex("^lora_([0-9]{1,6})$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        /// <summary>The LoRAs a node on the model's way adds, with their strengths, in order: none for most. Null when it may add some that can't be read.</summary>
        List<(string name, string strength)> LorasOf(Node n, bool loads)
        {
            var none = new List<(string, string)>();
            if (!n.AboutLoras)
                // A model file that is put on top of a model can be a LoRA under another name.
                return !loads && n.Inputs.Keys.Any(k => GenerationSettings.IsModelFile(Plain(n, k))) ? null : none;
            if (loads) return null;
            if (n.Class == "Power Lora Loader (rgthree)") return PowerRows(n);

            string[] strengths;
            if (n.Class == "RulZOFTLoRALoader") strengths = new[] { "strength_oft", "strength_lora", "strength_lokr" };
            else
            {
                // LoraLoader, LoraLoaderModelOnly, WASPikaH3FlexLoRA, and any other with one LoRA and one strength for the model.
                strengths = new[] { "strength_model", "strength", "lora_strength" }.Where(n.Has).ToArray();
                if (strengths.Length != 1 || n.Inputs.Keys.Any(k => Node.IsAboutLoras(k) && k != "lora_name" && k != strengths[0])) return null;
            }
            object file = Plain(n, "lora_name");
            if (file is string f && f.Trim() == "None") return none;
            string name = GenerationSettings.ModelText(file);
            // The three strengths of RulZOFTLoRALoader (the last is optional) are for parts of one file: one number only says it when they are the same.
            var given = strengths.Where(n.Has).Select(k => GenerationSettings.NumberText(Plain(n, k))).Distinct().ToList();
            if (name == null || given.Count != 1 || given[0] == null) return null;
            // Off for the model, and still on for the prompt: neither "not used" nor a strength of 0 is right.
            if (given[0] == "0" && n.Has("strength_clip") && GenerationSettings.NumberText(Plain(n, "strength_clip")) != "0") return null;
            return new List<(string, string)> { (name, given[0]) };
        }

        /// <summary>rgthree's loader has a row per LoRA: lora_1, lora_2… each { on, lora, strength }, and with two strengths one for the prompt too.</summary>
        static List<(string name, string strength)> PowerRows(Node n)
        {
            var rows = new List<(int at, string name, string strength)>();
            foreach (var p in n.Inputs)
            {
                var m = PowerRow.Match(p.Key);
                if (!m.Success)
                {
                    if (p.Value is Dictionary<string, object> other && other.ContainsKey("lora")) return null;
                    continue;
                }
                if (!(p.Value is Dictionary<string, object> row) || !row.TryGetValue("on", out object on) || !(on is bool used)) return null;
                if (!used) continue;
                object Get(string key) => row.TryGetValue(key, out object v) ? v : null;
                if (Get("lora") is string file && file.Trim() == "None") continue;
                string name = GenerationSettings.ModelText(Get("lora")), strength = GenerationSettings.NumberText(Get("strength"));
                if (name == null || strength == null) return null;
                if (strength == "0" && Get("strengthTwo") != null && GenerationSettings.NumberText(Get("strengthTwo")) != "0") return null;
                rows.Add((int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture), name, strength));
            }
            return rows.OrderBy(r => r.at).Select(r => (r.name, r.strength)).ToList();
        }

        /// <summary>
        /// True when a node that has to do with LoRAs had a part in the picture without being on the way of its model: one for
        /// the prompt only, a list made by another node, or a tag in a text.
        /// </summary>
        bool LoraElsewhere(Node save, HashSet<Node> read)
        {
            var seen = new HashSet<Node> { save };
            var next = new Stack<Node>();
            next.Push(save);
            while (next.Count > 0)
            {
                var n = next.Pop();
                if (n != save && ((!read.Contains(n) && n.AboutLoras) || MayHaveLoraTag(n))) return true;
                foreach (var v in n.Inputs.Values)
                    if (IsLink(v, out string id, out _) && Find(id) is Node from && seen.Add(from)) next.Push(from);
            }
            return false;
        }
    }
}
