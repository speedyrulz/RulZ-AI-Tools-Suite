using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;

namespace RulZImageGrid
{
    /// <summary>What can be read about how an image was made, in the order it is written.</summary>
    enum Setting { Seed, Steps, Cfg, Sampler, Scheduler, Model, Lora }

    /// <summary>
    /// How one image was made, as far as its files say so for certain. A setting that isn't certain is null: it is left
    /// out, never guessed. Prompts are only looked through for LoRAs, and never kept.
    /// </summary>
    sealed class GenerationSettings
    {
        public static readonly Setting[] All = (Setting[])Enum.GetValues(typeof(Setting));

        /// <summary>The value of <see cref="Setting.Lora"/> for an image that is known to be made without any; null is "not known".</summary>
        public const string NoLora = "no LoRA";

        /// <summary>The longest value; a longer one is damage or a joke, and seven of these always fit a text in a grid file.</summary>
        internal const int LongestValue = 1000;

        readonly string[] values = new string[All.Length];

        public string this[Setting s]
        {
            get => values[(int)s];
            set => values[(int)s] = value == null || value.Length > LongestValue ? null : value;
        }

        public bool Any => values.Any(v => v != null);

        /// <summary>One setting as it stands in the text under an image.</summary>
        public static string InText(Setting s, string value)
        {
            switch (s)
            {
                case Setting.Seed: return "seed " + value;
                case Setting.Steps: return value + (value == "1" ? " step" : " steps");
                case Setting.Cfg: return "CFG " + value;
                default: return value;
            }
        }

        /// <summary>The same for a row or column label, which starts with a capital.</summary>
        public static string InLabel(Setting s, string value) => s == Setting.Seed ? "Seed " + value : InText(s, value);

        public static string NameOf(Setting s) => s == Setting.Cfg ? "CFG" : s == Setting.Lora ? "LoRA" : s.ToString();

        // ───────────────────────── the files ─────────────────────────

        /// <summary>
        /// The settings of an image file; null when there are none that can be read. Not for the UI thread, and not for an
        /// image that is on a share the user refused: it looks at the image and at the .json beside it.
        /// </summary>
        public static GenerationSettings Of(string path)
        {
            try
            {
                var found = Read(path);
                return found != null && found.Any ? found : null;
            }
            catch (Exception) { return null; } // whatever is wrong with the files of one image, the others go on
        }

        /// <summary>
        /// The first source of the right kind is used alone, also when it leaves settings out: filling its gaps from another
        /// would be guessing that both are about the same thing. RulZ Studio's file comes first, as it is written for this one
        /// picture and names it. ComfyUI's graph is next: it is what ran. The Automatic1111 text is last: ComfyUI's own nodes
        /// write one too, from what the user filled in there.
        /// </summary>
        static GenerationSettings Read(string path)
        {
            string beside = Path.ChangeExtension(path, ".json");
            if (Disk.Exists(beside))
            {
                var studio = StudioFile.Read(ReadText(beside), Path.GetFileName(path));
                if (studio != null) return studio;
            }
            if (!path.EndsWith(".png", StringComparison.OrdinalIgnoreCase)) return null;
            var texts = PngText.Read(path, "prompt", "parameters");
            if (texts.TryGetValue("prompt", out string prompt))
            {
                var comfy = ComfyGraph.Read(ParseJson(prompt), Path.GetFileName(path));
                if (comfy != null) return comfy;
            }
            return texts.TryGetValue("parameters", out string parameters) ? A1111Text.Read(parameters) : null;
        }

        /// <summary>A text file's text; null when it is too big or isn't UTF-8.</summary>
        static string ReadText(string path)
        {
            try
            {
                using (var fs = Disk.OpenShared(path))
                {
                    if (fs.Length > PngText.MaxText) return null;
                    using (var reader = new StreamReader(fs, new UTF8Encoding(false, true))) return reader.ReadToEnd();
                }
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is ArgumentException) { return null; }
        }

        /// <summary>JSON as dictionaries, arrays and values; null when it is damaged or nested too deep. NaN and Infinity, which Python writes, are read.</summary>
        internal static object ParseJson(string json)
        {
            // See GridFile: the reader makes a date of this, and takes ages for many of them.
            if (string.IsNullOrEmpty(json) || json.Length > PngText.MaxText || json.Contains("\"\\/Date(")) return null;
            try { return new JavaScriptSerializer { MaxJsonLength = PngText.MaxText, RecursionLimit = 100 }.DeserializeObject(json); }
            catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException || ex is FormatException || ex is OverflowException) { return null; }
        }

        // ───────────────────────── values, checked and in one form ─────────────────────────

        /// <summary>A number from JSON; false for anything else (true and "20" aren't numbers), and for NaN and the like.</summary>
        internal static bool IsNumber(object v, out decimal number)
        {
            number = 0;
            switch (v)
            {
                case int i: number = i; return true;
                case long l: number = l; return true;
                case decimal d: number = d; return true;
                case double d when Math.Abs(d) < 1e15: number = (decimal)d; return true; // false for NaN; a bigger one isn't exact any more
                default: return false;
            }
        }

        /// <summary>A whole number as text, or null.</summary>
        internal static string Whole(object v, decimal min, decimal max) =>
            IsNumber(v, out decimal d) && d == decimal.Truncate(d) && d >= min && d <= max ? d.ToString("0", CultureInfo.InvariantCulture) : null;

        internal static string SeedText(object v) => Whole(v, 0, ulong.MaxValue); // -1 stands for "a random one", so it says nothing

        internal static string StepsText(object v) => Whole(v, 1, 1000000);

        /// <summary>A number the short way, 0.8 for 0.80 and for 0.8000000000000002; null when it isn't one.</summary>
        internal static string NumberText(object v)
        {
            if (!IsNumber(v, out decimal d)) return null;
            string text = Math.Round(d, 6).ToString("0.######", CultureInfo.InvariantCulture);
            return text == "0" && d != 0 ? null : text;
        }

        /// <summary>A name from a file, if it can stand in a text; null for none, "None" and anything odd.</summary>
        internal static string NameText(object v)
        {
            if (!(v is string s)) return null;
            s = s.Trim();
            bool odd = s.Length == 0 || s.Length > 250 || s.Any(c => char.IsControl(c) || c == '\u2028' || c == '\u2029');
            return odd || string.Equals(s, "None", StringComparison.OrdinalIgnoreCase) ? null : s;
        }

        static readonly string[] ModelExtensions = { ".safetensors", ".ckpt", ".gguf", ".sft", ".pth", ".pt", ".bin" };

        internal static bool IsModelFile(object v) => v is string s && ModelExtensions.Any(x => s.Trim().EndsWith(x, StringComparison.OrdinalIgnoreCase));

        /// <summary>A model's file name without its folder and extension. Only a real extension goes: "qwen_image_2.1" keeps its ".1".</summary>
        internal static string ModelText(object v)
        {
            if (!(v is string s)) return null;
            s = s.Trim();
            string ext = ModelExtensions.FirstOrDefault(x => s.EndsWith(x, StringComparison.OrdinalIgnoreCase));
            if (ext != null) s = s.Substring(0, s.Length - ext.Length);
            return NameText(s.Substring(s.LastIndexOfAny(new[] { '/', '\\' }) + 1));
        }

        /// <summary>The LoRAs in the order they are applied, each a name and a strength; a strength of 0 is one that isn't used.</summary>
        internal static string LoraText(IEnumerable<(string name, string strength)> loras)
        {
            var used = loras.Where(l => l.strength != "0").Select(l => l.name + " " + l.strength).ToList();
            return used.Count == 0 ? NoLora : string.Join(", ", used);
        }
    }

    /// <summary>The settings file that RulZ Studio saves next to each picture (LibraryItem in its shared/types.ts).</summary>
    static class StudioFile
    {
        static readonly Regex ItemNumber = new Regex(@"^-[1-9][0-9]{0,5}$", RegexOptions.CultureInvariant);

        /// <summary>
        /// The settings in it; null when it isn't Studio's file for the picture with this file name, so another program's
        /// .json, or the file of a picture that was replaced or renamed, is not believed.
        /// </summary>
        public static GenerationSettings Read(string json, string imageName)
        {
            if (!(GenerationSettings.ParseJson(json) is Dictionary<string, object> item)) return null;
            string Text(string key) => item.TryGetValue(key, out object v) ? v as string : null;
            Dictionary<string, object> Part(Dictionary<string, object> of, string key) =>
                of != null && of.TryGetValue(key, out object v) ? v as Dictionary<string, object> : null;

            string id = Text("id"), job = Text("jobId"), file = Text("file"), kind = Text("kind");
            var settings = Part(item, "settings");
            var values = Part(settings, "values");
            if (string.IsNullOrEmpty(job) || id == null || file == null || values == null) return null;
            if (!id.StartsWith(job, StringComparison.Ordinal) || !ItemNumber.IsMatch(id.Substring(job.Length))) return null;
            if (!string.Equals(file.Substring(file.LastIndexOfAny(new[] { '/', '\\' }) + 1), imageName, StringComparison.OrdinalIgnoreCase)) return null;

            var none = new GenerationSettings();
            // The labelled picture of a LoRA test has the test's base settings in its file, and shows many others.
            if (kind != "image") return kind == "grid" || kind == "video" ? none : null;

            // What ComfyUI was sent, when it is there, is what made the picture. The settings aren't used for what it leaves
            // open: they are what was asked for, and for a workflow of the user's own no more than notes for the search.
            var sent = Part(item, "apiPrompt");
            if (sent != null && sent.Count > 0) return ComfyGraph.Read(sent) ?? none;
            if (settings.ContainsKey("workflow") || Equals(Value(settings, "recipeId"), "workflow")) return none;

            var found = new GenerationSettings
            {
                [Setting.Seed] = GenerationSettings.SeedText(Value(values, "seed")),
                [Setting.Steps] = GenerationSettings.StepsText(Value(values, "steps")),
                [Setting.Cfg] = GenerationSettings.NumberText(Value(values, "guidance")),
                [Setting.Sampler] = GenerationSettings.NameText(Value(values, "sampler")),
                [Setting.Scheduler] = GenerationSettings.NameText(Value(values, "scheduler")),
                [Setting.Model] = GenerationSettings.ModelText(Value(Part(settings, "models"), "diffusion")),
            };
            if (Value(settings, "loras") is object[] picks)
            {
                var loras = picks.Select(p => p as Dictionary<string, object>)
                    .Select(p => (name: GenerationSettings.ModelText(Value(p, "file")), strength: GenerationSettings.NumberText(Value(p, "strength")))).ToList();
                if (loras.All(l => l.name != null && l.strength != null)) found[Setting.Lora] = GenerationSettings.LoraText(loras);
            }
            return found;
        }

        static object Value(Dictionary<string, object> from, string key) => from != null && from.TryGetValue(key, out object v) ? v : null;
    }

    /// <summary>
    /// The text that Automatic1111 and Forge put in a PNG: the prompt, "Negative prompt: " and its text, and a last line
    /// such as "Steps: 20, Sampler: Euler, Schedule type: Simple, CFG scale: 7, Seed: 1, Model: name, Version: v1.10.1".
    /// </summary>
    static class A1111Text
    {
        static readonly Regex Tag = new Regex(@"<(?<kind>lora|lyco):(?<rest>[^<>]*)>", RegexOptions.CultureInvariant);

        const int MostTags = 250; // more is no prompt, and wouldn't fit under an image

        /// <summary>The settings, or null when the text isn't one of these.</summary>
        public static GenerationSettings Read(string text)
        {
            if (text == null) return null;
            var lines = text.Replace("\r\n", "\n").Split('\n', '\r');
            // The last one: a prompt can have such a line as well, and comes before it.
            int at = Array.FindLastIndex(lines, l => l.StartsWith("Steps: ", StringComparison.Ordinal));
            var values = at < 0 ? null : Pairs(lines[at]);
            string Value(string key) => values.TryGetValue(key, out string v) ? v : null;
            // Words in a prompt can start with "Steps: " too. The program writes these every time.
            if (values == null || Whole(Value("Steps")) == null || Whole(Value("Seed")) == null || Value("Sampler") == null || Value("CFG scale") == null) return null;
            // The picture of a whole test has the settings of its first image, and shows many others.
            if (Value("Script")?.StartsWith("X/Y/Z plot", StringComparison.Ordinal) == true) return new GenerationSettings();

            var found = new GenerationSettings
            {
                [Setting.Seed] = GenerationSettings.SeedText(Whole(Value("Seed"))),
                [Setting.Steps] = GenerationSettings.StepsText(Whole(Value("Steps"))),
                [Setting.Cfg] = GenerationSettings.NumberText(Number(Value("CFG scale"))),
                [Setting.Sampler] = GenerationSettings.NameText(Value("Sampler")),
                [Setting.Scheduler] = GenerationSettings.NameText(Value("Schedule type")),
                [Setting.Model] = GenerationSettings.ModelText(Value("Model")),
            };
            // A second pass (hires fix, ADetailer) or a refiner with another value: neither of the two is the picture's.
            void Second(Setting s, string name)
            {
                bool Differs(string v) => (s == Setting.Steps && v == "0") || v.StartsWith("Use same ", StringComparison.OrdinalIgnoreCase) ? false // as in the first pass
                    : s == Setting.Cfg ? GenerationSettings.NumberText(Number(v)) != found[s]
                    : (s == Setting.Model ? GenerationSettings.ModelText(v) : v.Trim()) != found[s];
                if (values.Any(p => (p.Key.StartsWith("Hires ", StringComparison.OrdinalIgnoreCase) || p.Key.StartsWith("ADetailer ", StringComparison.OrdinalIgnoreCase))
                    && p.Key.IndexOf(" " + name, StringComparison.OrdinalIgnoreCase) >= 0 && p.Key.IndexOf("Distilled", StringComparison.OrdinalIgnoreCase) < 0
                    && p.Key.IndexOf(" use separate ", StringComparison.OrdinalIgnoreCase) < 0 // only says that the value itself follows
                    && Differs(p.Value))) found[s] = null;
            }
            Second(Setting.Steps, "steps");
            Second(Setting.Cfg, "CFG scale");
            Second(Setting.Sampler, "sampler");
            Second(Setting.Scheduler, "schedule");
            Second(Setting.Model, "checkpoint");
            if (values.Keys.Any(k => k.StartsWith("Refiner", StringComparison.OrdinalIgnoreCase))) found[Setting.Model] = null;
            found[Setting.Lora] = Loras(lines.Take(at).ToList(), values);
            return found;
        }

        /// <summary>The "Name: value" pairs on the line; null when it isn't made of them from start to end. One that is there twice with two values is left out.</summary>
        static Dictionary<string, string> Pairs(string line)
        {
            var pairs = new Dictionary<string, string>();
            var twice = new List<string>();
            for (int at = 0; at < line.Length;)
            {
                int colon = line.IndexOf(':', at);
                string key = colon < 0 ? "" : line.Substring(at, colon - at).Trim();
                if (key.Length == 0 || key.IndexOfAny(new[] { ',', '"' }) >= 0) return null;
                int from = colon + 1;
                while (from < line.Length && line[from] == ' ') from++;
                int to = ValueEnd(line, from), next = to;
                while (next < line.Length && line[next] == ' ') next++;
                if (next < line.Length && line[next] != ',') return null;
                string value = line.Substring(from, to - from).Trim();
                if (value.Length > 1 && value[0] == '"') value = GenerationSettings.ParseJson(value) as string ?? value;
                if (pairs.TryGetValue(key, out string other) && other != value) twice.Add(key);
                pairs[key] = value;
                at = next + 1;
                while (at < line.Length && line[at] == ' ') at++;
            }
            foreach (var key in twice) pairs.Remove(key);
            return pairs;
        }

        /// <summary>Where a value ends: at the comma, but one with commas in it is in quotes, or in the brackets of the JSON that some extensions add.</summary>
        static int ValueEnd(string line, int from)
        {
            int depth = 0;
            bool quoted = false, plain = from >= line.Length || "\"{[".IndexOf(line[from]) < 0;
            for (int i = from; i < line.Length; i++)
            {
                char c = line[i];
                if (plain)
                {
                    if (c == ',') return i;
                    continue;
                }
                if (quoted && c == '\\') i++;
                else if (c == '"') quoted = !quoted;
                else if (!quoted && (c == '{' || c == '[')) depth++;
                else if (!quoted && (c == '}' || c == ']')) depth--;
                if (!quoted && depth == 0) return Math.Min(i + 1, line.Length);
            }
            return line.Length;
        }

        /// <summary>The LoRAs from the tags in the prompt, which is where these programs take them from.</summary>
        /// <param name="before">The lines before the settings: the prompt, and from "Negative prompt:" on the negative one, whose tags do nothing.</param>
        static string Loras(List<string> before, Dictionary<string, string> values)
        {
            int negative = before.FindIndex(l => l.StartsWith("Negative prompt:", StringComparison.Ordinal));
            // Twice: one of them is a line of a prompt, and nothing says which.
            if (negative >= 0 && before.FindLastIndex(l => l.StartsWith("Negative prompt:", StringComparison.Ordinal)) != negative) return null;
            string prompt = string.Join("\n", negative < 0 ? before : before.Take(negative));
            var tags = Tag.Matches(prompt).Cast<Match>().ToList();
            string hashes = values.TryGetValue("Lora hashes", out string h) ? h : null;
            // Other ways to use one: the AddNet extension, a prompt of its own for the second pass, sites that list what they used.
            if (values.Any(p => p.Key != "Lora hashes" && (p.Key.IndexOf("lora", StringComparison.OrdinalIgnoreCase) >= 0 || p.Key.StartsWith("AddNet", StringComparison.OrdinalIgnoreCase)
                || p.Key.StartsWith("Civitai", StringComparison.OrdinalIgnoreCase) || p.Value.Contains("<lora:") || p.Value.Contains("<lyco:")))) return null;
            if (tags.Count == 0)
            {
                // Only these two are known to need a tag; other programs that write this text may list none at all.
                bool itself = values.TryGetValue("Version", out string version) && Regex.IsMatch(version, "^[vf][0-9]");
                return itself && hashes == null ? GenerationSettings.NoLora : null;
            }
            if (tags.Count > MostTags) return null;
            var loras = new List<(string name, string strength)>();
            foreach (var tag in tags)
            {
                var parts = tag.Groups["rest"].Value.Split(':');
                // Only name and strength: with more numbers it has several strengths.
                string name = parts.Length == 2 && tag.Groups["kind"].Value == "lora" ? GenerationSettings.ModelText(parts[0]) : null;
                string strength = name == null ? null : GenerationSettings.NumberText(Number(parts[1]));
                if (strength == null || loras.Any(l => l.name == name)) return null;
                loras.Add((name, strength));
            }
            // The LoRAs that were really loaded, when it says so: a tag for a file that wasn't found did nothing.
            return hashes != null && hashes.Split(',').Length != loras.Count ? null : GenerationSettings.LoraText(loras);
        }

        static object Number(string text) =>
            decimal.TryParse(text?.Trim(), NumberStyles.AllowLeadingSign | NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out decimal d) ? (object)d : null;

        static object Whole(string text) => decimal.TryParse(text?.Trim(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out decimal d) ? (object)d : null;
    }
}
