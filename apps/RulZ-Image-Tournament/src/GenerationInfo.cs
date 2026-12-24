using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;

namespace RulZ.ImageTournament
{
    // The settings an image was made with, read from the text blocks of a PNG (ComfyUI and A1111/Forge write them).
    // No UI here. A value that isn't in the file stays null.
    sealed class GenerationInfo
    {
        public string Model, Seed, Steps, Cfg, Sampler, Scheduler, Prompt;
        public string Problem;
        public readonly List<string> Loras = new List<string>();     // as shown: name, times sign, strength
        public readonly List<string> LoraNames = new List<string>();

        const string TooLarge = "too large to read";
        const int MaxInflated = 32 * 1024 * 1024;
        const int MaxText = 16 * 1024 * 1024;
        const int MaxLoras = 100;

        bool IsEmpty
        {
            get
            {
                return Model == null && Seed == null && Steps == null && Cfg == null && Sampler == null
                    && Scheduler == null && Prompt == null && Loras.Count == 0;
            }
        }

        public static GenerationInfo Read(byte[] png)
        {
            try
            {
                TextBlock prompt, parameters;
                if (!ReadTextBlocks(png, out prompt, out parameters)) return null;

                GenerationInfo comfy = FromBlock(prompt, true);
                if (comfy != null && comfy.Problem == null) return comfy;
                GenerationInfo a1111 = FromBlock(parameters, false);
                if (a1111 != null && a1111.Problem == null) return a1111;
                return comfy ?? a1111;
            }
            catch (Exception)
            {
                return null; // a damaged or odd file simply has no settings
            }
        }

        static GenerationInfo FromBlock(TextBlock block, bool comfy)
        {
            if (block == null) return null;
            try
            {
                if (block.TooLarge || block.Data.Length > MaxText) return new GenerationInfo { Problem = TooLarge };
                string text = Decode(block.Data);
                GenerationInfo info = comfy ? ComfyReader.Read(text) : ReadA1111(text);
                if (info == null || (info.IsEmpty && info.Problem == null)) return null;
                return info;
            }
            catch (TooDeepException)
            {
                return new GenerationInfo { Problem = TooLarge };
            }
            catch (Exception)
            {
                return null; // the other block may still be readable
            }
        }

        // ---- comparing ----

        public static List<KeyValuePair<string, string[]>> Compare(GenerationInfo a, GenerationInfo b)
        {
            var rows = new List<KeyValuePair<string, string[]>>();
            AddRow(rows, "Model", a == null ? null : a.Model, b == null ? null : b.Model);
            AddLoraRow(rows, a, b);
            AddRow(rows, "Seed", a == null ? null : a.Seed, b == null ? null : b.Seed);
            AddRow(rows, "Steps", a == null ? null : a.Steps, b == null ? null : b.Steps);
            AddRow(rows, "CFG", a == null ? null : a.Cfg, b == null ? null : b.Cfg);
            AddRow(rows, "Sampler", a == null ? null : a.Sampler, b == null ? null : b.Sampler);
            AddRow(rows, "Scheduler", a == null ? null : a.Scheduler, b == null ? null : b.Scheduler);
            AddRow(rows, "Prompt", a == null ? null : a.Prompt, b == null ? null : b.Prompt);
            return rows;
        }

        static void AddRow(List<KeyValuePair<string, string[]>> rows, string label, string left, string right)
        {
            left = left ?? "";
            right = right ?? "";
            if (left.Length == 0 && right.Length == 0) return;
            rows.Add(new KeyValuePair<string, string[]>(label,
                new[] { left, right, string.Equals(left, right, StringComparison.Ordinal) ? "" : "1" }));
        }

        static void AddLoraRow(List<KeyValuePair<string, string[]>> rows, GenerationInfo a, GenerationInfo b)
        {
            var left = a == null ? new List<string>() : new List<string>(a.Loras);
            var right = b == null ? new List<string>() : new List<string>(b.Loras);
            if (left.Count == 0 && right.Count == 0) return;
            string leftText = string.Join(", ", left.ToArray()), rightText = string.Join(", ", right.ToArray());
            // The same LoRAs listed in another order are not a difference.
            left.Sort(StringComparer.Ordinal);
            right.Sort(StringComparer.Ordinal);
            bool same = string.Join("\n", left.ToArray()) == string.Join("\n", right.ToArray());
            rows.Add(new KeyValuePair<string, string[]>("LoRAs", new[] { leftText, rightText, same ? "" : "1" }));
        }

        // At most "length" characters of a (one more rather than split a surrogate pair), not counting the marks.
        public static string FirstDifference(string a, string b, int length)
        {
            if (string.IsNullOrEmpty(a) || length <= 0) return "";
            if (a.Length <= length) return a;
            b = b ?? "";
            int at = 0;
            while (at < a.Length && at < b.Length && a[at] == b[at]) at++;
            if (at == a.Length && a.Length == b.Length) at = 0;

            int start = Math.Max(0, Math.Min(at - Math.Min(16, length / 4), a.Length - 1));
            if (SplitsPair(a, start)) start--;
            int end = (int)Math.Min(a.Length, (long)start + length);
            if (SplitsPair(a, end)) end--;
            if (end <= start) end = Math.Min(a.Length, start + 2);
            return (start > 0 ? "\u2026" : "") + a.Substring(start, end - start) + (end < a.Length ? "\u2026" : "");
        }

        static bool SplitsPair(string s, int index)
        {
            return index > 0 && index < s.Length && char.IsLowSurrogate(s[index]) && char.IsHighSurrogate(s[index - 1]);
        }

        // ---- PNG ----

        sealed class TextBlock
        {
            public byte[] Data;
            public bool TooLarge;
        }

        static bool ReadTextBlocks(byte[] png, out TextBlock prompt, out TextBlock parameters)
        {
            prompt = null;
            parameters = null;
            byte[] signature = { 137, 80, 78, 71, 13, 10, 26, 10 };
            if (png == null || png.Length < signature.Length) return false;
            for (int i = 0; i < signature.Length; i++)
                if (png[i] != signature[i]) return false;

            long pos = signature.Length;
            while (pos + 8 <= png.Length)
            {
                int p = (int)pos;
                long size = ((long)png[p] << 24) | ((long)png[p + 1] << 16) | ((long)png[p + 2] << 8) | png[p + 3];
                if (size > png.Length - pos - 8) break; // cut off or corrupt: keep what was read so far
                string type = Encoding.ASCII.GetString(png, p + 4, 4);
                if (type == "IEND") break;
                if (type == "tEXt" || type == "zTXt" || type == "iTXt")
                {
                    int start = p + 8, end = start + (int)size;
                    int zero = Array.IndexOf(png, (byte)0, start, (int)size);
                    if (zero > start && zero - start <= 79)
                    {
                        string keyword = Encoding.ASCII.GetString(png, start, zero - start);
                        // Only the first block of each keyword counts, so repeated bad blocks cost nothing.
                        if (keyword == "prompt" && prompt == null) prompt = ReadBlock(png, type, zero + 1, end);
                        else if (keyword == "parameters" && parameters == null)
                            parameters = ReadBlock(png, type, zero + 1, end);
                    }
                }
                pos += 12 + size;
            }
            return prompt != null || parameters != null;
        }

        static TextBlock ReadBlock(byte[] png, string type, int start, int end)
        {
            bool compressed = false;
            if (type == "zTXt")
            {
                if (start >= end || png[start] != 0) return null;
                start++;
                compressed = true;
            }
            else if (type == "iTXt")
            {
                // compression flag, compression method, language tag, translated keyword, text
                if (start + 2 > end) return null;
                compressed = png[start] != 0;
                if (compressed && png[start + 1] != 0) return null;
                start += 2;
                for (int field = 0; field < 2; field++)
                {
                    int zero = Array.IndexOf(png, (byte)0, start, end - start);
                    if (zero < 0) return null;
                    start = zero + 1;
                }
            }
            if (compressed) return Inflate(png, start, end);
            var data = new byte[end - start];
            Buffer.BlockCopy(png, start, data, 0, data.Length);
            return new TextBlock { Data = data };
        }

        static TextBlock Inflate(byte[] png, int start, int end)
        {
            // A zlib stream is a 2 byte header, then deflate data.
            if (end - start < 2 || (png[start] & 0x0F) != 8 || (png[start + 1] & 0x20) != 0) return null;
            try
            {
                using (var input = new MemoryStream(png, start + 2, end - start - 2, false))
                using (var deflate = new DeflateStream(input, CompressionMode.Decompress))
                using (var output = new MemoryStream())
                {
                    var buffer = new byte[65536];
                    int n;
                    while ((n = deflate.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        if (output.Length + n > MaxInflated) return new TextBlock { TooLarge = true };
                        output.Write(buffer, 0, n);
                    }
                    return new TextBlock { Data = output.ToArray() };
                }
            }
            catch (InvalidDataException)
            {
                return null;
            }
        }

        // UTF-8 when the bytes are valid UTF-8, else Latin-1 (what the PNG standard says for tEXt).
        static string Decode(byte[] data)
        {
            string text;
            try { text = new UTF8Encoding(false, true).GetString(data); }
            catch (ArgumentException) { text = Encoding.GetEncoding(28591).GetString(data); }
            return text.TrimStart('\uFEFF').TrimEnd('\0');
        }

        // ---- shared ----

        static string FileName(string path)
        {
            if (path == null) return null;
            string name = path.Trim();
            name = name.Substring(name.LastIndexOfAny(new[] { '/', '\\' }) + 1);
            // Only known endings are cut: a name such as "style-v1.5" keeps its dot.
            foreach (string ext in new[] { ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx" })
                if (name.EndsWith(ext, StringComparison.OrdinalIgnoreCase))
                {
                    name = name.Substring(0, name.Length - ext.Length);
                    break;
                }
            return name.Length == 0 || string.Equals(name, "None", StringComparison.OrdinalIgnoreCase) ? null : name;
        }

        static string Number(double value)
        {
            return value.ToString("0.######", CultureInfo.InvariantCulture);
        }

        static bool TryNumber(string text, out double value)
        {
            return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value)
                && !double.IsNaN(value) && !double.IsInfinity(value);
        }

        void AddLora(string name, string strength)
        {
            if (name == null || Loras.Count >= MaxLoras) return;
            Loras.Add(strength == null ? name : name + " \u00d7 " + strength);
            LoraNames.Add(name);
        }

        static string NullIfBlank(string text)
        {
            if (text == null) return null;
            text = text.Trim();
            return text.Length == 0 ? null : text;
        }

        // ---- A1111 / Forge ----

        static GenerationInfo ReadA1111(string text)
        {
            string[] lines = text.Replace("\r\n", "\n").Split('\n');
            int settings = -1;
            for (int i = lines.Length - 1; i >= 0 && settings < 0; i--)
                if (lines[i].StartsWith("Steps:", StringComparison.Ordinal)) settings = i;

            int promptEnd = settings < 0 ? lines.Length : settings;
            int negative = -1;
            for (int i = 0; i < promptEnd && negative < 0; i++)
                if (lines[i].StartsWith("Negative prompt:", StringComparison.Ordinal)) negative = i;
            if (settings < 0 && negative < 0) return null; // some other program's "parameters"

            var info = new GenerationInfo();
            info.Prompt = NullIfBlank(string.Join("\n", lines, 0, negative < 0 ? promptEnd : negative));
            if (info.Prompt != null) info.AddPromptLoras(info.Prompt);
            if (settings < 0) return info;

            Dictionary<string, string> values = ReadSettings(lines[settings]);
            info.Steps = Value(values, "Steps");
            info.Sampler = Value(values, "Sampler");
            info.Scheduler = Value(values, "Schedule type");
            info.Cfg = Value(values, "CFG scale");
            info.Seed = Value(values, "Seed");
            info.Model = FileName(Value(values, "Model"));
            return info;
        }

        static string Value(Dictionary<string, string> values, string key)
        {
            string value;
            return values.TryGetValue(key, out value) ? NullIfBlank(value) : null;
        }

        // "Key: value, Key: value". A value may be quoted or in braces, and then holds commas of its own.
        static Dictionary<string, string> ReadSettings(string line)
        {
            var values = new Dictionary<string, string>(StringComparer.Ordinal);
            int i = 0;
            while (i < line.Length)
            {
                int colon = i;
                while (colon < line.Length && line[colon] != ':' && line[colon] != ',') colon++;
                if (colon >= line.Length) break;
                if (line[colon] == ',') { i = colon + 1; continue; }
                string key = line.Substring(i, colon - i).Trim();

                i = colon + 1;
                while (i < line.Length && line[i] == ' ') i++;
                string value;
                if (i < line.Length && line[i] == '"')
                {
                    var quoted = new StringBuilder();
                    for (i++; i < line.Length && line[i] != '"'; i++)
                    {
                        if (line[i] == '\\' && i + 1 < line.Length) i++;
                        quoted.Append(line[i]);
                    }
                    value = quoted.ToString();
                    while (i < line.Length && line[i] != ',') i++;
                }
                else
                {
                    int start = i, depth = 0;
                    bool inString = false;
                    for (; i < line.Length; i++)
                    {
                        char c = line[i];
                        if (inString)
                        {
                            if (c == '\\') i++;
                            else if (c == '"') inString = false;
                        }
                        else if (c == '{' || c == '[') depth++;
                        else if ((c == '}' || c == ']') && depth > 0) depth--;
                        else if (c == '"' && depth > 0) inString = true;
                        else if (c == ',' && depth == 0) break;
                    }
                    value = line.Substring(start, Math.Min(i, line.Length) - start);
                }
                i++;
                if (!values.ContainsKey(key)) values.Add(key, value);
            }
            return values;
        }

        // <lora:name:weight> in the prompt; no weight means 1.
        void AddPromptLoras(string prompt)
        {
            int i = 0;
            while (Loras.Count < MaxLoras && (i = prompt.IndexOf("<lora:", i, StringComparison.OrdinalIgnoreCase)) >= 0)
            {
                i += 6;
                int close = prompt.IndexOfAny(new[] { '<', '>' }, i);
                if (close < 0) break;
                if (prompt[close] != '>') continue;
                string[] parts = prompt.Substring(i, close - i).Split(':');
                string strength = parts.Length > 1 ? parts[1].Trim() : "1";
                if (strength.Length == 0) strength = "1";
                double number;
                if (TryNumber(strength.Substring(strength.IndexOf('=') + 1), out number))
                {
                    if (number == 0) continue;
                    strength = Number(number);
                }
                AddLora(FileName(parts[0]), strength);
            }
        }

        // ---- ComfyUI ----

        sealed class Node
        {
            public string Class;
            public Dictionary<string, object> Inputs;
            public bool IsRead; // some other node takes its output

            public object Get(string name)
            {
                object value;
                return Inputs.TryGetValue(name, out value) ? value : null;
            }
        }

        // Reads the "prompt" block: node id to { class_type, inputs }, where an input is a value or [node id, slot].
        sealed class ComfyReader
        {
            const int MaxHops = 32;
            const int MaxWalk = 64;
            const int MaxChain = 256;

            readonly Dictionary<string, Node> graph = new Dictionary<string, Node>(StringComparer.Ordinal);
            readonly GenerationInfo info = new GenerationInfo();

            public static GenerationInfo Read(string json)
            {
                var root = new JsonReader(json).ReadDocument() as Dictionary<string, object>;
                if (root == null) return null;
                var reader = new ComfyReader();
                foreach (var pair in root)
                {
                    var entry = pair.Value as Dictionary<string, object>;
                    if (entry == null) continue;
                    object type, inputs;
                    entry.TryGetValue("class_type", out type);
                    entry.TryGetValue("inputs", out inputs);
                    if (!(type is string)) continue;
                    reader.graph[pair.Key] = new Node
                    {
                        Class = (string)type,
                        Inputs = inputs as Dictionary<string, object> ?? new Dictionary<string, object>(),
                    };
                }
                Node sampler = reader.FindOutputSampler();
                if (sampler == null) return null;
                reader.ReadSampler(sampler);
                return reader.info;
            }

            Node Link(object value)
            {
                var list = value as List<object>;
                if (list == null || list.Count != 2 || !(list[1] is JsonNumber)) return null;
                string id = list[0] as string;
                var number = list[0] as JsonNumber;
                if (number != null) id = number.Text;
                Node node;
                return id != null && graph.TryGetValue(id, out node) ? node : null;
            }

            static int Slot(object link)
            {
                var list = link as List<object>;
                double slot;
                return list != null && TryNumber(((JsonNumber)list[1]).Text, out slot) && slot >= 0 && slot < 1000
                    ? (int)slot : 0;
            }

            // ---- finding the sampler ----

            static bool IsSampler(Node node)
            {
                string c = node.Class;
                if (c == "KSampler" || c == "KSamplerAdvanced" || c == "SamplerCustom" || c == "SamplerCustomAdvanced")
                    return true;
                var i = node.Inputs;
                if (i.ContainsKey("guider") && i.ContainsKey("sigmas")) return true;
                return (i.ContainsKey("seed") || i.ContainsKey("noise_seed"))
                    && (i.ContainsKey("steps") || i.ContainsKey("positive"));
            }

            // Saved images first, then previews and the like, then anything whose output nobody takes.
            Node FindOutputSampler()
            {
                foreach (Node node in graph.Values)
                    foreach (object value in node.Inputs.Values)
                    {
                        Node source = Link(value);
                        if (source != null) source.IsRead = true;
                    }

                var saved = new List<Node>();
                var shown = new List<Node>();
                var ends = new List<Node>();
                foreach (Node node in graph.Values)
                {
                    bool imageEnd = !node.IsRead && Link(node.Get("images")) != null;
                    bool saves = imageEnd && node.Class.IndexOf("Save", StringComparison.Ordinal) >= 0;
                    if (node.Class == "SaveImage" || saves) saved.Add(node);
                    else if (imageEnd || node.Class == "PreviewImage") shown.Add(node);
                    else if (!node.IsRead) ends.Add(node);
                }
                return NearestSampler(saved) ?? NearestSampler(shown) ?? NearestSampler(ends);
            }

            // Breadth first; the visited set also stops loops.
            Node NearestSampler(List<Node> from)
            {
                var queue = new Queue<Node>(from);
                var seen = new HashSet<Node>(from);
                while (queue.Count > 0)
                {
                    Node node = queue.Dequeue();
                    if (IsSampler(node)) return node;
                    foreach (object value in node.Inputs.Values)
                    {
                        Node source = Link(value);
                        if (source != null && seen.Add(source)) queue.Enqueue(source);
                    }
                }
                return null;
            }

            // ---- reading it ----

            void ReadSampler(Node sampler)
            {
                Node guider = Link(sampler.Get("guider"));

                info.Seed = SeedOf(sampler);
                Node noise = Link(sampler.Get("noise"));
                bool noNoise = Scalar(sampler.Get("add_noise"), "add_noise") as string == "disable"
                    || (noise != null && noise.Class == "DisableNoise");
                if (noNoise || info.Seed == null)
                {
                    // A second pass: the seed that matters is the one of the pass before it.
                    Node before = Link(sampler.Get("latent_image"));
                    Node first = before == null ? null : NearestSampler(new List<Node> { before });
                    if (first != null && first != sampler) info.Seed = SeedOf(first) ?? info.Seed;
                }

                info.Steps = Format(Scalar(sampler.Get("steps") ?? Through(sampler, "sigmas", "steps"), "steps"));
                info.Scheduler = Format(Scalar(sampler.Get("scheduler") ?? Through(sampler, "sigmas", "scheduler"),
                    "scheduler"));
                info.Sampler = Format(Scalar(sampler.Get("sampler_name") ?? Through(sampler, "sampler", "sampler_name"),
                    "sampler_name"));
                info.Cfg = Format(Scalar(sampler.Get("cfg") ?? Through(sampler, "guider", "cfg")
                    ?? Through(sampler, "guider", "cfg_conds"), "cfg"));

                object model = sampler.Get("model") ?? Through(sampler, "guider", "model")
                    ?? Through(sampler, "sigmas", "model");
                ReadModel(Link(model));
                if (info.Model == null) info.Model = ModelUpstream(sampler);

                object positive = sampler.Get("positive") ?? sampler.Get("text_embeds");
                if (positive == null && guider != null)
                    positive = guider.Get("positive") ?? guider.Get("conditioning") ?? guider.Get("cond1");
                var parts = new List<string>();
                if (positive is string) AddPart(parts, (string)positive);
                else CollectPrompt(positive, new HashSet<Node>(), parts);
                if (parts.Count > 0) info.Prompt = string.Join("\n", parts.ToArray());
            }

            string SeedOf(Node sampler)
            {
                object value = sampler.Get("seed") ?? sampler.Get("noise_seed")
                    ?? Through(sampler, "noise", "noise_seed") ?? Through(sampler, "noise", "seed");
                value = Scalar(value, "seed");
                var number = value as JsonNumber;
                if (number == null) return Format(value);

                string text = number.Text;
                if (text.IndexOfAny(new[] { '.', 'e', 'E', 'N', 'I' }) < 0) return text; // exact, however large
                decimal whole;
                if (decimal.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out whole))
                    return decimal.Truncate(whole).ToString("0", CultureInfo.InvariantCulture);
                double d;
                return TryNumber(text, out d) ? d.ToString("F0", CultureInfo.InvariantCulture) : null;
            }

            // The input "name" of the first node along the "link" inputs that has it.
            object Through(Node node, string link, string name)
            {
                var seen = new HashSet<Node> { node };
                Node next = Link(node.Get(link));
                for (int hop = 0; hop < MaxHops && next != null && seen.Add(next); hop++)
                {
                    object value = next.Get(name);
                    if (value != null) return value;
                    next = Link(next.Get(link));
                }
                return null;
            }

            // Follows links to a plain value (primitive, seed and number nodes).
            object Scalar(object value, string name)
            {
                for (int hop = 0; hop < MaxHops; hop++)
                {
                    Node node = Link(value);
                    if (node == null) return value is List<object> ? null : value;
                    value = node.Get(name) ?? node.Get("value") ?? node.Get("seed") ?? node.Get("noise_seed")
                        ?? node.Get("int") ?? node.Get("float") ?? node.Get("string");
                    if (value == null && node.Inputs.Count == 1)
                        foreach (object only in node.Inputs.Values) value = only;
                }
                return null; // a loop, or a chain too long to be real
            }

            static string Format(object value)
            {
                var text = value as string;
                if (text != null) return NullIfBlank(text);
                var number = value as JsonNumber;
                if (number == null) return null;
                double d;
                if (!TryNumber(number.Text, out d)) return null;
                return number.Text.IndexOfAny(new[] { '.', 'e', 'E' }) < 0 ? number.Text : Number(d);
            }

            // ---- model and LoRAs ----

            void ReadModel(Node node)
            {
                var seen = new HashSet<Node>();
                var found = new List<List<KeyValuePair<string, string>>>();
                while (node != null && seen.Count < MaxChain && seen.Add(node))
                {
                    var here = new List<KeyValuePair<string, string>>();
                    AddNodeLoras(node, here);
                    // A LoRA stack hangs off the side of the chain.
                    var stacked = new List<List<KeyValuePair<string, string>>>();
                    Node stack = NextLora(node);
                    while (stack != null && seen.Count < MaxChain && seen.Add(stack))
                    {
                        var loras = new List<KeyValuePair<string, string>>();
                        AddNodeLoras(stack, loras);
                        stacked.Add(loras);
                        stack = NextLora(stack);
                    }
                    found.Add(here);
                    found.AddRange(stacked);

                    info.Model = ModelName(node, "ckpt_name", "unet_name", "gguf_name");
                    if (info.Model != null) break;
                    Node next = NextModel(node);
                    // These names are also on patch nodes, so they count only where the chain ends.
                    if (next == null) info.Model = ModelName(node, "model_name", "model_path", "model");
                    node = next;
                }
                // Found from the sampler backwards; listed in the order they are applied.
                for (int i = found.Count - 1; i >= 0; i--)
                    foreach (var lora in found[i]) info.AddLora(lora.Key, lora.Value);
            }

            Node NextLora(Node node)
            {
                return Link(node.Get("lora_stack")) ?? Link(node.Get("lora")) ?? Link(node.Get("prev_lora"));
            }

            Node NextModel(Node node)
            {
                Node next = Link(node.Get("model")) ?? Link(node.Get("model1")) ?? Link(node.Get("unet"));
                if (next != null) return next;
                foreach (var input in node.Inputs)
                {
                    string key = input.Key;
                    // A linked "model_name" is a file name from another node, not the next node of the chain.
                    bool isName = key.EndsWith("_name", StringComparison.Ordinal)
                        || key.EndsWith("_path", StringComparison.Ordinal);
                    if (isName) continue;
                    if (key.IndexOf("model", StringComparison.OrdinalIgnoreCase) >= 0 && Link(input.Value) != null)
                        return Link(input.Value);
                }
                return null;
            }

            string ModelName(Node node, params string[] names)
            {
                foreach (string name in names)
                {
                    object value = node.Get(name);
                    if (value == null) continue;
                    string file = FileName(Scalar(value, name) as string);
                    if (file != null) return file;
                }
                return null;
            }

            // For samplers that get the model some other way (a pipe): the nearest loader behind them.
            string ModelUpstream(Node sampler)
            {
                var queue = new Queue<Node>();
                var seen = new HashSet<Node> { sampler };
                queue.Enqueue(sampler);
                while (queue.Count > 0 && seen.Count < MaxChain)
                {
                    Node node = queue.Dequeue();
                    string name = ModelName(node, "ckpt_name", "unet_name");
                    if (name != null) return name;
                    foreach (object value in node.Inputs.Values)
                    {
                        Node source = Link(value);
                        if (source != null && seen.Add(source)) queue.Enqueue(source);
                    }
                }
                return null;
            }

            void AddNodeLoras(Node node, List<KeyValuePair<string, string>> loras)
            {
                double count;
                string limit = Format(Scalar(node.Get("lora_count"), "lora_count"));
                if (!TryNumber(limit, out count)) count = double.MaxValue;
                string mode = node.Get("input_mode") as string;
                bool advanced = mode != null && mode.IndexOf("advanced", StringComparison.OrdinalIgnoreCase) >= 0;

                foreach (var input in node.Inputs)
                {
                    if (loras.Count >= MaxLoras) break;
                    string suffix, digits;
                    if (!IsLoraInput(input.Key, out suffix, out digits)) continue;

                    var group = input.Value as Dictionary<string, object>;
                    if (group != null) // power-lora style: { on, lora, strength }
                    {
                        object on, file, strength;
                        group.TryGetValue("on", out on);
                        group.TryGetValue("lora", out file);
                        group.TryGetValue("strength", out strength);
                        if (on is bool && !(bool)on) continue;
                        Add(loras, file as string, strength);
                        continue;
                    }

                    double number;
                    if (input.Key == "lora" && Link(input.Value) != null) continue; // a stack, walked on its own
                    if (digits.Length > 0 && TryNumber(digits, out number) && number > count) continue;
                    if (digits.Length > 0 && node.Get("switch_" + digits) as string == "Off") continue;
                    string name = Scalar(input.Value, input.Key) as string;
                    if (name == null) continue;

                    object weight = (advanced ? node.Get("model_str" + suffix) : null)
                        ?? node.Get("strength_model" + suffix) ?? node.Get("strength" + suffix)
                        ?? node.Get("lora_wt" + suffix) ?? node.Get("model_weight" + suffix);
                    if (weight == null && digits.Length > 0)
                        weight = node.Get("strength_" + digits) ?? node.Get("lora_" + digits + "_strength");
                    if (weight == null && suffix.Length == 0) weight = node.Get("lora_model_strength");
                    Add(loras, name, weight);
                }
            }

            void Add(List<KeyValuePair<string, string>> loras, string file, object weight)
            {
                string name = FileName(file);
                if (name == null) return;
                string strength = Format(Scalar(weight, "strength"));
                double number;
                if (TryNumber(strength, out number))
                {
                    if (number == 0) return;
                    strength = Number(number);
                }
                loras.Add(new KeyValuePair<string, string>(name, strength));
            }

            // lora, lora_name, lora_2, lora_name_2, lora_02, lora_2_name.
            // "suffix" is what follows the word, such as _2.
            static bool IsLoraInput(string key, out string suffix, out string digits)
            {
                suffix = digits = "";
                if (!key.StartsWith("lora", StringComparison.Ordinal)) return false;
                string rest = key.Substring(4);
                if (rest.StartsWith("_name", StringComparison.Ordinal)) rest = rest.Substring(5);
                else if (rest.EndsWith("_name", StringComparison.Ordinal)) rest = rest.Substring(0, rest.Length - 5);
                if (rest.Length == 0) return true;
                string tail = rest[0] == '_' ? rest.Substring(1) : rest;
                if (tail.Length == 0) return false;
                foreach (char c in tail)
                    if (c < '0' || c > '9') return false;
                suffix = rest;
                digits = tail;
                return true;
            }

            // ---- prompt ----

            static readonly string[] EncoderInputs =
            {
                "text", "text_g", "text_l", "clip_l", "clip_g", "t5xxl", "llama", "prompt", "user_prompt",
                "positive_prompt",
            };

            static readonly string[] StringInputs =
            {
                "populated_text", "text", "string", "value", "prompt", "text_a", "text_b", "text_c", "text_d",
                "text1", "text2", "text3", "text_1", "text_2", "text_3", "string1", "string2", "string_1", "string_2",
                "string_a", "string_b", "wildcard_text",
            };

            static void AddPart(List<string> parts, string text)
            {
                text = NullIfBlank(text);
                if (text != null && parts.Count < MaxHops && !parts.Contains(text)) parts.Add(text);
            }

            // Walks the conditioning back to the text encoders.
            void CollectPrompt(object link, HashSet<Node> seen, List<string> parts)
            {
                Node node = Link(link);
                if (node == null || seen.Count >= MaxWalk || !seen.Add(node)) return;
                if (node.Class == "ConditioningZeroOut") return;

                AddPart(parts, node.Get("positive") as string);
                foreach (string name in EncoderInputs)
                    if (node.Inputs.ContainsKey(name)) AddPart(parts, Text(node.Get(name)));

                // A node that passes both on (ControlNet and the like) gives positive first, negative second.
                object negative = node.Get("negative");
                bool second = Slot(link) == 1 && Link(negative) != null;
                CollectPrompt(second ? negative : node.Get("positive"), seen, parts);
                foreach (var input in node.Inputs)
                    if (input.Key.StartsWith("cond", StringComparison.Ordinal)) CollectPrompt(input.Value, seen, parts);
            }

            string Text(object value)
            {
                return Text(value, new HashSet<Node>());
            }

            string Text(object value, HashSet<Node> seen)
            {
                var text = value as string;
                if (text != null) return text;
                Node node = Link(value);
                if (node == null || seen.Count >= MaxWalk || !seen.Add(node)) return null;

                var parts = new List<string>();
                bool populated = !string.IsNullOrEmpty(node.Get("populated_text") as string);
                foreach (string name in StringInputs)
                {
                    if (populated && name == "wildcard_text") continue;
                    object input = node.Get(name);
                    if (input != null) AddPart(parts, Text(input, seen));
                }
                string between = node.Get("delimiter") as string ?? node.Get("separator") as string ?? " ";
                return parts.Count == 0 ? null : string.Join(between, parts.ToArray());
            }
        }

        // ---- JSON ----

        sealed class JsonNumber
        {
            public string Text; // as written, so large seeds stay exact
        }

        sealed class TooDeepException : Exception
        {
        }

        // A small JSON reader of our own: ComfyUI writes NaN and Infinity, and the nesting needs a limit.
        sealed class JsonReader
        {
            const int MaxDepth = 200;

            readonly string s;
            int pos;

            public JsonReader(string text)
            {
                s = text;
            }

            public object ReadDocument()
            {
                object value = ReadValue(0);
                SkipSpace();
                if (pos < s.Length) throw new FormatException();
                return value;
            }

            void SkipSpace()
            {
                while (pos < s.Length && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) pos++;
            }

            char Peek()
            {
                SkipSpace();
                if (pos >= s.Length) throw new FormatException();
                return s[pos];
            }

            object ReadValue(int depth)
            {
                char c = Peek();
                if (c == '{' || c == '[')
                {
                    if (depth >= MaxDepth) throw new TooDeepException();
                    pos++;
                    return c == '{' ? (object)ReadObject(depth + 1) : ReadArray(depth + 1);
                }
                if (c == '"') return ReadString();
                if (Take("true")) return true;
                if (Take("false")) return false;
                if (Take("null")) return null;

                int start = pos;
                if (s[pos] == '-') pos++;
                if (!Take("Infinity") && !Take("NaN"))
                {
                    bool digit = false;
                    for (; pos < s.Length && "0123456789.+-eE".IndexOf(s[pos]) >= 0; pos++)
                        digit |= s[pos] >= '0' && s[pos] <= '9';
                    if (!digit) throw new FormatException();
                }
                return new JsonNumber { Text = s.Substring(start, pos - start) };
            }

            bool Take(string word)
            {
                if (string.CompareOrdinal(s, pos, word, 0, word.Length) != 0) return false;
                pos += word.Length;
                return true;
            }

            Dictionary<string, object> ReadObject(int depth)
            {
                var result = new Dictionary<string, object>(StringComparer.Ordinal);
                if (Peek() == '}') { pos++; return result; }
                while (true)
                {
                    if (Peek() != '"') throw new FormatException();
                    string key = ReadString();
                    if (Peek() != ':') throw new FormatException();
                    pos++;
                    result[key] = ReadValue(depth);
                    char c = Peek();
                    pos++;
                    if (c == '}') return result;
                    if (c != ',') throw new FormatException();
                }
            }

            List<object> ReadArray(int depth)
            {
                var result = new List<object>();
                if (Peek() == ']') { pos++; return result; }
                while (true)
                {
                    result.Add(ReadValue(depth));
                    char c = Peek();
                    pos++;
                    if (c == ']') return result;
                    if (c != ',') throw new FormatException();
                }
            }

            string ReadString()
            {
                pos++; // the opening quote
                var result = new StringBuilder();
                while (true)
                {
                    if (pos >= s.Length) throw new FormatException();
                    char c = s[pos++];
                    if (c == '"') return result.ToString();
                    if (c != '\\') { result.Append(c); continue; }
                    if (pos >= s.Length) throw new FormatException();
                    c = s[pos++];
                    if (c == 'n') result.Append('\n');
                    else if (c == 't') result.Append('\t');
                    else if (c == 'r') result.Append('\r');
                    else if (c == 'b') result.Append('\b');
                    else if (c == 'f') result.Append('\f');
                    else if (c == 'u')
                    {
                        if (pos + 4 > s.Length) throw new FormatException();
                        result.Append((char)int.Parse(s.Substring(pos, 4), NumberStyles.AllowHexSpecifier,
                            CultureInfo.InvariantCulture));
                        pos += 4;
                    }
                    else result.Append(c);
                }
            }
        }
    }
}
