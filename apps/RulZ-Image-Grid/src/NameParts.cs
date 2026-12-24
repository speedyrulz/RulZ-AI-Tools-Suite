using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace RulZImageGrid
{
    /// <summary>A part of the file names that changes between the images: the step, the sample number, the person…</summary>
    public sealed class NamePart
    {
        public readonly string Name;
        /// <summary>The different values as they read, in the order they line up in.</summary>
        public readonly string[] Values;
        /// <summary>For each image its place in <see cref="Values"/>; -1 for an image whose name doesn't fit.</summary>
        public readonly int[] Of;
        readonly string prefix, noun, nouns;
        /// <summary>A number in a name that isn't the trainer's: its label starts with the part's name.</summary>
        internal bool General => prefix == null;

        internal NamePart(string name, string[] values, int[] of, string prefix, string noun, string nouns)
        {
            Name = name;
            Values = values;
            Of = of;
            this.prefix = prefix;
            this.noun = noun;
            this.nouns = nouns;
        }

        internal NamePart Renamed(string name) => // "Cfg 7", but "Number 2: 7": two numbers in a row would read as one
            new NamePart(name, Values, Of, char.ToUpperInvariant(name[0]) + name.Substring(1) + (char.IsDigit(name[name.Length - 1]) ? ": " : " "), noun, nouns);

        /// <summary>The words for a value on a label; nothing where the image doesn't have this part.</summary>
        public string Label(int value) => Values[value].Length == 0 ? "" : prefix + Values[value];

        /// <summary>The same, naming the part as well: for two rows that would otherwise read the same.</summary>
        internal string Named(int value) => Values[value].Length == 0 || prefix?.Length > 0 ? Label(value) : Name + " " + Values[value];

        public string Counted(int n) => $"{n:N0} {(n == 1 ? noun : nouns)}";

        /// <summary>Its values are the steps of a training run, which usually go across.</summary>
        internal bool IsStep => new[] { "step", "steps", "epoch", "iter" }.Contains(Name, StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>Where every image goes for one choice of what goes across and down.</summary>
    public sealed class NameArrangement
    {
        public int Columns, Rows;
        /// <summary>Row by row, the number of the image in each slot, -1 for an empty one; null when the grid would be too big.</summary>
        public int[] Slots;
        public List<string> ColLabels = new List<string>(), RowLabels = new List<string>();
        /// <summary>A part that isn't used and tells apart images that would share a slot; null when there is none.</summary>
        public NamePart Tick;
        /// <summary>Images that go in rows at the end: the same in every part as another one, or with a name that doesn't fit.</summary>
        public int Same, Misfits;
        public int Empty;
        public long SlotCount => (long)Columns * Rows;
        public bool TooWide => Columns > Limits.Columns;
        public bool TooBig => SlotCount > NameParts.MostSlots;
        public bool CanApply => Tick == null && !TooWide && !TooBig;
    }

    /// <summary>
    /// Reads the parts that differ in the names of images, and lines the images up by them. Names that RulzTrainer
    /// writes are read by their meaning; in any other name every number is a part. Knows nothing of files or windows.
    /// </summary>
    public sealed class NameParts
    {
        internal const int MostSlots = GridFile.MaxCells;

        /// <summary>The parts that change, in the order rows are sorted by.</summary>
        public readonly IReadOnlyList<NamePart> Parts;
        readonly int[] order; // the images in natural order of their names, so the result doesn't depend on where they are now
        readonly bool[] fits;

        NameParts(IReadOnlyList<NamePart> parts, int[] order, bool[] fits)
        {
            Parts = parts;
            this.order = order;
            this.fits = fits;
        }

        /// <summary>One part before it is known whether it changes: a key per image (null: the name doesn't fit).</summary>
        sealed class Raw
        {
            public string Name, Prefix = "", Noun = "column", Nouns = "columns";
            public string[] Keys;
            public Func<string, string> Shown = k => k;
            public Comparison<string> Order = TextOrder;
        }

        /// <param name="names">The file names without their extension.</param>
        /// <param name="paths">The files' full paths, for the folder they are in.</param>
        public static NameParts Read(IList<string> names, IList<string> paths)
        {
            int n = names.Count;
            var natural = new NaturalComparer();
            var order = Enumerable.Range(0, n).ToArray();
            Array.Sort(order, (a, b) =>
            {
                int c = natural.Compare(names[a], names[b]);
                if (c == 0) c = StringComparer.OrdinalIgnoreCase.Compare(paths[a], paths[b]);
                return c != 0 ? c : a - b;
            });

            var trainer = names.Select(Trainer).ToArray();
            var fits = new bool[n];
            List<Raw> raw;
            if (trainer.Count(t => t != null) * 2 >= n)
            {
                for (int i = 0; i < n; i++) fits[i] = trainer[i] != null;
                raw = TrainerParts(trainer);
            }
            else raw = GeneralParts(names, order, fits);

            var parts = raw.Select(r => Part(r, order)).Where(p => p.Values.Length > 1).ToList();
            var folder = FolderPart(paths, fits, parts, order);
            if (folder != null) parts.Insert(0, folder);
            return new NameParts(NameThem(parts), order, fits);
        }

        static NamePart Part(Raw raw, int[] order)
        {
            // The first spelling in name order stands for a value that is written in more than one case.
            var first = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (int i in order)
                if (raw.Keys[i] != null && !first.ContainsKey(raw.Keys[i])) first[raw.Keys[i]] = raw.Keys[i];
            var keys = first.Values.ToList();
            keys.Sort(raw.Order);
            var place = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            for (int k = 0; k < keys.Count; k++) place[keys[k]] = k;
            var of = raw.Keys.Select(k => k == null ? -1 : place[k]).ToArray();
            return new NamePart(raw.Name, keys.Select(raw.Shown).ToArray(), of, raw.Prefix, raw.Noun, raw.Nouns);
        }

        /// <summary>
        /// Gives every part a name of its own: numbers without a word before them are "Number 1", "Number 2"… (just "Number"
        /// when there is one), and a second "seed" is "seed 2". A general part's labels start with its name.
        /// </summary>
        static List<NamePart> NameThem(List<NamePart> parts)
        {
            var taken = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "Text", "Folder" };
            int number = 0, nameless = parts.Count(p => p.General && p.Name == null);
            return parts.Select(p =>
            {
                if (!p.General) return p;
                string name = p.Name;
                if (name == null && nameless > 1)
                    do name = "Number " + ++number; while (taken.Contains(name));
                else
                {
                    string word = name = name ?? "Number";
                    for (int k = 2; taken.Contains(name); k++) name = word + " " + k;
                }
                taken.Add(name);
                return p.Renamed(name);
            }).ToList();
        }

        // ───────────────────────── RulzTrainer's names ─────────────────────────

        sealed class TrainerName
        {
            public string Racer = "", Person = "", Kind, Edit = "", Step, Number;
        }

        /// <summary>
        /// The parts of [racer_]stepNNNNNN_N, [racer_]stepNNNNNN_[person_](face|body|check-name)_N and
        /// [racer_]edit_name_stepNNNNNN_N; null for any other name. Read from the end, so a racer's name may hold anything.
        /// </summary>
        static TrainerName Trainer(string name)
        {
            var t = name.Split('_');
            int n = t.Length;
            if (n < 2 || !Digits(t[n - 1])) return null;
            var found = new TrainerName { Number = Trimmed(t[n - 1]) };
            int racer; // how many pieces the racer's name takes
            string before = t[n - 2];
            // A check's name can have underscores in it: it is everything from "check-" after the step (and person) on.
            for (int k = n - 2; k > 0; k--)
            {
                if (!t[k].StartsWith("check-", StringComparison.Ordinal) || !(IsStep(t[k - 1]) || (k > 1 && IsStep(t[k - 2]) && LettersAndDigits(t[k - 1])))) continue;
                before = string.Join("_", t, k, n - 1 - k);
                n = k + 2;
                break;
            }
            if (IsStep(before))
            {
                found.Step = Trimmed(before.Substring(4));
                if (n >= 4 && t[n - 4] == "edit" && LettersAndDigits(t[n - 3], '-'))
                {
                    found.Kind = "edit";
                    found.Edit = t[n - 3];
                    racer = n - 4;
                }
                else
                {
                    found.Kind = "sample";
                    racer = n - 2;
                }
            }
            else
            {
                if (before != "face" && before != "body" && !(before.Length > 6 && before.StartsWith("check-", StringComparison.Ordinal))) return null;
                found.Kind = before;
                if (n >= 3 && IsStep(t[n - 3]))
                {
                    found.Step = Trimmed(t[n - 3].Substring(4));
                    racer = n - 3;
                }
                else if (n >= 4 && IsStep(t[n - 4]) && LettersAndDigits(t[n - 3]))
                {
                    found.Step = Trimmed(t[n - 4].Substring(4));
                    found.Person = t[n - 3];
                    racer = n - 4;
                }
                else return null;
            }
            if (racer > 0)
            {
                found.Racer = string.Join("_", t, 0, racer);
                if (found.Racer.Length == 0) return null;
            }
            return found;
        }

        static bool Digit(char c) => c >= '0' && c <= '9';
        static bool Digits(string s) => s.Length > 0 && s.All(Digit);
        static bool IsStep(string s) => s.Length == 10 && s.StartsWith("step", StringComparison.Ordinal) && Digits(s.Substring(4));
        static bool LettersAndDigits(string s, char also = '0') =>
            s.Length > 0 && s.All(c => Digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == also);

        static List<Raw> TrainerParts(TrainerName[] names)
        {
            Raw Make(string name, string noun, string nouns, Func<TrainerName, string> key) => new Raw
            {
                Name = name,
                Noun = noun,
                Nouns = nouns,
                Keys = names.Select(t => t == null ? null : key(t)).ToArray(),
            };
            var step = Make("Step", "step", "steps", t => t.Step);
            var number = Make("Number", "number", "numbers", t => t.Number);
            step.Prefix = "Step ";
            number.Prefix = "Number ";
            step.Order = number.Order = NumberOrder;
            return new List<Raw>
            {
                Make("Racer", "racer", "racers", t => t.Racer),
                Make("Person", "person", "people", t => t.Person),
                Make("Kind", "kind", "kinds", t => t.Kind),
                Make("Edit name", "edit name", "edit names", t => t.Edit),
                step,
                number,
            };
        }

        // ───────────────────────── any other names ─────────────────────────

        sealed class Split
        {
            public readonly List<string> Text = new List<string>();    // one more than there are numbers
            public readonly List<string> Numbers = new List<string>(); // by value: 007 is 7, and 1.50 is 1.5
            public string Pattern => string.Join("\0", Text);
        }

        /// <summary>
        /// The numbers in a name and the text around them. Digits with a single dot between them are one decimal number. A
        /// minus counts only where it can't be a dash between words: at the start, or after "_", "=" or "(".
        /// </summary>
        static Split Numbers(string name)
        {
            var s = new Split();
            int text = 0;
            for (int i = 0; i < name.Length;)
            {
                if (!Digit(name[i])) { i++; continue; }
                // The whole run of digits and dots between digits: 1.5 is one number, 1.2.3 is three.
                var dots = new List<int>();
                int end = i;
                while (end < name.Length && (Digit(name[end]) || (name[end] == '.' && end + 1 < name.Length && Digit(name[end + 1]))))
                {
                    if (name[end] == '.') dots.Add(end);
                    end++;
                }
                bool minus = dots.Count < 2 && i > text && name[i - 1] == '-' && (i == 1 || (i - 1 > text && "_=(".IndexOf(name[i - 2]) >= 0));
                s.Text.Add(name.Substring(text, i - text - (minus ? 1 : 0)));
                if (dots.Count == 1)
                {
                    string whole = Trimmed(name.Substring(i, dots[0] - i)), rest = name.Substring(dots[0] + 1, end - dots[0] - 1).TrimEnd('0');
                    s.Numbers.Add(rest.Length == 0 ? whole : whole + "." + rest);
                }
                else
                {
                    int from = i;
                    foreach (int dot in dots)
                    {
                        s.Numbers.Add(Trimmed(name.Substring(from, dot - from)));
                        s.Text.Add(".");
                        from = dot + 1;
                    }
                    s.Numbers.Add(Trimmed(name.Substring(from, end - from)));
                }
                if (minus && s.Numbers[s.Numbers.Count - 1] != "0") s.Numbers[s.Numbers.Count - 1] = "-" + s.Numbers[s.Numbers.Count - 1];
                text = i = end;
            }
            s.Text.Add(name.Substring(text));
            return s;
        }

        static List<Raw> GeneralParts(IList<string> names, int[] order, bool[] fits)
        {
            var split = names.Select(Numbers).ToArray();
            var patterns = split.Select(s => s.Pattern).ToArray();
            var groups = order.GroupBy(i => patterns[i], StringComparer.OrdinalIgnoreCase)
                .Select(g => (pattern: g.Key, images: g.ToList(), numbers: split[g.First()].Numbers.Count))
                .Where(g => g.numbers > 0).ToList();
            var parts = new List<Raw>();
            if (groups.Count == 0) return parts;

            // The names with as many numbers as most have fit; where their text differs, that is a part too.
            int most = groups.GroupBy(g => g.numbers).OrderByDescending(g => g.Sum(x => x.images.Count)).ThenByDescending(g => g.Key).First().Key;
            groups = groups.Where(g => g.numbers == most).ToList();
            var main = groups.OrderByDescending(g => g.images.Count)
                .ThenBy(g => g.pattern, StringComparer.OrdinalIgnoreCase).First();
            for (int i = 0; i < names.Count; i++)
                fits[i] = split[i].Numbers.Count == most;

            var first = split[main.images[0]];
            var differs = new bool[first.Text.Count];
            // The word before a number names it when all of them have the same one there.
            var words = first.Text.Take(most).Select(Word).ToArray();
            for (int k = 0; k < most; k++)
                if (words[k] != null && groups.Any(g => !string.Equals(Word(split[g.images[0]].Text[k]), words[k], StringComparison.OrdinalIgnoreCase))) words[k] = null;
            if (groups.Count > 1)
            {
                for (int k = 0; k < differs.Length; k++)
                    differs[k] = groups.Any(g => !string.Equals(split[g.images[0]].Text[k], first.Text[k], StringComparison.OrdinalIgnoreCase));
                parts.Add(TextPart(split, fits, groups.Select(g => (g.pattern, g.images[0])).ToList(), differs, words));
            }
            for (int k = 0; k < most; k++)
            {
                int at = k;
                string word = words[k];
                bool step = word != null && new[] { "step", "steps", "epoch", "iter" }.Contains(word, StringComparer.OrdinalIgnoreCase);
                parts.Add(new Raw
                {
                    Name = word,
                    Prefix = null,
                    Noun = step ? word.ToLowerInvariant().TrimEnd('s') : "column",
                    Nouns = step ? word.ToLowerInvariant().TrimEnd('s') + "s" : "columns",
                    Keys = Enumerable.Range(0, names.Count).Select(i => fits[i] ? split[i].Numbers[at] : null).ToArray(),
                    Order = NumberOrder,
                });
            }
            return parts;
        }

        /// <summary>The text that tells the patterns apart: "cat" and "dog" for cat_1 and dog_1, and for cat_step1 and dog_step1.</summary>
        /// <param name="words">The words that name the numbers after them.</param>
        static Raw TextPart(Split[] split, bool[] fits, List<(string pattern, int image)> patterns, bool[] differs, string[] words)
        {
            string Short(string t, int k)
            {
                t = t.Trim(Separators);
                return k < words.Length && words[k] != null ? t.Substring(0, t.Length - words[k].Length).TrimEnd(Separators) : t;
            }
            string Differing(Split s, bool trim) => string.Join(" ", s.Text.Select((t, k) => !differs[k] ? "" : trim ? Short(t, k) : t).Where(t => t.Length > 0));
            var shown = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var alike = patterns.GroupBy(p => Differing(split[p.image], true), StringComparer.OrdinalIgnoreCase)
                .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);
            foreach (var p in patterns)
            {
                // Without the separators around it, unless two would then read the same.
                string text = Differing(split[p.image], true);
                shown[p.pattern] = alike[text] == 1 ? text : Differing(split[p.image], false);
            }
            return new Raw
            {
                Name = "Text",
                Noun = "text",
                Nouns = "texts",
                Keys = split.Select((s, i) => fits[i] ? s.Pattern : null).ToArray(),
                Shown = k => shown[k],
                Order = (a, b) => { int c = TextOrder(shown[a], shown[b]); return c != 0 ? c : TextOrder(a, b); },
            };
        }

        static readonly char[] Separators = { ' ', '_', '-', '.', '=', ':', '#', '(', ')', '[', ']', '+', ',' };

        /// <summary>The word right before a number ("cfg7", "seed_123"); null when there is none.</summary>
        static string Word(string before)
        {
            string t = before.TrimEnd(Separators);
            int start = t.Length;
            while (start > 0 && char.IsLetter(t[start - 1])) start--;
            return t.Length - start > 1 ? t.Substring(start) : null;
        }

        // ───────────────────────── folders, numbers and order ─────────────────────────

        /// <summary>The folder as a part, when images that are the same in every other part are in different folders.</summary>
        static NamePart FolderPart(IList<string> paths, bool[] fits, List<NamePart> others, int[] order)
        {
            var folders = paths.Select(p => p.Substring(0, Math.Max(0, p.LastIndexOfAny(new[] { '\\', '/' })))).ToArray();
            var seen = new Dictionary<string, string>();
            bool needed = false;
            foreach (int i in order)
            {
                if (!fits[i]) continue;
                string id = string.Join(",", others.Select(p => p.Of[i]));
                if (!seen.TryGetValue(id, out string folder)) seen[id] = folders[i];
                else if (!string.Equals(folder, folders[i], StringComparison.OrdinalIgnoreCase)) { needed = true; break; }
            }
            if (!needed) return null;

            // Folders of the same name in different places get the folder they are in added, as far as it takes.
            var distinct = folders.Where((f, i) => fits[i]).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
            var steps = distinct.ToDictionary(f => f, f => f.Split(new[] { '\\', '/' }, StringSplitOptions.RemoveEmptyEntries), StringComparer.OrdinalIgnoreCase);
            var depth = distinct.ToDictionary(f => f, f => 1, StringComparer.OrdinalIgnoreCase);
            string Name(string f) => steps[f].Length == 0 ? f : string.Join("\\", steps[f].Skip(Math.Max(0, steps[f].Length - depth[f])));
            while (true)
            {
                var deeper = distinct.GroupBy(Name, StringComparer.OrdinalIgnoreCase).Where(g => g.Count() > 1)
                    .SelectMany(g => g).Where(f => depth[f] < steps[f].Length).ToList();
                if (deeper.Count == 0) break;
                foreach (var f in deeper) depth[f]++;
            }
            return Part(new Raw
            {
                Name = "Folder",
                Noun = "folder",
                Nouns = "folders",
                Keys = folders.Select((f, i) => fits[i] ? f : null).ToArray(),
                Shown = Name,
                Order = (a, b) => { int c = TextOrder(Name(a), Name(b)); return c != 0 ? c : TextOrder(a, b); },
            }, order);
        }

        /// <summary>A number of any length, without the zeros in front.</summary>
        static string Trimmed(string digits)
        {
            string t = digits.TrimStart('0');
            return t.Length == 0 ? "0" : t;
        }

        /// <summary>By value, for numbers without extra zeros: the longer whole part is the bigger one.</summary>
        static int NumberOrder(string a, string b)
        {
            bool minusA = a[0] == '-', minusB = b[0] == '-';
            if (minusA != minusB) return minusA ? -1 : 1;
            if (minusA) return NumberOrder(b.Substring(1), a.Substring(1));
            int dotA = a.IndexOf('.'), dotB = b.IndexOf('.');
            int wholeA = dotA < 0 ? a.Length : dotA, wholeB = dotB < 0 ? b.Length : dotB;
            if (wholeA != wholeB) return wholeA - wholeB;
            int c = string.CompareOrdinal(a, 0, b, 0, wholeA);
            return c != 0 ? c : string.CompareOrdinal(a.Substring(wholeA), b.Substring(wholeB));
        }

        static readonly NaturalComparer Natural = new NaturalComparer();

        static int TextOrder(string a, string b)
        {
            int c = Natural.Compare(a, b);
            return c != 0 ? c : StringComparer.OrdinalIgnoreCase.Compare(a, b);
        }

        // ───────────────────────── arranging ─────────────────────────

        /// <summary>What goes across at first: the steps if they change, else the last part that isn't too wide; -1 when all are.</summary>
        public int StartAcross
        {
            get
            {
                for (int p = 0; p < Parts.Count; p++)
                    if (Parts[p].IsStep && Parts[p].Values.Length <= Limits.Columns) return p;
                for (int p = Parts.Count - 1; p >= 0; p--)
                    if (Parts[p].Values.Length <= Limits.Columns) return p;
                return -1;
            }
        }

        /// <param name="across">The part in the columns, or -1 for one column.</param>
        /// <param name="down">The parts that make the rows, outermost first.</param>
        public NameArrangement Arrange(int across, IList<int> down)
        {
            var result = new NameArrangement { Columns = across < 0 ? 1 : Parts[across].Values.Length };
            var rows = new Dictionary<string, int>(); // each combination of values that there is
            var values = new List<int[]>();
            var rowOf = new int[fits.Length];
            var fitting = order.Where(i => fits[i]).ToList();
            var key = new StringBuilder();
            foreach (int i in fitting)
            {
                key.Clear();
                foreach (int p in down) key.Append(Parts[p].Of[i]).Append(',');
                string id = key.ToString();
                if (!rows.TryGetValue(id, out int row))
                {
                    rows[id] = row = values.Count;
                    values.Add(down.Select(p => Parts[p].Of[i]).ToArray());
                }
                rowOf[i] = row;
            }
            var sorted = Enumerable.Range(0, values.Count).ToArray();
            Array.Sort(sorted, (a, b) =>
            {
                for (int k = 0; k < down.Count; k++)
                    if (values[a][k] != values[b][k]) return values[a][k] - values[b][k];
                return 0;
            });
            var place = new int[values.Count];
            for (int r = 0; r < sorted.Length; r++) place[sorted[r]] = r;

            // The first image of a slot stays; any other goes at the end, and may show that a part has to be ticked.
            var unused = Enumerable.Range(0, Parts.Count).Where(p => p != across && !down.Contains(p)).ToList();
            var apart = new HashSet<int>();
            var slots = new Dictionary<long, int>();
            var left = new List<int>();
            foreach (int i in fitting)
            {
                long slot = (long)place[rowOf[i]] * result.Columns + (across < 0 ? 0 : Parts[across].Of[i]);
                if (!slots.TryGetValue(slot, out int there)) slots[slot] = i;
                else
                {
                    left.Add(i);
                    foreach (int p in unused)
                        if (Parts[p].Of[i] != Parts[p].Of[there]) apart.Add(p);
                }
            }
            if (apart.Count > 0) result.Tick = Parts[apart.Min()];
            result.Same = left.Count;
            result.Misfits = fits.Length - fitting.Count;
            left.AddRange(order.Where(i => !fits[i]));

            result.Rows = values.Count + (left.Count + result.Columns - 1) / result.Columns;
            result.Empty = (int)Math.Min(int.MaxValue, result.SlotCount - fits.Length);
            if (!result.TooBig)
            {
                result.Slots = Enumerable.Repeat(-1, (int)result.SlotCount).ToArray();
                foreach (var s in slots) result.Slots[s.Key] = s.Value;
                for (int k = 0; k < left.Count; k++) result.Slots[values.Count * result.Columns + k] = left[k];
            }

            if (across >= 0) result.ColLabels = Enumerable.Range(0, result.Columns).Select(Parts[across].Label).ToList();
            result.RowLabels = RowLabels(down, sorted.Select(r => values[r]).ToList());
            return result;
        }

        List<string> RowLabels(IList<int> down, List<int[]> rows)
        {
            string Join(int[] row, bool named) => string.Join(", ", down.Select((p, k) => named ? Parts[p].Named(row[k]) : Parts[p].Label(row[k])).Where(t => t.Length > 0));
            var labels = rows.Select(r => Join(r, false)).ToList();
            // A part that only some names have can make two rows read the same: those name their parts.
            var twice = new HashSet<string>(labels.GroupBy(l => l).Where(g => g.Count() > 1).Select(g => g.Key));
            for (int r = 0; r < rows.Count; r++)
                if (twice.Contains(labels[r])) labels[r] = Join(rows[r], true);
            if (labels.All(l => l.Length == 0)) labels.Clear();
            return labels;
        }
    }
}
