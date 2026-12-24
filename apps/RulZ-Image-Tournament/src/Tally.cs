using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace RulZ.ImageTournament
{
    // What a match remembers of how an image was made: the model, the sampler and the names of the LoRAs. Never changed, and
    // equal ones are one object, so thousands of matches cost little and the results file can list each only once.
    public sealed class ShortSettings
    {
        const int MaxName = 260;

        // The file was read and has no settings. Not the same as null, which means that this isn't known.
        public static readonly ShortSettings None = new ShortSettings(null, null, new string[0]);

        static readonly Dictionary<string, ShortSettings> Known = new Dictionary<string, ShortSettings>(StringComparer.Ordinal);

        public readonly string Model, Sampler; // null when the settings don't say
        public readonly IList<string> Loras;   // each name once, sorted

        ShortSettings(string model, string sampler, string[] loras)
        {
            Model = model;
            Sampler = sampler;
            Loras = Array.AsReadOnly(loras);
        }

        public static ShortSettings Of(string model, string sampler, IEnumerable<string> loras)
        {
            model = Clean(model);
            sampler = Clean(sampler);
            string[] names = loras.Select(Clean).Where(l => l != null).Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(l => l, StringComparer.OrdinalIgnoreCase).ToArray();
            string key = model + "\n" + sampler + "\n" + string.Join("\n", names);
            lock (Known) // the UI thread makes them, and the worker that reads a results file
            {
                ShortSettings s;
                if (!Known.TryGetValue(key, out s)) Known.Add(key, s = new ShortSettings(model, sampler, names));
                return s;
            }
        }

        // Of an image that was decoded. Settings that couldn't be read are not known.
        internal static ShortSettings Of(GenerationInfo info)
        {
            return info == null ? None : info.Problem != null ? null : Of(info.Model, info.Sampler, info.LoraNames);
        }

        // One line of a sensible length, whatever a file claims to be a name.
        static string Clean(string name)
        {
            if (name == null) return null;
            if (name.Length > MaxName) name = name.Substring(0, MaxName);
            if (name.Any(char.IsControl)) name = new string(name.Select(c => char.IsControl(c) ? ' ' : c).ToArray());
            name = name.Trim();
            return name.Length == 0 ? null : name;
        }
    }

    enum TallyBy { Folder, Lora, Model, Sampler }

    sealed class TallyGroup
    {
        public const int Enough = 10; // with fewer matches a win rate says next to nothing

        public string Name;     // as shown; two folders with the same name get as much of their path as tells them apart
        public string FullName; // of a folder, its whole path
        public int Wins, Matches;

        public bool TooFew { get { return Matches < Enough; } }
        public double Rate { get { return (double)Wins / Matches; } }
        public string Percent { get { return Math.Round(100.0 * Wins / Matches, MidpointRounding.AwayFromZero).ToString(CultureInfo.InvariantCulture) + "%"; } }
        public string Note { get { return TooFew ? "Too few to tell" : ""; } }
    }

    // Wins per folder, LoRA, model or sampler, from the decided matches. A match counts only for what one of its two images has
    // and the other doesn't: between two images of the same group it says nothing about the group.
    sealed class Tally
    {
        public const string NoLora = "No LoRA"; // an image with settings that name no LoRA, against one that has some

        public readonly TallyBy By;
        public readonly List<TallyGroup> Groups = new List<TallyGroup>(); // best rate first, those with too few matches last
        public int Decided;     // all decided matches, which are the next four together
        public int Counted;
        public int Same;        // both images are of the same group
        public int NotInFile;   // an image's file doesn't say it
        public int NotRecorded; // an image's settings aren't known: a match of an older version, or found again after a crash

        Tally(TallyBy by) { By = by; }

        public static string Label(TallyBy by) { return by == TallyBy.Lora ? "LoRA" : by.ToString(); }

        public static Tally Of(IList<MatchResult> results, TallyBy by)
        {
            var t = new Tally(by);
            var groups = new Dictionary<string, TallyGroup>(StringComparer.OrdinalIgnoreCase); // Windows file names
            var images = new ImageIdentity();
            for (int i = 0; i < results.Count; i++)
            {
                MatchResult r = results[i];
                if (!r.Decided) continue;
                images.Seen(r.Left, i);
                images.Seen(r.Right, i);
                t.Decided++;
                IList<string> left, right;
                if (by == TallyBy.Folder)
                {
                    left = new[] { FolderOf(images.FirstPath(r.Left)) };
                    right = new[] { FolderOf(images.FirstPath(r.Right)) };
                }
                else
                {
                    left = GroupsOf(r.LeftMade, by);
                    right = GroupsOf(r.RightMade, by);
                }
                images.Lost(r);

                if (by != TallyBy.Folder && (r.LeftMade == null || r.RightMade == null)) t.NotRecorded++;
                else if (left == null || right == null) t.NotInFile++;
                else
                {
                    var onlyLeft = left.Except(right, StringComparer.OrdinalIgnoreCase).ToList();
                    var onlyRight = right.Except(left, StringComparer.OrdinalIgnoreCase).ToList();
                    if (onlyLeft.Count + onlyRight.Count == 0) { t.Same++; continue; }
                    t.Counted++;
                    Add(groups, onlyLeft, r.Outcome == MatchOutcome.Left);
                    Add(groups, onlyRight, r.Outcome == MatchOutcome.Right);
                }
            }
            if (by == TallyBy.Folder) NameFolders(groups);
            t.Groups.AddRange(groups.Values.OrderBy(g => g.TooFew).ThenByDescending(g => g.Rate).ThenByDescending(g => g.Matches)
                .ThenBy(g => g.Name, StringComparer.CurrentCultureIgnoreCase));
            return t;
        }

        // Null when the settings don't tell. "" stands for no LoRA, so a LoRA that is called "No LoRA" is another group.
        static IList<string> GroupsOf(ShortSettings made, TallyBy by)
        {
            if (made == null || made == ShortSettings.None) return null;
            if (by == TallyBy.Lora) return made.Loras.Count > 0 ? made.Loras : new[] { "" };
            string one = by == TallyBy.Model ? made.Model : made.Sampler;
            return one == null ? null : new[] { one };
        }

        static void Add(Dictionary<string, TallyGroup> groups, List<string> keys, bool won)
        {
            foreach (string key in keys)
            {
                TallyGroup g;
                if (!groups.TryGetValue(key, out g)) groups.Add(key, g = new TallyGroup { Name = key.Length == 0 ? NoLora : key, FullName = key.Length == 0 ? NoLora : key });
                g.Matches++;
                if (won) g.Wins++;
            }
        }

        // Path.GetDirectoryName would throw for a path that isn't one here.
        static string FolderOf(string path)
        {
            int slash = path.LastIndexOfAny(Slashes);
            string folder = slash < 0 ? "" : path.Substring(0, slash);
            return folder.Length < 3 ? path.Substring(0, slash + 1) : folder; // "C:\" keeps its slash
        }

        static readonly char[] Slashes = { '\\', '/' };

        // The last name of each folder; those that share one get the folder above too, and so on.
        static void NameFolders(Dictionary<string, TallyGroup> groups)
        {
            var open = groups.Values.ToList();
            for (int parts = 1; open.Count > 0; parts++)
            {
                foreach (TallyGroup g in open) g.Name = LastParts(g.FullName, parts);
                open = open.GroupBy(g => g.Name, StringComparer.OrdinalIgnoreCase).Where(same => same.Count() > 1)
                    .SelectMany(same => same).Where(g => g.Name != g.FullName).ToList();
            }
        }

        static string LastParts(string path, int parts)
        {
            int at = path.TrimEnd(Slashes).Length;
            for (; parts > 0 && at > 0; parts--) at = path.LastIndexOfAny(Slashes, at - 1);
            // Nothing but slashes before it: a network name, or the whole path.
            return at <= 0 || path.Substring(0, at).Trim(Slashes).Length == 0 ? path : path.Substring(at + 1);
        }

        // Which matches aren't counted, and why; null when all are.
        public string LeftOut
        {
            get
            {
                string label = Label(By).ToLowerInvariant();
                string same = By == TallyBy.Folder ? "between images from the same folder" : By == TallyBy.Lora ? "between images with the same LoRAs" : "between images with the same " + label;
                var why = new List<KeyValuePair<int, string>>
                {
                    new KeyValuePair<int, string>(Same, same),
                    new KeyValuePair<int, string>(NotInFile, By == TallyBy.Lora ? "because a file has no settings" : "because a file doesn't tell its " + label),
                    new KeyValuePair<int, string>(NotRecorded, "because the settings weren't recorded"),
                }.Where(w => w.Key > 0).ToList();
                if (why.Count == 0) return null;
                bool one = Decided - Counted == 1;
                string matches = one ? "1 match" : Number(Decided - Counted) + " matches", not = one ? " isn't counted" : " aren't counted";
                if (Decided - Counted == Same) return matches + " " + same + not + ".";
                return matches + not + (why.Count == 1 ? " " + why[0].Value : ": " + string.Join(", ", why.Select(w => Number(w.Key) + " " + w.Value))) + ".";
            }
        }

        static string Number(int n) { return n.ToString(CultureInfo.CurrentCulture); }

        public string ToCsv()
        {
            bool folder = By == TallyBy.Folder;
            var b = new StringBuilder(CsvText.Row(folder ? new[] { "Folder", "Path", "Wins", "Matches", "Win rate", "Note" } : new[] { Label(By), "Wins", "Matches", "Win rate", "Note" }));
            foreach (TallyGroup g in Groups)
            {
                var cells = new List<string> { g.Name, g.Wins.ToString(CultureInfo.InvariantCulture), g.Matches.ToString(CultureInfo.InvariantCulture), g.Percent, g.Note };
                if (folder) cells.Insert(1, g.FullName);
                b.Append(CsvText.Row(cells));
            }
            return b.ToString();
        }
    }
}
