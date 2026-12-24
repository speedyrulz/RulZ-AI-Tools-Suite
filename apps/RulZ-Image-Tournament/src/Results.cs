using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;

namespace RulZ.ImageTournament
{
    public enum MatchOutcome { Left, Right, Both }

    // What became of a losing image's file. Unknown: a pick found again after a crash (see PickJournal), which only tells that
    // the file is gone.
    public enum LoserFate { Unknown, Kept, Moved, Recycled, Deleted, Missing }

    // One match as it was played. Never changed once made: undo steps and saves share them.
    public sealed class MatchResult
    {
        public int Round;
        public string Left, Right;
        public MatchOutcome Outcome;
        public LoserFate Fate;
        public string MovedTo; // with LoserFate.Moved

        public bool Decided { get { return Outcome != MatchOutcome.Both; } }
        public string Winner { get { return Outcome == MatchOutcome.Left ? Left : Outcome == MatchOutcome.Right ? Right : null; } }
        public string Loser { get { return Outcome == MatchOutcome.Left ? Right : Outcome == MatchOutcome.Right ? Left : null; } }
    }

    // results-<number>.txt beside tournament.txt, which names the number: the matches played so far. A file of its own,
    // because older versions would read an unknown section of tournament.txt as image paths. The old file goes only after a
    // tournament.txt that names the new one is in place, so a crash in between never leaves the saved tournament without it.
    static class ResultsFile
    {
        const string Header = "RulZImageTournamentResults/1";
        const string Prefix = "results-";

        public static string PathFor(string folder, int number)
        {
            return Path.Combine(folder, Prefix + number.ToString(CultureInfo.InvariantCulture) + ".txt");
        }

        // The numbers of the results files there are.
        static List<int> Numbers(string folder)
        {
            var numbers = new List<int>();
            foreach (var file in Directory.EnumerateFiles(folder, Prefix + "*.txt"))
            {
                int n;
                string name = Path.GetFileNameWithoutExtension(file);
                if (int.TryParse(name.Substring(Prefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out n) && n > 0
                    && string.Equals(PathFor(folder, n), file, StringComparison.OrdinalIgnoreCase)) numbers.Add(n);
            }
            return numbers;
        }

        // A number no file has: tournament.txt may still name any of those.
        public static int FreeNumber(string folder)
        {
            var used = new HashSet<int>(Numbers(folder));
            int n = used.Count == 0 ? 1 : used.Max();
            while (used.Contains(n)) n = n == int.MaxValue ? 1 : n + 1;
            return n;
        }

        // On disk when it returns. Throws IOException or UnauthorizedAccessException.
        public static void Write(string folder, int number, int tournament, IList<MatchResult> results)
        {
            var lines = new List<string>(results.Count + 1);
            lines.Add(Header + "\t" + tournament.ToString(CultureInfo.InvariantCulture));
            foreach (var r in results) lines.Add(Format(r));
            JournalFile.Rewrite(PathFor(folder, number), lines);
        }

        // Every results file but this one (0: every one). Never throws: one that is left goes with the next save.
        public static void DeleteOthers(string folder, int number)
        {
            try
            {
                foreach (int n in Numbers(folder))
                    if (n != number) File.Delete(PathFor(folder, n));
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        // The first matches of the file, up to the one that makes `decided` of them decided: a file newer than its
        // tournament.txt can have more. Empty if there is no such file, it belongs to another tournament or a line is damaged.
        public static List<MatchResult> Read(string folder, int number, int tournament, int decided)
        {
            var none = new List<MatchResult>();
            if (number <= 0) return none;
            List<string> lines = Lines(PathFor(folder, number));
            if (lines == null || lines.Count == 0 || lines[0] != Header + "\t" + tournament.ToString(CultureInfo.InvariantCulture)) return none;
            var results = new List<MatchResult>();
            int count = 0;
            for (int i = 1; i < lines.Count; i++)
            {
                if (!lines[i].StartsWith("m\t", StringComparison.Ordinal)) continue; // of a newer version
                MatchResult r = Parse(lines[i]);
                if (r == null) return none;
                if (r.Decided && ++count > decided) break;
                results.Add(r);
            }
            return results;
        }

        // The file's lines, or null. A backup or virus scanner can hold it for a moment, and the next save would delete a file
        // that wasn't read, so that is waited for: at most two seconds.
        static List<string> Lines(string path)
        {
            for (int i = 0; ; i++)
            {
                List<string> lines = JournalFile.ReadLines(path);
                if (lines != null || i == 20 || !File.Exists(path)) return lines;
                Thread.Sleep(100);
            }
        }

        static string Format(MatchResult r)
        {
            return string.Join("\t", new[]
            {
                "m", r.Round.ToString(CultureInfo.InvariantCulture), ((int)r.Outcome).ToString(CultureInfo.InvariantCulture),
                ((int)r.Fate).ToString(CultureInfo.InvariantCulture), Field(r.Left), Field(r.Right), Field(r.MovedTo), ".",
            });
        }

        // Windows paths have no tabs or line breaks; one from elsewhere mustn't break the file.
        static string Field(string path)
        {
            return path == null ? "" : PathText.Escape(path).Replace('\t', ' ').Replace('\r', ' ').Replace('\n', ' ');
        }

        static MatchResult Parse(string line)
        {
            string[] f = line.Split('\t');
            int round, outcome, fate;
            if (f.Length != 8 || f[7] != "." || f[4].Length == 0 || f[5].Length == 0
                || !int.TryParse(f[1], NumberStyles.None, CultureInfo.InvariantCulture, out round)
                || !int.TryParse(f[2], NumberStyles.None, CultureInfo.InvariantCulture, out outcome) || outcome > (int)MatchOutcome.Both
                || !int.TryParse(f[3], NumberStyles.None, CultureInfo.InvariantCulture, out fate) || fate > (int)LoserFate.Missing)
                return null;
            return new MatchResult
            {
                Round = round, Outcome = (MatchOutcome)outcome, Fate = (LoserFate)fate,
                Left = PathText.Unescape(f[4]), Right = PathText.Unescape(f[5]), MovedTo = f[6].Length == 0 ? null : PathText.Unescape(f[6]),
            };
        }
    }

    sealed class StandingEntry
    {
        public string Path;     // as it was in the tournament
        public string File;     // where the file is now, or null when it is gone or that isn't known
        public LoserFate Fate;  // Kept for the champion
        public int Place;       // 1, 2, then 3 for everyone tied in the next group, and so on

        public string Name { get { return System.IO.Path.GetFileName(Path); } }

        // Why there is no file, in words; null when there is one.
        public string Problem
        {
            get
            {
                if (File != null) return null;
                switch (Fate)
                {
                    case LoserFate.Recycled: return "In the Recycle Bin";
                    case LoserFate.Deleted: return "Deleted";
                    case LoserFate.Missing: return "Its file was already gone";
                    case LoserFate.Moved: return "Another image took its place in the Losers folder";
                    default: return "Its place isn't known (the app was closed in the middle of this pick)";
                }
            }
        }
    }

    sealed class StandingGroup
    {
        public string Title; // "Champion", "Runner-up" or "Last 4"
        public int Top;      // how many images are in this group and the ones above it
        public readonly List<StandingEntry> Entries = new List<StandingEntry>();
    }

    // How far every image got. A knockout doesn't rank images that went out in the same round: they are tied.
    sealed class Standings
    {
        public readonly List<StandingGroup> Groups = new List<StandingGroup>();
        public bool Incomplete; // some matches weren't recorded
        public int Culled;      // images taken out before the first pick: they have no place

        public IEnumerable<StandingEntry> Entries { get { return Groups.SelectMany(g => g.Entries); } }

        public static Standings Of(Tournament t)
        {
            var s = new Standings { Incomplete = t.Results.Count(r => r.Decided) < t.MatchesPlayed, Culled = t.Culled };
            if (t.Champion == null) return s;
            // An image added again from the Losers folder is the same image under another path.
            var original = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            Func<string, string> same = path => { string o; return original.TryGetValue(path, out o) ? o : path; };
            var last = new Dictionary<string, KeyValuePair<int, MatchResult>>(StringComparer.OrdinalIgnoreCase); // each image's last loss
            // Where a loser was moved away from: a new image can be saved under its old name and be added too. It is another one
            // when the loser is still where it was moved to; otherwise the loser was put back.
            var movedFrom = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var replaced = new HashSet<string>(StringComparer.OrdinalIgnoreCase); // losers whose file isn't theirs any more
            Action<string, int> seen = (path, i) =>
            {
                string to;
                if (!movedFrom.TryGetValue(path, out to)) return;
                movedFrom.Remove(path);
                if (System.IO.File.Exists(to)) original[path] = path + "|" + i.ToString(CultureInfo.InvariantCulture);
            };
            for (int i = 0; i < t.Results.Count; i++)
            {
                MatchResult r = t.Results[i];
                if (!r.Decided) continue;
                seen(r.Left, i);
                seen(r.Right, i);
                string id = same(r.Loser);
                last[id] = new KeyValuePair<int, MatchResult>(i, r);
                replaced.Remove(id);
                if (r.MovedTo == null) continue;
                // Names in the Losers folder are free ones: an image moved there before under this name is gone.
                string before;
                if (original.TryGetValue(r.MovedTo, out before) && !string.Equals(before, id, StringComparison.OrdinalIgnoreCase)) replaced.Add(before);
                original[r.MovedTo] = id;
                if (!string.Equals(r.MovedTo, r.Loser, StringComparison.OrdinalIgnoreCase)) movedFrom[r.Loser] = r.MovedTo;
            }
            seen(t.Champion, t.Results.Count);
            last.Remove(same(t.Champion));

            s.Add("Champion", new[] { new StandingEntry { Path = t.Champion, File = t.Champion, Fate = LoserFate.Kept } });
            var losers = last.OrderByDescending(l => l.Value.Key).ToList();
            Func<KeyValuePair<string, KeyValuePair<int, MatchResult>>, StandingEntry> entry = l => Entry(l.Value.Value, replaced.Contains(l.Key));
            MatchResult final = t.Results.LastOrDefault(r => r.Decided);
            if (losers.Count > 0 && final == losers[0].Value.Value && string.Equals(final.Winner, t.Champion, StringComparison.OrdinalIgnoreCase))
            {
                s.Add("Runner-up", new[] { entry(losers[0]) });
                losers.RemoveAt(0);
            }
            foreach (var round in losers.GroupBy(l => l.Value.Value.Round).OrderByDescending(g => g.Key))
                s.Add(null, round.Select(entry).OrderBy(e => e.Name, StringComparer.CurrentCultureIgnoreCase));
            return s;
        }

        static StandingEntry Entry(MatchResult r, bool replaced)
        {
            return new StandingEntry { Path = r.Loser, Fate = r.Fate, File = replaced ? null : r.Fate == LoserFate.Moved ? r.MovedTo : r.Fate == LoserFate.Kept ? r.Loser : null };
        }

        void Add(string title, IEnumerable<StandingEntry> entries)
        {
            var g = new StandingGroup();
            int above = Groups.Count == 0 ? 0 : Groups[Groups.Count - 1].Top;
            foreach (var e in entries) { e.Place = above + 1; g.Entries.Add(e); }
            g.Top = above + g.Entries.Count;
            g.Title = title ?? "Last " + g.Top.ToString(CultureInfo.CurrentCulture);
            Groups.Add(g);
        }

        // "01 champion - name.png": sorted by name, the copies are in the order of the standings.
        public string CopyName(StandingGroup group, StandingEntry entry)
        {
            int digits = Math.Max(2, Groups[Groups.Count - 1].Top.ToString(CultureInfo.InvariantCulture).Length);
            return entry.Place.ToString(CultureInfo.InvariantCulture).PadLeft(digits, '0') + " " + group.Title.ToLowerInvariant() + " - " + entry.Name;
        }

        // Copies one image under a name that is free; an existing file is never overwritten. Returns where it is.
        public static string Copy(string from, string folder, string name)
        {
            string stem = System.IO.Path.GetFileNameWithoutExtension(name), ext = System.IO.Path.GetExtension(name);
            for (int i = 1; ; i++)
            {
                string to = System.IO.Path.Combine(folder, i == 1 ? name : stem + " (" + i.ToString(CultureInfo.InvariantCulture) + ")" + ext);
                if (System.IO.File.Exists(to) || Directory.Exists(to)) continue;
                System.IO.File.Copy(from, to, false);
                return to;
            }
        }

        public string ToCsv()
        {
            var b = new StringBuilder("Place,Group,File name,Path,Now at,Note\r\n");
            foreach (var g in Groups)
                foreach (var e in g.Entries)
                    b.Append(string.Join(",", new[] { e.Place.ToString(CultureInfo.InvariantCulture), g.Title, e.Name, e.Path, e.File ?? "", e.Problem ?? "" }.Select(Csv))).Append("\r\n");
            return b.ToString();
        }

        static string Csv(string s)
        {
            // A spreadsheet would run a name that starts like a formula. Where lists are separated by semicolons, Excel also
            // starts a cell after each of those.
            for (int i = s.Length - 1; i >= 0; i--)
                if ("=+-@".IndexOf(s[i]) >= 0 && (i == 0 || s[i - 1] == ';')) s = s.Insert(i, "'");
            return s.IndexOfAny(new[] { ',', '"', '\r', '\n' }) < 0 ? s : "\"" + s.Replace("\"", "\"\"") + "\"";
        }
    }
}
