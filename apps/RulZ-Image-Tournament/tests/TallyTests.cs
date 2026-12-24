using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using RulZ.ImageTournament;

// The settings kept with each match, and the wins per group (build.ps1 -Test runs them with TournamentTests).
static class TallyTests
{
    static ShortSettings Made(string model, string sampler, params string[] loras) { return ShortSettings.Of(model, sampler, loras); }

    static MatchResult Match(string left, string right, bool leftWins, ShortSettings a = null, ShortSettings b = null)
    {
        return new MatchResult { Round = 1, Left = left, Right = right, Outcome = leftWins ? MatchOutcome.Left : MatchOutcome.Right, Fate = LoserFate.Kept, LeftMade = a, RightMade = b };
    }

    static string Shape(Tally t) { return string.Join(" | ", t.Groups.Select(g => g.Name + " " + g.Wins + "/" + g.Matches)); }

    static string Skipped(Tally t) { return t.Decided + "=" + t.Counted + "+" + t.Same + "+" + t.NotInFile + "+" + t.NotRecorded; }

    public static void Run(Action<bool, string> check, string temp)
    {
        Settings(check);
        Groups(check);
        Folders(check, temp);
        Saved(check, temp);
        Played(check);
        Texts(check);
    }

    static void Settings(Action<bool, string> check)
    {
        ShortSettings s = Made("orchard_v2", "Euler a", "rust", "Dew", "dew", " ", null);
        check(s.Loras.SequenceEqual(new[] { "Dew", "rust" }), "LoRAs are sorted, each once: " + string.Join(",", s.Loras));
        check(s == Made("orchard_v2", "Euler a", "rust", "Dew"), "equal settings are one object, in any order of the LoRAs");
        check(s != Made("orchard_v2", null, "rust", "Dew") && Made(null, "x") != Made("x", null), "others aren't");
        check(ShortSettings.Of(null) == ShortSettings.None && ShortSettings.Of(new GenerationInfo { Problem = "too large to read" }) == null, "a file without settings is known to have none; unreadable ones aren't known");
        check(ShortSettings.Of(new GenerationInfo { Prompt = "an apple" }) != ShortSettings.None, "settings that say little are still settings");
        s = Made(new string('x', 5000) + "\t", "a\tb\r\nc");
        check(s.Model.Length == 260 && s.Sampler == "a b  c", "names are one line of a sensible length");
    }

    static void Groups(Action<bool, string> check)
    {
        ShortSettings a = Made("alpha", "euler"), b = Made("beta", "euler"), a2 = Made("ALPHA", "heun"), noModel = Made(null, "euler"), none = ShortSettings.None;
        var played = new List<MatchResult>
        {
            Match("1", "2", true, a, b), Match("1", "3", false, a, b), Match("1", "4", true, b, a2), Match("1", "5", true, a, a2),
            Match("1", "6", true, a, none), Match("1", "7", true, none, null), Match("1", "8", true, a, null), Match("1", "9", true, noModel, a),
            new MatchResult { Left = "1", Right = "2", Outcome = MatchOutcome.Both, LeftMade = a, RightMade = b },
        };
        Tally t = Tally.Of(played, TallyBy.Model);
        check(Shape(t) == "beta 2/3 | alpha 1/3", "model, whatever the case of its name: " + Shape(t));
        check(Skipped(t) == "8=3+1+2+2", "keep both doesn't count; the rest are told apart: " + Skipped(t));
        t = Tally.Of(played, TallyBy.Sampler);
        check(Shape(t) == "euler 2/2 | heun 0/2" && Skipped(t) == "8=2+3+1+2", "sampler: " + Shape(t) + ", " + Skipped(t));

        // LoRAs: an image counts for each one the other lacks.
        ShortSettings xy = Made("m", null, "x", "y"), yz = Made("m", null, "Y", "z"), x = Made("m", null, "x"), bare = Made("m", null);
        t = Tally.Of(new[] { Match("1", "2", true, xy, yz) }, TallyBy.Lora);
        check(Shape(t) == "x 1/1 | z 0/1", "a LoRA that both have doesn't count: " + Shape(t));
        t = Tally.Of(new[] { Match("1", "2", false, xy, x) }, TallyBy.Lora);
        check(Shape(t) == "y 0/1" && t.Counted == 1, "one side can have nothing the other lacks: " + Shape(t));
        t = Tally.Of(new[] { Match("1", "2", true, bare, xy), Match("1", "3", true, bare, bare), Match("1", "4", true, bare, none), Match("1", "5", true, xy, xy) }, TallyBy.Lora);
        check(Shape(t) == "No LoRA 1/1 | x 0/1 | y 0/1" && Skipped(t) == "4=1+2+1+0", "an image with settings and no LoRA against one with some: " + Shape(t) + ", " + Skipped(t));
        t = Tally.Of(new[] { Match("1", "2", true, bare, Made("m", null, "No LoRA")) }, TallyBy.Lora);
        check(t.Groups.Count == 2, "a LoRA of that name is another group");

        // Order: by rate, those with fewer than ten matches last.
        var many = new List<MatchResult>();
        for (int i = 0; i < 10; i++) many.Add(Match("1", "2", i < 6, a, b));
        for (int i = 0; i < 9; i++) many.Add(Match("1", "2", true, Made("few", null), Made("fewer" + i % 2, null)));
        t = Tally.Of(many, TallyBy.Model);
        check(Shape(t) == "alpha 6/10 | beta 4/10 | few 9/9 | fewer0 0/5 | fewer1 0/4" && t.Groups.Select(g => g.TooFew).SequenceEqual(new[] { false, false, true, true, true }), "ten are enough, nine too few: " + Shape(t));
        check(t.Groups[0].Percent == "60%" && new TallyGroup { Wins = 7, Matches = 12 }.Percent == "58%" && new TallyGroup { Wins = 1, Matches = 200 }.Percent == "1%", "win rates");
        t = Tally.Of(new MatchResult[0], TallyBy.Folder);
        check(t.Groups.Count == 0 && t.LeftOut == null, "no matches");
    }

    static void Folders(Action<bool, string> check, string temp)
    {
        string losers = Path.Combine(temp, "tally losers");
        Directory.CreateDirectory(losers);
        string moved = Path.Combine(losers, "2.png"); // it is there: whatever gets its old name is another image
        File.WriteAllText(moved, "");
        var t = new Tournament();
        t.Start(new[] { @"C:\a\1.png", @"C:\b\2.png" });
        t.Choose(true, LoserFate.Moved, moved);
        t.Add(new[] { moved });
        t.Choose(false, LoserFate.Kept, null);
        Tally f = Tally.Of(t.Results, TallyBy.Folder);
        check(Shape(f) == "a 1/2 | b 1/2" && f.Groups.All(g => g.FullName.Length == 4), "an image added again from the Losers folder counts for its own folder: " + Shape(f));
        t.Add(new[] { @"C:\b\2.png" });
        t.Choose(true, LoserFate.Kept, null);
        f = Tally.Of(t.Results, TallyBy.Folder);
        check(Shape(f) == "a 1/2 | b 1/2" && f.Same == 1, "a new image under its old name counts for that folder too: " + Shape(f));

        Func<string[], string> names = folders =>
        {
            var r = folders.Select(p => Match(p + (p.EndsWith("\\") ? "" : "\\") + "1.png", @"Q:\other\1.png", true)).ToList();
            return string.Join(" | ", Tally.Of(r, TallyBy.Folder).Groups.Where(g => g.Wins > 0).OrderBy(g => g.FullName, StringComparer.Ordinal).Select(g => g.Name));
        };
        check(names(new[] { @"C:\x\one", @"C:\x\two" }) == "one | two", "the last name of a folder");
        check(names(new[] { @"C:\x\run\out", @"C:\y\run\out", @"C:\z\OUT", @"C:\solo" }) == @"solo | x\run\out | y\run\out | z\OUT", "as much of the path as tells folders apart: " + names(new[] { @"C:\x\run\out", @"C:\y\run\out", @"C:\z\OUT", @"C:\solo" }));
        check(names(new[] { @"C:\out", @"D:\out", @"D:\b\out", @"C:\" }) == @"C:\ | C:\out | b\out | D:\out", "up to the drive: " + names(new[] { @"C:\out", @"D:\out", @"D:\b\out", @"C:\" }));
        check(names(new[] { @"\\nas\pics", @"\\box\pics" }) == @"\\box\pics | \\nas\pics", "network folders: " + names(new[] { @"\\nas\pics", @"\\box\pics" }));
        check(names(new[] { @"C:\A", @"c:\a" }) == "A", "the case of a folder doesn't matter");
    }

    static bool Alike(IList<MatchResult> a, IList<MatchResult> b)
    {
        return a.Count == b.Count && a.Zip(b, (x, y) => x.Left == y.Left && x.Right == y.Right && x.Outcome == y.Outcome && x.LeftMade == y.LeftMade && x.RightMade == y.RightMade).All(ok => ok);
    }

    static void Saved(Action<bool, string> check, string temp)
    {
        string folder = Path.Combine(temp, "tally");
        Directory.CreateDirectory(folder);
        string file = ResultsFile.PathFor(folder, 1);
        ShortSettings a = Made("alphä", "euler", "x", "\uD800y"), b = Made(null, null, "z"), none = ShortSettings.None;
        var played = new List<MatchResult>
        {
            Match("1", "2", true, a, b), Match("3", "4", true), Match("5", "6", false, none, a), Match("7", "8", true, null, b), Match("9", "10", true, Made(null, null), none),
        };
        played[1].Outcome = MatchOutcome.Both;
        ResultsFile.Write(folder, 1, 5, played);
        check(Alike(ResultsFile.Read(folder, 1, 5, 9), played), "settings are read back; none, unknown and empty ones stay apart");
        check(Alike(ResultsFile.Read(folder, 1, 5, 2), played.Take(3).ToList()), "cut to its tournament, the matches that stay keep their settings");
        string[] lines = File.ReadAllLines(file);
        // What 1.11.0 to 1.13.0 do with a line: "m" lines must have eight fields and the last a dot, others are skipped.
        check(lines[0] == "RulZImageTournamentResults/1\t5" && lines.Count(l => l.StartsWith("m\t")) == 5 && lines.Where(l => l.StartsWith("m\t")).All(l => l.Split('\t').Length == 8 && l.EndsWith("\t.")), "older versions can read the matches");
        check(lines.Count(l => l.StartsWith("s\t")) == 3, "each settings once");
        File.WriteAllLines(file, lines.Where(l => l[0] != 's' && l[0] != 'w'));
        check(ResultsFile.Read(folder, 1, 5, 9).Count == 5 && ResultsFile.Read(folder, 1, 5, 9).All(r => r.LeftMade == null && r.RightMade == null), "a file of an older version: not known");

        // Damage only ever costs settings, never matches, and never gives a match another one's settings.
        bool whole = true, right = true;
        for (int i = 1; i < lines.Length; i++)
        {
            if (lines[i][0] == 'm') continue;
            foreach (string instead in new[] { null, "", lines[i].Substring(0, 2), lines[i].Substring(0, lines[i].Length - 2), lines[i].Replace('\t', ' '), lines[i][0] + "\t99\t99\t." })
            {
                var damaged = lines.ToList();
                if (instead == null) damaged.RemoveAt(i); else damaged[i] = instead;
                File.WriteAllLines(file, damaged);
                var read = ResultsFile.Read(folder, 1, 5, 9);
                whole &= read.Count == 5;
                right &= read.Zip(played, (x, y) => (x.LeftMade == null || x.LeftMade == y.LeftMade) && (x.RightMade == null || x.RightMade == y.RightMade)).All(ok => ok);
            }
        }
        check(whole && right, "damaged settings lines cost no match, and give none the wrong settings");

        var gone = lines.ToList();
        gone.RemoveAt(gone.FindIndex(l => l.StartsWith("m\t") && l.Contains("\t7\t8\t")));
        File.WriteAllLines(file, gone);
        check(Alike(ResultsFile.Read(folder, 1, 5, 9), played.Where((r, i) => i != 3).ToList()), "settings whose match is gone don't go to the one before it");

        // 5,000 matches with 20 LoRAs with long names each, in 30 combinations.
        var many = new List<MatchResult>();
        Func<int, ShortSettings> made = n => Made("model " + n % 3, "euler", Enumerable.Range(0, 20).Select(l => new string('n', 80) + (n % 30 + l)).ToArray());
        for (int i = 0; i < 5000; i++) many.Add(Match(@"C:\Pictures\" + i + ".png", @"C:\Pictures\" + (i + 5000) + ".png", true, made(i), made(i + 7)));
        ResultsFile.Write(folder, 2, 5, many);
        long size = new FileInfo(ResultsFile.PathFor(folder, 2)).Length, bare = many.Sum(r => r.Left.Length + r.Right.Length + 15);
        check(size < bare + 150000 && Alike(ResultsFile.Read(folder, 2, 5, 5000), many), "5,000 matches stay small: " + size + " bytes");
    }

    static void Played(Action<bool, string> check)
    {
        ShortSettings a = Made("alpha", null), b = Made("beta", null);
        var t = new Tournament();
        t.Start(new[] { "C:/1.png", "C:/2.png", "C:/3.png", "C:/4.png" });
        t.KeepBoth(a, b);
        var before = t.TakeSnapshot();
        t.Choose(true, LoserFate.Kept, null, a, b);
        check(t.Results.Count == 2 && t.Results.All(r => r.LeftMade == a && r.RightMade == b) && Alike(t.CopyToSave().Results, t.Results) && Alike(t.Clone().Results, t.Results), "a match keeps its settings, and so do the copies that are saved");
        t.Restore(before);
        check(Tally.Of(t.Results, TallyBy.Model).Decided == 0, "undo takes the match out of the tally");
        t.DecideLater();
        t.Choose(false, LoserFate.Kept, null, b, a);
        check(Shape(Tally.Of(t.Results, TallyBy.Model)) == "alpha 1/1 | beta 0/1", "the pick after it counts, once");
        while (t.HasMatch) t.Choose(true);
        check(Standings.Of(t).Results.SequenceEqual(t.Results), "the standings hand on the matches");
        // Found again after a crash: nothing is known of its settings.
        t.Start(new[] { "C:/a/1.png", "C:/b/2.png" });
        PickJournal.Reconcile(t, new[] { new PickEntry { Tournament = t.Id, Played = 0, KeepLeft = true, Left = "C:/a/1.png", Right = "C:/b/2.png" } }, p => p == "C:/a/1.png");
        check(Tally.Of(t.Results, TallyBy.Model).NotRecorded == 1 && Shape(Tally.Of(t.Results, TallyBy.Folder)) == "a 1/1 | b 0/1", "a pick found again after a crash counts by folder only");
        t.Start(new[] { "C:/a/1.png", "C:/b/2.png" });
        t.Choose(true, LoserFate.Kept, null, a, null);
        check(Skipped(Tally.Of(t.Results, TallyBy.Model)) == "1=0+0+0+1", "with one side unknown a match isn't counted");
    }

    static void Texts(Action<bool, string> check)
    {
        ShortSettings a = Made("alpha", null, "=x,1"), b = Made("beta", null);
        Tally t = Tally.Of(new[] { Match("1", "2", true, a, a) }, TallyBy.Model);
        check(t.LeftOut == "1 match between images with the same model isn't counted.", "one: " + t.LeftOut);
        t = Tally.Of(new[] { Match("1", "2", true), Match("1", "2", true) }, TallyBy.Lora);
        check(t.LeftOut == "2 matches aren't counted because the settings weren't recorded.", "older matches: " + t.LeftOut);
        t = Tally.Of(new[] { Match("1", "2", true, a, b), Match("1", "2", true, a, a), Match("1", "2", true, a, ShortSettings.None), Match("1", "2", true, a, null) }, TallyBy.Model);
        check(t.LeftOut == "3 matches aren't counted: 1 between images with the same model, 1 because a file doesn't tell its model, 1 because the settings weren't recorded.", "each reason: " + t.LeftOut);
        string csv = Tally.Of(new[] { Match("1", "2", true, a, b) }, TallyBy.Lora).ToCsv();
        check(csv == "LoRA,Wins,Matches,Win rate,Note\r\n\"'=x,1\",1,1,100%,Too few to tell\r\nNo LoRA,0,1,0%,Too few to tell\r\n", "CSV: " + csv);
        csv = Tally.Of(new[] { Match(@"C:\-a\1.png", @"C:\b\1.png", true) }, TallyBy.Folder).ToCsv();
        check(csv.StartsWith("Folder,Path,Wins,Matches,Win rate,Note\r\n'-a,C:\\-a,1,1,100%,"), "CSV of folders: " + csv);
    }
}
