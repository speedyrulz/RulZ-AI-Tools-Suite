using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using RulZ.ImageTournament;

// The match record, its file and the standings (build.ps1 -Test runs them with TournamentTests).
static class ResultsTests
{
    static List<string> Files(int n) { return Enumerable.Range(1, n).Select(i => @"C:/Pics/" + i + ".png").ToList(); }

    static string Shape(Standings s) { return string.Join(" | ", s.Groups.Select(g => g.Title + ": " + string.Join(",", g.Entries.Select(e => Path.GetFileNameWithoutExtension(e.Name))))); }

    static Tournament Reloaded(Tournament t)
    {
        var w = new StringWriter();
        t.Save(w);
        return Tournament.Load(new StringReader(w.ToString()));
    }

    static void Cull(Action<bool, string> check)
    {
        var t = new Tournament();
        t.Start(Files(9));
        var before = t.TakeSnapshot();
        var all = Files(9);
        check(t.CanCull && !t.Cull(new string[0]) && !t.Cull(new[] { "C:/other.png" }) && !t.Cull(all.Skip(1).ToList()) && t.Remaining == 9 && t.Culled == 0, "cull: none, unknown ones or all but one change nothing");
        check(t.Cull(new[] { all[0], all[4].ToUpperInvariant(), all[4], "C:/other.png" }) && t.Culled == 2, "cull: each image counts once");
        check(t.AliveImages().SequenceEqual(all.Where((p, i) => i != 0 && i != 4)) && t.Left == all[1] && t.Right == all[2] && t.Round == 1 && t.ByeThisRound == all[8], "cull: the rest keep their order");
        check(!t.Contains(all[0]) && t.TotalMatches == 6, "cull: they are gone");

        Tournament saved = Reloaded(t);
        check(saved.Culled == 2 && saved.AliveImages().SequenceEqual(t.AliveImages()) && t.Clone().Culled == 2 && t.CopyToSave().Culled == 2, "cull: saved and loaded with its count");
        check(saved.CanCull && saved.Cull(new[] { all[1] }) && saved.Culled == 3, "cull: a later one adds to the count");
        var w = new StringWriter();
        t.Save(w);
        string text = w.ToString();
        check(text.IndexOf("culled=2") < text.IndexOf("[round]"), "cull: the count comes before the images, where older versions skip it");
        check(Tournament.Load(new StringReader(text.Replace("culled=2", "culled=-5"))).Culled == 0, "cull: a count that can't be is none");
        t.Start(Files(3));
        w = new StringWriter();
        t.Save(w);
        check(t.Culled == 0 && !w.ToString().Contains("culled"), "cull: a new tournament starts without");

        t.Start(all);
        before = t.TakeSnapshot();
        t.Cull(new[] { all[1], all[8] });
        t.Add(new[] { "C:/new.png" });
        var beforePick = t.TakeSnapshot();
        t.Choose(true);
        check(!t.CanCull && !t.Cull(new[] { all[5] }) && t.Culled == 2, "cull: not after a pick");
        while (t.HasMatch) t.Choose(true);
        Standings s = Standings.Of(t);
        check(s.Culled == 2 && s.Entries.Count() == 8 && !s.Incomplete && !s.ToCsv().Contains("/2.png"), "cull: the standings count them apart, not as losers");
        t.Restore(beforePick);
        check(t.Culled == 2 && t.Remaining == 8, "cull: undo of a pick leaves it");
        t.Restore(before);
        check(t.Culled == 0 && t.AliveImages().SequenceEqual(all.Concat(new[] { "C:/new.png" })) && t.CanCull, "cull: one undo brings all back in their places, and keeps what was added since");

        t.Start(all);
        t.KeepBoth();
        check(!t.CanCull, "cull: not after keep both");
        t.Start(Files(2));
        check(!t.CanCull, "cull: two images both stay");
        t.Start(Files(3));
        check(t.CanCull && t.Cull(new[] { all[0] }) && t.HasMatch && !t.CanCull, "cull: three images can lose one");
    }

    public static void Run(Action<bool, string> check, string temp)
    {
        var t = new Tournament();
        t.Start(Files(4));
        t.Choose(true, LoserFate.Moved, @"C:/Pics/Losers/2.png"); // 1 beats 2
        t.Choose(false, LoserFate.Recycled, null);                // 4 beats 3
        var beforeFinal = t.TakeSnapshot();
        t.Choose(true, LoserFate.Kept, null);
        Standings s = Standings.Of(t);
        check(Shape(s) == "Champion: 1 | Runner-up: 4 | Last 4: 2,3", "standings of four: " + Shape(s));
        check(!s.Incomplete && s.Entries.Select(e => e.Place).SequenceEqual(new[] { 1, 2, 3, 3 }), "images out in the same round are tied");
        var second = s.Groups[2].Entries;
        check(second[0].File == @"C:/Pics/Losers/2.png" && second[1].File == null && second[1].Problem == "In the Recycle Bin", "where the losers are");
        check(s.CopyName(s.Groups[0], s.Groups[0].Entries[0]) == "01 champion - 1.png" && s.CopyName(s.Groups[2], second[0]) == "03 last 4 - 2.png", "names of the copies");
        t.Restore(beforeFinal);
        check(t.Results.Count == 2, "undo takes the result back");
        t.Choose(false);
        check(Shape(Standings.Of(t)) == "Champion: 4 | Runner-up: 1 | Last 4: 2,3" && Standings.Of(t).Groups[1].Entries[0].Problem.Contains("isn't known"), "the other way round");

        // Added images challenge the champion; a loser that comes back from the Losers folder is one image.
        t.Add(new[] { @"C:/Pics/Losers/2.png" });
        t.Choose(false, LoserFate.Moved, @"C:/Pics/Losers/4.png");
        s = Standings.Of(t);
        check(Shape(s) == "Champion: 2 | Runner-up: 4 | Last 3: 1 | Last 4: 3", "an image that came back counts once: " + Shape(s));

        // A new image under a moved loser's old name is another one, unless the loser was put back.
        string reuse = Path.Combine(temp, "reuse");
        Directory.CreateDirectory(reuse);
        string moved = Path.Combine(reuse, "2.png");
        File.WriteAllText(moved, "");
        foreach (bool putBack in new[] { false, true })
            foreach (bool newWins in new[] { false, true })
            {
                if (putBack) File.Delete(moved); else File.WriteAllText(moved, "");
                t.Start(Files(2));
                t.Choose(true, LoserFate.Moved, moved);
                t.Add(new[] { @"C:/Pics/2.png" });
                t.Choose(!newWins, LoserFate.Kept, null);
                s = Standings.Of(t);
                check(s.Entries.Count() == (putBack ? 2 : 3) && s.Entries.Count(e => e.File == moved) == (putBack ? 0 : 1), "a loser's old name used again" + (putBack ? " by itself" : "") + ": " + Shape(s));
            }
        // The Losers folder was emptied in between, and another image got the same name there.
        t.Start(new[] { "C:/a/1.png", "C:/a/2.png", "C:/b/1.png", "C:/b/2.png" });
        t.Choose(true, LoserFate.Moved, "C:/L/2.png");
        t.Choose(true, LoserFate.Moved, "C:/L/2.png");
        t.Choose(true, LoserFate.Kept, null);
        var same = Standings.Of(t).Entries.Where(e => e.Name == "2.png").ToList();
        check(same.Count == 2 && same.Single(e => e.File != null).Path == "C:/b/2.png" && same.Single(e => e.File == null).Problem.Contains("Another image"), "a file that is another image's now isn't shown as the first one's");

        t.Start(Files(5));
        t.KeepBoth();
        while (t.HasMatch) t.Choose(true);
        check(Standings.Of(t).Entries.Count() == 5 && t.Results.Count == 5 && !Standings.Of(t).Incomplete, "keep both is recorded, and isn't a loss");
        t.Start(Files(1));
        check(Shape(Standings.Of(t)) == "Champion: 1", "a champion without a match");

        for (int n = 2; n <= 17; n++)
        {
            t.Start(Files(n));
            var random = new Random(n);
            while (t.HasMatch)
            {
                if (random.Next(4) == 0 && t.CanKeepBoth) t.KeepBoth();
                else t.Choose(random.Next(2) == 0);
            }
            s = Standings.Of(t);
            check(s.Entries.Count() == n && s.Entries.Select(e => e.Path).Distinct().Count() == n && s.Groups.Last().Top == n && s.Groups[1].Title == "Runner-up", "everyone has a place, n=" + n);
        }

        Cull(check);

        // The file.
        string folder = Path.Combine(temp, "results");
        Directory.CreateDirectory(folder);
        t.Start(Files(6));
        t.Choose(true, LoserFate.Moved, @"C:/Pics/Lösers/2.png");
        t.KeepBoth();
        t.Choose(false, LoserFate.Deleted, null);
        check(ResultsFile.FreeNumber(folder) == 1, "first number");
        ResultsFile.Write(folder, 1, t.Id, t.Results);
        check(ResultsFile.FreeNumber(folder) == 2, "a number in use isn't given again");
        var read = ResultsFile.Read(folder, 1, t.Id, 2);
        check(read.Count == 3 && read[0].MovedTo == @"C:/Pics/Lösers/2.png" && read[1].Outcome == MatchOutcome.Both && read[2].Loser == t.Results[2].Loser && read[2].Fate == LoserFate.Deleted, "read back");
        check(ResultsFile.Read(folder, 1, t.Id, 1).Count == 2, "a file newer than its tournament is cut to it");
        check(ResultsFile.Read(folder, 1, t.Id + 1, 2).Count == 0 && ResultsFile.Read(folder, 7, t.Id, 2).Count == 0 && ResultsFile.Read(folder, 0, t.Id, 2).Count == 0, "another tournament's, a missing one, none");
        File.AppendAllText(ResultsFile.PathFor(folder, 1), "x\tof a newer version\r\n");
        check(ResultsFile.Read(folder, 1, t.Id, 9).Count == 3, "unknown lines are skipped");
        File.AppendAllText(ResultsFile.PathFor(folder, 1), "m\t1\t9\r\n");
        check(ResultsFile.Read(folder, 1, t.Id, 9).Count == 0, "a damaged file counts as none");
        File.WriteAllText(ResultsFile.PathFor(folder, int.MaxValue), "");
        check(ResultsFile.FreeNumber(folder) == 2, "numbers start again after the largest");
        File.WriteAllText(Path.Combine(folder, "results-mine.txt"), "");
        ResultsFile.Write(folder, 2, t.Id, t.Results);
        ResultsFile.DeleteOthers(folder, 2);
        check(Directory.GetFiles(folder).Select(Path.GetFileName).OrderBy(f => f, StringComparer.Ordinal).SequenceEqual(new[] { "results-2.txt", "results-mine.txt" }), "only the current one stays, and other files");

        // Held by another program for a moment when it is read.
        var hold = new FileStream(ResultsFile.PathFor(folder, 2), FileMode.Open, FileAccess.Read, FileShare.None);
        using (new System.Threading.Timer(delegate { hold.Dispose(); }, null, 300, System.Threading.Timeout.Infinite))
            check(ResultsFile.Read(folder, 2, t.Id, 2).Count == 3, "a file that is held for a moment is waited for");

        // With tournament.txt, and without the results (an older version saved in between).
        string state = Path.Combine(folder, "tournament.txt");
        t.ResultsNumber = 2;
        using (var w = new StreamWriter(state)) t.Save(w);
        Tournament saved;
        string keptAs;
        check(SavedState.Read(state, DateTime.Now, out saved, out keptAs) == SavedStateKind.Resumable && saved.Results.Count == 3, "resumed with its results");
        ResultsFile.DeleteOthers(folder, 0);
        SavedState.Read(state, DateTime.Now, out saved, out keptAs);
        while (saved.HasMatch) saved.Choose(true);
        check(Standings.Of(saved).Incomplete, "earlier matches that weren't recorded are told");

        // Copies never overwrite.
        string from = Path.Combine(folder, "a.png"), target = Path.Combine(folder, "copies");
        File.WriteAllText(from, "new");
        Directory.CreateDirectory(target);
        File.WriteAllText(Path.Combine(target, "01 x.png"), "old");
        string copy = Standings.Copy(from, target, "01 x.png");
        check(Path.GetFileName(copy) == "01 x (2).png" && File.ReadAllText(copy) == "new" && File.ReadAllText(Path.Combine(target, "01 x.png")) == "old", "a taken name gets a number");

        t.Start(new[] { "C:/a,b/=1,x.png", "C:/2.png" });
        t.Choose(true, LoserFate.Kept, null);
        string csv = Standings.Of(t).ToCsv();
        t.Start(new[] { "C:/a;=1;b;-2.png", "C:/2.png" });
        t.Choose(true, LoserFate.Kept, null);
        check(Standings.Of(t).ToCsv().Contains(",a;'=1;b;'-2.png,"), "CSV, where semicolons separate cells");
        check(csv.Contains("1,Champion,\"'=1,x.png\",\"C:/a,b/=1,x.png\"") && csv.Split('\n').Length == 4, "CSV: " + csv);
    }
}
