using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using RulZ.ImageTournament;

static class TournamentTests
{
    static int _failures;

    static void Check(bool ok, string what)
    {
        if (!ok) { _failures++; Console.WriteLine("FAIL: " + what); }
    }

    static List<string> Images(int n)
    {
        return Enumerable.Range(1, n).Select(i => i.ToString()).ToList();
    }

    // Plays to the end, always keeping the left image, and returns "round:leftvright" per match.
    static string PlayLeft(Tournament t)
    {
        var log = new List<string>();
        while (t.HasMatch) { log.Add(t.Round + ":" + t.Left + "v" + t.Right); t.Choose(true); }
        return string.Join(" ", log);
    }

    // build.ps1 -Test runs this on the built .exe: csc adds no target framework attribute by itself, and without one
    // .NET runs the app with .NET 4.5's defaults (long paths blocked, WinForms accessibility improvements off).
    static int CheckExe(string exe)
    {
        var asm = System.Reflection.Assembly.ReflectionOnlyLoadFrom(Path.GetFullPath(exe));
        var tf = System.Reflection.CustomAttributeData.GetCustomAttributes(asm)
            .FirstOrDefault(a => a.Constructor.DeclaringType.FullName == "System.Runtime.Versioning.TargetFrameworkAttribute");
        string name = tf == null ? null : tf.ConstructorArguments[0].Value as string;
        Check(name == ".NETFramework,Version=v4.8", "the .exe targets .NET Framework 4.8 (found: " + (name ?? "no attribute") + ")");
        Console.WriteLine(_failures == 0 ? "The .exe targets .NET Framework 4.8." : _failures + " failure(s).");
        return _failures == 0 ? 0 : 1;
    }

    static bool Undone(Tournament t, Tournament.Snapshot before) { t.Restore(before); return true; }

    static int Main(string[] args)
    {
        if (args.Length == 2 && args[0] == "--exe") return CheckExe(args[1]);
        foreach (var on in new[] { "1", "true", "TRUE", " yes ", "On" }) Check(BackgroundMode.Parse(on), "RULZ_BACKGROUND '" + on + "' is on");
        foreach (var off in new[] { null, "", "0", "false", "no", "off", "2", "maybe" }) Check(!BackgroundMode.Parse(off), "RULZ_BACKGROUND '" + off + "' is off");
        var t = new Tournament();
        t.Start(Images(10));
        Check(PlayLeft(t) == "1:1v2 1:3v4 1:5v6 1:7v8 1:9v10 2:1v3 2:5v7 3:9v1 4:5v9", "10 images bracket order");
        Check(t.Champion == "5", "10 images champion");

        t.Start(Images(3));
        Check(PlayLeft(t) == "1:1v2 2:3v1", "3 images: bye faces winner of 1 and 2");

        t.Start(Images(5));
        Check(PlayLeft(t) == "1:1v2 1:3v4 2:5v1 3:3v5", "5 images: bye rotates");

        t.Start(Images(1));
        Check(!t.HasMatch && t.Champion == "1", "single image is champion");
        t.Start(Images(0));
        Check(t.IsEmpty && t.Champion == null, "empty tournament");

        // Every image except the champion loses exactly once; n-1 matches.
        var rng = new Random(1);
        for (int n = 0; n <= 70; n++)
        {
            t.Start(Images(n));
            int expectedTotal = Math.Max(0, n - 1);
            Check(t.TotalMatches == expectedTotal, "total matches up front, n=" + n);
            var losers = new HashSet<string>();
            while (t.HasMatch)
            {
                Check(t.Left != t.Right, "distinct pair");
                string loser = t.Choose(rng.Next(2) == 0);
                Check(losers.Add(loser), "image lost twice, n=" + n);
                Check(!t.Contains(loser), "loser still alive");
            }
            Check(t.MatchesPlayed == expectedTotal, "matches played, n=" + n);
            if (n > 0) Check(t.Champion != null && !losers.Contains(t.Champion), "champion, n=" + n);
        }

        // Save/load mid-tournament continues identically.
        t.Start(Images(13));
        t.Choose(true); t.Choose(false); t.Choose(true);
        var sw = new StringWriter();
        t.Save(sw);
        var loaded = Tournament.Load(new StringReader(sw.ToString()));
        Check(loaded != null && loaded.MatchInRound == t.MatchInRound && loaded.Round == t.Round, "load restores position");
        Check(loaded != null && PlayLeft(loaded) == PlayLeft(t.Clone()), "load continues identically");

        // Clone is independent (used for undo).
        t.Start(Images(4));
        var before = t.Clone();
        t.Choose(false);
        Check(before.Left == "1" && before.MatchesPlayed == 0 && t.Left == "3", "clone independent");

        // Adding mid-round appends to the current round.
        t.Start(Images(3));
        t.Add(new[] { "4" });
        Check(PlayLeft(t) == "1:1v2 1:3v4 2:1v3", "add joins current round");

        // Adding after a champion challenges the champion.
        t.Start(Images(2));
        t.Choose(false);
        t.Add(new[] { "x" });
        Check(t.Left == "2" && t.Right == "x", "add after champion");

        // Removing a missing image keeps the bracket valid.
        t.Start(Images(4));
        t.Choose(true);
        Check(t.Remove("4") && t.Champion == null && t.HasMatch && t.Left == "3" && t.Right == "1", "remove re-pairs");
        Check(t.Contains("1") && !t.Contains("2") && t.Remove("1") && t.Champion == "3", "remove winner");
        Check(!t.Remove("1") && !t.Remove("2") && !t.Contains("1") && t.Contains("3"), "remove gone image is a no-op");

        // Membership is case-insensitive and follows Add, Choose, Remove, Clone and Load.
        t.Start(new[] { @"C:\Pics\A.jpg", @"C:\Pics\B.jpg", @"C:\Pics\C.jpg" });
        Check(t.Contains(@"c:\pics\a.JPG") && !t.Contains(@"C:\Pics\D.jpg") && !t.Contains(null), "contains ignores case");
        t.Add(new[] { @"C:\Pics\D.jpg" });
        Check(t.Contains(@"c:\PICS\d.jpg"), "contains after add");
        string lost = t.Choose(true); // A beats B
        Check(lost == @"C:\Pics\B.jpg" && !t.Contains(@"c:\pics\b.jpg") && t.Contains(@"C:\PICS\A.JPG"), "contains after choose");
        var snapshot = t.Clone();
        Check(t.Remove(@"c:\pics\c.jpg") && !t.Contains(@"C:\Pics\C.jpg"), "contains after remove (other case)");
        Check(snapshot.Contains(@"C:\Pics\C.jpg") && !snapshot.Contains(@"C:\Pics\B.jpg"), "clone keeps its own membership");
        snapshot.Add(new[] { @"C:\Pics\E.jpg" });
        Check(snapshot.Contains(@"C:\Pics\E.jpg") && !t.Contains(@"C:\Pics\E.jpg"), "clone membership independent");
        sw = new StringWriter();
        snapshot.Save(sw);
        loaded = Tournament.Load(new StringReader(sw.ToString()));
        Check(loaded != null && loaded.Contains(@"c:\pics\a.jpg") && loaded.Contains(@"C:\PICS\C.JPG") && loaded.Contains(@"c:\pics\e.jpg")
              && !loaded.Contains(@"C:\Pics\B.jpg"), "contains after load");
        Check(loaded != null && loaded.AliveImages().All(p => loaded.Contains(p)) && loaded.AliveImages().Count() == loaded.Remaining,
              "membership matches alive images after load");
        while (loaded != null && loaded.HasMatch) loaded.Choose(false);
        Check(loaded != null && loaded.Champion != null && loaded.Contains(loaded.Champion)
              && loaded.AliveImages().Count() == 1, "only champion alive at the end");

        // Membership stays in step with the bracket through random play, adds and removes.
        rng = new Random(7);
        t.Start(Images(40));
        int nextId = 1000;
        var gone = new HashSet<string>();
        while (t.HasMatch)
        {
            int roll = rng.Next(10);
            if (roll == 0) t.Add(new[] { (nextId++).ToString() });
            else if (roll == 1) { string victim = t.AliveImages().First(); t.Remove(victim); gone.Add(victim); }
            else gone.Add(t.Choose(rng.Next(2) == 0));
            var alive = new HashSet<string>(t.AliveImages());
            Check(alive.All(t.Contains) && !gone.Any(p => t.Contains(p) != alive.Contains(p)), "membership in step with bracket");
        }

        // Adding many images in small batches stays fast (membership used to be a linear scan).
        var watch = System.Diagnostics.Stopwatch.StartNew();
        t = new Tournament();
        for (int batch = 0; batch < 200; batch++)
        {
            var add = Enumerable.Range(batch * 100, 100).Select(i => @"C:\Big\img" + i + ".png").Where(p => !t.Contains(p)).ToList();
            t.Add(add);
        }
        Check(t.Remaining == 20000 && t.Contains(@"c:\big\IMG19999.PNG"), "large set added");
        Check(watch.ElapsedMilliseconds < 2000, "large set add took " + watch.ElapsedMilliseconds + " ms");

        // Undo snapshots: restoring one gives exactly what a full copy taken at the same moment gives, with
        // images added after the snapshot appended, through random picks, adds, removes and nested undos.
        rng = new Random(11);
        for (int trial = 0; trial < 60; trial++)
        {
            t = new Tournament();
            t.Start(Images(rng.Next(2, 40)));
            var history = new List<KeyValuePair<Tournament.Snapshot, Tournament>>();
            nextId = 5000;
            for (int step = 0; step < 200; step++)
            {
                int roll = rng.Next(20);
                if (roll < 11 && t.HasMatch)
                {
                    history.Add(new KeyValuePair<Tournament.Snapshot, Tournament>(t.TakeSnapshot(), t.Clone()));
                    t.Choose(rng.Next(2) == 0);
                }
                else if (roll < 14) t.Add(Enumerable.Range(0, rng.Next(1, 4)).Select(i => "a" + (nextId++)).ToList());
                else if (roll < 15 && t.Remaining > 1) t.Remove(t.AliveImages().ElementAt(rng.Next(t.Remaining)));
                else if (history.Count > 0)
                {
                    var last = history[history.Count - 1];
                    history.RemoveAt(history.Count - 1);
                    var expected = last.Value;
                    expected.Add(t.AliveImages().Where(p => !expected.Contains(p)).ToList());
                    t.Restore(last.Key);
                    var a = new StringWriter(); t.Save(a);
                    var b = new StringWriter(); expected.Save(b);
                    Check(a.ToString() == b.ToString(), "snapshot restore matches a full copy, trial " + trial + " step " + step);
                    Check(t.AliveImages().All(t.Contains) && t.AliveImages().Count() == t.Remaining
                          && t.AliveImages().Distinct().Count() == t.Remaining, "membership after restore, trial " + trial);
                }
            }
        }

        // Decide later, Keep both, Cull, the shuffle and an undo, made on a copy that shares its lists: the same as on a full copy,
        // and the tournament it came from and every undo snapshot stay as they were, whether the change is used or dropped.
        rng = new Random(17);
        Func<Tournament, string> text = x => { var written = new StringWriter(); x.Save(written); return written.ToString(); };
        for (int trial = 0; trial < 60; trial++)
        {
            t = new Tournament();
            t.Start(Images(rng.Next(3, 30)));
            var steps = new List<KeyValuePair<Tournament.Snapshot, string>>();
            bool same = true;
            for (int step = 0; step < 120; step++)
            {
                int roll = rng.Next(12), seed = rng.Next();
                if (roll < 3 && t.HasMatch) { steps.Add(new KeyValuePair<Tournament.Snapshot, string>(t.TakeSnapshot(), text(t))); t.Choose(rng.Next(2) == 0); continue; }
                if (roll < 4) { steps.Clear(); t.Add(new[] { "n" + trial + "." + step }); continue; } // an undo keeps it, so the texts wouldn't match
                bool undo = roll >= 10 && steps.Count > 0;
                Func<Tournament, bool> change = x => undo ? Undone(x, steps[steps.Count - 1].Key) : roll < 6 ? x.DecideLater() : roll < 8 ? x.KeepBoth()
                    : roll < 9 ? x.Cull(x.AliveImages().Take(1).ToList()) : x.ShuffleBeforeFirstPick(new Random(seed));
                string was = text(t);
                Tournament full = t.Clone(), shared = t.CloneForChange();
                bool changed = change(full);
                same &= change(shared) == changed && text(shared) == text(full) && text(t) == was;
                if (undo) same &= text(shared) == steps[steps.Count - 1].Value;
                if (!changed || rng.Next(3) == 0) continue; // dropped: it couldn't be saved
                if (undo) steps.RemoveAt(steps.Count - 1);
                else steps.Add(new KeyValuePair<Tournament.Snapshot, string>(t.TakeSnapshot(), was));
                t = shared;
            }
            Check(same, "a change on a copy that shares its lists, trial " + trial);
        }

        // Undoing a pick keeps images added after it.
        t.Start(Images(4));
        var snap = t.TakeSnapshot();
        t.Choose(true); // 1 beats 2
        t.Add(new[] { "5", "6" });
        t.Restore(snap);
        Check(t.Left == "1" && t.Right == "2" && t.Contains("2") && t.Contains("5") && t.Contains("6") && t.Remaining == 6,
              "undo keeps images added after the pick");
        Check(PlayLeft(t) == "1:1v2 1:3v4 1:5v6 2:1v3 3:5v1", "undo then play with the added images");

        // Snapshots are O(1): taking one per pick over a large set stays fast and small.
        t = new Tournament();
        t.Start(Enumerable.Range(0, 20000).Select(i => @"C:\Big\img" + i + ".png"));
        watch = System.Diagnostics.Stopwatch.StartNew();
        var snaps = new List<Tournament.Snapshot>();
        for (int i = 0; i < 2000; i++) { snaps.Add(t.TakeSnapshot()); t.Choose(i % 2 == 0); }
        Check(watch.ElapsedMilliseconds < 500, "2000 snapshots over 20000 images took " + watch.ElapsedMilliseconds + " ms");
        t.Restore(snaps[0]);
        Check(t.MatchesPlayed == 0 && t.Remaining == 20000 && t.Left == @"C:\Big\img0.png", "restore the first of many snapshots");

        // Preloading looks into the next round: the next pair is always among Upcoming(2) or the current pair.
        rng = new Random(3);
        for (int n = 2; n <= 40; n++)
        {
            t.Start(Images(n));
            while (t.HasMatch)
            {
                var near = new HashSet<string>(t.Upcoming(2)) { t.Left, t.Right };
                t.Choose(rng.Next(2) == 0);
                if (t.HasMatch) Check(near.Contains(t.Left) && near.Contains(t.Right), "next pair was preloaded, n=" + n);
            }
        }
        t.Start(Images(10));
        for (int i = 0; i < 4; i++) t.Choose(true); // round 1 down to 9 v 10; winners so far 1, 3, 5, 7
        Check(string.Join(",", t.Upcoming(2)) == "1,3", "last match of a round preloads the next round's first match");
        t.Start(Images(5));
        t.Choose(true); // 3 v 4 next, 5 has the bye
        Check(string.Join(",", t.Upcoming(2)) == "5,1", "bye and first winner are preloaded at the end of a round");

        // Shuffling before the first pick: the same images, another order; never after a pick, and undo snapshots stay as they were.
        t.Start(Images(40));
        var beforeShuffle = t.Clone();
        string sorted = string.Join(",", t.AliveImages());
        Check(t.ShuffleBeforeFirstPick(new Random(5)) && string.Join(",", t.AliveImages()) != sorted
              && t.AliveImages().OrderBy(int.Parse).SequenceEqual(Images(40)) && t.Remaining == 40, "shuffled before the first pick");
        Check(string.Join(",", beforeShuffle.AliveImages()) == sorted, "a beforeShuffle keeps its order");
        t.Choose(true);
        sorted = string.Join(",", t.AliveImages());
        Check(!t.ShuffleBeforeFirstPick(new Random(5)) && string.Join(",", t.AliveImages()) == sorted, "not after a pick");
        t.Start(Images(1));
        Check(!t.ShuffleBeforeFirstPick(new Random(5)), "nor a single image");

        // Decide later: the pair goes to the end of the round, before the bye.
        t.Start(Images(7));
        var start = t.TakeSnapshot();
        Check(t.DecideLater() && string.Join(",", t.AliveImages()) == "3,4,5,6,1,2,7" && t.ByeThisRound == "7" && t.MatchesPlayed == 0, "decide later, with a bye");
        t.Choose(true);
        t.Choose(true);
        Check(t.Left == "1" && !t.CanDecideLater && !t.DecideLater(), "not for the round's last match");
        var w = new StringWriter();
        t.Save(w);
        Check(Tournament.Load(new StringReader(w.ToString())).AliveImages().SequenceEqual(t.AliveImages()), "saved and loaded in the changed order");
        t.Restore(start);
        Check(string.Join(",", t.AliveImages()) == "1,2,3,4,5,6,7" && t.MatchesPlayed == 0, "undo of a pair put off");
        t.Start(Images(2));
        Check(!t.CanDecideLater && !t.CanKeepBoth && !t.KeepBoth(), "neither in the final");

        // Keep both: both go on, and no match counts as decided.
        t.Start(Images(3));
        start = t.TakeSnapshot();
        Check(t.KeepBoth() && t.Round == 2 && t.Remaining == 3 && t.MatchesPlayed == 0 && t.TotalMatches == 2, "keep both of three images");
        t.Restore(start);
        Check(t.Round == 1 && string.Join(",", t.AliveImages()) == "1,2,3", "undo of keep both, over the end of a round");
        for (int n = 3; n <= 40; n++)
        {
            t.Start(Images(n));
            var steps = new Stack<Tournament.Snapshot>();
            var orders = new Stack<string>();
            var random = new Random(n);
            var knockedOut = new HashSet<string>();
            for (int i = 0; t.HasMatch && i < 5000; i++)
            {
                steps.Push(t.TakeSnapshot());
                orders.Push(t.Round + ":" + string.Join(",", t.AliveImages()));
                int what = random.Next(4);
                if (what == 0) t.DecideLater();
                else if (what == 1) t.KeepBoth();
                else knockedOut.Add(t.Choose(random.Next(2) == 0));
                Check(t.AliveImages().Distinct().Count() == t.Remaining && t.Remaining + t.MatchesPlayed == n, "no image lost or twice, n=" + n);
            }
            Check(t.Champion != null && knockedOut.Count == n - 1 && t.MatchesPlayed == n - 1, "one champion, n=" + n);
            bool same = true;
            while (steps.Count > 0) { t.Restore(steps.Pop()); same &= orders.Pop() == t.Round + ":" + string.Join(",", t.AliveImages()); }
            Check(same, "every step undone, n=" + n);
        }
        // A pair that is kept isn't the same match again in the next round, wherever it was and whatever is kept, removed,
        // saved or undone after it.
        for (int n = 3; n <= 14; n++)
            for (int at = 0; at < n / 2; at++)
                for (int mode = 0; mode < 5; mode++)
                {
                    t.Start(Images(n));
                    for (int i = 0; i < at; i++) t.Choose(true);
                    string a = t.Left, b = t.Right;
                    if (!t.CanKeepBoth) continue;
                    t.KeepBoth();
                    if (mode == 1) { var file = new StringWriter(); t.Save(file); t = Tournament.Load(new StringReader(file.ToString())); }
                    if (mode == 2 && t.Round == 1) { var mark = t.TakeSnapshot(); t.Choose(true); t.Restore(mark); }
                    if (mode == 3 && t.Round == 1 && t.Remaining > 4) t = t.Clone();
                    for (int i = 0; t.Round == 1; i++) if (mode == 4 && i == 0 && t.CanKeepBoth) t.KeepBoth(); else t.Choose(true);
                    if (t.Remaining < 3) continue; // the final is between whoever is left
                    bool again = false;
                    while (t.Round == 2 && t.HasMatch && t.Remaining > 2) { again |= t.Left == a && t.Right == b || t.Left == b && t.Right == a; t.Choose(true); }
                    Check(!again, "a kept pair isn't matched again at once: n=" + n + " match " + at + " mode " + mode);
                }
        t.Start(Images(8));
        t.KeepBoth();
        t.Choose(true); t.Choose(true);
        Check(t.RemoveAll(new[] { "3" }) == 1 && t.Remove("1") && t.Round == 1, "one of the kept pair removed");
        t.Choose(true);
        Check(t.Round == 2 && string.Join(",", t.AliveImages()) == "2,5,7", "then the order stays");

        t.Start(Images(8));
        for (int i = 0; i < 4; i++) t.KeepBoth();
        Check(t.Round == 2 && t.Remaining == 8 && string.Join(",", t.AliveImages()) == "8,6,4,2,1,3,5,7", "every pair kept: other pairs in the next round");

        // RemoveAll drops many images in one pass and keeps the bracket valid.
        t.Start(Images(6));
        t.Choose(true); // 1 beats 2
        Check(t.RemoveAll(new[] { "3", "6", "2", "nope" }) == 2 && !t.Contains("3") && !t.Contains("6") && t.Remaining == 3,
              "remove all counts only images in the running");
        Check(PlayLeft(t) == "1:4v5 2:1v4", "remove all keeps the round order");
        t = new Tournament();
        var many = Enumerable.Range(0, 20000).Select(i => @"C:\Gone\img" + i + ".png").ToList();
        t.Start(many);
        watch = System.Diagnostics.Stopwatch.StartNew();
        Check(t.RemoveAll(many.Skip(1)) == 19999 && t.Champion == many[0], "remove all but one leaves a champion");
        Check(watch.ElapsedMilliseconds < 500, "removing 19999 images took " + watch.ElapsedMilliseconds + " ms");

        // A damaged or hand-edited state file is refused rather than resumed wrongly.
        Func<string, Tournament> load = s => Tournament.Load(new StringReader(s));
        string good = "RulZImageTournament/1\nround=1\nplayed=1\npos=2\n[round]\na\nb\nc\nd\n[winners]\na\n";
        Check(load(good) != null && load(good).Left == "c", "well-formed state loads");
        Check(load(good.Replace("pos=2", "pos=1")) == null, "odd position refused");
        Check(load(good.Replace("pos=2", "pos=6")) == null, "position past the round refused");
        Check(load(good.Replace("round=1", "round=0")) == null, "round 0 refused");
        Check(load(good.Replace("played=1", "played=-1")) == null, "negative matches refused");
        Check(load(good.Replace("[winners]\na\n", "[winners]\nc\n")) == null, "an image listed twice is refused");
        Check(load(good.Replace("RulZImageTournament/1", "Something/1")) == null, "wrong header refused");

        // Held-down keys: the repeats Windows sends while a key stays down are recognised.
        Check(KeyRouting.IsRepeat(System.Windows.Forms.Message.Create(IntPtr.Zero, 0x100, IntPtr.Zero, new IntPtr(0x40000001))), "key repeat detected");
        Check(!KeyRouting.IsRepeat(System.Windows.Forms.Message.Create(IntPtr.Zero, 0x100, IntPtr.Zero, new IntPtr(1))), "first key press is not a repeat");

        // Shortcut keys stay with controls that use typing or arrows themselves.
        Check(KeyRouting.IsInputControl(new System.Windows.Forms.TextBox()), "text box keeps keys");
        Check(KeyRouting.IsInputControl(new System.Windows.Forms.ComboBox()), "combo box keeps keys");
        Check(KeyRouting.IsInputControl(new System.Windows.Forms.NumericUpDown()), "number box keeps keys");
        Check(!KeyRouting.IsInputControl(new System.Windows.Forms.Button()), "button doesn't keep keys");
        Check(!KeyRouting.IsInputControl(new System.Windows.Forms.CheckBox()), "check box doesn't keep keys");
        Check(!KeyRouting.IsInputControl(null), "no focused control");

        string temp = Path.Combine(Path.GetTempPath(), "RulZTournamentTests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            ResultsTests.Run(Check, temp);
            TallyTests.Run(Check, temp);
            SameFileTests(temp);
            SavedStateTests(temp);
            SettingsSaveTests(temp);
            QueuedLaunchTests(temp);
            PickJournalTests(temp);
        }
        finally
        {
            try { Directory.Delete(temp, true); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
        DecodeBudgetTests();
        HalvingTests();
        LaunchInboxTests();
        BecomeFirstTests();
        LockSecurityTests();
        LaunchFlagTests();
        InboxFlagTests();
        OldCopyTests();
        SendToTests.Run(Check);
        GenerationInfoTests.Run(Check);

        Console.WriteLine(_failures == 0 ? "All tournament tests passed." : _failures + " failure(s).");
        return _failures == 0 ? 0 : 1;
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
    static extern bool CreateHardLink(string link, string existing, IntPtr security);

    static string WriteFile(string folder, string name, int size, DateTime written)
    {
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, name);
        File.WriteAllBytes(path, new byte[size]);
        File.SetLastWriteTimeUtc(path, written);
        return path;
    }

    // Two spellings of one file must be recognised even where the file system gives no file IDs (some NAS and
    // WebDAV shares), or moving the loser of such a match takes the winner's file with it.
    static void SameFileTests(string temp)
    {
        var when = new DateTime(2026, 1, 2, 3, 4, 5, DateTimeKind.Utc);
        string a = WriteFile(Path.Combine(temp, "share"), "photo.jpg", 1000, when);
        string b = WriteFile(Path.Combine(temp, "mapped"), "PHOTO.JPG", 1000, when);
        Check(NativeMethods.LooksLikeSameFile(a, b), "no IDs: same name, size and time count as the same file");
        string bigger = WriteFile(Path.Combine(temp, "other"), "photo.jpg", 1001, when);
        Check(!NativeMethods.LooksLikeSameFile(a, bigger), "no IDs: a different size is another file");
        string newer = WriteFile(Path.Combine(temp, "newer"), "photo.jpg", 1000, when.AddSeconds(2));
        Check(!NativeMethods.LooksLikeSameFile(a, newer), "no IDs: a different write time is another file");
        string renamed = WriteFile(Path.Combine(temp, "renamed"), "photo2.jpg", 1000, when);
        Check(!NativeMethods.LooksLikeSameFile(a, renamed), "no IDs: a different name is another file");

        // A missing or unusable path is "not the same" and never throws (the pick then goes ahead as before).
        string missing = Path.Combine(temp, "gone", "photo.jpg");
        bool threw = false, same = true;
        try
        {
            same = NativeMethods.LooksLikeSameFile(a, missing) || NativeMethods.LooksLikeSameFile(missing, a)
                || NativeMethods.LooksLikeSameFile(missing, missing + "x") || NativeMethods.LooksLikeSameFile(a, "bad|<name>.jpg")
                || NativeMethods.LooksLikeSameFile(null, a) || NativeMethods.LooksLikeSameFile(a, "")
                || NativeMethods.IsSameFile(a, missing) || NativeMethods.IsSameFile(missing, Path.Combine(temp, "gone2", "photo.jpg"));
        }
        catch (Exception ex) { threw = true; Console.WriteLine("  " + ex.GetType().Name + ": " + ex.Message); }
        Check(!threw, "a missing or bad path doesn't throw");
        Check(!same, "a missing file is not the same file");

        // Where file IDs work, two real copies with the same name, size and time stay two files (losing backup
        // copies are still moved), and a hard link is the same file.
        if (NativeMethods.FileKey(a) != null)
        {
            Check(!NativeMethods.IsSameFile(a, b), "with IDs: copies with the same name, size and time are different files");
            string link = Path.Combine(temp, "link", "photo.jpg");
            Directory.CreateDirectory(Path.GetDirectoryName(link));
            if (CreateHardLink(link, a, IntPtr.Zero)) Check(NativeMethods.IsSameFile(a, link), "with IDs: a hard link is the same file");
        }
    }

    // The saved tournament is never deleted unless it was read fine and is finished.
    static void SavedStateTests(string temp)
    {
        string folder = Path.Combine(temp, "state");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "tournament.txt");
        var now = new DateTime(2026, 12, 13, 10, 15, 0);
        Tournament saved;
        string keptAs;

        Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.None && saved == null, "no saved file");

        var t = new Tournament();
        t.Start(Images(4));
        t.Choose(true);
        var sw = new StringWriter();
        t.Save(sw);
        File.WriteAllText(path, sw.ToString());
        Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.Resumable && saved != null && saved.MatchesPlayed == 1
              && File.Exists(path), "a saved tournament with matches left is resumable");

        // Held open by another program (a backup tool): left exactly as it is.
        using (new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
            Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.Unreadable && saved == null,
                  "a file another program holds is unreadable");
        Check(File.Exists(path) && File.ReadAllText(path) == sw.ToString(), "an unreadable file is left alone");

        while (t.HasMatch) t.Choose(true);
        sw = new StringWriter();
        t.Save(sw);
        File.WriteAllText(path, sw.ToString());
        Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.Finished, "a finished tournament has nothing to resume");

        // Damaged, or written by a newer version: moved aside, never deleted.
        File.WriteAllText(path, "garbage\n");
        string expected = path + ".unreadable-20261213-101500";
        Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.Damaged && saved == null
              && keptAs == expected && !File.Exists(path) && File.Exists(expected) && File.ReadAllText(expected) == "garbage\n",
              "a damaged file is moved aside");
        File.WriteAllText(path, "RulZImageTournament/2\nround=1\n");
        Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.Damaged && keptAs == expected + "-2"
              && File.Exists(expected) && File.ReadAllText(expected + "-2") == "RulZImageTournament/2\nround=1\n",
              "a newer version's file is moved aside next to an earlier one");

        // Cut short after its header: it loads as a tournament with no images, which the app never saves, so it is
        // damaged (moved aside), not a finished tournament (deleted).
        File.WriteAllText(path, "RulZImageTournament/1\nround=1\n");
        Check(SavedState.Read(path, now, out saved, out keptAs) == SavedStateKind.Damaged && saved == null
              && keptAs == expected + "-3" && File.Exists(expected + "-3"),
              "a save with no images left is moved aside, not deleted");

        Check(SavedState.Read(Path.Combine(folder, "no such folder", "tournament.txt"), now, out saved, out keptAs) == SavedStateKind.None,
              "a save in a folder that doesn't exist is absent");
    }

    static System.Drawing.Bitmap PArgb(int w, int h, Func<int, int, int> argb)
    {
        var bmp = new System.Drawing.Bitmap(w, h, System.Drawing.Imaging.PixelFormat.Format32bppPArgb);
        var bits = bmp.LockBits(new System.Drawing.Rectangle(0, 0, w, h), System.Drawing.Imaging.ImageLockMode.WriteOnly, System.Drawing.Imaging.PixelFormat.Format32bppPArgb);
        try
        {
            var row = new int[w];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++) row[x] = argb(x, y);
                System.Runtime.InteropServices.Marshal.Copy(row, 0, bits.Scan0 + y * bits.Stride, w);
            }
        }
        finally { bmp.UnlockBits(bits); }
        return bmp;
    }

    static int[] Pixels(System.Drawing.Bitmap bmp)
    {
        var bits = bmp.LockBits(new System.Drawing.Rectangle(0, 0, bmp.Width, bmp.Height), System.Drawing.Imaging.ImageLockMode.ReadOnly, System.Drawing.Imaging.PixelFormat.Format32bppPArgb);
        try
        {
            var all = new int[bmp.Width * bmp.Height];
            for (int y = 0; y < bmp.Height; y++)
                System.Runtime.InteropServices.Marshal.Copy(bits.Scan0 + y * bits.Stride, all, y * bmp.Width, bmp.Width);
            return all;
        }
        finally { bmp.UnlockBits(bits); }
    }

    // The halved copies are a 2x2 box average, within 1 per channel of GDI+, and tiny images don't throw.
    static void HalvingTests()
    {
        // 5x3 -> 2x1: the odd last column and row are dropped. Channels 0-3 are B, G, R, A.
        using (var src = PArgb(5, 3, (x, y) => unchecked((int)(uint)((x * 40 + y) << 24 | (x * 10 + y * 3) << 16 | (200 - x * 20) << 8 | (x + y * 100)))))
        using (var half = LoadedImage.Half(src))
        {
            Check(half.Width == 2 && half.Height == 1, "5x3 halves to 2x1 (got " + half.Width + "x" + half.Height + ")");
            int[] got = Pixels(half);
            for (int x = 0; x < 2; x++)
            {
                int[] ch = new int[4];
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++)
                    {
                        int px = x * 2 + dx, py = dy;
                        ch[0] += px + py * 100; ch[1] += 200 - px * 20; ch[2] += px * 10 + py * 3; ch[3] += px * 40 + py;
                    }
                int expected = ((ch[3] + 2) >> 2) << 24 | ((ch[2] + 2) >> 2) << 16 | ((ch[1] + 2) >> 2) << 8 | ((ch[0] + 2) >> 2);
                Check(got[x] == expected, "5x3 pixel " + x + " is the exact 2x2 average (got " + got[x].ToString("X8") + ", want " + expected.ToString("X8") + ")");
            }
        }

        // Random 1000x700: within 1 per channel of the GDI+ result.
        var rnd = new Random(7);
        using (var src = PArgb(1000, 700, (x, y) => { int a = rnd.Next(256); return a << 24 | rnd.Next(a + 1) << 16 | rnd.Next(a + 1) << 8 | rnd.Next(a + 1); }))
        using (var box = LoadedImage.Half(src))
        using (var gdi = LoadedImage.HalfGdi(src))
        {
            Check(box.Width == 500 && box.Height == 350 && gdi.Width == 500 && gdi.Height == 350, "1000x700 halves to 500x350");
            int[] p = Pixels(box), q = Pixels(gdi);
            int worst = 0;
            for (int i = 0; i < p.Length; i++)
                for (int s = 0; s < 32; s += 8) worst = Math.Max(worst, Math.Abs(((p[i] >> s) & 255) - ((q[i] >> s) & 255)));
            Check(worst <= 1, "box halving is within 1 per channel of GDI+ (worst " + worst + ")");
        }

        // Big enough to be shared out over the processors, with an odd last column and row: every pixel the exact average.
        using (var src = PArgb(1803, 1405, (x, y) => rnd.Next(int.MinValue, int.MaxValue)))
        using (var half = LoadedImage.Half(src))
        {
            int[] p = Pixels(src), q = Pixels(half);
            int wrong = 0;
            for (int y = 0; y < 702; y++)
                for (int x = 0; x < 901; x++)
                    for (int s = 0; s < 32; s += 8)
                    {
                        int at = 2 * y * 1803 + 2 * x;
                        int sum = ((p[at] >> s) & 255) + ((p[at + 1] >> s) & 255) + ((p[at + 1803] >> s) & 255) + ((p[at + 1804] >> s) & 255);
                        if (((q[y * 901 + x] >> s) & 255) != (sum + 2) >> 2) wrong++;
                    }
            Check(half.Width == 901 && half.Height == 702 && wrong == 0, "1803x1405 halves to the exact averages (" + wrong + " wrong)");
        }

        // One-pixel-thin images take the GDI+ path and keep working, all the way down.
        using (var wide = PArgb(3000, 1, (x, y) => unchecked((int)0xFF000000) | x))
        using (var wideHalf = LoadedImage.Half(wide))
        using (var tall = PArgb(1, 3000, (x, y) => unchecked((int)0xFF000000) | y))
        using (var tallHalf = LoadedImage.Half(tall))
        {
            Check(wideHalf.Width == 1500 && wideHalf.Height == 1, "3000x1 halves to 1500x1");
            Check(tallHalf.Width == 1 && tallHalf.Height == 1500, "1x3000 halves to 1x1500");
        }

        // A full Load of a 4000x3000 PNG: the mips run down to a longest side of at most 1024.
        string png = Path.Combine(Path.GetTempPath(), "RulZTournamentMips-" + Guid.NewGuid().ToString("N") + ".png");
        try
        {
            using (var big = PArgb(4000, 3000, (x, y) => unchecked((int)0xFF000000) | (x & 255) << 16 | (y & 255) << 8 | ((x + y) & 255)))
                big.Save(png, System.Drawing.Imaging.ImageFormat.Png);
            using (var img = LoadedImage.Load(png))
            {
                Check(img.Error == null && img.Mips.Count == 3, "4000x3000 PNG loads with 3 mips (error: " + img.Error + ", mips: " + img.Mips.Count + ")");
                if (img.Mips.Count > 0)
                {
                    var last = img.Mips[img.Mips.Count - 1];
                    Check(Math.Max(last.Width, last.Height) <= 1024 && last.Width == 1000 && last.Height == 750,
                          "last mip is 1000x750 (got " + last.Width + "x" + last.Height + ")");
                }
            }
        }
        finally { try { File.Delete(png); } catch (IOException) { } catch (UnauthorizedAccessException) { } }
    }

    // A failed settings write is reported instead of swallowed, and the warning comes after three failures in a row.
    static void SettingsSaveTests(string temp)
    {
        var s = new Settings();
        s.Set("theme", "dark");
        string path = Path.Combine(temp, "settings", "settings.ini");
        Check(s.SaveTo(path) && s.SaveError == null && File.ReadAllText(path).Contains("theme=dark"), "settings save into a new folder");
        s.Set("theme", "light");
        using (new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None))
            Check(!s.SaveTo(path) && !string.IsNullOrEmpty(s.SaveError), "a settings file held open by another program: the save reports failure");
        Check(File.ReadAllText(path).Contains("theme=dark"), "the held settings file is left as it was");
        File.SetAttributes(path, FileAttributes.ReadOnly);
        try { Check(!s.SaveTo(path) && !string.IsNullOrEmpty(s.SaveError), "a read-only settings file: the save reports failure"); }
        finally { File.SetAttributes(path, FileAttributes.Normal); }
        Check(s.SaveTo(path) && s.SaveError == null && File.ReadAllText(path).Contains("theme=light"), "a later save works again");

        var f = new SaveFailures();
        Check(!f.Record(false) && !f.Record(false) && f.Record(false) && f.Record(false), "warn from the third failed save in a row");
        Check(!f.Record(true) && f.InARow == 0, "a save that works starts the count again");
        Check(!f.Record(false) && !f.Record(false) && f.Record(false), "three new failures in a row warn again");
    }

    static bool PostToOtherThread(Action run)
    {
        System.Threading.ThreadPool.QueueUserWorkItem(delegate { run(); });
        return true;
    }

    // A launch the running copy didn't answer runs only if that copy is gone: while it still holds the lock (its
    // window busy), a second window would write the same tournament.txt. Each "copy" is a thread here, since
    // the lock belongs to the thread that took it.
    static void BecomeFirstTests()
    {
        string folder = Path.Combine(Path.GetTempPath(), "tourney-first-" + Guid.NewGuid().ToString("N"));

        var release = new System.Threading.ManualResetEventSlim(false);
        var taken = new System.Threading.ManualResetEventSlim(false);
        bool firstWasFirst = false;
        var running = new System.Threading.Thread(() =>
        {
            using (var first = new SingleInstance(folder))
            {
                firstWasFirst = first.IsFirst;
                taken.Set();
                release.Wait();
            }
        });
        running.Start();
        taken.Wait();
        using (var later = new SingleInstance(folder))
        {
            Check(firstWasFirst && !later.IsFirst, "the first copy holds the lock");
            Check(!later.TryBecomeFirst(0), "a launch doesn't run while the first copy is still running");
            // The first copy finishes closing while the launch waits: the launch runs.
            var closing = new System.Threading.Timer(_ => release.Set(), null, 300, System.Threading.Timeout.Infinite);
            Check(later.TryBecomeFirst(10000) && later.IsFirst, "a launch runs once a closing first copy has ended");
            GC.KeepAlive(closing);
        }
        running.Join();

        // The first copy ends without releasing the lock (a crash): the launch takes over.
        taken.Reset();
        SingleInstance leaked = null; // kept referenced, so its lock isn't closed by the finalizer
        var crashed = new System.Threading.Thread(() =>
        {
            leaked = new SingleInstance(folder); // never disposed: the thread ends holding it
            taken.Set();
        });
        crashed.Start();
        taken.Wait();
        crashed.Join();
        using (var later = new SingleInstance(folder))
        {
            Check(!later.IsFirst, "the crashed copy's lock still exists");
            // Not 0: Join can return a moment before Windows has ended the thread and given up its lock.
            Check(later.TryBecomeFirst(10000) && later.IsFirst, "a launch runs once the first copy is gone");
        }
        GC.KeepAlive(leaked);
    }

    // Holds a lock with the given security on its own thread (the lock belongs to the thread that took it) until
    // release is set; created says whether it made the lock itself.
    static System.Threading.Thread HoldLock(string mutexName, System.Security.AccessControl.MutexSecurity security,
        System.Threading.ManualResetEventSlim release, out bool created)
    {
        var taken = new System.Threading.ManualResetEventSlim(false);
        bool made = false;
        var holder = new System.Threading.Thread(() =>
        {
            using (var m = new System.Threading.Mutex(true, mutexName, out made, security))
            {
                taken.Set();
                release.Wait();
                if (made) m.ReleaseMutex();
            }
        });
        holder.Start();
        taken.Wait();
        created = made;
        return holder;
    }

    // A copy running as administrator created the lock with a security that left the normal user out: a normal
    // launch couldn't wait for it and ran a second window when the hand-off failed. The lock now lets the user
    // wait on it and release it, and one this copy can't open at all counts as taken.
    // A later launch, on a thread of its own as it would be a process of its own: the lock belongs to a thread, so on the
    // running copy's thread a launch took it when the listener needed over a second to start, and gave up.
    static bool LaterLaunch(string name, string path)
    {
        bool taken = false;
        var launch = new System.Threading.Thread(() =>
        {
            using (var later = new SingleInstance(@"Local\" + name, name)) taken = later.SendToFirst(new[] { path });
        });
        launch.Start();
        launch.Join();
        return taken;
    }

    // A launch started with RULZ_BACKGROUND tells the running copy so (it then doesn't bring its window forward); a
    // launch without it doesn't, whatever the running copy's own environment says.
    static void LaunchFlagTests()
    {
        string name = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
        using (var first = new SingleInstance(@"Local\" + name, name))
        {
            var seen = new List<string>();
            // The copy starts to listen late (a busy PC): a launch goes on trying as long as that copy holds the lock.
            new System.Threading.Thread(() =>
            {
                System.Threading.Thread.Sleep(1500);
                first.Listen((paths, background) => { seen.Add(Path.GetFileName(paths[0]) + ":" + background); return true; });
            }) { IsBackground = true }.Start();
            string old = Environment.GetEnvironmentVariable("RULZ_BACKGROUND");
            try
            {
                Environment.SetEnvironmentVariable("RULZ_BACKGROUND", "1");
                Check(LaterLaunch(name, "a"), "a background launch is taken by the running copy");
                Environment.SetEnvironmentVariable("RULZ_BACKGROUND", null);
                Check(LaterLaunch(name, "b"), "a normal launch is taken by the running copy");
            }
            finally { Environment.SetEnvironmentVariable("RULZ_BACKGROUND", old); }
            Check(seen.Count == 2 && seen[0] == "a:True" && seen[1] == "b:False", "the running copy hears whether each launch was a background one (" + string.Join(",", seen) + ")");
        }
    }

    // A running copy from before the background bit (1.7 and older) hangs up on a flagged message. The background launch
    // then sends once more without the flag, so the old copy takes the paths instead of the launch waiting for it to end
    // and saying it isn't responding. A copy that understands the flag and turns the launch away says so (Declined), and
    // is not asked again.
    static void OldCopyTests()
    {
        // Many times: the old copy's hang-up must be seen on every run, not only when the timing happens to suit.
        for (int round = 0; round < 20; round++)
        {
            string name = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
            using (var first = new SingleInstance(@"Local\" + name, name))
            {
                var lengths = new List<int>();
                // As 1.7's Serve: a length over 16 MB is turned away without an answer; otherwise the paths are taken.
                var server = new System.Threading.Thread(() =>
                {
                    for (int i = 0; i < 2; i++)
                    {
                        using (var pipe = new System.IO.Pipes.NamedPipeServerStream(name, System.IO.Pipes.PipeDirection.InOut, 1))
                        {
                            pipe.WaitForConnection();
                            var size = new byte[4];
                            int got = 0;
                            while (got < 4) { int n = pipe.Read(size, got, 4 - got); if (n <= 0) break; got += n; }
                            int length = BitConverter.ToInt32(size, 0);
                            lock (lengths) lengths.Add(length);
                            if (length < 0 || length > (1 << 24)) continue;
                            var data = new byte[length];
                            got = 0;
                            while (got < length) { int n = pipe.Read(data, got, length - got); if (n <= 0) break; got += n; }
                            pipe.WriteByte(1);
                            pipe.Flush();
                            pipe.WaitForPipeDrain();
                            return;
                        }
                    }
                }) { IsBackground = true };
                server.Start();
                string old = Environment.GetEnvironmentVariable("RULZ_BACKGROUND");
                bool taken;
                try
                {
                    Environment.SetEnvironmentVariable("RULZ_BACKGROUND", "1");
                    taken = LaterLaunch(name, "a");
                }
                finally { Environment.SetEnvironmentVariable("RULZ_BACKGROUND", old); }
                server.Join(5000);
                Check(taken, "an old running copy takes a background launch after all (round " + round + ")");
                lock (lengths)
                    Check(lengths.Count == 2 && (lengths[0] & (1 << 30)) != 0 && (lengths[1] & (1 << 30)) == 0,
                        "first with the flag, then once without it (" + string.Join(",", lengths) + ")");
            }
        }

        // As 1.8.0 refusing, or a copy that took the paths and whose answer was lost: it reads the whole message and
        // hangs up without an answer. Never sent again (the paths could be taken twice, or the window come forward).
        string name3 = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
        using (var first = new SingleInstance(@"Local\" + name3, name3))
        {
            int messages = 0;
            var server = new System.Threading.Thread(() =>
            {
                for (int i = 0; i < 2; i++)
                {
                    using (var pipe = new System.IO.Pipes.NamedPipeServerStream(name3, System.IO.Pipes.PipeDirection.InOut, 1))
                    {
                        pipe.WaitForConnection();
                        var size = new byte[4];
                        int got = 0;
                        while (got < 4) { int n = pipe.Read(size, got, 4 - got); if (n <= 0) break; got += n; }
                        int length = BitConverter.ToInt32(size, 0) & ~(1 << 30);
                        var data = new byte[length];
                        got = 0;
                        while (got < length) { int n = pipe.Read(data, got, length - got); if (n <= 0) break; got += n; }
                        System.Threading.Interlocked.Increment(ref messages);
                    }
                }
            }) { IsBackground = true };
            server.Start();
            string old = Environment.GetEnvironmentVariable("RULZ_BACKGROUND");
            bool taken;
            try
            {
                Environment.SetEnvironmentVariable("RULZ_BACKGROUND", "1");
                taken = LaterLaunch(name3, "c");
            }
            finally { Environment.SetEnvironmentVariable("RULZ_BACKGROUND", old); }
            System.Threading.Thread.Sleep(500); // a second message, if one were sent, would have arrived by now
            Check(!taken && messages == 1, "silence after the paths were read is not sent again (" + messages + ")");
        }

        string name2 = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
        using (var first = new SingleInstance(@"Local\" + name2, name2))
        {
            int asked = 0;
            first.Listen((paths, background) => { System.Threading.Interlocked.Increment(ref asked); return false; });
            string old = Environment.GetEnvironmentVariable("RULZ_BACKGROUND");
            bool taken;
            try
            {
                Environment.SetEnvironmentVariable("RULZ_BACKGROUND", "1");
                taken = LaterLaunch(name2, "b");
            }
            finally { Environment.SetEnvironmentVariable("RULZ_BACKGROUND", old); }
            Check(!taken && asked == 1, "a copy that turns a background launch away is asked once (" + asked + ")");
        }
    }

    // Each launch keeps its own background flag through the inbox: queued ones are delivered together and bring the
    // window forward if any was a normal launch; later ones carry their own.
    static void InboxFlagTests()
    {
        var inbox = new LaunchInbox(1000);
        inbox.Receive(new[] { "a" }, true);
        inbox.Receive(new[] { "b" }, true);
        var got = new List<string>();
        inbox.SetReady(run => { run(); return true; }, (p, bg) => { got.Add("late:" + p[0] + ":" + bg); return true; },
            (p, bg) => { got.Add("queued:" + string.Join("", p) + ":" + bg); return true; });
        Check(inbox.Receive(new[] { "c" }, false) && inbox.Receive(new[] { "d" }, true), "launches after ready are taken");
        Check(string.Join(",", got) == "queued:ab:True,late:c:False,late:d:True", "queued background launches stay quiet, later ones keep their own flag (" + string.Join(",", got) + ")");

        inbox = new LaunchInbox(1000);
        inbox.Receive(new[] { "a" }, true);
        inbox.Receive(new[] { "b" }, false);
        inbox.Receive(new[] { "c" }, true);
        got.Clear();
        inbox.SetReady(run => { run(); return true; }, (p, bg) => true, (p, bg) => { got.Add(string.Join("", p) + ":" + bg); return true; });
        Check(string.Join(",", got) == "abc:False", "one normal launch among the queued ones brings the window forward (" + string.Join(",", got) + ")");

        inbox = new LaunchInbox(1000);
        inbox.Preload(new[] { "x" });
        inbox.Receive(new[] { "a" }, true);
        got.Clear();
        inbox.SetReady(run => { run(); return true; }, (p, bg) => true, (p, bg) => { got.Add(string.Join("", p) + ":" + bg); return true; });
        Check(string.Join(",", got) == "xa:False", "preloaded paths, whose launch is unknown, count as normal (" + string.Join(",", got) + ")");
    }

    static void LockSecurityTests()
    {
        var me = System.Security.Principal.WindowsIdentity.GetCurrent().User;
        const System.Security.AccessControl.MutexRights syncModify =
            System.Security.AccessControl.MutexRights.Synchronize | System.Security.AccessControl.MutexRights.Modify;

        // (a) The lock grants this user Synchronize and Modify.
        string name = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
        using (var first = new SingleInstance(@"Local\" + name, name))
        {
            bool granted = false;
            if (first.IsFirst && first.Lock != null)
                foreach (System.Security.AccessControl.MutexAccessRule rule in first.Lock.GetAccessControl()
                             .GetAccessRules(true, false, typeof(System.Security.Principal.SecurityIdentifier)))
                    if (rule.AccessControlType == System.Security.AccessControl.AccessControlType.Allow && rule.IdentityReference.Equals(me)
                        && (rule.MutexRights & syncModify) == syncModify)
                        granted = true;
            Check(first.IsFirst && granted, "the lock grants the current user Synchronize and Modify");
        }

        // (b) Held by a copy whose lock has no rule for this user (as an administrator's used to): taken, and
        // waiting gives up after the time given.
        name = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
        string full = @"Local\" + name;
        var others = new System.Security.AccessControl.MutexSecurity();
        others.AddAccessRule(new System.Security.AccessControl.MutexAccessRule(
            new System.Security.Principal.SecurityIdentifier(System.Security.Principal.WellKnownSidType.LocalSystemSid, null),
            System.Security.AccessControl.MutexRights.FullControl, System.Security.AccessControl.AccessControlType.Allow));
        var release = new System.Threading.ManualResetEventSlim(false);
        bool created;
        var holder = HoldLock(full, others, release, out created);
        bool denied = false;
        try { System.Threading.Mutex.OpenExisting(full, System.Security.AccessControl.MutexRights.Synchronize).Dispose(); }
        catch (UnauthorizedAccessException) { denied = true; }
        Check(created && denied, "test setup: a lock this user may not open");
        var later = new SingleInstance(full, name);
        try
        {
            Check(!later.IsFirst, "an unreachable lock counts as taken");
            var watch = System.Diagnostics.Stopwatch.StartNew();
            bool became = later.TryBecomeFirst(300);
            long ms = watch.ElapsedMilliseconds;
            Check(!became && ms >= 250 && ms < 1500, "an unreachable lock: waiting gives up after the time given (" + ms + " ms)");
            Check(!later.TryBecomeFirst(0) && !later.IsFirst, "an unreachable lock: a single try fails");
            release.Set();
            holder.Join();
            Check(later.TryBecomeFirst(2000) && later.IsFirst, "an unreachable lock: taken over once its holder has ended");
        }
        finally { release.Set(); later.Dispose(); }

        // (c) Held by a copy whose lock lets this user only wait (Synchronize): opened and waited on; Dispose
        // can't release it and mustn't throw.
        name = "RulZTournamentTest." + Guid.NewGuid().ToString("N");
        full = @"Local\" + name;
        var waitOnly = new System.Security.AccessControl.MutexSecurity();
        waitOnly.AddAccessRule(new System.Security.AccessControl.MutexAccessRule(me,
            System.Security.AccessControl.MutexRights.Synchronize, System.Security.AccessControl.AccessControlType.Allow));
        release = new System.Threading.ManualResetEventSlim(false);
        holder = HoldLock(full, waitOnly, release, out created);
        later = new SingleInstance(full, name);
        try
        {
            Check(created && !later.IsFirst && later.Lock != null, "a lock this user may only wait on is opened");
            Check(!later.TryBecomeFirst(300), "a wait-only lock: no run while it is held");
            release.Set();
            Check(later.TryBecomeFirst(5000) && later.IsFirst, "a wait-only lock: taken once the holder releases it");
            holder.Join();
        }
        finally { release.Set(); }
        bool threw = false;
        try { later.Dispose(); }
        catch (Exception ex) { threw = true; Console.WriteLine("  " + ex.GetType().Name + ": " + ex.Message); }
        Check(!threw, "a wait-only lock: Dispose doesn't throw");
    }

    // launches.txt: launches queued before the window is shown survive the app ending before it is.
    static void QueuedLaunchTests(string temp)
    {
        string folder = Path.Combine(temp, "launches");
        string file = Path.Combine(folder, "launches.txt");
        string a = Path.Combine(temp, "pics", "a.jpg"), b = Path.Combine(temp, "pics", "b.jpg"), c = Path.Combine(temp, "pics");

        Check(QueuedLaunches.Read(file) == null, "no launches file: nothing to preload");

        // Queued launches are written (before they are answered) and read back in order.
        var inbox = new LaunchInbox(200, file);
        Check(inbox.Receive(new[] { a }) && inbox.Receive(new[] { b, c }) && inbox.Receive(new string[0]), "queued launches are answered");
        string[] back = QueuedLaunches.Read(file);
        Check(back != null && string.Join("|", back) == string.Join("|", new[] { a, b, c }), "queued launches are on disk");
        var later = new List<string>();
        var queued = new List<string>();
        inbox.SetReady(run => { run(); return true; }, p => { later.AddRange(p); return true; }, p => { queued.AddRange(p); return true; });
        Check(string.Join("|", queued) == string.Join("|", new[] { a, b, c }) && later.Count == 0, "queued launches go to addQueued");
        Check(inbox.Receive(new[] { a }) && later.Count == 1 && string.Join("|", QueuedLaunches.Read(file)) == string.Join("|", new[] { a, b, c }),
              "launches after the window is shown aren't written");

        // A line cut short, damaged or relative lines are left out; a write after a cut-off line starts a new line.
        File.WriteAllText(file, a + "\r\nrelative\\x.jpg\r\nC:\r\nC:\\bad\0name.jpg\r\nC:\\bad|name.jpg\r\n" + c.Substring(0, c.Length - 2));
        back = QueuedLaunches.Read(file);
        Check(back != null && back.Length == 1 && back[0] == a, "only usable, complete lines are read (got " + (back == null ? "null" : string.Join("|", back)) + ")");
        Check(QueuedLaunches.Append(file, new[] { b }), "append after a cut-off line");
        back = QueuedLaunches.Read(file);
        Check(back != null && string.Join("|", back) == a + "|" + b, "an append after a cut-off line isn't glued to it");

        // Preloaded paths reach the window like queued launches; a file with nothing usable still does (so it is deleted).
        inbox = new LaunchInbox(200);
        inbox.Preload(QueuedLaunches.Read(file));
        queued.Clear();
        inbox.SetReady(run => { run(); return true; }, p => true, p => { queued.AddRange(p); return true; });
        Check(string.Join("|", queued) == a + "|" + b, "preloaded launches reach the window");
        inbox = new LaunchInbox(200);
        inbox.Preload(new string[0]);
        int calls = 0;
        inbox.SetReady(run => { run(); return true; }, p => true, p => { calls++; return true; });
        Check(calls == 1, "a launches file with nothing usable still reaches the window");
        inbox = new LaunchInbox(200);
        inbox.Preload(null);
        calls = 0;
        inbox.SetReady(run => { run(); return true; }, p => true, p => { calls++; return true; });
        Check(calls == 0, "no launches file: nothing reaches the window");

        Check(QueuedLaunches.Delete(file) && !File.Exists(file) && QueuedLaunches.Delete(file), "launches file deleted (twice is fine)");
    }

    // picks.txt: picks written ahead of their file work, pruned once saved, applied on resume if they weren't.
    static void PickJournalTests(string temp)
    {
        string file = Path.Combine(temp, "journal", "picks.txt");
        Func<int, bool, string, string, PickEntry> entry = (played, keepLeft, l, r) =>
            new PickEntry { Tournament = 7, Played = played, KeepLeft = keepLeft, Left = l, Right = r };

        // Parsing: a line cut short (and one missing its final ".") is ignored.
        string l0 = PickJournal.Format(entry(0, true, @"C:\p\1.jpg", @"C:\p\2.jpg"));
        string l1 = PickJournal.Format(entry(1, false, @"C:\p\3.jpg", @"C:\p\4.jpg"));
        Check(l0 == "7\t0\t1\tC:\\p\\1.jpg\tC:\\p\\2.jpg\t.", "journal line format");
        var parsed = PickJournal.Parse(l0 + "\r\n" + l1 + "\r\n" + "2\t0\tC:\\p\\5.jpg\tC:\\p\\6.jpg\r\n" + l1.Substring(0, 12));
        Check(parsed.Count == 2 && parsed[0].Played == 0 && parsed[0].KeepLeft && parsed[0].Right == @"C:\p\2.jpg"
              && parsed[1].Played == 1 && !parsed[1].KeepLeft && parsed[1].Left == @"C:\p\3.jpg", "journal parse skips cut-off lines");
        Check(PickJournal.Parse(l1 + "\r\n" + l0).Count == 1, "a last line without a line break is ignored");
        Check(PickJournal.Format(entry(0, true, "C:\\a\tb.jpg", "C:\\c.jpg")) == null && !PickJournal.Append(file, entry(0, true, "a\nb", "c")),
              "a path with a tab or line break isn't written");

        // The resume check: "gone" only when Windows says the file isn't there; an unreachable folder can't tell.
        Directory.CreateDirectory(Path.GetDirectoryName(file));
        string present = Path.Combine(temp, "journal", "present.jpg");
        File.WriteAllText(present, "x");
        Check(PickJournal.FileExists(present), "FileExists: a file that is there");
        Check(!PickJournal.FileExists(Path.Combine(temp, "journal", "absent.jpg")), "FileExists: a file that is gone");
        bool unreachableThrew = false;
        try { PickJournal.FileExists(Path.Combine(temp, "no-such-folder", "x.jpg")); }
        catch (IOException) { unreachableThrew = true; }
        Check(unreachableThrew, "FileExists: a folder that can't be reached doesn't count as gone");
        var offline = new Tournament();
        offline.Start(new[] { present, Path.Combine(temp, "no-such-folder", "loser.jpg") });
        offline.Id = 7;
        bool offlineKeepLeft = offline.Left == present; // the unreachable image is the loser
        Check(PickJournal.Reconcile(offline, new[] { entry(0, offlineKeepLeft, offline.Left, offline.Right) }, PickJournal.FileExists) == 0
              && offline.MatchesPlayed == 0, "a loser on an unreachable drive isn't treated as handled");

        // Appending after a cut-off line, reading back, pruning.
        File.WriteAllText(file, l0 + "\r\n" + l1.Substring(0, 9));
        Check(PickJournal.Append(file, entry(1, false, @"C:\p\3.jpg", @"C:\p\4.jpg")), "journal append");
        var read = PickJournal.Read(file);
        Check(read.Count == 2 && read[1].Played == 1 && read[1].Left == @"C:\p\3.jpg", "an append after a cut-off line is read back");
        foreach (int p in new[] { 2, 2, 3 }) PickJournal.Append(file, entry(p, true, "L" + p, "R" + p));
        PickJournal.Prune(file, 7, 2);
        read = PickJournal.Read(file);
        Check(string.Join(",", read.Select(e => e.Played)) == "2,2,3", "pruning keeps the picks not yet saved (got " + string.Join(",", read.Select(e => e.Played)) + ")");
        PickJournal.Prune(file, 7, 2);
        Check(PickJournal.Read(file).Count == 3, "pruning again changes nothing");
        PickJournal.Prune(file, 7, 4);
        Check(!File.Exists(file) && PickJournal.Read(file).Count == 0, "pruning every pick deletes the journal");
        PickJournal.Prune(file, 7, 0); // no file: nothing happens
        Check(PickJournal.Append(file, entry(0, true, "a", "b")) && PickJournal.Delete(file) && !File.Exists(file) && PickJournal.Delete(file),
              "journal delete (twice is fine)");

        // Reconcile, on a tournament loaded the way resuming loads it.
        Func<Tournament> saved = () =>
        {
            var s = new Tournament();
            s.Start(new[] { @"C:\p\1.jpg", @"C:\p\2.jpg", @"C:\p\3.jpg", @"C:\p\4.jpg" });
            var sw = new StringWriter();
            s.Save(sw);
            var loaded = Tournament.Load(new StringReader(sw.ToString()));
            loaded.Id = 7;
            return loaded;
        };
        Func<string[], Func<string, bool>> existing = gone => p => !gone.Contains(p, StringComparer.OrdinalIgnoreCase);
        var pick0 = entry(0, true, @"C:\p\1.jpg", @"C:\p\2.jpg");   // 1 beats 2
        var pick1 = entry(1, false, @"C:\p\3.jpg", @"C:\p\4.jpg");  // 4 beats 3

        var t = saved();
        Check(PickJournal.Reconcile(t, new[] { pick0 }, existing(new[] { @"C:\p\2.jpg" })) == 1 && t.MatchesPlayed == 1
              && t.Left == @"C:\p\3.jpg" && !t.Contains(@"C:\p\2.jpg"), "a pick whose loser is gone and winner there is applied");
        t = saved();
        Check(PickJournal.Reconcile(t, new[] { pick0 }, existing(new string[0])) == 0 && t.MatchesPlayed == 0,
              "a pick whose loser is still there (undone, or never done) isn't applied");
        t = saved();
        Check(PickJournal.Reconcile(t, new[] { pick0 }, existing(new[] { @"C:\p\1.jpg", @"C:\p\2.jpg" })) == 0 && t.MatchesPlayed == 0,
              "a pick whose winner is gone too (drive offline) is skipped");
        t = saved();
        Check(PickJournal.Reconcile(t, new[] { entry(1, true, @"C:\p\1.jpg", @"C:\p\2.jpg"), entry(0, true, @"C:\p\1.jpg", @"C:\p\3.jpg") },
                  existing(new[] { @"C:\p\2.jpg", @"C:\p\3.jpg" })) == 0 && t.MatchesPlayed == 0,
              "a pick whose number or pair doesn't match is skipped");
        t = saved();
        Check(PickJournal.Reconcile(t, new[] { entry(0, true, @"c:\P\1.JPG", @"C:\p\2.jpg") }, existing(new[] { @"C:\p\2.jpg" })) == 1,
              "the pair is compared ignoring case");
        t = saved();
        Check(PickJournal.Reconcile(t, new[] { pick0, pick1 }, existing(new[] { @"C:\p\2.jpg", @"C:\p\3.jpg" })) == 2 && t.MatchesPlayed == 2
              && t.Left == @"C:\p\1.jpg" && t.Right == @"C:\p\4.jpg", "two picks in a row are both applied");
        // A pick undone (its image moved back) and then made the other way: only the second applies.
        t = saved();
        Check(PickJournal.Reconcile(t, new[] { pick0, entry(0, false, @"C:\p\1.jpg", @"C:\p\2.jpg") }, existing(new[] { @"C:\p\1.jpg" })) == 1
              && t.MatchesPlayed == 1 && t.Contains(@"C:\p\2.jpg") && !t.Contains(@"C:\p\1.jpg"), "an undone pick then made the other way");

        // Another tournament's lines (an abandoned or replaced one with the same first pair) never apply, and the
        // first save of this one prunes them.
        t = saved();
        var other = new PickEntry { Tournament = 8, Played = 0, KeepLeft = true, Left = @"C:\p\1.jpg", Right = @"C:\p\2.jpg" };
        Check(PickJournal.Reconcile(t, new[] { other }, existing(new[] { @"C:\p\2.jpg" })) == 0 && t.MatchesPlayed == 0,
              "a line of another tournament isn't applied");
        PickJournal.Append(file, other);
        PickJournal.Append(file, entry(0, true, "a", "b"));
        PickJournal.Prune(file, 7, 0);
        read = PickJournal.Read(file);
        Check(read.Count == 1 && read[0].Tournament == 7, "pruning drops another tournament's lines");
        PickJournal.Delete(file);
        // The id is saved and read back; a file without one (older versions) gets a fresh one; a new start, too.
        var withId = new Tournament();
        withId.Start(new[] { "a", "b", "c" });
        var idText = new StringWriter();
        withId.Save(idText);
        Check(Tournament.Load(new StringReader(idText.ToString())).Id == withId.Id, "the tournament id survives a save and load");
        string noId = string.Join("\r\n", idText.ToString().Split(new[] { "\r\n" }, StringSplitOptions.None).Where(x => !x.StartsWith("id=")));
        var oldFile = Tournament.Load(new StringReader(noId));
        Check(oldFile != null && oldFile.Id > 0 && oldFile.MatchesPlayed == 0, "a save without an id still loads");
        Check(Tournament.Load(new StringReader(noId)).Id == oldFile.Id, "a save without an id gets the same id every time it loads");
        int before = withId.Id;
        withId.Start(new[] { "a", "b" });
        Check(withId.Id != before && withId.Clone().Id == withId.Id, "a new start gets a new id; a clone keeps it");

        // Junk never throws.
        bool threw = false;
        try
        {
            var rnd = new Random(5);
            for (int i = 0; i < 200; i++)
            {
                const string alphabet = "0123456789\t\r\n.ab\\:|\0";
                var chars = new char[rnd.Next(0, 80)];
                for (int k = 0; k < chars.Length; k++) chars[k] = alphabet[rnd.Next(alphabet.Length)];
                var junk = PickJournal.Parse(new string(chars));
                PickJournal.Reconcile(saved(), junk, p => rnd.Next(2) == 0);
            }
            PickJournal.Parse((string)null);
            PickJournal.Parse("-1\t1\ta\tb\t.\r\n99999999999\t1\ta\tb\t.\r\n0\t2\ta\tb\t.\r\n0\t1\t\tb\t.\r\n");
            Check(PickJournal.Parse("-1\t1\ta\tb\t.\r\n99999999999\t1\ta\tb\t.\r\n0\t2\ta\tb\t.\r\n0\t1\t\tb\t.\r\n").Count == 0, "bad journal lines are ignored");
            PickJournal.Reconcile(null, new[] { pick0 }, p => true);
            PickJournal.Reconcile(saved(), null, p => true);
            PickJournal.Reconcile(saved(), new PickEntry[] { null, pick0 }, p => { throw new IOException("offline"); });
            var empty = new Tournament();
            PickJournal.Reconcile(empty, new[] { pick0 }, p => false);
            File.WriteAllBytes(file, new byte[] { 0, 255, 10, 9, 46, 13, 10 });
            PickJournal.Read(file);
            PickJournal.Prune(file, 7, 0);
        }
        catch (Exception ex) { threw = true; Console.WriteLine("  " + ex.GetType().Name + ": " + ex.Message); }
        Check(!threw, "a junk journal never throws");
    }

    // Paths from later launches: either the window adds them and the launch is told so, or the launch hears
    // nothing (and runs itself) and the window never adds them. Short holds stand in for the real 50 seconds.
    static void LaunchInboxTests()
    {
        const int hold = 200;

        // Before the window is ready: queued, taken at once, and handed over once, together, when it is.
        var inbox = new LaunchInbox(hold);
        var added = new List<string>();
        int adds = 0;
        Check(inbox.Receive(new[] { "a" }) && inbox.Receive(new[] { "b", "c" }) && inbox.Receive(new string[0]),
              "launches before the window is ready are taken at once");
        inbox.SetReady(run => { run(); return true; }, p => { adds++; added.AddRange(p); return true; });
        Check(adds == 1 && string.Join(",", added) == "a,b,c", "queued paths reach the window once, when it is ready (got " + adds + " adds: " + string.Join(",", added) + ")");
        Check(inbox.Receive(new[] { "d" }) && adds == 2 && added.Last() == "d", "after ready, the window adds the paths and the launch is told so");

        // A launch with no paths before ready still reaches the window (it comes to the front).
        inbox = new LaunchInbox(hold);
        adds = 0;
        inbox.Receive(new string[0]);
        inbox.SetReady(run => { run(); return true; }, p => { adds++; return true; });
        Check(adds == 1, "a launch without paths before ready still brings the window forward");
        inbox = new LaunchInbox(hold);
        adds = 0;
        inbox.SetReady(run => { run(); return true; }, p => { adds++; return true; });
        Check(adds == 0, "nothing queued: nothing is posted when ready");

        // The UI never runs it: abandoned after the hold, not accepted; running it later adds nothing.
        inbox = new LaunchInbox(hold);
        Action posted = null;
        adds = 0;
        inbox.SetReady(run => { posted = run; return true; }, p => { adds++; return true; });
        var watch = System.Diagnostics.Stopwatch.StartNew();
        bool accepted = inbox.Receive(new[] { "x" });
        Check(!accepted && watch.ElapsedMilliseconds >= hold - 20, "a busy window: abandoned after the hold, not accepted (" + watch.ElapsedMilliseconds + " ms)");
        Check(posted != null, "the handoff was posted");
        if (posted != null) posted();
        Check(adds == 0, "running an abandoned handoff later doesn't add the paths");

        // The window refuses (closing): not accepted. It takes them: accepted.
        inbox = new LaunchInbox(hold);
        inbox.SetReady(PostToOtherThread, p => false);
        Check(!inbox.Receive(new[] { "x" }), "a closing window: not accepted");
        // A long hold, so a slow thread pool can't fail this; it returns as soon as the window has added them.
        inbox = new LaunchInbox(10000);
        inbox.SetReady(PostToOtherThread, p => true);
        Check(inbox.Receive(new[] { "x" }), "the window took them: accepted");

        // Claimed in time but adding takes longer than the hold: the result is waited for. post returns only once
        // the add has started (so the handoff is claimed), and the add then outlasts the hold.
        inbox = new LaunchInbox(hold);
        var started = new System.Threading.ManualResetEventSlim(false);
        inbox.SetReady(run =>
        {
            new System.Threading.Thread(() => run()) { IsBackground = true }.Start();
            started.Wait();
            return true;
        }, p => { started.Set(); System.Threading.Thread.Sleep(hold * 2); return true; });
        watch = System.Diagnostics.Stopwatch.StartNew();
        Check(inbox.Receive(new[] { "x" }) && watch.ElapsedMilliseconds >= hold, "a claimed handoff is waited for past the hold");

        // The window is gone (posting fails): refused, nothing added.
        inbox = new LaunchInbox(hold);
        adds = 0;
        inbox.SetReady(run => false, p => { adds++; return true; });
        Check(!inbox.Receive(new[] { "x" }) && adds == 0, "posting fails: not accepted");
    }

    // Preloads stop once the cached decodes reach the budget; the arithmetic must not overflow for huge images.
    static void DecodeBudgetTests()
    {
        Check(DecodeBudget.Limit(true) == 1536L * 1024 * 1024 && DecodeBudget.Limit(false) == 400L * 1024 * 1024, "decode budgets");
        var mips = new List<System.Drawing.Size>();
        for (int s = 8192; s >= 1024; s /= 2) mips.Add(new System.Drawing.Size(s, s));
        long big = DecodeBudget.Bytes(mips);
        Check(big > 350000000L && big < 360000000L, "an 8192 x 8192 image with its halved copies is ~350 MB (got " + big + ")");
        Check(DecodeBudget.Bytes(new[] { new System.Drawing.Size(70000, 70000) }) == 19600000000L, "no overflow on huge images");
        Check(DecodeBudget.MayPreload(2 * big, true) && !DecodeBudget.MayPreload(5 * big, true), "64-bit: two big images leave room, five don't");
        Check(!DecodeBudget.MayPreload(2 * big, false), "32-bit: two big images fill the budget");
        Check(DecodeBudget.MayPreload(0, false) && !DecodeBudget.MayPreload(DecodeBudget.Limit(true), true), "budget edges");

        Check(DecodeBudget.Bytes(new long[0], 2) == 0 && DecodeBudget.Bytes(new long[] { 5, 7 }, 0) == 12
              && DecodeBudget.Bytes(new long[] { 5, 7 }, 2) == 26, "a running decode counts as the largest finished one");
        var huge = new List<System.Drawing.Size>();
        for (int s = 11000; ; s /= 2) { huge.Add(new System.Drawing.Size(s, s)); if (s <= 1024) break; }
        long one = DecodeBudget.Bytes(huge);
        Check(DecodeBudget.MayPreload(DecodeBudget.Bytes(new[] { one, one }, 0), true), "two 11000 x 11000 images on screen: the first preload starts");
        Check(!DecodeBudget.MayPreload(DecodeBudget.Bytes(new[] { one, one }, 1), true), "and the second not while the first is running");
    }
}
