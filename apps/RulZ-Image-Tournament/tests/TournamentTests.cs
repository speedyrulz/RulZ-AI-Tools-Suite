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

    static int Main(string[] args)
    {
        if (args.Length == 2 && args[0] == "--exe") return CheckExe(args[1]);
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
            SameFileTests(temp);
            SavedStateTests(temp);
            SettingsSaveTests(temp);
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
            Check(later.TryBecomeFirst(0) && later.IsFirst, "a launch runs once the first copy is gone");
        }
        GC.KeepAlive(leaked);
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
    }
}
