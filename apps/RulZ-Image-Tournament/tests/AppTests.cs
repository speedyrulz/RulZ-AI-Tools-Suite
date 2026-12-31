using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;
using RulZ.ImageTournament;
using Timer = System.Windows.Forms.Timer;
using WpfImaging = System.Windows.Media.Imaging;

// Runs the real window (build.ps1 -Test compiles this with every source file) on its own data folder in %TEMP%, and the
// .bat files. The window opens in the new UI, whose questions are ordinary forms, so a timer can answer them.
static partial class AppTests
{
    const BindingFlags Any = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
    static int _failures;
    static string _temp;
    static readonly List<string> _errors = new List<string>();

    static void Check(bool ok, string what)
    {
        if (!ok) _failures++;
        Console.WriteLine((ok ? "ok:   " : "FAIL: ") + what);
    }

    [STAThread]
    static int Main(string[] args)
    {
        if (args.Length == 2 && args[0] == "--peak") return Peak(args[1]); // LoadMemory's child process
        // Copied as bin\RulZ Image Tournament.exe, this program stands in for the app: it writes down its arguments.
        string record = Environment.GetEnvironmentVariable("RULZ_TEST_RECORD");
        if (!string.IsNullOrEmpty(record)) { File.WriteAllLines(record, args); return 0; }

        _temp = Path.Combine(Path.GetTempPath(), "rulz-app-tests-" + Guid.NewGuid().ToString("N").Substring(0, 8));
        Directory.CreateDirectory(_temp);
        Environment.SetEnvironmentVariable("RULZ_TOURNAMENT_DATA", _temp);
        Environment.SetEnvironmentVariable("RULZ_SEND_DIR", " ");
        Environment.SetEnvironmentVariable("RULZ_BACKGROUND", null);
        AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
        try { return Run(); }
        finally { try { Directory.Delete(_temp, true); } catch (Exception) { } }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int Run()
    {
        Application.EnableVisualStyles();
        Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
        Application.ThreadException += (s, e) => _errors.Add(e.Exception.GetType().Name + ": " + e.Exception.Message);
        WindowsFormsSynchronizationContext.AutoInstall = false;
        SynchronizationContext.SetSynchronizationContext(new WindowsFormsSynchronizationContext());

        foreach (Action test in new Action[] { NestedLosers, LosersSetting, LostDuringScan, LostBeforeTheQuestion, AmpersandInName, UndoAfterAddingTheLoser, UndoWithoutTheLoser, UndoKeepsWhatCameBack, ResumeOnlyClosed, FlipView, FlipKeys, BlindMode, BlindShuffleNotSaved, ImageMenu, ViewSettings, SettingsAreRead, SettingsKey, SettingsBoxes, LaterAndBoth, CrashAfterLater, CrashAfterUndo, UndoNotDone, UndoIntoDeletedFolder, UndoSharesLists, LaterButtons, BlindAfterKeep, ResultsSaved, StandingsShown, WinsTallied, CullOffered, CullInTheWindow, CullNotSaved, CullWhileAdding, CullThenBlind, AbandonWhileAdding,
            MaximizedWhileMinimized, ChampionZoom, StartupScaling, SliderThenEscape, SliderLosesTheMouse, RightClickOnChoice, LoserLine,
            NothingFoundHint, DragDialogByTitle, HugeImage, HalfAnEmoji, SettingsHeldOpen,
            SameDecodedPixels, LoadedAsBefore, FirstPageOnly, LoadMemory, WicDecoding, PicturesDrawnOnce, DrawnAhead, DrawnAheadInTheWindow, PreloadsWithinBudget, FastDrawing, SavedWhilePlaying, ResumedPairReady, MissingInOrder, NoRepeatedLayout, LogoLoadedOnce, SettingsWrittenOnChange, UndoStopsAtDeleted, OldLookFonts, Recycling, FolderDialog,
            ClosedBeforeShown, DismissedResume, UnpluggedDrive, LoserAlreadyGone, MoveToAnotherDrive, UndoDuringAScan, SendNoteCleared, ChampionFileGone, ExplorerByFullPath, ErrorTexts,
            ResumeSaysWhatNoDoes, LoserListByKeys, OldLookNames, SubfoldersHint, ChooseLookByKeys, ImageAreaFocus,
            TabStaysInPanel, HelpScrollsByKeys, OneMatch, OneMatchToResume, NewLookFolderBoxName, ImageMenuByKeys, LongNoticeByKeys, MenusHighlightToTheirEdge,
            LaunchBat, LaunchBatFailedBuild, UninstallBat, InstallBat, InstallBatOtherAlphabet, BuildInBrackets })
        {
            _errors.Clear();
            try { test(); }
            catch (Exception ex)
            {
                if (ex is TargetInvocationException) ex = ex.InnerException;
                Check(false, test.Method.Name + " threw " + ex.GetType().Name + ": " + ex.Message);
            }
            if (_errors.Count > 0) Check(false, test.Method.Name + ": error in the window: " + string.Join(" / ", _errors.Distinct()));
        }
        WindowTests.Run(Check, _temp);
        Console.WriteLine(_failures == 0 ? "All app tests passed." : _failures + " app test failure(s).");
        return _failures == 0 ? 0 : 1;
    }

    // ---------- helpers ----------

    static object Get(object o, string field)
    {
        for (var t = o.GetType(); t != null; t = t.BaseType)
        {
            var f = t.GetField(field, Any);
            if (f != null) return f.GetValue(o);
        }
        throw new MissingFieldException(o.GetType().Name, field);
    }

    static void Set(object o, string field, object value) { o.GetType().GetField(field, Any).SetValue(o, value); }

    static object Call(object o, string method, params object[] args)
    {
        var m = o.GetType().GetMethod(method, Any);
        if (m == null) throw new MissingMethodException(o.GetType().Name, method);
        return m.Invoke(o, args);
    }

    static void Pump(int ms)
    {
        var clock = Stopwatch.StartNew();
        do { Application.DoEvents(); Thread.Sleep(5); } while (clock.ElapsedMilliseconds < ms);
    }

    static bool WaitFor(Func<bool> done)
    {
        var clock = Stopwatch.StartNew();
        while (!done()) { if (clock.ElapsedMilliseconds > 10000) return false; Pump(20); }
        return true;
    }

    static string Folder(params string[] parts)
    {
        string f = Path.Combine(new[] { _temp }.Concat(parts).ToArray());
        Directory.CreateDirectory(f);
        return f;
    }

    static string Picture(string folder, string name)
    {
        string path = Path.Combine(folder, name);
        using (var b = new Bitmap(64, 48))
        using (var f = new FileStream(path, FileMode.Create)) b.Save(f, System.Drawing.Imaging.ImageFormat.Png);
        return path;
    }

    static string DataFile(string name) { return Path.Combine(_temp, "RulZ Image Tournament", name); }

    static MainForm Open(params string[] settings) { return Open(null, settings); }

    static MainForm Open(Action<MainForm> beforeShow, string[] settings)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(DataFile("x")));
        foreach (var f in new[] { "tournament.txt", "picks.txt", "launches.txt" }) File.Delete(DataFile(f));
        File.WriteAllLines(DataFile("settings.ini"), new[] { "theme=dark", "ui=new" }.Concat(settings));
        var form = new MainForm(new string[0]);
        if (beforeShow != null) beforeShow(form);
        form.Show();
        Pump(50);
        return form;
    }

    static void Close(MainForm form) { form.Close(); Pump(20); if (!form.IsDisposed) form.Dispose(); }

    static Tournament T(MainForm form) { return (Tournament)Get(form, "_t"); }

    static void Add(MainForm form, params string[] paths)
    {
        form.AddFromAnotherLaunch(paths, true);
        Check(WaitFor(() => !(bool)Get(form, "_collecting")), "the scan ends");
        WaitFor(() => (bool)Get(form, "_ready") || !T(form).HasMatch);
    }

    static void Pick(MainForm form, bool left)
    {
        Pump(300); // the double-click guard
        int played = T(form).MatchesPlayed;
        Call(form, "Choose", left);
        Check(WaitFor(() => T(form).MatchesPlayed == played + 1 && !(bool)Get(form, "_busy")), "the pick is recorded");
        WaitFor(() => (bool)Get(form, "_ready") || !T(form).HasMatch);
        Pump(20);
    }

    // Runs open (which shows a question) and lets answer deal with the dialog.
    static void WithDialog(Action open, Action<Form> answer)
    {
        bool seen = false;
        using (var timer = new Timer { Interval = 50 })
        {
            timer.Tick += delegate
            {
                var d = Application.OpenForms.Cast<Form>().FirstOrDefault(f => f.GetType().Name == "NewDialog" && f.Visible);
                if (d == null || seen) return;
                seen = true;
                try { answer(d); } finally { if (d.DialogResult == DialogResult.None) d.Close(); }
            };
            timer.Start();
            open();
            WaitFor(() => seen);
        }
        Check(seen, "the question was shown");
    }

    [DllImport("user32.dll")]
    static extern IntPtr SendMessage(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam);

    static void Mouse(Control c, int msg, int buttons, int x, int y) { SendMessage(c.Handle, msg, (IntPtr)buttons, (IntPtr)(y << 16 | x & 0xFFFF)); }

    [DllImport("user32.dll")]
    static extern bool GetKeyboardState(byte[] state);

    [DllImport("user32.dll")]
    static extern bool SetKeyboardState(byte[] state);

    // What Control.MouseButtons says on this thread (WinForms asks for the button's state, not the message's).
    static void LeftButton(bool down)
    {
        var state = new byte[256];
        GetKeyboardState(state);
        state[1] = (byte)(down ? 0x80 : 0);
        SetKeyboardState(state);
    }

    static List<string> Scan(string losers, params string[] paths)
    {
        var m = typeof(MainForm).GetMethod("CollectImages", Any);
        return (List<string>)m.Invoke(null, new object[] { paths, true, losers });
    }

    static string Names(IEnumerable<string> paths, string root) { return string.Join(" ", paths.Select(p => p.Substring(root.Length + 1))); }

    // ---------- the window ----------

    static void NestedLosers()
    {
        string p = Folder("scan");
        Picture(p, "0.png");
        Picture(Folder("scan", "Z"), "1.png");
        Picture(Folder("scan", "A", "Losers"), "2.png");
        Picture(Folder("scan", "A", "Losers", "Round1"), "3.png");
        Picture(Folder("scan", "Rejects"), "4.png");
        Picture(Folder("scan", "Rejects", "Deep"), "5.png");
        Func<string, string> scan = losers => Names(Scan(losers, p), p);
        Check(scan(@"..\Rejects") == @"0.png A\Losers\2.png A\Losers\Round1\3.png Z\1.png", @"..\Rejects is skipped: " + scan(@"..\Rejects"));
        Check(scan(@"Losers\Round1") == @"0.png A\Losers\2.png Rejects\4.png Rejects\Deep\5.png Z\1.png", @"Losers\Round1 is skipped: " + scan(@"Losers\Round1"));
        Check(scan("") == @"0.png Rejects\4.png Rejects\Deep\5.png Z\1.png", "Losers is still skipped: " + scan(""));
        Check(scan(Path.Combine(p, "Rejects")) == @"0.png A\Losers\2.png A\Losers\Round1\3.png Z\1.png", "a full path is still skipped");
        foreach (var here in new[] { ".", "..", @"..\.." }) Check(Scan(here, p).Count == 6, "with losers among the images (" + here + ") nothing is left out");
        string rejects = Path.Combine(p, "Rejects");
        Check(Names(Scan(@"..\Rejects", rejects), p) == @"Rejects\4.png Rejects\Deep\5.png", "the Losers folder itself can be added by name");
        Check(Scan(@"..\Rejects", p, rejects).Count == 6 && Scan(@"..\Rejects", rejects, p).Count == 6, "also along with its parent, in either order");
        Check(Scan(@"..\Rejects", p + "\\").Count == 4, "a trailing backslash changes nothing");
    }

    static void LosersSetting()
    {
        Check(MainForm.LosersFolderFor(@"C:\pics\a.jpg", "D:") == @"D:\", "D: is the root of D");
        Check(MainForm.LosersFolderFor(@"C:\pics\a.jpg", "C:Rejects") == @"C:\Rejects", "C:Rejects is C:\\Rejects, not in the app's current folder");
        Check(MainForm.LosersFolderFor(@"C:\pics\a.jpg", "\"D:\\Rejects\\\"") == @"D:\Rejects", "a quoted full path still works");
        Check(MainForm.LosersFolderFor(@"C:\pics\a.jpg", @"\Rejects") == @"C:\Rejects" && MainForm.LosersFolderFor(@"C:\pics\a.jpg", "") == @"C:\pics\Losers", "the other forms still work");
        var start = typeof(MainForm).GetMethod("BrowseStart", Any);
        Check(start != null && (string)start.Invoke(null, new object[] { "\"D:\\Rejects\"", "last" }) == @"D:\Rejects"
            && (string)start.Invoke(null, new object[] { "a|b<", "last" }) == "last", "Browse opens with a quoted or impossible path in the box");
    }

    static void LostDuringScan()
    {
        string p = Folder("lost");
        var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open();
        Add(form, files);
        Set(form, "_collecting", true); // a scan that has already listed 2.png is running
        Pick(form, true);
        string fresh = Picture(p, "7.png");
        Call(form, "AddFound", new List<string> { files[1], fresh });
        Set(form, "_collecting", false);
        Check(!File.Exists(files[1]) && !T(form).Contains(files[1]), "an image that lost during a scan doesn't come back");
        Check(T(form).Contains(fresh), "the new one is added");
        Close(form);
    }

    // The scan ends while "Abandon the current tournament?" is open, so what it found is looked at again afterwards.
    static void LostBeforeTheQuestion()
    {
        string p = Folder("lostquestion");
        var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
        foreach (bool yes in new[] { true, false })
        {
            var form = Open("loserAction=3");
            Add(form, files);
            Pick(form, true);
            Check(File.Exists(files[1]) && !T(form).Contains(files[1]), "the loser is left in place");
            string fresh = Picture(p, yes ? "7.png" : "8.png");
            form.AddFromAnotherLaunch(files.Concat(new[] { fresh }).ToArray(), true);
            Check((bool)Get(form, "_collecting"), "a scan is running");
            ((Dictionary<string, bool>)Get(form, "_lostInScan"))[files[1]] = false; // as if the pick came during this scan
            WithDialog(() => form.NewTournament(true), d =>
            {
                WaitFor(() => !(bool)Get(form, "_collecting"));
                d.DialogResult = yes ? DialogResult.Yes : DialogResult.No;
            });
            WaitFor(() => !(bool)Get(form, "_collecting") && T(form).Contains(fresh));
            Check(T(form).Contains(fresh) && T(form).Contains(files[1]) == yes,
                "a loser left in place " + (yes ? "joins the new tournament" : "stays out when playing goes on"));
            Close(form);
        }
    }

    static int InkWidth(CompareView view, string name)
    {
        using (var bmp = new Bitmap(1600, 300))
        using (var g = Graphics.FromImage(bmp))
        {
            g.Clear(Color.Black);
            var area = new Rectangle(0, 0, bmp.Width, bmp.Height);
            Call(view, "DrawError", g, LoadedImage.NotLoaded(name), area);
            int min = bmp.Width, max = 0;
            for (int x = 0; x < bmp.Width; x++)
                for (int y = 0; y < bmp.Height; y++)
                    if (bmp.GetPixel(x, y).ToArgb() != Color.Black.ToArgb()) { min = Math.Min(min, x); max = Math.Max(max, x); break; }
            return max - min;
        }
    }

    static void AmpersandInName()
    {
        var form = Open();
        var view = (CompareView)Get(form, "_view");
        int with = InkWidth(view, string.Concat(Enumerable.Repeat("W&", 40)) + ".png"), without = InkWidth(view, new string('W', 40) + ".png");
        Check(without > 100 && with > without * 1.3, "an & in the name of an image that can't be opened is shown: " + with + " against " + without);
        Close(form);
    }

    static void UndoAfterAddingTheLoser()
    {
        string p = Folder("undo");
        var files = Enumerable.Range(1, 4).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open();
        Add(form, files);
        Pick(form, true);
        string moved = Path.Combine(p, "Losers", "2.png");
        Add(form, moved);
        Check(T(form).Contains(moved) && T(form).Remaining == 4, "a loser can be added again from the Losers folder");
        form.Undo();
        Check(WaitFor(() => T(form).MatchesPlayed == 0), "undone");
        Check(File.Exists(files[1]) && !T(form).Contains(moved) && T(form).Remaining == 4, "undo leaves no entry for the file it moved back");
        Check(T(form).Left == files[0] && T(form).Right == files[1], "undo restores the match");
        Close(form);
    }

    // A loser deleted from the Losers folder (or with all of it) used to block every undo.
    static void UndoWithoutTheLoser()
    {
        foreach (bool wholeFolder in new[] { false, true })
        {
            string p = Folder("undogone" + wholeFolder);
            var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
            string losers = Path.Combine(p, "Losers"), gone = Path.Combine(losers, "4.png");
            Func<MainForm, int, bool> undone = (f, played) => WaitFor(() => T(f).MatchesPlayed == played && !(bool)Get(f, "_busy") && (bool)Get(f, "_ready"));
            var form = Open();
            Add(form, files);
            Pick(form, true);
            Pick(form, true);
            string kept = Path.Combine(p, "2.png.kept");
            if (wholeFolder) { File.Move(Path.Combine(losers, "2.png"), kept); Directory.Delete(losers, true); }
            else File.Delete(gone);
            WithDialog(form.Undo, d => d.DialogResult = DialogResult.No);
            Check(WaitFor(() => !(bool)Get(form, "_busy")) && T(form).MatchesPlayed == 2, "Keep the pick changes nothing");
            WithDialog(form.Undo, d => d.DialogResult = DialogResult.Yes);
            Check(undone(form, 1) && !T(form).Contains(files[3]) && T(form).Contains(files[2]) && T(form).Remaining == 4, "the pick is undone without the image that is gone");
            if (wholeFolder) File.Move(kept, files[1]); // the user put this one back
            form.Undo();
            Check(undone(form, 0) && T(form).Left == files[0] && T(form).Right == files[1] && File.Exists(files[1]), "and so is the pick before it");
            Check(!T(form).Contains(files[3]) && T(form).Remaining == 5, "still without it");
            Close(form);
        }
        Check(!MainForm.IsDeleted(Path.Combine(_temp, "x", "..")) && MainForm.IsDeleted(Path.Combine(_temp, "no", "such.png")), "a missing folder on a drive that is there counts as gone");
        string missing = Enumerable.Range('D', 23).Select(c => (char)c + @":\").FirstOrDefault(d => !Directory.Exists(d));
        if (missing != null) Check(!MainForm.IsDeleted(missing + @"Losers\a.png"), "a drive that isn't there doesn't");
    }

    // An image put back after an undo without it stays in when an older pick is undone.
    static void UndoKeepsWhatCameBack()
    {
        string p = Folder("cameback");
        var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open();
        Add(form, files);
        Pick(form, true);
        Pick(form, true);
        File.Delete(Path.Combine(p, "Losers", "4.png"));
        WithDialog(form.Undo, d => d.DialogResult = DialogResult.Yes);
        Check(WaitFor(() => T(form).MatchesPlayed == 1 && !(bool)Get(form, "_busy")), "undone without it");
        Picture(p, "4.png");
        Add(form, files[3]);
        form.Undo();
        Check(WaitFor(() => T(form).MatchesPlayed == 0 && !(bool)Get(form, "_busy")) && T(form).Contains(files[3]), "an image that is back stays in");
        ((HashSet<string>)Get(form, "_undoneWithout")).Add(files[5]);
        form.NewTournament(false);
        Check(((HashSet<string>)Get(form, "_undoneWithout")).Count == 0, "a new tournament starts without what was undone before");
        Close(form);
    }

    // Esc, the close button and Alt+F4 on "Resume your previous tournament?" used to delete it, as Start over does.
    static void ResumeOnlyClosed()
    {
        string p = Folder("onlyclosed");
        var files = Enumerable.Range(1, 4).Select(i => Picture(p, i + ".png")).ToArray();
        var ways = new Dictionary<string, Action<Form>>
        {
            { "Esc", d => Call(d, "ProcessDialogKey", Keys.Escape) },
            { "the close button", d => ((Button)Get(d, "_close")).PerformClick() },
            { "Alt+F4", d => d.Close() },
        };
        foreach (var way in ways)
        {
            var form = Open();
            var t = new Tournament();
            t.Start(files);
            using (var w = new StreamWriter(DataFile("tournament.txt"))) t.Save(w);
            File.WriteAllText(DataFile("picks.txt"), "kept\r\n");
            string before = File.ReadAllText(DataFile("tournament.txt"));
            WithDialog(() => Call(form, "OfferResume"), way.Value);
            Pump(50);
            Check(File.Exists(DataFile("tournament.txt")) && File.ReadAllText(DataFile("tournament.txt")) == before && File.Exists(DataFile("picks.txt")),
                way.Key + " keeps the saved tournament");
            Check(T(form).IsEmpty && !(bool)Get(form, "_resuming"), "and the window is ready for images");
            bool asked = false;
            WithDialog(() => form.AddFromAnotherLaunch(files, true), d => { asked = d.Text.StartsWith("Start a new tournament"); d.DialogResult = DialogResult.No; });
            Check(asked && T(form).IsEmpty, "which ask before they replace it");
            Close(form);
            Check(File.ReadAllText(DataFile("tournament.txt")) == before, "closing the app keeps it too");
        }
        var last = Open();
        var saved = new Tournament();
        saved.Start(files);
        using (var w = new StreamWriter(DataFile("tournament.txt"))) saved.Save(w);
        WithDialog(() => Call(last, "OfferResume"), d => ((Button)Get(d, "_no")).PerformClick());
        Pump(50);
        Check(!File.Exists(DataFile("tournament.txt")), "nothing is left after Start over");
        Close(last);
    }

    // Each side of the flip view is drawn as a fresh drawing of it is, also from the spare picture.
    static void FlipView()
    {
        var i = Loaded("flip", 4);
        using (var view = new CompareView { Size = new Size(640, 400), BackColor = Color.Black, Mode = ViewMode.Flip })
        {
            Action<string> agrees = what => Check(Painted(view).SequenceEqual(DrawnAnew(view)), "flip: " + what);
            Action settle = () => Set(view, "_fast", false);
            view.ShowPair(i[0], i[1], true); settle();
            var left = Painted(view);
            agrees("the left image");
            Call(view, "DrawSpare");
            object spare = Get(view, "_spare");
            view.ShowOther = true;
            var right = Painted(view);
            Check(ReferenceEquals(spare, Get(view, "_still")), "flip: the other side was ready");
            Check(!right.SequenceEqual(left), "flip: the other side is another picture");
            agrees("the right image");
            view.ShowOther = false;
            Check(Painted(view).SequenceEqual(left), "flip: and back");
            view.ZoomBy(2f); settle();
            view.ShowOther = true;
            agrees("the right image, zoomed");
            view.Size = new Size(500, 300); settle();
            agrees("resized");
            Check(ReferenceEquals(view.ImageAt(new Point(250, 150)), i[1]), "flip: the image that shows is the one under the pointer");
            view.ShowPair(i[2], i[3], true); settle();
            Check(!view.ShowOther, "flip: a new pair starts with its left image");
            agrees("the next pair");
            view.Prepare(i[0], i[1], true);
            view.ShowPair(i[0], i[1], true); settle();
            agrees("a pair drawn ahead");
            view.Mode = ViewMode.SideBySide;
            Check(Get(view, "_spare") == null, "the second picture goes with the flip view");
            view.ShowOther = true;
            Check(!view.ShowOther, "and there is no other side");
            agrees("side by side again");
            view.Mode = ViewMode.Flip;
            view.ShowSingle(i[0], "Champion", true); settle();
            view.ShowOther = true;
            Check(!view.ShowOther, "nor of a single image");
        }
        foreach (var l in i) l.Dispose();
    }

    static bool Key(MainForm form, Keys key, bool repeat)
    {
        object[] args = { Message.Create(form.Handle, 0x100, (IntPtr)(int)key, (IntPtr)(repeat ? 1 << 30 : 0)), key };
        return (bool)typeof(MainForm).GetMethod("ProcessCmdKey", Any).Invoke(form, args);
    }

    static void FlipKeys()
    {
        string p = Folder("flipkeys");
        var form = Open("loserAction=3", "viewMode=Split");
        Add(form, Enumerable.Range(1, 5).Select(i => Picture(p, i + ".png")).ToArray());
        var view = (CompareView)Get(form, "_view");
        form.FocusView();
        Key(form, Keys.X, false);
        Check(view.Mode == ViewMode.Flip && !view.ShowOther, "X switches to the flip view");
        Key(form, Keys.X, true);
        Check(!view.ShowOther, "still held, it stays at the left image");
        Key(form, Keys.X, false);
        Check(view.ShowOther, "X shows the other image");
        Call(form, "OnKeyUp", new KeyEventArgs(Keys.X));
        Check(!view.ShowOther, "until it is let go");
        Key(form, Keys.X, false);
        Call(form, "OnDeactivate", EventArgs.Empty);
        Check(!view.ShowOther, "or the window is left");
        Key(form, Keys.X, false);
        Pick(form, false);
        Check(!view.ShowOther && T(form).MatchesPlayed == 1, "a pick shows the next pair from its left image");
        form.SaveOptions();
        string ini = File.ReadAllText(DataFile("settings.ini"));
        Check(ini.Contains("viewMode=Split") && ini.Contains("flip=True"), "the view is saved beside the one the launcher knows");
        Key(form, Keys.V, false);
        Check(view.Mode == ViewMode.Split, "V goes back to the view before");
        Key(form, Keys.V, false);
        Check(view.Mode == ViewMode.SideBySide, "and then switches as always");
        Close(form);
    }

    static void ViewSettings()
    {
        var form = Open("viewMode=Split", "flip=True", "blind=True");
        var view = (CompareView)Get(form, "_view");
        Check(view.Mode == ViewMode.Flip && view.Blind && form.Blind, "flip and hidden names are remembered");
        form.SwitchUi(false);
        Check(view.Mode == ViewMode.Flip && form.Blind, "also in the old look");
        Call(form.CurrentLayout, "ShowMore");
        var menu = (ContextMenuStrip)Get(form.CurrentLayout, "_moreMenu");
        Check(menu.Items.OfType<ToolStripMenuItem>().Count(m => m.Checked) == 2, "whose More menu shows them");
        menu.Items.OfType<ToolStripMenuItem>().First().PerformClick();
        Check(view.Mode == ViewMode.Split, "and turns the flip view off");
        menu.Close();
        Close(form);
    }

    static void BlindMode()
    {
        string p = Folder("blind");
        var files = Enumerable.Range(10, 40).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        var order = new List<string>(T(form).AliveImages());
        form.SetBlind(true);
        Check(WaitFor(() => !(bool)Get(form, "_busy") && (bool)Get(form, "_ready")), "names are hidden");
        var shuffled = new List<string>(T(form).AliveImages());
        Check(!shuffled.SequenceEqual(order) && shuffled.OrderBy(f => f).SequenceEqual(order.OrderBy(f => f)), "before the first pick the images are shuffled, none lost");
        Tournament saved;
        using (var r = new StreamReader(DataFile("tournament.txt"))) saved = Tournament.Load(r);
        Check(saved.AliveImages().SequenceEqual(shuffled), "and saved in that order before a pick can be made");
        Check(!form.Text.Contains(Path.GetFileName(T(form).Left)), "the title has no name");
        Pick(form, true);
        shuffled = new List<string>(T(form).AliveImages());
        form.SetBlind(false);
        form.SetBlind(true);
        Pump(50);
        Check(T(form).AliveImages().SequenceEqual(shuffled), "after a pick the order stays");
        Close(form);
    }

    static void BlindShuffleNotSaved()
    {
        string p = Folder("blindheld");
        var form = Open("loserAction=3");
        Add(form, Enumerable.Range(10, 30).Select(i => Picture(p, i + ".png")).ToArray());
        WaitFor(() => !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null);
        var order = new List<string>(T(form).AliveImages());
        bool told = false;
        // A folder in the place of the file: it can't be written.
        File.Delete(DataFile("tournament.txt"));
        Directory.CreateDirectory(DataFile("tournament.txt"));
        try
        {
            WithDialog(() => form.SetBlind(true), d => { told = d.Text.Contains("not shuffled"); d.DialogResult = DialogResult.OK; });
            WaitFor(() => !(bool)Get(form, "_busy") && told);
            Check(told && T(form).AliveImages().SequenceEqual(order), "an order that can't be saved isn't used, and the user is told");
            Check(WaitFor(() => !form.Blind) && !((CompareView)Get(form, "_view")).Blind, "and the names are not hidden, as the message says that nothing has changed");
        }
        finally { Directory.Delete(DataFile("tournament.txt")); }
        Pick(form, true);
        Check(T(form).MatchesPlayed == 1, "picking goes on");
        Close(form);
    }

    static bool Settled(MainForm form) { return WaitFor(() => !(bool)Get(form, "_busy") && (bool)Get(form, "_ready")); }

    static void PastTheGuard(MainForm form) { Set(form, "_pairShownAt", Environment.TickCount - 10000); }

    static void LaterAndBoth()
    {
        string p = Folder("later");
        var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open();
        Add(form, files);
        Settled(form); PastTheGuard(form);
        Key(form, Keys.Down, true);
        Check(T(form).Left == files[0], "a held key decides nothing");
        Key(form, Keys.Down, false);
        Check(Settled(form) && T(form).Left == files[2] && T(form).MatchesPlayed == 0, "down puts the pair off");
        PastTheGuard(form);
        Key(form, Keys.Up, false);
        Check(Settled(form) && T(form).Left == files[4] && T(form).Remaining == 6, "up keeps both");
        Check(files.All(File.Exists), "no file is touched");
        Pick(form, true);
        Check(!File.Exists(files[5]), "a pick after them moves its loser");
        form.Undo();
        Check(Settled(form) && File.Exists(files[5]) && T(form).Left == files[4], "undo of the pick");
        form.Undo();
        Check(Settled(form) && T(form).Left == files[2], "undo of keep both");
        form.Undo();
        Check(Settled(form) && T(form).Left == files[0] && T(form).AliveImages().SequenceEqual(files), "undo of decide later");
        Check(((System.Collections.ICollection)Get(form, "_history")).Count == 0, "nothing left to undo");
        Close(form);
    }

    // Hiding the names after a pair was kept doesn't shuffle: the choice and its undo stay.
    static void BlindAfterKeep()
    {
        string p = Folder("blindkeep");
        var form = Open("loserAction=3");
        Add(form, Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray());
        Settled(form); PastTheGuard(form);
        form.KeepBoth();
        Settled(form);
        var order = T(form).AliveImages().ToList();
        form.SetBlind(true);
        Check(Settled(form) && T(form).AliveImages().SequenceEqual(order) && ((System.Collections.ICollection)Get(form, "_history")).Count == 1, "no shuffle after keep both");
        Close(form);
    }

    // A pick made right after the order changed is found again after a crash: the order was saved first.
    static void CrashAfterLater()
    {
        foreach (bool both in new[] { false, true })
        {
            string p = Folder("latercrash" + both);
            var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
            var form = Open();
            Add(form, files);
            Settled(form); PastTheGuard(form);
            if (both) form.KeepBoth(); else form.DecideLater();
            Settled(form);
            string saved = File.ReadAllText(DataFile("tournament.txt"));
            Pick(form, true); // 3 beats 4
            Tournament resumed;
            using (var r = new StringReader(saved)) resumed = Tournament.Load(r);
            Check(resumed.Left == files[2], "the changed order is on disk at once");
            var entry = new PickEntry { Tournament = resumed.Id, Played = 0, KeepLeft = true, Left = files[2], Right = files[3] };
            Check(PickJournal.Reconcile(resumed, new[] { entry }, PickJournal.FileExists) == 1 && resumed.AliveImages().SequenceEqual(T(form).AliveImages()), "a pick after it is recovered");
            Close(form);
        }
    }

    // What a start after a crash at this moment would resume.
    static Tournament AfterACrash()
    {
        Tournament t = SavedState();
        PickJournal.Reconcile(t, PickJournal.Read(DataFile("picks.txt")), PickJournal.FileExists);
        return t;
    }

    static bool SameMatches(Tournament a, Tournament b) { return a.MatchesPlayed == b.MatchesPlayed && a.Left == b.Left && a.Right == b.Right && a.AliveImages().SequenceEqual(b.AliveImages()); }

    // An undo is saved before its image moves back: a crash before the next save used to leave the image in its folder, but out
    // of the tournament, and a new pick of that match was not found again.
    static void CrashAfterUndo()
    {
        string p = Folder("undocrash");
        var files = Pictures(p, 8);
        var form = Open("loserAction=0");
        Add(form, files);
        Pick(form, true);
        Pick(form, true);
        Idle(form);
        ((Timer)Get(form, "_saveTimer")).Interval = 600000; // no save after a pick or undo from here on
        form.Undo();
        Check(Settled(form) && T(form).MatchesPlayed == 1 && File.Exists(files[3]), "undone");
        Check(SameMatches(AfterACrash(), T(form)), "a crash right after an undo keeps it");
        form.Undo();
        Check(Settled(form) && T(form).MatchesPlayed == 0 && SameMatches(AfterACrash(), T(form)), "and after the one before it");
        Pick(form, false); // 2 beats 1 this time
        Tournament resumed = AfterACrash();
        Check(resumed.MatchesPlayed == 1 && resumed.Contains(files[1]) && !resumed.Contains(files[0]) && SameMatches(resumed, T(form)), "and the other pick made right after it");

        // The app ended after the undo was saved and before the image moved.
        Tournament before = T(form).Clone(), undone = T(form).Clone();
        object last = ((System.Collections.IEnumerable)Get(form, "_history")).Cast<object>().Last();
        undone.Restore((Tournament.Snapshot)Get(last, "Before"));
        Call(form, "SaveUndone", undone, Get(last, "Pick"));
        Check(SavedState().MatchesPlayed == 0 && SameMatches(AfterACrash(), before), "with the image still in the Losers folder, the pick stands");
        Close(form);
        Check(SavedState().MatchesPlayed == 1, "closing saves the tournament as it is");
    }

    // An undo that can't be carried out leaves the pick, on disk too, also when a save was due.
    static void UndoNotDone()
    {
        string p = Folder("undonot");
        var files = Pictures(p, 6);
        var form = Open("loserAction=0");
        Add(form, files);
        Pick(form, true);
        Pick(form, true);
        Picture(p, "4.png"); // a new file has the old name
        WithDialog(form.Undo, d => d.DialogResult = DialogResult.OK);
        Check(Settled(form) && T(form).MatchesPlayed == 2 && File.Exists(Path.Combine(p, "Losers", "4.png")), "the pick stands");
        Check(Idle(form) && SameMatches(SavedState(), T(form)), "and is saved");
        File.Delete(files[3]);
        Directory.CreateDirectory(files[3]); // this is only found by the move itself, once the undo has been saved
        WithDialog(form.Undo, d => d.DialogResult = DialogResult.OK);
        Check(Settled(form) && T(form).MatchesPlayed == 2 && Idle(form) && SameMatches(SavedState(), T(form)), "also when the move fails");
        Directory.Delete(files[3]);
        form.Undo();
        Check(Settled(form) && T(form).MatchesPlayed == 1 && File.Exists(files[3]), "once the name is free the undo works");
        Check(Idle(form) && SameMatches(SavedState(), T(form)), "and is saved too");
        Close(form);
    }

    // The folder of the last loser was deleted: that undo failed every time, and no pick before it could be undone.
    static void UndoIntoDeletedFolder()
    {
        string p = Folder("undofolder"), own = Folder("undofolder", "own"), losers = Folder("undofolder", "all losers");
        var files = Pictures(p, 3).Concat(new[] { Picture(own, "4.png") }).ToArray();
        var form = Open("loserAction=0", "losersFolder=" + losers);
        foreach (string f in files) Add(form, f);
        Settled(form);
        Pick(form, true);
        Pick(form, true);
        Directory.Delete(own, true);
        using (var timer = new Timer { Interval = 50 }) // the notice of an undo that fails would wait for an answer
        {
            timer.Tick += delegate { foreach (var d in Application.OpenForms.Cast<Form>().Where(f => f.GetType().Name == "NewDialog" && f.Visible).ToList()) d.Close(); };
            timer.Start();
            form.Undo();
            Check(Settled(form) && T(form).MatchesPlayed == 1 && File.Exists(files[3]), "undo makes the image's folder again");
            form.Undo();
            Check(Settled(form) && T(form).MatchesPlayed == 0 && File.Exists(files[1]), "and the pick before it can be undone");
        }
        Close(form);
    }

    // In a tournament of 20,000 images each list the undo history keeps is 160 KB.
    static void UndoSharesLists()
    {
        string p = Folder("undolists");
        var form = Open("loserAction=3");
        Add(form, Pictures(p, 12));
        Settled(form);
        for (int i = 0; i < 4; i++) { PastTheGuard(form); if (i < 2) form.KeepBoth(); else form.DecideLater(); Settled(form); }
        var rounds = ((System.Collections.IEnumerable)Get(form, "_history")).Cast<object>().Select(h => ((Tournament.Snapshot)Get(h, "Before")).Round).ToList();
        rounds.Add((List<string>)Get(T(form), "_round"));
        Check(rounds.Count == 5 && ReferenceEquals(rounds[0], rounds[1]) && ReferenceEquals(rounds[1], rounds[2]), "keeping both leaves no copy of the round for undo");
        Check(!ReferenceEquals(rounds[2], rounds[3]) && !ReferenceEquals(rounds[3], rounds[4]), "putting off does make a new one");
        Check(rounds[3].Capacity == 12 && rounds[4].Capacity == 12, "of just its size: " + rounds[3].Capacity + ", " + rounds[4].Capacity);
        for (int i = 0; i < 4; i++) { form.Undo(); Settled(form); }
        Check(T(form).AliveImages().Select(Path.GetFileName).SequenceEqual(Enumerable.Range(1, 12).Select(n => n + ".png")), "and undo brings the first order back");
        Close(form);
    }

    static void LaterButtons()
    {
        string p = Folder("laterbuttons");
        var files = Enumerable.Range(1, 3).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        var layout = form.CurrentLayout;
        Control both = (Control)Get(layout, "_both"), later = (Control)Get(layout, "_later");
        Check(!both.Visible && !later.Visible, "no buttons without a match");
        Add(form, files);
        Settled(form);
        Check(both.Visible && both.Enabled && later.Visible && !later.Enabled, "three images: keep both, but nothing to put it after");
        foreach (int width in new[] { 850, 1100, 1600 })
        {
            form.Width = width;
            Control left = (Control)Get(layout, "_left"), right = (Control)Get(layout, "_right");
            Check(both.Left >= left.Right && later.Left >= both.Right && later.Right <= right.Left, "between the pick buttons at " + form.Width);
        }
        Pick(form, true);
        Check(!both.Enabled, "not in the final");
        Pick(form, true);
        Check(!both.Visible, "gone with the last match");
        Check(!new[] { Keys.Up, Keys.Down, Keys.L, Keys.B }.Any(k => Key(form, k, false)), "without a match the arrows move between the buttons again");
        Close(form);
    }

    static string[] ResultsFiles() { return Directory.GetFiles(Path.GetDirectoryName(DataFile("x")), "results-*.txt"); }

    // The matches survive a restart; the old file goes only after the new tournament.txt is there.
    static void ResultsSaved()
    {
        string p = Folder("resultsaved");
        var form = Open("loserAction=3");
        Add(form, Enumerable.Range(1, 8).Select(i => Picture(p, i + ".png")).ToArray());
        Pick(form, true);
        Func<bool> idle = () => !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null;
        WaitFor(idle);
        Check(ResultsFiles().Length == 1, "one results file");
        string named = ResultsFiles()[0];
        // tournament.txt held by another program: every try fails, and the file it names stays.
        using (new FileStream(DataFile("tournament.txt"), FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            Pick(form, true);
            string error = null;
            for (int i = 0; i < 4; i++)
            {
                object[] args = { null };
                typeof(MainForm).GetMethod("SaveState", Any).Invoke(form, args);
                error = (string)args[0];
            }
            Check(error != null && File.Exists(named) && ResultsFiles().Length == 2, "failed saves keep the file the saved tournament names, and leave one new one: " + ResultsFiles().Length);
        }
        Set(form, "_stateDue", true);
        Call(form, "FlushState");
        WaitFor(idle);
        Check(ResultsFiles().Length == 1 && ResultsFiles()[0] != named, "then the old one goes");
        Tournament saved;
        string keptAs;
        Check(RulZ.ImageTournament.SavedState.Read(DataFile("tournament.txt"), DateTime.Now, out saved, out keptAs) == SavedStateKind.Resumable && saved.Results.Count == 2, "both matches are read back");
        form.NewTournament(false);
        Check(WaitFor(() => ResultsFiles().Length == 0), "gone with the saved tournament");
        Close(form);
    }

    static void StandingsShown()
    {
        string p = Folder("standings");
        var form = Open();
        var files = Enumerable.Range(1, 4).Select(i => Picture(p, i + ".png")).ToArray();
        Add(form, files);
        var button = (Control)Get(form.CurrentLayout, "_standings");
        for (int i = 0; i < 3; i++) { Check(!button.Visible, "no standings during the tournament"); Pick(form, true); }
        Check(button.Visible, "standings beside the champion");
        Standings s = Standings.Of(T(form));
        Check(s.Groups.Count == 3 && s.Entries.All(e => File.Exists(e.File)), "every image has a place and its file is known");
        PastTheGuard(form);
        bool shown = false;
        using (var timer = new Timer { Interval = 50 })
        {
            timer.Tick += delegate
            {
                var w = Application.OpenForms.Cast<Form>().FirstOrDefault(f => f is StandingsWindow && f.Visible);
                if (w == null) return;
                shown = true;
                w.Close();
            };
            timer.Start();
            form.ShowStandings();
        }
        Check(shown, "the window opens and closes");
        form.Undo();
        Check(Settled(form) && !button.Visible && T(form).Results.Count == 2, "undo of the final takes the standings away");
        Close(form);
    }

    // Four PNGs, three of them with settings: they are read from the pair on the screen, and are there after a restart.
    static void WinsTallied()
    {
        string a = Folder("wins", "a"), b = Folder("wins", "b");
        Func<string, string, string> made = (model, prompt) => A1111(1, prompt).Replace("orchard_v2", model);
        var files = new[]
        {
            PngWithText(a, "1.png", "parameters", made("orchard", "an apple <lora:rust:0.8>")), PngWithText(b, "2.png", "parameters", made("meadow", "an apple")),
            PngWithText(a, "3.png", "parameters", made("orchard", "an apple <lora:dew:1>")), PngWithText(b, "4.png", null, null),
        };
        Func<Tournament, TallyBy, string> wins = (t, by) => { Tally w = Tally.Of(t.Results, by); return string.Join(" | ", w.Groups.Select(g => g.Name + " " + g.Wins + "/" + g.Matches)) + " " + w.Counted + "+" + w.Same + "+" + w.NotInFile + "+" + w.NotRecorded; };
        foreach (bool blind in new[] { false, true })
        {
            var form = Open("loserAction=0", "blind=" + blind);
            foreach (string f in files) Add(form, f); // one by one, so hidden names don't shuffle them
            Settled(form); PastTheGuard(form);
            form.KeepBoth();
            Settled(form); PastTheGuard(form);
            form.Undo();
            Settled(form);
            var button = (Control)Get(form.CurrentLayout, "_standings");
            Pick(form, true); // 1 beats 2, which goes to Losers
            form.Undo();
            Settled(form);
            Pick(form, true);
            Pick(form, true); // 3 beats 4
            Check(!button.Visible, "no wins to see before there is a champion");
            Tournament playing = T(form);
            Check(wins(playing, TallyBy.Model) == "orchard 1/1 | meadow 0/1 1+0+1+0", "models of the pairs on the screen: " + wins(playing, TallyBy.Model));
            Idle(form);
            Tournament saved;
            string keptAs;
            RulZ.ImageTournament.SavedState.Read(DataFile("tournament.txt"), DateTime.Now, out saved, out keptAs);
            Check(saved != null && saved.Results.Count == 2 && saved.Results[0].LeftMade != null && saved.Results[0].LeftMade == playing.Results[0].LeftMade && saved.Results[1].RightMade == ShortSettings.None, "and they are saved");
            Pick(form, false); // 3 beats 1
            Check(button.Visible && wins(T(form), TallyBy.Lora) == "dew 1/1 | rust 1/2 | No LoRA 0/1 2+0+1+0", "LoRAs: " + wins(T(form), TallyBy.Lora));
            Check(wins(T(form), TallyBy.Folder) == "a 2/2 | b 0/2 2+1+0+0", "folders: " + wins(T(form), TallyBy.Folder));
            Add(form, T(form).Results[0].MovedTo); // 2 comes back from the Losers folder, and wins
            Settled(form); PastTheGuard(form);
            Pick(form, false);
            Check(wins(T(form), TallyBy.Folder) == "a 2/3 | b 1/3 3+1+0+0", "its own folder counts, not Losers: " + wins(T(form), TallyBy.Folder));
            Close(form);
            foreach (string f in Directory.GetFiles(Path.Combine(b, "Losers"))) if (!File.Exists(Path.Combine(b, Path.GetFileName(f)))) File.Move(f, Path.Combine(b, Path.GetFileName(f)));
            foreach (string f in Directory.GetFiles(Path.Combine(a, "Losers"))) if (!File.Exists(Path.Combine(a, Path.GetFileName(f)))) File.Move(f, Path.Combine(a, Path.GetFileName(f)));
        }
    }

    static bool Idle(MainForm form) { return WaitFor(() => !(bool)Get(form, "_busy") && !(bool)Get(form, "_collecting") && !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null); }

    // Opens the quick cull and marks these images (by their place); act then deals with the open window.
    static void Cull(MainForm form, int[] places, Action<CullWindow> act)
    {
        bool seen = false;
        Exception error = null;
        using (var timer = new Timer { Interval = 50 })
        {
            timer.Tick += delegate
            {
                var w = Application.OpenForms.OfType<CullWindow>().FirstOrDefault(f => f.Visible);
                if (w == null || seen) return;
                seen = true;
                try { foreach (int i in places) Call(w, "Toggle", i, false); act(w); }
                catch (Exception ex) { error = ex; }
                if (w.DialogResult == DialogResult.None) w.Close();
            };
            timer.Start();
            form.QuickCull();
        }
        if (error != null) throw new InvalidOperationException("in the cull: " + error, error);
        Check(seen, "the quick cull opened");
    }

    static void CullOffered()
    {
        string p = Folder("culloffered");
        var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        var layout = form.CurrentLayout;
        var button = (Control)Get(layout, "_cull");
        Check(!button.Visible, "no quick cull without images");
        Add(form, files.Take(2).ToArray());
        Check(!button.Visible, "nor with two");
        Add(form, files.Skip(2).ToArray());
        Check(Idle(form) && button.Visible && button.Enabled, "offered before the first pick");
        foreach (int width in new[] { 850, 1100, 1600 })
        {
            form.Width = width;
            Control later = (Control)Get(layout, "_later"), right = (Control)Get(layout, "_right"), both = (Control)Get(layout, "_both"), left = (Control)Get(layout, "_left");
            Check(both.Left >= left.Right && later.Left >= both.Right && button.Left >= later.Right && button.Right <= right.Left, "it has its own place at " + form.Width);
        }
        foreach (string field in new[] { "_collecting", "_busy", "_reordering" })
        {
            Set(form, field, true);
            Call(form, "UpdateSendButton");
            Check(button.Visible && !button.Enabled, "off while " + field);
            form.QuickCull(); // would wait for the window here
            Set(form, field, false);
            Call(form, "UpdateSendButton");
            Check(button.Enabled, "and on again");
        }
        Settled(form); PastTheGuard(form);
        form.DecideLater();
        Check(Settled(form) && WaitFor(() => !button.Visible), "not after a pair was put off");
        form.Undo();
        Check(Settled(form) && WaitFor(() => button.Visible), "undo offers it again");
        Pick(form, true);
        Check(!button.Visible, "not after a pick");
        form.Undo();
        Check(Settled(form) && WaitFor(() => button.Visible && button.Enabled), "back when it is undone");
        form.SwitchUi(false);
        Settled(form);
        Func<bool> item = () =>
        {
            Call(form.CurrentLayout, "ShowMore");
            var menu = (ContextMenuStrip)Get(form.CurrentLayout, "_moreMenu");
            bool on = menu.Items.OfType<ToolStripMenuItem>().Single(m => m.Text.StartsWith("Quick cull")).Enabled;
            menu.Close();
            return on;
        };
        Check(item(), "in the old look's More menu too");
        Pick(form, true);
        Check(!item(), "until the first pick");
        Close(form);
    }

    static void CullInTheWindow()
    {
        string p = Folder("cull");
        var files = Enumerable.Range(1, 7).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=2"); // Delete permanently: a cull still touches no file
        Add(form, files);
        Idle(form);
        // The window becomes active again before the quick cull is over.
        Cull(form, new[] { 0, 3 }, w => { w.FormClosed += delegate { Call(form, "OnActivated", EventArgs.Empty); }; w.CancelCull.PerformClick(); });
        Check(((Control)Get(form.CurrentLayout, "_cull")).Enabled, "the button is on again after cancel");
        Check(T(form).Remaining == 7 && ((System.Collections.ICollection)Get(form, "_history")).Count == 0, "cancel changes nothing");
        Cull(form, new[] { 0, 3 }, w => w.RemoveButton.PerformClick());
        Check(Settled(form) && T(form).AliveImages().SequenceEqual(new[] { files[1], files[2], files[4], files[5], files[6] }), "the marked images leave the tournament");
        Check(files.All(File.Exists) && !Directory.Exists(Path.Combine(p, "Losers")), "their files stay where they are");
        Tournament saved;
        using (var r = new StreamReader(DataFile("tournament.txt"))) saved = Tournament.Load(r);
        Check(saved.Culled == 2 && saved.AliveImages().SequenceEqual(T(form).AliveImages()), "the cull is on disk before it is used");
        Check(((System.Collections.ICollection)Get(form, "_history")).Count == 1, "it is one undo step");
        form.Undo();
        Check(Settled(form) && T(form).AliveImages().SequenceEqual(files) && T(form).Culled == 0, "one undo brings them all back");
        Idle(form);
        using (var r = new StreamReader(DataFile("tournament.txt"))) saved = Tournament.Load(r);
        Check(saved.Culled == 0 && saved.Remaining == 7, "also on disk");
        Cull(form, new[] { 0 }, w => w.RemoveButton.PerformClick());
        Settled(form);
        Cull(form, new[] { 0, 1 }, w => w.RemoveButton.PerformClick());
        Check(Settled(form) && T(form).Culled == 3 && T(form).AliveImages().SequenceEqual(files.Skip(3)), "a second cull after the first");
        form.SetBlind(true);
        Settled(form);
        form.Undo();
        Check(Settled(form) && T(form).Culled == 1 && T(form).Remaining == 6 && !T(form).Contains(files[0]), "undo takes them back one by one, also after a shuffle");
        form.Undo();
        Check(Settled(form) && T(form).Culled == 0 && T(form).Remaining == 7, "and the first one");
        Close(form);
        form = Open("loserAction=2");
        Add(form, files);
        Idle(form);
        Cull(form, new[] { 0 }, w => w.RemoveButton.PerformClick());
        Settled(form);
        Add(form, p);
        Check(T(form).Remaining == 7 && T(form).AliveImages().Last() == files[0], "adding the folder again adds a removed image again");
        Close(form);
    }

    static void CullNotSaved()
    {
        string p = Folder("cullheld");
        var files = Enumerable.Range(1, 5).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        Idle(form);
        bool told = false;
        // A folder in the place of the file: it can't be written.
        File.Delete(DataFile("tournament.txt"));
        Directory.CreateDirectory(DataFile("tournament.txt"));
        try
        {
            WithDialog(() => Cull(form, new[] { 1, 2 }, w => w.RemoveButton.PerformClick()), d => { told = d.Text.Contains("not removed"); d.DialogResult = DialogResult.OK; });
            WaitFor(() => !(bool)Get(form, "_busy"));
            Check(told, "the user is told that a cull couldn't be saved");
            Check(T(form).AliveImages().SequenceEqual(files) && T(form).Culled == 0 && ((System.Collections.ICollection)Get(form, "_history")).Count == 0, "and nothing has changed");
        }
        finally { Directory.Delete(DataFile("tournament.txt")); }
        Pick(form, true);
        Check(T(form).MatchesPlayed == 1, "picking goes on");
        Close(form);
    }

    static void CullWhileAdding()
    {
        string p = Folder("culladd");
        var files = Enumerable.Range(1, 5).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        Idle(form);
        string fresh = Picture(p, "6.png"), later = Path.Combine(p, "7.png");
        Cull(form, new[] { 0, 1 }, w =>
        {
            form.AddFromAnotherLaunch(new[] { p }, true);
            Pump(200);
            Check(!(bool)Get(form, "_collecting") && T(form).Remaining == 5, "what is handed in waits for the window");
            w.RemoveButton.PerformClick();
        });
        Check(WaitFor(() => T(form).Contains(fresh)) && Idle(form), "and is added after it");
        Check(T(form).AliveImages().SequenceEqual(new[] { files[2], files[3], files[4], fresh }) && T(form).Culled == 2, "without what was just removed");
        form.Undo();
        Check(Settled(form) && T(form).AliveImages().SequenceEqual(files.Concat(new[] { fresh })), "undo keeps the new image");
        Cull(form, new[] { 0 }, w => { form.AddFromAnotherLaunch(new[] { Picture(p, "7.png") }, true); w.CancelCull.PerformClick(); });
        Check(WaitFor(() => T(form).Contains(later)) && T(form).Remaining == 7, "also after Cancel");
        Close(form);
    }

    // Hiding the names shuffles after a cull too, and its undo doesn't bring the order of the names back.
    static void CullThenBlind()
    {
        string p = Folder("cullblind");
        var files = Enumerable.Range(10, 40).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        Idle(form);
        Cull(form, new[] { 0 }, w => w.RemoveButton.PerformClick());
        Settled(form);
        form.SetBlind(true);
        Check(Settled(form) && !T(form).AliveImages().SequenceEqual(files.Skip(1)) && T(form).Remaining == 39, "hidden names shuffle after a cull");
        form.Undo();
        Check(Settled(form) && T(form).Remaining == 40 && T(form).Culled == 0 && !T(form).AliveImages().SequenceEqual(files) && T(form).Contains(files[0]), "undo brings the image back, not the names' order");
        Close(form);
    }

    static void ImageMenu()
    {
        string p = Folder("menu");
        var files = Enumerable.Range(1, 3).Select(i => Picture(p, i + ".png")).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        var view = (CompareView)Get(form, "_view");
        Check(view.ImageAt(new Point(5, view.Height / 2)).Path == files[0] && view.ImageAt(new Point(view.Width - 5, view.Height / 2)).Path == files[1], "the image under the pointer");
        Check(view.ImageAt(new Point(-5, 5)) == null, "none outside");
        Call(form, "ShowImageMenu", new Point(5, view.Height / 2));
        var menu = (ContextMenuStrip)Get(form, "_menu");
        Check(menu != null && menu.Items.Count == 3, "an image has a menu");
        if (menu != null) menu.Close();
        using (var copy = view.CopyOf(view.ImageAt(new Point(5, view.Height / 2))))
        using (var original = new Bitmap(files[0])) // transparent, and the copy is on white
            Check(copy.Size == original.Size && copy.GetPixel(3, 3).ToArgb() == Color.White.ToArgb(), "the copy is the whole image");
        form.SetBlind(true);
        WaitFor(() => !(bool)Get(form, "_busy") && (bool)Get(form, "_ready"));
        Set(form, "_menu", null);
        Call(form, "ShowImageMenu", new Point(5, view.Height / 2));
        Check(Get(form, "_menu") == null, "not while names are hidden");
        Close(form);
    }

    static uint Crc(byte[] data)
    {
        uint crc = 0xFFFFFFFF;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int i = 0; i < 8; i++) crc = (crc & 1) != 0 ? crc >> 1 ^ 0xEDB88320 : crc >> 1;
        }
        return ~crc;
    }

    static byte[] BigEndianBytes(uint n) { return new[] { (byte)(n >> 24), (byte)(n >> 16), (byte)(n >> 8), (byte)n }; }

    // A picture of dots saved as PNG, with a text chunk (keyword and text) put after its header.
    static string PngWithText(string folder, string name, string keyword, string text)
    {
        byte[] png;
        using (var b = Dots(900, 700, 255)) png = Saved(b, ImageFormat.Png);
        string path = Path.Combine(folder, name);
        if (keyword != null)
        {
            var chunk = System.Text.Encoding.UTF8.GetBytes("tEXt" + keyword + "\0" + text);
            png = png.Take(33).Concat(BigEndianBytes((uint)chunk.Length - 4)).Concat(chunk).Concat(BigEndianBytes(Crc(chunk))).Concat(png.Skip(33)).ToArray();
        }
        File.WriteAllBytes(path, png);
        return path;
    }

    static string A1111(int seed, string prompt)
    {
        return prompt + "\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: " + seed + ", Size: 900x700, Model: orchard_v2";
    }

    static void SettingsAreRead()
    {
        string p = Folder("geninfo read");
        string comfy = ("{'1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'orchard.safetensors'}},"
            + "'2': {'class_type': 'KSampler', 'inputs': {'model': ['1', 0], 'seed': 42, 'steps': 30, 'cfg': 6.5, 'sampler_name': 'euler', 'scheduler': 'normal'}},"
            + "'3': {'class_type': 'SaveImage', 'inputs': {'images': ['2', 0]}}}").Replace('\'', '"');
        using (var plain = LoadedImage.Load(PngWithText(p, "plain.png", null, null)))
        using (var a = LoadedImage.Load(PngWithText(p, "a.png", "parameters", A1111(123, "a red apple"))))
        using (var c = LoadedImage.Load(PngWithText(p, "c.png", "prompt", comfy)))
        using (var damaged = LoadedImage.Load(PngWithText(p, "d.png", "prompt", "{'1': {".Replace('\'', '"'))))
        {
            Check(plain.IsPngFile && plain.Generation == null, "a PNG without text has no settings");
            Check(a.Generation != null && a.Generation.Seed == "123" && a.Generation.Model == "orchard_v2" && a.Generation.Prompt == "a red apple", "A1111 settings are read");
            Check(c.Generation != null && c.Generation.Seed == "42" && c.Generation.Model == "orchard", "ComfyUI settings are read");
            Check(damaged.Error == null && damaged.Generation == null, "a damaged text chunk still opens, without settings: " + damaged.Error);
            var pixels = Bytes(plain.Bitmap);
            Check(Bytes(a.Bitmap).SequenceEqual(pixels) && Bytes(c.Bitmap).SequenceEqual(pixels) && Bytes(damaged.Bitmap).SequenceEqual(pixels), "the text changes no pixel");
            Check(MainForm.SettingsText(a.Generation).Contains("Seed: 123") && MainForm.SettingsText(a.Generation).Contains("Prompt: a red apple"), "Copy settings has every value");
        }
        string jpeg = Path.Combine(p, "j.jpg");
        using (var b = Dots(300, 200, 255)) b.Save(jpeg, ImageFormat.Jpeg);
        using (var j = LoadedImage.Load(jpeg)) Check(j.Error == null && !j.IsPngFile && j.Generation == null, "a JPEG has no settings");
    }

    static void SettingsKey()
    {
        string p = Folder("geninfo key");
        var files = new[] { 1, 2, 3, 4 }.Select(n => PngWithText(p, n + ".png", "parameters", A1111(n, "a red apple"))).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        var view = (CompareView)Get(form, "_view");
        form.FocusView();
        Check(!form.GenerationSettings && !view.ShowGeneration, "off at first");
        Key(form, Keys.I, false);
        Key(form, Keys.I, true);
        Check(form.GenerationSettings && view.ShowGeneration && File.ReadAllText(DataFile("settings.ini")).Contains("geninfo=True"), "I shows the settings, once per press, and it is saved");
        Painted(view);
        Check(Get(view, "_infoBoxes") != null, "the boxes are there");
        var menuAt = new Point(5, view.Height / 2);
        Call(form, "ShowImageMenu", menuAt);
        var menu = (ContextMenuStrip)Get(form, "_menu");
        Check(menu != null && menu.Items.Count == 4, "an image with settings can copy them");
        if (menu != null) menu.Close();
        form.SetBlind(true);
        WaitFor(() => !(bool)Get(form, "_busy") && (bool)Get(form, "_ready"));
        Painted(view);
        Check(Get(view, "_infoBoxes") == null && form.GenerationSettings, "hidden with the names, and still on");
        Key(form, Keys.I, false);
        Check(form.GenerationSettings && (string)Get(view, "_note") == CompareView.NamesHiddenNote, "I says why, and leaves it on");
        Pick(form, true);
        Pick(form, true);
        Pick(form, true);
        Painted(view);
        Check(!T(form).HasMatch && Get(view, "_infoBoxes") != null, "the champion's settings show");
        Close(form);

        form = Open("geninfo=True");
        Check(form.GenerationSettings && ((CompareView)Get(form, "_view")).ShowGeneration, "remembered");
        form.SwitchUi(false);
        form.ActiveControl = (Control)Get(form.CurrentLayout, "_txtLosers");
        Check(!Key(form, Keys.I, false) && form.GenerationSettings, "I typed in a text box is only text");
        form.FocusView();
        Call(form.CurrentLayout, "ShowMore");
        var more = (ContextMenuStrip)Get(form.CurrentLayout, "_moreMenu");
        var item = more.Items.OfType<ToolStripMenuItem>().First(m => m.Text == "Show generation settings");
        Check(item.Checked, "the old look's More menu shows it");
        item.PerformClick();
        Check(!form.GenerationSettings, "and turns it off");
        more.Close();
        Close(form);
    }

    // The texts in box n of a view's settings boxes.
    static List<string> BoxTexts(CompareView view, int n)
    {
        object box = ((System.Collections.IList)Get(view, "_infoBoxes"))[n];
        return ((System.Collections.IList)Get(box, "Runs")).Cast<object>().Select(r => (string)Get(r, "Text")).ToList();
    }

    static void SettingsBoxes()
    {
        string p = Folder("geninfo boxes");
        var a = LoadedImage.Load(PngWithText(p, "a.png", "parameters", A1111(1, "a red apple")));
        var b = LoadedImage.Load(PngWithText(p, "b.png", "parameters", A1111(2, "a red apple")));
        var none = LoadedImage.Load(PngWithText(p, "n.png", null, null));
        using (var view = new CompareView { Size = new Size(1200, 800), BackColor = Color.Black })
            foreach (bool comfortable in new[] { false, true })
            {
                view.UseComfortableType(comfortable);
                view.ShowPair(a, b, true);
                Set(view, "_fast", false);
                byte[] without = Painted(view);
                view.ShowGeneration = true;
                Check(!Painted(view).SequenceEqual(without), "the boxes are drawn");
                List<string> left = BoxTexts(view, 0), right = BoxTexts(view, 1);
                Check(left.Count == right.Count && left.Count(t => t == "≠") == 1 && left[left.IndexOf("≠") + 1] == "Seed", "only the line that differs is marked");
                Check(left.Contains("a red apple"), "a short prompt is shown whole: " + string.Join(" / ", left));
                object boxes = Get(view, "_infoBoxes");
                view.ZoomBy(2f);
                Set(view, "_center", new PointF(0.3f, 0.6f));
                Painted(view);
                Check(ReferenceEquals(boxes, Get(view, "_infoBoxes")), "zooming and panning don't lay the boxes out again");
                view.ShowPair(a, none, true);
                Painted(view);
                Check(!BoxTexts(view, 0).Contains("≠") && BoxTexts(view, 1).SequenceEqual(new[] { "No generation settings in this file" }), "an image without settings says so");
                view.ShowSingle(a, "Champion", true);
                Painted(view);
                Check(((System.Collections.IList)Get(view, "_infoBoxes")).Count == 1 && !BoxTexts(view, 0).Contains("≠"), "one box, nothing marked, for the champion");
                view.ShowGeneration = false;
                Painted(view);
                Check(Get(view, "_infoBoxes") == null, "off, no boxes");
            }
        a.Dispose();
        b.Dispose();
        none.Dispose();
    }

    static void AbandonWhileAdding()
    {
        string p = Folder("abandon");
        var files = Enumerable.Range(1, 6).Select(i => Picture(p, i + ".png")).ToArray();
        foreach (bool yes in new[] { true, false })
        {
            var form = Open();
            Add(form, files.Take(3).ToArray());
            WithDialog(() => form.NewTournament(true), d =>
            {
                form.AddFromAnotherLaunch(files.Skip(3).ToArray(), true);
                Pump(500);
                d.DialogResult = yes ? DialogResult.Yes : DialogResult.No;
            });
            WaitFor(() => !(bool)Get(form, "_collecting") && T(form).Contains(files[5]));
            Check(T(form).Contains(files[5]) && T(form).Contains(files[0]) == !yes && T(form).Remaining == (yes ? 3 : 6),
                "images sent during the Abandon question are kept, answer " + (yes ? "Yes" : "No"));
            Close(form);
        }
    }

    static void MaximizedWhileMinimized()
    {
        foreach (bool max in new[] { true, false })
        {
            var form = Open();
            if (max) form.WindowState = FormWindowState.Maximized;
            Pump(100);
            form.WindowState = FormWindowState.Minimized;
            Pump(100);
            Close(form);
            Check(File.ReadAllLines(DataFile("settings.ini")).Contains("maximized=" + max), "closed while minimized: maximized=" + max + " is saved");
        }
    }

    static void ChampionZoom()
    {
        string p = Folder("champion");
        var form = Open();
        Add(form, Picture(p, "1.png"), Picture(p, "2.png"));
        Pick(form, true);
        Pump(100);
        var view = (CompareView)Get(form, "_view");
        Check((float)Get(view, "_zoom") == 1f, "the champion opens fitted");
        view.ZoomBy(2f);
        form.RebuildLayout();
        Pump(100);
        Check((float)Get(view, "_zoom") == 2f, "the champion keeps its zoom when the UI is switched");
        Close(form);
    }

    // The scaling WinForms does once at startup on a 150% screen: it scales every control by 1.5. It has been done by then
    // (by 1, on this screen), and a control is scaled only once, so each is marked as not scaled yet.
    static void StartupScaling()
    {
        Action<Control> notScaled = null;
        notScaled = c =>
        {
            typeof(Control).GetProperty("RequiredScaling", Any).SetValue(c, BoundsSpecified.All, null);
            foreach (Control child in c.Controls) notScaled(child);
        };
        Func<MainForm, Size> sizes = f => new Size(((Control)Get(f.CurrentLayout, "_rail")).Width, ((Control)Get(f.CurrentLayout, "_pickBar")).Height);
        Size scaled = Size.Empty;
        var form = Open(f =>
        {
            notScaled(f);
            f.AutoScaleDimensions = new SizeF(64f, 64f);
            f.PerformAutoScale();
            scaled = sizes(f);
        }, new string[0]);
        var want = new Size(NM.Px(72), NM.Px(90));
        Check(scaled.Width > want.Width && scaled.Height > want.Height, "the form's own scaling makes them too big: " + scaled);
        Check(sizes(form) == want, "the rail and pick bar aren't scaled twice: " + sizes(form) + ", want " + want);
        Close(form);
    }

    static NSlider OpenSettings(MainForm form)
    {
        var layout = form.CurrentLayout;
        Call(layout, "TogglePanel", Get(layout, "_settingsPanel"), Get(layout, "_settingsButton"));
        Pump(50);
        return (NSlider)Get(layout, "_pageSlider");
    }

    static void SliderThenEscape()
    {
        var form = Open();
        form.Activate();
        var slider = OpenSettings(form);
        slider.Focus();
        Check(slider.Focused, "the slider has the focus");
        SendMessage(slider.Handle, 0x100, (IntPtr)(int)Keys.Right, IntPtr.Zero);
        form.CurrentLayout.HandleEscape();
        Pump(900);
        Check(form.AppSettings.Get("pageSize", "") == "95" && Math.Abs(NM.Page - 0.95f) < 0.001f, "the page size changed with a key is kept");
        Check(Get(form.CurrentLayout, "_openPanel") == null, "the settings stay closed after Esc");

        // Left open, the panel comes back with the new size, and going back to the old size works.
        slider = OpenSettings(form);
        slider.Focus();
        SendMessage(slider.Handle, 0x100, (IntPtr)(int)Keys.Left, IntPtr.Zero);
        var rebuilt = form.CurrentLayout;
        WaitFor(() => form.CurrentLayout != rebuilt); // saving the settings first can take a slow disk half a second
        Pump(100);
        Check(Math.Abs(NM.Page - 0.9f) < 0.001f && Get(form.CurrentLayout, "_openPanel") != null, "an open panel stays open");

        // Pressing another button commits the size; the window isn't rebuilt under the mouse before the button is let go.
        slider = (NSlider)Get(form.CurrentLayout, "_pageSlider");
        slider.Focus();
        SendMessage(slider.Handle, 0x100, (IntPtr)(int)Keys.Right, IntPtr.Zero);
        var layout = form.CurrentLayout;
        LeftButton(true);
        ((Control)Get(layout, "_settingsButton")).Focus();
        Pump(200);
        Check(form.CurrentLayout == layout, "no rebuild while a mouse button is down");
        LeftButton(false);
        Pump(200);
        Check(form.CurrentLayout != layout && Math.Abs(NM.Page - 0.95f) < 0.001f, "the rebuild follows once it is up");
        Close(form);
    }

    static void SliderLosesTheMouse()
    {
        var form = Open();
        var slider = OpenSettings(form);
        Mouse(slider, 0x201, 1, slider.Width / 3, slider.Height / 2);
        Mouse(slider, 0x200, 1, 0, slider.Height / 2);
        slider.Capture = false; // Alt+Tab
        Check(!(bool)Get(slider, "_dragging"), "losing the mouse ends the drag");
        Pump(300);
        Check(form.AppSettings.Get("pageSize", "") == "75", "the page size it was dragged to is applied");
        Close(form);
    }

    static void RightClickOnChoice()
    {
        var form = Open();
        OpenSettings(form);
        var recycle = ((List<NChoice>)Get(form.CurrentLayout, "_choices"))[MainForm.RecycleAction];
        Mouse(recycle, 0x204, 2, 20, 20);
        Mouse(recycle, 0x205, 0, 20, 20);
        Check(form.LoserActionIndex == MainForm.MoveAction, "a right-click chooses nothing");
        Mouse(recycle, 0x201, 1, 20, 20);
        Mouse(recycle, 0x202, 0, 20, 20);
        Check(form.LoserActionIndex == MainForm.RecycleAction, "a click does");
        Close(form);
    }

    static void LoserLine()
    {
        var form = Open(@"losersFolder=%SystemDrive%\Rejects");
        var line = (Control)Get(form.CurrentLayout, "_loserLine");
        string want = "moves to " + Environment.GetEnvironmentVariable("SystemDrive") + @"\Rejects.";
        Check(line.Text.EndsWith(want), "the header names the real folder: " + line.Text);
        form.LosersFolder = "//server/share/Rejects";
        Call(form.CurrentLayout, "ShowLoserLine");
        Check(line.Text.EndsWith("moves to //server/share/Rejects."), "also a network one: " + line.Text);
        Close(form);
    }

    static void NothingFoundHint()
    {
        foreach (bool sub in new[] { true, false })
        {
            var form = Open("subfolders=" + sub);
            string body = null;
            WithDialog(() => form.AddFromAnotherLaunch(new[] { Folder("empty") }, true), d => body = ((TextBox)Get(d, "_body")).Text);
            Check(body.Contains("turn on Include subfolders") == !sub, "Include subfolders " + (sub ? "on" : "off") + ": " + body);
            Close(form);
        }
    }

    static void DragDialogByTitle()
    {
        var form = Open();
        WithDialog(() => form.AddFromAnotherLaunch(new[] { Folder("empty") }, true), d =>
        {
            var title = (Control)Get(d, "_title");
            Point before = d.Location;
            LeftButton(true);
            Mouse(title, 0x201, 1, 10, 10);
            Mouse(title, 0x200, 1, 40, 25);
            LeftButton(false);
            Check(d.Location == new Point(before.X + 30, before.Y + 15), "a dialog can be dragged by its title");
            Mouse(title, 0x202, 0, 10, 10);
        });
        Close(form);
    }

    static void HugeImage()
    {
        string path = Path.Combine(Folder("huge"), "huge.png");
        using (var b = new Bitmap(24000, 24000, System.Drawing.Imaging.PixelFormat.Format1bppIndexed)) b.Save(path, System.Drawing.Imaging.ImageFormat.Png);
        using (var image = LoadedImage.Load(path)) Check(image.Error == "The image is too large to open.", "an image over 2 GB: " + image.Error);
    }

    // Half an emoji in a file name, which NTFS allows and UTF-8 can't hold.
    static void HalfAnEmoji()
    {
        string p = Folder("half \uD83D folder");
        var files = new[] { Picture(p, "a \uD83D.png"), Picture(p, "b \uDE00\uD83D\uDE00.png"), Picture(p, "c.png") };
        var form = Open("losersFolder=x");
        form.AppSettings.Set("lastFolder", p);
        form.SaveOptions();
        Add(form, files);
        Check(T(form).Remaining == 3, "added");
        string first = T(form).Left;
        Pick(form, true);
        Check(WaitFor(() => File.Exists(DataFile("tournament.txt")) && !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null), "saved");
        form.Close();
        Pump(50);
        Check(form.IsDisposed, "the window closes");
        if (!form.IsDisposed) form.Dispose();
        Tournament saved = null;
        if (File.Exists(DataFile("tournament.txt")))
            using (var r = new StreamReader(DataFile("tournament.txt"))) saved = Tournament.Load(r);
        Check(saved != null && saved.Contains(first) && saved.Remaining == 2 && saved.AliveImages().All(File.Exists), "the saved tournament finds its files");
        Check(Settings.Load().Get("lastFolder", "") == p, "so do the settings");

        string journal = Path.Combine(_temp, "half-picks.txt"), launches = Path.Combine(_temp, "half-launches.txt");
        PickJournal.Append(journal, new PickEntry { Tournament = 1, Played = 0, KeepLeft = true, Left = files[0], Right = files[1] });
        var read = PickJournal.Read(journal);
        Check(read.Count == 1 && read[0].Left == files[0] && read[0].Right == files[1], "so does the picks journal");
        QueuedLaunches.Append(launches, files);
        Check(QueuedLaunches.Read(launches).SequenceEqual(files), "so do queued launches");
        Check(File.ReadAllText(launches).Contains("\uD83D\uDE00.png") && File.ReadAllLines(launches)[2] == files[2].Replace("half \uD83D", "half |uD83D|"),
            "a whole emoji is written as it is");
    }

    static void SettingsHeldOpen()
    {
        File.WriteAllLines(DataFile("settings.ini"), new[] { "theme=light", "loserAction=3" });
        var held = new FileStream(DataFile("settings.ini"), FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        ThreadPool.QueueUserWorkItem(delegate { Thread.Sleep(500); held.Dispose(); });
        var s = Settings.Load();
        Check(s.GetInt("loserAction", 0) == 3, "settings another program holds for a moment are still read");
        held.Dispose();
    }

    // ---------- work that is not repeated ----------

    static byte[] Bytes(Bitmap b)
    {
        var d = b.LockBits(new Rectangle(Point.Empty, b.Size), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb);
        var r = new byte[d.Stride * b.Height];
        Marshal.Copy(d.Scan0, r, 0, r.Length);
        b.UnlockBits(d);
        return r;
    }

    static Bitmap Dots(int w, int h, int alphaFrom)
    {
        var b = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        var r = new Random(w);
        using (var g = Graphics.FromImage(b))
        {
            if (alphaFrom == 255) g.Clear(Color.SteelBlue);
            for (int i = 0; i < 300; i++)
                using (var br = new SolidBrush(Color.FromArgb(r.Next(alphaFrom, 256), r.Next(256), r.Next(256), r.Next(256)))) g.FillEllipse(br, r.Next(w), r.Next(h), r.Next(5, 60), r.Next(5, 60));
        }
        return b;
    }

    static byte[] Saved(Bitmap b, ImageFormat f) { using (var m = new MemoryStream()) { b.Save(m, f); return m.ToArray(); } }

    static byte[] Encoded(WpfImaging.BitmapEncoder encoder, Bitmap b, System.Windows.Media.PixelFormat f)
    {
        byte[] p = Bytes(b);
        var source = WpfImaging.BitmapSource.Create(b.Width, b.Height, 96, 96, System.Windows.Media.PixelFormats.Pbgra32, null, p, b.Width * 4);
        encoder.Frames.Add(WpfImaging.BitmapFrame.Create(new WpfImaging.FormatConvertedBitmap(source, f, null, 0)));
        using (var m = new MemoryStream()) { encoder.Save(m); return m.ToArray(); }
    }

    // A PNG with a gAMA chunk after its header.
    static byte[] WithGamma(byte[] png, uint gamma)
    {
        return WithChunk(png, "gAMA", new[] { (byte)(gamma >> 24), (byte)(gamma >> 16), (byte)(gamma >> 8), (byte)gamma });
    }

    static byte[] WithChunk(byte[] png, string type, byte[] data)
    {
        var chunk = new byte[] { 0, 0, 0, (byte)data.Length }.Concat(type.Select(c => (byte)c)).Concat(data).Concat(new byte[4]).ToArray();
        uint crc = 0xFFFFFFFF;
        for (int i = 4; i < chunk.Length - 4; i++) { crc ^= chunk[i]; for (int k = 0; k < 8; k++) crc = (crc & 1) != 0 ? 0xEDB88320 ^ (crc >> 1) : crc >> 1; }
        crc ^= 0xFFFFFFFF;
        for (int i = 0; i < 4; i++) chunk[chunk.Length - 4 + i] = (byte)(crc >> (24 - 8 * i));
        return png.Take(33).Concat(chunk).Concat(png.Skip(33)).ToArray();
    }

    static byte[] WithoutChunk(byte[] png, string type)
    {
        var rest = png.Take(8).ToList();
        for (int at = 8, n; at < png.Length; at += n)
        {
            n = 12 + (png[at] << 24 | png[at + 1] << 16 | png[at + 2] << 8 | png[at + 3]);
            if (new string(png.Skip(at + 4).Take(4).Select(c => (char)c).ToArray()) != type) rest.AddRange(png.Skip(at).Take(n));
        }
        return rest.ToArray();
    }

    // A JPEG with an EXIF block that says only which way up it is.
    static byte[] WithOrientation(byte[] jpg, int orientation)
    {
        var exif = new byte[] { 0xFF, 0xE1, 0, 34, (byte)'E', (byte)'x', (byte)'i', (byte)'f', 0, 0, (byte)'M', (byte)'M', 0, 42, 0, 0, 0, 8,
            0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, (byte)orientation, 0, 0, 0, 0, 0, 0 };
        return jpg.Take(2).Concat(exif).Concat(jpg.Skip(2)).ToArray();
    }

    // The decoding before DecodeDirect: GDI+, else WIC. Null if neither can.
    static Bitmap DecodedByGdiOrWic(byte[] file)
    {
        using (var m = new MemoryStream(file))
        {
            var bmp = (Bitmap)typeof(LoadedImage).GetMethod("DecodeGdi", Any).Invoke(null, new object[] { m });
            if (bmp != null) return bmp;
            try { return (Bitmap)typeof(LoadedImage).GetMethod("DecodeWic", Any).Invoke(null, new object[] { m }); }
            catch (TargetInvocationException) { return null; }
        }
    }

    // Loading a file gives the pixels that decoding it with GDI+ (or, failing that, WIC) gives, whichever way it went.
    static void LoadedAsBefore()
    {
        var direct = typeof(LoadedImage).GetMethod("DecodeDirect", Any);
        var files = new Dictionary<string, byte[]>();
        byte[] jpg;
        using (var solid = Dots(301, 203, 255)) using (var clear = Dots(301, 203, 0)) using (var alpha = new Bitmap(301, 203, PixelFormat.Format32bppArgb))
        {
            for (int y = 0; y < alpha.Height; y++)
                for (int x = 0; x < alpha.Width; x++) alpha.SetPixel(x, y, Color.FromArgb(x & 255, y, 255 - y, (x + y) & 255));
            jpg = Saved(solid, ImageFormat.Jpeg);
            files["24-bit jpg"] = jpg;
            files["24-bit png"] = Encoded(new WpfImaging.PngBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Bgr24);
            files["32-bit png"] = Saved(clear, ImageFormat.Png);
            files["png of every alpha"] = Saved(alpha, ImageFormat.Png);
            files["png with a see-through colour"] = WithChunk(files["24-bit png"], "tRNS", new byte[] { 0, 70, 0, 130, 0, 180 }); // SteelBlue
            files["png with gamma"] = WithGamma(files["32-bit png"], 100000);
            files["png with text"] = WithChunk(files["24-bit png"], "tEXt", "Comment\0hello".Select(c => (byte)c).ToArray());
            files["png marked sRGB"] = WithChunk(WithoutChunk(WithoutChunk(files["24-bit png"], "iCCP"), "sRGB"), "sRGB", new byte[] { 0 });
            files["png with EXIF"] = WithChunk(files["24-bit png"], "eXIf",
                new byte[] { (byte)'M', (byte)'M', 0, 42, 0, 0, 0, 8, 0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0 }); // orientation 6
            files["png with international text"] = WithChunk(files["24-bit png"], "iTXt", "Comment\0\0\0\0\0hello".Select(c => (byte)c).ToArray());
            using (var b = solid.Clone(new Rectangle(Point.Empty, solid.Size), PixelFormat.Format24bppRgb)) files["24-bit bmp"] = Saved(b, ImageFormat.Bmp);
            files["32-bit bmp"] = Saved(solid, ImageFormat.Bmp);
            files["gray jpg"] = Encoded(new WpfImaging.JpegBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Gray8);
            files["CMYK jpg"] = Encoded(new WpfImaging.JpegBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Cmyk32);
            files["gray png"] = Encoded(new WpfImaging.PngBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Gray8);
            files["48-bit png"] = Encoded(new WpfImaging.PngBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Rgb48);
            files["tiff"] = Saved(clear, ImageFormat.Tiff);
            files["gif"] = Saved(clear, ImageFormat.Gif);
        }
        files["truncated jpg"] = jpg.Take(jpg.Length * 3 / 5).ToArray();
        files["truncated png"] = files["32-bit png"].Take(files["32-bit png"].Length * 3 / 5).ToArray();
        files["empty file"] = new byte[0];

        string p = Folder("as before");
        foreach (var file in files)
        {
            string path = Path.Combine(p, file.Key);
            File.WriteAllBytes(path, file.Value);
            using (var loaded = LoadedImage.Load(path))
            using (var want = DecodedByGdiOrWic(file.Value))
                Check(want == null ? loaded.Bitmap == null && loaded.Error != null
                                   : loaded.Error == null && loaded.Size == want.Size && Bytes(loaded.Bitmap).SequenceEqual(Bytes(want)),
                      "loaded as before: " + file.Key + " " + loaded.Error);
            // Not locked: it can be moved and opened by itself at once.
            File.Move(path, path + " moved");
            using (new FileStream(path + " moved", FileMode.Open, FileAccess.ReadWrite, FileShare.None)) { }
        }
        var straight = new[] { "24-bit jpg", "24-bit png", "32-bit png", "png of every alpha", "24-bit bmp", "png with text", "png marked sRGB" };
        var other = new[] { "gray jpg", "CMYK jpg", "png with EXIF", "png with international text", "png with a see-through colour", "png with gamma", "truncated png" };
        foreach (var name in straight.Concat(other))
            using (var m = new MemoryStream(files[name]))
            using (var b = (Bitmap)direct.Invoke(null, new object[] { m }))
                Check((b != null) == straight.Contains(name), (b != null ? "" : "not ") + "decoded straight by WIC: " + name);

        // Every way up, against GDI+'s own decoding turned by hand.
        var turns = new[] { RotateFlipType.RotateNoneFlipNone, RotateFlipType.RotateNoneFlipX, RotateFlipType.Rotate180FlipNone, RotateFlipType.Rotate180FlipX,
            RotateFlipType.Rotate90FlipX, RotateFlipType.Rotate90FlipNone, RotateFlipType.Rotate270FlipX, RotateFlipType.Rotate270FlipNone };
        for (int o = 1; o <= 8; o++)
        {
            byte[] file = WithOrientation(jpg, o);
            string path = Path.Combine(p, "up " + o + ".jpg");
            File.WriteAllBytes(path, file);
            using (var img = Image.FromStream(new MemoryStream(file)))
            using (var want = new Bitmap(img.Width, img.Height, PixelFormat.Format32bppPArgb))
            {
                typeof(LoadedImage).GetMethod("DrawPixels", Any).Invoke(null, new object[] { img, want });
                want.RotateFlip(turns[o - 1]);
                using (var loaded = LoadedImage.Load(path))
                using (var m = new MemoryStream(file))
                using (var b = (Bitmap)direct.Invoke(null, new object[] { m }))
                    Check(b != null && loaded.Error == null && loaded.Size == want.Size && Bytes(loaded.Bitmap).SequenceEqual(Bytes(want)),
                          "a JPEG of orientation " + o + " is turned as before: " + loaded.Error);
            }
        }
    }

    static void FirstPageOnly()
    {
        using (var first = Dots(301, 203, 255)) using (var second = Dots(207, 111, 255)) using (var m = new MemoryStream())
        {
            var encoder = new WpfImaging.TiffBitmapEncoder();
            foreach (var page in new[] { first, second })
            {
                var source = WpfImaging.BitmapSource.Create(page.Width, page.Height, 96, 96, System.Windows.Media.PixelFormats.Pbgra32, null, Bytes(page), page.Width * 4);
                encoder.Frames.Add(WpfImaging.BitmapFrame.Create(source));
            }
            encoder.Save(m);
            using (var b = (Bitmap)typeof(LoadedImage).GetMethod("DecodeWic", Any).Invoke(null, new object[] { m }))
                Check(b.Size == first.Size && Bytes(b).SequenceEqual(Bytes(first)), "WIC reads the first page of a TIFF");
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    struct MemoryCounters
    {
        public uint Size, PageFaultCount;
        public UIntPtr PeakWorkingSet, WorkingSet, PeakPagedPool, PagedPool, PeakNonPagedPool, NonPagedPool, PagefileUsage, PeakPagefileUsage;
    }

    [DllImport("psapi.dll")]
    static extern bool GetProcessMemoryInfo(IntPtr process, out MemoryCounters counters, uint size);

    static MemoryCounters Memory()
    {
        MemoryCounters c;
        GetProcessMemoryInfo(Process.GetCurrentProcess().Handle, out c, (uint)Marshal.SizeOf(typeof(MemoryCounters)));
        return c;
    }

    // In a process of its own: prints how far loading the file raised the committed memory.
    static int Peak(string path)
    {
        string tiny = path + ".tiny.png";
        using (var b = new Bitmap(8, 8)) b.Save(tiny, ImageFormat.Png);
        LoadedImage.Load(tiny).Dispose(); // loads the codecs
        ulong before = Memory().PagefileUsage.ToUInt64();
        using (var image = LoadedImage.Load(path))
        {
            Console.WriteLine(Memory().PeakPagefileUsage.ToUInt64() - before);
            return image.Error == null ? 0 : 1;
        }
    }

    static unsafe void LoadMemory()
    {
        string path = Path.Combine(Folder("peak"), "noise.png");
        using (var b = new Bitmap(6000, 4000, PixelFormat.Format24bppRgb))
        {
            var d = b.LockBits(new Rectangle(Point.Empty, b.Size), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
            uint r = 1;
            for (int y = 0; y < b.Height; y++)
            {
                byte* p = (byte*)d.Scan0 + (long)y * d.Stride;
                for (int x = 0; x < 3 * b.Width; x++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; p[x] = (byte)(r & 15); }
            }
            b.UnlockBits(d);
            b.Save(path, ImageFormat.Png);
        }
        long file = new FileInfo(path).Length;
        var start = new ProcessStartInfo(Assembly.GetExecutingAssembly().Location, "--peak \"" + path + "\"") { UseShellExecute = false, RedirectStandardOutput = true };
        using (var child = Process.Start(start))
        {
            string output = child.StandardOutput.ReadToEnd();
            child.WaitForExit();
            long peak;
            // The bitmap (92 MB) and then either the file or the halved copies (31 MB): holding the file as well, or a
            // GDI+ copy of it or of the pixels, goes over.
            Check(child.ExitCode == 0 && long.TryParse(output.Trim(), out peak) && peak < 160L * 1024 * 1024,
                  "loading a 6000 x 4000 PNG of " + (file >> 20) + " MB takes under 160 MB: " + output.Trim() + " bytes");
        }
    }

    // The quick way to copy a decoded image gives the pixels that drawing it gives.
    static void SameDecodedPixels()
    {
        var copy = typeof(LoadedImage).GetMethod("CopyPixels", Any);
        var draw = typeof(LoadedImage).GetMethod("DrawPixels", Any);
        var files = new Dictionary<string, byte[]>();
        using (var solid = Dots(301, 203, 255)) using (var clear = Dots(301, 203, 0))
        {
            files["png"] = Saved(clear, ImageFormat.Png);
            files["png with gamma"] = WithGamma(files["png"], 100000);
            files["jpg"] = Saved(solid, ImageFormat.Jpeg);
            files["bmp"] = Saved(solid, ImageFormat.Bmp);
            files["tiff"] = Saved(clear, ImageFormat.Tiff);
            files["gif"] = Saved(clear, ImageFormat.Gif);
            foreach (var f in new[] { PixelFormat.Format1bppIndexed, PixelFormat.Format4bppIndexed, PixelFormat.Format8bppIndexed, PixelFormat.Format24bppRgb, PixelFormat.Format16bppRgb565 })
                using (var b = solid.Clone(new Rectangle(Point.Empty, solid.Size), f)) files[f + " bmp"] = Saved(b, ImageFormat.Bmp);
            using (var b = solid.Clone(new Rectangle(Point.Empty, solid.Size), PixelFormat.Format8bppIndexed))
            {
                var pal = b.Palette;
                for (int i = 0; i < pal.Entries.Length; i += 2) pal.Entries[i] = Color.FromArgb(i, pal.Entries[i]);
                b.Palette = pal;
                files["png with a see-through palette"] = Saved(b, ImageFormat.Png);
            }
            using (var b = (Bitmap)solid.Clone()) { b.SetResolution(300, 72); files["png of 300 x 72 dpi"] = Saved(b, ImageFormat.Png); files["jpg of 300 x 72 dpi"] = Saved(b, ImageFormat.Jpeg); }
            files["gray jpg"] = Encoded(new WpfImaging.JpegBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Gray8);
            files["CMYK jpg"] = Encoded(new WpfImaging.JpegBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Cmyk32);
            files["gray png"] = Encoded(new WpfImaging.PngBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Gray8);
            files["16-bit gray png"] = Encoded(new WpfImaging.PngBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Gray16);
            files["48-bit png"] = Encoded(new WpfImaging.PngBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Rgb48);
            files["64-bit png"] = Encoded(new WpfImaging.PngBitmapEncoder(), clear, System.Windows.Media.PixelFormats.Rgba64);
            files["CMYK tiff"] = Encoded(new WpfImaging.TiffBitmapEncoder(), solid, System.Windows.Media.PixelFormats.Cmyk32);
        }
        foreach (var file in files)
        {
            Image img;
            try { img = Image.FromStream(new MemoryStream(file.Value), false, true); }
            catch (ArgumentException) { Console.WriteLine("      GDI+ can't open the " + file.Key); continue; }
            using (img)
            using (var a = new Bitmap(img.Width, img.Height, PixelFormat.Format32bppPArgb))
            using (var b = new Bitmap(img.Width, img.Height, PixelFormat.Format32bppPArgb))
            {
                bool copied = (bool)copy.Invoke(null, new object[] { img, a });
                draw.Invoke(null, new object[] { img, b });
                byte[] x = Bytes(a), y = Bytes(b);
                Check(copied && x.SequenceEqual(y), "copied and drawn pixels agree: " + file.Key + " (" + img.PixelFormat + ")" + (copied ? ", " + x.Where((v, i) => v != y[i]).Count() + " bytes differ" : ", not copied"));
            }
        }
    }

    static byte[] Painted(CompareView view)
    {
        using (var b = new Bitmap(view.Width, view.Height, PixelFormat.Format32bppRgb))
        {
            using (var g = Graphics.FromImage(b)) Call(view, "OnPaint", new PaintEventArgs(g, view.ClientRectangle));
            return Bytes(b);
        }
    }

    // Which pixels of two 32-bit pictures differ: how many, and the first few.
    static string Difference(byte[] a, byte[] b, int width)
    {
        if (a.Length != b.Length) return " (another size)";
        var at = Enumerable.Range(0, a.Length / 4).Where(i => BitConverter.ToInt32(a, 4 * i) != BitConverter.ToInt32(b, 4 * i)).ToList();
        return at.Count == 0 ? "" : " (" + at.Count + " pixels differ: " + string.Join(", ", at.Take(6).Select(i =>
            i % width + "," + i / width + " " + BitConverter.ToInt32(a, 4 * i).ToString("X8") + " for " + BitConverter.ToInt32(b, 4 * i).ToString("X8"))) + ")";
    }

    // What the view should show: everything drawn anew.
    static byte[] DrawnAnew(CompareView view)
    {
        using (var b = new Bitmap(view.Width, view.Height, PixelFormat.Format32bppRgb))
        {
            using (var g = Graphics.FromImage(b))
            {
                object left = Get(view, "_left"), right = Get(view, "_right");
                bool split = right != null && view.Mode == ViewMode.Split;
                g.Clear(view.BackColor);
                Call(view, "DrawImages", g);
                var panes = new object[2];
                typeof(CompareView).GetMethod("GetPanes", Any).Invoke(view, panes);
                if (split) Call(view, "DrawDivider", g, typeof(CompareView).GetProperty("DividerX", Any).GetValue(view, null));
                Call(view, "DrawLabel", g, left, panes[0], right != null ? "Left" : view.Mode != ViewMode.Flip || Get(view, "_pairRight") == null ? null : view.ShowOther ? "Right" : "Left", false);
                if (right != null) Call(view, "DrawLabel", g, right, panes[1], "Right", split);
                if (view.Loading) Call(view, "DrawPill", g, "Loading…", Get(view, "_bold"), Theme.Text, view.ClientSize.Height / 2);
                if (view.DropHint) Call(view, "DrawDropHint", g);
            }
            return Bytes(b);
        }
    }

    // "Loading…" and the drop hint are drawn over a copy of the pictures, and that copy is never an old one.
    static void PicturesDrawnOnce()
    {
        string p = Folder("still");
        var images = new List<LoadedImage>();
        for (int i = 0; i < 3; i++)
        {
            string path = Path.Combine(p, i + ".png");
            using (var b = Dots(700 + 90 * i, 500 - 70 * i, 40)) b.Save(path, ImageFormat.Png);
            images.Add(LoadedImage.Load(path));
        }
        File.WriteAllText(Path.Combine(p, "bad.png"), "x");
        var bad = LoadedImage.Load(Path.Combine(p, "bad.png"));
        images.Add(bad);
        var before = Theme.Current;
        using (var view = new CompareView { Size = new Size(640, 400), BackColor = Color.Black })
        {
            Action<string> agrees = what =>
            {
                Set(view, "_fast", false);
                byte[] shown = Painted(view), want = DrawnAnew(view);
                Check(shown.SequenceEqual(want), "the pictures are up to date: " + what + Difference(shown, want, view.Width));
            };
            view.ShowPair(images[0], images[1], true);
            agrees("a pair");
            object drawn = Get(view, "_stillOf");
            Check(drawn != null, "a copy is kept");
            view.Loading = true; agrees("Loading"); view.Loading = false;
            view.DropHint = true; agrees("the drop hint"); view.DropHint = false;
            agrees("neither again");
            Check(ReferenceEquals(drawn, Get(view, "_stillOf")), "the pictures weren't drawn again for what is on top of them");

            view.Mode = ViewMode.Split; agrees("split view");
            Set(view, "_split", 0.3f); agrees("the divider moved");
            view.ZoomBy(2f); agrees("zoomed");
            Set(view, "_center", new PointF(0.3f, 0.6f)); agrees("panned");
            view.Mode = ViewMode.SideBySide; agrees("side by side");
            view.ShowPair(images[1], images[2], true); agrees("another pair");
            view.ShowPair(images[2], images[1], true); agrees("swapped");
            view.Size = new Size(500, 420); agrees("resized");
            view.BackColor = Color.White; agrees("another background");
            view.ShowPair(images[0], bad, true); agrees("an image that can't be opened");
            view.UseComfortableType(true); agrees("other type");
            Theme.Current = Theme.IsLight ? Palette.Dark : Palette.Light; agrees("the other theme");
            view.ShowSingle(images[0], null, true); agrees("a single image");
            view.ShowPair(bad, bad, true);
            view.Mode = ViewMode.Split;
            view.DropHint = true; agrees("two images that can't be opened"); view.DropHint = false;

            Set(view, "_fast", true);
            Painted(view);
            Set(view, "_fast", false);
            view.ShowMessage("none");
            Check(Get(view, "_still") == null, "without pictures no copy is kept");
        }
        Theme.Current = before;
        foreach (var i in images) i.Dispose();
    }

    // What only Windows Imaging Component opens (the test file is JPEG XR, whose codec is part of Windows).
    static void WicDecoding()
    {
        string p = Folder("wic");
        using (var solid = Dots(1301, 803, 255))
        {
            var encoder = new WpfImaging.WmpBitmapEncoder { Lossless = true };
            byte[] file = Encoded(encoder, solid, System.Windows.Media.PixelFormats.Bgr24);
            File.WriteAllBytes(Path.Combine(p, "a.wdp"), file);
            using (var i = LoadedImage.Load(Path.Combine(p, "a.wdp")))
                Check(i.Error == null && i.Mips.Count == 2 && Bytes(i.Bitmap).SequenceEqual(Bytes(solid)), "a JPEG XR file has its exact pixels: " + i.Error);
        }
    }

    static List<LoadedImage> Loaded(string folder, int count)
    {
        var images = new List<LoadedImage>();
        for (int i = 0; i < count; i++)
        {
            string path = Path.Combine(Folder(folder), i + ".png");
            using (var b = Dots(1500 + 90 * i, 1200 - 70 * i, i % 2 == 0 ? 255 : 40)) b.Save(path, ImageFormat.Png);
            images.Add(LoadedImage.Load(path));
        }
        return images;
    }

    // The next pair is drawn ahead, shown from there, and never shown as it was drawn for another view of it.
    static void DrawnAhead()
    {
        var i = Loaded("ahead", 6);
        using (var view = new CompareView { Size = new Size(640, 400), BackColor = Color.Black })
        {
            Action<string> agrees = what => Check(Painted(view).SequenceEqual(DrawnAnew(view)), "drawn ahead, the pictures are right: " + what);
            Action settle = () => Set(view, "_fast", false);
            Action<string, Action> next = (what, change) =>
            {
                view.ShowPair(i[0], i[1], true); settle();
                view.Prepare(i[2], i[3], true);
                Painted(view);
                Check(Get(view, "_nextTask") != null, "the next pair is being drawn: " + what);
                change();
                view.ShowPair(i[2], i[3], true); settle();
                agrees(what);
                view.Prepare(i[4], i[5], true);
                agrees(what + ", and the pair after it is prepared");
            };
            view.ShowPair(i[0], i[1], true);
            Painted(view);
            view.Prepare(i[2], i[3], true);
            object ahead = Get(view, "_next");
            view.ShowPair(i[2], i[3], true);
            agrees("the next pair");
            Check(ahead != null && ReferenceEquals(ahead, Get(view, "_still")), "it is the picture that was drawn ahead");
            Check(Get(view, "_next") == null, "with nothing more to prepare, no spare picture is kept");

            next("nothing changed", () => { });
            next("resized", () => view.Size = new Size(700, 380));
            next("split view", () => view.Mode = ViewMode.Split);
            next("the divider moved", () => Set(view, "_split", 0.3f));
            next("another background", () => view.BackColor = Color.White);
            next("zoomed and painted meanwhile", () => { view.ZoomBy(3f); Painted(view); });
            next("painted in high quality meanwhile", () => { view.ZoomBy(3f); settle(); Painted(view); });
            next("drawn small meanwhile", () => { view.Size = new Size(300, 200); Painted(view); });

            // Keep zoom: the next pair is drawn as this one is looked at, again after each change.
            view.ShowPair(i[0], i[1], true); view.ZoomBy(2f); settle(); Painted(view);
            view.Prepare(i[2], i[3], false);
            view.ZoomBy(1.5f); settle(); Painted(view);
            ahead = Get(view, "_next");
            view.ShowPair(i[2], i[3], false);
            agrees("Keep zoom");
            Check(ReferenceEquals(ahead, Get(view, "_still")), "Keep zoom: from the picture drawn ahead");

            // Shown at another zoom than expected, while the worker still has the images.
            view.ShowPair(i[0], i[1], true); settle(); Painted(view);
            view.Prepare(i[2], i[3], true);
            view.ShowPair(i[2], i[3], true); view.ZoomBy(2f); Painted(view); settle();
            agrees("zoomed at once");

            // Freed before it was shown (Undo), or the tournament ended.
            view.ShowPair(i[0], i[1], true); settle(); Painted(view);
            view.Prepare(i[4], i[5], true);
            view.Forget(i[5]);
            i[5].Dispose();
            Check(Get(view, "_nextTask") == null && Get(view, "_next") == null, "a freed image is no longer drawn");
            agrees("after freeing the next pair");
            view.Prepare(i[2], i[3], true);
            view.ShowMessage("none");
            Check(Get(view, "_nextTask") == null, "nor is anything without a tournament");
        }
        foreach (var x in i) x.Dispose();
    }

    static void DrawnAheadInTheWindow()
    {
        string p = Folder("ahead window");
        var files = Enumerable.Range(0, 9).Select(n => { string f = Path.Combine(p, n + ".png"); using (var b = Dots(900 + n, 700, 40)) b.Save(f, ImageFormat.Png); return f; }).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        var view = (CompareView)Get(form, "_view");
        int ahead = 0;
        for (int n = 0; n < 5; n++)
        {
            WaitFor(() => (bool)Get(form, "_ready"));
            WaitFor(() => Get(view, "_nextTask") != null || n >= 4);
            object next = Get(view, "_next");
            Pick(form, n % 2 == 0);
            if (next != null && ReferenceEquals(next, Get(view, "_still"))) ahead++;
            Check(Painted(view).SequenceEqual(DrawnAnew(view)), "pick " + (n + 1) + ": the pictures are right");
            if (n == 2) { Call(form, "Undo"); Pump(100); WaitFor(() => (bool)Get(form, "_ready")); Check(Painted(view).SequenceEqual(DrawnAnew(view)), "and after Undo"); }
        }
        Check(ahead >= 3, "pairs shown from the picture drawn ahead: " + ahead);
        Close(form);
    }

    // A decode still running counts against the budget, and a preload refused for that is asked again once it is done.
    static void PreloadsWithinBudget()
    {
        string p = Folder("budget");
        string a = Picture(p, "a.png"), b = Picture(p, "b.png");
        var form = Open();
        var cache = (System.Collections.IDictionary)Get(form, "_cache");
        var entryType = typeof(MainForm).GetNestedType("CacheEntry", Any);
        Action<string, System.Threading.Tasks.Task<LoadedImage>> put = (path, task) =>
        {
            object entry = Activator.CreateInstance(entryType, true);
            Set(entry, "Task", task);
            Set(entry, "Cancel", new CancellationTokenSource());
            cache[path] = entry;
        };
        foreach (var name in new[] { "big 1", "big 2" })
        {
            var big = new LoadedImage(); // only its sizes, no bitmaps
            var sizes = (List<Size>)Get(big, "_sizes");
            for (int s = 11000; ; s /= 2) { sizes.Add(new Size(s, s)); if (s <= 1024) break; }
            put(name, System.Threading.Tasks.Task.FromResult(big));
        }
        var running = new System.Threading.Tasks.TaskCompletionSource<LoadedImage>();
        put(a, running.Task);

        Call(form, "Preload", (object)new[] { a, b });
        Check(!cache.Contains(b), "no second preload while the first very large one is running");
        Call(form, "PrepareNext", a, b, Get(form, "_showToken"));
        Check(!cache.Contains(b), "nor yet when the next pair is to be drawn ahead");
        running.SetResult(LoadedImage.Load(a));
        Check(WaitFor(() => cache.Contains(b)), "once the first one's size is known, the second is preloaded");
        var view = Get(form, "_view");
        Check(WaitFor(() => Get(view, "_plan") != null), "and the pair is handed to the view");
        Call(form, "TrimCache", (object)new string[0]);
        Close(form);
    }

    // The quick drawing while something moves shows what the settled one shows, only a little softer.
    static void FastDrawing()
    {
        var i = Loaded("fast", 2);
        using (var view = new CompareView { Size = new Size(901, 603), BackColor = Color.FromArgb(200, 90, 30) })
            foreach (var mode in new[] { ViewMode.SideBySide, ViewMode.Split })
                foreach (float zoom in new[] { 1f, 1.7f, 5f, 60f })
                {
                    view.Mode = mode;
                    view.ShowPair(i[0], i[1], true);
                    if (zoom > 1f) { view.ZoomBy(zoom); Set(view, "_center", new PointF(0.42f, 0.55f)); }
                    Set(view, "_fast", false);
                    byte[] fine = Painted(view);
                    Set(view, "_stillOf", null);
                    Set(view, "_fast", true);
                    byte[] fast = Painted(view);
                    Set(view, "_fast", false);
                    long sum = 0; int far = 0;
                    for (int n = 0; n < fine.Length; n++) { int d = Math.Abs(fine[n] - fast[n]); sum += d; if (d > 60) far++; }
                    double mean = sum / (double)fine.Length;
                    Check(mean < 1.5 && far < fine.Length / 50, string.Format("quick and settled drawing agree, {0} at {1}x: {2:0.00} apart on average, {3} of {4} far off", mode, zoom, mean, far, fine.Length));
                    Check(Painted(view).SequenceEqual(fine), "and it settles to the same picture");
                }
        foreach (var x in i) x.Dispose();
    }

    static Tournament SavedState()
    {
        using (var r = new StreamReader(DataFile("tournament.txt"))) return Tournament.Load(r);
    }

    // tournament.txt is written on a worker thread, with the picks, New Tournament and closing in any order around it.
    static void SavedWhilePlaying()
    {
        string p = Folder("saving");
        var files = Enumerable.Range(0, 12).Select(n => Picture(p, n + ".png")).ToArray();
        var form = Open("loserAction=3");
        Add(form, files);
        Check(WaitFor(() => File.Exists(DataFile("tournament.txt"))), "a new tournament is saved");
        for (int n = 0; n < 3; n++) { Pick(form, true); Call(form, "OnSaveTimer"); }
        Check(WaitFor(() => !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null) && SavedState().MatchesPlayed == 3, "picks made during a save are saved after it");

        Set(form, "_stateDue", true); Call(form, "OnSaveTimer");
        Check(Get(form, "_saving") != null, "a save is under way");
        form.NewTournament(false);
        Check(!File.Exists(DataFile("tournament.txt")), "New Tournament during a save deletes the file");
        Pump(300);
        Check(!File.Exists(DataFile("tournament.txt")), "and the save doesn't bring it back");

        Add(form, files);
        Pick(form, false);
        Set(form, "_stateDue", true); Call(form, "OnSaveTimer");
        Pick(form, false);
        Close(form);
        Check(SavedState().MatchesPlayed == 2 && !File.Exists(DataFile("tournament.txt.tmp")), "closing during a save keeps the last pick");

        form = Open("loserAction=3");
        Add(form, files);
        WaitFor(() => !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null);
        using (new FileStream(DataFile("tournament.txt"), FileMode.Open, FileAccess.Read, FileShare.None))
        {
            Pick(form, true);
            Call(form, "OnSaveTimer");
            Check(WaitFor(() => Get(form, "_saving") == null) && (bool)Get(form, "_stateDue"), "a save that fails stays due");
        }
        Check(WaitFor(() => !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null) && SavedState().MatchesPlayed == 1, "and is tried again");

        // A save overtaken by an undo and a new pick of the same match: that pick's journal line stays.
        string picks = DataFile("picks.txt");
        var before = T(form).CopyToSave();
        int undos = (int)Get(form, "_undos");
        Call(form, "Undo");
        WaitFor(() => !(bool)Get(form, "_busy"));
        WaitFor(() => !(bool)Get(form, "_stateDue") && Get(form, "_saving") == null);
        PickJournal.Append(picks, new PickEntry { Tournament = T(form).Id, Played = T(form).MatchesPlayed, KeepLeft = true, Left = T(form).Left, Right = T(form).Right });
        Call(form, "WriteState", before, new Func<bool>(() => (int)Get(form, "_undos") == undos));
        Check(PickJournal.Read(picks).Count == 1, "a save from before an undo leaves the new pick's journal line");
        Call(form, "WriteState", before, null);
        Check(PickJournal.Read(picks).Count == 0, "any other save prunes it");
        Close(form);
    }

    // The first pair is decoded while the Resume question is open, and freed if the answer is Start over.
    static void ResumedPairReady()
    {
        string p = Folder("resumed");
        var files = Enumerable.Range(0, 4).Select(n => Picture(p, n + ".png")).ToArray();
        foreach (bool resume in new[] { true, false })
        {
            var form = Open();
            var t = new Tournament();
            t.Start(files);
            using (var w = new StreamWriter(DataFile("tournament.txt"))) t.Save(w);
            var cache = (System.Collections.IDictionary)Get(form, "_cache");
            bool decoded = false;
            WithDialog(() => Call(form, "OfferResume"), d =>
            {
                decoded = cache.Contains(files[0]) && cache.Contains(files[1]);
                d.DialogResult = resume ? DialogResult.Yes : DialogResult.No;
            });
            Check(decoded, "the pair is decoded during the question");
            if (resume) Check(WaitFor(() => (bool)Get(form, "_ready")) && T(form).Left == files[0], "and shown after Resume");
            else Check(cache.Count == 0 && T(form).IsEmpty, "Start over frees it");
            Close(form);
        }
    }

    static void MissingInOrder()
    {
        string p = Folder("missing");
        var files = Enumerable.Range(0, 300).Select(n => Path.Combine(p, n + ".png")).ToList();
        for (int n = 0; n < files.Count; n++) if (n % 3 != 0) File.WriteAllText(files[n], "");
        Check(MainForm.MissingFiles(files).SequenceEqual(files.Where((f, n) => n % 3 == 0)), "missing images are found, in order");
        foreach (var n in new[] { "2.png", "10.png", "1.png" }) File.WriteAllText(Path.Combine(Folder("order"), n), "");
        foreach (var n in new[] { "02.png", "10.png", "01.png" }) File.WriteAllText(Path.Combine(Folder("in order"), n), "");
        Check(string.Join(" ", Scan("", Folder("order")).Select(Path.GetFileName)) == "1.png 2.png 10.png", "a scan is in natural order");
        Check(string.Join(" ", Scan("", Folder("in order")).Select(Path.GetFileName)) == "01.png 02.png 10.png", "also when it was in order to begin with");
    }

    static void NoRepeatedLayout()
    {
        var form = Open();
        var layout = form.CurrentLayout;
        Control header = (Control)Get(layout, "_header"), bar = (Control)Get(layout, "_pickBar"), modes = (Control)Get(layout, "_viewSwitch");
        int headers = 0, bars = 0, switches = 0;
        header.Layout += (s, e) => { if (e.AffectedControl == header && e.AffectedProperty == "Bounds") headers++; };
        bar.Layout += (s, e) => { if (e.AffectedControl == bar && e.AffectedProperty == "Bounds") bars++; };
        modes.Layout += delegate { switches++; };
        foreach (int width in new[] { 900, 1000, 1010, 1455, 1470, 1200, 850 })
        {
            headers = bars = 0;
            form.Width = width;
            int once = headers, onceBar = bars;
            Check(once <= 1 && onceBar <= 1, "one layout for a resize to " + form.Width + ": header " + once + ", pick bar " + onceBar);
            Func<string> places = () => string.Join(" ", header.Controls.Cast<Control>().Concat(bar.Controls.Cast<Control>()).Concat(modes.Controls.Cast<Control>()).Select(c => c.Bounds.ToString()));
            string now = places();
            switches = 0;
            header.PerformLayout();
            bar.PerformLayout();
            Check(switches == 0, "laying the header out again leaves the view switch alone");
            modes.PerformLayout();
            Check(places() == now, "and everything is already in its place");
        }
        Close(form);
    }

    static void LogoLoadedOnce()
    {
        var form = Open();
        object logo = Get(form, "_logo");
        Check(logo != null, "there is a logo");
        form.RebuildLayout();
        Check(ReferenceEquals(logo, Get(form, "_logo")), "a rebuilt layout keeps the logo");
        form.SetLightMode(true);
        var light = (Bitmap)Get(form, "_logo");
        Check(!ReferenceEquals(logo, light) && ReferenceEquals(light, ((CompareView)Get(form, "_view")).Logo) && light.Width > 0, "the light theme has its own");
        form.SetLightMode(false);
        Close(form);
    }

    static void SettingsWrittenOnChange()
    {
        var form = Open();
        form.SaveOptions();
        string file = DataFile("settings.ini");
        Func<bool> written = () => { bool r = !File.ReadAllText(file).StartsWith("untouched"); File.WriteAllText(file, "untouched"); return r; };
        written();
        form.SaveOptions();
        Check(!written(), "unchanged settings aren't written again");
        form.LosersFolder = "Rejects";
        form.SaveOptions();
        Check(File.ReadAllText(file).Contains("losersFolder=Rejects"), "a changed one is");
        written();
        File.Delete(file);
        form.SaveOptions();
        Check(File.Exists(file), "a missing file is written again");
        Close(form);

        var s = Settings.Load();
        s.Set("x", 1);
        using (new FileStream(file, FileMode.Open, FileAccess.ReadWrite, FileShare.None)) Check(!s.Save(), "a held file can't be saved");
        Check(s.Save() && File.ReadAllText(file).Contains("x=1"), "the next save writes what that one couldn't");
        s.Remove("x");
        Check(s.Save() && !File.ReadAllText(file).Contains("x=1"), "a removed setting is a change");
    }

    static void UndoStopsAtDeleted()
    {
        string p = Folder("deleted");
        var form = Open("loserAction=3");
        Add(form, Enumerable.Range(1, 5).Select(i => Picture(p, i + ".png")).ToArray());
        var history = (System.Collections.ICollection)Get(form, "_history");
        Pick(form, true);
        Check(history.Count == 1, "a pick that keeps the file can be undone");
        Set(form, "_loserAction", 2);
        Set(form, "_deleteConfirmed", true);
        Pick(form, true);
        Check(history.Count == 0, "nothing is kept for undo behind a deleted loser");
        Set(form, "_loserAction", 3);
        Pick(form, true);
        Check(history.Count == 1, "a later pick can be undone");
        int played = T(form).MatchesPlayed;
        form.Undo();
        Check(WaitFor(() => T(form).MatchesPlayed == played - 1 && !(bool)Get(form, "_busy")), "and is");
        form.Undo();
        Pump(50);
        Check(T(form).MatchesPlayed == played - 1, "but not the one that deleted");
        Close(form);
    }

    static void OldLookFonts()
    {
        var form = Open("ui=old");
        var old = form.CurrentLayout;
        var big = (Font)Get(old, "_bigFont");
        var status = (Font)Get(old, "_statusFont");
        form.RebuildLayout();
        Pump(50);
        Check(form.CurrentLayout != old && !Alive(big) && !Alive(status), "the old look's fonts go with its layout");
        Check(Alive((Font)Get(form.CurrentLayout, "_bigFont")), "the new layout has its own");
        Close(form);
    }

    static bool Alive(Font f) { try { return f.GetHeight() > 0; } catch (ArgumentException) { return false; } }

    static void Recycling()
    {
        string path = Picture(Folder("recycle"), "gone.png");
        Check(RecycleBin.Send(null, path) && !File.Exists(path), "a file is sent to the Recycle Bin");
    }

    // ---------- fixes of 1.8.7 ----------

    static void WriteSaved(params string[] files)
    {
        var t = new Tournament();
        t.Start(files);
        using (var w = new StreamWriter(DataFile("tournament.txt"))) t.Save(w);
    }

    static string[] Pictures(string folder, int count) { return Enumerable.Range(1, count).Select(n => Picture(folder, n + ".png")).ToArray(); }

    static void ClosedBeforeShown()
    {
        var files = Pictures(Folder("early close"), 4);
        var form = Open(f => { WriteSaved(files); f.Load += delegate { f.Close(); }; }, new string[0]);
        Close(form);
        Check(File.Exists(DataFile("tournament.txt")) && SavedState().Remaining == 4, "a close before the window is shown keeps the saved tournament");
    }

    static void DismissedResume()
    {
        var files = Pictures(Folder("dismissed"), 4);
        foreach (string how in new[] { "Esc", "X", "Alt+F4", "Start over" })
        {
            var form = Open();
            WriteSaved(files);
            WithDialog(() => Call(form, "OfferResume"), d =>
            {
                if (how == "Esc") Call(d, "ProcessDialogKey", Keys.Escape);
                else if (how == "X") ((IButtonControl)Get(d, "_close")).PerformClick();
                else if (how == "Alt+F4") d.Close();
                else ((IButtonControl)Get(d, "_no")).PerformClick();
            });
            Pump(50);
            bool kept = File.Exists(DataFile("tournament.txt"));
            Check(kept == (how != "Start over"), how + " on the Resume question " + (how == "Start over" ? "deletes" : "keeps") + " the saved tournament");
            Close(form);
            Check(File.Exists(DataFile("tournament.txt")) == kept, "and closing the app changes nothing");
        }
    }

    static void PickRefused(MainForm form, string expected, string what)
    {
        Pump(300);
        int played = T(form).MatchesPlayed;
        string said = null;
        WithDialog(() => Call(form, "Choose", true), d => said = ((TextBox)Get(d, "_body")).Text);
        Check(WaitFor(() => !(bool)Get(form, "_busy")) && T(form).MatchesPlayed == played, what + " isn't recorded");
        Check(said != null && said.Contains(expected), "and the message says why: " + said);
    }

    static void UnpluggedDrive()
    {
        string p = Folder("subst");
        Pictures(p, 4);
        string drive = "XYWVUTSRQ".Select(c => c + ":").First(d => !Directory.Exists(d + "\\"));
        RunCmd("/c subst " + drive + " \"" + p + "\"");
        try
        {
            var form = Open();
            Add(form, Enumerable.Range(1, 4).Select(n => drive + "\\" + n + ".png").ToArray());
            RunCmd("/c subst " + drive + " /d");
            Check(!Directory.Exists(drive + "\\"), "the drive is gone");
            PickRefused(form, "can't be reached", "a pick with the drive unplugged");
            RunCmd("/c subst " + drive + " \"" + p + "\"");
            Pick(form, true);
            Check(File.Exists(Path.Combine(p, "Losers", "2.png")), "with the drive back the same pick works");
            Close(form);
        }
        finally { RunCmd("/c subst " + drive + " /d"); }
    }

    static void LoserAlreadyGone()
    {
        string p = Folder("gone"), deep = Folder("gone", "deep");
        var form = Open();
        Add(form, Picture(p, "1.png"), Picture(p, "2.png"), Picture(p, "3.png"), Picture(deep, "4.png"));
        File.Delete(T(form).Right);
        Pick(form, true);
        Directory.Delete(deep, true);
        Pick(form, true);
        Check(T(form).MatchesPlayed == 2, "a loser that was deleted, or its folder, still counts as handled");
        Close(form);
    }

    static void MoveToAnotherDrive()
    {
        string here = Path.GetPathRoot(_temp), other = null;
        foreach (var d in DriveInfo.GetDrives().Where(d => d.IsReady && d.DriveType == DriveType.Fixed && !string.Equals(d.Name, here, StringComparison.OrdinalIgnoreCase)))
        {
            other = Path.Combine(d.Name, Path.GetFileName(_temp));
            try { Directory.CreateDirectory(other); break; }
            catch (IOException) { other = null; }
            catch (UnauthorizedAccessException) { other = null; }
        }
        if (other == null) { Console.WriteLine("skip: no second drive to move to"); return; }
        try
        {
            string p = Folder("two drives");
            var form = Open("losersFolder=" + other);
            Add(form, Pictures(p, 4));
            string loser = T(form).Right;
            using (new FileStream(loser, FileMode.Open, FileAccess.Read, FileShare.Read))
                PickRefused(form, "used by another process", "a move of a file that is open elsewhere");
            Check(File.Exists(loser) && Directory.GetFiles(other).Length == 0, "the original stays, and no copy");
            // Windows' documentation says such a move can end as a copy: it doesn't when the file may not be deleted.
            string me = Environment.UserDomainName + "\\" + Environment.UserName;
            RunCmd("/c icacls \"" + p + "\" /deny \"" + me + "\":(DC) & icacls \"" + loser + "\" /deny \"" + me + "\":(DE)");
            try
            {
                PickRefused(form, "", "a pick whose loser may not be deleted");
                Check(File.Exists(loser) && Directory.GetFiles(other).Length == 0, "the original stays, and no copy");
            }
            finally { RunCmd("/c icacls \"" + p + "\" /remove:d \"" + me + "\" & icacls \"" + loser + "\" /remove:d \"" + me + "\""); }
            loser = T(form).Right;
            Pick(form, true);
            Check(!File.Exists(loser) && File.Exists(Path.Combine(other, Path.GetFileName(loser))), "a move to another drive still works");
            Close(form);
        }
        finally { Directory.Delete(other, true); }
    }

    static void UndoDuringAScan()
    {
        string p = Folder("undo in scan"), extra = Picture(Folder("undo in scan 2"), "9.png");
        var form = Open();
        Add(form, Pictures(p, 4));
        Pick(form, true);
        string moved = Path.Combine(p, "Losers", "2.png");
        Check(File.Exists(moved), "the loser was moved");
        Set(form, "_collecting", true);
        form.Undo();
        Check(WaitFor(() => T(form).MatchesPlayed == 0 && !(bool)Get(form, "_busy")), "undone during a scan");
        Call(form, "AddFound", new List<string> { moved, extra });
        Check(!T(form).Contains(moved) && T(form).Contains(extra), "the image moved back isn't added again under its old name");
        WaitFor(() => (bool)Get(form, "_ready"));
        Pick(form, true);
        if (!T(form).Contains(moved)) Call(form, "AddFound", new List<string> { moved }); // a notice otherwise, which nothing answers
        Check(File.Exists(moved) && T(form).Contains(moved), "picked again, it can be added from the Losers folder");
        Set(form, "_collecting", false);
        Close(form);
    }

    static void SendNoteCleared()
    {
        foreach (string ui in new[] { "new", "old" })
        {
            var form = Open("ui=" + ui, "loserAction=3");
            Add(form, Pictures(Folder("note " + ui), 2));
            Pick(form, true);
            Set(form, "_sendNote", "Asked the launcher");
            var line = (Control)Get(form.CurrentLayout, ui == "new" ? "_line" : "_lblStatus");
            form.CurrentLayout.ShowStatus(new StatusInfo { Champion = T(form).Champion, SendNote = "Asked the launcher", MatchesPlayed = 1, TotalMatches = 1 });
            Check(line.Text.Contains("Asked the launcher"), "the note shows (" + ui + " look)");
            Call(form, "UpdateSendButton");
            Check(!line.Text.Contains("Asked the launcher"), "and goes from the status line when it ends early");
            Close(form);
        }
    }

    static void ChampionFileGone()
    {
        var form = Open("loserAction=3");
        Add(form, Pictures(Folder("champion gone"), 2));
        Pick(form, true);
        File.Delete(T(form).Champion);
        Pump(300);
        string said = null;
        // Before this fix Explorer opened on some other folder: don't start it here.
        if (typeof(MainForm).GetMethod("ExplorerStart", Any) == null) Check(false, "Show in Explorer looks whether the champion is there");
        else
        {
            WithDialog(() => form.OnLeftButton(), d => said = d.Text);
            Check(said != null && said.Contains("could not be found"), "Show in Explorer says the champion's file is gone: " + said);
        }
        Close(form);
    }

    static void ExplorerByFullPath()
    {
        var m = typeof(MainForm).GetMethod("ExplorerStart", Any);
        var info = m == null ? null : (ProcessStartInfo)m.Invoke(null, new object[] { @"C:\a b\c.png" });
        Check(info != null && Path.IsPathRooted(info.FileName) && File.Exists(info.FileName) && !info.UseShellExecute
            && info.Arguments == "/select,\"C:\\a b\\c.png\"", "Explorer is started by its full path");
    }

    static void ErrorTexts()
    {
        string p = Folder("errors");
        foreach (string ext in new[] { ".heic", ".HEIF", ".avif", ".webp" })
        {
            string f = Path.Combine(p, "x" + ext);
            File.WriteAllText(f, "not a picture at all");
            using (var image = LoadedImage.Load(f))
                Check(image.Error != null && image.Error.Contains("Microsoft Store") == (ext != ".webp"), ext + ": " + image.Error);
        }
        var m = typeof(LoadedImage).GetMethod("NewBitmap", Any);
        Exception thrown = null;
        try { if (m != null) ((Bitmap)m.Invoke(null, new object[] { 40000, 40000 })).Dispose(); }
        catch (TargetInvocationException ex) { thrown = ex.InnerException; }
        Check(thrown is OutOfMemoryException, "a picture that doesn't fit in memory is reported as too large");
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr FindWindow(string windowClass, string title);

    [DllImport("user32.dll")]
    static extern bool PostMessage(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam);

    // Answers the folder dialog with OK or Cancel, twice each: its start folder is what OK picks.
    static void FolderDialog()
    {
        string start = Folder("pick me");
        foreach (int button in new[] { 1, 1, 2, 2 })
        {
            string got;
            using (var timer = new Timer { Interval = 500 })
            {
                timer.Tick += delegate
                {
                    IntPtr dialog = FindWindow("#32770", "Pick a test folder");
                    if (dialog != IntPtr.Zero) PostMessage(dialog, 0x111, (IntPtr)button, IntPtr.Zero);
                };
                timer.Start();
                got = FolderPicker.Show(null, "Pick a test folder", start);
            }
            Check(got == (button == 1 ? start : null), "the folder dialog, " + (button == 1 ? "OK" : "Cancel") + ": " + (got ?? "nothing"));
        }
    }

    // ---------- the .bat files and build.ps1 ----------

    static string Source { get { return Path.GetDirectoryName(Path.GetDirectoryName(Path.GetFullPath(Application.ExecutablePath))); } }

    static string RunCmd(string arguments, params string[] env)
    {
        var info = new ProcessStartInfo("cmd.exe", arguments)
        {
            UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, WorkingDirectory = _temp,
        };
        for (int i = 0; i < env.Length; i += 2) info.EnvironmentVariables[env[i]] = env[i + 1];
        using (var p = Process.Start(info))
        {
            var err = p.StandardError.ReadToEndAsync();
            var output = p.StandardOutput.ReadToEndAsync();
            p.StandardInput.WriteLine("y");
            for (int i = 0; i < 3; i++) p.StandardInput.WriteLine();
            p.StandardInput.Close();
            if (!p.WaitForExit(180000)) { p.Kill(); return "timed out"; }
            // A started app can keep the pipes open: don't wait for their end.
            return (output.Wait(3000) ? output.Result : "") + (err.Wait(3000) ? err.Result : "");
        }
    }

    static void LaunchBat()
    {
        string dir = Folder("launch (x) & y"), bin = Folder("launch (x) & y", "bin"), record = Path.Combine(_temp, "args.txt");
        string bat = Path.Combine(dir, "launch.bat");
        File.Copy(Path.Combine(Source, "launch.bat"), bat);
        File.Copy(Application.ExecutablePath, Path.Combine(bin, "RulZ Image Tournament.exe"));
        Func<string, string> run = arguments =>
        {
            File.Delete(record);
            string text = RunCmd(arguments, "RULZ_TEST_RECORD", record);
            var clock = Stopwatch.StartNew();
            while (clock.ElapsedMilliseconds < 5000)
            {
                try { return string.Join(" + ", File.ReadAllLines(record)) + (text.Contains("not recognized") ? " " + text : ""); }
                catch (IOException) { Thread.Sleep(50); }
            }
            return "not started: " + text;
        };
        // As Explorer starts it: quotes only around paths with spaces.
        string got = run("/c \"\"" + bat + "\" C:\\p\\cats&dogs!.jpg \"C:\\p q\\a & b.jpg\" C:\\p\\c^d.jpg\"");
        Check(got == @"C:\p\cats&dogs!.jpg + C:\p q\a & b.jpg + C:\p\c^d.jpg", "launch.bat passes dropped names with &: " + got);
        got = run("/c \"\"" + bat + "\" \"");
        Check(got == "", "launch.bat without files: " + got);
        got = run("/c call \"" + bat + "\" \"C:\\p q\\a.jpg\" C:\\p\\b.jpg");
        Check(got == @"C:\p q\a.jpg + C:\p\b.jpg", "launch.bat called from a script: " + got);
    }

    static void LaunchBatFailedBuild()
    {
        string dir = Folder("nobuild"), marker = Path.Combine(_temp, "marker.txt");
        File.Copy(Path.Combine(Source, "launch.bat"), Path.Combine(dir, "launch.bat"));
        File.WriteAllText(Path.Combine(dir, "build.ps1"), "exit 1");
        string text = RunCmd("/c \"\"" + Path.Combine(dir, "launch.bat") + "\" C:\\p\\a&echo.>marker.txt&b.jpg\"");
        Check(text.Contains("Build failed.") && !File.Exists(marker), "after a failed build, launch.bat runs no part of a dropped name as a command: " + text);
    }

    static void UninstallBat()
    {
        string data = Folder("un", "data"), empty = Folder("un", "none");
        foreach (var f in new[] { "settings.ini", "tournament.txt", "picks.txt", "launches.txt", "startup.profile", "tournament.txt.unreadable-20260102-030405", "results-3.txt", "results-12.txt", "results-4.txt.tmp" })
            File.WriteAllText(Path.Combine(data, f), "x");
        RunCmd("/c \"\"" + Path.Combine(Source, "uninstall.bat") + "\"\"", "RULZ_INSTALL_DIR", empty, "RULZ_START_MENU", empty,
            "RULZ_DESKTOP", empty, "RULZ_SENDTO", empty, "RULZ_DATA_DIR", data);
        Check(!Directory.Exists(data), "uninstall.bat deletes all the saved data when asked to: "
            + (Directory.Exists(data) ? string.Join(", ", Directory.GetFiles(data).Select(Path.GetFileName)) : "gone"));

        string alone = Path.Combine(Folder("un", "alone"), "uninstall.bat");
        File.Copy(Path.Combine(Source, "uninstall.bat"), alone);
        string text = RunCmd("/c \"\"" + alone + "\"\"", "RULZ_INSTALL_DIR", empty, "RULZ_START_MENU", empty,
            "RULZ_DESKTOP", empty, "RULZ_SENDTO", empty, "RULZ_DATA_DIR", data);
        Check(text.Contains("not every shortcut"), "uninstall.bat without its script says the shortcuts are left: " + text);
    }

    static void CopySource(string to)
    {
        foreach (var f in Directory.GetFiles(Source, "*", SearchOption.AllDirectories))
        {
            string rel = f.Substring(Source.Length + 1);
            if (rel.StartsWith("bin\\") || rel.StartsWith("docs\\")) continue;
            Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(to, rel)));
            File.Copy(f, Path.Combine(to, rel));
        }
    }

    static void InstallBat()
    {
        string src = Folder("inst", "src");
        CopySource(src);
        string start = Folder("inst", "start"), desktop = Folder("inst", "OneDrive - Contoso (UK)", "Desktop"), send = Folder("inst", "send");
        string text = RunCmd("/c \"\"" + Path.Combine(src, "install.bat") + "\"\"", "RULZ_INSTALL_DIR", Path.Combine(_temp, "inst", "app"),
            "RULZ_START_MENU", start, "RULZ_DESKTOP", desktop, "RULZ_SENDTO", send);
        bool all = new[] { start, desktop, send }.All(d => File.Exists(Path.Combine(d, "RulZ Image Tournament.lnk")));
        Check(all && text.Contains("Installed."), "install.bat with a bracket in the Desktop's path" + (all && text.Contains("Installed.") ? "" : ": " + text));
    }

    // Letters outside the PC's code page, and an & in the install folder.
    static void InstallBatOtherAlphabet()
    {
        string name = "\u0141ukasz \u65E5\u672C", src = Folder("inst2", name, "src"), app = Path.Combine(_temp, "inst2", name, "app & x");
        CopySource(src);
        string start = Folder("inst2", name, "start"), desktop = Folder("inst2", name, "desktop"), send = Folder("inst2", name, "send");
        var env = new[] { "RULZ_INSTALL_DIR", app, "RULZ_START_MENU", start, "RULZ_DESKTOP", desktop, "RULZ_SENDTO", send, "RULZ_DATA_DIR", Path.Combine(_temp, "none") };
        var links = new[] { start, desktop, send }.Select(d => Path.Combine(d, "RulZ Image Tournament.lnk")).ToArray();
        string text = RunCmd("/c \"\"" + Path.Combine(src, "install.bat") + "\"\"", env);
        Check(links.All(File.Exists) && text.Contains("Installed."), "install.bat with letters outside the code page: " + text);
        Check(text.Contains("app & x") && !text.Contains("cannot find the path") && !text.Contains("not recognized"), "and an & in the install folder");
        // A shortcut keeps its target as UTF-16 text too.
        string exe = Path.Combine(app, "RulZ Image Tournament.exe");
        Check(File.Exists(links[0]) && System.Text.Encoding.Unicode.GetString(File.ReadAllBytes(links[0])).Contains(name)
            | (File.Exists(links[0]) && System.Text.Encoding.Unicode.GetString(File.ReadAllBytes(links[0]).Skip(1).ToArray()).Contains(name)), "the shortcut has the folder's real name");
        text = RunCmd("/c \"\"" + Path.Combine(src, "uninstall.bat") + "\"\"", env);
        Check(!links.Any(File.Exists) && !File.Exists(exe) && text.Contains("and its shortcuts"), "uninstall.bat removes them again: " + text);
    }

    static void BuildInBrackets()
    {
        string src = Folder("Tools [AI]", "src");
        CopySource(src);
        string text = RunCmd("/c powershell -NoProfile -ExecutionPolicy Bypass -File \"" + Path.Combine(src, "build.ps1") + "\"");
        bool built = File.Exists(Path.Combine(src, "bin", "RulZ Image Tournament.exe"));
        Check(built, "build.ps1 in a folder with [ ] in its name" + (built ? "" : ": " + text));
    }
}
