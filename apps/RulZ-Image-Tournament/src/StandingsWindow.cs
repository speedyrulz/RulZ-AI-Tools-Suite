using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // Two tabs: how far every image got, with copies of the best ones, and the wins per folder, LoRA, model or sampler. Each can
    // be saved as a CSV file.
    sealed class StandingsWindow : LookWindow
    {
        const string Tied = "Images that went out in the same round are tied: a knockout doesn't rank them.";
        const string SomeMissing = "Earlier matches weren't recorded, so some images may be missing.";
        const string OnlyAHint = "This is a hint, not a test: strong images play more matches than weak ones.";
        const int MaxListed = 20;
        const int WinsTab = 1; // the other tab is 0

        readonly Standings _standings;
        internal Func<Notice, IWin32Window, DialogResult> Ask;
        internal readonly ThumbGrid Grid;
        internal readonly NText CountText;
        internal readonly Button Chooser, CopyButton, CsvButton, CloseButton;
        internal readonly ChoiceRow Tabs, By;
        internal readonly TallyList Wins;
        readonly NText _downTo;
        readonly Tally[] _tallies = new Tally[Enum.GetValues(typeof(TallyBy)).Length]; // made when the tab is first shown
        ThemedMenu _menu;
        int _group;
        CancellationTokenSource _copying; // set while files are copied
        Task _copyTask;
        bool _closeWhenDone;

        // Tests put their own here.
        internal Func<string> PickFolder;
        internal Func<string> PickCsv;
        internal Action<string> ShowFile;

        public static void Show(IWin32Window owner, bool newLook, Standings standings, SemaphoreSlim decoding, Func<Notice, IWin32Window, DialogResult> ask)
        {
            using (var w = new StandingsWindow(owner, newLook, standings, decoding, ask)) w.ShowDialog(owner);
        }

        internal StandingsWindow(IWin32Window owner, bool newLook, Standings standings, SemaphoreSlim decoding, Func<Notice, IWin32Window, DialogResult> ask)
            : base(owner, newLook, "Standings", About(standings))
        {
            _standings = standings;
            // Taller than other windows at least are: the tabs and the longer foot leave little for the list.
            MinimumSize = new Size(MinimumSize.Width, Math.Min((owner == null ? Screen.PrimaryScreen : Screen.FromHandle(owner.Handle)).WorkingArea.Height, Kit.Px(560)));
            Ask = ask;
            ShowFile = ShowInExplorer;
            PickFolder = () => FolderPicker.Show(this, "Choose where to copy the images", null);
            PickCsv = AskForCsv;

            Grid = new ThumbGrid(Kit, decoding, standings.Entries.Any(e => e.Problem != null) ? 2 : 0) { ShowCurrent = true, AccessibleName = "Standings" };
            Grid.SetGroups(standings.Groups.Select(Tiles));
            Grid.Opened += OpenTile;

            // The largest group of at most ten images, so a click on Copy doesn't take hundreds.
            for (int g = 0; g < standings.Groups.Count; g++)
                if (standings.Groups[g].Top <= 10) _group = g;

            Wins = new TallyList(Kit) { Visible = false };
            Corner = Tabs = Kit.Choice("What to show", new[] { "Images", "Wins by group" }, ShowTab);
            By = Kit.Choice("Wins by", Enum.GetValues(typeof(TallyBy)).Cast<TallyBy>().Select(Tally.Label).ToArray(), by => ShowWins((TallyBy)by));
            By.Visible = false;

            _downTo = Kit.Label("Copy down to:", Kit.Body, NTone.Text);
            Chooser = Kit.Button("", null, NKind.Secondary);
            Chooser.AccessibleRole = AccessibleRole.ButtonMenu;
            Chooser.Click += delegate { ShowGroups(); };
            CountText = Kit.Label("", Kit.Body, NTone.Muted);
            CopyButton = Kit.Button("Copy to a folder…", "folder-input", NKind.Primary);
            CopyButton.Click += delegate { OnCopyClick(); };
            CsvButton = Kit.Button("Save as CSV…", null, NKind.Secondary);
            CsvButton.Click += delegate { SaveCsv(); };
            CloseButton = Kit.Button("Close", null, NKind.Secondary);
            CloseButton.DialogResult = DialogResult.Cancel;
            CancelButton = CloseButton;

            Controls.AddRange(new Control[] { Tabs, By, Grid, Wins, _downTo, Chooser, CountText, CopyButton, CsvButton, CloseButton });
            ShowState();
            Ready();
            ActiveControl = Grid;
        }

        static string About(Standings s)
        {
            return Tied + (s.Culled > 0 ? "\n" + s.Culled.ToString(CultureInfo.CurrentCulture) + " removed in the cull." : "") + (s.Incomplete ? "\n" + SomeMissing : "");
        }

        // ---------- The tabs ----------

        bool OnWins { get { return Tabs.Selected == WinsTab; } }

        void ShowTab(int tab)
        {
            bool wins = tab == WinsTab;
            foreach (Control c in new Control[] { Grid, _downTo, Chooser, CountText, CopyButton }) c.Visible = !wins;
            By.Visible = Wins.Visible = wins;
            if (!wins)
            {
                Line.Text = About(_standings);
                ShowState();
                PerformLayout();
                return;
            }
            if (_tallies[0] == null)
            {
                for (int i = 0; i < _tallies.Length; i++) _tallies[i] = Tally.Of(_standings.Results, (TallyBy)i);
                By.Selected = Math.Max(0, Array.FindIndex(_tallies, t => t.Groups.Count > 0)); // images are often all in one folder
            }
            ShowWins((TallyBy)By.Selected);
        }

        void ShowWins(TallyBy by)
        {
            Tally t = _tallies[(int)by];
            string leftOut = t.LeftOut;
            Line.Text = OnlyAHint + (leftOut != null ? "\n" + leftOut : "") + (_standings.Incomplete ? "\nEarlier matches weren't recorded, so they are missing here." : "");
            Wins.AccessibleName = "Wins by " + (by == TallyBy.Lora ? "LoRA" : Tally.Label(by).ToLowerInvariant());
            Wins.SetTally(t, t.NotInFile + t.NotRecorded > 0
                ? "There is nothing to compare. Settings are read from PNG files made with ComfyUI or A1111/Forge."
                : "There is nothing to compare: no match was between two different groups.");
            CsvButton.Enabled = t.Groups.Count > 0;
            PerformLayout();
        }

        protected override int ArrangeTop(int y)
        {
            if (!OnWins) return 0;
            By.Location = new Point(Pad, y);
            return By.Height + Kit.Px(12, 16);
        }

        ThumbGroup Tiles(StandingGroup group)
        {
            int n = group.Entries.Count;
            var tiles = new ThumbGroup { Title = group.Title, Note = n + (n == 1 ? " image" : " images") };
            foreach (StandingEntry e in group.Entries)
                tiles.Items.Add(new ThumbItem
                {
                    Path = e.File,
                    Caption = e.Name,
                    Second = e.Problem,
                    Tip = e.Name + "\n" + (e.File != null ? e.File + "\nDouble-click to show it in Explorer." : e.Problem),
                    Spoken = e.Name + ", " + group.Title + (e.Problem != null ? ", " + e.Problem : ""),
                    Tag = e,
                });
            return tiles;
        }

        void OpenTile(int index)
        {
            string file = ((StandingEntry)Grid.Items[index].Tag).File;
            if (file != null) ShowFile(file);
        }

        // As MainForm shows the champion.
        void ShowInExplorer(string path)
        {
            // Explorer shows some other folder, without a word, for a file that isn't there.
            if (!File.Exists(path))
            {
                const string title = "The image could not be found", body = "It may have been moved or deleted, or its drive isn't connected.\n\n";
                Ask(new Notice { Title = title, Text = title + ".\n\n" + body + path, Body = body + path, Icon = MessageBoxIcon.Warning }, this);
                return;
            }
            try { using (Process.Start(MainForm.ExplorerStart(path))) { } }
            catch (System.ComponentModel.Win32Exception ex)
            {
                Ask(new Notice { Title = "Couldn't open Explorer", Text = "Couldn't open Explorer:\n\n" + ex.Message, Body = ex.Message, Icon = MessageBoxIcon.Warning }, this);
            }
        }

        // ---------- The foot ----------

        static string GroupLabel(StandingGroup g) { return g.Title + " (" + g.Top.ToString(CultureInfo.CurrentCulture) + ")"; }

        void ShowGroups()
        {
            if (_menu != null) _menu.Dispose();
            _menu = new ThemedMenu(Kit.NewLook);
            for (int i = 0; i < _standings.Groups.Count; i++)
            {
                int g = i;
                _menu.AddOption(GroupLabel(_standings.Groups[g]), null, g == _group, delegate { SelectGroup(g); });
            }
            _menu.Show(Chooser, new Point(0, Chooser.Height));
        }

        internal void SelectGroup(int group)
        {
            _group = group;
            ShowState();
        }

        void ShowState()
        {
            bool busy = _copying != null, any = _standings.Groups.Count > 0;
            var chosen = _standings.Groups.Take(any ? _group + 1 : 0).SelectMany(g => g.Entries).ToList();
            int can = chosen.Count(e => e.File != null), cannot = chosen.Count - can;
            Chooser.Text = any ? GroupLabel(_standings.Groups[_group]) + "  ▾" : "None  ▾";
            Chooser.AccessibleName = "Copy down to: " + (any ? GroupLabel(_standings.Groups[_group]) : "none");
            Chooser.Enabled = CsvButton.Enabled = any && !busy;
            Tabs.Enabled = !busy; // Cancel and the progress are on this tab
            CopyButton.Text = busy ? "Cancel" : "Copy to a folder…";
            CopyButton.Enabled = busy ? !_copying.IsCancellationRequested : can > 0;
            if (!busy) SetCount(can + (can == 1 ? " image" : " images") + " will be copied" + (cannot > 0 ? ", " + cannot + " can't be." : "."));
        }

        void SetCount(string text)
        {
            CountText.Text = text;
            CountText.AccessibleName = text;
        }

        protected override int ArrangeFoot(int y, bool place)
        {
            if (OnWins)
            {
                var two = new[] { CsvButton, CloseButton };
                RowRight(y, place, two, two.Select(b => Kit.ButtonSize(b, null).Width).ToArray());
                return Kit.ButtonSize(CloseButton, null).Height;
            }
            var buttons = new[] { CopyButton, CsvButton, CloseButton };
            // As wide as its widest text, so nothing moves when it changes.
            var widths = new[]
            {
                Math.Max(Kit.ButtonSize(CopyButton, "Copy to a folder…").Width, Kit.ButtonSize(CopyButton, "Cancel").Width),
                Kit.ButtonSize(CsvButton, null).Width, Kit.ButtonSize(CloseButton, null).Width,
            };
            string longest = _standings.Groups.Select(GroupLabel).OrderByDescending(s => s.Length).FirstOrDefault() ?? "None";
            Size chooser = Kit.ButtonSize(Chooser, longest + "  ▾");
            int h = chooser.Height, label = _downTo.GetPreferredSize(Size.Empty).Width + 1;
            int countAt = Pad + label + Gap + chooser.Width + Kit.Px(12);
            int count = TextRenderer.MeasureText("8888 images will be copied, 8888 can't be.", CountText.Font).Width;
            int right = RowRight(y, false, buttons, widths);
            bool oneRow = countAt + count + Kit.Px(16) <= right;
            int second = oneRow ? y : y + h + Kit.Px(10);
            if (place)
            {
                RowRight(second, true, buttons, widths);
                CenterIn(_downTo, Pad, y, label, h);
                Chooser.Bounds = new Rectangle(Pad + label + Gap, y, chooser.Width, h);
                CenterIn(CountText, countAt, y, Math.Min(count, ClientSize.Width - Pad - countAt), h);
            }
            return second + h - y;
        }

        static void CenterIn(NText text, int x, int y, int width, int height)
        {
            int h = TextRenderer.MeasureText("Ag", text.Font).Height;
            text.Bounds = new Rectangle(x, y + (height - h) / 2, width, h);
        }

        protected override void ArrangeMiddle(Rectangle area) { Grid.Bounds = Wins.Bounds = area; }

        // ---------- Copying ----------

        internal sealed class CopyResult
        {
            public int Copied, Total; // Total: the images that have a file
            public bool Cancelled;
            public readonly List<string> Failures = new List<string>(); // "name: reason", also for those without a file
        }

        // Copies the images of the groups down to `group`, best first. progress gets the number of the image being copied and
        // how many there are. A file that is being copied when it is cancelled is finished. Uses no window: runs on any thread.
        internal static CopyResult CopyDownTo(Standings standings, int group, string folder, Action<int, int> progress, CancellationToken cancel)
        {
            var result = new CopyResult { Total = standings.Groups.Take(group + 1).Sum(g => g.Entries.Count(e => e.File != null)) };
            int number = 0;
            foreach (StandingGroup g in standings.Groups.Take(group + 1))
                foreach (StandingEntry e in g.Entries)
                {
                    if (e.File == null) { result.Failures.Add(e.Name + ": " + e.Problem); continue; }
                    if (cancel.IsCancellationRequested) { result.Cancelled = true; return result; }
                    if (progress != null) progress(++number, result.Total);
                    string error = CopyOne(e.File, folder, standings.CopyName(g, e));
                    if (error == null) result.Copied++;
                    else result.Failures.Add(e.Name + ": " + error);
                }
            return result;
        }

        static string CopyOne(string file, string folder, string name)
        {
            try { Standings.Copy(file, folder, name); return null; }
            catch (FileNotFoundException) { return "Its file isn't there any more"; }
            catch (DirectoryNotFoundException) { return Directory.Exists(folder) ? "Its folder isn't there any more" : "The folder to copy to isn't there any more"; }
            catch (IOException ex) { return ex.Message; }
            catch (UnauthorizedAccessException ex) { return ex.Message; }
            catch (ArgumentException ex) { return ex.Message; }
            catch (NotSupportedException ex) { return ex.Message; }
            catch (System.Security.SecurityException ex) { return ex.Message; }
        }

        void OnCopyClick()
        {
            if (_copying != null)
            {
                _copying.Cancel();
                ShowState();
                return;
            }
            string folder = PickFolder();
            if (folder != null) CopyTo(folder);
        }

        async void CopyTo(string folder)
        {
            int group = _group;
            CopyResult result;
            using (var cancel = _copying = new CancellationTokenSource())
            {
                ShowState();
                var progress = new Progress<string>(text => { if (_copying == cancel && !cancel.IsCancellationRequested) SetCount(text); });
                try
                {
                    var task = Task.Run(() => CopyDownTo(_standings, group, folder, (n, of) => ((IProgress<string>)progress).Report("Copying " + n + " of " + of), cancel.Token));
                    _copyTask = task;
                    result = await task;
                }
                finally { _copying = null; }
            }
            if (IsDisposed) return;
            ShowState();
            if (_closeWhenDone) { Close(); return; }
            Ask(CopyNotice(result), this);
        }

        internal static Notice CopyNotice(CopyResult r)
        {
            string images = r.Copied == 1 ? "1 image" : r.Copied + " images";
            string title = r.Cancelled ? "Copying was cancelled" : r.Copied == 0 ? "No images were copied" : "Copied " + images;
            var lines = new List<string>();
            if (r.Cancelled) lines.Add(r.Copied + " of " + r.Total + " images were copied before that. They are still in the folder.");
            if (r.Failures.Count > 0)
            {
                if (lines.Count > 0) lines.Add("");
                lines.Add(r.Failures.Count == 1 ? "1 image couldn't be copied:" : r.Failures.Count + " images couldn't be copied:");
                lines.AddRange(r.Failures.Take(MaxListed));
                if (r.Failures.Count > MaxListed) lines.Add("and " + (r.Failures.Count - MaxListed) + " more");
            }
            if (lines.Count == 0) lines.Add("Their names start with their place, so sorted by name they are in the order of the standings.");
            string body = string.Join("\n", lines);
            return new Notice
            {
                Title = title, Text = title + ".\n\n" + body, Body = body,
                Icon = r.Failures.Count > 0 ? MessageBoxIcon.Warning : MessageBoxIcon.Information,
            };
        }

        // Closing while files are copied stops after the current file, and the window goes when that is done.
        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            if (_copying == null || e.Cancel) return;
            _copying.Cancel();
            _closeWhenDone = true;
            // The whole app is closing, or Windows is, which doesn't wait for a window that says no.
            if (e.CloseReason == CloseReason.WindowsShutDown || e.CloseReason == CloseReason.FormOwnerClosing || e.CloseReason == CloseReason.TaskManagerClosing
                || e.CloseReason == CloseReason.ApplicationExitCall)
            {
                _copyTask.Wait(3000);
                return;
            }
            e.Cancel = true;
            CloseButton.Enabled = false;
            SetCount("Finishing the current file");
            ShowState();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _menu != null) _menu.Dispose();
            base.Dispose(disposing);
        }

        // ---------- CSV ----------

        string AskForCsv()
        {
            using (var d = new SaveFileDialog { Title = OnWins ? "Save the wins" : "Save the standings", Filter = "CSV file|*.csv", DefaultExt = "csv",
                FileName = OnWins ? "Wins by " + Tally.Label((TallyBy)By.Selected) + ".csv" : "Standings.csv" })
                return d.ShowDialog(this) == DialogResult.OK ? d.FileName : null;
        }

        void SaveCsv()
        {
            string path = PickCsv();
            if (path == null) return;
            string error = null;
            try { File.WriteAllText(path, OnWins ? _tallies[By.Selected].ToCsv() : _standings.ToCsv(), new UTF8Encoding(true)); } // without the mark Excel reads it as ANSI
            catch (IOException ex) { error = ex.Message; }
            catch (UnauthorizedAccessException ex) { error = ex.Message; }
            catch (ArgumentException ex) { error = ex.Message; }
            catch (NotSupportedException ex) { error = ex.Message; }
            if (error == null) return;
            string title = OnWins ? "Couldn't save the wins" : "Couldn't save the standings";
            Ask(new Notice { Title = title, Text = title + ".\n\n" + error, Body = error, Icon = MessageBoxIcon.Warning }, this);
        }
    }
}
