using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Timer = System.Windows.Forms.Timer;

namespace RulZ.ImageTournament
{
    sealed class MainForm : Form
    {
        enum LoserAction { Move, RecycleBin, Delete, Keep }

        // The loser actions in the order of the settings' index ("loserAction" in settings.ini).
        internal static readonly string[] LoserActionNames = { "Move to Losers folder", "Send to Recycle Bin", "Delete permanently", "Leave in place" };
        internal const int MoveAction = (int)LoserAction.Move, RecycleAction = (int)LoserAction.RecycleBin,
            DeleteAction = (int)LoserAction.Delete, KeepAction = (int)LoserAction.Keep;

        const string AppName = "RulZ Image Tournament";
        const int MaxUndo = 500;
        // A pick that comes this soon after a new pair appeared is ignored: it is the second click of a
        // double-click on a Keep button, not a decision about images nobody has looked at yet.
        const int PickGuardMs = 250;

        sealed class UndoEntry
        {
            public Tournament.Snapshot Before;
            public string Loser; // null: no file was touched (see ChangePair and QuickCull)
            public bool Cull;
            public string MovedTo;
            public PickEntry Pick; // the pick's journal line, for a loser that was moved (see SaveUndone)
        }

        // A pick whose losing file is being handled on a worker thread, and the match it was made on. Done once it
        // has been recorded, or found not to apply, by the pick itself or by a Windows shutdown that waited for it.
        sealed class PendingPick
        {
            public string Left, Right, Loser;
            public ShortSettings LeftMade, RightMade;
            public bool KeepLeft;
            public Task<LoserFiles> Files;
            public bool Done;
        }

        // What the worker did with the loser. Action is Keep when the two images were one file; Missing when the
        // loser's file was already gone. A Recycle Bin pick still has its own step on the UI thread to come.
        sealed class LoserFiles
        {
            public LoserAction Action;
            public string MovedTo;
            public bool Missing;

            public bool NeedsRecycle { get { return Action == LoserAction.RecycleBin && !Missing; } }
        }

        // A decoded image, or one being decoded; Cancel tells a decode that hasn't started yet to skip it.
        sealed class CacheEntry
        {
            public Task<LoadedImage> Task;
            public CancellationTokenSource Cancel;
        }

        static string StatePath { get { return Path.Combine(Settings.Folder, "tournament.txt"); } }
        static string PicksPath { get { return Path.Combine(Settings.Folder, "picks.txt"); } }       // see PickJournal
        internal static string LaunchesPath { get { return Path.Combine(Settings.Folder, "launches.txt"); } } // see QueuedLaunches

        // At most two full-size decodes at once: the current pair goes first and the preloads after it, and a
        // burst of undos can't start dozens of decodes that fill memory.
        static readonly SemaphoreSlim DecodeSlots = new SemaphoreSlim(2);

        readonly Settings _settings = Settings.Load();
        string[] _startupPaths;
        readonly List<UndoEntry> _history = new List<UndoEntry>(); // the picks Undo can take back, oldest first
        readonly Dictionary<string, CacheEntry> _cache = new Dictionary<string, CacheEntry>(StringComparer.OrdinalIgnoreCase);
        readonly Random _random = new Random();
        readonly Timer _saveTimer = new Timer { Interval = 750 };
        readonly List<string> _pendingPaths = new List<string>();
        Tournament _t = new Tournament();
        int _showToken, _pairShownAt;
        bool _ready, _collecting, _closing, _settingsLoaded;
        // _resuming: the saved tournament is being offered or its files checked; adds wait for it.
        // _holdState: leave tournament.txt alone (while resuming, after "not now" on missing images, or when it
        //   couldn't be read at startup) until a new tournament is started.
        // _heldNote: why tournament.txt is held when it is not a save kept for later (it couldn't be read, or is
        //   damaged and couldn't be moved aside); null for one kept for later. AddFound shows it before replacing it.
        // _deleteConfirmed: "Delete permanently" was confirmed in this session.
        // _busy: a pick is being carried out (see Choose); _closeWhenDone: the window was closed meanwhile.
        bool _themeUnchosen;      // a background start with no saved look: the default is used and not saved
        bool _resumeDeferred;     // a background start: the "Resume?" question waits until the window is first restored
        // Held from the start: a close before the window is shown (Windows shutting down) must not delete a tournament that
        // was never offered. StartUp lets go of it.
        bool _holdState = true;
        bool _resuming, _deleteConfirmed, _busy, _closeWhenDone;
        string _heldNote;
        // _stateDue: tournament.txt has changes to write (the save timer writes them, and retries a failed write).
        // _settingsUnsaved: settings.ini couldn't be written; the save timer tries again.
        // _saveWarned: the one warning per session about saves failing has been shown.
        bool _stateDue, _settingsUnsaved, _saveWarned;
        // _launchesPending: the launches queued before the window was shown (kept in launches.txt) are among
        //   _pendingPaths, not yet looked at by AddFound.
        // _launchesDelete: AddFound has dealt with them (added, already in, or turned down), so launches.txt goes
        //   once nothing is left to write (at once, or after the next real write of tournament.txt); a delete
        //   that fails is retried by the save timer. Otherwise every start would put them back.
        bool _launchesPending, _launchesDelete;
        readonly SaveFailures _stateFailures = new SaveFailures();
        readonly SaveFailures _settingsFailures = new SaveFailures();
        int _undos; // counts the undos, for a save that one overtook (see WriteState)
        Task<string> _saving; // tournament.txt is being written on a worker thread (see FlushState)
        PendingPick _pick; // the pick being carried out, while its losing file is handled
        UndoEntry _undoing; // the undo whose image is being moved back by _undoMove
        Task<bool> _undoMove; // false: the image is gone (see MoveBack)
        // Images that undone picks had to do without, because their files are gone. Older undo steps still list them.
        readonly HashSet<string> _undoneWithout = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        // Images that lost while a scan for new images is running (true: the file is no longer there). The scan may have
        // listed them before they lost, so AddFound leaves them out.
        readonly Dictionary<string, bool> _lostInScan = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
        bool _keepLost; // the next scan looks at a finished scan's images again, so what lost during that one still counts
        bool _abandoning; // the "Abandon the current tournament?" question is open: adds wait for the answer
        bool _wasMaximized; // the window's state before it was minimized
        string _shownLeft, _shownRight, _shownChampion;
        string[] _onScreen = new string[0]; // the images the view is drawing right now

        Bitmap _logo;
        string _logoResource; // what _logo was loaded from
        CompareView _view;
        // The visible part around the images: OldUi.OldLayout or NewUi.NewLayout (see UiLayout). "ui" in settings.ini
        // says which one; the old one is the default while the new one is a preview.
        UiLayout _layout;
        bool _newUi;
        // Send to: the champion goes to RulZ Image Preparer through the launcher (SendTo.cs). _sendNote is the feedback
        // that replaces the status line's second line for a few seconds.
        readonly string _sendFolder = SendTo.DefaultFolder();
        string _sendNote;
        readonly Timer _sendNoteTimer = new Timer { Interval = 6000 };

        // The options, as the layouts show them and settings.ini keeps them.
        int _loserAction;
        string _losersFolder = "";
        bool _subfolders, _shuffle, _keepZoom, _blind, _genInfo;
        ViewMode _twoUp; // the view V goes back to from the flip view
        ToolStripDropDown _menu; // the open menu of an image
        bool _reordering; // a change of the order is being saved (see ChangeOrder): adds wait for it
        bool _culling; // the quick cull window is open: adds wait until it closes

        public MainForm(string[] startupPaths)
        {
            _startupPaths = startupPaths;
            // RULZ_BACKGROUND: no question and nothing saved, so the user is still asked the first time they start the app.
            _themeUnchosen = !_settings.Has("theme") && BackgroundMode.IsOn();
            if (!_settings.Has("theme") && !_themeUnchosen)
            {
                // First launch: ask once, before the main window appears, and remember the answer.
                _settings.Set("theme", ChooseLookDialog.Ask().IsLight ? "light" : "dark");
                SaveSettings();
            }
            _newUi = _settings.Get("ui", "old") == "new";
            Theme.Current = PaletteFor(_newUi, _settings.Get("theme", "dark") == "light");
            _saveTimer.Tick += delegate { OnSaveTimer(); };
            BuildUi();
            ApplySettings();
            ApplyTheme();
            _settingsLoaded = true;
        }

        static Palette PaletteFor(bool newUi, bool light)
        {
            return newUi ? (light ? NewPalettes.Light : NewPalettes.Dark) : (light ? Palette.Light : Palette.Dark);
        }

        UiLayout CreateLayout()
        {
            return _newUi ? (UiLayout)new NewLayout(this) : new OldLayout(this);
        }

        // ---------- UI construction ----------

        void BuildUi()
        {
            SuspendLayout();
            AutoScaleDimensions = new SizeF(96f, 96f);
            AutoScaleMode = AutoScaleMode.Dpi;
            Text = AppName;
            Font = Theme.Font(10.5f);
            MinimumSize = new Size(900, 560);
            Size = new Size(1400, 900);
            StartPosition = FormStartPosition.CenterScreen;
            AllowDrop = true;
            try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); }
            catch (ArgumentException) { }

            LoadLogo();
            KeyPreview = true; // for OnKeyUp
            _view = new CompareView { Dock = DockStyle.Fill, AllowDrop = true, Logo = _logo };
            _view.MouseUp += (s, e) => { if (e.Button == MouseButtons.Right) ShowImageMenu(e.Location); };
            _view.UseComfortableType(_newUi);
            _sendNoteTimer.Tick += delegate { _sendNoteTimer.Stop(); _sendNote = null; if (!IsDisposed) UpdateStatus(); };
            Activated += delegate { UpdateSendButton(); }; // the launcher may have been set up meanwhile

            Controls.Add(_view);
            WireDrop(this);
            WireDragDrop(_view);
            _layout = CreateLayout();
            _layout.Build();
            _view.ShowMessage(_layout.WelcomeText);
            ResumeLayout(false);
            PerformLayout();
        }

        // Swaps the old UI for the new one or back. The tournament, the view and the options stay as they are.
        internal void SwitchUi(bool useNew)
        {
            if (useNew == _newUi || IsDisposed || _closing) return;
            _newUi = useNew;
            _settings.Set("ui", useNew ? "new" : "old");
            SaveSettings();
            RebuildLayout();
        }

        internal UiLayout CurrentLayout { get { return _layout; } }

        // Builds the layout again (after a switch of UI, or a new page size in the new one).
        internal void RebuildLayout()
        {
            if (IsDisposed || _closing) return;
            SuspendLayout();
            _layout.Teardown();
            Theme.Current = PaletteFor(_newUi, Theme.IsLight);
            var before = new HashSet<Control>(Controls.Cast<Control>());
            _layout = CreateLayout();
            _layout.Build();
            // The form scaled the first layout's 96-DPI sizes itself at startup; it doesn't do that again.
            float k = DeviceDpi / 96f;
            if (_layout.NeedsDpiScaling && Math.Abs(k - 1f) > 0.01f)
                foreach (Control c in Controls)
                    if (!before.Contains(c)) c.Scale(new SizeF(k, k));
            _view.UseComfortableType(_newUi);
            _layout.ShowOptions();
            ApplyTheme();
            ResumeLayout(true);
            ShowCurrent(); // the welcome text and the champion's label differ between the two
            _view.Focus();
        }

        // ---------- Theme ----------

        // Colors every control from the current palette; called at startup, when the theme changes and when the UI
        // is switched.
        void ApplyTheme()
        {
            SuspendLayout();
            BackColor = Theme.Back;
            ForeColor = Theme.Text;
            _view.BackColor = Theme.Back;
            _view.ForeColor = Theme.Text;

            var oldLogo = _logo;
            LoadLogo();
            _view.Logo = _logo;
            _layout.ApplyTheme();
            if (oldLogo != null && oldLogo != _logo) oldLogo.Dispose();

            if (IsHandleCreated) NativeMethods.UseDarkTitleBar(Handle, !Theme.IsLight);
            UpdateStatus();
            ResumeLayout(true);
            Invalidate(true);
        }

        // Only when the theme needs another one: both UIs share the two wordmarks.
        void LoadLogo()
        {
            if (_logoResource == Theme.Current.LogoResource) return;
            _logo = Theme.LoadLogo(Theme.Current);
            _logoResource = Theme.Current.LogoResource;
        }

        internal void SetLightMode(bool light)
        {
            if (light == Theme.IsLight) { _layout.ShowOptions(); return; }
            Theme.Current = PaletteFor(_newUi, light);
            _themeUnchosen = false;
            _settings.Set("theme", light ? "light" : "dark");
            SaveSettings();
            ApplyTheme();
            _layout.ShowOptions();
        }

        // The wordmark for the current theme; it changes with the theme, so a layout asks for it in ApplyTheme.
        internal Bitmap Logo { get { return _logo; } }

        internal Settings AppSettings { get { return _settings; } }

        void WireDrop(Control c)
        {
            c.DragEnter += OnDragEnter;
            c.DragOver += OnDragEnter;
            c.DragLeave += delegate { _view.DropHint = false; };
            c.DragDrop += OnDragDrop;
        }

        // Lets images be dropped on root and on every child of it that allows dropping.
        internal void WireDragDrop(Control root)
        {
            WireDrop(root);
            foreach (Control c in root.Controls)
                if (c.AllowDrop) WireDragDrop(c);
        }

        internal ViewMode Mode { get { return _view.Mode; } }

        internal void SetMode(ViewMode mode)
        {
            if (mode != ViewMode.Flip) _twoUp = mode;
            _view.Mode = mode;
            _layout.ShowOptions();
            _view.Focus();
            SaveOptions();
        }

        // V and S: between the two views that show both images, also back from the flip view.
        void ToggleTwoUp()
        {
            SetMode(_view.Mode == ViewMode.Flip ? _twoUp : _view.Mode == ViewMode.Split ? ViewMode.SideBySide : ViewMode.Split);
        }

        internal void LeaveFlip() { SetMode(_twoUp); }

        internal void FocusView() { if (!IsDisposed) _view.Focus(); }

        internal void FitView() { _view.ResetView(); _view.Focus(); }

        // ---------- Options ----------

        internal int LoserActionIndex { get { return _loserAction; } }

        // Set while the user types; saved when the box loses the focus (SaveOptions).
        internal string LosersFolder
        {
            get { return _losersFolder; }
            set { _losersFolder = value ?? ""; }
        }

        internal bool Subfolders { get { return _subfolders; } }
        internal bool Shuffle { get { return _shuffle; } }
        internal bool KeepZoom { get { return _keepZoom; } }
        internal bool Blind { get { return _blind; } }
        internal bool GenerationSettings { get { return _genInfo; } }

        internal void SetSubfolders(bool on) { _subfolders = on; SaveOptions(); }
        internal void SetShuffle(bool on) { _shuffle = on; SaveOptions(); }
        internal void SetKeepZoom(bool on) { _keepZoom = on; SaveOptions(); }

        internal void SetGenerationSettings(bool on)
        {
            _genInfo = _view.ShowGeneration = on;
            if (!on) _view.ShowNote(null);
            _layout.ShowOptions();
            SaveOptions();
        }

        // I. While names are hidden during a match there is nothing to see, so it never turns the setting off then: it
        // turns it on and says why no boxes show.
        void ToggleGenerationSettings()
        {
            bool hidden = _blind && _t.HasMatch;
            SetGenerationSettings(hidden || !_genInfo);
            if (hidden) _view.ShowNote(CompareView.NamesHiddenNote);
        }

        // Blind mode hides the names until there is a champion. Before the first pick it also shuffles what is there: images
        // are paired in the order of their names.
        internal async void SetBlind(bool on)
        {
            if (on == _blind) return;
            if (_busy || AddsWait || Stopping) { _layout.ShowOptions(); return; } // a pick is being carried out: it keeps its match
            _blind = _view.Blind = on;
            _view.ShowNote(null);
            _layout.ShowOptions();
            SaveOptions();
            UpdateStatus();
            // A pair put off or kept is a choice made too: the shuffle would drop it, and its undo.
            // A quick cull isn't one: its undo step stays, and brings the images back in a random order too.
            if (!on || _t.MatchesPlayed > 0 || !OnlyCulls || !_t.HasMatch) return;
            // Undo would bring the old order back, and with it the names' order.
            if (await ChangeOrder(t => t.ShuffleBeforeFirstPick(_random), "The images were not shuffled"))
            {
                foreach (UndoEntry cull in _history)
                {
                    Tournament before = _t.Clone();
                    before.Restore(cull.Before);
                    before.ShuffleBeforeFirstPick(_random);
                    cull.Before = before.TakeSnapshot();
                }
            }
            else if (!Stopping)
            {
                // Hidden names in the names' own order would give them away.
                _blind = _view.Blind = false;
                _layout.ShowOptions();
                SaveOptions();
                UpdateStatus();
            }
            if (!IsDisposed && !_closing) ShowCurrent();
        }

        // ---------- Changing the order ----------

        // Changes the bracket other than by a pick. After a crash, picks are found again by their pair (PickJournal.Reconcile),
        // so a pick made on an order that tournament.txt doesn't have would be lost, and every pick after it. So the changed
        // tournament is saved first, and is the current one only once that worked: true. Meanwhile no pick, undo or add
        // starts. False if it couldn't be saved (the user is told failed) or the window is closing: nothing has changed.
        // applied runs as soon as the change counts, before what was handed in meanwhile is looked at.
        async Task<bool> ChangeOrder(Func<Tournament, bool> change, string failed, Action applied = null)
        {
            if (_busy || AddsWait || Stopping) return false;
            _busy = _reordering = true;
            UpdateSendButton();
            bool changed = false;
            string error = null;
            try
            {
                Tournament next = _t.CloneForChange();
                if (!change(next)) return false;
                if (!_holdState) // while it is held, nothing is journaled either
                {
                    while (_saving != null) { await _saving; await Task.Yield(); }
                    if (_closing || IsDisposed) return false;
                    Tournament copy = next.CopyToSave();
                    Task<string> saving = _saving = Task.Run(() => WriteState(copy, null));
                    try { error = await saving; }
                    finally { _saving = null; }
                    if (_closing || IsDisposed) return false; // closing saved the tournament as it was
                }
                if (error == null)
                {
                    _t = next;
                    changed = true;
                    if (applied != null) applied();
                    if (!_holdState)
                    {
                        _stateDue = false;
                        _stateFailures.Record(true);
                        if (_launchesDelete) DeleteLaunches();
                    }
                }
            }
            finally
            {
                _busy = _reordering = false;
                if (!IsDisposed && !_closing)
                {
                    UpdateSendButton();
                    if (_stateDue && !_saveTimer.Enabled) _saveTimer.Start();
                }
                // Also while _closing: another program may have cancelled the shutdown that set it.
                if (_closeWhenDone && !IsDisposed && IsHandleCreated) BeginInvoke(new Action(Close));
            }
            if (error != null && !Stopping)
                Ask(new Notice
                {
                    Title = failed,
                    Text = failed + ", because your progress couldn't be saved to " + Settings.Folder + ":\n\n" + error,
                    Body = "Your progress couldn't be saved to " + Settings.Folder + ":\n\n" + error + "\n\nNothing has changed. Try again in a moment.",
                    Icon = MessageBoxIcon.Warning,
                });
            if (!Stopping) AddPendingPaths(); // what was handed in meanwhile
            return changed;
        }

        // ---------- An image's menu ----------

        void ShowImageMenu(Point at)
        {
            LoadedImage image = _view.ImageAt(at);
            ThemedMenu menu = image == null ? null : NewImageMenu();
            if (menu == null) return;
            AddImageItems(menu, null, image);
            menu.Show(_view, at);
        }

        // The Menu key and Shift+F10 have no pointer to say which image is meant: a pair's menu has one for each side.
        void ShowImageMenuByKey()
        {
            LoadedImage left = _view.LeftImage, right = _view.RightImage;
            ThemedMenu menu = left == null ? null : NewImageMenu();
            if (menu == null) return;
            if (right == null) AddImageItems(menu, null, left);
            else
            {
                AddImageItems(menu, menu.AddSubmenu("Left image"), left);
                AddImageItems(menu, menu.AddSubmenu("Right image"), right);
            }
            menu.Show(_view, new Point(_view.Width / 2, _view.Height / 2));
            menu.Items[0].Select();
        }

        // Null while a pick moves the file, and where the names are hidden.
        ThemedMenu NewImageMenu()
        {
            if (_busy || Stopping || _blind && _t.HasMatch) return null;
            if (_menu != null) _menu.Dispose();
            var menu = new ThemedMenu(_layout is NewLayout);
            _menu = menu;
            return menu;
        }

        void AddImageItems(ThemedMenu menu, ToolStripMenuItem under, LoadedImage image)
        {
            string path = image.Path;
            menu.Add(under, "Show in Explorer", delegate { if (!_busy) ShowInExplorer(path); });
            menu.Add(under, "Copy path", delegate { CopyToClipboard("the path", () => path); });
            if (image.Bitmap != null) menu.Add(under, "Copy image", delegate { CopyToClipboard("the image", () => _view.CopyOf(image)); });
            GenerationInfo made = image.Generation;
            if (made != null && made.Problem == null) menu.Add(under, "Copy settings", delegate { CopyToClipboard("the settings", () => SettingsText(made)); });
        }

        // Every value in full, one "Label: value" line each (a prompt may have several lines of its own).
        internal static string SettingsText(GenerationInfo info)
        {
            var lines = new List<string>();
            foreach (var row in GenerationInfo.Compare(info, null))
                lines.Add(row.Key + ": " + row.Value[0].Replace("\r\n", "\n").Replace('\r', '\n').Replace("\n", "\r\n"));
            return string.Join("\r\n", lines.ToArray());
        }

        void CopyToClipboard(string what, Func<object> get)
        {
            string error;
            try
            {
                object data = get();
                if (data == null) return; // another pair is shown by now
                using (data as IDisposable) Clipboard.SetDataObject(data, true, 5, 100);
                return;
            }
            catch (System.Runtime.InteropServices.ExternalException) { error = "Another program is using the clipboard. Try again in a moment."; }
            catch (ArgumentException) { error = "There is not enough memory for a copy of it."; }
            catch (OutOfMemoryException) { error = "There is not enough memory for a copy of it."; }
            Ask(new Notice { Title = "Couldn't copy " + what, Text = "Couldn't copy " + what + ".\n\n" + error, Body = error, Icon = MessageBoxIcon.Warning });
        }

        // ---------- Settings & lifecycle ----------

        void ApplySettings()
        {
            _loserAction = Math.Max(0, Math.Min(LoserActionNames.Length - 1, _settings.GetInt("loserAction", 0)));
            _losersFolder = _settings.Get("losersFolder", "");
            _subfolders = _settings.GetBool("subfolders", false);
            _shuffle = _settings.GetBool("shuffle", false);
            _keepZoom = _settings.GetBool("keepZoom", false);
            _blind = _view.Blind = _settings.GetBool("blind", false);
            _genInfo = _view.ShowGeneration = _settings.GetBool("geninfo", false);
            _twoUp = _settings.Get("viewMode", "") == "Split" ? ViewMode.Split : ViewMode.SideBySide;
            SetMode(_settings.GetBool("flip", false) ? ViewMode.Flip : _twoUp); // shows all the options
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            NativeMethods.UseDarkTitleBar(Handle, !Theme.IsLight);
        }

        protected override void OnLoad(EventArgs e)
        {
            base.OnLoad(e);
            var bounds = new Rectangle(_settings.GetInt("x", 0), _settings.GetInt("y", 0), _settings.GetInt("w", 0), _settings.GetInt("h", 0));
            if (bounds.Width >= MinimumSize.Width && bounds.Height >= MinimumSize.Height
                && Screen.AllScreens.Any(s => s.WorkingArea.IntersectsWith(bounds)))
            {
                StartPosition = FormStartPosition.Manual;
                Bounds = bounds;
            }
            if (BackgroundMode.IsOn()) WindowState = FormWindowState.Minimized; // on the taskbar, nothing in front of the user's work
            else if (_settings.GetBool("maximized", false)) WindowState = FormWindowState.Maximized;
            _layout.FormScaled();
        }

        protected override void OnSizeChanged(EventArgs e)
        {
            if (WindowState != FormWindowState.Minimized) _wasMaximized = WindowState == FormWindowState.Maximized;
            base.OnSizeChanged(e);
        }

        // RULZ_BACKGROUND: the window is shown without taking focus.
        protected override bool ShowWithoutActivation { get { return BackgroundMode.IsOn(); } }

        protected override async void OnShown(EventArgs e)
        {
            base.OnShown(e);
            if (!BackgroundMode.IsOn()) _view.Focus();
            if (BackgroundMode.IsOn() && WindowState == FormWindowState.Minimized)
            {
                // RULZ_BACKGROUND: the "Resume your previous tournament?" question would pop up in front of the user's
                // work. Until the window is first restored it is treated as open: tournament.txt is left alone and
                // adds wait, exactly as while the question is on screen.
                _resumeDeferred = _holdState = _resuming = true;
                SizeChanged += RestoredAfterBackgroundStart;
                return;
            }
            await StartUp(false);
        }

        void RestoredAfterBackgroundStart(object sender, EventArgs e)
        {
            if (WindowState == FormWindowState.Minimized || !_resumeDeferred) return;
            SizeChanged -= RestoredAfterBackgroundStart;
            if (IsDisposed || _closing) return;
            // Posted: the question is modal, and the restore that triggered this must finish first. The flags stay
            // set until then, so nothing is added or saved over the saved tournament in between.
            BeginInvoke(new Action(async () =>
            {
                _resumeDeferred = _holdState = _resuming = false;
                if (!IsDisposed && !_closing) await StartUp(true);
            }));
        }

        // The resume question, then the paths from the command line. deferred: the window waited minimized, so
        // paths from later launches are already queued, and OfferResume adds the queued paths itself on several
        // outcomes: the command-line paths go to the front of the queue first, so they are still scanned first.
        async Task StartUp(bool deferred)
        {
            if (deferred)
            {
                _pendingPaths.InsertRange(0, _startupPaths);
                _startupPaths = new string[0];
            }
            _holdState = false;
            await OfferResume();
            if (IsDisposed || _closing) return;
            if (deferred) AddPendingPaths();
            else if (_startupPaths.Length > 0) AddPaths(_startupPaths);
        }

        // The window is closing, or closes as soon as the pick or undo under way is done: nothing new starts (a
        // pick would move or delete its loser and then not be recorded).
        bool Stopping { get { return _closing || _closeWhenDone || IsDisposed; } }

        // Windows asked to shut down and closing started (OnFormClosing saved everything), but another program
        // cancelled the shutdown, so the window would stay open. A pick or undo under way may have been left half
        // applied, so rather than carry on, the app finishes closing; the next start resumes the saved tournament.
        // One still under way is waited for: it records itself (see ChooseNow) and then closes the window.
        protected override void WndProc(ref Message m)
        {
            const int WM_ENDSESSION = 0x16;
            base.WndProc(ref m);
            if (m.Msg == WM_ENDSESSION && m.WParam == IntPtr.Zero && _closing && !IsDisposed)
            {
                _closeWhenDone = true;
                if (!_busy) BeginInvoke(new Action(Close));
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            if (e.Cancel) return; // a window of its own said no: the app stays open, so nothing may be marked as closing
            // A pick still being carried out (the Recycle Bin keeps the window responsive meanwhile) finishes
            // first and the window closes after it; otherwise its loser could be gone while the saved
            // tournament still lists it.
            if (_busy && e.CloseReason == CloseReason.UserClosing)
            {
                e.Cancel = true;
                _closeWhenDone = true;
                return;
            }
            // Also when a cancelled shutdown finishes the close (_closing already set): a pick or undo still under
            // way then gets its wait too.
            if (e.CloseReason != CloseReason.UserClosing || _closing)
            {
                FinishPickBeforeClosing();
                FinishUndoBeforeClosing();
            }
            var b = WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;
            _settings.Set("x", b.X);
            _settings.Set("y", b.Y);
            _settings.Set("w", b.Width);
            _settings.Set("h", b.Height);
            // RULZ_BACKGROUND opens the window minimized: that isn't the user's choice, so keep the saved one.
            if (!(BackgroundMode.IsOn() && WindowState == FormWindowState.Minimized))
                _settings.Set("maximized", WindowState == FormWindowState.Maximized
                    || (WindowState == FormWindowState.Minimized && _wasMaximized)); // closed from the taskbar while minimized
            StoreOptions();
            bool settingsSaved = _settings.Save();
            _closing = true;
            _saveTimer.Stop();
            _stateDue = false;
            string error;
            bool stateSaved = SaveState(out error); // write any pick still waiting on the save timer
            // The user is told once if the last save didn't work, unless a warning was already shown. Never while
            // Windows is shutting down or the app is being ended: a box would only hold that up.
            if ((!stateSaved || !settingsSaved) && e.CloseReason == CloseReason.UserClosing && !_saveWarned)
            {
                _saveWarned = true;
                string what = stateSaved ? "your settings" : "your progress";
                string details = (stateSaved ? _settings.SaveError : error)
                    + "\n\nThe app closes anyway. " + (stateSaved
                        ? "Options you changed may be back to their old values next time."
                        : "Your latest picks may be missing when you open it again.");
                Ask(new Notice
                {
                    Title = "Couldn't save " + what,
                    Text = "Couldn't save " + what + " to " + Settings.Folder + ":\n\n" + details,
                    Body = "The folder is " + Settings.Folder + ".\n\n" + details,
                    Icon = MessageBoxIcon.Warning,
                });
            }
        }

        // Windows is shutting down (or the app is being ended) in the middle of a pick. A move to another drive
        // gets up to 5 seconds to finish instead of being cut off, and a pick whose file work is done is recorded,
        // so the saved tournament doesn't list a loser that is already gone. Task.Wait is safe on this thread:
        // the file work is a plain thread-pool task that doesn't need it.
        void FinishPickBeforeClosing()
        {
            var pick = _pick;
            if (pick == null || pick.Done || pick.Files == null) return;
            try
            {
                if (!pick.Files.Wait(5000)) return;
                // A Recycle Bin pick still had its step on this thread to come (or is in it): the loser may still
                // be there, so it isn't recorded.
                if (pick.Files.Result.NeedsRecycle) return;
                RecordPick(pick, pick.Files.Result);
            }
            catch (AggregateException) { pick.Done = true; } // the file work failed: nothing to record
        }

        // The same for an undo moving its image back from the Losers folder: wait up to 5 seconds, and record the
        // undo if the move finished, so the saved tournament has the image back in the match.
        void FinishUndoBeforeClosing()
        {
            UndoEntry last = _undoing;
            Task<bool> move = _undoMove;
            if (last == null || move == null) return;
            _undoing = null;
            try { if (!move.Wait(5000) || !move.Result) return; } // an image that is gone: the user wasn't asked yet, so the pick stands
            catch (AggregateException) { return; } // the move back failed: the pick stands
            if (_history.Count == 0 || _history[_history.Count - 1] != last) return;
            UndoPick(last);
        }

        // Takes the last pick back in the bracket, once its image is back in its place. If the user had added the image
        // again from the Losers folder meanwhile, that entry goes: its file just moved away, and the image is back in its match.
        void UndoPick(UndoEntry last)
        {
            _history.RemoveAt(_history.Count - 1);
            Interlocked.Increment(ref _undos);
            TakeBack(_t, last);
            _lostInScan.Remove(last.Loser);
            // A scan of the Losers folder may have listed the image there before it moved back.
            if (_collecting && last.MovedTo != null) _lostInScan[last.MovedTo] = true;
        }

        void TakeBack(Tournament t, UndoEntry last)
        {
            t.Restore(last.Before); // images added since stay in
            if (last.MovedTo != null) t.Remove(last.MovedTo);
            if (_undoneWithout.Count == 0) return;
            _undoneWithout.RemoveWhere(File.Exists); // put back by the user meanwhile
            t.RemoveAll(_undoneWithout);
        }

        void StoreOptions()
        {
            _settings.Set("loserAction", _loserAction);
            _settings.Set("losersFolder", _losersFolder.Trim());
            _settings.Set("subfolders", _subfolders);
            _settings.Set("shuffle", _shuffle);
            _settings.Set("keepZoom", _keepZoom);
            _settings.Set("viewMode", _twoUp); // the launcher's backup and older versions know these two
            _settings.Set("flip", _view.Mode == ViewMode.Flip);
            _settings.Set("blind", _blind);
            _settings.Set("geninfo", _genInfo);
            if (!_themeUnchosen) _settings.Set("theme", Theme.IsLight ? "light" : "dark");
        }

        // Options are saved as soon as they change (not only on a clean close), so after a crash losers still
        // go where the user last said. Window placement is saved on close.
        internal void SaveOptions()
        {
            if (!_settingsLoaded) return;
            StoreOptions();
            SaveSettings();
        }

        // A failed write is tried again by the save timer, and counts towards the warning like tournament.txt's.
        internal void SaveSettings()
        {
            bool saved = _settings.Save();
            _settingsUnsaved = !saved;
            if (saved) { _settingsFailures.Record(true); return; }
            if (_closing) return;
            if (!_saveTimer.Enabled) _saveTimer.Start();
            if (_settingsFailures.Record(false)) WarnSaveFailed("your settings", _settings.SaveError);
        }

        // Shown once per session, after SaveFailures.WarnAfter failed writes in a row of one of the files, so the
        // user doesn't go on believing every pick is saved.
        void WarnSaveFailed(string what, string error)
        {
            // Not before the window is up (it can't own the box yet), nor while it closes; a later failure asks again.
            // Nor while a close waits for a pick: the box would close with the window unread, and the close warns.
            if (_saveWarned || Stopping || !Visible) return;
            _saveWarned = true; // before the box: it pumps messages, and the save timer keeps retrying meanwhile
            string details = error
                + "\n\nThe app keeps trying in the background. Until a save works, closing the app (or a crash) loses "
                + "what wasn't saved. Another program (a backup or sync tool) may be holding the file, or the folder "
                + "may be read-only or full.";
            Ask(new Notice
            {
                Title = "Couldn't save " + what,
                Text = "Couldn't save " + what + " to " + Settings.Folder + ":\n\n" + details,
                Body = "The folder is " + Settings.Folder + ".\n\n" + details,
                Icon = MessageBoxIcon.Warning,
            });
        }

        // Every question and notice goes through the layout, so each UI shows it in its own look.
        DialogResult Ask(Notice notice)
        {
            return _layout.Ask(notice);
        }

        // Another launch of the app (Send to, a second double-click, files dropped on the .exe) handed its
        // paths to this window instead of starting a second copy that would share tournament.txt. False if
        // this window is closing and can't take them (that launch then runs itself).
        public bool AddFromAnotherLaunch(string[] paths, bool background)
        {
            if (IsDisposed || _closing || _closeWhenDone) return false;
            // The launch that sent these paths says whether it was started in the background (an agent testing the
            // app): then the window stays where it is. Any other launch brings it forward, whatever started this copy.
            if (!background)
            {
                if (WindowState == FormWindowState.Minimized) NativeMethods.Restore(Handle); // back to maximized if it was
                Activate();
            }
            if (paths.Length > 0) AddPaths(paths);
            return true;
        }

        // The launches queued before the window was shown, with any a copy that ended early left in launches.txt.
        // The file stays until they are dealt with and saved (LaunchesHandled): taking them here only puts them in
        // memory (in _pendingPaths while the "Resume?" question is open, or in a tournament not yet saved).
        public bool AddQueuedLaunches(string[] paths, bool background)
        {
            // Set before adding: the scan can finish before AddPaths returns.
            _launchesPending = paths.Length > 0;
            if (!AddFromAnotherLaunch(paths, background))
            {
                _launchesPending = false;
                return false; // closing: the file stays for the next start
            }
            // Nothing usable came: the file is left alone (it may only have been unreadable at startup, and its
            // paths are taken next time; one with no usable lines does no harm).
            return true;
        }

        // AddFound has dealt with the queued launches' images.
        void LaunchesHandled()
        {
            _launchesDelete = true;
            if (!_stateDue && _saving == null) DeleteLaunches(); // nothing left to write: they are in the saved tournament, or weren't added
        }

        void DeleteLaunches()
        {
            if (QueuedLaunches.Delete(LaunchesPath)) { _launchesDelete = false; return; }
            if (!_closing && !_saveTimer.Enabled) _saveTimer.Start();
        }

        async Task OfferResume()
        {
            Tournament saved;
            string keptAs;
            switch (SavedState.Read(StatePath, DateTime.Now, out saved, out keptAs))
            {
                case SavedStateKind.Resumable:
                    break;
                case SavedStateKind.Finished:
                    DeleteState(); // the champion was decided: nothing left to resume
                    return;
                case SavedStateKind.Unreadable:
                    // Usually another program (a backup or sync tool) has it open. Leave it alone, and don't write
                    // over it until a new tournament is started, so the next start can still resume it.
                    _holdState = true;
                    _heldNote = "Your saved tournament couldn't be read when the app started. It will be replaced. "
                        + "If another program was using it, choose No and start the app again to resume it.";
                    return;
                case SavedStateKind.Damaged:
                    // Moved aside before this message opens. If it couldn't be moved, it is held instead. Images handed
                    // in while the message is open wait (it pumps messages) and are added after it.
                    if (string.Equals(keptAs, StatePath, StringComparison.OrdinalIgnoreCase))
                    {
                        _holdState = true;
                        _heldNote = "Your saved tournament is damaged and can't be resumed. It will be replaced.";
                    }
                    else PickJournal.Delete(PicksPath); // its picks belong to the file that was moved aside
                    _resuming = true;
                    try
                    {
                        Ask(new Notice
                        {
                            Title = "Your saved tournament can't be resumed",
                            Text = "Your saved tournament couldn't be read (it is damaged, or was saved by a newer version of the app), "
                                + "so it can't be resumed.\n\nThe file was kept as:\n" + keptAs,
                            Body = "It couldn't be read: it is damaged, or was saved by a newer version of the app.\n\nThe file was kept as:\n" + keptAs,
                            Icon = MessageBoxIcon.Warning,
                        });
                    }
                    finally { _resuming = false; }
                    if (!IsDisposed && !_closing) AddPendingPaths();
                    return;
                default:
                    return;
            }

            // From here until every question is answered, tournament.txt is left alone (closing now must not
            // delete it) and images handed in meanwhile wait in _pendingPaths. The questions pump messages, so a
            // drop or another launch arriving over the pipe used to start a new tournament that was saved over
            // the one being offered.
            _holdState = _resuming = true;
            try
            {
                // The answer is usually Resume: its first pair is decoded while the question is read. ShowCurrent uses it, or
                // frees it when another pair comes first; the other answers free it here.
                Preload(new[] { saved.Left, saved.Right });
                string where = string.Format("Round {0}, {1} images still in the running, {2} of {3} {4} decided.",
                    saved.Round, saved.Remaining, saved.MatchesPlayed, saved.TotalMatches, UiLayout.Matches(saved.TotalMatches));
                var answer = Ask(new Notice
                {
                    Title = "Resume your previous tournament?",
                    Text = "Resume your previous tournament?\n\n" + where
                        + "\n\nNo deletes the saved tournament and starts over. Your images are not touched.",
                    Body = where + "\n\nStarting over deletes the saved tournament. Your images are not touched.\n\n"
                        + "Close this question to decide later: the saved tournament is kept.",
                    Buttons = MessageBoxButtons.YesNo,
                    Icon = MessageBoxIcon.Question,
                    YesText = "Resume",
                    NoText = "Start over",
                });
                if (IsDisposed || _closing) return; // closed (or logged off) while asking: the file stays for next time
                if (answer != DialogResult.Yes && answer != DialogResult.No)
                {
                    KeepSavedForLater(); // the question was only closed: that must not delete anything
                    return;
                }
                if (answer != DialogResult.Yes)
                {
                    _resuming = _holdState = false;
                    TrimCache(_onScreen);
                    DeleteState();
                    AddPendingPaths();
                    return;
                }

                // Checking thousands of files takes a while (much longer on a network drive), so do it off the UI
                // thread. First the picks whose loser was already handled when the app ended before saving them
                // (see PickJournal) are applied, so their losers aren't reported as missing images.
                List<string> alive = null, missing;
                string picks = PicksPath;
                _view.Loading = true;
                missing = await Task.Run(() =>
                {
                    PickJournal.Reconcile(saved, PickJournal.Read(picks), PickJournal.FileExists);
                    alive = saved.AliveImages().ToList();
                    return MissingFiles(alive);
                });
                if (IsDisposed || _closing) return;
                _view.Loading = false;

                if (missing.Count > 0)
                {
                    // Usually a drive that isn't connected yet: don't quietly drop those images and save.
                    var keepGoing = Ask(new Notice
                    {
                        Title = string.Format("{0} of {1} images can't be found", missing.Count, alive.Count),
                        Text = string.Format("{0} of {1} images in your saved tournament can't be found.\n\n"
                            + "If they are on a drive that isn't connected, choose No, connect the drive and start the app again. "
                            + "The saved tournament is kept until you start a new one.\n\nResume without them?", missing.Count, alive.Count),
                        Body = "If they are on a drive that isn't connected, choose Not now, connect the drive and start the app again. "
                            + "The saved tournament is kept until you start a new one.\n\nResume without them?",
                        Buttons = MessageBoxButtons.YesNo,
                        Icon = MessageBoxIcon.Warning,
                        Default = MessageBoxDefaultButton.Button2,
                        YesText = "Resume without them",
                        NoText = "Not now",
                    });
                    if (IsDisposed || _closing) return;
                    if (keepGoing != DialogResult.Yes)
                    {
                        KeepSavedForLater();
                        return;
                    }
                    saved.RemoveAll(missing);
                }
                _resuming = false;
                // Adds waited, so normally nothing is in _t yet; anything that did get in joins the resumed tournament.
                if (!_t.IsEmpty) saved.Add(_t.AliveImages().Where(p => !saved.Contains(p)).ToList());
                _t = saved;
                ClearHistory();
                _holdState = false;
                SaveStateSoon();
                ShowCurrent();
                AddPendingPaths(); // images handed in during the questions join the resumed tournament
            }
            finally { _resuming = false; } // never left set by an early return, or adds and New Tournament would stay blocked
        }

        // The saved tournament is offered again at the next start: _holdState stays set, so images handed in during the
        // questions only start a new tournament after AddFound has asked whether to replace the saved one.
        void KeepSavedForLater()
        {
            _resuming = false;
            TrimCache(_onScreen);
            AddPendingPaths();
        }

        // The images whose file isn't there, in the same order. Several are asked about at once: each answer is a wait for
        // the disk, or for the network.
        internal static List<string> MissingFiles(List<string> images)
        {
            return images.AsParallel().AsOrdered().WithDegreeOfParallelism(8).WithExecutionMode(ParallelExecutionMode.ForceParallelism)
                .Where(p => !File.Exists(p)).ToList();
        }

        void AddPendingPaths()
        {
            if (_pendingPaths.Count > 0) AddPaths(new string[0]);
        }

        // Writing the whole list on every pick is slow for big tournaments, so picks in quick
        // succession share one write. A write that fails is tried again on the next tick.
        void SaveStateSoon()
        {
            _stateDue = true;
            if (!_saveTimer.Enabled) _saveTimer.Start();
        }

        // The timer also retries a settings.ini that couldn't be written; tournament.txt is only touched when it
        // has changes (the timer can run before the saved tournament was offered, which must not be deleted).
        void OnSaveTimer()
        {
            _saveTimer.Stop();
            if (_stateDue) FlushState();
            if (_settingsUnsaved) SaveSettings();
            if (_launchesDelete && !_stateDue && _saving == null) DeleteLaunches();
        }

        // Writes tournament.txt after a pick on a worker thread: waiting for the disk (and the whole list, in a big tournament)
        // held up the window a moment after every pick. One write at a time; what changes meanwhile is written after it.
        async void FlushState()
        {
            if (_saving != null) return; // it looks at _stateDue when it is done
            if (_undoing != null) return; // so does the undo: until it is recorded, _t would be written over what SaveUndone saved
            _saveTimer.Stop();
            _stateDue = false;
            string error;
            if (_holdState || _t.IsEmpty) SaveState(out error); // nothing to write, or a quick delete
            else
            {
                Tournament copy = _t.CopyToSave();
                int undos = _undos;
                _saving = Task.Run(() => WriteState(copy, () => Volatile.Read(ref _undos) == undos));
                try { error = await _saving; }
                finally { _saving = null; }
                if (_closing || IsDisposed) return; // closing has saved what there is by now
                // As in SaveState. With changes still to write, the launches' images may be among them.
                if (error == null && _launchesDelete && !_stateDue) DeleteLaunches();
            }
            if (error == null) _stateFailures.Record(true);
            else _stateDue = true;
            if (_stateDue && !_saveTimer.Enabled) _saveTimer.Start();
            if (error != null && _stateFailures.Record(false)) WarnSaveFailed("your progress", error);
        }

        // Before this thread writes or deletes tournament.txt: a write under way on the worker finishes first, so it can't put
        // an older tournament back afterwards. The worker never waits for this thread.
        void WaitForSave()
        {
            Task<string> saving = _saving;
            if (saving != null) ((IAsyncResult)saving).AsyncWaitHandle.WaitOne();
        }

        // False (with the reason) if tournament.txt couldn't be written. Leaving it alone while it is held counts
        // as saved.
        bool SaveState(out string error)
        {
            error = null;
            if (_holdState) return true;
            WaitForSave();
            if (_t.IsEmpty)
            {
                // Emptied by the user (New Tournament): launch images already dealt with don't come back.
                if (_launchesDelete) DeleteLaunches();
                return DeleteState(out error);
            }
            error = WriteState(_t, null);
            if (error != null) return false;
            if (_launchesDelete) DeleteLaunches(); // its images were dealt with, and are saved now
            return true;
        }

        // A results file written for a tournament.txt that then couldn't be: the next try writes the same one again (a program
        // that holds tournament.txt for long would otherwise leave one file per try). Only saves use it, one at a time.
        static int _resultsUnconfirmed;
        static readonly object StateGate = new object(); // closing can stop waiting for an undo that is still saving

        // Writes tournament.txt; null, or why it couldn't be written. Runs on a worker thread too: touches nothing but t.
        // current: for PickJournal.Prune, false once a pick was undone since t was copied.
        static string WriteState(Tournament t, Func<bool> current)
        {
            lock (StateGate) return WriteStateNow(t, current);
        }

        static string WriteStateNow(Tournament t, Func<bool> current)
        {
            try
            {
                Directory.CreateDirectory(Settings.Folder);
                // First, under a number of its own: tournament.txt names the old one until it is replaced.
                int number = t.Results.Count == 0 ? 0 : _resultsUnconfirmed > 0 ? _resultsUnconfirmed : ResultsFile.FreeNumber(Settings.Folder);
                if (number > 0)
                {
                    ResultsFile.Write(Settings.Folder, number, t.Id, t.Results);
                    _resultsUnconfirmed = number;
                }
                t.ResultsNumber = number;
                string tmp = StatePath + ".tmp";
                using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write))
                using (var w = new StreamWriter(fs))
                {
                    t.Save(w);
                    w.Flush();
                    fs.Flush(true); // on disk before it replaces the old file, so a power cut can't leave it empty
                }
                JournalFile.Replace(tmp, StatePath);
                _resultsUnconfirmed = 0;
                ResultsFile.DeleteOthers(Settings.Folder, number);
            }
            catch (IOException ex) { return ex.Message; }
            catch (UnauthorizedAccessException ex) { return ex.Message; }
            // Written: the journal's lines for picks it now has can go (never throws, and a failure there doesn't
            // make this save count as failed).
            PickJournal.Prune(PicksPath, t.Id, t.MatchesPlayed, current);
            return null;
        }

        static void DeleteState()
        {
            string error;
            DeleteState(out error);
        }

        // False (with the reason) if the file is still there: then the old tournament would be offered again.
        // The picks journal goes first: if the app ended between the two, a journal left behind could otherwise
        // be matched against the next tournament (same first pair). Losing it only loses the recovery of a pick
        // not yet saved in a tournament that is being thrown away anyway.
        static bool DeleteState(out string error)
        {
            error = null;
            try
            {
                PickJournal.Delete(PicksPath);
                File.Delete(StatePath);
                ResultsFile.DeleteOthers(Settings.Folder, 0);
                return true;
            }
            catch (IOException ex) { error = ex.Message; }
            catch (UnauthorizedAccessException ex) { error = ex.Message; }
            return false;
        }

        // ---------- Adding images ----------

        internal void AddImagesDialog()
        {
            using (var d = new OpenFileDialog { Multiselect = true, Title = "Add images", Filter = LoadedImage.FileDialogFilter,
                RestoreDirectory = true }) // else the pictures' folder becomes the app's current one, and can't be deleted or ejected
            {
                string last = _settings.Get("lastFolder", "");
                if (Directory.Exists(last)) d.InitialDirectory = last;
                if (d.ShowDialog(this) != DialogResult.OK) return;
                _settings.Set("lastFolder", Path.GetDirectoryName(d.FileNames[0]));
                SaveOptions();
                AddPaths(d.FileNames);
            }
        }

        internal void AddFolderDialog()
        {
            string folder = FolderPicker.Show(this, "Add a folder of images", _settings.Get("lastFolder", ""));
            if (folder == null) return;
            _settings.Set("lastFolder", folder);
            SaveOptions();
            AddPaths(new[] { folder });
        }

        void OnDragEnter(object sender, DragEventArgs e)
        {
            bool files = e.Data.GetDataPresent(DataFormats.FileDrop);
            e.Effect = files ? DragDropEffects.Copy : DragDropEffects.None;
            _view.DropHint = files;
        }

        void OnDragDrop(object sender, DragEventArgs e)
        {
            _view.DropHint = false;
            var paths = e.Data.GetData(DataFormats.FileDrop) as string[];
            // Finish the drop before showing any message box so Explorer isn't left waiting.
            if (paths != null) BeginInvoke(new Action(() => { Activate(); AddPaths(paths); }));
        }

        // A question about which tournament goes on is open: images handed in wait for the answer.
        bool AddsWait { get { return _resuming || _abandoning || _reordering || _culling; } }

        // Looks for images off the UI thread (large folders take a while), then adds them.
        // Paths dropped while a search is running, or while a saved tournament is being resumed, are queued
        // and handled after it.
        async void AddPaths(IEnumerable<string> paths)
        {
            _pendingPaths.AddRange(paths);
            if (_collecting || AddsWait) return;
            _collecting = true;
            UpdateSendButton();
            UseWaitCursor = true;
            try
            {
                while (_pendingPaths.Count > 0 && !_closing && !AddsWait)
                {
                    if (!_keepLost) _lostInScan.Clear();
                    _keepLost = false;
                    string[] batch = _pendingPaths.ToArray();
                    _pendingPaths.Clear();
                    // Whether this batch has the launches queued before the window was shown (see LaunchesHandled).
                    bool launches = _launchesPending;
                    _launchesPending = false;
                    bool subfolders = _subfolders;
                    string losersSetting = _losersFolder;
                    List<string> found;
                    try { found = await Task.Run(() => CollectImages(batch, subfolders, losersSetting)); }
                    catch (Exception ex)
                    {
                        if (_closing || IsDisposed) return;
                        Ask(new Notice
                        {
                            Title = "Couldn't look for images there",
                            Text = "Couldn't look for images there:\n\n" + ex.Message,
                            Body = ex.Message,
                            Icon = MessageBoxIcon.Warning,
                        });
                        if (launches) LaunchesHandled(); // the user was told; trying them again at every start would only repeat this
                        continue;
                    }
                    if (_closing || IsDisposed) return;
                    // A saved tournament started resuming, or the user is asked whether to abandon this one, while this
                    // scan ran: these are added once it's settled.
                    if (AddsWait)
                    {
                        _pendingPaths.AddRange(found);
                        _keepLost = true;
                        _launchesPending |= launches;
                        continue;
                    }
                    AddFound(found);
                    // Not when the window closed during AddFound's question: what it added then isn't saved, so
                    // the file stays for the next start.
                    if (launches && !_closing && !IsDisposed) LaunchesHandled();
                }
            }
            finally
            {
                _collecting = false;
                if (_closing) _pendingPaths.Clear();
                if (!IsDisposed) { UseWaitCursor = false; UpdateSendButton(); }
            }
        }

        void AddFound(List<string> found)
        {
            var fresh = found.Where(p => !_t.Contains(p) && !_lostInScan.ContainsKey(p)).ToList();
            if (fresh.Count == 0)
            {
                string text = found.Count > 0 ? "Those images are already in the tournament."
                    : "No images were found there." + (_subfolders ? "" : " To look in the folders inside a folder too, turn on Subfolders in the toolbar.");
                Ask(new Notice
                {
                    Title = found.Count == 0 ? "No images were found there" : "Those images are already in the tournament",
                    Text = text,
                    Body = found.Count == 0
                        ? (_subfolders ? "Hidden folders and the Losers folder are not looked in."
                            : "To look in the folders inside a folder too, turn on Include subfolders in Settings.")
                        : "Nothing was added.",
                });
                return;
            }
            if (_shuffle || _blind)
                for (int i = fresh.Count - 1; i > 0; i--)
                {
                    int j = _random.Next(i + 1);
                    string tmp = fresh[i]; fresh[i] = fresh[j]; fresh[j] = tmp;
                }
            if (_t.IsEmpty)
            {
                // A new tournament replaces a saved one that was kept for later (its images couldn't be found
                // when resuming) or that couldn't be read at startup: ask first, so images arriving with the
                // launch don't quietly overwrite it.
                string note = _heldNote ?? "The saved tournament you kept for later will be replaced.";
                if (_holdState && Ask(new Notice
                    {
                        Title = "Start a new tournament with these images?",
                        Text = "Start a new tournament with these images?\n\n" + note,
                        Body = note.Replace("choose No", "choose Not now"),
                        Buttons = MessageBoxButtons.YesNo,
                        Icon = MessageBoxIcon.Question,
                        Default = MessageBoxDefaultButton.Button2,
                        YesText = "Start a new tournament",
                        NoText = "Not now",
                    }) != DialogResult.Yes)
                    return;
                // The held save's picks journal stays until the new tournament is written: its lines carry the old
                // tournament's id, so they never apply to the new one, and the first save of it prunes them.
                ClearHistory();
                _holdState = false;
                _heldNote = null;
            }
            _t.Add(fresh);
            SaveStateSoon();
            ShowCurrent();
        }

        // Runs on a worker thread: touches no controls; the UI settings it needs are passed in.
        static List<string> CollectImages(IEnumerable<string> paths, bool subfolders, string losersSetting)
        {
            var result = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var folders = new Dictionary<string, string>(); // folders already scanned: on-disk identity, path
            foreach (var raw in paths)
            {
                string path;
                try { path = Path.GetFullPath(raw); }
                catch (ArgumentException) { continue; }
                catch (NotSupportedException) { continue; }
                catch (IOException) { continue; }   // e.g. a path that is too long
                catch (System.Security.SecurityException) { continue; }
                if (Directory.Exists(path))
                {
                    var found = new List<string>();
                    var losers = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    CollectFolder(path, subfolders, losersSetting, found, seen, folders, losers, 0);
                    DropLosers(path, losers, found, seen, folders);
                    result.AddRange(found);
                }
                else if (LoadedImage.IsImageFile(path) && File.Exists(path) && seen.Add(path)) result.Add(path);
            }
            // Natural order: 2.jpg before 10.jpg. Windows lists a folder by name, so numbers with leading zeros or a date
            // come in that order already, and one look along the list is enough.
            for (int i = 1; i < result.Count; i++)
                if (NativeMethods.StrCmpLogicalW(result[i - 1], result[i]) > 0) { result.Sort(NativeMethods.StrCmpLogicalW); break; }
            return result;
        }

        // A relative Losers folder needn't be a direct subfolder ("..\Rejects", "Losers\Round1"), and it can be scanned
        // before the folder whose losers go there, so what was found in one is taken out again after the scan. The folder
        // the user added is never left out itself, whatever the setting says. Folders left out count as not scanned, so
        // they can still be added by name along with their parent.
        static void DropLosers(string root, HashSet<string> losers, List<string> found, HashSet<string> seen, Dictionary<string, string> folders)
        {
            if (losers.Count == 0) return;
            string top = WithoutTrailingSlash(root);
            var known = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
            Func<string, bool> dropped = dir =>
            {
                bool drop;
                if (known.TryGetValue(dir, out drop)) return drop;
                for (string d = dir; d != null && d.Length > top.Length && !drop; d = Path.GetDirectoryName(d)) drop = losers.Contains(d);
                return known[dir] = drop;
            };
            foreach (var p in found) if (dropped(Path.GetDirectoryName(p))) seen.Remove(p);
            found.RemoveAll(p => dropped(Path.GetDirectoryName(p)));
            foreach (var id in folders.Where(f => IsInside(f.Value, top) && dropped(f.Value)).Select(f => f.Key).ToList()) folders.Remove(id);
        }

        static string WithoutTrailingSlash(string folder)
        {
            return folder.Length > Path.GetPathRoot(folder).Length ? folder.TrimEnd('\\', '/') : folder;
        }

        // True for a folder below outer (not outer itself).
        static bool IsInside(string folder, string outer)
        {
            return folder.Length > outer.Length && folder.StartsWith(outer.EndsWith("\\") ? outer : outer + "\\", StringComparison.OrdinalIgnoreCase);
        }

        // Deeper than this is a loop that slipped through, not real folders: stop there rather than overflow the stack.
        const int MaxFolderDepth = 64;

        static void CollectFolder(string folder, bool subfolders, string losersSetting, List<string> result, HashSet<string> seen,
            Dictionary<string, string> folders, HashSet<string> losersFolders, int depth)
        {
            try
            {
                // A junction or symbolic link can lead back to a folder already scanned (even to a parent,
                // which loops): every folder is scanned once, recognised by its volume and file ID. Where the
                // file system has no usable IDs, links aren't followed at all, since a loop couldn't be seen.
                string id = NativeMethods.FileKey(folder);
                if (id != null)
                {
                    if (folders.ContainsKey(id)) return;
                    folders.Add(id, folder);
                }
                bool followLinks = id != null;
                // FileInfo attributes come with the directory listing, so no extra call per file.
                // "._name.jpg" files are macOS resource forks, not images.
                var dir = new DirectoryInfo(folder);
                foreach (var f in dir.EnumerateFiles())
                    if (LoadedImage.IsImageFile(f.Name) && (f.Attributes & FileAttributes.Hidden) == 0 && !f.Name.StartsWith("._")
                        && seen.Add(f.FullName))
                        result.Add(f.FullName);
                if (!subfolders || depth >= MaxFolderDepth) return;
                string losers = null;
                try { losers = LosersFolderFor(Path.Combine(folder, "x"), losersSetting); }
                catch (ArgumentException) { }   // an invalid Losers setting shouldn't hide the subfolders
                catch (NotSupportedException) { }
                catch (IOException) { }
                // Not when it is this folder or one around it ("." or ".."): losers then lie among the other images.
                if (losers != null && !string.Equals(losers, WithoutTrailingSlash(folder), StringComparison.OrdinalIgnoreCase)
                    && !IsInside(WithoutTrailingSlash(folder), losers))
                    losersFolders.Add(losers);
                // Hidden folders are skipped like hidden files. Among them are $RECYCLE.BIN, whose recycled
                // images (losers this app recycled included) would otherwise come back when a whole drive is
                // added, System Volume Information, and the profile's legacy junctions such as "My Pictures"
                // that loop back on themselves. (Only Hidden: customized folders can carry the System flag.)
                foreach (var sub in dir.EnumerateDirectories())
                    if ((sub.Attributes & FileAttributes.Hidden) == 0
                        && (followLinks || (sub.Attributes & FileAttributes.ReparsePoint) == 0)
                        && !string.Equals(sub.FullName, losers, StringComparison.OrdinalIgnoreCase))
                        CollectFolder(sub.FullName, subfolders, losersSetting, result, seen, folders, losersFolders, depth + 1);
            }
            catch (UnauthorizedAccessException) { }
            catch (IOException) { }
            catch (ArgumentException) { }
            catch (System.Security.SecurityException) { }
        }

        // ---------- Showing matches ----------

        Task<LoadedImage> GetImage(string path)
        {
            CacheEntry entry;
            if (!_cache.TryGetValue(path, out entry))
            {
                var cancel = new CancellationTokenSource();
                CancellationToken token = cancel.Token;
                entry = new CacheEntry { Cancel = cancel, Task = Task.Run(() => Decode(path, token)) };
                _cache[path] = entry;
            }
            return entry.Task;
        }

        // Waits for a decode slot, then decodes, unless the image stopped being wanted while it waited.
        static async Task<LoadedImage> Decode(string path, CancellationToken skip)
        {
            await DecodeSlots.WaitAsync().ConfigureAwait(false);
            try { return skip.IsCancellationRequested ? LoadedImage.NotLoaded(path) : LoadedImage.Load(path); }
            finally { DecodeSlots.Release(); }
        }

        // Starts decoding the next match's images in the background, while the decoded images already cached stay
        // under DecodeBudget: a few very large images (an 8192 x 8192 one is ~350 MB) would otherwise fill memory.
        // Those that don't fit are decoded when their pair comes up.
        void Preload(IEnumerable<string> paths)
        {
            foreach (var path in paths)
            {
                if (_cache.ContainsKey(path)) continue;
                if (!DecodeBudget.MayPreload(CachedBytes(), Environment.Is64BitProcess)) return;
                GetImage(path);
            }
        }

        // The memory taken by the decodes in the cache; those still running are counted by the largest finished one.
        long CachedBytes()
        {
            var finished = new List<long>();
            int running = 0;
            foreach (var entry in _cache.Values)
                if (!entry.Task.IsCompleted) running++;
                else if (entry.Task.Status == TaskStatus.RanToCompletion && entry.Task.Result != null)
                    finished.Add(DecodeBudget.Bytes(entry.Task.Result.Sizes));
            return DecodeBudget.Bytes(finished, running);
        }

        // A decode that failed (for example a file still being written when it was preloaded) is dropped so it is
        // tried again. This is safe even while the view still shows it: a failed image holds no bitmaps, so the
        // view's copy only draws its error text.
        void DropFailedDecode(string path)
        {
            CacheEntry entry;
            if (path == null || !_cache.TryGetValue(path, out entry) || entry.Task.Status != TaskStatus.RanToCompletion) return;
            LoadedImage image = entry.Task.Result;
            if (image != null && image.Bitmap != null) return;
            _cache.Remove(path);
            entry.Cancel.Dispose();
            if (image != null) Free(image);
        }

        void Free(LoadedImage image)
        {
            _view.Forget(image); // it may be drawing it for the next match
            image.Dispose();
        }

        // Frees decoded images that are not in keep, and cancels decodes of them that haven't started.
        void TrimCache(IEnumerable<string> keep)
        {
            var wanted = new HashSet<string>(keep.Where(p => p != null), StringComparer.OrdinalIgnoreCase);
            foreach (var path in _cache.Keys.Where(k => !wanted.Contains(k)).ToList())
            {
                CacheEntry entry = _cache[path];
                entry.Cancel.Cancel();
                // A finished decode is freed right away, so its memory is back before the next preloads start.
                if (entry.Task.IsCompleted)
                {
                    if (entry.Task.Status == TaskStatus.RanToCompletion && entry.Task.Result != null) Free(entry.Task.Result);
                    entry.Cancel.Dispose();
                    _cache.Remove(path);
                    continue;
                }
                entry.Task.ContinueWith(t =>
                {
                    if (t.Status == TaskStatus.RanToCompletion && t.Result != null) t.Result.Dispose();
                    entry.Cancel.Dispose();
                });
                _cache.Remove(path);
            }
        }

        async void ShowCurrent()
        {
            int token = ++_showToken;
            _ready = false;
            UpdateStatus();

            if (_t.IsEmpty)
            {
                _shownLeft = _shownRight = _shownChampion = null;
                _view.ShowMessage(_layout.WelcomeText);
                _onScreen = new string[0];
                TrimCache(_onScreen);
                return;
            }

            if (_t.Champion != null)
            {
                string champion = _t.Champion;
                // The champion's buttons are live from here (UpdateStatus above), even if its image is still
                // loading, so the double-click guard starts now too.
                _pairShownAt = Environment.TickCount;
                TrimCache(_onScreen.Concat(new[] { champion }));
                DropFailedDecode(champion);
                var task = GetImage(champion);
                if (!task.IsCompleted) _view.Loading = true;
                LoadedImage image = await task;
                if (token != _showToken) return;
                _shownLeft = _shownRight = null;
                // The same champion again (the UI or its page size was changed) keeps the zoom, like a pair does.
                _view.ShowSingle(image, _layout.ChampionBanner, !string.Equals(champion, _shownChampion, StringComparison.OrdinalIgnoreCase));
                _shownChampion = champion;
                _onScreen = new[] { champion };
                _pairShownAt = Environment.TickCount; // the champion's buttons are guarded like the Keep buttons
                TrimCache(_onScreen);
                return;
            }

            string left = _t.Left, right = _t.Right;
            var upcoming = _t.Upcoming(2).ToList();
            var keep = new List<string> { left, right };
            keep.AddRange(upcoming);
            // Before starting new decodes, drop (or cancel) everything not needed now or still on screen, so a
            // quick run of undos or picks doesn't pile up decodes of pairs that were never shown. Earlier
            // preloads of this pair (and of the next) stay.
            TrimCache(keep.Concat(_onScreen));
            DropFailedDecode(left);
            DropFailedDecode(right);
            var tl = GetImage(left);
            var tr = GetImage(right);
            if (!tl.IsCompleted || !tr.IsCompleted) _view.Loading = true;
            await Task.WhenAll(tl, tr);
            if (token != _showToken) return;

            bool samePair = string.Equals(left, _shownLeft, StringComparison.OrdinalIgnoreCase)
                            && string.Equals(right, _shownRight, StringComparison.OrdinalIgnoreCase);
            _view.ShowPair(tl.Result, tr.Result, !samePair && !_keepZoom);
            if (!samePair) _pairShownAt = Environment.TickCount;
            _shownLeft = left;
            _shownRight = right;
            _shownChampion = null;
            _onScreen = new[] { left, right };
            TrimCache(keep); // only after the view stops showing the previous pair
            // Preloads start only now, once the previous pair's images are freed, and only within the budget.
            Preload(upcoming);
            _ready = true;
            if (upcoming.Count == 2) PrepareNext(upcoming[0], upcoming[1], token);
        }

        // Once the next pair is decoded, the view draws it ahead, so it is there as soon as this one is decided.
        async void PrepareNext(string left, string right, int token)
        {
            CacheEntry l, r;
            if (!_cache.TryGetValue(left, out l)) return; // no room for it now
            if (!_cache.TryGetValue(right, out r))
            {
                // Perhaps refused only because the first one's size wasn't known yet: ask again now that it is.
                await l.Task;
                if (token != _showToken || _closing || IsDisposed) return;
                Preload(new[] { left, right });
                if (!_cache.TryGetValue(left, out l) || !_cache.TryGetValue(right, out r)) return;
            }
            await Task.WhenAll(l.Task, r.Task);
            if (token == _showToken && !_closing && !IsDisposed) _view.Prepare(l.Task.Result, r.Task.Result, !_keepZoom);
        }

        void UpdateStatus()
        {
            var s = new StatusInfo
            {
                HasMatch = _t.HasMatch,
                Champion = _t.Champion,
                SendNote = _sendNote,
                CanUndo = _history.Count > 0,
                MatchesPlayed = _t.MatchesPlayed,
            };
            if (s.HasMatch)
            {
                s.Round = _t.Round;
                s.MatchInRound = _t.MatchInRound;
                s.MatchesInRound = _t.MatchesInRound;
                s.Bye = _blind && _t.ByeThisRound != null ? "name hidden" : _t.ByeThisRound;
                s.Remaining = _t.Remaining;
                s.TotalMatches = _t.TotalMatches;
                s.CanDecideLater = _t.CanDecideLater;
                s.CanKeepBoth = _t.CanKeepBoth;
                Text = string.Format("{0} — Round {1}, {2} left", AppName, _t.Round, _t.Remaining);
            }
            else if (s.Champion != null)
            {
                s.TotalMatches = _t.MatchesPlayed;
                s.CanShowStandings = _t.Results.Count > 0;
                Text = AppName + " — Champion: " + Path.GetFileName(s.Champion);
            }
            else Text = AppName;

            _layout.ShowStatus(s);
            UpdateSendButton();
        }

        // ---------- Send to ----------

        // True when the champion can be sent now: the tournament is decided, nothing is being moved, counted or asked, and the
        // launcher's shortcut exists (it is looked at again each time), and the contract takes the champion's path: a type or a
        // path it refuses (.jpe, .jfif, .dib, a network path, one that is too long) would only end in a refusal, so no button
        // (the text is looked at before the shortcut, so nothing touches the disk for such a champion).
        bool CanSend()
        {
            return _t.Champion != null && !_t.HasMatch && !_busy && !_resuming && !_collecting && _pendingPaths.Count == 0
                && !Stopping && SendTo.ChampionProblem(_t.Champion) == null && SendTo.Available(_sendFolder);
        }

        // Also shows whether Quick cull can be used: it waits for the same things.
        void UpdateSendButton()
        {
            if (_layout == null || IsDisposed) return;
            _layout.ShowCullButton(OffersCull, CanCull);
            bool show = CanSend();
            _layout.ShowSendButton(show);
            if (!show && _sendNote != null)
            {
                _sendNote = null;
                _sendNoteTimer.Stop();
                UpdateStatus(); // the timer would have taken the note off the status line
            }
        }

        internal void OnSendClick()
        {
            // A click that is the second half of a double-click on the champion's buttons does nothing, as for them.
            if (!CanSend() || JustShown) { UpdateSendButton(); return; }
            string champion = SendTo.Normalize(_t.Champion);
            try
            {
                if (!File.Exists(champion))
                    throw new SendError("The champion's file could not be found. It may have been moved or deleted.");
                SendTo.Send(_sendFolder, SendTo.ReceiverId, "pictures", new[] { champion },
                    SendTo.NowMs, SendTo.RandomHex, SendTo.StartExplorer);
            }
            catch (SendError ex)
            {
                Ask(new Notice { Title = "Couldn't send it to " + SendTo.ReceiverName, Text = ex.Message });
                _view.Focus();
                return;
            }
            _sendNote = "Asked the launcher to open this in " + SendTo.ReceiverName;
            _sendNoteTimer.Stop();
            _sendNoteTimer.Start();
            UpdateStatus();
            _view.Focus();
        }

        // ---------- Quick cull ----------

        // Only before anything was decided or put off. Undo steps say so too: a pair put off leaves no other trace.
        bool OffersCull { get { return _t.CanCull && OnlyCulls; } }

        bool OnlyCulls { get { return _history.All(h => h.Cull); } } // also when there are no undo steps

        // Not while a search runs: it may already have listed images that are taken out now.
        bool CanCull { get { return OffersCull && !_busy && !_collecting && _pendingPaths.Count == 0 && !AddsWait && !Stopping; } }

        // Takes the images the user marks out of the tournament, in one undo step. No file is touched, whatever happens to
        // losing images.
        internal async void QuickCull()
        {
            if (!CanCull) return;
            List<string> rejects;
            _culling = true;
            try { rejects = CullWindow.Show(this, _layout is NewLayout, _t.AliveImages().ToList(), _blind, DecodeSlots); }
            finally { _culling = false; UpdateSendButton(); } // this window became active before that, and turned the button off
            if (Stopping) return;
            if (rejects == null) AddPendingPaths();
            else
            {
                var before = new UndoEntry { Before = _t.TakeSnapshot(), Cull = true };
                bool changed = await ChangeOrder(t => t.Cull(rejects), "The images were not removed", delegate
                {
                    AddUndo(before);
                    // What was handed in since the window opened may hold rejects: they were in the tournament then.
                    if (_pendingPaths.Count == 0) return;
                    _lostInScan.Clear();
                    foreach (string p in rejects) _lostInScan[p] = false;
                    _keepLost = true;
                });
                if (changed) ShowCurrent();
            }
            if (!Stopping) _view.Focus();
        }

        // ---------- Standings ----------

        internal void ShowStandings()
        {
            if (_t.HasMatch || _t.Champion == null || _t.Results.Count == 0 || _busy || Stopping || JustShown) return;
            StandingsWindow.Show(this, _layout is NewLayout, Standings.Of(_t), DecodeSlots, AskOver);
            if (!IsDisposed && !_closing) _view.Focus();
        }

        // A question or notice over another window of the app than this one.
        DialogResult AskOver(Notice notice, IWin32Window owner)
        {
            return _layout.Ask(notice, owner);
        }

        // ---------- Picking ----------

        // True just after a new pair (or the champion) appeared, when a click is the second half of a double-click.
        bool JustShown { get { return unchecked(Environment.TickCount - _pairShownAt) < PickGuardMs; } }

        internal void OnLeftButton()
        {
            if (_t.HasMatch) Choose(true);
            else if (_t.Champion != null && !JustShown) ShowInExplorer(_t.Champion);
            _view.Focus();
        }

        internal void OnRightButton()
        {
            // Double-clicking Keep Right in the final would otherwise land the second click on New Tournament.
            if (_t.HasMatch) Choose(false);
            else if (_t.Champion != null && !JustShown) NewTournament(false);
            _view.Focus();
        }

        async void Choose(bool keepLeft)
        {
            if (!_ready || !_t.HasMatch || JustShown || _busy || Stopping) return;
            // "Delete permanently" left selected from an earlier session is confirmed once before it's used.
            if (_loserAction == DeleteAction && !_deleteConfirmed)
            {
                bool confirmed = ConfirmDelete("\"Delete permanently\" is still selected from last time.\n\n");
                if (Stopping) return; // the window closed while the question was open
                if (!confirmed)
                {
                    _loserAction = MoveAction;
                    _layout.ShowOptions();
                    SaveOptions();
                    return;
                }
                _deleteConfirmed = true;
                if (!_t.HasMatch) return; // the pair is read below, after the question
            }
            // The file work runs on a worker thread, and the Recycle Bin operation keeps the window responsive
            // while it runs (seconds on a network drive), so a key press or click could start another pick, an
            // undo or a new tournament in the middle of this one and act on the wrong match. Those wait until
            // this pick is done: _busy stays set until it has been recorded.
            _busy = true;
            UpdateSendButton();
            try { await ChooseNow(keepLeft); }
            finally
            {
                _busy = false;
                UpdateSendButton();
                _pick = null;
                // The window was closed during the pick, or a cancelled shutdown is finishing the close (see WndProc).
                if (_closeWhenDone && !IsDisposed && IsHandleCreated) BeginInvoke(new Action(Close));
            }
        }

        async Task ChooseNow(bool keepLeft)
        {
            // Everything the pick needs is read here, on the UI thread, before the file work starts: the worker
            // touches no controls, and the pick is recorded afterwards only on the match it was made on.
            var pick = _pick = new PendingPick { Left = _t.Left, Right = _t.Right, LeftMade = MadeWith(_t.Left), RightMade = MadeWith(_t.Right), KeepLeft = keepLeft };
            string loser = pick.Loser = keepLeft ? pick.Right : pick.Left;
            string winner = keepLeft ? pick.Left : pick.Right;
            var action = (LoserAction)_loserAction;
            string losersSetting = _losersFolder;
            // The journal line the worker writes before touching the loser (see PickJournal). None while
            // tournament.txt is held: this tournament isn't the one saved there.
            PickEntry journal = _holdState ? null
                : new PickEntry { Tournament = _t.Id, Played = _t.MatchesPlayed, KeepLeft = keepLeft, Left = pick.Left, Right = pick.Right };
            LoserFiles files;
            try
            {
                // A slow or sleeping network drive, or a big file moved to another drive (which copies it), used
                // to freeze the window here.
                pick.Files = Task.Run(() => HandleLoserFile(loser, winner, action, losersSetting, journal));
                files = await pick.Files;
                if (pick.Done || IsDisposed) return; // recorded (or dropped) while Windows was shutting down
                if (_closing)
                {
                    // Windows is shutting down and the close stopped waiting for this file work before it was done.
                    // It has finished now: record it, so the saved tournament doesn't list a loser that is gone. A
                    // Recycle Bin step that hasn't started is skipped: that loser is still where it was.
                    if (files.NeedsRecycle) pick.Done = true;
                    else RecordWhileClosing(pick, files);
                    return;
                }
                if (files.NeedsRecycle) RecycleLoser(loser);
            }
            catch (Exception ex)
            {
                pick.Done = true;
                if (IsDisposed || _closing) return;
                Ask(new Notice
                {
                    Title = "Couldn't handle the losing image",
                    Text = "Couldn't handle the losing image:\n" + loser + "\n\n" + ex.Message + "\n\nThe pick was not recorded.",
                    Body = loser + "\n\n" + ex.Message + "\n\nThe pick was not recorded.",
                    Icon = MessageBoxIcon.Warning,
                });
                return;
            }
            if (pick.Done || IsDisposed) return;
            if (_closing) { RecordWhileClosing(pick, files); return; } // Windows shut down during the Recycle Bin step

            if (RecordPick(pick, files))
            {
                SaveStateSoon();
                ShowCurrent();
                return;
            }
            // Can't happen while _busy holds off picks, undo and New Tournament (adding images only appends), but
            // if the match did change, the user is told rather than the pick landing on another pair.
            string where = files.MovedTo != null ? "It was moved to:\n" + files.MovedTo
                : files.Missing ? "Its file was already gone."
                : files.Action == LoserAction.Delete ? "It was deleted."
                : files.Action == LoserAction.RecycleBin ? "It was sent to the Recycle Bin."
                : "It was left where it was.";
            Ask(new Notice
            {
                Title = "The pick was not recorded",
                Text = "The match changed while the losing image was being handled, so the pick was not recorded:\n"
                    + loser + "\n\n" + where,
                Body = "The match changed while the losing image was being handled.\n\n" + loser + "\n\n" + where,
                Icon = MessageBoxIcon.Warning,
            });
        }

        internal void DecideLater() { ChangePair(t => t.DecideLater(), "The match was not put off"); }

        internal void KeepBoth()
        {
            ShortSettings left = MadeWith(_t.Left), right = MadeWith(_t.Right);
            ChangePair(t => t.KeepBoth(left, right), "Keeping both was not recorded");
        }

        // The settings of an image that is decoded for the screen; null, not known, rather than waiting for one that isn't.
        ShortSettings MadeWith(string path)
        {
            CacheEntry entry;
            if (path == null || !_cache.TryGetValue(path, out entry) || entry.Task.Status != TaskStatus.RanToCompletion) return null;
            LoadedImage image = entry.Task.Result;
            return image == null || image.Bitmap == null ? null : ShortSettings.Of(image.Generation);
        }

        // Goes on without deciding the match. No file is touched, whatever happens to losing images.
        async void ChangePair(Func<Tournament, bool> change, string failed)
        {
            if (!_t.HasMatch) return;
            _view.Focus();
            if (!_ready || JustShown) return;
            var before = new UndoEntry { Before = _t.TakeSnapshot() };
            if (!await ChangeOrder(change, failed)) return;
            AddUndo(before);
            ShowCurrent();
        }

        // A pick that finished after closing (for a Windows shutdown) already saved: recorded and saved at once,
        // without showing anything.
        void RecordWhileClosing(PendingPick pick, LoserFiles files)
        {
            string error;
            if (RecordPick(pick, files)) SaveState(out error);
        }

        void AddUndo(UndoEntry entry)
        {
            _history.Add(entry);
            if (_history.Count > MaxUndo) _history.RemoveAt(0);
        }

        // Records a pick whose file work is done, if the match it was made on is still the current one.
        bool RecordPick(PendingPick pick, LoserFiles files)
        {
            pick.Done = true;
            if (!_t.HasMatch || _t.Left != pick.Left || _t.Right != pick.Right) return false;
            if (files.Action == LoserAction.Move || files.Action == LoserAction.Keep)
            {
                AddUndo(new UndoEntry { Before = _t.TakeSnapshot(), Loser = pick.Loser, MovedTo = files.MovedTo,
                    Pick = files.MovedTo == null ? null : new PickEntry { Tournament = _t.Id, Played = _t.MatchesPlayed, KeepLeft = pick.KeepLeft, Left = pick.Left, Right = pick.Right } });
            }
            else ClearHistory(); // recycled or deleted: neither this pick nor any before it can be undone
            _t.Choose(pick.KeepLeft, files.Missing ? LoserFate.Missing : files.MovedTo != null ? LoserFate.Moved
                : files.Action == LoserAction.RecycleBin ? LoserFate.Recycled : files.Action == LoserAction.Delete ? LoserFate.Deleted : LoserFate.Kept, files.MovedTo, pick.LeftMade, pick.RightMade);
            if (_collecting)
            {
                if (files.MovedTo != null) _lostInScan.Remove(files.MovedTo); // back there after an undo
                _lostInScan[pick.Loser] = files.Missing || files.MovedTo != null || files.Action == LoserAction.Delete || files.Action == LoserAction.RecycleBin;
            }
            return true;
        }

        // Runs on a worker thread: touches no controls; the Losers setting is passed in. Moves or deletes the
        // loser. The Recycle Bin is left to the UI thread (RecycleLoser): it needs the window as its owner.
        static LoserFiles HandleLoserFile(string loser, string winner, LoserAction action, string losersSetting, PickEntry journal)
        {
            // Two spellings of one file (a mapped drive and its UNC path, a short name, a link) can meet in a
            // match. The loser is then just a duplicate entry: drop it, and leave the winner's file alone.
            if (action != LoserAction.Keep && NativeMethods.IsSameFile(loser, winner)) action = LoserAction.Keep;
            var files = new LoserFiles { Action = action };
            if (action == LoserAction.Keep) return files; // nothing is touched: no journal line needed
            // Written and flushed before the loser is moved, deleted or (later, on the UI thread) recycled, so a
            // pick whose file work happened is found when resuming even if the app ended before saving it. A
            // failed write doesn't stop the pick. Also when the loser is already gone: the pick is then applied
            // on resume rather than asked about as a missing image.
            if (journal != null) PickJournal.Append(PicksPath, journal);
            if (IsGone(loser)) { files.Missing = true; return files; }
            if (action == LoserAction.Move) files.MovedTo = MoveToLosersFolder(loser, losersSetting);
            else if (action == LoserAction.Delete) File.Delete(loser);
            return files;
        }

        // True when the file is no longer there. Throws when that can't be told, such as with its drive unplugged: File.Exists
        // says false then too, and the pick would count although the image comes back with the drive.
        static bool IsGone(string path)
        {
            if (File.Exists(path)) return false;
            try { return (File.GetAttributes(path) & FileAttributes.Directory) != 0; } // a folder has its name now
            catch (FileNotFoundException) { return true; }
            catch (DirectoryNotFoundException)
            {
                if (Directory.Exists(Path.GetPathRoot(path))) return true;
                throw new IOException("The drive or network folder it is on can't be reached. Connect it, then pick again.");
            }
            catch (ArgumentException) { return true; } // not a path Windows can have
            catch (NotSupportedException) { return true; }
        }

        // Returns the new location, or null when the Losers folder is the image's own folder (it stays put).
        static string MoveToLosersFolder(string path, string losersSetting)
        {
            string folder = LosersFolderFor(path, losersSetting);
            if (string.Equals(folder, Path.GetDirectoryName(path), StringComparison.OrdinalIgnoreCase)) return null;
            Directory.CreateDirectory(folder);
            string dest = UniquePath(Path.Combine(folder, Path.GetFileName(path)));
            File.Move(path, dest);
            return dest;
        }

        void RecycleLoser(string path)
        {
            if (!RecycleBin.Send(this, path))
                throw new IOException((Path.GetFullPath(path).Length >= 260
                        ? "Windows can't put files with paths longer than 260 characters in the Recycle Bin, so it was left alone."
                        : "Windows can't put this image in the Recycle Bin (it is on a network drive or USB stick, is too big for "
                          + "the Recycle Bin, or the Recycle Bin is turned off for that drive), so it was left alone.")
                    + "\n\nTo handle images there, choose \"Move to Losers folder\" or \"Delete permanently\".");
        }

        // The Losers folder setting without quotes and with its environment variables filled in. "D:" and "D:Rejects" mean
        // D:\ and D:\Rejects: Windows would take them from the app's own current folder on that drive.
        internal static string ExpandLosersSetting(string losersSetting)
        {
            string s = Environment.ExpandEnvironmentVariables(losersSetting.Trim().Trim('"'));
            bool driveOnly = s.Length >= 2 && s[1] == ':' && ((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= 'a' && s[0] <= 'z'))
                && (s.Length == 2 || (s[2] != '\\' && s[2] != '/'));
            return driveOnly ? s.Substring(0, 2) + "\\" + s.Substring(2) : s;
        }

        internal static string LosersFolderFor(string imagePath, string losersSetting)
        {
            string imageFolder = Path.GetDirectoryName(imagePath);
            string configured = ExpandLosersSetting(losersSetting);
            if (configured.Length == 0) configured = "Losers";
            // "\Rejects" means the root of the image's own drive, not of the drive the app happened to start on.
            else if ((configured[0] == '\\' || configured[0] == '/') && !configured.StartsWith(@"\\") && !configured.StartsWith("//"))
                configured = Path.Combine(Path.GetPathRoot(imageFolder), configured.TrimStart('\\', '/'));
            // Path.Combine returns the configured path itself when it is absolute.
            string full = Path.GetFullPath(Path.Combine(imageFolder, configured));
            // "Losers\" is the same folder as "Losers": drop a trailing separator (but keep a drive root's) so the
            // comparisons with folder paths work. Without this the scan didn't skip the Losers folder, and ".\"
            // renamed losers in place instead of leaving them alone.
            return WithoutTrailingSlash(full);
        }

        static string UniquePath(string path)
        {
            if (!File.Exists(path)) return path;
            string dir = Path.GetDirectoryName(path), name = Path.GetFileNameWithoutExtension(path), ext = Path.GetExtension(path);
            for (int i = 2; ; i++)
            {
                string candidate = Path.Combine(dir, string.Format("{0} ({1}){2}", name, i, ext));
                if (!File.Exists(candidate)) return candidate;
            }
        }

        internal async void Undo()
        {
            if (_history.Count == 0 || _busy || Stopping) return;
            var last = _history[_history.Count - 1];
            if (last.Loser == null)
            {
                if (!await ChangeOrder(t => { TakeBack(t, last); return true; }, "The undo was not done")) return;
                _history.Remove(last);
                ShowCurrent();
                _view.Focus();
                return;
            }
            // Like a pick: the move back runs on a worker thread, and nothing else may change the tournament
            // until the undo is recorded.
            _busy = true;
            UpdateSendButton();
            try { await UndoNow(last); }
            finally
            {
                _busy = false;
                UpdateSendButton();
                _undoing = null;
                _undoMove = null;
                if (_stateDue && !_closing && !IsDisposed) SaveStateSoon(); // a save that waited for the undo
                if (_closeWhenDone && !IsDisposed && IsHandleCreated) BeginInvoke(new Action(Close)); // closed during the undo
            }
        }

        async Task UndoNow(UndoEntry last)
        {
            if (last.MovedTo != null)
            {
                string from = last.MovedTo, to = last.Loser;
                bool back;
                while (_saving != null) { await _saving; await Task.Yield(); } // it has the tournament from before the undo
                if (IsDisposed || _closing) return;
                Tournament undone = null; // none while tournament.txt is held: this tournament isn't the one saved there
                if (!_holdState)
                {
                    undone = _t.Clone();
                    TakeBack(undone, last);
                }
                try
                {
                    _undoing = last;
                    _undoMove = Task.Run(() => MoveBack(from, to, () => SaveUndone(undone, last.Pick)));
                    back = await _undoMove;
                }
                catch (Exception ex)
                {
                    if (IsDisposed || _closing) return;
                    _undoing = null;
                    SaveStateSoon(); // the pick stands: SaveUndone may have saved the tournament without it
                    Ask(new Notice
                    {
                        Title = "Couldn't move the image back",
                        Text = "Couldn't move the image back from the Losers folder:\n" + from + "\n\n" + ex.Message,
                        Body = "It was moved to:\n" + from + "\n\n" + ex.Message,
                        Icon = MessageBoxIcon.Warning,
                    });
                    return;
                }
                if (IsDisposed) return;
                if (_closing)
                {
                    // Windows is shutting down and the close stopped waiting for this move before it was done. The
                    // image is back now, so the undo is recorded and saved; if the close already recorded it, the
                    // entry is no longer the last one and nothing happens twice.
                    if (back && _history.Count > 0 && _history[_history.Count - 1] == last)
                    {
                        UndoPick(last);
                        string error;
                        SaveState(out error);
                    }
                    return;
                }
                if (!back)
                {
                    if (Stopping) return; // closing: the pick stands, without a question
                    _undoing = null;
                    if (_stateDue) SaveStateSoon(); // not held up by the question
                    // It used to stay the next pick to undo, so no pick before it could be undone either.
                    var without = Ask(new Notice
                    {
                        Title = "Undo the pick without this image?",
                        Text = "The image is no longer in the Losers folder:\n" + from + "\n\nUndo the pick without it?",
                        Body = "It is no longer in the Losers folder:\n" + from
                            + "\n\nThe pick is taken back, but this image can't return to the tournament.",
                        Buttons = MessageBoxButtons.YesNo,
                        Icon = MessageBoxIcon.Warning,
                        YesText = "Undo without it",
                        NoText = "Keep the pick",
                    });
                    if (without != DialogResult.Yes || _closing || IsDisposed) return; // asked to close meanwhile: this answer still counts
                    _undoneWithout.Add(to);
                }
            }
            UndoPick(last);
            SaveStateSoon();
            ShowCurrent();
            _view.Focus();
        }

        // Runs on a worker thread, before an undo moves its image back. If the app ended after the move and before the undo was
        // saved, the saved tournament would still have the pick, and the image would be back in its folder but out of the
        // tournament. So the tournament with the undo is saved first, and before that the pick's journal line is written again:
        // if the app ends before the move, resuming finds the loser gone and applies the pick (PickJournal.Reconcile). A failed
        // write doesn't stop the undo, as with a pick: it is saved after the move.
        static void SaveUndone(Tournament undone, PickEntry pick)
        {
            // The pair can be another one, when the winner is gone since (see _undoneWithout): then the line wouldn't match.
            if (undone == null || pick == null || undone.MatchesPlayed != pick.Played || undone.Left != pick.Left || undone.Right != pick.Right) return;
            if (PickJournal.Append(PicksPath, pick)) WriteState(undone, null);
        }

        // Runs on a worker thread. Moves an undone pick's loser back; also true when the user already put it back. False when
        // the image is gone. Throws when it can't be moved, or when that can't be told (its drive isn't connected). save runs
        // right before the move.
        static bool MoveBack(string from, string to, Action save)
        {
            if (IsDeleted(from))
            {
                if (File.Exists(to)) return true;
                return false;
            }
            if (File.Exists(to)) throw new IOException("A file with that name already exists at the original location.");
            // The user may have deleted the emptied folder since. The undo failed then, and so did every one before it.
            Directory.CreateDirectory(Path.GetDirectoryName(to));
            save();
            File.Move(from, to);
            return true;
        }

        // True only when Windows says there is no such file on a drive that is there; never throws, unlike IsGone. The Losers
        // folder itself may be gone: the app made it, and deleting all of it is how losers are cleared out.
        internal static bool IsDeleted(string path)
        {
            try { File.GetAttributes(path); return false; }
            catch (FileNotFoundException) { return true; }
            catch (DirectoryNotFoundException) { return Directory.Exists(Path.GetPathRoot(path)); }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        // No pick made so far can be undone any more.
        void ClearHistory()
        {
            _history.Clear();
            _undoneWithout.Clear(); // it is for older undo steps only: the images can be part of another tournament
        }

        internal void NewTournament(bool confirm)
        {
            // Not in the middle of a pick, nor while a saved tournament is being resumed (it would come back).
            if (_busy || AddsWait || Stopping) return;
            if (confirm && _t.HasMatch && !ConfirmAbandon())
            {
                if (!Stopping) AddPendingPaths();
                return;
            }
            // Images that lost but are still where they were can join the new tournament.
            foreach (var p in _lostInScan.Where(l => !l.Value).Select(l => l.Key).ToList()) _lostInScan.Remove(p);
            _t = new Tournament();
            ClearHistory();
            _stateDue = false;
            if (!_settingsUnsaved) _saveTimer.Stop(); // a settings retry keeps the timer going
            // After stopping the timer: a delete that fails restarts it to try again.
            if (_launchesDelete) DeleteLaunches(); // launch images already dealt with don't come back next start
            if (!_holdState) // a saved tournament kept for later stays until a new one starts
            {
                // If it can't be deleted (another program has it open), the save timer tries again and warns, so
                // the old tournament isn't silently offered again at the next start.
                WaitForSave();
                string error;
                if (!DeleteState(out error))
                {
                    _stateDue = true;
                    if (!_saveTimer.Enabled) _saveTimer.Start();
                }
            }
            ShowCurrent();
            _view.Focus();
            AddPendingPaths(); // images handed in while the question was open start the new tournament
        }

        // The question pumps messages: another launch can hand in images meanwhile. They used to join the tournament
        // that was then thrown away; now they wait for the answer.
        bool ConfirmAbandon()
        {
            _abandoning = true;
            try
            {
                return Ask(new Notice
                {
                    Title = "Abandon the current tournament?",
                    Text = "Abandon the current tournament?\n\nImages that already lost stay where they were moved.",
                    Body = "Images that already lost stay where they were moved.",
                    Buttons = MessageBoxButtons.YesNo,
                    Icon = MessageBoxIcon.Question,
                    YesText = "Abandon it",
                    NoText = "Keep playing",
                }) == DialogResult.Yes;
            }
            finally { _abandoning = false; UpdateSendButton(); } // see QuickCull
        }

        void ShowInExplorer(string path)
        {
            // Explorer shows some other folder, without a word, for a file that isn't there.
            if (!File.Exists(path))
            {
                const string Gone = "It may have been moved or deleted, or its drive isn't connected.\n\n";
                Ask(new Notice
                {
                    Title = "The image could not be found",
                    Text = "The image could not be found. " + Gone + path,
                    Body = Gone + path,
                    Icon = MessageBoxIcon.Warning,
                });
                return;
            }
            try { using (Process.Start(ExplorerStart(path))) { } }
            catch (System.ComponentModel.Win32Exception ex)
            {
                Ask(new Notice { Title = "Couldn't open Explorer", Text = "Couldn't open Explorer:\n\n" + ex.Message, Body = ex.Message, Icon = MessageBoxIcon.Warning });
            }
        }

        // By its full path: Windows looks for a bare "explorer.exe" in the current folder first, which can be one with
        // downloaded files.
        internal static ProcessStartInfo ExplorerStart(string path)
        {
            string explorer = SendTo.ExplorerPath(Environment.GetEnvironmentVariable) ?? @"C:\Windows\explorer.exe";
            return new ProcessStartInfo(explorer, "/select,\"" + path + "\"") { UseShellExecute = false };
        }

        // ---------- Losers settings ----------

        // The user picked a loser action in a layout. "Delete permanently" is confirmed first; if it is turned down
        // the layout shows the old choice again.
        internal void RequestLoserAction(int index)
        {
            if (index < 0 || index >= LoserActionNames.Length || index == _loserAction) { _layout.ShowOptions(); return; }
            if (index == DeleteAction)
            {
                if (!ConfirmDelete(""))
                {
                    _layout.ShowOptions();
                    return;
                }
                _deleteConfirmed = true;
            }
            _loserAction = index;
            _layout.ShowOptions();
            SaveOptions();
        }

        bool ConfirmDelete(string intro)
        {
            return Ask(new Notice
            {
                Title = "Delete losing images permanently?",
                Text = intro + "Losing images will be permanently deleted. They will NOT go to the Recycle Bin and can't be recovered.\n\nUse permanent delete?",
                Body = intro + "Losing images will be deleted for good. They will not go to the Recycle Bin and can't be recovered.",
                Buttons = MessageBoxButtons.YesNo,
                Icon = MessageBoxIcon.Warning,
                Default = MessageBoxDefaultButton.Button2,
                YesText = "Delete them permanently",
                NoText = "Cancel",
                Dangerous = true,
            }) == DialogResult.Yes;
        }

        internal void BrowseLosersFolder()
        {
            string folder = FolderPicker.Show(this, "Choose the Losers folder", BrowseStart(_losersFolder, _settings.Get("lastFolder", "")));
            if (folder == null) return;
            _losersFolder = folder;
            _layout.ShowOptions();
            SaveOptions(); // the box never had focus, so its Leave (which saves) won't come
        }

        // Where Browse opens: the Losers folder when it is a full path, else the folder images were last added from (also
        // when the box holds something that can't be a path).
        static string BrowseStart(string losersSetting, string lastFolder)
        {
            string current = ExpandLosersSetting(losersSetting);
            try { return Path.IsPathRooted(current) ? current : lastFolder; }
            catch (ArgumentException) { return lastFolder; }
        }

        // ---------- Keyboard ----------

        protected override void OnKeyUp(KeyEventArgs e)
        {
            base.OnKeyUp(e);
            if (e.KeyCode == Keys.X) _view.ShowOther = false;
        }

        // The key can be let go in another window.
        protected override void OnDeactivate(EventArgs e)
        {
            base.OnDeactivate(e);
            _view.ShowOther = false;
        }

        protected override bool ProcessTabKey(bool forward)
        {
            return _layout.HandleTab(forward) || base.ProcessTabKey(forward);
        }

        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (keyData == Keys.Escape && _layout.HandleEscape()) return true;
            if (_layout.OwnsKeys || KeyRouting.IsInputControl(ActiveControl)) return base.ProcessCmdKey(ref msg, keyData);
            switch (keyData)
            {
                case Keys.Left:
                case Keys.A:
                case Keys.D1:
                case Keys.NumPad1:
                    if (_t.HasMatch && !KeyRouting.IsRepeat(msg)) { _layout.PickKeyPressed(true); Choose(true); }
                    return true;
                case Keys.Right:
                case Keys.D:
                case Keys.D2:
                case Keys.NumPad2:
                    if (_t.HasMatch && !KeyRouting.IsRepeat(msg)) { _layout.PickKeyPressed(false); Choose(false); }
                    return true;
                case Keys.Down:
                case Keys.L:
                    if (!_t.HasMatch) break; // the arrows then move between the buttons
                    if (!KeyRouting.IsRepeat(msg)) DecideLater();
                    return true;
                case Keys.Up:
                case Keys.B:
                    if (!_t.HasMatch) break;
                    if (!KeyRouting.IsRepeat(msg)) KeepBoth();
                    return true;
                case Keys.Apps:
                case Keys.Shift | Keys.F10:
                    if (!KeyRouting.IsRepeat(msg)) ShowImageMenuByKey();
                    return true;
                case Keys.Control | Keys.Z:
                case Keys.Back:
                    Undo();
                    return true;
                case Keys.V:
                case Keys.S:
                    ToggleTwoUp();
                    return true;
                case Keys.X:
                    // Held down it stays with the first press: a new pair starts with its left image.
                    if (KeyRouting.IsRepeat(msg)) return true;
                    if (_view.Mode != ViewMode.Flip) SetMode(ViewMode.Flip);
                    else _view.ShowOther = true;
                    return true;
                case Keys.I:
                    if (!KeyRouting.IsRepeat(msg)) ToggleGenerationSettings();
                    return true;
                case Keys.F:
                case Keys.D0:
                case Keys.Home:
                    _view.ResetView();
                    return true;
                case Keys.Oemplus:
                case Keys.Add:
                case Keys.Shift | Keys.Oemplus: // "+" on a US keyboard is Shift and the "=" key
                case Keys.Shift | Keys.Add:
                    _view.ZoomBy(1.25f);
                    return true;
                case Keys.OemMinus:
                case Keys.Subtract:
                    _view.ZoomBy(0.8f);
                    return true;
                case Keys.Control | Keys.O:
                    AddImagesDialog();
                    return true;
                case Keys.Control | Keys.Shift | Keys.O:
                    AddFolderDialog();
                    return true;
            }
            return base.ProcessCmdKey(ref msg, keyData);
        }
    }
}
