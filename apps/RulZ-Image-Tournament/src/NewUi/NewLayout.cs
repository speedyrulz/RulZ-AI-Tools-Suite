using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // The new look (RulZ Design Guide, comfortable): a one-screen app, so a 72px icon rail at every width with the
    // mark, the tournament's progress ring and, at its foot, Help, the theme and Settings; a page header with the round
    // and match, what happens to the loser, and the view's actions; the images; and the pick bar with Keep left and
    // Keep right. Options live in the Settings panel, the keys and the bracket rules in the Help panel.
    sealed class NewLayout : UiLayout
    {
        readonly ToolTip _tips = new ToolTip();
        readonly Timer _flashTimer = new Timer { Interval = 160 };
        readonly Timer _rebuildTimer = new Timer { Interval = 15 }; // see SetPageSize

        RailPanel _rail;
        Surface _header, _pickBar;
        LogoBox _mark;
        NRing _ring;
        NButton _help, _themeButton, _settingsButton;
        NText _title, _line, _loserLine;
        NButton _addImages, _addFolder, _fit, _undo;
        NSegmented _viewSwitch;
        NButton _left, _right, _send;
        NText _pickHint;
        NButton _both, _later, _cull, _standings;
        SidePanel _settingsPanel, _helpPanel, _openPanel;
        Control _panelOpener;
        bool _syncing;
        Bitmap _markImage;

        // Settings panel controls
        readonly List<NChoice> _choices = new List<NChoice>();
        NText _folderLabel, _folderHint;
        NField _folder;
        NButton _browse;
        NCheck _subfolders, _shuffle, _keepZoom, _blind, _genInfo;
        NSegmented _themeSwitch;
        NSlider _pageSlider;
        NText _pageHint;

        // The page size, as the RulZ Design Guide asks: 75% to 110% in 5% steps, 90% until the user chooses another.
        // Kept in settings.ini as pageSize (a percentage) only when it isn't 90.
        internal const int PageMin = 75, PageMax = 110, PageStep = 5, PageDefault = 90;

        internal static int CleanPageSize(int percent)
        {
            int p = (int)Math.Round(percent / (double)PageStep) * PageStep;
            return Math.Max(PageMin, Math.Min(PageMax, p));
        }

        int PagePercent { get { return (int)Math.Round(NM.Page * 100); } }

        public NewLayout(MainForm form) : base(form) { }

        public override string WelcomeText
        {
            get
            {
                return "Drop images or a folder here, or use Add images above.\n\n"
                    + "← or A keeps the left image, → or D keeps the right one.\nWheel zooms, drag pans, double-click fits.";
            }
        }

        public override string ChampionBanner { get { return "Champion"; } }

        public override bool OwnsKeys
        {
            get
            {
                if (_openPanel == null) return false;
                for (Control c = Form.ActiveControl; c != null; c = c.Parent)
                    if (c == _openPanel) return true;
                return false;
            }
        }

        public override bool HandleEscape()
        {
            if (_openPanel == null) return false;
            ClosePanel();
            return true;
        }

        // A panel covers part of the window: Tab goes round its own controls, so the focus is never out of sight.
        public override bool HandleTab(bool forward)
        {
            if (_openPanel == null) return false;
            _openPanel.SelectNextControl(Form.ActiveControl, forward, true, true, true);
            return true;
        }

        // ---------- Building ----------

        public override void Build()
        {
            NM.Dpi = Form.DeviceDpi / 96f;
            NM.Page = CleanPageSize(Form.AppSettings.GetInt("pageSize", PageDefault)) / 100f;
            _tips.ShowAlways = true;

            BuildRail();
            BuildHeader();
            BuildPickBar();
            _settingsPanel = BuildSettingsPanel();
            _helpPanel = BuildHelpPanel();

            // Docked from the last added: the rail first (full height), then the header and the pick bar.
            Form.Controls.Add(_pickBar);
            Form.Controls.Add(_header);
            Form.Controls.Add(_rail);
            Form.WireDragDrop(_pickBar);
            Form.WireDragDrop(_header);
            Form.WireDragDrop(_rail);
            Form.Resize += OnFormResize;
            _rebuildTimer.Tick += delegate { ApplyPageSize(); };
            _flashTimer.Tick += delegate
            {
                _flashTimer.Stop();
                if (_left != null) _left.Flash = false;
                if (_right != null) _right.Flash = false;
            };
        }

        public override void Teardown()
        {
            Form.Resize -= OnFormResize;
            _flashTimer.Stop();
            _flashTimer.Dispose();
            _rebuildTimer.Dispose();
            foreach (Control c in new Control[] { _settingsPanel, _helpPanel, _pickBar, _header, _rail })
            {
                Form.Controls.Remove(c);
                c.Dispose();
            }
            _tips.Dispose();
            if (_markImage != null) _markImage.Dispose();
        }

        // The rail and the pick bar are docked with a size in device pixels, which the form's scaling at startup scaled a
        // second time (too wide and too high above 100% display scaling). The header sets its own height.
        public override void FormScaled()
        {
            _rail.Width = NM.Px(72);
            _pickBar.Height = NM.Px(58 + 2 * 16);
            _rail.PerformLayout();
            _viewSwitch.PerformLayout(); // its parts were scaled too, which leaves its own size as it was
            _header.PerformLayout();
            _pickBar.PerformLayout();
        }

        void BuildRail()
        {
            _rail = new RailPanel { Dock = DockStyle.Left, Width = NM.Px(72), AllowDrop = true };
            _mark = new LogoBox(null) { TabStop = false, AccessibleName = "RulZ Image Tournament", AccessibleRole = AccessibleRole.Graphic };
            _ring = new NRing { Visible = false };
            _help = RailButton("circle-help", "Help: keys and how the bracket works");
            _help.Click += delegate { TogglePanel(_helpPanel, _help); };
            _themeButton = RailButton("sun", "Switch to the light theme");
            _themeButton.Click += delegate { Form.SetLightMode(!Theme.IsLight); };
            _settingsButton = RailButton("settings", "Settings");
            _settingsButton.Click += delegate { TogglePanel(_settingsPanel, _settingsButton); };
            _rail.Controls.AddRange(new Control[] { _mark, _ring, _help, _themeButton, _settingsButton });
            _rail.Layout += delegate { LayoutRail(); };
        }

        NButton RailButton(string icon, string tip)
        {
            var b = new NButton { Kind = NKind.Ghost, Size96 = 44, Icon = icon, IconOnly = true, Tip = tip };
            _tips.SetToolTip(b, tip);
            return b;
        }

        void LayoutRail()
        {
            int w = _rail.Width - NM.Px(1);
            int markH = NM.Px(34), markW = (int)Math.Round(markH * 311.0 / 282.0);
            _mark.Bounds = new Rectangle((w - markW) / 2, NM.Px(20), markW, markH);
            int ring = NM.Px(56);
            _ring.Bounds = new Rectangle((w - ring) / 2, _mark.Bottom + NM.Px(24), ring, ring);
            int b = NM.Px(44), y = _rail.Height - NM.Px(16);
            foreach (var btn in new[] { _settingsButton, _themeButton, _help })
            {
                y -= b;
                btn.Bounds = new Rectangle((w - b) / 2, y, b, b);
                y -= NM.Px(4);
            }
        }

        void BuildHeader()
        {
            _header = new Surface { Dock = DockStyle.Top, AllowDrop = true };
            _title = new NText { Font = NM.Title(24), Tone = NTone.Text, AccessibleRole = AccessibleRole.StaticText };
            _line = new NText { Font = NM.Text(16) };
            _loserLine = new NText { Font = NM.Text(15) };
            _addImages = HeaderButton("Add images", "image-plus", "Add one or more images (Ctrl+O)");
            _addImages.Click += delegate { Form.AddImagesDialog(); };
            _addFolder = HeaderButton("Add folder", "folder-plus", "Add every image in a folder (Ctrl+Shift+O)");
            _addFolder.Click += delegate { Form.AddFolderDialog(); };
            _viewSwitch = new NSegmented("Side by side|columns-2", "Split|square-split-horizontal", "Flip|arrow-left-right");
            _viewSwitch.SetTip(0, "Side by side: the two images next to each other (V)", _tips);
            _viewSwitch.SetTip(1, "Split: the images overlap with a divider you can drag (V)", _tips);
            _viewSwitch.SetTip(2, "Flip: one image at a time in the same spot. Hold X to see the other one (X)", _tips);
            _viewSwitch.SelectedChanged += delegate
            {
                if (!_syncing) Form.SetMode(_viewSwitch.SelectedIndex == 2 ? ViewMode.Flip : _viewSwitch.SelectedIndex == 1 ? ViewMode.Split : ViewMode.SideBySide);
            };
            _fit = HeaderButton("Fit", "maximize", "Fit both images in view again (F or double-click)");
            _fit.Click += delegate { Form.FitView(); };
            _undo = HeaderButton("Undo", "undo-2", "Undo the last pick (Ctrl+Z). Not available after recycling or deleting.");
            _undo.Click += delegate { Form.Undo(); };
            _header.Controls.AddRange(new Control[] { _title, _line, _loserLine, _addImages, _addFolder, _viewSwitch, _fit, _undo });
            _header.Layout += delegate { LayoutHeader(); };
        }

        NButton HeaderButton(string text, string icon, string tip)
        {
            var b = new NButton { Text = text, Icon = icon, Kind = NKind.Secondary, Size96 = 48, Font = NM.Semi(16), Tip = text };
            _tips.SetToolTip(b, tip);
            return b;
        }

        int SidePad { get { return Form.Width < NM.Dpi * 1456 ? NM.Px(24) : NM.Px(32); } }

        void LayoutHeader()
        {
            int pad = SidePad, top = NM.Px(20), bottom = NM.Px(16), gap = NM.Px(8), groupGap = NM.Px(16);
            var actions = new Control[] { _addImages, _addFolder, _viewSwitch, _fit, _undo };
            // Words when they fit beside a title of at least 320px, icons alone (with their tooltips) when not.
            int gaps = 2 * gap + 2 * groupGap;
            Size[] sizes = ActionSizes(false);
            bool iconOnly = sizes.Sum(s => s.Width) + gaps + NM.Px(320) + 2 * pad > _header.Width;
            if (iconOnly) sizes = ActionSizes(true);
            _addImages.IconOnly = _addFolder.IconOnly = _viewSwitch.IconOnly = _fit.IconOnly = _undo.IconOnly = iconOnly;
            int actionsW = sizes.Sum(s => s.Width) + gaps;
            int textW = Math.Max(NM.Px(160), _header.Width - 2 * pad - actionsW - NM.Px(24));

            int y = top;
            Size ts = _title.GetPreferredSize(new Size(textW, 0));
            _title.Bounds = new Rectangle(pad, y, textW, ts.Height);
            y = _title.Bottom + NM.Px(4);
            Size ls = _line.GetPreferredSize(new Size(textW, 0));
            _line.Bounds = new Rectangle(pad, y, textW, ls.Height);
            y = _line.Bottom + (ls.Height > 0 ? NM.Px(2) : 0);
            Size os = _loserLine.GetPreferredSize(new Size(textW, 0));
            _loserLine.Bounds = new Rectangle(pad, y, textW, os.Height);
            int textBottom = _loserLine.Bottom;

            int x = _header.Width - pad - actionsW;
            int ay = top;
            for (int i = 0; i < actions.Length; i++)
            {
                actions[i].Bounds = new Rectangle(x, ay, sizes[i].Width, sizes[i].Height);
                x += sizes[i].Width + (i == 1 || i == 2 ? groupGap : gap);
            }
            int h = Math.Max(textBottom, ay + NM.Px(48)) + bottom;
            if (_header.Height != h) _header.Height = h;
        }

        // In the order of LayoutHeader's actions.
        Size[] ActionSizes(bool iconOnly)
        {
            return new[] { _addImages.SizeFor(iconOnly), _addFolder.SizeFor(iconOnly), _viewSwitch.SizeFor(iconOnly), _fit.SizeFor(iconOnly), _undo.SizeFor(iconOnly) };
        }

        void BuildPickBar()
        {
            _pickBar = new Surface { Dock = DockStyle.Bottom, Height = NM.Px(58 + 2 * 16), AllowDrop = true, TopBorder = true };
            _left = new NButton { Text = "Keep left", Icon = "chevron-left", Kind = NKind.Outline, FillOnHover = true, Size96 = 58, Font = NM.Semi(18) };
            _left.Click += delegate { Form.OnLeftButton(); };
            _right = new NButton { Text = "Keep right", Icon = "chevron-right", IconAfter = true, Kind = NKind.Outline, FillOnHover = true, Size96 = 58, Font = NM.Semi(18) };
            _right.Click += delegate { Form.OnRightButton(); };
            _send = new NButton { Text = "Send to " + SendTo.ReceiverName, Icon = "send", Kind = NKind.Secondary, Size96 = 48, Font = NM.Semi(16), Visible = false };
            _tips.SetToolTip(_send, "Open the champion in RulZ " + SendTo.ReceiverName + ". The RulZ AI Tools Suite launcher asks you first. The picture is not changed.");
            _send.Click += delegate { Form.OnSendClick(); };
            _pickHint = new NText { Font = NM.Text(14) };
            _both = HeaderButton("Keep both", "check-check", "Both images go to the next round; no file is touched (Up or B). Not in the final.");
            _both.Click += delegate { Form.KeepBoth(); };
            _later = HeaderButton("Decide later", "clock", "Put this pair at the end of the round (Down or L). Not for the round's last match.");
            _later.Click += delegate { Form.DecideLater(); };
            _cull = HeaderButton("Quick cull", "list-x", "See all images at once and take out the ones that are clearly not good enough. Before the first pick only. No file is touched.");
            _cull.Click += delegate { Form.QuickCull(); };
            _standings = HeaderButton("Standings", "list-ordered", "How far every image got; copy the best ones to a folder or save the list");
            _standings.Click += delegate { Form.ShowStandings(); };
            _both.Visible = _later.Visible = _cull.Visible = _standings.Visible = false;
            _pickBar.Controls.AddRange(new Control[] { _left, _both, _later, _cull, _standings, _right, _send, _pickHint });
            _pickBar.Layout += delegate { LayoutPickBar(); };
        }

        void LayoutPickBar()
        {
            int pad = SidePad, h = NM.Px(58), y = (_pickBar.Height - h) / 2;
            int bw = Math.Max(NM.Px(200), Math.Min(NM.Px(340), (_pickBar.Width - 2 * pad) * 3 / 10));
            if (_both.Visible)
            {
                // The icons between them always fit: the Keep buttons give way.
                int icons = _both.SizeFor(true).Width + NM.Px(8) + _later.SizeFor(true).Width + (_cull.Visible ? NM.Px(8) + _cull.SizeFor(true).Width : 0);
                bw = Math.Max(NM.Px(80), Math.Min(bw, (_pickBar.Width - 2 * pad - 2 * NM.Px(16) - icons) / 2));
            }
            _left.Bounds = new Rectangle(pad, y, bw, h);
            _right.Bounds = new Rectangle(_pickBar.Width - pad - bw, y, bw, h);
            int middleX = _left.Visible ? _left.Right + NM.Px(16) : pad;
            int middleW = (_right.Visible ? _right.Left - NM.Px(16) : _pickBar.Width - pad) - middleX;
            if (_both.Visible)
            {
                int gap = NM.Px(8);
                Size b = _both.SizeFor(false), l = _later.SizeFor(false), c = _cull.Visible ? _cull.SizeFor(false) : Size.Empty;
                int more = _cull.Visible ? gap : 0;
                // Quick cull is the first to lose its words.
                _cull.IconOnly = _cull.Visible && b.Width + gap + l.Width + more + c.Width > middleW;
                if (_cull.IconOnly) c = _cull.SizeFor(true);
                bool iconOnly = b.Width + gap + l.Width + more + c.Width > middleW;
                if (iconOnly) { b = _both.SizeFor(true); l = _later.SizeFor(true); }
                _both.IconOnly = _later.IconOnly = iconOnly;
                int x = middleX + (middleW - b.Width - gap - l.Width - more - c.Width) / 2;
                _both.Bounds = new Rectangle(x, (_pickBar.Height - b.Height) / 2, b.Width, b.Height);
                _later.Bounds = new Rectangle(x + b.Width + gap, (_pickBar.Height - l.Height) / 2, l.Width, l.Height);
                if (_cull.Visible) _cull.Bounds = new Rectangle(_later.Right + gap, (_pickBar.Height - c.Height) / 2, c.Width, c.Height);
            }
            // On the champion's screen: Standings, and Send to beside it.
            Size a = _standings.Visible ? _standings.SizeFor(false) : Size.Empty, s = _send.Visible ? _send.SizeFor(false) : Size.Empty;
            int between = _standings.Visible && _send.Visible ? NM.Px(8) : 0;
            _standings.IconOnly = _standings.Visible && a.Width + between + s.Width > middleW;
            if (_standings.IconOnly) a = _standings.SizeFor(true);
            int ax = middleX + Math.Max(0, (middleW - a.Width - between - s.Width) / 2);
            if (_standings.Visible) _standings.Bounds = new Rectangle(ax, (_pickBar.Height - a.Height) / 2, a.Width, a.Height);
            if (_send.Visible)
                _send.Bounds = new Rectangle(ax + a.Width + between, (_pickBar.Height - s.Height) / 2, Math.Min(s.Width, middleW - a.Width - between), s.Height);
            Size hs = _pickHint.GetPreferredSize(new Size(Math.Max(10, middleW), 0));
            int hy = _send.Visible ? _send.Bottom + NM.Px(4) : (_pickBar.Height - hs.Height) / 2;
            _pickHint.Visible = !_send.Visible && !_both.Visible && !_standings.Visible && middleW > NM.Px(120);
            _pickHint.Bounds = new Rectangle(middleX + (middleW - hs.Width) / 2, hy, hs.Width, hs.Height);
        }

        // ---------- Side panels ----------

        SidePanel BuildSettingsPanel()
        {
            var panel = new SidePanel("Settings", _tips);
            panel.CloseClicked += delegate { ClosePanel(); };
            var s = panel.Stack;

            Section(s, "Losing images", "What happens to the image you don't keep.", 0);
            var defs = new[]
            {
                new { Icon = "folder-input", Name = "Move to a Losers folder", Hint = "Undo moves it back.", Danger = false },
                new { Icon = "trash-2", Name = "Send to the Recycle Bin", Hint = "Undo can't bring it back. Images Windows can't recycle are left alone, and the app tells you.", Danger = false },
                new { Icon = "file-x", Name = "Delete permanently", Hint = "Gone for good: not in the Recycle Bin. You confirm it first.", Danger = true },
                new { Icon = "map-pin", Name = "Leave in place", Hint = "Only finds your favorite. The file isn't touched.", Danger = false },
            };
            for (int i = 0; i < defs.Length; i++)
            {
                int index = i;
                var c = s.Add(new NChoice { Text = defs[i].Name, Hint = defs[i].Hint, Icon = defs[i].Icon, Danger = defs[i].Danger }, i == 0 ? 8 : 4);
                c.Picked += delegate { if (!_syncing) Form.RequestLoserAction(index); };
                c.MoveFocus += (sender, dir) =>
                {
                    int next = Math.Max(0, Math.Min(_choices.Count - 1, index + dir));
                    _choices[next].Focus();
                };
                _choices.Add(c);
            }

            _folderLabel = s.Add(new NText { Text = "Losers folder", Font = NM.Semi(18), Tone = NTone.Text }, 24);
            var row = s.Add(new HRow(), 8);
            _folder = new NField();
            _folder.Box.AccessibleName = "Losers folder";
            _folder.Box.HandleCreated += delegate
            {
                NativeMethods.SendMessage(_folder.Box.Handle, NativeMethods.EM_SETCUEBANNER, (IntPtr)1, "Losers");
            };
            _folder.Box.TextChanged += delegate { if (!_syncing) { Form.LosersFolder = _folder.Box.Text; ShowLoserLine(); } };
            _folder.Box.Leave += delegate { Form.SaveOptions(); };
            _browse = new NButton { Text = "Browse", Icon = "folder-open", Kind = NKind.Secondary, Size96 = 48, Font = NM.Semi(16) };
            _tips.SetToolTip(_browse, "Choose the Losers folder");
            _browse.Click += delegate { Form.BrowseLosersFolder(); };
            row.Controls.Add(_folder);
            row.Controls.Add(_browse);
            _folderHint = s.Add(new NText { Font = NM.Text(14) }, 6);

            Section(s, "Adding images", null, 28);
            _subfolders = s.Add(new NCheck { Text = "Include subfolders", Hint = "Also look in the folders inside a folder you add. The Losers folder and hidden folders are skipped." }, 8);
            _subfolders.CheckedChanged += delegate { if (!_syncing) Form.SetSubfolders(_subfolders.Checked); };
            _shuffle = s.Add(new NCheck { Text = "Shuffle", Hint = "Put newly added images in a random order." }, 8);
            _shuffle.CheckedChanged += delegate { if (!_syncing) Form.SetShuffle(_shuffle.Checked); };

            Section(s, "Comparing", null, 28);
            _keepZoom = s.Add(new NCheck { Text = "Keep zoom between matches", Hint = "Keeps the zoom and position from one match to the next, to compare the same detail across similar shots." }, 8);
            _keepZoom.CheckedChanged += delegate { if (!_syncing) Form.SetKeepZoom(_keepZoom.Checked); };

            _blind = s.Add(new NCheck { Text = "Hide names until there is a champion", Hint = "Hides the file names and sizes during a match, so they can't sway you. Images you add are shuffled; turned on before the first pick, it shuffles the ones already here too." }, 8);
            _blind.CheckedChanged += delegate { if (!_syncing) Form.SetBlind(_blind.Checked); };
            _genInfo = s.Add(new NCheck { Text = "Show generation settings", Hint = "Shows the model, LoRAs, seed, prompt and more on each image, from PNG files made with ComfyUI or A1111/Forge. Lines that differ are marked. Key I." }, 8);
            _genInfo.CheckedChanged += delegate { if (!_syncing) Form.SetGenerationSettings(_genInfo.Checked); };

            Section(s, "Look", null, 28);
            s.Add(new NText { Text = "Theme", Font = NM.Text(16), Tone = NTone.Text }, 8);
            _themeSwitch = s.Add(new NSegmented("Dark|moon", "Light|sun"), 6);
            _themeSwitch.SelectedChanged += delegate { if (!_syncing) Form.SetLightMode(_themeSwitch.SelectedIndex == 1); };
            s.Add(new NText { Text = "Page size", Font = NM.Text(16), Tone = NTone.Text }, 16);
            _pageSlider = s.Add(new NSlider { AccessibleName = "Page size" }, 2);
            _pageSlider.SetRange(PageMin, PageMax, PageStep);
            _pageSlider.Committed += delegate { if (!_syncing) SetPageSize(_pageSlider.Value); };
            _pageHint = s.Add(new NText { Text = "Makes the text and controls of this window smaller or larger, from 75% to 110%. It is 90% until you choose another size.", Font = NM.Text(14) }, 2);

            Section(s, "Tournament", null, 28);
            var newTournament = s.Add(new NButton { Text = "New tournament", Icon = "rotate-ccw", Kind = NKind.Danger, Size96 = 48, Font = NM.Semi(16) }, 8);
            newTournament.Click += delegate { ClosePanel(); Form.NewTournament(true); };
            s.Add(new NText { Text = "Clears the current tournament. Images that already lost stay where they were moved.", Font = NM.Text(14) }, 6);

            Section(s, "Preview", null, 28);
            var oldUi = s.Add(new NButton { Text = "Back to the old UI", Kind = NKind.Secondary, Size96 = 48, Font = NM.Semi(16) }, 8);
            oldUi.Click += delegate { Form.BeginInvoke(new Action(() => Form.SwitchUi(false))); };
            s.Add(new NText { Text = "This look is a preview. The old one works as before, and Try the new UI at the right end of its toolbar brings you back here.", Font = NM.Text(14) }, 6);

            panel.Visible = false;
            Form.Controls.Add(panel);
            return panel;
        }

        static void Section(VStack s, string title, string hint, int gap)
        {
            s.Add(new NText { Text = title, Font = NM.Semi(18), Tone = NTone.Text, AccessibleRole = AccessibleRole.StaticText }, gap);
            if (hint != null) s.Add(new NText { Text = hint, Font = NM.Text(15) }, 2);
        }

        SidePanel BuildHelpPanel()
        {
            var panel = new SidePanel("Help", _tips) { KeysScroll = true };
            panel.CloseClicked += delegate { ClosePanel(); };
            var s = panel.Stack;
            Section(s, "Keys and mouse", null, 0);
            var rows = new[]
            {
                new[] { "Keep the left image", "← or A or 1" },
                new[] { "Keep the right image", "→ or D or 2" },
                new[] { "Keep both for the next round", "↑ or B" },
                new[] { "Decide this pair later in the round", "↓ or L" },
                new[] { "Undo the last pick", "Ctrl+Z or Backspace" },
                new[] { "Zoom both images", "Wheel, + and −" },
                new[] { "Pan both images", "Drag" },
                new[] { "Fit them in view again", "Double-click, F, 0 or Home" },
                new[] { "Side by side or split", "V or S" },
                new[] { "Move the split line", "Drag the red divider" },
                new[] { "Flip view", "X, then hold X for the other image" },
                new[] { "Show generation settings", "I" },
                new[] { "An image's menu", "Right-click, Menu key or Shift+F10" },
                new[] { "Add images", "Ctrl+O, or drop them on the window" },
                new[] { "Add a folder", "Ctrl+Shift+O" },
                new[] { "Close this panel", "Esc" },
            };
            bool first = true;
            foreach (var r in rows)
            {
                s.Add(new KeyRow { Text = r[0], Keys = r[1] }, first ? 8 : 0);
                first = false;
            }
            s.Add(new NText { Text = "A pick needs a fresh key press or click: holding a key doesn't decide one match after another, and the second click of a double-click is ignored.", Font = NM.Text(14) }, 8);

            Section(s, "How the bracket works", null, 28);
            foreach (var para in new[]
            {
                "Images are paired in order: 1 v 2, 3 v 4, 5 v 6. When every match of a round is decided, the winners meet in the same order in the next round, until one champion is left.",
                "With an odd number of images, the last one goes through without a match (a bye). In the next round it goes first, so the same image doesn't get a free pass every round.",
                "Decide later puts the pair at the end of the round. Keep both sends the two images to the next round; it isn't offered in the final. Neither touches a file or counts as a decided match, and Undo takes both back.",
                "Quick cull shows all images at once before the first pick. The ones you mark leave the tournament. Their files stay where they are, and Undo brings them all back.",
                "Images you add during a tournament join the end of the current round. Images you add after the champion is decided challenge the champion.",
                "Undo works after Move to a Losers folder and Leave in place: the image comes back into its match. After recycling or deleting it isn't available.",
                "Your progress is saved a moment after every pick. If you close the app during a tournament, it offers to resume it next time.",
            })
                s.Add(new NText { Text = para, Font = NM.Text(16), Tone = NTone.Body }, 10);

            panel.Visible = false;
            Form.Controls.Add(panel);
            return panel;
        }

        void TogglePanel(SidePanel panel, Control opener)
        {
            if (_openPanel == panel) { ClosePanel(); return; }
            if (_openPanel != null) _openPanel.Visible = false;
            _openPanel = panel;
            _panelOpener = opener;
            PlacePanel();
            panel.Visible = true;
            panel.BringToFront();
            panel.FocusFirst();
        }

        void ClosePanel()
        {
            if (_openPanel == null) return;
            var panel = _openPanel;
            _openPanel = null; // before hiding it: the slider in it can lose the focus then, and commits a page size
            panel.Visible = false;
            if (_panelOpener != null && _panelOpener.CanFocus) _panelOpener.Focus();
            else Form.FocusView();
            _panelOpener = null;
        }

        void PlacePanel()
        {
            if (_openPanel == null) return;
            int left = _rail.Right;
            int w = Math.Min(NM.Px(460), Math.Max(NM.Px(320), (Form.ClientSize.Width - left) * 9 / 10));
            _openPanel.Bounds = new Rectangle(Form.ClientSize.Width - w, 0, w, Form.ClientSize.Height);
        }

        // The header and the pick bar are docked: they have been laid out by now.
        void OnFormResize(object sender, EventArgs e) { PlacePanel(); }

        void SetPageSize(int percent)
        {
            percent = CleanPageSize(percent);
            if (percent == CleanPageSize(Form.AppSettings.GetInt("pageSize", PageDefault))) return;
            if (percent == PageDefault) Form.AppSettings.Remove("pageSize");
            else Form.AppSettings.Set("pageSize", percent);
            Form.SaveSettings();
            _rebuildTimer.Stop();
            _rebuildTimer.Start();
        }

        // Every size changes: builds the layout again at the new size, then brings the panel back with the slider in view
        // (and focused again, if it was). Not while a mouse button is down: the slider also commits when another button is
        // clicked, and a rebuild between its press and release would swallow that click.
        void ApplyPageSize()
        {
            if (Control.MouseButtons != MouseButtons.None) return; // the timer tries again
            _rebuildTimer.Stop();
            bool settingsOpen = _openPanel == _settingsPanel;
            bool sliderFocused = _pageSlider.Focused;
            Form.RebuildLayout();
            var layout = Form.CurrentLayout as NewLayout;
            if (!settingsOpen || layout == null) return;
            layout.TogglePanel(layout._settingsPanel, layout._settingsButton);
            layout._settingsPanel.Body.ScrollControlIntoView(layout._pageHint);
            if (sliderFocused) layout._pageSlider.Focus();
        }

        // ---------- Showing state ----------

        public override void ApplyTheme()
        {
            var p = Theme.Current;
            _rail.BackColor = p.Rail;
            _header.BackColor = _pickBar.BackColor = p.Back;
            foreach (var panel in new[] { _settingsPanel, _helpPanel }) panel.Recolor();
            _folder.Recolor();
            if (_markImage != null) _markImage.Dispose();
            _markImage = Theme.LoadMark(p);
            _mark.Image = _markImage;
            _mark.BackColor = p.Rail;
            _themeButton.Icon = Theme.IsLight ? "moon" : "sun";
            _themeButton.Tip = Theme.IsLight ? "Switch to the dark theme" : "Switch to the light theme";
            _tips.SetToolTip(_themeButton, _themeButton.Tip);
            foreach (var panel in new[] { _settingsPanel, _helpPanel })
                if (panel.IsHandleCreated) NM.ThemeScrollBars(panel.Body);
            ShowLoserLine(); // its color; MainForm.ApplyTheme shows the status next and repaints everything
        }

        public override void ShowOptions()
        {
            _syncing = true;
            try
            {
                for (int i = 0; i < _choices.Count; i++) _choices[i].Selected = i == Form.LoserActionIndex;
                if (_folder.Box.Text != Form.LosersFolder) _folder.Box.Text = Form.LosersFolder;
                bool move = Form.LoserActionIndex == MainForm.MoveAction;
                _folder.Enabled = _browse.Enabled = move;
                _folderLabel.Fade = !move;
                _folderLabel.Invalidate();
                _folderHint.Text = move
                    ? "Leave it empty for a \"Losers\" folder beside each image. A name such as Rejects is made beside each image, "
                        + "\\Rejects at the root of each image's drive, and a full path such as D:\\Rejects collects every loser in one folder. "
                        + "A file of the same name already there is never overwritten."
                    : "Only used with Move to a Losers folder.";
                _subfolders.Checked = Form.Subfolders;
                _shuffle.Checked = Form.Shuffle;
                _keepZoom.Checked = Form.KeepZoom;
                _blind.Checked = Form.Blind;
                _genInfo.Checked = Form.GenerationSettings;
                _viewSwitch.SelectedIndex = Form.Mode == ViewMode.Flip ? 2 : Form.Mode == ViewMode.Split ? 1 : 0;
                _themeSwitch.SelectedIndex = Theme.IsLight ? 1 : 0;
                _pageSlider.Value = PagePercent;
            }
            finally { _syncing = false; }
            ShowLoserLine();
            _settingsPanel.PerformLayout();
        }

        // Says plainly, under the title, what happens to the image you don't keep.
        void ShowLoserLine()
        {
            string folder = MainForm.ExpandLosersSetting(Form.LosersFolder); // what LosersFolderFor goes by
            string text;
            bool danger = false;
            switch (Form.LoserActionIndex)
            {
                case MainForm.RecycleAction:
                    text = "The image you don't keep goes to the Recycle Bin.";
                    break;
                case MainForm.DeleteAction:
                    text = "The image you don't keep is deleted permanently. It doesn't go to the Recycle Bin.";
                    danger = true;
                    break;
                case MainForm.KeepAction:
                    text = "The image you don't keep stays where it is; it only leaves the tournament.";
                    break;
                default:
                    if (folder.Length == 0) text = "The image you don't keep moves to a \"Losers\" folder beside it.";
                    else if (folder.StartsWith("\\\\") || folder.StartsWith("//") || (folder.Length > 1 && folder[1] == ':')) text = "The image you don't keep moves to " + folder + ".";
                    else if (folder[0] == '\\' || folder[0] == '/') text = "The image you don't keep moves to " + folder + " on its own drive.";
                    else text = "The image you don't keep moves to a \"" + folder + "\" folder beside it.";
                    break;
            }
            Color? color = danger ? Theme.Current.DangerText : (Color?)null;
            if (_loserLine.Text == text && _loserLine.Color == color) return;
            _loserLine.Text = text;
            _loserLine.Color = color;
            _loserLine.Invalidate();
            _header.PerformLayout();
        }

        public override void ShowStatus(StatusInfo s)
        {
            string bye = s.Bye != null ? Path.GetFileName(s.Bye) : null;
            if (s.HasMatch)
            {
                _title.Text = string.Format(CultureInfo.CurrentCulture, "Round {0} · Match {1} of {2}", s.Round, s.MatchInRound, s.MatchesInRound);
                _line.Text = string.Format(CultureInfo.CurrentCulture, "{0} images left · {1} of {2} {4} decided{3}",
                    s.Remaining, s.MatchesPlayed, s.TotalMatches, bye != null ? " · Bye this round: " + bye : "", Matches(s.TotalMatches));
                _left.Text = "Keep left";
                _right.Text = "Keep right";
                _left.Icon = "chevron-left";
                _right.Icon = "chevron-right";
                _left.Kind = _right.Kind = NKind.Outline;
                _right.IconAfter = true;
                _pickHint.Text = "";
                _ring.SetProgress(s.MatchesPlayed, s.TotalMatches, false);
            }
            else if (s.Champion != null)
            {
                _title.Text = "Champion: " + Path.GetFileName(s.Champion);
                _line.Text = s.SendNote ?? (s.MatchesPlayed > 0
                    ? string.Format(CultureInfo.CurrentCulture, "Decided in {0} {1}. Add more images to challenge it.", s.MatchesPlayed, Matches(s.MatchesPlayed))
                    : "Add more images to challenge it.");
                _left.Text = "Show in Explorer";
                _left.Icon = "folder-open";
                _left.Kind = NKind.Primary;
                _right.Text = "New tournament";
                _right.Icon = "rotate-ccw";
                _right.IconAfter = false;
                _right.Kind = NKind.Secondary;
                _pickHint.Text = "";
                _ring.SetProgress(s.MatchesPlayed, s.MatchesPlayed, true);
            }
            else
            {
                _title.Text = "Find your favorite image";
                _line.Text = "Add images or a folder. You keep one image of each pair until one champion is left.";
                _pickHint.Text = "Drop images or folders anywhere in this window.";
            }
            bool empty = s.IsEmpty;
            _left.Visible = _right.Visible = !empty;
            _left.Enabled = _right.Enabled = !empty;
            _both.Visible = _later.Visible = s.HasMatch;
            _standings.Visible = s.CanShowStandings;
            _both.Enabled = s.CanKeepBoth;
            _later.Enabled = s.CanDecideLater;
            _addImages.Kind = empty ? NKind.Primary : NKind.Secondary;
            _undo.Enabled = s.CanUndo;
            _fit.Enabled = !empty;
            _ring.Visible = !empty;
            int percent = _ring.Percent;
            _ring.AccessibleName = s.HasMatch
                ? string.Format(CultureInfo.CurrentCulture, "Tournament progress: {0} of {1} {2} decided", s.MatchesPlayed, s.TotalMatches, Matches(s.TotalMatches))
                : "Tournament decided";
            _ring.AccessibleDescription = percent + "%";
            _tips.SetToolTip(_ring, _ring.AccessibleName);
            _header.PerformLayout();
            _pickBar.PerformLayout();
            _title.Invalidate();
        }

        public override void ShowSendButton(bool visible)
        {
            if (_send.Visible == visible) return;
            _send.Visible = visible;
            _pickBar.PerformLayout();
        }

        public override void ShowCullButton(bool offered, bool enabled)
        {
            _cull.Enabled = enabled;
            if (_cull.Visible == offered) return;
            _cull.Visible = offered;
            _pickBar.PerformLayout();
        }

        public override DialogResult Ask(Notice notice, IWin32Window owner)
        {
            return NewDialog.Show(owner, notice);
        }

        public override void PickKeyPressed(bool left)
        {
            var b = left ? _left : _right;
            if (!b.Visible) return;
            b.Flash = true;
            _flashTimer.Stop();
            _flashTimer.Start();
        }

        // ---------- Containers ----------

        // A plain area on the page colour, optionally with a hairline at its top.
        sealed class Surface : Panel
        {
            public bool TopBorder;

            public Surface()
            {
                SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw | ControlStyles.UserPaint, true);
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                e.Graphics.Clear(BackColor);
                if (TopBorder)
                    using (var pen = new Pen(Theme.Current.Border, Math.Max(1f, NM.Dpi))) e.Graphics.DrawLine(pen, 0, 0, Width, 0);
            }
        }

        // The rail: the darkest surface, with a hairline at its right edge.
        sealed class RailPanel : Panel
        {
            public RailPanel()
            {
                SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw | ControlStyles.UserPaint, true);
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                e.Graphics.Clear(BackColor);
                int x = Width - Math.Max(1, (int)NM.Dpi);
                using (var b = new SolidBrush(Theme.Current.Border)) e.Graphics.FillRectangle(b, x, 0, Width - x, Height);
            }
        }

        // A row of the Help panel's key table: what it does at the left, the keys at the right.
        sealed class KeyRow : Control
        {
            public string Keys;

            public KeyRow()
            {
                SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
                SetStyle(ControlStyles.Selectable, false);
                AccessibleRole = AccessibleRole.StaticText;
            }

            const TextFormatFlags Wrap = TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl;

            public override Size GetPreferredSize(Size proposedSize)
            {
                int w = proposedSize.Width > 0 ? proposedSize.Width : NM.Px(400);
                int half = w / 2 - NM.Px(8);
                int h = Math.Max(TextRenderer.MeasureText(Text, NM.Text(16), new Size(half, int.MaxValue), Wrap).Height,
                    TextRenderer.MeasureText(Keys, NM.Semi(14), new Size(half, int.MaxValue), Wrap).Height);
                return new Size(w, h + NM.Px(12));
            }

            protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); AccessibleName = Text + ": " + Keys; }

            protected override void OnPaint(PaintEventArgs e)
            {
                var p = Theme.Current;
                var g = e.Graphics;
                g.Clear(NM.Under(this));
                int half = Width / 2 - NM.Px(8);
                TextRenderer.DrawText(g, Text, NM.Text(16), new Rectangle(0, NM.Px(6), half, Height), p.Text, Wrap);
                TextRenderer.DrawText(g, Keys, NM.Semi(14), new Rectangle(Width - half, NM.Px(7), half, Height), p.Dim, Wrap | TextFormatFlags.Right);
                using (var pen = new Pen(p.Border, Math.Max(1f, NM.Dpi))) g.DrawLine(pen, 0, Height - 1, Width, Height - 1);
            }
        }

        // A panel over the right of the window (Settings, Help): its title, a close button, and a body that scrolls.
        sealed class SidePanel : Panel
        {
            readonly NText _titleText;
            readonly NButton _close;
            public readonly Panel Body;
            public readonly VStack Stack;
            public event EventHandler CloseClicked;
            public bool KeysScroll; // the body has nothing to tab to: the arrow and page keys scroll it

            public SidePanel(string title, ToolTip tips)
            {
                SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw | ControlStyles.UserPaint, true);
                AccessibleRole = AccessibleRole.Pane;
                AccessibleName = title;
                _titleText = new NText { Text = title, Font = NM.Title(24), Tone = NTone.Text };
                _close = new NButton { Kind = NKind.Ghost, Size96 = 40, Icon = "x", IconOnly = true, Tip = "Close " + title.ToLowerInvariant() + " (Esc)" };
                tips.SetToolTip(_close, _close.Tip);
                _close.Click += delegate { var h = CloseClicked; if (h != null) h(this, EventArgs.Empty); };
                Body = new Panel { AutoScroll = true };
                Stack = new VStack();
                Body.Controls.Add(Stack);
                Body.HandleCreated += delegate { NM.ThemeScrollBars(Body); };
                Controls.Add(_titleText);
                Controls.Add(_close);
                Controls.Add(Body);
                Recolor();
            }

            public void Recolor()
            {
                var p = Theme.Current;
                BackColor = Body.BackColor = Stack.BackColor = p.Panel;
                Invalidate(true);
            }

            public void FocusFirst() { _close.Focus(); }

            protected override bool ProcessDialogKey(Keys keyData)
            {
                if (KeysScroll && Body.VerticalScroll.Visible)
                {
                    int at = -Body.AutoScrollPosition.Y, line = NM.Px(48), page = Math.Max(line, Body.ClientSize.Height - line);
                    int to;
                    switch (keyData)
                    {
                        case Keys.Up: to = at - line; break;
                        case Keys.Down: to = at + line; break;
                        case Keys.PageUp: to = at - page; break;
                        case Keys.PageDown: to = at + page; break;
                        case Keys.Home: to = 0; break;
                        case Keys.End: to = Stack.Height; break;
                        default: return base.ProcessDialogKey(keyData);
                    }
                    Body.AutoScrollPosition = new Point(0, Math.Max(0, to));
                    return true;
                }
                return base.ProcessDialogKey(keyData);
            }

            protected override void OnLayout(LayoutEventArgs levent)
            {
                int pad = NM.Px(24), top = NM.Px(20);
                int titleW = Width - 2 * pad - NM.Px(48);
                Size ts = _titleText.GetPreferredSize(new Size(titleW, 0));
                _titleText.Bounds = new Rectangle(pad, top, titleW, ts.Height);
                _close.Bounds = new Rectangle(Width - NM.Px(12) - NM.Px(40), NM.Px(14), NM.Px(40), NM.Px(40));
                int bodyTop = Math.Max(_titleText.Bottom, _close.Bottom) + NM.Px(16);
                Body.Bounds = new Rectangle(NM.Px(1), bodyTop, Width - NM.Px(1), Math.Max(10, Height - bodyTop));
                // The stack at the body's width (less a scroll bar when it needs one), with room at the bottom.
                int w = Body.ClientSize.Width - 2 * pad + NM.Px(1);
                int h = Stack.ContentHeight(w) + NM.Px(32);
                if (h > Body.ClientSize.Height) { w = Body.Width - SystemInformation.VerticalScrollBarWidth - 2 * pad; h = Stack.ContentHeight(w) + NM.Px(32); }
                Stack.Bounds = new Rectangle(pad - NM.Px(1) + Body.AutoScrollPosition.X, Body.AutoScrollPosition.Y, Math.Max(10, w), h);
                Stack.PerformLayout();
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                e.Graphics.Clear(BackColor);
                using (var b = new SolidBrush(Theme.Current.Border)) e.Graphics.FillRectangle(b, 0, 0, Math.Max(1, (int)NM.Dpi), Height);
            }
        }
    }
}
