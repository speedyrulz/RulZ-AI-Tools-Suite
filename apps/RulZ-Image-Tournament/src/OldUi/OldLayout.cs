using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // The old UI: the toolbar across the top and the Keep buttons with the status line at the bottom, in the
    // compact look. It stays the default until the new UI (NewUi) takes over, and goes when that is no longer
    // needed: this file, ChooseLook.cs's old drawing and Palette.Dark/Light are all it uses.
    sealed class OldLayout : UiLayout
    {
        const string AppName = "RulZ Image Tournament";

        // The Loser list from top to bottom. "Delete permanently" is last: every step of the Down key chooses, so its
        // question would stand between the keyboard and the choices under it.
        static readonly int[] LoserOrder = { MainForm.MoveAction, MainForm.RecycleAction, MainForm.KeepAction, MainForm.DeleteAction };

        readonly ToolTip _tips = new ToolTip();
        readonly Font _bigFont = Theme.Font(13f, FontStyle.Bold), _statusFont = Theme.Font(10.5f);
        FlowLayoutPanel _bar;
        TableLayoutPanel _bottom;
        LogoBox _logoBox;
        Button _btnLeft, _btnRight, _btnUndo, _btnBrowse, _btnSend, _btnMore;
        Label _lblStatus;
        ComboBox _cmbAction;
        TextBox _txtLosers;
        CheckBox _chkSubfolders, _chkShuffle, _chkKeepZoom, _chkLight, _tglSide, _tglSplit;
        bool _syncing, _match, _canLater, _canBoth, _canStandings, _canCull;
        ThemedMenu _moreMenu;

        // Themed controls by role, re-colored by ApplyTheme.
        readonly List<RoundButton> _buttons = new List<RoundButton>();
        readonly List<RoundToggle> _toggles = new List<RoundToggle>();
        readonly List<ThemedCheck> _checks = new List<ThemedCheck>();
        readonly List<Label> _labels = new List<Label>();
        readonly List<Label> _separators = new List<Label>();

        public OldLayout(MainForm form) : base(form) { }

        public override bool NeedsDpiScaling { get { return true; } }

        public override string WelcomeText
        {
            get
            {
                return "Drop images or a folder here\nor use Add Images / Add Folder above\n\n"
                    + "← / A  keep left        → / D  keep right\nWheel  zoom      Drag  pan      Double-click  fit\nV  switch view      Ctrl+Z  undo";
            }
        }

        public override string ChampionBanner { get { return "★   CHAMPION   ★"; } }

        public override void Build()
        {
            var bar = _bar = new FlowLayoutPanel
            {
                Dock = DockStyle.Top,
                AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink,
                WrapContents = true,
                Padding = new Padding(6, 5, 6, 5),
                AllowDrop = true,
            };

            var btnImages = MakeButton("Add Images…", "Pick one or more images (Ctrl+O)");
            btnImages.Click += delegate { Form.AddImagesDialog(); };
            var btnFolder = MakeButton("Add Folder…", "Pick a folder of images (Ctrl+Shift+O)");
            btnFolder.Click += delegate { Form.AddFolderDialog(); };
            _chkSubfolders = MakeCheck("Subfolders", "Also include images in subfolders when adding a folder");
            _chkShuffle = MakeCheck("Shuffle", "Randomize the order of newly added images");

            _cmbAction = new ComboBox
            {
                DropDownStyle = ComboBoxStyle.DropDownList,
                FlatStyle = FlatStyle.Flat,
                Width = 160,
                Anchor = AnchorStyles.Left,
                Margin = new Padding(3, 3, 3, 3),
            };
            _cmbAction.Items.AddRange(LoserOrder.Select(i => MainForm.LoserActionNames[i]).ToArray());
            _cmbAction.SelectedIndexChanged += delegate { if (!_syncing) Form.RequestLoserAction(LoserOrder[_cmbAction.SelectedIndex]); };
            // Like the checkboxes: once a choice is made, the wheel should zoom again, not change the action.
            _cmbAction.DropDownClosed += delegate { Form.BeginInvoke(new Action(Form.FocusView)); };
            _tips.SetToolTip(_cmbAction, "What happens to the image you didn't pick");

            _txtLosers = new TextBox
            {
                Width = 140,
                BorderStyle = BorderStyle.FixedSingle,
                Anchor = AnchorStyles.Left,
                AccessibleName = "Losers folder",
            };
            _txtLosers.HandleCreated += delegate
            {
                NativeMethods.SendMessage(_txtLosers.Handle, NativeMethods.EM_SETCUEBANNER, (IntPtr)1, "A \"Losers\" folder next to each image");
            };
            _txtLosers.TextChanged += delegate { if (!_syncing) Form.LosersFolder = _txtLosers.Text; };
            _txtLosers.Leave += delegate { Form.SaveOptions(); };
            _tips.SetToolTip(_txtLosers, "Where losing images are moved. Leave empty to use a \"Losers\" folder beside each image.\nA relative name is created beside each image.");
            _btnBrowse = MakeButton("Browse…", "Choose the Losers folder");
            _btnBrowse.Click += delegate { Form.BrowseLosersFolder(); };

            _tglSide = MakeToggle("Side by Side", "Show the two images next to each other (V)");
            _tglSplit = MakeToggle("Split", "Overlap the images with a movable divider (V)");
            _tglSide.CheckedChanged += delegate
            {
                if (_syncing) return;
                if (_tglSide.Checked) Form.SetMode(ViewMode.SideBySide); else Form.SetMode(Form.Mode); // one stays on: this shows it again
            };
            _tglSplit.CheckedChanged += delegate
            {
                if (_syncing) return;
                if (_tglSplit.Checked) Form.SetMode(ViewMode.Split); else Form.SetMode(Form.Mode);
            };

            var btnFit = MakeButton("Fit", "Reset zoom and pan (F or double-click)");
            btnFit.Click += delegate { Form.FitView(); };
            _chkKeepZoom = MakeCheck("Keep zoom", "Keep the zoom and position when moving to the next match");
            _chkSubfolders.CheckedChanged += delegate { if (!_syncing) Form.SetSubfolders(_chkSubfolders.Checked); };
            _chkShuffle.CheckedChanged += delegate { if (!_syncing) Form.SetShuffle(_chkShuffle.Checked); };
            _chkKeepZoom.CheckedChanged += delegate { if (!_syncing) Form.SetKeepZoom(_chkKeepZoom.Checked); };
            _btnUndo = MakeButton("Undo", "Undo the last pick (Ctrl+Z). Not available after deleting or recycling.");
            _btnUndo.Click += delegate { Form.Undo(); };
            var btnNew = MakeButton("New Tournament", "Clear the current tournament");
            btnNew.Click += delegate { Form.NewTournament(true); };
            _chkLight = MakeCheck("Light mode", "Switch between the dark and light look");
            _chkLight.CheckedChanged += delegate { if (!_syncing) Form.SetLightMode(_chkLight.Checked); };
            var btnNewUi = MakeButton("Try the new UI", "Switch to the new look of RulZ Image Tournament (a preview). "
                + "Your tournament and options stay as they are, and you can come back from its settings.");
            btnNewUi.Click += delegate { Form.BeginInvoke(new Action(() => Form.SwitchUi(true))); };

            Bitmap logo = Form.Logo;
            if (logo != null)
                bar.Controls.Add(_logoBox = new LogoBox(logo)
                {
                    Size = new Size(20 * logo.Width / logo.Height, 20),
                    Anchor = AnchorStyles.Left,
                    Margin = new Padding(2, 3, 8, 3),
                    TabStop = false,
                    AccessibleName = AppName,
                    AccessibleRole = AccessibleRole.Graphic,
                });
            _btnMore = MakeButton("More ▾", "Decide later, keep both, quick cull, standings, flip view, hidden names and generation settings");
            _btnMore.Click += delegate { ShowMore(); };
            bar.Controls.AddRange(new Control[]
            {
                btnImages, btnFolder, _chkSubfolders, _chkShuffle, MakeSeparator(),
                MakeLabel("Loser:"), _cmbAction, _txtLosers, _btnBrowse, MakeSeparator(),
                _tglSide, _tglSplit, btnFit, _chkKeepZoom, MakeSeparator(),
                _btnUndo, btnNew, _btnMore, MakeSeparator(), _chkLight, btnNewUi,
            });

            var bottom = _bottom = new TableLayoutPanel
            {
                Dock = DockStyle.Bottom,
                Height = 74,
                ColumnCount = 4,
                RowCount = 1,
                Padding = new Padding(6),
                AllowDrop = true,
            };
            bottom.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 30));
            bottom.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize)); // Send to: no width while the button is hidden
            bottom.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 40));
            bottom.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 30));
            bottom.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

            _btnLeft = MakeBigButton();
            _btnLeft.Click += delegate { Form.OnLeftButton(); };
            _btnRight = MakeBigButton();
            _btnRight.Click += delegate { Form.OnRightButton(); };
            _lblStatus = new Label
            {
                Dock = DockStyle.Fill,
                TextAlign = ContentAlignment.MiddleCenter,
                Font = _statusFont,
                UseMnemonic = false,
            };
            // Beside Show in Explorer, for the champion only (MainForm.UpdateSendButton). A secondary button: the big ones stay the main actions.
            _btnSend = MakeButton("Send to " + SendTo.ReceiverName,
                "Open the champion in RulZ " + SendTo.ReceiverName + ". The RulZ AI Tools Suite launcher asks you first. The picture is not changed.");
            _btnSend.Anchor = AnchorStyles.None;
            _btnSend.Margin = new Padding(6, 6, 6, 6);
            _btnSend.Visible = false;
            _btnSend.Click += delegate { Form.OnSendClick(); };
            bottom.Controls.Add(_btnLeft, 0, 0);
            bottom.Controls.Add(_btnSend, 1, 0);
            bottom.Controls.Add(_lblStatus, 2, 0);
            bottom.Controls.Add(_btnRight, 3, 0);

            // Docked from the last added: the bar first (full width at the top), then the bottom row.
            Form.Controls.Add(bottom);
            Form.Controls.Add(bar);
            Form.WireDragDrop(bottom);
            Form.WireDragDrop(bar);
        }

        // What the toolbar has no room for.
        void ShowMore()
        {
            if (_moreMenu != null) _moreMenu.Dispose();
            _moreMenu = new ThemedMenu(false);
            _moreMenu.AddOption("Flip view (hold X for the other image)", "X", Form.Mode == ViewMode.Flip,
                delegate { if (Form.Mode == ViewMode.Flip) Form.LeaveFlip(); else Form.SetMode(ViewMode.Flip); });
            _moreMenu.AddOption("Hide names until there is a champion", null, Form.Blind, delegate { Form.SetBlind(!Form.Blind); });
            _moreMenu.AddOption("Show generation settings", "I", Form.GenerationSettings, delegate { Form.SetGenerationSettings(!Form.GenerationSettings); });
            _moreMenu.AddLine();
            _moreMenu.Add("Decide later in this round", "Down or L", delegate { Form.DecideLater(); }).Enabled = _canLater;
            _moreMenu.Add("Keep both for the next round", "Up or B", delegate { Form.KeepBoth(); }).Enabled = _canBoth;
            _moreMenu.AddLine();
            _moreMenu.Add("Quick cull…", null, delegate { Form.QuickCull(); }).Enabled = _canCull; // before the first pick
            _moreMenu.Add("Standings…", null, delegate { Form.ShowStandings(); }).Enabled = _canStandings; // once there is a champion
            _moreMenu.Closed += delegate { Form.FocusView(); };
            _moreMenu.Show(_btnMore, new Point(0, _btnMore.Height));
        }

        public override void Teardown()
        {
            if (_moreMenu != null) _moreMenu.Dispose();
            Form.Controls.Remove(_bar);
            Form.Controls.Remove(_bottom);
            _bar.Dispose();
            _bottom.Dispose();
            _tips.Dispose();
            _bigFont.Dispose();
            _statusFont.Dispose();
        }

        RoundButton MakeButton(string text, string tip)
        {
            // Sized from the text like the toggles (same 96-DPI units, scaled by the form later): text + 12px
            // each side, 32px high, so buttons and toggles line up in the toolbar.
            Size textSize = TextRenderer.MeasureText(text ?? "", Form.Font);
            float screenScale;
            using (var g = Graphics.FromHwnd(IntPtr.Zero)) screenScale = Math.Max(1f, g.DpiX / 96f);
            var b = new RoundButton
            {
                Text = text,
                AutoSize = false,
                Size = new Size((int)Math.Ceiling(textSize.Width / screenScale) + 24, 32),
                FlatStyle = FlatStyle.Flat,
                Radius = 6,
                Margin = new Padding(1, 3, 1, 3),
                UseVisualStyleBackColor = false,
                Anchor = AnchorStyles.Left,
            };
            _buttons.Add(b);
            _tips.SetToolTip(b, tip);
            return b;
        }

        Button MakeBigButton()
        {
            var b = MakeButton("", null);
            b.AutoSize = false;
            b.MinimumSize = Size.Empty;
            b.Radius = 10;
            b.Dock = DockStyle.Fill;
            b.Font = _bigFont;
            return b;
        }

        RoundToggle MakeToggle(string text, string tip)
        {
            // AutoSize doesn't account for button appearance, so size it from the text. MeasureText works in
            // screen pixels, but sizes set here are in 96-DPI units that the form scales up afterwards, so
            // convert first; otherwise the toggles were scaled twice (too big) above 100% display scaling.
            Size textSize = TextRenderer.MeasureText(text, Form.Font);
            float screenScale;
            using (var g = Graphics.FromHwnd(IntPtr.Zero)) screenScale = Math.Max(1f, g.DpiX / 96f);
            var c = new RoundToggle
            {
                Text = text,
                Appearance = Appearance.Button,
                AutoSize = false,
                Size = new Size((int)Math.Ceiling(textSize.Width / screenScale) + 24, Math.Max(32, (int)Math.Ceiling(textSize.Height / screenScale) + 8)),
                FlatStyle = FlatStyle.Flat,
                Radius = 6,
                Margin = new Padding(1, 3, 1, 3),
                TextAlign = ContentAlignment.MiddleCenter,
                Anchor = AnchorStyles.Left,
            };
            c.Click += delegate { Form.FocusView(); };
            _toggles.Add(c);
            _tips.SetToolTip(c, tip);
            return c;
        }

        ThemedCheck MakeCheck(string text, string tip)
        {
            var c = new ThemedCheck { Text = text, AutoSize = true, Anchor = AnchorStyles.Left, Margin = new Padding(2, 3, 0, 3) };
            // Hand focus back to the images so the mouse wheel and shortcuts keep working.
            c.Click += delegate { Form.FocusView(); };
            _checks.Add(c);
            _tips.SetToolTip(c, tip);
            return c;
        }

        Label MakeLabel(string text)
        {
            var l = new Label { Text = text, AutoSize = true, Anchor = AnchorStyles.Left, Margin = new Padding(2, 3, 0, 3) };
            _labels.Add(l);
            return l;
        }

        Label MakeSeparator()
        {
            var l = new Label { AutoSize = false, Width = 1, Height = 26, Margin = new Padding(3, 4, 3, 4) };
            _separators.Add(l);
            return l;
        }

        public override void ApplyTheme()
        {
            _bar.BackColor = _bottom.BackColor = Theme.Panel;
            _lblStatus.ForeColor = Theme.Text;
            _lblStatus.BackColor = Theme.Panel;

            foreach (var b in _buttons)
            {
                bool big = b == _btnLeft || b == _btnRight;
                b.ForeColor = Theme.Text;
                b.BackColor = Theme.Control;
                b.FlatAppearance.BorderColor = big ? Theme.Accent : Theme.Border;
                b.FlatAppearance.MouseOverBackColor = big ? Theme.AccentFillHover : Theme.Hover;
                b.FlatAppearance.MouseDownBackColor = big ? Theme.AccentPressed : Theme.Border;
                b.HoverBorderColor = big ? Theme.AccentFillHover : Theme.BorderStrong;
                b.HoverForeColor = big ? Theme.OnAccent : Color.Empty;
            }
            foreach (var c in _toggles)
            {
                c.BackColor = Theme.Control;
                c.ForeColor = Theme.Text; // the selected one is drawn in OnAccent
                c.FlatAppearance.BorderColor = Theme.Border;
                c.FlatAppearance.CheckedBackColor = Theme.AccentFill;
                c.FlatAppearance.MouseOverBackColor = Theme.Hover;
                c.FlatAppearance.MouseDownBackColor = Theme.Border;
                c.HoverBorderColor = Theme.BorderStrong;
            }
            foreach (var c in _checks) { c.ForeColor = Theme.Text; c.BackColor = Theme.Panel; }
            foreach (var l in _labels) { l.ForeColor = Theme.Dim; l.BackColor = Theme.Panel; }
            foreach (var l in _separators) l.BackColor = Theme.Border;
            _cmbAction.BackColor = _txtLosers.BackColor = Theme.Control;
            _cmbAction.ForeColor = _txtLosers.ForeColor = Theme.Text;
            if (_logoBox != null) { _logoBox.BackColor = Theme.Panel; _logoBox.Image = Form.Logo; }
            ColorBigButtons();
        }

        public override void ShowOptions()
        {
            _syncing = true;
            try
            {
                _cmbAction.SelectedIndex = Array.IndexOf(LoserOrder, Form.LoserActionIndex);
                if (_txtLosers.Text != Form.LosersFolder) _txtLosers.Text = Form.LosersFolder;
                _chkSubfolders.Checked = Form.Subfolders;
                _chkShuffle.Checked = Form.Shuffle;
                _chkKeepZoom.Checked = Form.KeepZoom;
                _chkLight.Checked = Theme.IsLight;
                _tglSide.Checked = Form.Mode == ViewMode.SideBySide;
                _tglSplit.Checked = Form.Mode == ViewMode.Split;
                bool move = Form.LoserActionIndex == MainForm.MoveAction;
                _txtLosers.Enabled = _btnBrowse.Enabled = move;
            }
            finally { _syncing = false; }
        }

        public override void ShowStatus(StatusInfo s)
        {
            if (s.HasMatch)
            {
                _lblStatus.Text = string.Format("Round {0}   ·   Match {1} of {2}{3}\n{4} images left   ·   {5} of {6} {7} decided",
                    s.Round, s.MatchInRound, s.MatchesInRound,
                    s.Bye != null ? "   ·   bye: " + Path.GetFileName(s.Bye) : "",
                    s.Remaining, s.MatchesPlayed, s.TotalMatches, Matches(s.TotalMatches));
                _btnLeft.Text = "◀   Keep Left";
                _btnRight.Text = "Keep Right   ▶";
            }
            else if (s.Champion != null)
            {
                _lblStatus.Text = "Champion: " + Path.GetFileName(s.Champion)
                    + (s.SendNote != null ? "\n" + s.SendNote
                        : s.MatchesPlayed > 0 ? string.Format("\nDecided in {0} {1}", s.MatchesPlayed, Matches(s.MatchesPlayed)) : "\nAdd more images to challenge it");
                _btnLeft.Text = "Show in Explorer";
                _btnRight.Text = "New Tournament";
            }
            else
            {
                _lblStatus.Text = "Add images to start a tournament";
                _btnLeft.Text = "◀   Keep Left";
                _btnRight.Text = "Keep Right   ▶";
            }

            _btnLeft.Enabled = _btnRight.Enabled = !s.IsEmpty;
            _match = s.HasMatch;
            _canLater = s.CanDecideLater;
            _canBoth = s.CanKeepBoth;
            _canStandings = s.CanShowStandings;
            ColorBigButtons();
            _btnUndo.Enabled = s.CanUndo;
        }

        void ColorBigButtons()
        {
            _btnLeft.BackColor = _btnRight.BackColor = _match ? Theme.AccentFill : Theme.Control;
            _btnLeft.ForeColor = _btnRight.ForeColor = _match ? Theme.OnAccent : Theme.Text;
        }

        public override void ShowSendButton(bool visible)
        {
            if (_btnSend.Visible != visible) _btnSend.Visible = visible;
        }

        public override void ShowCullButton(bool offered, bool enabled) { _canCull = enabled; }

        public override DialogResult Ask(Notice n, IWin32Window owner)
        {
            return MessageBox.Show(owner, n.Text, AppName, n.Buttons, n.Icon, n.Default);
        }
    }
}
