using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // Sizes for the new look. Values are the guide's pixels at 100%; Px turns them into device pixels for this
    // screen's DPI and the chosen page size. Fonts take pixel sizes too (16px text is 12pt).
    static class NM
    {
        public static float Dpi = 1f;   // DeviceDpi / 96
        public static float Page = 0.9f; // the page-size setting: 0.75 to 1.1, 0.9 until one is chosen

        public static float K { get { return Dpi * Page; } }
        public static int Px(float v) { return (int)Math.Round(v * K); }

        static readonly Dictionary<string, Font> Fonts = new Dictionary<string, Font>();

        // kind: "text", "semi" (semibold) or "title" (display semibold). Kept for the life of the app: there are few.
        public static Font Font(string kind, float px)
        {
            string key = kind + ":" + px.ToString("0.##") + ":" + Page.ToString("0.##");
            Font f;
            if (Fonts.TryGetValue(key, out f)) return f;
            float pt = px * 0.75f * Page;
            f = kind == "semi" ? Theme.Semibold(pt) : kind == "title" ? Theme.Display(pt, true) : Theme.Font(pt);
            Fonts[key] = f;
            return f;
        }

        public static Font Text(float px) { return Font("text", px); }
        public static Font Semi(float px) { return Font("semi", px); }
        public static Font Title(float px) { return Font("title", px); }

        public static Color Fade(Color c, Color under, double amount) { return RoundPaint.Blend(c, under, amount); }

        // The colour a control's parent shows, to clear the corners around a rounded surface.
        public static Color Under(Control c)
        {
            for (var p = c.Parent; p != null; p = p.Parent)
                if (p.BackColor.A == 255) return p.BackColor;
            return Theme.Back;
        }

        // The 2px keyboard ring, offset 2px outside a rounded rectangle.
        public static void FocusRing(Graphics g, RectangleF r, float radius, Color color)
        {
            float w = 2f * Dpi, off = 2f * Dpi;
            var ring = RectangleF.Inflate(r, off + w / 2, off + w / 2);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(ring, radius + off + w / 2))
            using (var pen = new Pen(color, w)) g.DrawPath(pen, path);
        }

        [DllImport("uxtheme.dll", CharSet = CharSet.Unicode)]
        static extern int SetWindowTheme(IntPtr hwnd, string appName, string idList);

        // Dark scroll bars on a scrolling panel in the dark theme (Windows 10 1809 and later).
        public static void ThemeScrollBars(Control c)
        {
            if (!c.IsHandleCreated) return;
            try { SetWindowTheme(c.Handle, Theme.IsLight ? "Explorer" : "DarkMode_Explorer", null); }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
        }
    }

    enum NKind { Primary, Secondary, Outline, Ghost, Danger }

    // A button of the new look: 40 / 48 / 58px tall (44 in the rail's foot), radius 10 or 12, a Lucide icon and/or a
    // label. Primary is the one red button of a view; Outline has a red edge and red text, and with FillOnHover fills
    // red on hover (the Keep buttons). Keyboard focus is a 2px ring just inside the edge, white on a red fill.
    sealed class NButton : Button
    {
        bool _hover, _down;
        NKind _kind = NKind.Secondary;
        bool _iconOnly, _flash;

        public int Size96 = 48;
        public string Icon;
        public bool IconAfter;
        public bool FillOnHover;
        public string Tip; // the name of an icon-only button (its tooltip and its name for screen readers)

        public NButton()
        {
            FlatStyle = FlatStyle.Flat;
            UseVisualStyleBackColor = false;
            UseMnemonic = false;
            FlatAppearance.BorderSize = 0;
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.SupportsTransparentBackColor, true);
        }

        public NKind Kind { get { return _kind; } set { if (_kind != value) { _kind = value; Invalidate(); } } }

        public bool IconOnly
        {
            get { return _iconOnly; }
            set { if (_iconOnly != value) { _iconOnly = value; Invalidate(); } }
        }

        // Drawn pressed for a moment: the matching pick key was pressed.
        public bool Flash { get { return _flash; } set { if (_flash != value) { _flash = value; Invalidate(); } } }

        int Radius96 { get { return Size96 <= 44 ? 10 : 12; } }
        int IconPx { get { return NM.Px(Size96 <= 40 ? 16 : 20); } }

        public override Size GetPreferredSize(Size proposedSize) { return SizeFor(_iconOnly); }

        // The size it takes with or without its label, whichever it shows now.
        public Size SizeFor(bool iconOnly)
        {
            int h = NM.Px(Size96);
            if (iconOnly || string.IsNullOrEmpty(Text)) return new Size(h, h);
            int pad = NM.Px(Size96 <= 40 ? 14 : Size96 >= 58 ? 24 : 18);
            Size t = TextRenderer.MeasureText(Text, Font, new Size(int.MaxValue, int.MaxValue), TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine);
            int icon = Icon != null ? IconPx + NM.Px(8) : 0;
            return new Size(t.Width + icon + 2 * pad, h);
        }

        protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); _hover = true; Invalidate(); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); _hover = false; _down = false; Invalidate(); }
        protected override void OnMouseDown(MouseEventArgs e) { base.OnMouseDown(e); if (e.Button == MouseButtons.Left) { _down = true; Invalidate(); } }
        protected override void OnMouseUp(MouseEventArgs e) { base.OnMouseUp(e); _down = false; Invalidate(); }
        protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
        protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }
        protected override void OnEnabledChanged(EventArgs e) { base.OnEnabledChanged(e); Invalidate(); }
        protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); Invalidate(); }

        protected override AccessibleObject CreateAccessibilityInstance() { return new NamedAccessible(this); }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            Color under = NM.Under(this);
            g.Clear(under);

            bool on = Enabled, hot = on && (_hover || _flash), down = on && (_down || _flash);
            Color fill, border, fore;
            switch (_kind)
            {
                case NKind.Primary:
                    fill = down ? p.AccentPressed : hot ? p.AccentFillHover : p.Accent;
                    border = fill;
                    fore = p.OnAccent;
                    if (!on) { fill = border = p.AccentDisabledBg; fore = p.AccentDisabledFg; }
                    break;
                case NKind.Outline:
                    if (FillOnHover && (hot || down))
                    {
                        fill = border = down ? p.AccentPressed : p.Accent;
                        fore = p.OnAccent;
                    }
                    else
                    {
                        fill = hot ? Over(p.AccentSoft, under) : under;
                        border = p.Accent;
                        fore = p.AccentText;
                    }
                    break;
                case NKind.Ghost:
                    fill = down ? p.Border : hot ? p.Hover : under;
                    border = fill;
                    fore = hot ? p.Text : p.Dim;
                    break;
                case NKind.Danger:
                    fill = hot ? p.DangerHover : p.DangerBg;
                    border = p.DangerBorder;
                    fore = p.DangerText;
                    break;
                default:
                    fill = down ? p.Border : hot ? p.Hover : p.Control;
                    border = hot ? p.BorderStrong : p.Border;
                    fore = p.Text;
                    break;
            }
            if (!on && _kind != NKind.Primary)
            {
                fill = NM.Fade(fill, under, 0.45);
                border = NM.Fade(border, under, 0.45);
                fore = NM.Fade(fore, under, 0.45);
            }

            float k = NM.Dpi;
            float radius = NM.Px(Radius96);
            var r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(r, radius))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, path);
                if (border != fill) using (var pen = new Pen(border, Math.Max(1f, k))) g.DrawPath(pen, path);
            }
            if (Focused && ShowFocusCues)
            {
                bool redFill = fill == p.Accent || fill == p.AccentFillHover || fill == p.AccentPressed;
                float w = 2f * k;
                using (var path = RoundPaint.Path(RectangleF.Inflate(r, -w / 2 - (redFill ? 2 * k : 0), -w / 2 - (redFill ? 2 * k : 0)), radius - w / 2))
                using (var pen = new Pen(redFill ? p.OnAccent : p.Accent, w)) g.DrawPath(pen, path);
            }

            int icon = IconPx;
            bool hasText = !_iconOnly && !string.IsNullOrEmpty(Text);
            if (!hasText)
            {
                if (Icon != null) Icons.Draw(g, Icon, new RectangleF((Width - icon) / 2f, (Height - icon) / 2f, icon, icon), fore);
                return;
            }
            var flags = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis;
            Size t = TextRenderer.MeasureText(g, Text, Font, new Size(int.MaxValue, int.MaxValue), flags);
            int gap = Icon != null ? NM.Px(8) : 0;
            int content = Math.Min(Width - NM.Px(16), t.Width + (Icon != null ? icon + gap : 0));
            int x = (Width - content) / 2;
            if (Icon != null && !IconAfter)
            {
                Icons.Draw(g, Icon, new RectangleF(x, (Height - icon) / 2f, icon, icon), fore);
                x += icon + gap;
            }
            int textW = content - (Icon != null ? icon + gap : 0);
            TextRenderer.DrawText(g, Text, Font, new Rectangle(x, 0, Math.Max(0, textW), Height), fore, flags);
            if (Icon != null && IconAfter)
                Icons.Draw(g, Icon, new RectangleF(x + textW + gap, (Height - icon) / 2f, icon, icon), fore);
        }

        static Color Over(Color top, Color under)
        {
            return NM.Fade(Color.FromArgb(255, top), under, top.A / 255.0);
        }

        sealed class NamedAccessible : ButtonBaseAccessibleObject
        {
            readonly NButton _b;
            public NamedAccessible(NButton b) : base(b) { _b = b; }
            public override string Name
            {
                get { return !string.IsNullOrEmpty(_b.AccessibleName) ? _b.AccessibleName : !string.IsNullOrEmpty(_b.Text) ? _b.Text : _b.Tip; }
                set { base.Name = value; }
            }
        }
    }

    // Two or three ways to see the same thing (Side by side / Split; Dark / Light; the page size). A tray on the
    // panel with a border; the picked part is inverted (text colour fill, page colour text). Not red: it changes the
    // view, not the work. Each part is a button, so Tab reaches it and Space or Enter picks it.
    sealed class NSegmented : Panel
    {
        readonly List<Part> _parts = new List<Part>();
        int _selected;
        bool _iconOnly;

        public event EventHandler SelectedChanged;

        public NSegmented(params string[] labelsAndIcons) // "label|icon" or "label"
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw, true);
            for (int i = 0; i < labelsAndIcons.Length; i++)
            {
                var bits = labelsAndIcons[i].Split('|');
                var part = new Part(this, i) { Text = bits[0], Icon = bits.Length > 1 ? bits[1] : null };
                _parts.Add(part);
                Controls.Add(part);
            }
        }

        public int SelectedIndex
        {
            get { return _selected; }
            set
            {
                if (_selected == value) return;
                _selected = value;
                foreach (var p in _parts) { p.Invalidate(); p.AccessibleDescription = p.Index == value ? "Selected" : null; }
            }
        }

        public bool IconOnly
        {
            get { return _iconOnly; }
            set { if (_iconOnly != value) { _iconOnly = value; PerformLayout(); Invalidate(true); } }
        }

        public void SetTip(int index, string tip, ToolTip tips) { _parts[index].Tip = tip; tips.SetToolTip(_parts[index], tip); }

        void Pick(int index)
        {
            if (index == _selected) return;
            SelectedIndex = index;
            var h = SelectedChanged;
            if (h != null) h(this, EventArgs.Empty);
        }

        static int PartWidth(Part p, bool iconOnly)
        {
            int h = NM.Px(40);
            if (iconOnly && p.Icon != null) return h + NM.Px(8);
            Size t = TextRenderer.MeasureText(p.Text, NM.Semi(15), new Size(int.MaxValue, int.MaxValue), TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine);
            return t.Width + NM.Px(32) + (p.Icon != null ? NM.Px(20 + 8) : 0);
        }

        public override Size GetPreferredSize(Size proposedSize) { return SizeFor(_iconOnly); }

        // As NButton.SizeFor.
        public Size SizeFor(bool iconOnly)
        {
            int w = NM.Px(8);
            foreach (var p in _parts) w += PartWidth(p, iconOnly);
            return new Size(w, NM.Px(48));
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            int x = NM.Px(4), y = (Height - NM.Px(40)) / 2;
            foreach (var p in _parts)
            {
                int w = PartWidth(p, _iconOnly);
                p.Bounds = new Rectangle(x, y, w, NM.Px(40));
                x += w;
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.Clear(NM.Under(this));
            g.SmoothingMode = SmoothingMode.AntiAlias;
            var r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
            using (var path = RoundPaint.Path(r, NM.Px(16)))
            {
                using (var b = new SolidBrush(Theme.Current.Panel)) g.FillPath(b, path);
                using (var pen = new Pen(Theme.Current.Border, Math.Max(1f, NM.Dpi))) g.DrawPath(pen, path);
            }
        }

        sealed class Part : Button
        {
            readonly NSegmented _owner;
            public readonly int Index;
            public string Icon, Tip;
            bool _hover;

            public Part(NSegmented owner, int index)
            {
                _owner = owner;
                Index = index;
                FlatStyle = FlatStyle.Flat;
                UseMnemonic = false;
                SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                         | ControlStyles.ResizeRedraw, true);
                Click += delegate { _owner.Pick(Index); };
            }

            protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); _hover = true; Invalidate(); }
            protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); _hover = false; Invalidate(); }
            protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
            protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }

            protected override AccessibleObject CreateAccessibilityInstance() { return new PartAccessible(this); }

            protected override void OnPaint(PaintEventArgs e)
            {
                var p = Theme.Current;
                var g = e.Graphics;
                g.Clear(p.Panel);
                bool picked = _owner._selected == Index;
                Color fill = picked ? p.Text : _hover ? p.Hover : p.Panel;
                Color fore = picked ? p.Back : _hover ? p.Text : p.Dim;
                if (!_owner.Enabled) fore = NM.Fade(fore, fill, 0.45);
                var r = new RectangleF(0.5f, 0.5f, Width - 1f, Height - 1f);
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using (var path = RoundPaint.Path(r, NM.Px(10)))
                using (var b = new SolidBrush(fill)) g.FillPath(b, path);
                if (Focused && ShowFocusCues)
                {
                    float w = 2f * NM.Dpi;
                    using (var path = RoundPaint.Path(RectangleF.Inflate(r, -w / 2, -w / 2), NM.Px(10) - w / 2))
                    using (var pen = new Pen(picked ? p.Back : p.Accent, w)) g.DrawPath(pen, path);
                    if (picked)
                        using (var path = RoundPaint.Path(RectangleF.Inflate(r, -w * 1.5f, -w * 1.5f), NM.Px(10) - w * 1.5f))
                        using (var pen = new Pen(p.Accent, w)) g.DrawPath(pen, path);
                }
                int icon = NM.Px(20);
                bool text = !(_owner._iconOnly && Icon != null);
                var flags = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.VerticalCenter;
                Size t = text ? TextRenderer.MeasureText(g, Text, NM.Semi(15), new Size(int.MaxValue, int.MaxValue), flags) : Size.Empty;
                int content = (Icon != null ? icon : 0) + (text ? t.Width + (Icon != null ? NM.Px(8) : 0) : 0);
                int x = (Width - content) / 2;
                if (Icon != null)
                {
                    Icons.Draw(g, Icon, new RectangleF(x, (Height - icon) / 2f, icon, icon), fore);
                    x += icon + NM.Px(8);
                }
                if (text) TextRenderer.DrawText(g, Text, NM.Semi(15), new Rectangle(x, 0, t.Width + 2, Height), fore, flags);
            }

            sealed class PartAccessible : ButtonBaseAccessibleObject
            {
                readonly Part _p;
                public PartAccessible(Part p) : base(p) { _p = p; }
                public override AccessibleRole Role { get { return AccessibleRole.RadioButton; } }
                public override AccessibleStates State
                {
                    get { return base.State | (_p._owner._selected == _p.Index ? AccessibleStates.Checked : AccessibleStates.None); }
                }
                public override string Name { get { return _p.Tip ?? _p.Text; } set { base.Name = value; } }
            }
        }
    }

    // A labelled 22px check box with its hint printed under the label (16px label, 14px hint); the whole row clicks.
    sealed class NCheck : CheckBox
    {
        bool _hover;
        public string Hint;

        public NCheck()
        {
            AutoSize = false;
            UseMnemonic = false;
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw, true);
        }

        const TextFormatFlags Wrap = TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl;

        int TextLeft { get { return NM.Px(4 + 22 + 12); } }

        public override Size GetPreferredSize(Size proposedSize)
        {
            int w = proposedSize.Width > 0 ? proposedSize.Width : NM.Px(360);
            int tw = Math.Max(10, w - TextLeft);
            int h = TextRenderer.MeasureText(Text, NM.Text(16), new Size(tw, int.MaxValue), Wrap).Height;
            if (!string.IsNullOrEmpty(Hint)) h += NM.Px(2) + TextRenderer.MeasureText(Hint, NM.Text(14), new Size(tw, int.MaxValue), Wrap).Height;
            return new Size(w, Math.Max(h, NM.Px(30)) + NM.Px(8));
        }

        protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); _hover = true; Invalidate(); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); _hover = false; Invalidate(); }
        protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
        protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }
        protected override void OnCheckedChanged(EventArgs e) { base.OnCheckedChanged(e); Invalidate(); }
        protected override void OnEnabledChanged(EventArgs e) { base.OnEnabledChanged(e); Invalidate(); }

        protected override AccessibleObject CreateAccessibilityInstance() { return new HintAccessible(this); }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            Color under = NM.Under(this);
            g.Clear(under);
            int box = NM.Px(22), x = NM.Px(4), y = NM.Px(4) + (NM.Px(24) - box) / 2;
            Color fill = Checked ? p.Accent : p.Control;
            Color border = Checked ? p.Accent : _hover ? p.Dim : p.BorderStrong;
            Color fore = p.Text, hint = p.Dim;
            if (!Enabled)
            {
                fill = NM.Fade(fill, under, 0.45);
                border = NM.Fade(border, under, 0.45);
                fore = NM.Fade(fore, under, 0.6);
                hint = NM.Fade(hint, under, 0.8);
            }
            g.SmoothingMode = SmoothingMode.AntiAlias;
            var r = new RectangleF(x + 0.5f, y + 0.5f, box - 1f, box - 1f);
            using (var path = RoundPaint.Path(r, NM.Px(6)))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, path);
                using (var pen = new Pen(border, Math.Max(1f, NM.Dpi))) g.DrawPath(pen, path);
            }
            if (Checked)
                using (var pen = new Pen(p.OnAccent, 3f * box / 24f) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
                    g.DrawLines(pen, new[]
                    {
                        new PointF(x + box * 0.25f, y + box * 0.52f),
                        new PointF(x + box * 0.43f, y + box * 0.70f),
                        new PointF(x + box * 0.76f, y + box * 0.30f),
                    });
            if (Focused && ShowFocusCues) NM.FocusRing(g, r, NM.Px(6), p.Accent);

            int tx = TextLeft, tw = Math.Max(10, Width - tx);
            Size ts = TextRenderer.MeasureText(g, Text, NM.Text(16), new Size(tw, int.MaxValue), Wrap);
            TextRenderer.DrawText(g, Text, NM.Text(16), new Rectangle(tx, NM.Px(4) + (NM.Px(24) - Math.Min(ts.Height, NM.Px(24))) / 2, tw, ts.Height), fore, Wrap);
            if (!string.IsNullOrEmpty(Hint))
            {
                int hy = NM.Px(4) + Math.Max(ts.Height, NM.Px(24)) + NM.Px(2);
                TextRenderer.DrawText(g, Hint, NM.Text(14), new Rectangle(tx, hy, tw, Height - hy), hint, Wrap);
            }
        }

        sealed class HintAccessible : CheckBoxAccessibleObject
        {
            readonly NCheck _c;
            public HintAccessible(NCheck c) : base(c) { _c = c; }
            public override string Description { get { return _c.Hint; } }
        }
    }

    // The tournament's progress in the rail: a ring with the share of matches decided inside it, rounded down so 100%
    // only shows once the champion is decided. Red while it runs, green when it is done.
    sealed class NRing : Control
    {
        float _value;
        bool _done;

        public NRing()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw, true);
            AccessibleRole = AccessibleRole.ProgressBar;
            TabStop = false;
        }

        public void SetProgress(int decided, int total, bool done)
        {
            _value = total > 0 ? Math.Max(0f, Math.Min(1f, decided / (float)total)) : (done ? 1f : 0f);
            _done = done;
            Invalidate();
        }

        public int Percent { get { return _done ? 100 : Math.Min(99, (int)Math.Floor(_value * 100)); } }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            g.Clear(NM.Under(this));
            float size = Math.Min(Width, Height), stroke = size * 7f / 60f;
            var r = new RectangleF((Width - size) / 2f + stroke / 2, (Height - size) / 2f + stroke / 2, size - stroke, size - stroke);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var track = new Pen(p.Border, stroke)) g.DrawEllipse(track, r);
            float sweep = 360f * (_done ? 1f : _value);
            if (sweep > 0.5f)
                using (var arc = new Pen(_done ? p.Ok : p.Accent, stroke) { StartCap = LineCap.Round, EndCap = LineCap.Round })
                    g.DrawArc(arc, r, -90f, sweep);
            if (_done)
            {
                int c = Math.Min(Width, Height) * 2 / 5;
                Icons.Draw(g, "check", new Rectangle((Width - c) / 2, (Height - c) / 2, c, c), p.Ok, 2.5f);
            }
            else
                TextRenderer.DrawText(g, Percent + "%", NM.Semi(14), ClientRectangle, p.Text,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine);
        }
    }

    // One option of a choice drawn as a card (icon, name, one-line explanation). Picked: a 2px red edge over a soft
    // red wash. Tab reaches each card; Space or Enter picks it, Up and Down move to the next card of its group.
    sealed class NChoice : Control
    {
        bool _hover, _selected;
        public string Icon, Hint;
        public bool Danger;
        public event EventHandler Picked;
        public event EventHandler<int> MoveFocus; // -1 up, +1 down

        public NChoice()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.Selectable | ControlStyles.StandardClick, true);
            TabStop = true;
            AccessibleRole = AccessibleRole.RadioButton;
        }

        public bool Selected
        {
            get { return _selected; }
            set { if (_selected != value) { _selected = value; Invalidate(); } }
        }

        const TextFormatFlags Wrap = TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl;
        int Pad { get { return NM.Px(14); } }
        int TextLeft { get { return NM.Px(4) + Pad + NM.Px(24 + 14); } }

        public override Size GetPreferredSize(Size proposedSize)
        {
            int w = proposedSize.Width > 0 ? proposedSize.Width : NM.Px(380);
            int tw = Math.Max(10, w - TextLeft - Pad - NM.Px(4));
            int h = TextRenderer.MeasureText(Text, NM.Semi(16), new Size(tw, int.MaxValue), Wrap).Height;
            if (!string.IsNullOrEmpty(Hint)) h += NM.Px(2) + TextRenderer.MeasureText(Hint, NM.Text(15), new Size(tw, int.MaxValue), Wrap).Height;
            return new Size(w, h + 2 * Pad + NM.Px(8));
        }

        protected override bool IsInputKey(Keys keyData)
        {
            return keyData == Keys.Up || keyData == Keys.Down || base.IsInputKey(keyData);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            if (e.KeyCode == Keys.Space || e.KeyCode == Keys.Enter) { Fire(); e.Handled = true; }
            else if (e.KeyCode == Keys.Up || e.KeyCode == Keys.Down)
            {
                var h = MoveFocus;
                if (h != null) h(this, e.KeyCode == Keys.Up ? -1 : 1);
                e.Handled = true;
            }
        }

        // A plain control's Click also comes for the right and middle buttons.
        protected override void OnClick(EventArgs e)
        {
            var mouse = e as MouseEventArgs;
            if (mouse != null && mouse.Button != MouseButtons.Left) return;
            base.OnClick(e);
            Focus();
            Fire();
        }

        void Fire()
        {
            if (!Enabled) return;
            var h = Picked;
            if (h != null) h(this, EventArgs.Empty);
        }

        protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); _hover = true; Invalidate(); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); _hover = false; Invalidate(); }
        protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
        protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }

        protected override AccessibleObject CreateAccessibilityInstance() { return new ChoiceAccessible(this); }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            Color under = NM.Under(this);
            g.Clear(under);
            float inset = NM.Px(4);
            var r = new RectangleF(inset + 0.5f, inset + 0.5f, Width - 2 * inset - 1f, Height - 2 * inset - 1f);
            float radius = NM.Px(16);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(r, radius))
            {
                using (var b = new SolidBrush(_hover && !_selected ? p.Hover : p.Control)) g.FillPath(b, path);
                if (_selected) using (var b = new SolidBrush(p.AccentSoft)) g.FillPath(b, path);
                Color edge = _selected ? p.Accent : _hover ? p.BorderStrong : p.Border;
                float w = _selected ? 2f * NM.Dpi : Math.Max(1f, NM.Dpi);
                using (var inner = RoundPaint.Path(RectangleF.Inflate(r, -w / 2 + 0.5f, -w / 2 + 0.5f), radius - w / 2))
                using (var pen = new Pen(edge, w)) g.DrawPath(pen, inner);
            }
            if (Focused && ShowFocusCues) NM.FocusRing(g, RectangleF.Inflate(r, -2 * NM.Dpi, -2 * NM.Dpi), radius, p.Accent);

            int icon = NM.Px(24), x = (int)inset + Pad, y = (int)inset + Pad;
            Color iconColor = _selected ? p.AccentText : Danger ? p.DangerText : p.Dim;
            if (Icon != null) Icons.Draw(g, Icon, new RectangleF(x, y, icon, icon), iconColor);
            int tx = TextLeft, tw = Math.Max(10, Width - tx - Pad - (int)inset);
            Size ts = TextRenderer.MeasureText(g, Text, NM.Semi(16), new Size(tw, int.MaxValue), Wrap);
            TextRenderer.DrawText(g, Text, NM.Semi(16), new Rectangle(tx, y, tw, ts.Height), Danger ? p.DangerText : p.Text, Wrap);
            if (!string.IsNullOrEmpty(Hint))
                TextRenderer.DrawText(g, Hint, NM.Text(15), new Rectangle(tx, y + ts.Height + NM.Px(2), tw, Height - y - ts.Height), p.Dim, Wrap);
        }

        sealed class ChoiceAccessible : ControlAccessibleObject
        {
            readonly NChoice _c;
            public ChoiceAccessible(NChoice c) : base(c) { _c = c; }
            public override AccessibleRole Role { get { return AccessibleRole.RadioButton; } }
            public override string Name { get { return _c.Text; } set { } }
            public override string Description { get { return _c.Hint; } }
            public override AccessibleStates State
            {
                get { return base.State | AccessibleStates.Focusable | (_c._selected ? AccessibleStates.Checked : AccessibleStates.None); }
            }
            public override string DefaultAction { get { return "Select"; } }
            public override void DoDefaultAction() { _c.Fire(); }
        }
    }

    // Text that wraps to the width it is given; GetPreferredSize measures it. Never cut: a long name wraps.
    enum NTone { Muted, Text, Body }

    sealed class NText : Control
    {
        public NTone Tone { get; set; }     // the theme colour it takes, looked up when it paints
        public Color? Color { get; set; }   // set: this colour instead of the tone's (a warning)
        public bool Fade { get; set; }      // a setting that doesn't apply: drawn at 60%

        public NText()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.SupportsTransparentBackColor, true);
            SetStyle(ControlStyles.Selectable, false);
            TabStop = false;
            AccessibleRole = AccessibleRole.StaticText;
        }

        const TextFormatFlags Wrap = TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl;

        public override Size GetPreferredSize(Size proposedSize)
        {
            int w = proposedSize.Width > 0 ? proposedSize.Width : int.MaxValue;
            if (string.IsNullOrEmpty(Text)) return new Size(0, 0);
            Size s = TextRenderer.MeasureText(Text, Font, new Size(w, int.MaxValue), Wrap);
            return new Size(Math.Min(w, s.Width), s.Height);
        }

        protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); Invalidate(); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Color under = NM.Under(this);
            e.Graphics.Clear(under);
            var p = Theme.Current;
            Color c = Color ?? (Tone == NTone.Text ? p.Text : Tone == NTone.Body ? p.Body : p.Dim);
            if (Fade) c = NM.Fade(c, under, 0.6);
            TextRenderer.DrawText(e.Graphics, Text, Font, ClientRectangle, c, Wrap);
        }
    }

    // A 48px text box: panel fill, a strong edge (muted on hover, red with the keyboard focus), radius 12, 15px text.
    // The TextBox inside is the system's, as the guide allows for WinForms.
    sealed class NField : Panel
    {
        public readonly TextBox Box = new TextBox { BorderStyle = BorderStyle.None };
        bool _hover;

        public NField()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw, true);
            Controls.Add(Box);
            Box.GotFocus += delegate { Invalidate(); };
            Box.LostFocus += delegate { Invalidate(); };
            Box.MouseEnter += delegate { _hover = true; Invalidate(); };
            Box.MouseLeave += delegate { _hover = false; Invalidate(); };
            MouseEnter += delegate { _hover = true; Invalidate(); };
            MouseLeave += delegate { _hover = false; Invalidate(); };
            Click += delegate { Box.Focus(); };
        }

        public override Size GetPreferredSize(Size proposedSize)
        {
            return new Size(proposedSize.Width > 0 ? proposedSize.Width : NM.Px(320), NM.Px(48));
        }

        protected override void OnEnabledChanged(EventArgs e) { base.OnEnabledChanged(e); Recolor(); Invalidate(); }

        public void Recolor()
        {
            var p = Theme.Current;
            Box.BackColor = p.Panel;
            Box.ForeColor = Enabled ? p.Text : NM.Fade(p.Text, p.Panel, 0.45);
            Box.Font = NM.Text(15);
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            int pad = NM.Px(14);
            Box.Bounds = new Rectangle(pad, (Height - Box.PreferredHeight) / 2, Math.Max(10, Width - 2 * pad), Box.PreferredHeight);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            Color under = NM.Under(this);
            g.Clear(under);
            bool focus = Box.Focused;
            Color edge = focus ? p.Accent : _hover && Enabled ? p.Dim : p.BorderStrong;
            Color fill = p.Panel;
            if (!Enabled) edge = NM.Fade(edge, under, 0.45);
            float w = focus ? 2f * NM.Dpi : Math.Max(1f, NM.Dpi);
            var r = new RectangleF(w / 2 + 0.5f, w / 2 + 0.5f, Width - w - 1f, Height - w - 1f);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(r, NM.Px(12)))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, path);
                using (var pen = new Pen(edge, w)) g.DrawPath(pen, path);
            }
        }
    }

    // Lays its children out from top to bottom at its full width (buttons and view switches at their own width),
    // with the gap given for each. Its height follows its content.
    sealed class VStack : Panel
    {
        readonly Dictionary<Control, int> _gaps = new Dictionary<Control, int>();

        public VStack()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
        }

        public T Add<T>(T c, int gapBefore96) where T : Control
        {
            _gaps[c] = gapBefore96;
            Controls.Add(c);
            return c;
        }

        public int ContentHeight(int width)
        {
            int y = 0;
            foreach (Control c in Controls)
            {
                if (!c.Visible) continue;
                y += NM.Px(_gaps.ContainsKey(c) ? _gaps[c] : 0);
                y += c.GetPreferredSize(new Size(width, 0)).Height;
            }
            return y;
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            int y = 0, width = ClientSize.Width;
            foreach (Control c in Controls)
            {
                if (!c.Visible) continue;
                y += NM.Px(_gaps.ContainsKey(c) ? _gaps[c] : 0);
                Size s = c.GetPreferredSize(new Size(width, 0));
                bool own = c is NButton || c is NSegmented;
                c.Bounds = new Rectangle(0, y, own ? Math.Min(width, s.Width) : width, s.Height);
                y += s.Height;
            }
        }

        protected override void OnPaint(PaintEventArgs e) { e.Graphics.Clear(BackColor); }
    }

    // A row: the first child takes the room left by the others, which keep their own width. Used for the Losers
    // folder box and its Browse button.
    sealed class HRow : Panel
    {
        public override Size GetPreferredSize(Size proposedSize)
        {
            int h = 0;
            foreach (Control c in Controls) h = Math.Max(h, c.GetPreferredSize(Size.Empty).Height);
            return new Size(proposedSize.Width, h);
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            if (Controls.Count == 0) return;
            int gap = NM.Px(8), x = Width;
            for (int i = Controls.Count - 1; i >= 1; i--)
            {
                Size s = Controls[i].GetPreferredSize(Size.Empty);
                x -= s.Width;
                Controls[i].Bounds = new Rectangle(x, (Height - s.Height) / 2, s.Width, s.Height);
                x -= gap;
            }
            Controls[0].Bounds = new Rectangle(0, 0, Math.Max(10, x), Height);
        }
    }

    // A slider in steps, like the browser's range input the Trainer uses: a red track up to a round red thumb, the
    // rest of the track in border, and the value at the right. Arrows move one step, Page Up and Down two, Home and
    // End to the ends. Committed fires once the user lets go (mouse up, or half a second after the last key), because the
    // change is costly to apply.
    sealed class NSlider : Control
    {
        int _min, _max = 100, _step = 1, _value;
        bool _dragging;
        readonly Timer _keyTimer = new Timer { Interval = 500 };

        public event EventHandler Committed;
        const string Unit = "%";

        public NSlider()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
            TabStop = true;
            AccessibleRole = AccessibleRole.Slider;
            _keyTimer.Tick += delegate { _keyTimer.Stop(); Commit(); };
        }

        public void SetRange(int min, int max, int step) { _min = min; _max = max; _step = Math.Max(1, step); Value = _value; }

        public int Value
        {
            get { return _value; }
            set
            {
                int v = Math.Max(_min, Math.Min(_max, _min + (int)Math.Round((value - _min) / (double)_step) * _step));
                if (v == _value) return;
                _value = v;
                AccessibilityNotifyClients(AccessibleEvents.ValueChange, -1);
                Invalidate();
            }
        }

        void Commit() { var h = Committed; if (h != null) h(this, EventArgs.Empty); }

        public override Size GetPreferredSize(Size proposedSize)
        {
            return new Size(proposedSize.Width > 0 ? proposedSize.Width : NM.Px(320), NM.Px(48));
        }

        int LabelWidth { get { return TextRenderer.MeasureText(_max + Unit, NM.Semi(16)).Width + NM.Px(12); } }
        float Thumb { get { return NM.Px(20); } }
        RectangleF Track
        {
            get
            {
                float t = Thumb;
                return new RectangleF(t / 2 + NM.Px(2), Height / 2f - NM.Px(3), Math.Max(10, Width - LabelWidth - t - NM.Px(4)), NM.Px(6));
            }
        }

        float Fraction { get { return _max > _min ? (_value - _min) / (float)(_max - _min) : 0; } }

        void SetFromX(int x)
        {
            var t = Track;
            float f = Math.Max(0, Math.Min(1, (x - t.Left) / t.Width));
            Value = (int)Math.Round(_min + f * (_max - _min));
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left) return;
            Focus();
            _dragging = true;
            Capture = true;
            SetFromX(e.X);
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            if (_dragging) SetFromX(e.X);
        }

        protected override void OnMouseUp(MouseEventArgs e)
        {
            base.OnMouseUp(e);
            if (!_dragging) return;
            _dragging = false;
            Capture = false;
            Commit();
        }

        // Losing the mouse mid-drag (Alt+Tab, a window popping up) sends no MouseUp: the drag ends where it is.
        protected override void OnMouseCaptureChanged(EventArgs e)
        {
            base.OnMouseCaptureChanged(e);
            if (!_dragging || Capture) return;
            _dragging = false;
            Commit();
        }

        protected override bool IsInputKey(Keys keyData)
        {
            switch (keyData)
            {
                case Keys.Left: case Keys.Right: case Keys.Up: case Keys.Down:
                case Keys.Home: case Keys.End: case Keys.PageUp: case Keys.PageDown:
                    return true;
            }
            return base.IsInputKey(keyData);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            int v = _value;
            switch (e.KeyCode)
            {
                case Keys.Left: case Keys.Down: v -= _step; break;
                case Keys.Right: case Keys.Up: v += _step; break;
                case Keys.PageDown: v -= 2 * _step; break;
                case Keys.PageUp: v += 2 * _step; break;
                case Keys.Home: v = _min; break;
                case Keys.End: v = _max; break;
                default: return;
            }
            e.Handled = true;
            if (Math.Max(_min, Math.Min(_max, v)) == _value) return;
            Value = v;
            _keyTimer.Stop();
            _keyTimer.Start();
        }

        protected override void OnLostFocus(EventArgs e)
        {
            base.OnLostFocus(e);
            if (_keyTimer.Enabled) { _keyTimer.Stop(); Commit(); }
            Invalidate();
        }

        protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }

        protected override void Dispose(bool disposing)
        {
            if (disposing) _keyTimer.Dispose();
            base.Dispose(disposing);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var p = Theme.Current;
            var g = e.Graphics;
            g.Clear(NM.Under(this));
            g.SmoothingMode = SmoothingMode.AntiAlias;
            var t = Track;
            float x = t.Left + t.Width * Fraction;
            using (var b = new SolidBrush(p.Border)) g.FillRectangle(b, t);
            using (var b = new SolidBrush(Enabled ? p.Accent : p.BorderStrong)) g.FillRectangle(b, t.Left, t.Top, x - t.Left, t.Height);
            float th = Thumb;
            var thumb = new RectangleF(x - th / 2, Height / 2f - th / 2, th, th);
            using (var b = new SolidBrush(Enabled ? p.Accent : p.BorderStrong)) g.FillEllipse(b, thumb);
            if (Focused && ShowFocusCues)
            {
                var ring = RectangleF.Inflate(thumb, NM.Px(4), NM.Px(4));
                using (var pen = new Pen(p.Accent, Math.Max(2f, NM.Px(2)))) g.DrawEllipse(pen, ring);
            }
            TextRenderer.DrawText(g, _value + Unit, NM.Semi(16), new Rectangle(Width - LabelWidth, 0, LabelWidth, Height), p.Text,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine);
        }

        protected override AccessibleObject CreateAccessibilityInstance() { return new SliderAccessible(this); }

        sealed class SliderAccessible : ControlAccessibleObject
        {
            readonly NSlider _s;
            public SliderAccessible(NSlider s) : base(s) { _s = s; }
            public override AccessibleRole Role { get { return AccessibleRole.Slider; } }
            public override string Value
            {
                get { return _s._value + " percent"; }
                set { int v; if (int.TryParse((value ?? "").Trim().TrimEnd('%').Trim(), out v)) { _s.Value = v; _s.Commit(); } }
            }
        }
    }
}
