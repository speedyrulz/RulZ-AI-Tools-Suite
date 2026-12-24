using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Linq;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // What differs between the app's two looks, for windows that exist in both: sizes, fonts, buttons and a few colours.
    // Sizes are pixels at 100%. The new look takes them from NM, the old one scales them itself (NM's scale isn't set there).
    sealed class LookKit : IDisposable
    {
        public readonly bool NewLook;
        public readonly float Dpi; // 1 at 100%
        readonly List<Font> _own = new List<Font>(); // the new look's fonts are kept by NM

        public readonly Font Heading, Body, Small, Strong;

        public LookKit(bool newLook, int deviceDpi)
        {
            NewLook = newLook;
            Dpi = newLook ? NM.Dpi : deviceDpi / 96f;
            Heading = newLook ? NM.Title(22) : Own(Theme.Semibold(13.5f));
            Body = newLook ? NM.Text(16) : Own(Theme.Font(10.5f));
            Small = newLook ? NM.Text(14) : Own(Theme.Font(9.75f));
            Strong = newLook ? NM.Semi(16) : Own(Theme.Semibold(10.5f));
        }

        Font Own(Font f) { _own.Add(f); return f; }

        public void Dispose()
        {
            foreach (var f in _own) f.Dispose();
            _own.Clear();
        }

        public int Px(float v) { return NewLook ? NM.Px(v) : (int)Math.Round(v * Dpi); }

        // One of the two looks' values, scaled.
        public int Px(float old, float comfortable) { return Px(NewLook ? comfortable : old); }

        // ---------- Colours the old palettes don't have ----------

        public Color AccentSoft
        {
            get { return Theme.Current.AccentSoft.IsEmpty ? Color.FromArgb(Theme.IsLight ? 20 : 33, Theme.Accent) : Theme.Current.AccentSoft; }
        }

        public Color DangerText { get { return Theme.Current.DangerText.IsEmpty ? Theme.ErrorText : Theme.Current.DangerText; } }

        public Color DangerBg
        {
            get { return Theme.Current.DangerBg.IsEmpty ? RoundPaint.Blend(Theme.Accent, Theme.Panel, Theme.IsLight ? 0.08 : 0.2) : Theme.Current.DangerBg; }
        }

        // ---------- Controls ----------

        public Button Button(string text, string icon, NKind kind)
        {
            if (NewLook) return new NButton { Text = text, Icon = icon, Kind = kind, Size96 = 48, Font = NM.Semi(16) };
            bool primary = kind == NKind.Primary;
            var b = new RoundButton
            {
                Text = text,
                Font = Small,
                UseMnemonic = false,
                BackColor = primary ? Theme.AccentFill : Theme.Control,
                ForeColor = primary ? Theme.OnAccent : Theme.Text,
                HoverBorderColor = primary ? Theme.AccentFillHover : Theme.BorderStrong,
            };
            b.FlatAppearance.BorderColor = primary ? Theme.AccentFill : Theme.Border;
            b.FlatAppearance.MouseOverBackColor = primary ? Theme.AccentFillHover : Theme.Hover;
            b.FlatAppearance.MouseDownBackColor = primary ? Theme.AccentPressed : Theme.Border;
            return b;
        }

        // The size a button takes with this text (its own when null).
        public Size ButtonSize(Button b, string text)
        {
            var flags = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine;
            var any = new Size(int.MaxValue, int.MaxValue);
            int more = text == null ? 0 : TextRenderer.MeasureText(text, b.Font, any, flags).Width - TextRenderer.MeasureText(b.Text, b.Font, any, flags).Width;
            Size own = NewLook ? b.GetPreferredSize(Size.Empty) : new Size(TextRenderer.MeasureText(b.Text, b.Font, any, flags).Width + Px(28), Px(36));
            return new Size(own.Width + more, own.Height);
        }

        public NText Label(string text, Font font, NTone tone)
        {
            return new NText { Text = text, Font = font, Tone = tone };
        }

        // Two or more choices side by side, one of them picked. picked gets the number of the one the user picks.
        public ChoiceRow Choice(string name, string[] labels, Action<int> picked)
        {
            return new ChoiceRow(this, labels, picked) { AccessibleName = name };
        }

        // ---------- Painting ----------

        public void Box(Graphics g, Rectangle r, int radius, Color fill, Color wash, Color border, float borderWidth)
        {
            float w = Math.Max(1f, borderWidth * Dpi);
            var edge = new RectangleF(r.X + w / 2, r.Y + w / 2, r.Width - w, r.Height - w);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(edge, Px(radius)))
            {
                using (var b = new SolidBrush(fill)) g.FillPath(b, path);
                if (wash.A > 0) using (var b = new SolidBrush(wash)) g.FillPath(b, path);
                using (var pen = new Pen(border, w)) g.DrawPath(pen, path);
            }
        }

        // The keyboard focus: 2px of accent, 2px outside r.
        public void Ring(Graphics g, Rectangle r, int radius)
        {
            float w = 2f * Dpi, off = 2f * Dpi;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(RectangleF.Inflate(r, off + w / 2, off + w / 2), Px(radius) + off + w / 2))
            using (var pen = new Pen(Theme.Accent, w)) g.DrawPath(pen, path);
        }
    }

    // The new look's segmented control, or toggles as the old look has them for the view. See LookKit.Choice.
    sealed class ChoiceRow : Panel
    {
        readonly NSegmented _segmented;
        readonly List<RoundToggle> _toggles = new List<RoundToggle>();
        int _selected;

        public ChoiceRow(LookKit kit, string[] labels, Action<int> picked)
        {
            BackColor = Theme.Panel;
            AccessibleRole = AccessibleRole.Grouping;
            if (kit.NewLook)
            {
                _segmented = new NSegmented(labels) { Location = Point.Empty };
                Size = _segmented.Size = _segmented.GetPreferredSize(Size.Empty);
                _segmented.SelectedChanged += delegate { _selected = _segmented.SelectedIndex; picked(_selected); };
                Controls.Add(_segmented);
                return;
            }
            int x = 0, height = kit.Px(36);
            for (int i = 0; i < labels.Length; i++)
            {
                int index = i;
                int width = TextRenderer.MeasureText(labels[i], kit.Small, new Size(int.MaxValue, int.MaxValue), TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine).Width + kit.Px(24);
                var t = new RoundToggle
                {
                    Text = labels[i], Font = kit.Small, UseMnemonic = false, AutoCheck = false, Checked = i == 0, Radius = 6, AccessibleRole = AccessibleRole.RadioButton,
                    BackColor = Theme.Control, ForeColor = Theme.Text, HoverBorderColor = Theme.BorderStrong, Bounds = new Rectangle(x, 0, width, height),
                };
                t.FlatAppearance.BorderColor = Theme.Border;
                t.FlatAppearance.CheckedBackColor = Theme.AccentFill;
                t.FlatAppearance.MouseOverBackColor = Theme.Hover;
                t.FlatAppearance.MouseDownBackColor = Theme.Border;
                t.Click += delegate
                {
                    if (index == _selected) return;
                    Selected = index;
                    picked(index);
                };
                _toggles.Add(t);
                Controls.Add(t);
                x += width + kit.Px(2);
            }
            Size = new Size(x - kit.Px(2), height);
        }

        public int Selected
        {
            get { return _selected; }
            set
            {
                _selected = value;
                if (_segmented != null) _segmented.SelectedIndex = value;
                for (int i = 0; i < _toggles.Count; i++) _toggles[i].Checked = i == value;
            }
        }

        // The buttons themselves, for tests.
        internal IList<ButtonBase> Parts { get { return (_segmented != null ? _segmented.Controls : Controls).OfType<ButtonBase>().ToList(); } }
    }

    // A modal window in either look: a title with a line of text under it, something in the middle that takes the room, and
    // a foot. Everything sizes itself in device pixels, so the form's own scaling is off.
    abstract class LookWindow : Form
    {
        internal readonly LookKit Kit;
        internal readonly NText Heading, Line;
        bool _ready;
        Rectangle _middle;
        protected Control Corner; // at the right end of the title's row, or null

        protected LookWindow(IWin32Window owner, bool newLook, string title, string line)
        {
            AutoScaleMode = AutoScaleMode.None;
            Kit = new LookKit(newLook, DeviceDpi);
            Text = title;
            Font = Kit.Body;
            BackColor = Theme.Panel;
            ForeColor = Theme.Text;
            StartPosition = FormStartPosition.CenterParent;
            ShowInTaskbar = false;
            ShowIcon = false;
            MinimizeBox = false;
            DoubleBuffered = true;
            ResizeRedraw = true;
            Heading = Kit.Label(title, Kit.Heading, NTone.Text);
            Line = Kit.Label(line, Kit.Body, NTone.Muted);
            Controls.Add(Heading);
            Controls.Add(Line);

            Rectangle screen = (owner == null ? Screen.PrimaryScreen : Screen.FromHandle(owner.Handle)).WorkingArea;
            MinimumSize = new Size(Math.Min(screen.Width, Kit.Px(640)), Math.Min(screen.Height, Kit.Px(480)));
            Size = new Size(Math.Min(screen.Width * 8 / 10, Kit.Px(1200)), Math.Min(screen.Height * 8 / 10, Kit.Px(860)));
        }

        protected int Pad { get { return Kit.Px(16, 24); } }
        protected int Gap { get { return Kit.Px(8); } }

        // Called at the end of the subclass's constructor, when there is something to lay out.
        protected void Ready()
        {
            _ready = true;
            PerformLayout();
        }

        protected override void OnLayout(LayoutEventArgs levent)
        {
            base.OnLayout(levent);
            if (!_ready || WindowState == FormWindowState.Minimized) return;
            int w = ClientSize.Width - 2 * Pad, y = Kit.Px(12, 20);
            int titleWidth = Corner == null ? w : Math.Max(1, w - Corner.Width - Kit.Px(16));
            int title = Heading.GetPreferredSize(new Size(titleWidth, 0)).Height, row = Corner == null ? title : Math.Max(title, Corner.Height);
            Heading.Bounds = new Rectangle(Pad, y + (row - title) / 2, titleWidth, title);
            if (Corner != null) Corner.Location = new Point(ClientSize.Width - Pad - Corner.Width, y + (row - Corner.Height) / 2);
            y += row + Kit.Px(2, 4);
            Line.Bounds = new Rectangle(Pad, y, w, Line.GetPreferredSize(new Size(w, 0)).Height);
            y = Line.Bottom + Kit.Px(12, 16);
            y += ArrangeTop(y);
            int footPad = Kit.Px(12, 16);
            int foot = ClientSize.Height - footPad - ArrangeFoot(0, false);
            ArrangeFoot(foot, true);
            int line = Math.Max(1, (int)Kit.Dpi);
            _middle = new Rectangle(0, y + line, ClientSize.Width, Math.Max(0, foot - footPad - y - 2 * line));
            ArrangeMiddle(_middle);
            Invalidate();
        }

        // Places what stands between the text and the middle, if anything, and returns its height with the space below it.
        protected virtual int ArrangeTop(int y) { return 0; }

        // Places the foot's controls from y down when `place`, and returns its height either way.
        protected abstract int ArrangeFoot(int y, bool place);
        protected abstract void ArrangeMiddle(Rectangle area);

        // A row of buttons that ends at the right margin; returns where it starts.
        protected int RowRight(int y, bool place, Button[] buttons, int[] widths)
        {
            int x = ClientSize.Width - Pad;
            for (int i = buttons.Length - 1; i >= 0; i--)
            {
                x -= widths[i];
                if (place) buttons[i].Bounds = new Rectangle(x, y, widths[i], Kit.ButtonSize(buttons[i], null).Height);
                if (i > 0) x -= Gap;
            }
            return x;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.Clear(BackColor);
            int line = Math.Max(1, (int)Kit.Dpi);
            using (var b = new SolidBrush(Theme.Border))
            {
                e.Graphics.FillRectangle(b, 0, _middle.Top - line, ClientSize.Width, line);
                e.Graphics.FillRectangle(b, 0, _middle.Bottom, ClientSize.Width, line);
            }
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            NativeMethods.UseDarkTitleBar(Handle, !Theme.IsLight);
        }

        protected override void Dispose(bool disposing)
        {
            base.Dispose(disposing);
            if (disposing) Kit.Dispose();
        }
    }
}
