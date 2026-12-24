using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Linq;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // The groups of a tally as rows that scroll: name, a bar for the win rate, "Won 7 of 12" and "58%".
    sealed class TallyList : ScrollableControl
    {
        const TextFormatFlags OneLine = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis | TextFormatFlags.VerticalCenter;
        const TextFormatFlags AtRight = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.VerticalCenter | TextFormatFlags.Right;

        readonly LookKit _kit;
        readonly ToolTip _tips = new ToolTip { AutoPopDelay = 20000 };
        readonly int _rowHeight, _line, _smallLine;
        Tally _tally;
        string _empty;
        int _current = -1, _hover = -1, _wonWidth, _rateWidth;

        public TallyList(LookKit kit)
        {
            _kit = kit;
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
            TabStop = true;
            AutoScroll = true;
            BackColor = Theme.Back;
            _line = TextRenderer.MeasureText("Ag", kit.Strong).Height;
            _smallLine = TextRenderer.MeasureText("Ag", kit.Small).Height;
            _rowHeight = _line + _smallLine + 2 * kit.Px(8, 10);
        }

        public int Count { get { return _tally == null ? 0 : _tally.Groups.Count; } }
        public int Current { get { return _current; } }
        internal int ScrollY { get { return -AutoScrollPosition.Y; } }
        internal int RowHeight { get { return _rowHeight; } }

        // empty: what to say when there are no groups.
        public void SetTally(Tally tally, string empty)
        {
            _tally = tally;
            _empty = empty;
            _current = Count > 0 ? 0 : -1;
            _hover = -1;
            _tips.SetToolTip(this, null);
            _wonWidth = tally.Groups.Select(g => TextRenderer.MeasureText(Won(g), _kit.Body).Width).Concat(new[] { 0 }).Max();
            _rateWidth = TextRenderer.MeasureText("100%", _kit.Strong).Width;
            AutoScrollPosition = Point.Empty;
            Arrange();
            Invalidate();
            if (IsHandleCreated) AccessibilityNotifyClients(AccessibleEvents.Reorder, -1);
        }

        int Pad { get { return _kit.Px(16, 24); } }
        int Top0 { get { return _kit.Px(8, 12); } }

        void Arrange() { AutoScrollMinSize = new Size(0, Count == 0 ? 0 : 2 * Top0 + Count * _rowHeight); }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            NM.ThemeScrollBars(this);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing) _tips.Dispose();
            base.Dispose(disposing);
        }

        void ScrollTop(int top)
        {
            AutoScrollPosition = new Point(0, Math.Max(0, Math.Min(AutoScrollMinSize.Height - ClientSize.Height, top)));
            Invalidate();
        }

        // ---------- Painting ----------

        // On the screen. Room for the scroll bar is always kept, so its coming and going moves nothing.
        internal Rectangle RowAt(int index)
        {
            return new Rectangle(Pad, Top0 + index * _rowHeight - ScrollY, Math.Max(1, Width - SystemInformation.VerticalScrollBarWidth - 2 * Pad), _rowHeight);
        }

        void InvalidateRow(int index)
        {
            if (index >= 0 && index < Count) Invalidate(Rectangle.Inflate(RowAt(index), _kit.Px(6), _kit.Px(6)));
        }

        static string Won(TallyGroup g) { return "Won " + g.Wins.ToString("N0") + " of " + g.Matches.ToString("N0"); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.Clear(BackColor);
            if (Count == 0)
            {
                TextRenderer.DrawText(g, _empty, _kit.Body, Rectangle.Inflate(ClientRectangle, -Pad, -Top0), Theme.Dim,
                    TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.HorizontalCenter);
                return;
            }
            for (int i = Math.Max(0, (ScrollY - Top0) / _rowHeight); i < Count; i++)
            {
                Rectangle r = RowAt(i);
                if (r.Top >= ClientSize.Height) break;
                PaintRow(g, _tally.Groups[i], i, r);
            }
        }

        void PaintRow(Graphics g, TallyGroup group, int index, Rectangle r)
        {
            int radius = _kit.NewLook ? 12 : 8, inside = _kit.Px(10, 14), gap = _kit.Px(12, 16);
            bool selected = Focused && index == _current;
            if (index == _hover || selected) _kit.Box(g, Rectangle.Inflate(r, 0, -_kit.Px(1)), radius, index == _hover ? Theme.Hover : Theme.Panel, Color.Empty, Color.Transparent, 1);
            if (selected) _kit.Ring(g, Rectangle.Inflate(r, 0, -_kit.Px(3)), radius);
            if (index > 0 && !(Focused && (index == _current || index - 1 == _current))) // not through the ring
                using (var b = new SolidBrush(Theme.Border)) g.FillRectangle(b, r.X + inside, r.Y, r.Width - 2 * inside, Math.Max(1, (int)_kit.Dpi));

            int left = r.X + inside, right = r.Right - inside;
            var rate = new Rectangle(right - _rateWidth, r.Y, _rateWidth, r.Height);
            var won = new Rectangle(rate.X - gap - _wonWidth, r.Y, _wonWidth, r.Height);
            int room = won.X - gap - left, name = (room - gap) * 11 / 20;
            var bar = new Rectangle(left + name + gap, 0, room - name - gap, _kit.Px(8, 10));
            bar.Y = r.Y + (r.Height - bar.Height) / 2;

            // The colour only repeats what the note says: a rate from few matches is drawn fainter.
            Color text = group.TooFew ? Theme.Dim : Theme.Text;
            int y = r.Y + (r.Height - _line - (group.TooFew ? _smallLine : 0)) / 2;
            TextRenderer.DrawText(g, group.Name, _kit.Strong, new Rectangle(left, y, name, _line), Theme.Text, OneLine | TextFormatFlags.NoPadding);
            if (group.TooFew) TextRenderer.DrawText(g, group.Note, _kit.Small, new Rectangle(left, y + _line, name, _smallLine), Theme.Dim, OneLine | TextFormatFlags.NoPadding);
            PaintBar(g, bar, group);
            TextRenderer.DrawText(g, Won(group), _kit.Body, won, Theme.Dim, AtRight);
            TextRenderer.DrawText(g, group.Percent, _kit.Strong, rate, text, AtRight);
        }

        void PaintBar(Graphics g, Rectangle r, TallyGroup group)
        {
            if (r.Width < 2 * r.Height) return;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(r, r.Height / 2f))
            using (var b = new SolidBrush(Theme.Border)) g.FillPath(b, path);
            if (group.Wins == 0) return;
            var full = new RectangleF(r.X, r.Y, Math.Max(r.Height, (float)(r.Width * group.Rate)), r.Height);
            using (var path = RoundPaint.Path(full, r.Height / 2f))
            using (var b = new SolidBrush(group.TooFew ? RoundPaint.Blend(Theme.Accent, Theme.Back, 0.5) : Theme.Accent)) g.FillPath(b, path);
        }

        // ---------- Mouse ----------

        int HitTest(Point p)
        {
            int i = (p.Y + ScrollY - Top0) / _rowHeight;
            return i >= 0 && i < Count && ClientRectangle.Contains(p) && RowAt(i).Contains(p) ? i : -1;
        }

        internal string TipOf(int index)
        {
            TallyGroup g = _tally.Groups[index];
            return g.FullName + "\n" + Won(g) + (g.Matches == 1 ? " match, " : " matches, ") + g.Percent + (g.TooFew ? "\n" + g.Note : "");
        }

        void SetHover(int index)
        {
            if (index == _hover) return;
            InvalidateRow(_hover);
            _hover = index;
            InvalidateRow(index);
            _tips.SetToolTip(this, null); // hides the last one: a tip over another row would stay where it was
            if (index >= 0) _tips.SetToolTip(this, TipOf(index));
        }

        protected override void OnMouseMove(MouseEventArgs e) { base.OnMouseMove(e); SetHover(HitTest(e.Location)); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); SetHover(-1); }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            Focus();
            int i = HitTest(e.Location);
            if (e.Button == MouseButtons.Left && i >= 0) SetCurrent(i);
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            var handled = e as HandledMouseEventArgs;
            if (handled != null) handled.Handled = true;
            ScrollTop(ScrollY - (int)(e.Delta * _kit.Dpi));
            SetHover(HitTest(e.Location));
        }

        // ---------- Keyboard ----------

        // Moves the focused row, and scrolls it into view.
        internal void SetCurrent(int index)
        {
            if (Count == 0) return;
            index = Math.Max(0, Math.Min(Count - 1, index));
            InvalidateRow(_current);
            _current = index;
            InvalidateRow(index);
            Rectangle r = RowAt(index);
            if (r.Bottom + Top0 > ClientSize.Height) ScrollTop(ScrollY + r.Bottom + Top0 - ClientSize.Height);
            r = RowAt(index);
            if (r.Top < Top0) ScrollTop(ScrollY + r.Top - Top0);
            AccessibilityNotifyClients(AccessibleEvents.Focus, index);
        }

        protected override bool IsInputKey(Keys keyData)
        {
            switch (keyData)
            {
                case Keys.Up: case Keys.Down: case Keys.Home: case Keys.End: case Keys.PageUp: case Keys.PageDown: return true;
            }
            return base.IsInputKey(keyData);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            if (e.Modifiers != Keys.None) return;
            int page = Math.Max(1, ClientSize.Height / _rowHeight - 1);
            switch (e.KeyCode)
            {
                case Keys.Up: SetCurrent(_current - 1); break;
                case Keys.Down: SetCurrent(_current + 1); break;
                case Keys.PageUp: SetCurrent(_current - page); break;
                case Keys.PageDown: SetCurrent(_current + page); break;
                case Keys.Home: SetCurrent(0); break;
                case Keys.End: SetCurrent(Count - 1); break;
                default: return;
            }
            e.Handled = true;
        }

        protected override void OnGotFocus(EventArgs e)
        {
            base.OnGotFocus(e);
            InvalidateRow(_current);
            if (_current >= 0) AccessibilityNotifyClients(AccessibleEvents.Focus, _current);
        }

        protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); InvalidateRow(_current); }

        // ---------- Screen readers ----------

        internal string SpokenName(int index) { return TipOf(index).Replace("\n", ", "); }

        protected override AccessibleObject CreateAccessibilityInstance() { return new ListAccessible(this); }

        sealed class ListAccessible : ControlAccessibleObject
        {
            readonly TallyList _list;
            public ListAccessible(TallyList list) : base(list) { _list = list; }
            public override AccessibleRole Role { get { return AccessibleRole.List; } }
            public override string Description { get { return _list.Count == 0 ? _list._empty : base.Description; } }
            public override int GetChildCount() { return _list.Count; }
            public override AccessibleObject GetChild(int index) { return index >= 0 && index < _list.Count ? new RowAccessible(_list, this, index) : null; }
            public override AccessibleObject GetFocused() { return _list.Focused ? GetChild(_list._current) : null; }
            public override AccessibleObject HitTest(int x, int y)
            {
                Point p = _list.PointToClient(new Point(x, y));
                return !_list.ClientRectangle.Contains(p) ? null : GetChild(_list.HitTest(p)) ?? this;
            }
        }

        sealed class RowAccessible : AccessibleObject
        {
            readonly TallyList _list;
            readonly AccessibleObject _parent;
            readonly int _index;

            public RowAccessible(TallyList list, AccessibleObject parent, int index) { _list = list; _parent = parent; _index = index; }

            bool Alive { get { return _index < _list.Count; } }
            public override AccessibleObject Parent { get { return _parent; } }
            public override AccessibleRole Role { get { return AccessibleRole.ListItem; } }
            public override string Name { get { return Alive ? _list.SpokenName(_index) : null; } set { } }
            public override Rectangle Bounds { get { return Alive ? _list.RectangleToScreen(_list.RowAt(_index)) : Rectangle.Empty; } }
            public override AccessibleStates State
            {
                get
                {
                    var s = AccessibleStates.Focusable | AccessibleStates.Selectable;
                    if (_index == _list._current && _list.Focused) s |= AccessibleStates.Focused | AccessibleStates.Selected;
                    if (!Bounds.IntersectsWith(_list.RectangleToScreen(_list.ClientRectangle))) s |= AccessibleStates.Offscreen;
                    return s;
                }
            }
            public override AccessibleObject Navigate(AccessibleNavigation direction)
            {
                switch (direction)
                {
                    case AccessibleNavigation.Next: case AccessibleNavigation.Down: return _parent.GetChild(_index + 1);
                    case AccessibleNavigation.Previous: case AccessibleNavigation.Up: return _parent.GetChild(_index - 1);
                }
                return null;
            }
        }
    }
}
