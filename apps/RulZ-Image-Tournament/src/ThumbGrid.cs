using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    sealed class ThumbItem
    {
        public string Path;    // the picture to load, or null when there is none
        public string Caption; // one line under the picture
        public string Second;  // smaller text under that, or null
        public string Tip;     // shown on hover, or null
        public string Spoken;  // for screen readers; the caption when null
        public bool Marked;
        public object Tag;
    }

    sealed class ThumbGroup
    {
        public string Title; // null: no title row
        public string Note;  // smaller text beside the title, or null
        public readonly List<ThumbItem> Items = new List<ThumbItem>();
    }

    // Where the tiles are: groups below each other, each with a title row and its tiles in columns. Only arithmetic, so it
    // costs the same for ten tiles and for thousands. Positions are in the whole content, before scrolling.
    sealed class GridLayout
    {
        public int Pad, Gap, TitleHeight, GroupGap;
        public Size Tile;

        int[] _starts = new int[0], _counts = new int[0], _tops = new int[0]; // of each group: first tile, tiles, first row's y
        bool[] _titled = new bool[0];

        public int Columns { get; private set; }
        public int Height { get; private set; }
        public int Count { get; private set; }

        public void Arrange(int width, IList<int> counts, IList<bool> titled)
        {
            int n = counts.Count;
            _starts = new int[n];
            _counts = new int[n];
            _tops = new int[n];
            _titled = new bool[n];
            Columns = Math.Max(1, (width - 2 * Pad + Gap) / (Tile.Width + Gap));
            int y = Pad, start = 0;
            for (int g = 0; g < n; g++)
            {
                if (g > 0) y += GroupGap;
                _titled[g] = titled[g];
                if (titled[g]) y += TitleHeight;
                _starts[g] = start;
                _counts[g] = counts[g];
                _tops[g] = y;
                start += counts[g];
                int rows = Rows(g);
                if (rows > 0) y += rows * (Tile.Height + Gap) - Gap;
            }
            Count = start;
            Height = y + Pad;
        }

        int Rows(int g) { return (_counts[g] + Columns - 1) / Columns; }

        int GroupOf(int index)
        {
            int g = Array.BinarySearch(_starts, index);
            if (g < 0) return ~g - 1;
            while (_counts[g] == 0) g++; // an empty group starts where the next one does
            return g;
        }

        public Rectangle TileAt(int index)
        {
            int g = GroupOf(index), i = index - _starts[g];
            return new Rectangle(new Point(Pad + i % Columns * (Tile.Width + Gap), _tops[g] + i / Columns * (Tile.Height + Gap)), Tile);
        }

        public Rectangle TitleAt(int group)
        {
            return new Rectangle(Pad, _tops[group] - TitleHeight, Columns * (Tile.Width + Gap) - Gap, TitleHeight);
        }

        // The tile at a point, or -1.
        public int HitTest(Point p)
        {
            for (int g = 0; g < _starts.Length; g++)
            {
                int x = p.X - Pad, y = p.Y - _tops[g];
                if (x < 0 || y < 0) return -1;
                int row = y / (Tile.Height + Gap), column = x / (Tile.Width + Gap);
                if (row >= Rows(g)) continue;
                int i = row * Columns + column;
                bool inside = column < Columns && i < _counts[g] && x % (Tile.Width + Gap) < Tile.Width && y % (Tile.Height + Gap) < Tile.Height;
                return inside ? _starts[g] + i : -1;
            }
            return -1;
        }

        // The tiles of every row that reaches into top..bottom: first to last, or last < first when there are none.
        public void Visible(int top, int bottom, out int first, out int last)
        {
            first = Count;
            last = -1;
            int step = Tile.Height + Gap;
            for (int g = 0; g < _starts.Length && _tops[g] < bottom; g++)
            {
                int from = Math.Max(0, (top - _tops[g] + Gap) / step), to = Math.Min(Rows(g) - 1, (bottom - 1 - _tops[g]) / step);
                if (top - _tops[g] >= Rows(g) * step || to < from) continue;
                first = Math.Min(first, _starts[g] + from * Columns);
                last = Math.Max(last, _starts[g] + Math.Min(_counts[g], (to + 1) * Columns) - 1);
            }
        }

        public int MaxScroll(int view) { return Math.Max(0, Height - view); }

        // Where to scroll to so that a tile is wholly in view, with its group's title when it is in the first row.
        public int ScrollTo(int index, int top, int view)
        {
            Rectangle r = TileAt(index);
            int g = GroupOf(index);
            int above = index - _starts[g] < Columns && _titled[g] ? TitleHeight + GroupGap : Pad;
            if (r.Bottom + Pad > top + view) top = r.Bottom + Pad - view;
            if (r.Top - above < top) top = r.Top - above;
            return Math.Max(0, Math.Min(MaxScroll(view), top));
        }

        // The tile a key leads to. rows: how many rows a page has.
        public int Move(int index, Keys key, int rows)
        {
            if (Count == 0) return -1;
            switch (key)
            {
                case Keys.Left: return Math.Max(0, index - 1);
                case Keys.Right: return Math.Min(Count - 1, index + 1);
                case Keys.Home: return 0;
                case Keys.End: return Count - 1;
                case Keys.Up: return Step(index, false);
                case Keys.Down: return Step(index, true);
                case Keys.PageUp: case Keys.PageDown:
                    for (int i = 0; i < Math.Max(1, rows); i++) index = Step(index, key == Keys.PageDown);
                    return index;
            }
            return index;
        }

        int Step(int index, bool down)
        {
            int g = GroupOf(index), i = index - _starts[g], column = i % Columns;
            if (down)
            {
                if (i / Columns < Rows(g) - 1) return _starts[g] + Math.Min(_counts[g] - 1, i + Columns);
                while (++g < _starts.Length)
                    if (_counts[g] > 0) return _starts[g] + Math.Min(_counts[g] - 1, column);
            }
            else
            {
                if (i >= Columns) return index - Columns;
                while (--g >= 0)
                    if (_counts[g] > 0) return _starts[g] + Math.Min(_counts[g] - 1, (Rows(g) - 1) * Columns + column);
            }
            return index;
        }
    }

    // Decodes the pictures a grid shows, at most two at a time and never more than the app's decode slots allow, and keeps
    // the small copies used last. Used on the UI thread; only Work and what it calls run on others.
    sealed class ThumbLoader : IDisposable
    {
        const int Workers = 2;
        internal const int Kept = 400;

        // A picture scaled to fit in a box, never enlarged; null when it can't be shown. Tests put their own here.
        internal static Func<string, Size, Bitmap> Decode = LoadScaled;

        sealed class Request { public string Path; public Size Box; public bool Large; }
        sealed class Entry { public string Path; public Bitmap Image; } // no image: it can't be shown

        readonly SynchronizationContext _ui;
        readonly SemaphoreSlim _slots;
        readonly CancellationTokenSource _stop = new CancellationTokenSource();
        readonly Size _box;

        readonly Dictionary<string, LinkedListNode<Entry>> _cache = new Dictionary<string, LinkedListNode<Entry>>();
        readonly LinkedList<Entry> _used = new LinkedList<Entry>(); // the one used last is first
        int _wanted;

        readonly object _gate = new object(); // guards the rest
        Queue<string> _pending = new Queue<string>();
        readonly HashSet<string> _busy = new HashSet<string>(); // until the UI thread has the result
        Request _large;
        bool _largeBusy, _disposed;
        int _workers;

        public event Action<string> Loaded;
        public event Action<string, Bitmap> LargeLoaded; // the receiver owns the bitmap; null: it can't be shown

        public ThumbLoader(Size box, SemaphoreSlim slots)
        {
            _box = box;
            _slots = slots ?? new SemaphoreSlim(Workers);
            _ui = SynchronizationContext.Current ?? new WindowsFormsSynchronizationContext();
        }

        internal int Cached { get { return _cache.Count; } }

        // True when the path is known; image is null when it can't be shown.
        public bool TryGet(string path, out Bitmap image)
        {
            LinkedListNode<Entry> node;
            image = null;
            if (path == null || !_cache.TryGetValue(path, out node)) return false;
            _used.Remove(node);
            _used.AddFirst(node);
            image = node.Value.Image;
            return true;
        }

        // Everything that is wanted now, the most urgent first. What was asked for before and has not started is dropped.
        public void Want(IEnumerable<string> paths)
        {
            _wanted = 0;
            lock (_gate)
            {
                if (_disposed) return;
                _pending = new Queue<string>();
                foreach (string path in paths)
                {
                    _wanted++;
                    if (path != null && !_cache.ContainsKey(path) && !_busy.Contains(path)) _pending.Enqueue(path);
                }
                StartWorkers();
            }
        }

        // One larger picture, before any thumbnail; null: none any more. Only the last one asked for matters.
        public void WantLarge(string path, Size box)
        {
            lock (_gate)
            {
                if (_disposed) return;
                _large = path == null ? null : new Request { Path = path, Box = box, Large = true };
                StartWorkers();
            }
        }

        void StartWorkers()
        {
            int work = _pending.Count + (_large != null ? 1 : 0);
            while (_workers < Workers && _workers < work)
            {
                _workers++;
                Task.Run(new Func<Task>(Work));
            }
        }

        // What to decode is chosen only once there is a slot, so what was scrolled away while waiting is never decoded.
        async Task Work()
        {
            while (true)
            {
                try { await _slots.WaitAsync(_stop.Token).ConfigureAwait(false); }
                catch (OperationCanceledException)
                {
                    lock (_gate) _workers--;
                    return;
                }
                Request r;
                Bitmap image = null;
                try
                {
                    r = Next();
                    if (r == null) return;
                    try { image = Decode(r.Path, r.Box); }
                    catch (Exception) { } // whatever is wrong with it, it can't be shown
                }
                finally { _slots.Release(); }
                if (r.Large) lock (_gate) _largeBusy = false;
                _ui.Post(delegate { Done(r, image); }, null);
            }
        }

        // The next picture, or null when this worker isn't needed any more.
        Request Next()
        {
            lock (_gate)
            {
                Request r = null;
                if (!_disposed)
                {
                    if (_large != null && !_largeBusy)
                    {
                        r = _large;
                        _large = null;
                        _largeBusy = true; // one at a time: they can be hundreds of MB while they are decoded
                    }
                    else if (_pending.Count > 0)
                    {
                        r = new Request { Path = _pending.Dequeue(), Box = _box };
                        _busy.Add(r.Path);
                    }
                }
                if (r == null) _workers--;
                return r;
            }
        }

        void Done(Request r, Bitmap image)
        {
            if (_disposed)
            {
                if (image != null) image.Dispose();
                return;
            }
            if (r.Large)
            {
                var large = LargeLoaded;
                if (large != null) large(r.Path, image);
                else if (image != null) image.Dispose();
                return;
            }
            lock (_gate) _busy.Remove(r.Path);
            _cache[r.Path] = _used.AddFirst(new Entry { Path = r.Path, Image = image });
            while (_cache.Count > Math.Max(Kept, _wanted))
            {
                Entry old = _used.Last.Value;
                _used.RemoveLast();
                _cache.Remove(old.Path);
                if (old.Image != null) old.Image.Dispose();
            }
            var h = Loaded;
            if (h != null) h(r.Path);
        }

        // A decode that is running ends by itself, and its result is thrown away.
        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                _pending.Clear();
                _large = null;
            }
            _stop.Cancel();
            foreach (Entry e in _used)
                if (e.Image != null) e.Image.Dispose();
            _used.Clear();
            _cache.Clear();
        }

        internal static Rectangle Fit(Size image, Rectangle box, bool enlarge)
        {
            float s = Math.Min((float)box.Width / image.Width, (float)box.Height / image.Height);
            if (!enlarge) s = Math.Min(1f, s);
            int w = Math.Max(1, (int)Math.Round(image.Width * s)), h = Math.Max(1, (int)Math.Round(image.Height * s));
            return new Rectangle(box.X + (box.Width - w) / 2, box.Y + (box.Height - h) / 2, w, h);
        }

        static Bitmap LoadScaled(string path, Size box)
        {
            using (LoadedImage image = LoadedImage.Load(path))
            {
                if (image.Bitmap == null) return null;
                Size size = Fit(image.Size, new Rectangle(Point.Empty, box), false).Size;
                int from = 0; // the smallest halved copy that is still large enough
                while (from + 1 < image.Sizes.Count && image.Sizes[from + 1].Width >= size.Width && image.Sizes[from + 1].Height >= size.Height) from++;
                return Scale(image.Mips[from], image.Sizes[from], size);
            }
        }

        internal static Bitmap Scale(Bitmap from, Size size, Size to)
        {
            var small = new Bitmap(to.Width, to.Height, PixelFormat.Format32bppPArgb);
            try
            {
                using (Graphics g = Graphics.FromImage(small))
                using (var edges = new ImageAttributes())
                {
                    edges.SetWrapMode(WrapMode.TileFlipXY); // no half-transparent edge
                    g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                    g.DrawImage(from, new Rectangle(Point.Empty, to), 0, 0, size.Width, size.Height, GraphicsUnit.Pixel, edges);
                }
                return small;
            }
            catch { small.Dispose(); throw; }
        }
    }

    // Groups of pictures as tiles that scroll, drawn by itself: only the visible ones are painted and decoded.
    sealed class ThumbGrid : ScrollableControl
    {
        const TextFormatFlags OneLine = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis | TextFormatFlags.VerticalCenter;
        const TextFormatFlags Wrapped = TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.EndEllipsis
            | TextFormatFlags.TextBoxControl | TextFormatFlags.HorizontalCenter;

        readonly LookKit _kit;
        readonly ToolTip _tips = new ToolTip { AutoPopDelay = 20000 };
        readonly int _tilePad, _captionHeight, _secondHeight;
        readonly Size _box;
        readonly List<ThumbGroup> _groups = new List<ThumbGroup>();
        readonly List<ThumbItem> _items = new List<ThumbItem>();
        int _current = -1, _hover = -1, _askedFirst = -1, _askedLast = -1;
        bool _spaceDown;

        internal readonly GridLayout Tiles = new GridLayout();
        internal readonly ThumbLoader Loader;

        public bool ShowCurrent;             // draws the current tile as selected, also without the keyboard focus
        public string MarkedText = "marked"; // what a marked tile is, for screen readers

        public event Action<int, bool> Pressed; // clicked, or Space on it; true with Shift
        public event Action<int> Opened;        // double-clicked, or Enter on it
        public event Action<int> Pointed;       // the mouse came over it, or a key moved to it

        public ThumbGrid(LookKit kit, SemaphoreSlim decoding, int secondLines)
        {
            _kit = kit;
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
            TabStop = true;
            AutoScroll = true;
            BackColor = Theme.Back;

            _tilePad = kit.Px(8, 12);
            _box = new Size(kit.Px(156, 190), kit.Px(132, 160));
            int line = TextRenderer.MeasureText("Ag", kit.Small).Height;
            _captionHeight = line + kit.Px(2);
            _secondHeight = secondLines * line;
            Tiles.Pad = kit.Px(16, 24);
            Tiles.Gap = kit.Px(10, 14);
            Tiles.GroupGap = kit.Px(14, 20);
            Tiles.TitleHeight = TextRenderer.MeasureText("Ag", kit.Strong).Height + kit.Px(8, 10);
            Tiles.Tile = new Size(_box.Width + 2 * _tilePad, _box.Height + 2 * _tilePad + kit.Px(6) + _captionHeight + _secondHeight);

            Loader = new ThumbLoader(_box, decoding);
            Loader.Loaded += OnThumbLoaded;
        }

        public IList<ThumbItem> Items { get { return _items; } }
        public int Current { get { return _current; } }
        internal int ScrollY { get { return -AutoScrollPosition.Y; } }

        public void SetGroups(IEnumerable<ThumbGroup> groups)
        {
            _groups.Clear();
            _groups.AddRange(groups);
            _items.Clear();
            foreach (ThumbGroup g in _groups) _items.AddRange(g.Items);
            _current = _items.Count > 0 ? 0 : -1;
            _hover = -1;
            Arrange();
        }

        // Room for the scroll bar is always kept, so its coming and going never changes the columns.
        void Arrange()
        {
            int first, last;
            Tiles.Visible(ScrollY, ScrollY + ClientSize.Height, out first, out last);
            bool scrolled = ScrollY > 0 && last >= first;
            int offset = scrolled ? Tiles.TileAt(first).Top - ScrollY : 0;
            Tiles.Arrange(Width - SystemInformation.VerticalScrollBarWidth, _groups.ConvertAll(g => g.Items.Count), _groups.ConvertAll(g => g.Title != null));
            _askedFirst = _askedLast = -1;
            AutoScrollMinSize = new Size(0, Tiles.Height);
            if (scrolled && first < Tiles.Count) ScrollTop(Tiles.TileAt(first).Top - offset); // the same tiles stay in view
            Invalidate();
        }

        protected override void OnSizeChanged(EventArgs e)
        {
            base.OnSizeChanged(e);
            if (_items.Count > 0) Arrange();
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            NM.ThemeScrollBars(this);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                Loader.Dispose();
                _tips.Dispose();
            }
            base.Dispose(disposing);
        }

        void ScrollTop(int top) { AutoScrollPosition = new Point(0, Math.Max(0, Math.Min(Tiles.MaxScroll(ClientSize.Height), top))); }

        // ---------- Pictures ----------

        void OnThumbLoaded(string path)
        {
            int first, last;
            Tiles.Visible(ScrollY, ScrollY + ClientSize.Height, out first, out last);
            for (int i = first; i <= last; i++)
                if (_items[i].Path == path) InvalidateTile(i);
        }

        // Asks for what is in view, then for the row below and the one above it.
        void AskForVisible(int first, int last)
        {
            if (first == _askedFirst && last == _askedLast) return;
            _askedFirst = first;
            _askedLast = last;
            var paths = new List<string>();
            for (int i = first; i <= last; i++) paths.Add(_items[i].Path);
            for (int i = last + 1; i <= last + Tiles.Columns && i < _items.Count; i++) paths.Add(_items[i].Path);
            for (int i = Math.Max(0, first - Tiles.Columns); i < first; i++) paths.Add(_items[i].Path);
            Loader.Want(paths);
        }

        // ---------- Painting ----------

        Rectangle OnScreen(Rectangle r) { r.Offset(0, -ScrollY); return r; }

        public void InvalidateTile(int index)
        {
            if (index >= 0 && index < _items.Count) Invalidate(Rectangle.Inflate(OnScreen(Tiles.TileAt(index)), _kit.Px(6), _kit.Px(6)));
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.Clear(BackColor);
            int first, last;
            Tiles.Visible(ScrollY, ScrollY + ClientSize.Height, out first, out last);
            AskForVisible(first, last);
            for (int i = 0; i < _groups.Count; i++)
            {
                if (_groups[i].Title == null) continue;
                Rectangle r = OnScreen(Tiles.TitleAt(i));
                if (r.Top > ClientSize.Height) break;
                if (r.IntersectsWith(e.ClipRectangle)) PaintTitle(g, _groups[i], r);
            }
            for (int i = first; i <= last; i++)
            {
                Rectangle r = OnScreen(Tiles.TileAt(i));
                if (Rectangle.Inflate(r, _kit.Px(6), _kit.Px(6)).IntersectsWith(e.ClipRectangle)) PaintTile(g, i, r);
            }
        }

        void PaintTitle(Graphics g, ThumbGroup group, Rectangle r)
        {
            r.Height -= _kit.Px(6);
            TextFormatFlags flags = OneLine | TextFormatFlags.NoPadding;
            int w = TextRenderer.MeasureText(g, group.Title, _kit.Strong, r.Size, flags).Width;
            TextRenderer.DrawText(g, group.Title, _kit.Strong, r, Theme.Text, flags);
            w += _kit.Px(10);
            if (group.Note != null && w < r.Width)
                TextRenderer.DrawText(g, group.Note, _kit.Small, new Rectangle(r.X + w, r.Y, r.Width - w, r.Height), Theme.Dim, flags);
        }

        void PaintTile(Graphics g, int index, Rectangle r)
        {
            ThumbItem item = _items[index];
            int radius = _kit.NewLook ? 16 : 8;
            bool selected = ShowCurrent && index == _current, hover = index == _hover;
            Color border = item.Marked ? _kit.DangerText : selected ? Theme.Accent : hover ? Theme.BorderStrong : Theme.Border;
            _kit.Box(g, r, radius, hover ? Theme.Hover : _kit.NewLook ? Theme.Panel : Theme.Control, selected ? _kit.AccentSoft : Color.Empty,
                border, item.Marked || selected ? 2 : 1);
            if (Focused && index == _current) _kit.Ring(g, r, radius);

            var box = new Rectangle(new Point(r.X + _tilePad, r.Y + _tilePad), _box);
            Bitmap image;
            if (item.Path == null)
            {
                int icon = _kit.Px(28);
                Icons.Draw(g, "file-x", new RectangleF(box.X + (box.Width - icon) / 2f, box.Y + (box.Height - icon) / 2f, icon, icon), Theme.Dim);
            }
            else if (!Loader.TryGet(item.Path, out image)) { } // on its way
            else if (image == null) TextRenderer.DrawText(g, "Can't be shown", _kit.Small, box, Theme.Dim, OneLine | TextFormatFlags.HorizontalCenter);
            else PaintImage(g, image, ThumbLoader.Fit(image.Size, box, false), item.Marked);
            if (item.Marked) PaintCross(g, box);

            var text = new Rectangle(box.X, box.Bottom + _kit.Px(6), box.Width, _captionHeight);
            TextRenderer.DrawText(g, item.Caption, _kit.Small, text, item.Marked ? Theme.Dim : Theme.Text, OneLine | TextFormatFlags.HorizontalCenter);
            if (_secondHeight > 0 && item.Second != null)
                TextRenderer.DrawText(g, item.Second, _kit.Small, new Rectangle(text.X, text.Bottom, text.Width, _secondHeight), Theme.Dim, Wrapped);
        }

        static void PaintImage(Graphics g, Bitmap image, Rectangle to, bool dim)
        {
            if (!dim) { g.DrawImage(image, to); return; }
            using (var a = new ImageAttributes())
            {
                a.SetColorMatrix(new ColorMatrix { Matrix33 = 0.3f });
                g.DrawImage(image, to, 0, 0, image.Width, image.Height, GraphicsUnit.Pixel, a);
            }
        }

        void PaintCross(Graphics g, Rectangle box)
        {
            int size = _kit.Px(44, 52), icon = _kit.Px(26, 30);
            var r = new Rectangle(box.X + (box.Width - size) / 2, box.Y + (box.Height - size) / 2, size, size);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var b = new SolidBrush(_kit.DangerBg)) g.FillEllipse(b, r);
            using (var pen = new Pen(_kit.DangerText, 2f * _kit.Dpi)) g.DrawEllipse(pen, r);
            Icons.Draw(g, "x", new RectangleF(r.X + (size - icon) / 2f, r.Y + (size - icon) / 2f, icon, icon), _kit.DangerText, 2.5f);
        }

        // ---------- Mouse ----------

        int HitTest(Point p) { return ClientRectangle.Contains(p) ? Tiles.HitTest(new Point(p.X, p.Y + ScrollY)) : -1; }

        void SetHover(int index)
        {
            if (index == _hover) return;
            InvalidateTile(_hover);
            _hover = index;
            InvalidateTile(index);
            _tips.SetToolTip(this, null); // hides the last one: a tip over another tile would stay where it was
            if (index < 0) return;
            _tips.SetToolTip(this, _items[index].Tip);
            var h = Pointed;
            if (h != null) h(index);
        }

        protected override void OnMouseMove(MouseEventArgs e) { base.OnMouseMove(e); SetHover(HitTest(e.Location)); }
        protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); SetHover(-1); }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            Focus();
            int i = HitTest(e.Location);
            if (e.Button != MouseButtons.Left || i < 0) return;
            SetCurrent(i);
            var h = Pressed;
            if (h != null) h(i, (ModifierKeys & Keys.Shift) != 0);
        }

        protected override void OnMouseDoubleClick(MouseEventArgs e)
        {
            base.OnMouseDoubleClick(e);
            int i = HitTest(e.Location);
            if (e.Button == MouseButtons.Left && i >= 0) Open(i);
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            var handled = e as HandledMouseEventArgs;
            if (handled != null) handled.Handled = true;
            ScrollTop(ScrollY - (int)(e.Delta * _kit.Dpi));
            SetHover(HitTest(e.Location));
        }

        void Open(int index)
        {
            var h = Opened;
            if (h != null) h(index);
        }

        // ---------- Keyboard ----------

        // Moves the focused tile, and scrolls it into view.
        internal void SetCurrent(int index)
        {
            if (index < 0 || index >= _items.Count) return;
            InvalidateTile(_current);
            _current = index;
            InvalidateTile(index);
            int top = Tiles.ScrollTo(index, ScrollY, ClientSize.Height);
            if (top != ScrollY) ScrollTop(top);
            AccessibilityNotifyClients(AccessibleEvents.Focus, index);
        }

        protected override bool IsInputKey(Keys keyData)
        {
            switch (keyData & ~Keys.Shift)
            {
                case Keys.Left: case Keys.Right: case Keys.Up: case Keys.Down:
                case Keys.Home: case Keys.End: case Keys.PageUp: case Keys.PageDown:
                    return true;
                case Keys.Enter: return Opened != null;
            }
            return base.IsInputKey(keyData);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            if (_current < 0 || e.Control || e.Alt) return;
            switch (e.KeyCode)
            {
                case Keys.Left: case Keys.Right: case Keys.Up: case Keys.Down:
                case Keys.Home: case Keys.End: case Keys.PageUp: case Keys.PageDown:
                    SetCurrent(Tiles.Move(_current, e.KeyCode, ClientSize.Height / (Tiles.Tile.Height + Tiles.Gap)));
                    var pointed = Pointed;
                    if (pointed != null) pointed(_current);
                    break;
                case Keys.Space:
                    var pressed = Pressed;
                    if (!_spaceDown && pressed != null) pressed(_current, e.Shift);
                    _spaceDown = true; // held down, it would toggle over and over
                    break;
                case Keys.Enter: Open(_current); break;
                default: return;
            }
            e.Handled = true;
        }

        protected override void OnKeyUp(KeyEventArgs e)
        {
            base.OnKeyUp(e);
            if (e.KeyCode == Keys.Space) _spaceDown = false;
        }

        protected override void OnGotFocus(EventArgs e)
        {
            base.OnGotFocus(e);
            InvalidateTile(_current);
            if (_current >= 0) AccessibilityNotifyClients(AccessibleEvents.Focus, _current);
        }

        protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); _spaceDown = false; InvalidateTile(_current); }

        // ---------- Screen readers ----------

        internal string SpokenName(int index)
        {
            ThumbItem item = _items[index];
            return (item.Spoken ?? item.Caption) + (item.Marked ? ", " + MarkedText : "");
        }

        // Tells screen readers that the tile's name changed (it was marked).
        public void AnnounceTile(int index) { AccessibilityNotifyClients(AccessibleEvents.NameChange, index); }

        protected override AccessibleObject CreateAccessibilityInstance() { return new GridAccessible(this); }

        sealed class GridAccessible : ControlAccessibleObject
        {
            readonly ThumbGrid _grid;
            public GridAccessible(ThumbGrid grid) : base(grid) { _grid = grid; }
            public override AccessibleRole Role { get { return AccessibleRole.List; } }
            public override int GetChildCount() { return _grid._items.Count; }
            public override AccessibleObject GetChild(int index) { return index >= 0 && index < _grid._items.Count ? new TileAccessible(_grid, this, index) : null; }
            public override AccessibleObject GetFocused() { return _grid.Focused ? GetChild(_grid._current) : null; }
            public override AccessibleObject HitTest(int x, int y)
            {
                Point p = _grid.PointToClient(new Point(x, y));
                return !_grid.ClientRectangle.Contains(p) ? null : GetChild(_grid.HitTest(p)) ?? this;
            }
        }

        sealed class TileAccessible : AccessibleObject
        {
            readonly ThumbGrid _grid;
            readonly AccessibleObject _parent;
            readonly int _index;

            public TileAccessible(ThumbGrid grid, AccessibleObject parent, int index) { _grid = grid; _parent = parent; _index = index; }

            bool Alive { get { return _index < _grid._items.Count; } }
            public override AccessibleObject Parent { get { return _parent; } }
            public override AccessibleRole Role { get { return AccessibleRole.ListItem; } }
            public override string Name { get { return Alive ? _grid.SpokenName(_index) : null; } set { } }
            public override Rectangle Bounds
            {
                get { return Alive ? _grid.RectangleToScreen(_grid.OnScreen(_grid.Tiles.TileAt(_index))) : Rectangle.Empty; }
            }
            public override AccessibleStates State
            {
                get
                {
                    var s = AccessibleStates.Focusable | AccessibleStates.Selectable;
                    if (_index == _grid._current && _grid.Focused) s |= AccessibleStates.Focused | AccessibleStates.Selected;
                    if (Alive && _grid._items[_index].Marked) s |= AccessibleStates.Checked;
                    if (!Bounds.IntersectsWith(_grid.RectangleToScreen(_grid.ClientRectangle))) s |= AccessibleStates.Offscreen;
                    return s;
                }
            }
            public override string DefaultAction { get { return _grid.Pressed != null ? "Mark" : "Open"; } }
            public override void DoDefaultAction()
            {
                if (!Alive) return;
                _grid.SetCurrent(_index);
                var h = _grid.Pressed;
                if (h != null) h(_index, false);
                else _grid.Open(_index);
            }
            public override AccessibleObject Navigate(AccessibleNavigation direction)
            {
                switch (direction)
                {
                    case AccessibleNavigation.Next: case AccessibleNavigation.Right: return _parent.GetChild(_index + 1);
                    case AccessibleNavigation.Previous: case AccessibleNavigation.Left: return _parent.GetChild(_index - 1);
                }
                return null;
            }
        }
    }
}
