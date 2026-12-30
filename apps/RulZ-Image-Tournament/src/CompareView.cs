using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Linq;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    enum ViewMode { SideBySide, Split, Flip }

    // Draws two images side by side, overlapped with a draggable divider (split), or one at a time in the same spot (flip).
    // Zoom and pan are shared: each image is fitted to its pane, then both are zoomed by the
    // same factor around the same point, measured as a fraction of the image's width and
    // height. That keeps both images showing the same spot relative to their middle.
    sealed class CompareView : Control
    {
        const float MaxZoom = 400f;
        const int DividerGrab = 10;
        const float MaxInfoHeight = 0.45f; // of the view's height
        const int MaxShownChars = 1000; // of one value
        internal const string NamesHiddenNote = "Generation settings are hidden while names are hidden";

        enum DragKind { None, Pan, Divider }

        readonly Timer _settle = new Timer { Interval = 200 };
        Font _bold = Theme.Font(10.5f, FontStyle.Bold);
        Font _small = Theme.Font(9.5f);
        Font _big = Theme.Font(16f);
        Font _banner = Theme.Font(20f, FontStyle.Bold);
        Font _smallBold = Theme.Font(9.5f, FontStyle.Bold);
        bool _comfortable; // the new look: larger text (nothing under 14px) and rounded boxes

        // The images as last drawn, and what they were drawn from (null: with the fast filter, or not finished). Drawing them
        // takes most of a repaint (40 ms in a small window, many times that on a 4K screen), so what only changes on top of
        // them (the "Loading…" pill, the drop hint) is drawn over this copy.
        Bitmap _still;
        object[] _stillOf;

        // The next pair, drawn ahead on a worker thread while this one is looked at: a pick used to wait for that drawing.
        // _plan is that pair; _next holds its picture once _nextTask is done, drawn from _nextOf. The worker only touches
        // _next and the pair's bitmaps. GDI+ throws when two threads use one bitmap, so this thread waits for the worker before
        // it draws from those bitmaps or frees them (Forget), and asks LoadedImage for their sizes, never the bitmaps.
        sealed class NextPair { public LoadedImage Left, Right; public bool ResetView; }
        NextPair _plan;
        Bitmap _next;
        Scene _nextScene;
        object[] _nextOf; // null: not wanted any more, and the worker stops after the image it is at
        Task<bool> _nextTask;

        // The pair (or the champion, with _pairRight null), and which of it is drawn: _left and _right, except in the flip view,
        // where _left is the one of the two that shows and _right is null.
        LoadedImage _pairLeft, _pairRight;
        LoadedImage _left, _right;
        bool _showOther; // the flip view shows the right image
        bool _blind;

        // The boxes with the settings each image was made with. Laid out once (_infoOf says for what) and then only drawn:
        // zooming and panning repaint all the time. They lie over the pictures and are never part of _still.
        sealed class InfoRun { public string Text; public Rectangle At; public bool Bold, Accent, Dim, Wrap; }
        sealed class InfoBox { public Rectangle Bounds; public readonly List<InfoRun> Runs = new List<InfoRun>(); }
        bool _showGeneration;
        List<InfoBox> _infoBoxes;
        object[] _infoOf;
        string _note;
        readonly Timer _noteTimer = new Timer { Interval = 4000 };

        // The flip view keeps the finished picture of its other side too, so going back and forth is at once. It is drawn a
        // moment after this side (_spareTimer), once per pair and view.
        Bitmap _spare;
        object[] _spareOf;
        readonly Timer _spareTimer = new Timer { Interval = 60 };

        string _message = "", _bannerText;
        bool _dropHint, _loading, _fast;
        ViewMode _mode;
        float _zoom = 1f, _split = 0.5f;
        PointF _center = new PointF(0.5f, 0.5f);

        DragKind _drag;
        Point _lastMouse;
        Rectangle _dragPane;
        Size _dragImageSize;

        public CompareView()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
            TabStop = true;
            AccessibleName = "Images to compare";
            // Draw with a fast filter while zooming/panning, then redraw in high quality once it settles.
            _settle.Tick += delegate { _settle.Stop(); _fast = false; Invalidate(); };
            _spareTimer.Tick += delegate { _spareTimer.Stop(); DrawSpare(); };
            _noteTimer.Tick += delegate { ShowNote(null); };
        }

        // Shown above the welcome message.
        public Image Logo { get; set; }

        public ViewMode Mode
        {
            get { return _mode; }
            set { _mode = value; _showOther = false; Arrange(); Invalidate(); }
        }

        // In the flip view: the right image takes the left one's place while this is on.
        public bool ShowOther
        {
            get { return _showOther; }
            set
            {
                if (!IsFlip) value = false;
                if (_showOther == value) return;
                _showOther = value;
                _drag = DragKind.None; // the other image may have another size
                Arrange();
                Invalidate();
            }
        }

        // Hides what tells the images of a pair apart by name or size. A single image (the champion) keeps its label.
        public bool Blind
        {
            get { return _blind; }
            set { if (_blind != value) { _blind = value; Invalidate(); } }
        }

        // Settings boxes on the images; not during a match while names are hidden.
        public bool ShowGeneration
        {
            get { return _showGeneration; }
            set { if (_showGeneration != value) { _showGeneration = value; Invalidate(); } }
        }

        // A short hint over the pictures that goes away by itself; null takes it away.
        public void ShowNote(string text)
        {
            _noteTimer.Stop();
            if (text != null) _noteTimer.Start();
            if (_note == text) return;
            _note = text;
            Invalidate();
        }

        bool IsFlip { get { return _mode == ViewMode.Flip && _pairRight != null; } }

        bool Hidden { get { return _blind && _pairRight != null; } }

        // Which images are drawn, after a new pair or another view.
        void Arrange()
        {
            _left = IsFlip && _showOther ? _pairRight : _pairLeft;
            _right = IsFlip ? null : _pairRight;
            if (!IsFlip) DropSpare();
        }

        public bool DropHint
        {
            get { return _dropHint; }
            set { if (_dropHint != value) { _dropHint = value; Invalidate(); } }
        }

        public bool Loading
        {
            get { return _loading; }
            set { if (_loading != value) { _loading = value; Invalidate(); } }
        }

        // The new look's type: names 16px semibold, details 14px, the welcome text 18px, the banner 24px; the
        // boxes behind them get rounded corners. Off: the old look's sizes.
        public void UseComfortableType(bool on)
        {
            _comfortable = on;
            _bold.Dispose();
            _small.Dispose();
            _big.Dispose();
            _banner.Dispose();
            _smallBold.Dispose();
            _smallBold = on ? Theme.Semibold(10.5f) : Theme.Font(9.5f, FontStyle.Bold);
            _bold = on ? Theme.Semibold(12f) : Theme.Font(10.5f, FontStyle.Bold);
            _small = on ? Theme.Font(10.5f) : Theme.Font(9.5f);
            _big = on ? Theme.Font(13.5f) : Theme.Font(16f);
            _banner = on ? Theme.Display(18f, true) : Theme.Font(20f, FontStyle.Bold);
            Invalidate();
        }

        // Fills an overlay box: square in the old look, rounded in the new one (radius in 96-DPI pixels).
        void FillBox(Graphics g, Brush brush, Rectangle box, float radius)
        {
            if (!_comfortable) { g.FillRectangle(brush, box); return; }
            var old = g.SmoothingMode;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = RoundPaint.Path(box, Math.Min(radius * Dpi, box.Height / 2f))) g.FillPath(brush, path);
            g.SmoothingMode = old;
        }

        public void ShowMessage(string message)
        {
            _pairLeft = _pairRight = null;
            _showOther = false;
            Arrange();
            DropNext();
            DropStill();
            _bannerText = null;
            _infoBoxes = null;
            _infoOf = null;
            ShowNote(null);
            _message = message;
            _loading = false;
            Invalidate();
        }

        public void ShowPair(LoadedImage left, LoadedImage right, bool resetView)
        {
            _pairLeft = left;
            _pairRight = right;
            _showOther = false;
            Arrange();
            _bannerText = null;
            ShowNote(null);
            _loading = false;
            if (resetView) ResetView();
            Invalidate();
        }

        public void ShowSingle(LoadedImage image, string banner, bool resetView)
        {
            _pairLeft = image;
            _pairRight = null;
            _showOther = false;
            Arrange();
            _bannerText = banner;
            ShowNote(null);
            _loading = false;
            if (resetView) ResetView();
            Invalidate();
        }

        // The pair that comes after the one shown, with both images decoded. Drawn ahead once this one is on screen.
        public void Prepare(LoadedImage left, LoadedImage right, bool resetView)
        {
            if (left == null || right == null || left.Bitmap == null || right.Bitmap == null) return;
            _plan = new NextPair { Left = left, Right = right, ResetView = resetView };
            if (_stillOf != null) DrawAhead();
        }

        // The images on screen, for the keyboard's menu; RightImage is null when only one is shown.
        public LoadedImage LeftImage { get { return _left; } }
        public LoadedImage RightImage { get { return IsPair ? _right : null; } }

        // The image drawn under a point, also one that couldn't be opened; null outside any.
        public LoadedImage ImageAt(Point p)
        {
            if (_left == null || !ClientRectangle.Contains(p)) return null;
            if (!IsPair) return _left;
            Rectangle a, b;
            GetPanes(out a, out b);
            return (_mode == ViewMode.Split ? p.X >= DividerX : p.X >= b.X) ? _right : _left;
        }

        // A copy of the whole image that belongs to the caller, on white where it is transparent; null when the image is no
        // longer shown.
        public Bitmap CopyOf(LoadedImage image)
        {
            if (image == null || image != _pairLeft && image != _pairRight || image.Bitmap == null) return null;
            if (_nextScene != null && Uses(_nextScene, image)) StopNext();
            var copy = new Bitmap(image.Size.Width, image.Size.Height, PixelFormat.Format24bppRgb);
            try
            {
                using (var g = Graphics.FromImage(copy))
                {
                    g.Clear(Color.White);
                    g.InterpolationMode = InterpolationMode.NearestNeighbor;
                    g.PixelOffsetMode = PixelOffsetMode.Half;
                    g.DrawImage(image.Bitmap, new Rectangle(Point.Empty, copy.Size), 0, 0, copy.Width, copy.Height, GraphicsUnit.Pixel);
                }
                return copy;
            }
            catch (Exception) { copy.Dispose(); throw; }
        }

        // Called before an image's bitmaps are freed.
        public void Forget(LoadedImage image)
        {
            if (_plan != null && (_plan.Left == image || _plan.Right == image)) DropNext();
        }

        public void ResetView()
        {
            if (_zoom == 1f && _center == new PointF(0.5f, 0.5f)) return;
            _zoom = 1f;
            _center = new PointF(0.5f, 0.5f);
            Invalidate();
        }

        // Keyboard zoom keeps the spot in the middle of each pane where it is. (Zooming at the window's centre
        // drifted right in Side by Side, where that point is the right edge of the left pane.)
        public void ZoomBy(float factor)
        {
            if (_left == null) return;
            float zoom = Math.Max(1f, Math.Min(MaxZoom, _zoom * factor));
            if (zoom == _zoom) return;
            _zoom = zoom;
            if (zoom <= 1f) _center = new PointF(0.5f, 0.5f);
            Interacted();
        }

        bool IsPair { get { return _right != null; } }
        int DividerX { get { return Now().DividerX; } }
        float Dpi { get { return DeviceDpi / 96f; } }

        // What the pictures are drawn from: the images and how they are looked at.
        Scene Now() { return new Scene(_left, _right, _mode, _zoom, _center, _split, ClientSize, DeviceDpi / 96f); }

        void GetPanes(out Rectangle a, out Rectangle b) { Now().GetPanes(out a, out b); }

        RectangleF Place(Size image, Rectangle pane) { return Now().Place(image, pane); }

        // The pane under a point and an image whose geometry drives zoom/pan there.
        bool HitPane(Point p, out Rectangle pane, out Size imageSize)
        {
            Rectangle a, b;
            GetPanes(out a, out b);
            bool right = IsPair && (_mode == ViewMode.Split ? p.X >= DividerX : p.X >= b.X);
            pane = right ? b : a;
            LoadedImage img = right ? _right : _left;
            if (img == null || img.Bitmap == null) img = right ? _left : _right;
            imageSize = img != null && img.Bitmap != null ? img.Size : Size.Empty;
            return !imageSize.IsEmpty && pane.Width > 0 && pane.Height > 0;
        }

        void ZoomAt(Point p, float factor)
        {
            Rectangle pane;
            Size size;
            if (!HitPane(p, out pane, out size)) return;
            float zoom = Math.Max(1f, Math.Min(MaxZoom, _zoom * factor));
            if (zoom == _zoom) return;

            // Keep the image point under the cursor fixed while the scale changes.
            RectangleF r = Place(size, pane);
            float ux = (p.X - r.X) / r.Width, uy = (p.Y - r.Y) / r.Height;
            float w = r.Width * zoom / _zoom, h = r.Height * zoom / _zoom;
            _zoom = zoom;
            _center = zoom <= 1f
                ? new PointF(0.5f, 0.5f)
                : new PointF((pane.X + pane.Width / 2f - (p.X - ux * w)) / w, (pane.Y + pane.Height / 2f - (p.Y - uy * h)) / h);
            ClampCenter();
            Interacted();
        }

        void ClampCenter()
        {
            _center = new PointF(Math.Max(0f, Math.Min(1f, _center.X)), Math.Max(0f, Math.Min(1f, _center.Y)));
        }

        void Interacted()
        {
            _fast = true;
            _settle.Stop();
            _settle.Start();
            Invalidate();
        }

        bool NearDivider(Point p)
        {
            return IsPair && _mode == ViewMode.Split && Math.Abs(p.X - DividerX) <= DividerGrab * Dpi;
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            Focus();
            if (e.Button != MouseButtons.Left) return;
            if (NearDivider(e.Location)) _drag = DragKind.Divider;
            else if (HitPane(e.Location, out _dragPane, out _dragImageSize)) _drag = DragKind.Pan;
            _lastMouse = e.Location;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            if (_drag == DragKind.Divider)
            {
                _split = Math.Max(0f, Math.Min(1f, (float)e.X / Math.Max(1, ClientSize.Width)));
                Interacted(); // the fast filter while dragging, like panning
            }
            else if (_drag == DragKind.Pan)
            {
                RectangleF r = Place(_dragImageSize, _dragPane);
                _center = new PointF(_center.X - (e.X - _lastMouse.X) / r.Width, _center.Y - (e.Y - _lastMouse.Y) / r.Height);
                ClampCenter();
                Interacted();
            }
            else
            {
                Cursor = NearDivider(e.Location) ? Cursors.VSplit : _left != null ? Cursors.Hand : Cursors.Default;
            }
            _lastMouse = e.Location;
        }

        protected override void OnMouseUp(MouseEventArgs e)
        {
            base.OnMouseUp(e);
            _drag = DragKind.None;
        }

        // Losing the mouse mid-drag (Alt+Tab, a window popping up) sends no MouseUp; without this the
        // images would keep panning as the mouse merely moves over them.
        protected override void OnMouseCaptureChanged(EventArgs e)
        {
            base.OnMouseCaptureChanged(e);
            if (!Capture) _drag = DragKind.None;
        }

        // Resizing redraws on every step; use the fast filter until it settles, like zooming and panning.
        protected override void OnResize(EventArgs e)
        {
            base.OnResize(e);
            if (_left != null)
            {
                _fast = true;
                _settle.Stop();
                _settle.Start();
            }
        }

        protected override void OnMouseDoubleClick(MouseEventArgs e)
        {
            base.OnMouseDoubleClick(e);
            if (e.Button == MouseButtons.Left && !NearDivider(e.Location)) ResetView();
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            base.OnMouseWheel(e);
            ZoomAt(e.Location, (float)Math.Pow(1.2, e.Delta / 120.0));
        }

        protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
        protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;

            if (_left == null)
            {
                g.Clear(BackColor);
                DrawMessage(g);
            }
            else
            {
                bool pictures = _left.Bitmap != null || IsPair && _right.Bitmap != null; // not just "Couldn't open this image"
                if (!pictures || !DrawStill(g))
                {
                    g.Clear(BackColor);
                    DrawImages(g);
                }
                Rectangle a, b;
                GetPanes(out a, out b);
                if (!IsPair) DrawLabel(g, _left, a, !IsFlip ? null : _showOther ? "RIGHT" : "LEFT", false);
                else
                {
                    bool split = _mode == ViewMode.Split;
                    if (split) DrawDivider(g, DividerX);
                    DrawLabel(g, _left, a, "LEFT", false);
                    DrawLabel(g, _right, b, "RIGHT", split);
                }
            }

            if (_left != null && _showGeneration && !Hidden) DrawGeneration(g);
            else { _infoBoxes = null; _infoOf = null; }
            if (_bannerText != null) DrawBanner(g);
            if (_note != null) DrawPill(g, _note, _smallBold, Theme.Text, ClientSize.Height - (int)(60 * Dpi));
            if (_loading) DrawPill(g, "Loading…", _bold, Theme.Text, ClientSize.Height / 2);
            if (_dropHint) DrawDropHint(g);
            if (Focused && ShowFocusCues) DrawFocusFrame(g);
            if (_stillOf != null)
            {
                DrawAhead();
                if (IsFlip && !SpareIsReady()) { _spareTimer.Stop(); _spareTimer.Start(); }
            }
        }

        // Filled strips: DrawStill leaves a half-pixel offset on, and a 1px line would land outside the view.
        void DrawFocusFrame(Graphics g)
        {
            int w = ClientSize.Width, h = ClientSize.Height;
            using (var b = new SolidBrush(Theme.BorderStrong))
                g.FillRectangles(b, new[] { new Rectangle(0, 0, w, 1), new Rectangle(0, h - 1, w, 1), new Rectangle(0, 0, 1, h), new Rectangle(w - 1, 0, 1, h) });
        }

        // OnPaint covers all of it.
        protected override void OnPaintBackground(PaintEventArgs e) { }

        void DrawImages(Graphics g)
        {
            WaitForNext();
            var scene = Now();
            foreach (var side in scene.Sides()) scene.Draw(g, side);
            DrawErrors(g, scene);
        }

        void DrawErrors(Graphics g, Scene scene)
        {
            foreach (var side in scene.Sides())
                if (side.Image.Bitmap == null) DrawError(g, side.Image, side.Clip);
        }

        void DrawError(Graphics g, LoadedImage image, Rectangle clip)
        {
            TextRenderer.DrawText(g, "Couldn't open this image" + (Hidden ? "" : "\n\n" + image.FileName + "\n" + image.Error), _bold, clip,
                Theme.ErrorText, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix);
        }

        // Everything the still is drawn from. The palette and the font are for an image that couldn't be opened: its message
        // is part of the picture.
        object[] KeyOf(Scene s)
        {
            return new object[] { s.Left, s.Right, s.Mode, s.Zoom, s.Center, s.Split, s.Size, BackColor, Theme.Current, _bold, _blind };
        }

        static Bitmap NewStill(Size size) { return new Bitmap(size.Width, size.Height, PixelFormat.Format32bppRgb); }

        // Draws the images from _still, which is drawn again first if anything they depend on has changed. False if there
        // is no memory for it.
        bool DrawStill(Graphics g)
        {
            var scene = Now();
            Size size = scene.Size;
            if (size.Width <= 0 || size.Height <= 0) return false;
            var of = KeyOf(scene);
            if (_stillOf == null || !of.SequenceEqual(_stillOf))
            {
                if (IsFlip) SwapSpare(); // it may be the other side's picture; and this side's is kept
                if (_stillOf == null || !of.SequenceEqual(_stillOf))
                {
                    _stillOf = null; // not valid until it is drawn
                    if (!TakeNext(of))
                    {
                        if (_still == null || _still.Size != size)
                        {
                            DropStill();
                            try { _still = NewStill(size); }
                            catch (ArgumentException) { return false; }
                        }
                        if (_fast)
                        {
                            WaitForNext();
                            scene.DrawFast(_still, BackColor);
                            using (var s = Graphics.FromImage(_still)) DrawErrors(s, scene);
                        }
                        else using (var s = Graphics.FromImage(_still))
                        {
                            s.Clear(BackColor);
                            DrawImages(s);
                        }
                    }
                    if (!_fast) _stillOf = of;
                }
            }
            g.CompositingMode = CompositingMode.SourceCopy;
            g.InterpolationMode = InterpolationMode.NearestNeighbor;
            g.PixelOffsetMode = PixelOffsetMode.Half; // also for the shapes drawn over the images
            g.DrawImage(_still, ClientRectangle, 0, 0, size.Width, size.Height, GraphicsUnit.Pixel);
            g.CompositingMode = CompositingMode.SourceOver;
            return true;
        }

        void SwapSpare()
        {
            Bitmap picture = _still;
            object[] of = _stillOf;
            _still = _spare;
            _stillOf = _spareOf;
            _spare = picture;
            _spareOf = of;
        }

        void DropSpare()
        {
            _spareTimer.Stop();
            if (_spare != null) _spare.Dispose();
            _spare = null;
            _spareOf = null;
        }

        // The other side of the flip view, as it is looked at now.
        Scene OtherSide() { return new Scene(_showOther ? _pairLeft : _pairRight, null, _mode, _zoom, _center, _split, ClientSize, DeviceDpi / 96f); }

        bool SpareIsReady() { return _spareOf != null && KeyOf(OtherSide()).SequenceEqual(_spareOf); }

        void DrawSpare()
        {
            if (!IsFlip || _fast || _stillOf == null || SpareIsReady()) return;
            var scene = OtherSide();
            if (scene.Size.Width <= 0 || scene.Size.Height <= 0) return;
            if (_nextScene != null && Uses(_nextScene, scene.Left)) StopNext();
            _spareOf = null;
            if (_spare == null || _spare.Size != scene.Size)
            {
                if (_spare != null) _spare.Dispose();
                _spare = null;
                try { _spare = NewStill(scene.Size); }
                catch (ArgumentException) { return; } // no memory: it is drawn when it is asked for
            }
            using (var g = Graphics.FromImage(_spare))
            {
                g.Clear(BackColor);
                foreach (var side in scene.Sides()) scene.Draw(g, side);
                DrawErrors(g, scene);
            }
            _spareOf = KeyOf(scene);
        }

        void DropStill()
        {
            if (_still != null) _still.Dispose();
            _still = null;
            _stillOf = null;
        }

        // ---------- Drawing the next pair ahead ----------

        // Starts drawing the planned pair as it will be shown, unless that is done or under way.
        void DrawAhead()
        {
            if (_plan == null || _fast || _left == null || _plan.Left == _pairLeft || _plan.Left == _pairRight || _plan.Right == _pairLeft || _plan.Right == _pairRight) return;
            bool reset = _plan.ResetView;
            var scene = new Scene(_plan.Left, _mode == ViewMode.Flip ? null : _plan.Right, _mode, reset ? 1f : _zoom, reset ? new PointF(0.5f, 0.5f) : _center, _split, ClientSize, DeviceDpi / 96f);
            var of = KeyOf(scene);
            if (_nextOf != null && of.SequenceEqual(_nextOf)) return;
            StopNext();
            if (scene.Size.Width <= 0 || scene.Size.Height <= 0) return;
            if (_next == null || _next.Size != scene.Size)
            {
                if (_next != null) _next.Dispose();
                _next = null;
                try { _next = NewStill(scene.Size); }
                catch (ArgumentException) { return; }
            }
            _nextOf = of;
            _nextScene = scene;
            Bitmap next = _next;
            Color back = BackColor;
            _nextTask = Task.Run(() =>
            {
                try
                {
                    using (var g = Graphics.FromImage(next))
                    {
                        g.Clear(back);
                        foreach (var side in scene.Sides())
                        {
                            if (System.Threading.Volatile.Read(ref _nextOf) != of) return false;
                            scene.Draw(g, side);
                        }
                    }
                    return true;
                }
                catch (Exception) { return false; } // e.g. no memory: the pair is drawn when it is shown
            });
        }

        void StopNext()
        {
            System.Threading.Volatile.Write(ref _nextOf, null);
            if (_nextTask != null) _nextTask.Wait();
            _nextTask = null;
            _nextScene = null;
        }

        // Before drawing from the shown images' bitmaps. They are the worker's only when its pair was shown before it was done
        // and is looked at differently than it expected.
        void WaitForNext()
        {
            if (_nextScene != null && (Uses(_nextScene, _left) || Uses(_nextScene, _right))) StopNext();
        }

        static bool Uses(Scene scene, LoadedImage image) { return image != null && (scene.Left == image || scene.Right == image); }

        // Makes the picture drawn ahead the still, if it is of exactly this.
        bool TakeNext(object[] of)
        {
            if (_nextOf == null || !of.SequenceEqual(_nextOf)) return false;
            bool drawn = _nextTask.Result; // waits for the rest of it if need be, which is never longer than starting over
            // The other bitmap is let go, not kept for drawing ahead again: often nothing more is prepared (the last
            // match, the champion), and it is as big as the window.
            if (drawn) { DropStill(); _still = _next; }
            else _next.Dispose();
            _next = null;
            _nextOf = null;
            _nextTask = null;
            _nextScene = null;
            _plan = null;
            return drawn;
        }

        void DropNext()
        {
            StopNext();
            _plan = null;
            if (_next != null) _next.Dispose();
            _next = null;
        }

        void DrawLabel(Graphics g, LoadedImage image, Rectangle pane, string side, bool alignRight)
        {
            if (pane.Width < 60) return;
            string title = side == null ? image.FileName : Hidden ? side : side + "  ·  " + image.FileName;
            string info = image.Bitmap == null || Hidden ? "" : string.Format("{0} × {1}   ·   {2}   ·   {3:0}%",
                image.Size.Width, image.Size.Height, FormatBytes(image.FileSize),
                100 * Scene.FitScale(image.Size, pane) * _zoom);

            var flags = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding;
            Size s1 = TextRenderer.MeasureText(g, title, _bold, Size.Empty, flags);
            Size s2 = TextRenderer.MeasureText(g, info, _small, Size.Empty, flags);
            flags |= TextFormatFlags.EndEllipsis;
            int pad = (int)(8 * Dpi), margin = (int)(10 * Dpi);
            int w = Math.Min(Math.Max(s1.Width, s2.Width) + 2 * pad, (IsPair && _mode == ViewMode.Split ? pane.Width / 2 : pane.Width) - 2 * margin);
            int h = s1.Height + (Hidden ? 0 : s2.Height) + 2 * pad;
            int x = alignRight ? pane.Right - margin - w : pane.X + margin;
            var box = new Rectangle(x, pane.Y + margin, w, h);

            using (var bg = new SolidBrush(Theme.Overlay(Theme.IsLight ? 215 : 190))) FillBox(g, bg, box, 10);
            if (alignRight) flags |= TextFormatFlags.Right;
            TextRenderer.DrawText(g, title, _bold, new Rectangle(x + pad, box.Y + pad, w - 2 * pad, s1.Height), side == null ? Theme.Text : Theme.AccentText, flags);
            TextRenderer.DrawText(g, info, _small, new Rectangle(x + pad, box.Y + pad + s1.Height, w - 2 * pad, s2.Height), Theme.Dim, flags);
        }

        // ---------- Generation settings ----------

        void DrawGeneration(Graphics g)
        {
            var of = new object[] { _pairLeft, _pairRight, _left, _mode, ClientSize, _comfortable, _smallBold, DeviceDpi, _bannerText };
            if (_infoOf == null || !of.SequenceEqual(_infoOf))
            {
                _infoBoxes = LayOutGeneration();
                _infoOf = of;
            }
            foreach (var box in _infoBoxes)
            {
                using (var bg = new SolidBrush(Theme.Overlay(Theme.IsLight ? 215 : 190))) FillBox(g, bg, box.Bounds, 10);
                foreach (var run in box.Runs)
                    TextRenderer.DrawText(g, run.Text, run.Bold ? _smallBold : _small, run.At,
                        run.Accent ? Theme.AccentText : run.Dim ? Theme.Dim : Theme.Text,
                        run.Wrap ? InfoWrap | TextFormatFlags.EndEllipsis : InfoLine | TextFormatFlags.EndEllipsis);
            }
        }

        const TextFormatFlags InfoLine = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding;
        const TextFormatFlags InfoWrap = TextFormatFlags.NoPrefix | TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl | TextFormatFlags.NoPadding;

        static bool HasSettings(LoadedImage image) { return image.Generation != null && image.Generation.Problem == null; }

        static string NoSettingsText(LoadedImage image)
        {
            if (!image.IsPngFile) return "Settings are read from PNG files only";
            return image.Generation != null ? "Settings: " + image.Generation.Problem : "No generation settings in this file";
        }

        static string OneLine(string text) { return text.Replace("\r\n", " ").Replace('\r', ' ').Replace('\n', ' ').Replace('\t', ' '); }

        static string Cut(string text) { return text.Length <= MaxShownChars ? text : text.Substring(0, MaxShownChars) + "…"; }

        static int TextWidth(string text, Font font) { return TextRenderer.MeasureText(text, font, Size.Empty, InfoLine).Width; }

        // One box per image on screen. Both have the same rows, of the same height, so the lines stand side by side.
        List<InfoBox> LayOutGeneration()
        {
            var boxes = new List<InfoBox>();
            bool single = _pairRight == null;
            var images = new List<LoadedImage> { _left };
            if (IsPair) images.Add(_right);

            GenerationInfo a = HasSettings(_pairLeft) ? _pairLeft.Generation : null;
            GenerationInfo b = !single && HasSettings(_pairRight) ? _pairRight.Generation : null;
            var rows = GenerationInfo.Compare(a, b);
            bool compare = a != null && b != null; // nothing differs from an image that says nothing

            int pad = (int)(8 * Dpi), margin = (int)(10 * Dpi), gap = (int)(8 * Dpi);
            int regular = TextRenderer.MeasureText("Ag", _small, Size.Empty, InfoLine).Height;
            int bold = TextRenderer.MeasureText("Ag", _smallBold, Size.Empty, InfoLine).Height;
            int line = Math.Max(regular, bold);
            // Below the name labels, which are at most this high.
            int labelBottom = margin + TextRenderer.MeasureText("Ag", _bold, Size.Empty, InfoLine).Height + regular + 2 * pad;
            int bannerTop = int.MaxValue, bannerLeft = 0, bannerRight = 0;
            if (_bannerText != null)
            {
                Rectangle pill = PillBounds(_bannerText, _banner, ClientSize.Height - (int)(60 * Dpi));
                bannerTop = pill.Top;
                bannerLeft = pill.Left;
                bannerRight = pill.Right;
            }

            Rectangle paneA, paneB;
            GetPanes(out paneA, out paneB);
            bool sideBySide = IsPair && _mode == ViewMode.SideBySide;
            int maxW = (sideBySide ? Math.Min(paneA.Width, paneB.Width) : ClientSize.Width / 2) - 2 * margin;

            // The columns: a mark for a different line, the label, the value.
            int mark = TextWidth("≠ ", _smallBold);
            int labelW = 0, valueW = 0;
            foreach (var row in rows)
            {
                labelW = Math.Max(labelW, TextWidth(row.Key, _smallBold));
                for (int i = 0; i < 2; i++) valueW = Math.Max(valueW, TextWidth(Cut(OneLine(row.Value[i])), _small));
            }
            int valueX = pad + mark + labelW + gap;
            valueW = Math.Min(valueW + gap, maxW - valueX - pad);

            // The room above the margin, or above the champion's banner where the box would reach under it.
            int bottom = ClientSize.Height - margin;
            int widest = rows.Count > 0 ? valueX + valueW + pad : 0;
            foreach (var image in images)
                if (!HasSettings(image)) widest = Math.Max(widest, TextWidth(NoSettingsText(image), _small) + 2 * pad);
            if (bannerTop != int.MaxValue && margin + Math.Min(maxW, widest) > bannerLeft && margin < bannerRight)
                bottom = bannerTop - margin;
            int maxH = Math.Min((int)(ClientSize.Height * MaxInfoHeight), bottom - labelBottom - margin);

            // How many lines each row takes on both sides, until the box is full.
            var lines = new List<int>();
            int height = 2 * pad;
            if (valueW >= (int)(40 * Dpi))
                foreach (var row in rows)
                {
                    int n = 1;
                    if (row.Key == "Prompt")
                        for (int i = 0; i < 2; i++)
                        {
                            string shown = Excerpt(row.Value[i], row.Value[1 - i], valueW, 3);
                            int high = TextRenderer.MeasureText(shown, _small, new Size(valueW, int.MaxValue), InfoWrap).Height;
                            n = Math.Max(n, Math.Min(3, (high + regular - 1) / Math.Max(1, regular)));
                        }
                    n = Math.Min(n, (maxH - height) / Math.Max(1, line));
                    if (n < 1) break;
                    lines.Add(n);
                    height += n * line;
                }

            for (int side = 0; side < images.Count; side++)
            {
                LoadedImage image = images[side];
                if (image.Bitmap == null) continue; // the pane says it couldn't be opened
                int value = image == _pairLeft ? 0 : 1;
                var box = new InfoBox();
                string message = HasSettings(image) ? null : NoSettingsText(image);
                int w, h;
                if (message != null)
                {
                    w = Math.Min(maxW, TextWidth(message, _small) + 2 * pad);
                    h = line + 2 * pad;
                }
                else
                {
                    w = valueX + valueW + pad;
                    h = height;
                    if (lines.Count == 0) continue;
                }
                if (w <= 2 * pad || h > bottom - labelBottom) continue;

                Rectangle pane = side == 0 ? paneA : paneB;
                int x = !IsPair || side == 0 ? pane.X + margin : sideBySide ? pane.X + margin : ClientSize.Width - margin - w;
                box.Bounds = new Rectangle(x, bottom - h, w, h);

                int y = box.Bounds.Y + pad;
                if (message != null)
                    box.Runs.Add(new InfoRun { Text = message, At = new Rectangle(x + pad, y, w - 2 * pad, line), Dim = true });
                else
                    for (int r = 0; r < lines.Count; r++)
                    {
                        string mine = rows[r].Value[value], other = single ? "" : rows[r].Value[1 - value];
                        bool different = compare && rows[r].Value[2].Length > 0;
                        if (different) box.Runs.Add(new InfoRun { Text = "≠", At = new Rectangle(x + pad, y, mark, line), Bold = true, Accent = true });
                        box.Runs.Add(new InfoRun { Text = rows[r].Key, At = new Rectangle(x + pad + mark, y, labelW, line), Bold = different, Accent = different, Dim = !different });
                        bool prompt = rows[r].Key == "Prompt";
                        string text = mine.Length == 0 ? "–"
                            : prompt ? Excerpt(mine, other, valueW, lines[r])
                            : different && TextWidth(Cut(OneLine(mine)), _small) > valueW ? Excerpt(mine, other, valueW, 1)
                            : Cut(OneLine(mine));
                        box.Runs.Add(new InfoRun { Text = text, At = new Rectangle(x + valueX, y, valueW, lines[r] * line), Wrap = prompt && lines[r] > 1 });
                        y += lines[r] * line;
                    }
                boxes.Add(box);
            }
            return boxes;
        }

        // The part of a long value around where it first differs from the other, short enough for that many lines.
        string Excerpt(string mine, string other, int width, int lines)
        {
            if (mine.Length == 0) return "–";
            mine = OneLine(mine);
            bool fits = mine.Length <= MaxShownChars && (lines == 1 ? TextWidth(mine, _small) <= width
                : TextRenderer.MeasureText(mine, _small, new Size(width, int.MaxValue), InfoWrap).Height <= lines * TextRenderer.MeasureText("Ag", _small, Size.Empty, InfoLine).Height);
            if (fits) return mine;
            int perLine = Math.Max(8, width / Math.Max(1, TextWidth("abcdefghij", _small) / 10));
            int length = Math.Min(MaxShownChars, lines > 1 ? perLine * lines * 4 / 5 : perLine * 3 / 4);
            return GenerationInfo.FirstDifference(mine, OneLine(other), length);
        }

        void DrawDivider(Graphics g, int x)
        {
            int h = ClientSize.Height, cy = h / 2, r = (int)(16 * Dpi), t = (int)(6 * Dpi);
            using (var shadow = new Pen(Color.FromArgb(140, 0, 0, 0), 4 * Dpi)) g.DrawLine(shadow, x, 0, x, h);
            using (var line = new Pen(Theme.Accent, 2 * Dpi)) g.DrawLine(line, x, 0, x, h);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (var fill = new SolidBrush(Theme.Accent)) g.FillEllipse(fill, x - r, cy - r, 2 * r, 2 * r);
            using (var arrow = new SolidBrush(Theme.OnAccent))
            {
                int gap = (int)(2 * Dpi);
                g.FillPolygon(arrow, new[] { new Point(x - gap, cy - t), new Point(x - gap, cy + t), new Point(x - gap - t, cy) });
                g.FillPolygon(arrow, new[] { new Point(x + gap, cy - t), new Point(x + gap, cy + t), new Point(x + gap + t, cy) });
            }
            g.SmoothingMode = SmoothingMode.None;
        }

        void DrawMessage(Graphics g)
        {
            Rectangle r = ClientRectangle;
            int w = Math.Min(r.Width - 40, (int)(620 * Dpi)), h = Math.Min(r.Height - 40, (int)(260 * Dpi));
            if (w <= 0 || h <= 0) return;

            // The logo sits above the drop box when there's room for both.
            int logoW = 0, logoH = 0, gap = (int)(36 * Dpi);
            if (Logo != null)
            {
                logoW = Math.Min(w * 7 / 10, (int)(440 * Dpi));
                logoH = logoW * Logo.Height / Logo.Width;
                if (logoH + gap + h > r.Height - 40) logoH = 0;
            }
            int top = r.Y + (r.Height - h - (logoH > 0 ? logoH + gap : 0)) / 2;
            if (logoH > 0)
            {
                g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                g.DrawImage(Logo, new Rectangle(r.X + (r.Width - logoW) / 2, top, logoW, logoH));
                top += logoH + gap;
            }

            var box = new Rectangle(r.X + (r.Width - w) / 2, top, w, h);
            using (var pen = new Pen(_comfortable ? Theme.BorderStrong : Theme.Border, 2 * Dpi) { DashStyle = DashStyle.Dash })
            {
                if (!_comfortable) g.DrawRectangle(pen, box);
                else
                {
                    g.SmoothingMode = SmoothingMode.AntiAlias;
                    using (var path = RoundPaint.Path(box, 16 * Dpi)) g.DrawPath(pen, path);
                    g.SmoothingMode = SmoothingMode.None;
                }
            }
            TextRenderer.DrawText(g, _message, _big, box, Theme.Dim,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix);
        }

        void DrawBanner(Graphics g)
        {
            DrawPill(g, _bannerText, _banner, Theme.AccentText, ClientSize.Height - (int)(60 * Dpi));
        }

        Rectangle PillBounds(string text, Font font, int centerY)
        {
            Size s = TextRenderer.MeasureText(text, font);
            int padX = (int)(24 * Dpi), padY = (int)(10 * Dpi);
            return new Rectangle((ClientSize.Width - s.Width) / 2 - padX, centerY - s.Height / 2 - padY, s.Width + 2 * padX, s.Height + 2 * padY);
        }

        void DrawPill(Graphics g, string text, Font font, Color color, int centerY)
        {
            var box = PillBounds(text, font, centerY);
            using (var bg = new SolidBrush(Theme.Overlay(Theme.IsLight ? 230 : 210))) FillBox(g, bg, box, 999);
            TextRenderer.DrawText(g, text, font, box, color, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix);
        }

        void DrawDropHint(Graphics g)
        {
            Rectangle r = ClientRectangle;
            using (var bg = new SolidBrush(Theme.Overlay(Theme.IsLight ? 170 : 150))) g.FillRectangle(bg, r);
            int m = (int)(16 * Dpi);
            using (var pen = new Pen(Theme.Accent, 3 * Dpi) { DashStyle = DashStyle.Dash })
                g.DrawRectangle(pen, r.X + m, r.Y + m, r.Width - 2 * m, r.Height - 2 * m);
            TextRenderer.DrawText(g, "Drop to add images", _banner, r, Theme.AccentText,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
        }

        static string FormatBytes(long bytes)
        {
            if (bytes >= 1L << 20) return (bytes / (double)(1L << 20)).ToString("0.0") + " MB";
            if (bytes >= 1L << 10) return (bytes / (double)(1L << 10)).ToString("0") + " KB";
            return bytes + " B";
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _settle.Dispose();
                DropSpare();
                _spareTimer.Dispose();
                _noteTimer.Dispose();
                _smallBold.Dispose();
                DropNext();
                DropStill();
                _bold.Dispose();
                _small.Dispose();
                _big.Dispose();
                _banner.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
