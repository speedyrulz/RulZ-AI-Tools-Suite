using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    enum ViewMode { SideBySide, Split }

    // Draws two images side by side, or overlapped with a draggable divider (split).
    // Zoom and pan are shared: each image is fitted to its pane, then both are zoomed by the
    // same factor around the same point, measured as a fraction of the image's width and
    // height. That keeps both images showing the same spot relative to their middle.
    sealed class CompareView : Control
    {
        const float MaxZoom = 400f;
        const int DividerGrab = 10;

        enum DragKind { None, Pan, Divider }

        readonly Timer _settle = new Timer { Interval = 200 };
        Font _bold = Theme.Font(10.5f, FontStyle.Bold);
        Font _small = Theme.Font(9.5f);
        Font _big = Theme.Font(16f);
        Font _banner = Theme.Font(20f, FontStyle.Bold);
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

        LoadedImage _left, _right;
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
            // Draw with a fast filter while zooming/panning, then redraw in high quality once it settles.
            _settle.Tick += delegate { _settle.Stop(); _fast = false; Invalidate(); };
        }

        // Shown above the welcome message.
        public Image Logo { get; set; }

        public ViewMode Mode
        {
            get { return _mode; }
            set { _mode = value; Invalidate(); }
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
            _left = _right = null;
            DropNext();
            DropStill();
            _bannerText = null;
            _message = message;
            _loading = false;
            Invalidate();
        }

        public void ShowPair(LoadedImage left, LoadedImage right, bool resetView)
        {
            _left = left;
            _right = right;
            _bannerText = null;
            _loading = false;
            if (resetView) ResetView();
            Invalidate();
        }

        public void ShowSingle(LoadedImage image, string banner, bool resetView)
        {
            _left = image;
            _right = null;
            _bannerText = banner;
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
                if (!IsPair) DrawLabel(g, _left, a, null, false);
                else
                {
                    bool split = _mode == ViewMode.Split;
                    if (split) DrawDivider(g, DividerX);
                    DrawLabel(g, _left, a, "LEFT", false);
                    DrawLabel(g, _right, b, "RIGHT", split);
                }
            }

            if (_bannerText != null) DrawBanner(g);
            if (_loading) DrawPill(g, "Loading…", _bold, Theme.Text, ClientSize.Height / 2);
            if (_dropHint) DrawDropHint(g);
            if (_stillOf != null) DrawAhead();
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
            TextRenderer.DrawText(g, "Couldn't open this image\n\n" + image.FileName + "\n" + image.Error, _bold, clip,
                Theme.ErrorText, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix);
        }

        // Everything the still is drawn from. The palette and the font are for an image that couldn't be opened: its message
        // is part of the picture.
        object[] KeyOf(Scene s)
        {
            return new object[] { s.Left, s.Right, s.Mode, s.Zoom, s.Center, s.Split, s.Size, BackColor, Theme.Current, _bold };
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
            Copy(_still, g, ClientRectangle);
            g.PixelOffsetMode = PixelOffsetMode.Half; // for the shapes drawn over the images
            return true;
        }

        void DropStill()
        {
            if (_still != null) _still.Dispose();
            _still = null;
            _stillOf = null;
        }

        // Copies the still to the screen's buffer with GDI, several times faster than GDI+ (4K: 62 ms there, measured).
        static void Copy(Bitmap still, Graphics g, Rectangle to)
        {
            var bits = still.LockBits(new Rectangle(Point.Empty, still.Size), ImageLockMode.ReadOnly, PixelFormat.Format32bppRgb);
            int lines;
            try
            {
                var info = new BitmapInfo { Size = 40, Width = still.Width, Height = -still.Height, Planes = 1, BitCount = 32 };
                IntPtr hdc = g.GetHdc();
                try { lines = SetDIBitsToDevice(hdc, to.X, to.Y, (uint)still.Width, (uint)still.Height, 0, 0, 0, (uint)still.Height, bits.Scan0, ref info, 0); }
                finally { g.ReleaseHdc(hdc); }
            }
            finally { still.UnlockBits(bits); }
            if (lines > 0) return;
            g.CompositingMode = CompositingMode.SourceCopy;
            g.InterpolationMode = InterpolationMode.NearestNeighbor;
            g.PixelOffsetMode = PixelOffsetMode.Half;
            g.DrawImage(still, to, 0, 0, still.Width, still.Height, GraphicsUnit.Pixel);
            g.CompositingMode = CompositingMode.SourceOver;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct BitmapInfo
        {
            public int Size, Width, Height;
            public short Planes, BitCount;
            public int Compression, SizeImage, XPerMeter, YPerMeter, Used, Important, Colors;
        }

        [DllImport("gdi32.dll")]
        static extern int SetDIBitsToDevice(IntPtr hdc, int x, int y, uint w, uint h, int srcX, int srcY, uint startLine, uint lines,
            IntPtr bits, ref BitmapInfo info, uint usage);

        // ---------- Drawing the next pair ahead ----------

        // Starts drawing the planned pair as it will be shown, unless that is done or under way.
        void DrawAhead()
        {
            if (_plan == null || _fast || _left == null || _plan.Left == _left || _plan.Left == _right || _plan.Right == _left || _plan.Right == _right) return;
            bool reset = _plan.ResetView;
            var scene = new Scene(_plan.Left, _plan.Right, _mode, reset ? 1f : _zoom, reset ? new PointF(0.5f, 0.5f) : _center, _split, ClientSize, DeviceDpi / 96f);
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
            Bitmap old = _still;
            if (drawn) { _still = _next; _next = old; }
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
            string title = side == null ? image.FileName : side + "  ·  " + image.FileName;
            string info = image.Bitmap == null ? "" : string.Format("{0} × {1}   ·   {2}   ·   {3:0}%",
                image.Size.Width, image.Size.Height, FormatBytes(image.FileSize),
                100 * Scene.FitScale(image.Size, pane) * _zoom);

            var flags = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.NoPadding;
            Size s1 = TextRenderer.MeasureText(g, title, _bold, Size.Empty, flags);
            Size s2 = TextRenderer.MeasureText(g, info, _small, Size.Empty, flags);
            flags |= TextFormatFlags.EndEllipsis;
            int pad = (int)(8 * Dpi), margin = (int)(10 * Dpi);
            int w = Math.Min(Math.Max(s1.Width, s2.Width) + 2 * pad, (IsPair && _mode == ViewMode.Split ? pane.Width / 2 : pane.Width) - 2 * margin);
            int h = s1.Height + s2.Height + 2 * pad;
            int x = alignRight ? pane.Right - margin - w : pane.X + margin;
            var box = new Rectangle(x, pane.Y + margin, w, h);

            using (var bg = new SolidBrush(Theme.Overlay(Theme.IsLight ? 215 : 190))) FillBox(g, bg, box, 10);
            if (alignRight) flags |= TextFormatFlags.Right;
            TextRenderer.DrawText(g, title, _bold, new Rectangle(x + pad, box.Y + pad, w - 2 * pad, s1.Height), side == null ? Theme.Text : Theme.AccentText, flags);
            TextRenderer.DrawText(g, info, _small, new Rectangle(x + pad, box.Y + pad + s1.Height, w - 2 * pad, s2.Height), Theme.Dim, flags);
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

        void DrawPill(Graphics g, string text, Font font, Color color, int centerY)
        {
            Size s = TextRenderer.MeasureText(g, text, font);
            int padX = (int)(24 * Dpi), padY = (int)(10 * Dpi);
            var box = new Rectangle((ClientSize.Width - s.Width) / 2 - padX, centerY - s.Height / 2 - padY, s.Width + 2 * padX, s.Height + 2 * padY);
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
