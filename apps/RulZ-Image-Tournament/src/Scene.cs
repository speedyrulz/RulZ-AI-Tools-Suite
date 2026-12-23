using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Threading.Tasks;

namespace RulZ.ImageTournament
{
    // One or two images as CompareView shows them: the view, zoom, position and size. It never changes, so a worker thread can
    // draw one while the window moves on. Draw is the high-quality drawing; DrawFast is for while something moves.
    sealed class Scene
    {
        public readonly LoadedImage Left, Right;
        public readonly ViewMode Mode;
        public readonly float Zoom, Split;
        public readonly PointF Center;
        public readonly Size Size;
        readonly float _dpi;

        public Scene(LoadedImage left, LoadedImage right, ViewMode mode, float zoom, PointF center, float split, Size size, float dpi)
        {
            Left = left;
            Right = right;
            Mode = mode;
            Zoom = zoom;
            Center = center;
            Split = split;
            Size = size;
            _dpi = dpi;
        }

        public int DividerX { get { return (int)Math.Round(Split * Size.Width); } }

        public void GetPanes(out Rectangle a, out Rectangle b)
        {
            var r = new Rectangle(Point.Empty, Size);
            if (Right == null || Mode == ViewMode.Split) { a = b = r; return; }
            int gap = (int)(6 * _dpi), half = (r.Width - gap) / 2;
            a = new Rectangle(r.X, r.Y, half, r.Height);
            b = new Rectangle(r.X + half + gap, r.Y, r.Width - half - gap, r.Height);
        }

        public static float FitScale(Size image, Rectangle pane)
        {
            return Math.Min((float)pane.Width / image.Width, (float)pane.Height / image.Height);
        }

        // Where the whole image lands on screen for the current zoom and pan.
        public RectangleF Place(Size image, Rectangle pane)
        {
            float s = FitScale(image, pane) * Zoom;
            float w = image.Width * s, h = image.Height * s;
            return new RectangleF(pane.X + pane.Width / 2f - Center.X * w, pane.Y + pane.Height / 2f - Center.Y * h, w, h);
        }

        public struct Side
        {
            public LoadedImage Image;
            public Rectangle Pane, Clip; // it is fitted to Pane and drawn inside Clip
        }

        public List<Side> Sides()
        {
            Rectangle a, b;
            GetPanes(out a, out b);
            bool split = Right != null && Mode == ViewMode.Split;
            var sides = new List<Side>();
            if (Left != null) sides.Add(new Side { Image = Left, Pane = a, Clip = split ? new Rectangle(a.X, a.Y, DividerX - a.X, a.Height) : a });
            if (Right != null) sides.Add(new Side { Image = Right, Pane = b, Clip = split ? new Rectangle(DividerX, b.Y, b.Right - DividerX, b.Height) : b });
            sides.RemoveAll(s => s.Clip.Width <= 0 || s.Clip.Height <= 0 || s.Pane.Width <= 0 || s.Pane.Height <= 0);
            return sides;
        }

        // The smallest pre-shrunk copy that is still at least as wide as the image appears on screen.
        static int MipFor(LoadedImage image, float width)
        {
            int mip = 0;
            while (mip + 1 < image.Sizes.Count && width <= image.Sizes[mip + 1].Width) mip++;
            return mip;
        }

        // Crisp, true pixels once zoomed well past 100%.
        static bool Crisp(LoadedImage image, RectangleF dest) { return dest.Width / image.Size.Width >= 3f; }

        // Draws one side in high quality. An image that couldn't be opened is left to the caller.
        public void Draw(Graphics g, Side side)
        {
            LoadedImage image = side.Image;
            if (image.Bitmap == null) return;
            RectangleF dest = Place(image.Size, side.Pane);
            RectangleF visible = RectangleF.Intersect(dest, side.Clip);
            if (visible.Width <= 0 || visible.Height <= 0) return;
            Bitmap src = image.Mips[MipFor(image, dest.Width)];

            // Only draw the visible part of the source; this is what keeps deep zoom fast.
            float sx = dest.Width / src.Width, sy = dest.Height / src.Height;
            int x0 = Math.Max(0, (int)Math.Floor((visible.Left - dest.X) / sx) - 1);
            int y0 = Math.Max(0, (int)Math.Floor((visible.Top - dest.Y) / sy) - 1);
            int x1 = Math.Min(src.Width, (int)Math.Ceiling((visible.Right - dest.X) / sx) + 1);
            int y1 = Math.Min(src.Height, (int)Math.Ceiling((visible.Bottom - dest.Y) / sy) + 1);
            var corners = new[]
            {
                new PointF(dest.X + x0 * sx, dest.Y + y0 * sy),
                new PointF(dest.X + x1 * sx, dest.Y + y0 * sy),
                new PointF(dest.X + x0 * sx, dest.Y + y1 * sy),
            };
            g.SetClip(side.Clip);
            g.InterpolationMode = Crisp(image, dest) ? InterpolationMode.NearestNeighbor : InterpolationMode.HighQualityBicubic;
            g.PixelOffsetMode = PixelOffsetMode.Half;
            // The clamp keeps the image's outer edge from fading. It takes no extra time with this filter (measured).
            using (var clamp = new ImageAttributes())
            {
                clamp.SetWrapMode(WrapMode.TileFlipXY);
                g.DrawImage(src, corners, new RectangleF(x0, y0, x1 - x0, y1 - y0), GraphicsUnit.Pixel, clamp);
            }
            g.ResetClip();
        }

        // Draws the images quickly into a 32-bit bitmap of this Size, for each step of zooming, panning, dragging or resizing.
        // GDI+ has no quick filter to offer: its bilinear one took longer than the high-quality one (a 4K view: 390 and
        // 250 ms), and it draws only one thing at a time however many threads ask. This one is bilinear too, on all processors.
        public void DrawFast(Bitmap to, Color back)
        {
            using (var g = Graphics.FromImage(to)) g.Clear(back);
            var bits = to.LockBits(new Rectangle(Point.Empty, Size), ImageLockMode.ReadWrite, PixelFormat.Format32bppRgb);
            try { foreach (var side in Sides()) DrawFast(bits, side, (uint)back.ToArgb()); }
            finally { to.UnlockBits(bits); }
        }

        void DrawFast(BitmapData to, Side side, uint back)
        {
            LoadedImage image = side.Image;
            if (image.Bitmap == null) return;
            RectangleF dest = Place(image.Size, side.Pane);
            RectangleF visible = RectangleF.Intersect(dest, side.Clip);
            // The pixels whose middle is on the image.
            int left = (int)Math.Ceiling(visible.Left - 0.5f), right = (int)Math.Ceiling(visible.Right - 0.5f);
            int top = (int)Math.Ceiling(visible.Top - 0.5f), bottom = (int)Math.Ceiling(visible.Bottom - 0.5f);
            if (right <= left || bottom <= top) return;
            Bitmap src = image.Mips[MipFor(image, dest.Width)];
            bool crisp = Crisp(image, dest);
            int[] xs, xw, ys, yw;
            Steps(left, right, dest.X, dest.Width, src.Width, crisp, out xs, out xw);
            Steps(top, bottom, dest.Y, dest.Height, src.Height, crisp, out ys, out yw);
            var from = src.LockBits(new Rectangle(Point.Empty, src.Size), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb);
            try
            {
                IntPtr source = from.Scan0, target = to.Scan0;
                int ss = from.Stride, ts = to.Stride, lastX = src.Width - 1, lastY = src.Height - 1, rows = bottom - top;
                int parts = Math.Min(rows, Environment.ProcessorCount);
                Parallel.For(0, parts, i =>
                {
                    int end = (int)((long)rows * (i + 1) / parts);
                    for (int y = (int)((long)rows * i / parts); y < end; y++)
                    {
                        int s0 = ys[y], s1 = Math.Min(s0 + 1, lastY);
                        Row(new IntPtr(source.ToInt64() + (long)s0 * ss), new IntPtr(source.ToInt64() + (long)s1 * ss), (uint)yw[y],
                            new IntPtr(target.ToInt64() + (long)(top + y) * ts + left * 4L), xs, xw, lastX, back);
                    }
                });
            }
            finally { src.UnlockBits(from); }
        }

        // For each pixel from first to end: the source pixel at or before its middle, and how much (of 256) the one after counts.
        static void Steps(int first, int end, float start, float length, int source, bool crisp, out int[] index, out int[] weight)
        {
            index = new int[end - first];
            weight = new int[end - first];
            double step = source / (double)length;
            for (int i = 0; i < index.Length; i++)
            {
                double at = Math.Max(0, Math.Min(source - 1, (first + i + 0.5 - start) * step - (crisp ? 0 : 0.5)));
                index[i] = (int)at;
                if (!crisp) weight[i] = (int)((at - index[i]) * 256);
            }
        }

        // One row, two color channels at a time, laid over the background where the image is see-through.
        static unsafe void Row(IntPtr upper, IntPtr lower, uint wy, IntPtr target, int[] xs, int[] xw, int lastX, uint back)
        {
            const uint Two = 0x00FF00FF;
            uint* a = (uint*)upper, b = (uint*)lower, o = (uint*)target;
            for (int x = 0; x < xs.Length; x++)
            {
                int i = xs[x], j = i < lastX ? i + 1 : i;
                uint w = (uint)xw[x], v = 256 - w, p = a[i], q = a[j], r = b[i], t = b[j];
                uint rb0 = (((p & Two) * v + (q & Two) * w) >> 8) & Two, ag0 = ((((p >> 8) & Two) * v + ((q >> 8) & Two) * w) >> 8) & Two;
                uint rb1 = (((r & Two) * v + (t & Two) * w) >> 8) & Two, ag1 = ((((r >> 8) & Two) * v + ((t >> 8) & Two) * w) >> 8) & Two;
                uint rb = ((rb0 * (256 - wy) + rb1 * wy) >> 8) & Two, ag = ((ag0 * (256 - wy) + ag1 * wy) >> 8) & Two;
                uint c = rb | ag << 8, alpha = c >> 24;
                if (alpha != 255)
                {
                    uint u = 255 - alpha; // premultiplied: the background's share is added, and the sum stays within a byte
                    c += (((back & Two) * u) >> 8 & Two) | (((back >> 8) & 0xFF) * u & 0xFF00);
                }
                o[x] = c | 0xFF000000;
            }
        }
    }
}
