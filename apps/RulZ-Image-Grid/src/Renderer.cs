using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace RulZImageGrid
{
    public static class Renderer
    {
        /// <summary>
        /// Renders the grid to a bitmap. Loads each source image at exactly the size it needs, a few ahead on other
        /// threads (<see cref="LoadAhead"/>), and draws it into the output in turn, so only those few decoded images are
        /// in memory at a time rather than all of them. With
        /// <paramref name="useThumbs"/> it uses the in-memory preview of any image whose preview is big enough, or
        /// whose file can no longer be read (for the export dialog's preview, so it doesn't re-read every file).
        /// </summary>
        public static BitmapSource Render(GridSettings s, IList<ImageItem> items, double scale, bool forceOpaque,
            Action<string> progress, bool useThumbs = false, CancellationToken cancel = default)
        {
            using (var painter = new Painter(s, items, scale, forceOpaque, progress, useThumbs, cancel))
            {
                cancel.ThrowIfCancellationRequested(); // before allocating what can be a 2 GB bitmap
                var rtb = new RenderTargetBitmap(painter.W, painter.H, 96, 96, PixelFormats.Pbgra32);
                painter.DrawBackground(rtb, 0, null);
                for (int i = 0; i < items.Count; i++) painter.DrawTile(rtb, i, 0);
                painter.DrawLabels(rtb, 0, painter.H);
                rtb.Freeze();
                return rtb;
            }
        }

        /// <summary>
        /// Draws the parts of one grid: the background, then the tiles in order, then the labels. The bitmap drawn into
        /// can be the whole picture or a band of it: <c>top</c> is the picture line that the bitmap starts at. That is a
        /// whole number, applied after the scale, so every pixel gets the same value either way.
        /// </summary>
        sealed class Painter : IDisposable
        {
            // Text can be drawn slightly past the ink its metrics give (soft edges, the baseline moved to a whole pixel).
            const int InkMargin = 2;
            // How many bytes of drawn source images may wait for a garbage collection.
            internal const long MaxDrawnBytes = 64L << 20;

            sealed class Label
            {
                public FormattedText Text;
                public Point At;
                public int Top, Bottom; // the picture lines it can touch
            }

            public readonly GridLayout Layout;
            public readonly int W, H;
            readonly GridSettings s;
            readonly IList<ImageItem> items;
            readonly int[] number; // which of the grid's images each item is, from 1: empty slots don't count
            readonly int images;
            readonly double scale;
            readonly bool forceOpaque, useThumbs;
            readonly Action<string> progress;
            readonly CancellationToken cancel;
            readonly Brush textBrush;
            readonly List<LoadAhead.Job> jobs = new List<LoadAhead.Job>(); // the images that must come from their files, in order
            LoadAhead ahead;
            int next;   // the next job to draw
            long drawn; // bytes of loaded images drawn since the last garbage collection
            List<Label> labels;

            public Painter(GridSettings s, IList<ImageItem> items, double scale, bool forceOpaque, Action<string> progress,
                bool useThumbs, CancellationToken cancel)
            {
                this.s = s;
                this.items = items;
                this.scale = scale;
                this.forceOpaque = forceOpaque;
                this.progress = progress;
                this.useThumbs = useThumbs;
                this.cancel = cancel;
                Layout = GridLayout.Compute(s, items);
                W = Math.Max(1, (int)Math.Round(Layout.Width * scale));
                H = Math.Max(1, (int)Math.Round(Layout.Height * scale));
                textBrush = Ui.Frozen(s.ResolveTextColor());
                number = new int[items.Count];
                for (int i = 0; i < items.Count; i++)
                {
                    var it = items[i];
                    if (it.IsEmpty) continue;
                    number[i] = ++images;
                    int width = WidthToLoad(Layout, i, it, scale);
                    // The file can't give more pixels than the image has, so a full-size preview is always enough.
                    if (useThumbs && it.Thumb != null && it.Thumb.PixelWidth >= width) continue;
                    jobs.Add(new LoadAhead.Job(i, it, width < it.PixelW ? width : 0));
                }
            }

            Transform Zoom(int top)
            {
                var t = new MatrixTransform(scale, 0, 0, scale, 0, -top);
                t.Freeze();
                return t;
            }

            /// <summary>
            /// Fills the bitmap with the background. <paramref name="carry"/>, if any, is its first lines, already drawn:
            /// they are put in as they are, with no background under them (it would show through where they're see-through).
            /// </summary>
            public void DrawBackground(RenderTargetBitmap rtb, int top, BitmapSource carry)
            {
                var back = new DrawingVisual();
                RenderOptions.SetBitmapScalingMode(back, BitmapScalingMode.NearestNeighbor);
                using (var dc = back.RenderOpen())
                {
                    int skip = carry?.PixelHeight ?? 0;
                    // Clipped rather than drawn smaller, so its right and bottom edges, which can end inside a pixel, stay the same.
                    if (skip > 0) dc.PushClip(new RectangleGeometry(new Rect(0, skip, rtb.PixelWidth, Math.Max(0, rtb.PixelHeight - skip))));
                    dc.PushTransform(Zoom(top));
                    Color bg = s.Transparent ? (forceOpaque ? Colors.White : Colors.Transparent) : s.Background;
                    dc.DrawRectangle(Ui.Frozen(bg), null, new Rect(0, 0, Layout.Width, Layout.Height));
                    dc.Pop();
                    if (skip > 0)
                    {
                        dc.Pop();
                        dc.DrawImage(carry, new Rect(0, 0, carry.PixelWidth, skip));
                    }
                }
                rtb.Render(back);
            }

            /// <summary>
            /// Draws one tile and its file name on top of what's there already (RenderTargetBitmap.Render adds to the
            /// bitmap). Tiles are drawn in order; its decoded image can be freed before the next one loads.
            /// </summary>
            public void DrawTile(RenderTargetBitmap rtb, int i, int top)
            {
                cancel.ThrowIfCancellationRequested();
                if (items[i].IsEmpty) return; // the background is all there is to see
                progress?.Invoke($"Loading image {number[i]} of {images}…");
                drawn += LoadAndDraw(rtb, i, top);
                if (drawn <= MaxDrawnBytes) return;
                // A WPF bitmap's memory goes only with a garbage collection, which the small managed heap seldom asks for.
                GC.Collect();
                GC.WaitForPendingFinalizers();
                drawn = 0;
            }

            /// <summary>
            /// RenderOptions.SetBitmapScalingMode does nothing for a visual that is no element; this does. Only for grids with a
            /// detail: the others load every image in the size it is drawn in, and are saved as they always were.
            /// </summary>
            sealed class TileVisual : DrawingVisual
            {
                public void ScaleWell() => VisualBitmapScalingMode = BitmapScalingMode.HighQuality;
            }

            /// <summary>Returns the bytes loaded for the tile. A method of its own, so nothing refers to the image once it returns.</summary>
            [MethodImpl(MethodImplOptions.NoInlining)]
            long LoadAndDraw(RenderTargetBitmap rtb, int i, int top)
            {
                var it = items[i];
                BitmapSource bmp = it.Thumb;
                long bytes = 0;
                if (next < jobs.Count && jobs[next].Index == i)
                {
                    if (ahead == null) ahead = new LoadAhead(jobs, job => LoadForRender(job.Item, job.Width, useThumbs), cancel);
                    bytes = jobs[next].Bytes;
                    bmp = ahead.Take(next++);
                }
                var tile = new TileVisual();
                // An image and its detail come from one copy, so one of them is often made much smaller here.
                if (Layout.HasDetail) tile.ScaleWell();
                using (var dc = tile.RenderOpen())
                {
                    dc.PushTransform(Zoom(top));
                    foreach (var part in Layout.Parts(i, it.PixelW, it.PixelH)) dc.DrawImage(part.From(bmp), part.At);
                    DetailArea.DrawOutline(dc, Layout, i, it.PixelW, it.PixelH);
                    if (s.ShowCaptions) TextMetrics.DrawCaption(dc, Layout, i, it.Caption, s.CaptionFont, textBrush);
                }
                rtb.Render(tile);
                return bytes;
            }

            /// <summary>Draws the labels over everything else. Those that don't reach the lines top to bottom are skipped.</summary>
            public void DrawLabels(RenderTargetBitmap rtb, int top, int bottom)
            {
                if (labels == null) labels = MakeLabels();
                var visual = new DrawingVisual();
                using (var dc = visual.RenderOpen())
                {
                    dc.PushTransform(Zoom(top));
                    foreach (var l in labels)
                        if (l.Top < bottom && l.Bottom > top) dc.DrawText(l.Text, l.At);
                }
                rtb.Render(visual);
            }

            List<Label> MakeLabels()
            {
                var list = new List<Label>();
                void Add(FormattedText ft, Point at)
                {
                    var (top, bottom) = Ink(ft, at.Y);
                    list.Add(new Label { Text = ft, At = at, Top = LineAbove(top), Bottom = LineBelow(bottom) });
                }
                if (s.ShowColLabels)
                    for (int c = 0; c < Layout.Cols; c++)
                    {
                        var text = s.ColLabel(c);
                        if (text.Length == 0) continue;
                        var hr = Layout.ColHeaderRect(c);
                        Add(TextMetrics.Line(text, s.LabelFont, true, textBrush, hr.Width, TextAlignment.Center), hr.TopLeft);
                    }

                if (s.ShowRowLabels)
                    for (int r = 0; r < Layout.Rows; r++)
                    {
                        var text = s.RowLabel(r);
                        if (text.Length == 0) continue;
                        var hr = Layout.RowHeaderRect(r);
                        var ft = TextMetrics.Line(text, s.LabelFont, true, textBrush, hr.Width, TextAlignment.Right);
                        Add(ft, new Point(hr.X, hr.Y + (hr.Height - ft.Height) / 2));
                    }
                return list;
            }

            /// <summary>Where a text drawn at y really has ink: tall or deep letters can go past its line.</summary>
            static (double top, double bottom) Ink(FormattedText ft, double y)
            {
                double bottom = y + ft.Height + ft.OverhangAfter;
                return (bottom - ft.Extent, bottom);
            }

            int LineAbove(double y) => (int)Math.Max(0, Math.Min(H, Math.Floor(y * scale) - InkMargin));
            int LineBelow(double y) => (int)Math.Max(0, Math.Min(H, Math.Ceiling(y * scale) + InkMargin));

            /// <summary>The picture lines that the images and file names of a grid row can touch: next to none for a row of empty slots.</summary>
            public (int top, int bottom) RowLines(int row)
            {
                double top = double.MaxValue, bottom = 0;
                for (int i = row * Layout.Cols; i < Math.Min(items.Count, (row + 1) * Layout.Cols); i++)
                {
                    if (items[i].IsEmpty) continue;
                    foreach (var part in Layout.Parts(i, items[i].PixelW, items[i].PixelH))
                    {
                        top = Math.Min(top, part.At.Top);
                        bottom = Math.Max(bottom, part.At.Bottom);
                    }
                    if (!s.ShowCaptions || string.IsNullOrEmpty(items[i].Caption)) continue;
                    var cr = Layout.CaptionRect(i); // the same text as TextMetrics.DrawCaption draws
                    var ink = Ink(TextMetrics.Caption(items[i].Caption, s.CaptionFont, textBrush, cr.Width, Layout.CaptionLines), cr.Y);
                    top = Math.Min(top, ink.top);
                    bottom = Math.Max(bottom, ink.bottom);
                }
                if (top == double.MaxValue) top = bottom = Layout.RowY(row);
                return (LineAbove(top), LineBelow(bottom));
            }

            /// <summary>Back to the first tile.</summary>
            public void Rewind()
            {
                ahead?.Dispose();
                ahead = null;
                next = 0;
                foreach (var job in jobs) { job.Result = null; job.Error = null; } // loaded ahead, but never drawn
            }

            public void Dispose() => Rewind();
        }

        /// <summary>
        /// How big a band of the picture <see cref="Export"/> draws at a time, in bytes. A band is at least one grid row,
        /// however big. Not constant so a test can set 0: one row per band.
        /// </summary>
        internal static long BandBytes = 32L << 20;

        /// <summary>
        /// True when drawing in bands gives exactly the picture that drawing it whole does: every image goes in pixel for
        /// pixel, at the size it is loaded in. Where WPF has to resize one (a smaller image enlarged to fill its tile, a
        /// scale that gives sizes with a fraction), its rounding depends on how far down the bitmap the tile is, and a
        /// band would change some pixels by a few levels. A cropped image counts as one of those: where the crop ends inside
        /// a pixel of the loaded copy, it is resized a little too. A detail is nearly always resized, and so is one of the two parts
        /// of a tile that shows the image as well.
        /// </summary>
        internal static bool CanDrawInBands(GridLayout layout, IList<ImageItem> items, double scale)
        {
            if (layout.HasDetail) return false;
            for (int i = 0; i < items.Count; i++)
            {
                var it = items[i];
                if (it.IsEmpty) continue;
                if (!layout.Parts(i, it.PixelW, it.PixelH).All(p => p.IsWhole)) return false;
                var r = layout.ImageRect(i, it.PixelW, it.PixelH);
                double w = r.Width * scale, h = r.Height * scale;
                int loadedW = WidthToLoad(layout, i, it, scale);
                long lines = (long)it.PixelH * loadedW;
                if (lines % it.PixelW != 0) return false; // WPF cuts the height off to whole lines, the tile rounds it
                if (Math.Abs(w - loadedW) > 1e-6 || Math.Abs(h - lines / it.PixelW) > 1e-6) return false;
            }
            return true;
        }

        /// <summary>The width to load a tile's whole image in, so that every part of it that is drawn is sharp.</summary>
        internal static int WidthToLoad(GridLayout layout, int i, ImageItem it, double scale) =>
            layout.Parts(i, it.PixelW, it.PixelH).Max(p => p.WidthToLoad(p.At.Width * scale));

        /// <summary>What an image of this size takes once it is loaded <paramref name="w"/> pixels wide.</summary>
        internal static long BytesOf(int imageW, int imageH, double w) => (long)(w * w * imageH / Math.Max(1, imageW) * 4);

        /// <summary>
        /// Roughly the memory an export needs: the band (or the whole picture), the source images loaded ahead and the
        /// drawn ones that wait for a garbage collection. Cheap: it lays out no text.
        /// </summary>
        internal static double EstimateExportBytes(GridLayout layout, IList<ImageItem> items, double scale)
        {
            double w = Math.Max(1, layout.Width * scale), h = Math.Max(1, layout.Height * scale);
            double lines = CanDrawInBands(layout, items, scale) ? Math.Min(h, Math.Max(layout.HighestRow * scale, BandBytes / 4 / w)) : h;
            double tile = layout.CellW * scale * layout.BoxH * scale * 4, all = 0, biggest = tile;
            for (int i = 0; i < items.Count; i++)
            {
                var it = items[i];
                if (it.IsEmpty) continue;
                double bytes = tile;
                // An image is loaded whole, however little of it is shown.
                if (layout.Parts(i, it.PixelW, it.PixelH).Any(p => !p.IsWhole)) bytes = BytesOf(it.PixelW, it.PixelH, WidthToLoad(layout, i, it, scale));
                all += bytes;
                biggest = Math.Max(biggest, bytes);
            }
            return w * lines * 4 + Math.Min(all, Painter.MaxDrawnBytes + 6 * biggest);
        }

        /// <summary>
        /// The same picture as <see cref="Render"/> gives, in the format to encode, but drawn a few grid rows at a time as
        /// the encoder asks for its lines, so it is never in memory as a whole. Reading backwards starts again from the
        /// first row. Use it on the thread that made it. Dispose stops the loading of its images.
        /// </summary>
        internal sealed class BandedPicture : BitmapSource, IDisposable
        {
            struct Band
            {
                public int FirstRow, LastRow; // LastRow is not in the band
                public int Top, End;          // the picture lines that are finished once the band is drawn
                public int Bottom;            // drawn down to here: past End are the first lines of the next band
            }

            readonly Painter painter;
            readonly PixelFormat format;
            readonly Action<string> progress;
            readonly int count;
            readonly List<Band> bands = new List<Band>();
            int current = -1;
            RenderTargetBitmap rtb;   // one for all bands
            BitmapSource converted;   // the current band in the format to encode
            BitmapSource carry;       // the lines past the current band's end, without labels

            public BandedPicture(GridSettings s, IList<ImageItem> items, double scale, bool jpg, bool keepAlpha,
                Action<string> progress, CancellationToken cancel = default)
            {
                painter = new Painter(s, items, scale, jpg, progress, false, cancel);
                format = EncodedFormat(jpg, keepAlpha);
                this.progress = progress;
                count = items.Count;
                PlanBands();
            }

            /// <summary>The height of the bitmap the bands are drawn in.</summary>
            internal int BandHeight { get; private set; }

            /// <summary>The most lines asked for in one call.</summary>
            internal int LargestRequest { get; private set; }

            /// <summary>What went wrong while drawing. The encoder only passes on an error code.</summary>
            internal ExceptionDispatchInfo Error { get; private set; }

            void PlanBands()
            {
                int rows = painter.Layout.Rows, h = painter.H;
                var lines = new (int top, int bottom)[rows];
                for (int r = 0; r < rows; r++) lines[r] = painter.RowLines(r);
                // Everything above cut[r] is finished once row r - 1 is drawn: no later row reaches it.
                var cut = new int[rows + 1];
                cut[rows] = h;
                for (int r = rows - 1; r > 0; r--) cut[r] = Math.Min(cut[r + 1], lines[r].top);

                int lowest = 0; // the end of the ink so far
                for (int first = 0; first < rows;)
                {
                    Band To(int last) => new Band
                    {
                        FirstRow = first, LastRow = last, Top = cut[first], End = cut[last],
                        Bottom = Math.Max(cut[last], Math.Max(lowest, lines[last - 1].bottom)),
                    };
                    var band = To(first + 1);
                    while (band.LastRow < rows)
                    {
                        lowest = Math.Max(lowest, lines[band.LastRow - 1].bottom);
                        var more = To(band.LastRow + 1);
                        // Rows too thin to finish a line of their own always join their neighbours.
                        if (band.End > band.Top && band.End < h && 4L * painter.W * (more.Bottom - more.Top) > BandBytes) break;
                        band = more;
                    }
                    bands.Add(band);
                    BandHeight = Math.Max(BandHeight, band.Bottom - band.Top);
                    first = band.LastRow;
                }
            }

            public override PixelFormat Format => format;
            public override int PixelWidth => painter.W;
            public override int PixelHeight => painter.H;
            public override double DpiX => 96;
            public override double DpiY => 96;
            public override BitmapPalette Palette => null;
            public override bool IsDownloading => false;
            protected override Freezable CreateInstanceCore() => throw new NotSupportedException();

            public override void CopyPixels(Int32Rect rect, Array pixels, int stride, int offset)
            {
                Error?.Throw();
                try
                {
                    // As in WPF's own bitmaps, no size means all of it.
                    if (rect.Width <= 0) rect.Width = PixelWidth;
                    if (rect.Height <= 0) rect.Height = PixelHeight;
                    if (rect.X < 0 || rect.Y < 0 || rect.Width > PixelWidth - rect.X || rect.Height > PixelHeight - rect.Y)
                        throw new ArgumentOutOfRangeException(nameof(rect));
                    if (!(pixels is byte[])) throw new ArgumentException("Only byte arrays.", nameof(pixels)); // offset counts elements
                    LargestRequest = Math.Max(LargestRequest, rect.Height);
                    int end = rect.Y + rect.Height;
                    for (int y = rect.Y; y < end;)
                    {
                        MoveTo(y);
                        var band = bands[current];
                        int n = Math.Min(end, band.End) - y;
                        converted.CopyPixels(new Int32Rect(rect.X, y - band.Top, rect.Width, n), pixels, stride, offset + (y - rect.Y) * stride);
                        y += n;
                    }
                }
                catch (Exception ex)
                {
                    Error = ExceptionDispatchInfo.Capture(ex);
                    throw;
                }
            }

            void MoveTo(int y)
            {
                if (current >= 0 && y < bands[current].Top)
                {
                    painter.Rewind();
                    carry = null;
                    current = -1;
                }
                while (current < 0 || y >= bands[current].End) DrawBand(++current);
            }

            void DrawBand(int n)
            {
                var band = bands[n];
                converted = null;
                if (rtb == null) rtb = new RenderTargetBitmap(PixelWidth, BandHeight, 96, 96, PixelFormats.Pbgra32);
                else rtb.Clear();
                painter.DrawBackground(rtb, band.Top, carry);
                carry = null;
                int last = Math.Min(count, band.LastRow * painter.Layout.Cols);
                for (int i = band.FirstRow * painter.Layout.Cols; i < last; i++) painter.DrawTile(rtb, i, band.Top);
                // The next band draws the labels over these lines itself, after its own tiles.
                if (band.Bottom > band.End && n + 1 < bands.Count) carry = Lines(band.End - band.Top, band.Bottom - band.End);
                painter.DrawLabels(rtb, band.Top, band.Bottom);
                converted = new FormatConvertedBitmap(rtb, format, null, 0);
                if (n == bands.Count - 1) progress?.Invoke("Encoding and writing file…");
            }

            /// <summary>A copy of some lines of the band.</summary>
            BitmapSource Lines(int y, int height)
            {
                int stride = PixelWidth * 4;
                var px = new byte[height * stride];
                rtb.CopyPixels(new Int32Rect(0, y, PixelWidth, height), px, stride, 0);
                var copy = BitmapSource.Create(PixelWidth, height, 96, 96, PixelFormats.Pbgra32, null, px, stride);
                copy.Freeze();
                return copy;
            }

            public void Dispose()
            {
                painter.Dispose();
                rtb = null;
                converted = carry = null;
            }
        }

        /// <summary>
        /// Loads a render's images on a few threads, a little ahead of the drawing. <see cref="Take"/> hands them out in
        /// order. How far ahead is limited by count and by memory; the image the drawing waits for is always let through,
        /// however big. Dispose stops the threads and waits for them, so no file is still open after a render ends.
        /// </summary>
        internal sealed class LoadAhead : IDisposable
        {
            internal sealed class Job
            {
                public readonly int Index, Width; // Width: 0 for full size
                public readonly ImageItem Item;
                public readonly long Bytes;
                public BitmapSource Result;
                public ExceptionDispatchInfo Error;

                public Job(int index, ImageItem item, int width)
                {
                    Index = index;
                    Item = item;
                    Width = width;
                    Bytes = BytesOf(item.PixelW, item.PixelH, width > 0 ? width : item.PixelW);
                }
            }

            internal const long MaxBytes = 256L << 20;
            const int MaxThreads = 4;

            readonly List<Job> jobs;
            readonly Func<Job, BitmapSource> load;
            readonly CancellationToken cancel;
            readonly CancellationTokenRegistration wake;
            readonly Task[] workers;
            readonly object gate = new object();
            int started, taken; // jobs handed to a thread, and jobs drawn (or being drawn)
            long held;          // bytes of the images being loaded or waiting to be drawn
            bool stop;

            public LoadAhead(List<Job> jobs, Func<Job, BitmapSource> load, CancellationToken cancel)
            {
                this.jobs = jobs;
                this.load = load;
                this.cancel = cancel;
                // One image gains nothing from another thread: Take loads it itself.
                int threads = jobs.Count < 2 ? 0 : Math.Min(Math.Min(Environment.ProcessorCount, MaxThreads), jobs.Count);
                workers = new Task[threads];
                if (threads == 0) return;
                wake = cancel.Register(() => { lock (gate) Monitor.PulseAll(gate); });
                try { for (int i = 0; i < threads; i++) workers[i] = RunSta(Work); }
                catch
                {
                    Dispose(); // no room for another thread: stop the ones that did start
                    throw;
                }
            }

            bool Work()
            {
                while (true)
                {
                    Job job;
                    lock (gate)
                    {
                        while (!stop && !cancel.IsCancellationRequested && started < jobs.Count && !MayStart()) Monitor.Wait(gate);
                        if (stop || cancel.IsCancellationRequested || started >= jobs.Count) return true;
                        job = jobs[started++];
                        held += job.Bytes;
                    }
                    BitmapSource bmp = null;
                    ExceptionDispatchInfo error = null;
                    try { bmp = load(job); }
                    catch (Exception ex) { error = ExceptionDispatchInfo.Capture(ex); }
                    lock (gate)
                    {
                        job.Result = bmp;
                        job.Error = error;
                        if (error != null) stop = true; // the render ends when it gets there: load nothing past it
                        Monitor.PulseAll(gate);
                    }
                    bmp = null; // or this thread keeps the image in memory while it waits
                }
            }

            bool MayStart() => started == taken || (started - taken < workers.Length + 1 && held + jobs[started].Bytes <= MaxBytes);

            /// <summary>The next image, in order; waits for it, and throws what its loading threw.</summary>
            public BitmapSource Take(int n)
            {
                var job = jobs[n];
                if (workers.Length == 0) return load(job);
                lock (gate)
                {
                    while (job.Result == null && job.Error == null)
                    {
                        cancel.ThrowIfCancellationRequested();
                        Monitor.Wait(gate);
                    }
                    job.Error?.Throw();
                    var bmp = job.Result;
                    job.Result = null;
                    taken++;
                    held -= job.Bytes;
                    Monitor.PulseAll(gate);
                    return bmp;
                }
            }

            public void Dispose()
            {
                wake.Dispose();
                lock (gate)
                {
                    stop = true;
                    Monitor.PulseAll(gate);
                }
                foreach (var w in workers) if (w != null) ((IAsyncResult)w).AsyncWaitHandle.WaitOne();
            }
        }

        /// <summary>
        /// Loads one source image for a render. A file moved, deleted, broken or cropped since it was added falls back to the
        /// in-memory preview when drawing a preview, and otherwise fails with the file's name in the message.
        /// </summary>
        static BitmapSource LoadForRender(ImageItem it, int width, bool previewOk)
        {
            try { return ImageLoader.LoadForDrawing(it.Path, ImageLoader.CurrentOrientation(it), width); }
            catch (Exception ex) when (!(ex is OutOfMemoryException))
            {
                if (previewOk && it.Thumb != null) return it.Thumb;
                throw new IOException($"\"{Path.GetFileName(it.Path)}\" couldn't be read: {ex.Message}", ex);
            }
        }

        /// <summary>
        /// Renders the grid and saves it, on a thread of its own, and gives the memory back however it ends. The picture is
        /// drawn a band at a time while it is encoded (<see cref="BandedPicture"/>) where that gives the same pixels, and
        /// whole otherwise (<see cref="CanDrawInBands"/>).
        /// </summary>
        public static async Task Export(GridSettings s, IList<ImageItem> items, string path, double scale, bool jpg,
            int quality, bool keepAlpha, Action<string> report, CancellationToken cancel = default)
        {
            try
            {
                await RunSta(() =>
                {
                    // The temporary file first: a folder that can't be written to fails now, not after the render.
                    using (var pending = Prepare(path))
                    {
                        if (CanDrawInBands(GridLayout.Compute(s, items), items, scale))
                            using (var picture = new BandedPicture(s, items, scale, jpg, keepAlpha, report, cancel))
                                pending.Complete(picture, jpg, quality, keepAlpha, cancel);
                        else
                        {
                            var bmp = Render(s, items, scale, jpg, report, cancel: cancel);
                            report?.Invoke("Encoding and writing file…");
                            pending.Complete(bmp, jpg, quality, keepAlpha, cancel);
                        }
                    }
                    return true;
                });
            }
            finally
            {
                // A WPF bitmap can't be disposed: its memory (up to 2 GB here) goes with the next garbage collection, and
                // an app that sits idle after a save has none. The managed heap is small, so this takes milliseconds.
                _ = Task.Run(() => { GC.Collect(); GC.WaitForPendingFinalizers(); });
            }
        }

        /// <summary>The pixel format a file is encoded from.</summary>
        static PixelFormat EncodedFormat(bool jpg, bool keepAlpha) => keepAlpha && !jpg ? PixelFormats.Bgra32 : PixelFormats.Bgr24;

        /// <summary>Encodes and saves in one go. Use <see cref="Prepare"/> instead to find out before a long render.</summary>
        public static void Save(BitmapSource bmp, string path, bool jpg, int quality, bool keepAlpha,
            CancellationToken cancel = default)
        {
            using (var pending = Prepare(path)) pending.Complete(bmp, jpg, quality, keepAlpha, cancel);
        }

        /// <summary>The picture as a PNG file in memory, for the clipboard.</summary>
        internal static MemoryStream EncodePng(BitmapSource bmp, bool keepAlpha, CancellationToken cancel)
        {
            var png = new PngBitmapEncoder();
            png.Frames.Add(BitmapFrame.Create(new FormatConvertedBitmap(bmp, EncodedFormat(false, keepAlpha), null, 0)));
            var file = new MemoryStream();
            try { png.Save(new CancelableStream(file, cancel)); }
            catch (Exception) when (cancel.IsCancellationRequested) { throw new OperationCanceledException(cancel); } // as in PendingSave
            return file;
        }

        /// <summary>
        /// First half of a save: creates the temporary file next to the target, so a folder that can't be written to
        /// fails at once instead of after a render that may take minutes. Dispose it (the file is removed unless
        /// <see cref="PendingSave.Complete"/> swapped it in).
        /// </summary>
        public static PendingSave Prepare(string path) => new PendingSave(path);

        /// <summary>Test seam: runs before each write of an encode, so a test can cancel part way through.</summary>
        internal static Action EncodeWriteHook = null;

        public sealed class PendingSave : IDisposable
        {
            readonly string path, tmp;
            FileStream fs;
            bool swapped;

            internal PendingSave(string path)
            {
                this.path = path;
                // Write to a temporary file in the same folder first, so a failed save never leaves a half-written image
                // and an existing file is only replaced once the new one is complete. The short random name can't clash
                // with the user's own files (CreateNew refuses to overwrite) and is never longer than the target's name
                // could be.
                try
                {
                    tmp = SiblingName(path, ".tmp");
                    fs = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None);
                }
                catch (Exception ex) when (!(ex is OutOfMemoryException))
                {
                    throw new IOException($"Can't save to \"{path}\": {ex.Message}", ex);
                }
            }

            /// <summary>
            /// Encodes into the temporary file and swaps it in. A cancel is honoured while encoding and once more just
            /// before the swap, never after the swap has started (the old file may already be moved aside by then).
            /// </summary>
            public void Complete(BitmapSource bmp, bool jpg, int quality, bool keepAlpha, CancellationToken cancel = default)
            {
                BitmapEncoder enc;
                if (jpg) enc = new JpegBitmapEncoder { QualityLevel = Math.Max(1, Math.Min(100, quality)) };
                else enc = new PngBitmapEncoder();
                var banded = bmp as BandedPicture; // already in the format to encode
                enc.Frames.Add(BitmapFrame.Create(banded ?? (BitmapSource)new FormatConvertedBitmap(bmp, EncodedFormat(jpg, keepAlpha), null, 0)));
                cancel.ThrowIfCancellationRequested();
                try { enc.Save(new CancelableStream(fs, cancel)); }
                // The encoder may report the stopped write as some other error: while a stop was asked for, it is one.
                catch (Exception) when (cancel.IsCancellationRequested) { throw new OperationCanceledException(cancel); }
                // An error while drawing comes back through the encoder as another one, without its message.
                catch (Exception) when (banded?.Error != null) { banded.Error.Throw(); }
                banded?.Error?.Throw(); // never swap in a picture with a part missing, whatever the encoder made of it
                GC.KeepAlive(banded); // WPF gives the encoder only a weak reference to it
                fs.Dispose(); // the file must be closed before it can be moved
                fs = null;
                cancel.ThrowIfCancellationRequested(); // the last point where a stop is honoured
                SwapIn(tmp, path);
                swapped = true;
            }

            /// <summary>Writes data that is ready (a grid file) and swaps it in.</summary>
            internal void Complete(byte[] data)
            {
                fs.Write(data, 0, data.Length);
                fs.Flush(true);
                fs.Dispose();
                fs = null;
                SwapIn(tmp, path);
                swapped = true;
            }

            public void Dispose()
            {
                try { fs?.Dispose(); }
                catch (IOException) { }
                fs = null;
                if (!swapped) TryDelete(tmp); // only ever delete the file this save made
            }
        }

        /// <summary>Passes writes to the file, but throws once a stop is asked for, so a long encode ends early.</summary>
        sealed class CancelableStream : Stream
        {
            readonly Stream inner;
            readonly CancellationToken cancel;
            public CancelableStream(Stream inner, CancellationToken cancel) { this.inner = inner; this.cancel = cancel; }

            public override void Write(byte[] buffer, int offset, int count)
            {
                EncodeWriteHook?.Invoke();
                cancel.ThrowIfCancellationRequested();
                inner.Write(buffer, offset, count);
            }

            public override bool CanRead => inner.CanRead;
            public override bool CanSeek => inner.CanSeek;
            public override bool CanWrite => inner.CanWrite;
            public override long Length => inner.Length;
            public override long Position { get => inner.Position; set => inner.Position = value; }
            public override void Flush() => inner.Flush();
            public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, count);
            public override long Seek(long offset, SeekOrigin origin) => inner.Seek(offset, origin);
            public override void SetLength(long value) => inner.SetLength(value);
        }

        /// <summary>A short random name in the target's folder that isn't taken.</summary>
        internal static string SiblingName(string path, string ext)
        {
            string dir = Path.GetDirectoryName(Path.GetFullPath(path)), name;
            do name = Path.Combine(dir, "~" + Path.GetRandomFileName() + ext);
            while (File.Exists(name) || Directory.Exists(name));
            return name;
        }

        /// <summary>
        /// Moves the finished file into place. The old file is never removed before the new one is there: if the swap
        /// fails halfway, the old file is put back, or the error says what it's called now.
        /// </summary>
        static void SwapIn(string tmp, string path)
        {
            if (!File.Exists(path))
            {
                File.Move(tmp, path);
                return;
            }
            string bak = SiblingName(path, ".bak");
            try
            {
                try { File.Replace(tmp, path, bak, true); }
                catch (IOException) when (File.Exists(tmp) && File.Exists(path) && !File.Exists(bak))
                {
                    // Nothing was moved (some network drives can't replace files): swap by hand.
                    File.Move(path, bak);
                    File.Move(tmp, path);
                }
            }
            catch (Exception ex) when (File.Exists(bak))
            {
                // The old file was moved aside but the new one isn't in its place.
                if (!File.Exists(path))
                {
                    try { File.Move(bak, path); }
                    catch (Exception) { throw KeptAs(bak, ex); }
                    throw;
                }
                throw KeptAs(bak, ex); // something else is at the target now: leave both alone
            }
            TryDelete(bak);
        }

        static IOException KeptAs(string bak, Exception ex) =>
            new IOException($"{ex.Message}\n\nThe file that was there before is kept as \"{bak}\".", ex);

        internal static void TryDelete(string file)
        {
            try { if (File.Exists(file)) File.Delete(file); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        /// <summary>Runs work on a dedicated STA thread (WPF imaging and text need STA).</summary>
        public static Task<T> RunSta<T>(Func<T> work)
        {
            var tcs = new TaskCompletionSource<T>();
            var t = new Thread(() =>
            {
                try { tcs.SetResult(work()); }
                catch (Exception ex) { tcs.SetException(ex); }
                // WPF gives the thread a dispatcher (with a hidden window and render resources) the first time it
                // touches WPF objects. Shut it down, or every call leaks about a dozen handles and some memory.
                finally { Dispatcher.FromThread(Thread.CurrentThread)?.InvokeShutdown(); }
            });
            t.SetApartmentState(ApartmentState.STA);
            t.IsBackground = true;
            t.Start();
            return tcs.Task;
        }
    }
}
