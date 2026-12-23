using System;
using System.Collections.Generic;
using System.IO;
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
        /// <summary>Test seam: false draws tiles at 100% with the high-quality filter too, to compare.</summary>
        internal static bool CopyAtFullSize = true;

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
            var layout = GridLayout.Compute(s, items);
            int w = Math.Max(1, (int)Math.Round(layout.Width * scale));
            int h = Math.Max(1, (int)Math.Round(layout.Height * scale));
            cancel.ThrowIfCancellationRequested(); // before allocating what can be a 2 GB bitmap
            var rtb = new RenderTargetBitmap(w, h, 96, 96, PixelFormats.Pbgra32);
            var zoom = new ScaleTransform(scale, scale);
            zoom.Freeze();
            var textBrush = Ui.Frozen(s.ResolveTextColor());

            var back = new DrawingVisual();
            using (var dc = back.RenderOpen())
            {
                dc.PushTransform(zoom);
                Color bg = s.Transparent ? (forceOpaque ? Colors.White : Colors.Transparent) : s.Background;
                dc.DrawRectangle(Ui.Frozen(bg), null, new Rect(0, 0, layout.Width, layout.Height));
            }
            rtb.Render(back);

            // Each tile is drawn on top of what's there already (RenderTargetBitmap.Render adds to the bitmap), and
            // its decoded image can be freed before the next one loads.
            var jobs = new List<LoadAhead.Job>(); // the images that must come from their files, in order
            for (int i = 0; i < items.Count; i++)
            {
                var it = items[i];
                int target = Math.Max(1, (int)Math.Ceiling(layout.ImageRect(i, it.PixelW, it.PixelH).Width * scale));
                // The file can't give more pixels than the image has, so a full-size preview is always enough.
                if (useThumbs && it.Thumb != null && it.Thumb.PixelWidth >= Math.Min(target, it.PixelW)) continue;
                jobs.Add(new LoadAhead.Job(i, it, target < it.PixelW ? target : 0));
            }
            using (var ahead = new LoadAhead(jobs, job => LoadForRender(job.Item, job.Width, useThumbs), cancel))
            {
                int next = 0;
                for (int i = 0; i < items.Count; i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Invoke($"Loading image {i + 1} of {items.Count}…");
                    var it = items[i];
                    var bmp = next < jobs.Count && jobs[next].Index == i ? ahead.Take(next++) : it.Thumb;

                    var r = layout.ImageRect(i, it.PixelW, it.PixelH);
                    // Pixel for pixel, as in most exports at 100%, the slow high-quality filter only copies: a plain copy
                    // gives the same picture (a test compares them). The layout's positions are whole numbers.
                    bool copy = CopyAtFullSize && scale == 1 && bmp.PixelWidth == r.Width && bmp.PixelHeight == r.Height
                        && r.X == Math.Floor(r.X) && r.Y == Math.Floor(r.Y);

                    var tile = new DrawingVisual();
                    RenderOptions.SetBitmapScalingMode(tile, copy ? BitmapScalingMode.NearestNeighbor : BitmapScalingMode.HighQuality);
                    using (var dc = tile.RenderOpen())
                    {
                        dc.PushTransform(zoom);
                        dc.DrawImage(bmp, r);
                        if (s.ShowCaptions) TextMetrics.DrawCaption(dc, layout, i, it.Name, s.CaptionFont, textBrush);
                    }
                    rtb.Render(tile);
                }
            }

            var labels = new DrawingVisual();
            using (var dc = labels.RenderOpen())
            {
                dc.PushTransform(zoom);
                if (s.ShowColLabels)
                    for (int c = 0; c < layout.Cols; c++)
                    {
                        var text = s.ColLabel(c);
                        if (text.Length == 0) continue;
                        var hr = layout.ColHeaderRect(c);
                        var ft = TextMetrics.Line(text, s.LabelFont, true, textBrush, hr.Width, TextAlignment.Center);
                        dc.DrawText(ft, hr.TopLeft);
                    }

                if (s.ShowRowLabels)
                    for (int r = 0; r < layout.Rows; r++)
                    {
                        var text = s.RowLabel(r);
                        if (text.Length == 0) continue;
                        var hr = layout.RowHeaderRect(r);
                        var ft = TextMetrics.Line(text, s.LabelFont, true, textBrush, hr.Width, TextAlignment.Right);
                        dc.DrawText(ft, new Point(hr.X, hr.Y + (hr.Height - ft.Height) / 2));
                    }
            }
            rtb.Render(labels);
            rtb.Freeze();
            return rtb;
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
                    double w = width > 0 ? width : item.PixelW;
                    Bytes = (long)(w * w * item.PixelH / Math.Max(1, item.PixelW) * 4);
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
        /// Loads one source image for a render. A file moved, deleted or broken since it was added falls back to the
        /// in-memory preview when drawing a preview, and otherwise fails with the file's name in the message.
        /// </summary>
        static BitmapSource LoadForRender(ImageItem it, int width, bool previewOk)
        {
            try { return ImageLoader.Load(it.Path, it.Orientation, width); }
            catch (Exception ex) when (!(ex is OutOfMemoryException))
            {
                if (previewOk && it.Thumb != null) return it.Thumb;
                throw new IOException($"\"{Path.GetFileName(it.Path)}\" couldn't be read: {ex.Message}", ex);
            }
        }

        /// <summary>
        /// Renders the grid and saves it, on a thread of its own, and gives the picture's memory back however it ends.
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
                        var bmp = Render(s, items, scale, jpg, report, cancel: cancel);
                        report?.Invoke("Encoding and writing file…");
                        pending.Complete(bmp, jpg, quality, keepAlpha, cancel);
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

        /// <summary>Encodes and saves in one go. Use <see cref="Prepare"/> instead to find out before a long render.</summary>
        public static void Save(BitmapSource bmp, string path, bool jpg, int quality, bool keepAlpha,
            CancellationToken cancel = default)
        {
            using (var pending = Prepare(path)) pending.Complete(bmp, jpg, quality, keepAlpha, cancel);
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
                if (jpg)
                {
                    enc = new JpegBitmapEncoder { QualityLevel = Math.Max(1, Math.Min(100, quality)) };
                    enc.Frames.Add(BitmapFrame.Create(new FormatConvertedBitmap(bmp, PixelFormats.Bgr24, null, 0)));
                }
                else
                {
                    enc = new PngBitmapEncoder();
                    var src = keepAlpha ? (BitmapSource)new FormatConvertedBitmap(bmp, PixelFormats.Bgra32, null, 0)
                                        : new FormatConvertedBitmap(bmp, PixelFormats.Bgr24, null, 0);
                    enc.Frames.Add(BitmapFrame.Create(src));
                }
                cancel.ThrowIfCancellationRequested();
                try { enc.Save(new CancelableStream(fs, cancel)); }
                // The encoder may report the stopped write as some other error: while a stop was asked for, it is one.
                catch (Exception) when (cancel.IsCancellationRequested) { throw new OperationCanceledException(cancel); }
                fs.Dispose(); // the file must be closed before it can be moved
                fs = null;
                cancel.ThrowIfCancellationRequested(); // the last point where a stop is honoured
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
        static string SiblingName(string path, string ext)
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

        static void TryDelete(string file)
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
