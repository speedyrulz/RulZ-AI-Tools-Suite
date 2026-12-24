using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using ComDataObject = System.Runtime.InteropServices.ComTypes.IDataObject;
using IDataObject = System.Windows.IDataObject;

namespace RulZImageGrid
{
    /// <summary>Something on the clipboard can't be used, or the clipboard itself can't. The message says why, for the user.</summary>
    sealed class ClipboardException : Exception
    {
        /// <summary>It is the clipboard that doesn't work, not what is on it.</summary>
        public readonly bool NoClipboard;

        public ClipboardException(string message, Exception inner = null, bool noClipboard = false) : base(message, inner) { NoClipboard = noClipboard; }
    }

    /// <summary>
    /// Takes copied files and pictures from the clipboard, and puts the grid on it. All of it is slow work for an STA thread
    /// other than the window's (<see cref="Renderer.RunSta"/>): another app can hold the clipboard, or be slow to give its
    /// data. That data can be anything, so its size is checked before it is decoded. An address on the clipboard is never followed.
    /// </summary>
    static class ClipboardImages
    {
        internal const int MaxSide = 65535;
        internal const long MaxPixels = 100_000_000; // 400 MB once decoded; a pasted picture is held whole
        const long MaxBytes = 1L << 30;

        /// <summary>The most a copied grid has: more than most programs can paste, and still quick to encode.</summary>
        internal const long MaxCopyPixels = 40_000_000;

        // The clipboard itself; a test puts a stand-in here, as the real one belongs to whoever uses the PC.
        internal static Func<IDataObject> Read = Clipboard.GetDataObject;
        internal static Action<IDataObject> Write = data => Clipboard.SetDataObject(data, true); // true: it stays when the app closes
        /// <summary>How long to try again while another app holds the clipboard, and the pause between. Not constant so a test needn't wait.</summary>
        internal static int RetryMs = 1000, PauseMs = 100;

        // ───────────────────────── trying again ─────────────────────────

        const int CantOpen = unchecked((int)0x800401D0), CantEmpty = unchecked((int)0x800401D1), CantSet = unchecked((int)0x800401D2), CantClose = unchecked((int)0x800401D4);
        const int CallRejected = unchecked((int)0x80010001), RetryLater = unchecked((int)0x8001010A);

        static bool Held(Exception ex) => ex is ExternalException e &&
            (e.ErrorCode == CantOpen || e.ErrorCode == CantEmpty || e.ErrorCode == CantSet || e.ErrorCode == CantClose || e.ErrorCode == CallRejected || e.ErrorCode == RetryLater);

        /// <summary>Another app has the clipboard open for a moment quite often: a clipboard manager, or a remote desktop.</summary>
        static T Retry<T>(Func<T> act)
        {
            var clock = Stopwatch.StartNew();
            while (true)
            {
                try { return act(); }
                catch (ExternalException ex)
                {
                    if (clock.ElapsedMilliseconds + PauseMs > RetryMs)
                        throw new ClipboardException(Held(ex) ? "another app is using the clipboard. Try again in a moment." : "the clipboard can't be used right now: " + ex.Message, ex, true);
                }
                Thread.Sleep(PauseMs);
            }
        }

        // ───────────────────────── taking a picture ─────────────────────────

        /// <summary>What there is to paste: files, or else a picture, or neither.</summary>
        internal sealed class Found
        {
            public string[] Files;
            public BitmapSource Picture;
        }

        /// <summary>Looks what there is to paste. Throws a <see cref="ClipboardException"/> for a picture that can't be used.</summary>
        /// <param name="stop">Asked between the steps: true leaves the rest.</param>
        internal static Found Take(Func<bool> stop)
        {
            IDataObject data = null;
            T Ask<T>(Func<IDataObject, T> what) => Retry(() =>
            {
                try
                {
                    if (data == null) data = Read();
                    return data == null ? default : what(data);
                }
                catch (ExternalException)
                {
                    data = null; // asked for anew, as this one may be of no use any more
                    throw;
                }
            });

            var files = Ask(FilesIn);
            // A program can offer a picture and a file that this app can't open: the picture is what was meant then.
            if (files != null && !(Ask(HasPicture) && !AnyUsable(files, stop))) return new Found { Files = files };

            ClipboardException problem = null;
            bool tooBig = false;
            foreach (var form in new Func<BitmapSource>[]
            {
                () => FromPng(Ask(d => Bytes(d, PngId))),
                () => FromPng(Ask(d => Bytes(d, PngMimeId))),
                () => FromDib(Ask(d => Bytes(d, DibV5Id))),
                () => FromDib(Ask(d => Bytes(d, DibId))),
                () => tooBig ? null : Ask(FromWindows), // Windows makes it from the others, in the same size
            })
            {
                if (stop()) return new Found();
                try
                {
                    var picture = form();
                    if (picture != null) return new Found { Picture = picture };
                }
                catch (ClipboardException ex) when (!ex.NoClipboard)
                {
                    tooBig = true;
                    if (problem == null) problem = ex;
                }
                catch (OutOfMemoryException ex) { throw new ClipboardException("there isn't enough memory for the picture on the clipboard.", ex); }
                catch (Exception ex) when (!(ex is ClipboardException)) // whatever a decoder makes of broken data
                {
                    if (problem == null) problem = new ClipboardException("the picture on the clipboard is damaged, or in a form that can't be read.", ex);
                }
            }
            if (problem != null) throw problem;
            return new Found { Files = files };
        }

        static readonly int PngId = DataFormats.GetDataFormat("PNG").Id, PngMimeId = DataFormats.GetDataFormat("image/png").Id;
        const int DibId = 8, DibV5Id = 17, GdiBitmapId = 2; // CF_DIB, CF_DIBV5, CF_BITMAP

        static string[] FilesIn(IDataObject data)
        {
            string[] files;
            try { files = data.GetDataPresent(DataFormats.FileDrop, false) ? data.GetData(DataFormats.FileDrop, false) as string[] : null; }
            catch (Exception ex) when (!(ex is ExternalException)) { return null; } // a damaged list
            files = files?.Where(f => !string.IsNullOrEmpty(f)).ToArray();
            return files == null || files.Length == 0 ? null : files;
        }

        static bool HasPicture(IDataObject data) => new[] { PngId, PngMimeId, DibV5Id, DibId }.Any(id => Has(data, id, TYMED.TYMED_HGLOBAL) || Has(data, id, TYMED.TYMED_ISTREAM))
            || data.GetDataPresent(DataFormats.Bitmap, false);

        static bool AnyUsable(string[] files, Func<bool> stop)
        {
            if (files.Any(GridFile.Is)) return true;
            var found = ImageLoader.Find(files, false, stop);
            return found.Files.Count > 0 || found.Folders.Count > 0;
        }

        static FORMATETC Form(int id, TYMED kind) => new FORMATETC { cfFormat = unchecked((short)id), dwAspect = DVASPECT.DVASPECT_CONTENT, lindex = -1, tymed = kind };

        static bool Has(IDataObject data, int id, TYMED kind)
        {
            var form = Form(id, kind);
            return data is ComDataObject com && com.QueryGetData(ref form) == 0;
        }

        /// <summary>
        /// A form of the picture as bytes, or null when there is none. Asked for the way Windows does it, not with WPF's
        /// GetData: that copies everything whatever its size, and turns data that says it is a .NET object into one.
        /// </summary>
        static byte[] Bytes(IDataObject data, int id)
        {
            foreach (var kind in new[] { TYMED.TYMED_HGLOBAL, TYMED.TYMED_ISTREAM })
            {
                if (!Has(data, id, kind)) continue;
                var form = Form(id, kind);
                STGMEDIUM medium;
                try { ((ComDataObject)data).GetData(ref form, out medium); }
                catch (ExternalException ex) when (!Held(ex)) { continue; } // it was promised, but isn't there
                try
                {
                    if (medium.unionmember == IntPtr.Zero) continue;
                    var bytes = medium.tymed == TYMED.TYMED_ISTREAM ? OfStream(medium.unionmember) : OfMemory(medium.unionmember);
                    if (bytes != null && bytes.Length > 0) return bytes;
                }
                finally { ReleaseStgMedium(ref medium); }
            }
            return null;
        }

        static ClipboardException TooBig(string size = null) => new ClipboardException($"the picture on the clipboard is too big{size}. A picture can have at most {MaxPixels / 1_000_000:N0} megapixels, and {MaxSide:N0} pixels on a side.");

        static byte[] OfMemory(IntPtr handle)
        {
            long size = (long)GlobalSize(handle).ToUInt64();
            if (size == 0) return null;
            if (size > MaxBytes) throw TooBig();
            var from = GlobalLock(handle);
            if (from == IntPtr.Zero) return null;
            try
            {
                var bytes = new byte[size];
                Marshal.Copy(from, bytes, 0, bytes.Length);
                return bytes;
            }
            finally { GlobalUnlock(handle); }
        }

        static byte[] OfStream(IntPtr pointer)
        {
            var stream = (IStream)Marshal.GetObjectForIUnknown(pointer);
            var count = Marshal.AllocHGlobal(sizeof(int));
            try
            {
                stream.Seek(0, 0, IntPtr.Zero);
                var all = new MemoryStream();
                var part = new byte[1 << 16];
                while (true)
                {
                    stream.Read(part, part.Length, count);
                    int n = Marshal.ReadInt32(count);
                    if (n <= 0) return all.ToArray();
                    if (all.Length + n > MaxBytes) throw TooBig();
                    all.Write(part, 0, n);
                }
            }
            finally
            {
                Marshal.FreeHGlobal(count);
                Marshal.ReleaseComObject(stream);
            }
        }

        [DllImport("kernel32.dll")] static extern IntPtr GlobalLock(IntPtr handle);
        [DllImport("kernel32.dll")] static extern bool GlobalUnlock(IntPtr handle);
        [DllImport("kernel32.dll")] static extern UIntPtr GlobalSize(IntPtr handle);
        [DllImport("ole32.dll")] static extern void ReleaseStgMedium(ref STGMEDIUM medium);

        static void CheckSize(long width, long height)
        {
            if (width <= 0 || height <= 0) throw new FormatException("no size a picture can have");
            if (width > MaxSide || height > MaxSide || width * height > MaxPixels) throw TooBig($" ({width:N0} × {height:N0} px)");
        }

        static readonly byte[] PngStart = { 0x89, (byte)'P', (byte)'N', (byte)'G', 13, 10, 26, 10, 0, 0, 0, 13, (byte)'I', (byte)'H', (byte)'D', (byte)'R' };

        static BitmapSource FromPng(byte[] d)
        {
            if (d == null) return null;
            // The size from the header, before a decoder makes room for that many pixels.
            if (d.Length < 24 || !d.Take(PngStart.Length).SequenceEqual(PngStart)) throw new FormatException("not a PNG image");
            long Side(int at) => (long)d[at] << 24 | (long)d[at + 1] << 16 | (long)d[at + 2] << 8 | d[at + 3];
            long width = Side(16), height = Side(20);
            CheckSize(width, height);
            var frame = BitmapDecoder.Create(new MemoryStream(d), BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad).Frames[0];
            if (frame.PixelWidth != width || frame.PixelHeight != height) throw new FormatException("another size than it said");
            return frame;
        }

        static BitmapSource FromDib(byte[] d)
        {
            if (d == null) return null;
            var (width, height) = Dib.Size(d);
            CheckSize(width, Math.Abs(height));
            var dib = Dib.Read(d);
            return BitmapSource.Create(dib.Width, dib.Height, 96, 96, dib.HasAlpha ? PixelFormats.Bgra32 : PixelFormats.Bgr32, null, dib.Pixels, dib.Width * 4);
        }

        /// <summary>The picture as Windows' own kind of bitmap, for a program that offers nothing else.</summary>
        static BitmapSource FromWindows(IDataObject data)
        {
            if (!data.GetDataPresent(DataFormats.Bitmap, false)) return null;
            BitmapSource bmp;
            try { bmp = data.GetData(DataFormats.Bitmap, false) as BitmapSource; }
            catch (ExternalException ex) when (!Held(ex)) { return null; }
            if (bmp == null) return null;
            CheckSize(bmp.PixelWidth, bmp.PixelHeight);
            if (bmp.Format != PixelFormats.Bgra32 && bmp.Format != PixelFormats.Pbgra32) return bmp;
            // The same as in a DIB: all zeros are an opaque picture.
            var px = new byte[bmp.PixelWidth * bmp.PixelHeight * 4];
            bmp.CopyPixels(px, bmp.PixelWidth * 4, 0);
            return Dib.MeansAlpha(px) ? bmp : BitmapSource.Create(bmp.PixelWidth, bmp.PixelHeight, 96, 96, PixelFormats.Bgr32, null, px, bmp.PixelWidth * 4);
        }

        // ───────────────────────── putting the grid there ─────────────────────────

        /// <summary>The size that a picture of so many units is drawn in; the same rounding as in <see cref="Renderer"/>.</summary>
        static double Pixels(double width, double height, double scale) => Math.Max(1, Math.Round(width * scale)) * Math.Max(1, Math.Round(height * scale));

        /// <summary>The scale, or the nearest one below it at which the picture has no more than <see cref="MaxCopyPixels"/>.</summary>
        internal static double FitScale(double width, double height, double scale)
        {
            if (Pixels(width, height, scale) <= MaxCopyPixels) return scale;
            scale = Math.Min(scale, Math.Sqrt(MaxCopyPixels / (width * height)));
            while (Pixels(width, height, scale) > MaxCopyPixels) scale *= 0.9999; // both sides can have been rounded up
            return scale;
        }

        /// <summary>
        /// Draws the grid as an export does, at most <see cref="MaxCopyPixels"/> big, and puts it on the clipboard: as a PNG,
        /// which keeps a transparent background, and as a plain bitmap on white for programs that don't read that.
        /// Returns the size of the picture.
        /// </summary>
        public static async Task<(int width, int height)> CopyGrid(GridSettings s, IList<ImageItem> items, double scale, Action<string> report, CancellationToken cancel)
        {
            try
            {
                return await Renderer.RunSta(() =>
                {
                    var layout = GridLayout.Compute(s, items);
                    var bmp = Renderer.Render(s, items, FitScale(layout.Width, layout.Height, scale), false, report, cancel: cancel);
                    report?.Invoke("Putting the image on the clipboard…");
                    var data = Forms(bmp, s.Transparent, cancel);
                    cancel.ThrowIfCancellationRequested(); // the last point where a stop is honoured
                    Retry(() => { Write(data); return true; });
                    return (bmp.PixelWidth, bmp.PixelHeight);
                });
            }
            finally
            {
                _ = Task.Run(() => { GC.Collect(); GC.WaitForPendingFinalizers(); }); // as after an export
            }
        }

        static DataObject Forms(BitmapSource bmp, bool transparent, CancellationToken cancel)
        {
            var data = new DataObject();
            data.SetData("PNG", Renderer.EncodePng(bmp, transparent, cancel), false);
            int w = bmp.PixelWidth;
            var line = new byte[w * 4];
            // Windows makes its other bitmap forms from this one by itself.
            data.SetData(DataFormats.Dib, new MemoryStream(Dib.OnWhite(w, bmp.PixelHeight, y =>
            {
                cancel.ThrowIfCancellationRequested();
                bmp.CopyPixels(new Int32Rect(0, y, w, 1), line, line.Length, 0);
                return line;
            })), false);
            return data;
        }
    }
}
