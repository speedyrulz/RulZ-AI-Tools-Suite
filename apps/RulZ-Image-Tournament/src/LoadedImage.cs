using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows.Media.Imaging;

namespace RulZ.ImageTournament
{
    // An image decoded fully into memory (so the file is never locked and can be moved or
    // deleted), plus progressively halved copies used to draw quickly when zoomed out.
    sealed class LoadedImage : IDisposable
    {
        static readonly HashSet<string> Extensions = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".dib", ".gif", ".tif", ".tiff",
            ".webp", ".heic", ".heif", ".avif", ".jxr", ".wdp", ".ico",
        };

        const int OrientationTag = 0x0112;
        const int SmallestMip = 1024;

        readonly List<Bitmap> _mips = new List<Bitmap>();
        readonly List<Size> _sizes = new List<Size>();

        public string Path { get; private set; }
        public long FileSize { get; private set; }
        public string Error { get; private set; }
        public Bitmap Bitmap { get { return _mips.Count > 0 ? _mips[0] : null; } }
        public IList<Bitmap> Mips { get { return _mips; } }
        // The sizes of Mips. GDI+ refuses even to say how big a bitmap is while another thread draws it ("Object is
        // currently in use elsewhere"), and CompareView draws the next pair on a worker thread, so the window asks here.
        public IList<Size> Sizes { get { return _sizes; } }
        public Size Size { get { return _sizes.Count > 0 ? _sizes[0] : Size.Empty; } }
        public string FileName { get { return System.IO.Path.GetFileName(Path); } }

        public static bool IsImageFile(string path)
        {
            return Extensions.Contains(System.IO.Path.GetExtension(path));
        }

        public static string FileDialogFilter
        {
            get { return "Images|*" + string.Join(";*", Extensions) + "|All files|*.*"; }
        }

        // A placeholder for a decode that was skipped because the image stopped being wanted before it started.
        public static LoadedImage NotLoaded(string path)
        {
            return new LoadedImage { Path = path, Error = "Not loaded." };
        }

        public static LoadedImage Load(string path)
        {
            var image = new LoadedImage { Path = path };
            try
            {
                byte[] data = File.ReadAllBytes(path);
                image.FileSize = data.Length;
                Bitmap bmp = DecodeGdi(data) ?? DecodeWic(data);
                image._mips.Add(bmp);
                while (Math.Max(bmp.Width, bmp.Height) > SmallestMip)
                {
                    bmp = Half(bmp);
                    image._mips.Add(bmp);
                }
                foreach (var m in image._mips) image._sizes.Add(m.Size);
            }
            catch (Exception ex)
            {
                image.Dispose();
                image.Error = ex is NotSupportedException || ex is FileFormatException || ex is COMException
                    ? "Unsupported or damaged image."
                    : ex is OverflowException || ex is OutOfMemoryException ? "The image is too large to open."
                    : ex.Message;
            }
            return image;
        }

        public void Dispose()
        {
            foreach (var m in _mips) m.Dispose();
            _mips.Clear();
            _sizes.Clear();
        }

        static Bitmap DecodeGdi(byte[] data)
        {
            try
            {
                using (var ms = new MemoryStream(data))
                using (var img = Image.FromStream(ms, false, true))
                {
                    Bitmap bmp = ToPArgb(img);
                    try
                    {
                        if (Array.IndexOf(img.PropertyIdList, OrientationTag) >= 0)
                        {
                            byte[] v = img.GetPropertyItem(OrientationTag).Value;
                            if (v != null && v.Length >= 2) Orient(bmp, BitConverter.ToUInt16(v, 0));
                        }
                        return bmp;
                    }
                    catch { bmp.Dispose(); throw; } // don't leave a full-size bitmap to the finalizer
                }
            }
            catch (ArgumentException) { return null; }      // GDI+ reports unknown formats this way
            catch (OutOfMemoryException) { return null; }   // ...or this way
            catch (ExternalException) { return null; }
        }

        // Windows Imaging Component handles formats GDI+ can't, e.g. WebP and HEIC (with codec installed).
        static Bitmap DecodeWic(byte[] data)
        {
            using (var ms = new MemoryStream(data))
            {
                // No cache: the pixels are decoded straight into bmp below, while ms is still open. With OnLoad they were
                // first decoded into a full-size copy of WPF's own (10 to 16% more time for a photo, measured).
                var decoder = BitmapDecoder.Create(ms, BitmapCreateOptions.PreservePixelFormat | BitmapCreateOptions.IgnoreColorProfile, BitmapCacheOption.None);
                if (decoder.Frames.Count == 0) throw new FileFormatException(); // cut short: without a cache that is no error
                BitmapFrame frame = decoder.Frames[0];
                var src = new FormatConvertedBitmap(frame, System.Windows.Media.PixelFormats.Pbgra32, null, 0);
                int w = src.PixelWidth, h = src.PixelHeight;
                // GDI+ holds at most 2 GB in a bitmap and reports more as "Parameter is not valid."
                if ((long)w * h * 4 > int.MaxValue) throw new OverflowException();
                var bmp = new Bitmap(w, h, PixelFormat.Format32bppPArgb);
                try
                {
                    var bits = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
                    try { src.CopyPixels(System.Windows.Int32Rect.Empty, bits.Scan0, checked(bits.Stride * h), bits.Stride); }
                    finally { bmp.UnlockBits(bits); }

                    try
                    {
                        var meta = frame.Metadata as BitmapMetadata;
                        object o = meta != null ? meta.GetQuery("System.Photo.Orientation") : null;
                        if (o != null) Orient(bmp, Convert.ToInt32(o));
                    }
                    catch (NotSupportedException) { }
                    catch (InvalidOperationException) { }
                    catch (ArgumentException) { }
                    return bmp;
                }
                catch { bmp.Dispose(); throw; } // don't leave a full-size bitmap to the finalizer
            }
        }

        static void Orient(Bitmap bmp, int exifOrientation)
        {
            switch (exifOrientation)
            {
                case 2: bmp.RotateFlip(RotateFlipType.RotateNoneFlipX); break;
                case 3: bmp.RotateFlip(RotateFlipType.Rotate180FlipNone); break;
                case 4: bmp.RotateFlip(RotateFlipType.Rotate180FlipX); break;
                case 5: bmp.RotateFlip(RotateFlipType.Rotate90FlipX); break;
                case 6: bmp.RotateFlip(RotateFlipType.Rotate90FlipNone); break;
                case 7: bmp.RotateFlip(RotateFlipType.Rotate270FlipX); break;
                case 8: bmp.RotateFlip(RotateFlipType.Rotate270FlipNone); break;
            }
        }

        // Premultiplied ARGB is the format GDI+ draws fastest.
        static Bitmap ToPArgb(Image img)
        {
            var bmp = new Bitmap(img.Width, img.Height, PixelFormat.Format32bppPArgb);
            try
            {
                if (!CopyPixels(img as Bitmap, bmp)) DrawPixels(img, bmp);
                return bmp;
            }
            catch { bmp.Dispose(); throw; }
        }

        // Has GDI+ convert the pixels straight into bmp: the same bytes as drawing them, in up to a fifth less
        // decoding time (measured). False if it can't for this image.
        static bool CopyPixels(Bitmap img, Bitmap bmp)
        {
            if (img == null) return false; // a metafile
            var all = new Rectangle(0, 0, bmp.Width, bmp.Height);
            var bits = bmp.LockBits(all, ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
            try
            {
                img.LockBits(all, ImageLockMode.ReadOnly | ImageLockMode.UserInputBuffer, PixelFormat.Format32bppPArgb, bits);
                img.UnlockBits(bits);
                return true;
            }
            catch (ArgumentException) { return false; }
            catch (ExternalException) { return false; }
            finally { bmp.UnlockBits(bits); }
        }

        static void DrawPixels(Image img, Bitmap bmp)
        {
            using (var g = Graphics.FromImage(bmp))
            {
                g.CompositingMode = CompositingMode.SourceCopy;
                g.InterpolationMode = InterpolationMode.NearestNeighbor;
                g.PixelOffsetMode = PixelOffsetMode.Half;
                g.DrawImage(img, new Rectangle(0, 0, img.Width, img.Height), 0, 0, img.Width, img.Height, GraphicsUnit.Pixel);
            }
        }

        // Halves with a 2x2 box average on the premultiplied pixels (about 10x faster than GDI+, within 1 per
        // channel of it). Sides under 2 or any other pixel format go through GDI+.
        internal static Bitmap Half(Bitmap src)
        {
            if (src.Width < 2 || src.Height < 2 || src.PixelFormat != PixelFormat.Format32bppPArgb) return HalfGdi(src);
            int w = src.Width / 2, h = src.Height / 2;
            var bmp = new Bitmap(w, h, PixelFormat.Format32bppPArgb);
            try
            {
                BitmapData s = null, d = null;
                try
                {
                    s = src.LockBits(new Rectangle(0, 0, src.Width, src.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb);
                    d = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
                    BoxRows(s, d, w, h);
                }
                finally
                {
                    if (d != null) bmp.UnlockBits(d);
                    if (s != null) src.UnlockBits(s);
                }
                return bmp;
            }
            catch { bmp.Dispose(); throw; }
        }

        // Rows are shared out over the processors once there are enough of them to be worth it.
        static void BoxRows(BitmapData s, BitmapData d, int w, int h)
        {
            IntPtr from = s.Scan0, to = d.Scan0;
            int ss = s.Stride, ds = d.Stride;
            int parts = (long)w * h < 500000 ? 1 : Math.Min(4, Environment.ProcessorCount);
            if (parts == 1) { BoxRows(from, ss, to, ds, w, 0, h); return; }
            Parallel.For(0, parts, i => BoxRows(from, ss, to, ds, w, (int)((long)h * i / parts), (int)((long)h * (i + 1) / parts)));
        }

        // Two channels at a time: each has 16 bits of the sum, and four bytes and the rounding need only 10.
        static unsafe void BoxRows(IntPtr from, int ss, IntPtr to, int ds, int w, int y0, int y1)
        {
            const uint Two = 0x00FF00FF, Half = 0x00020002;
            for (int y = y0; y < y1; y++)
            {
                uint* a = (uint*)((byte*)from + 2L * y * ss), b = (uint*)((byte*)a + ss), o = (uint*)((byte*)to + (long)y * ds), end = o + w;
                for (; o < end; o++, a += 2, b += 2)
                {
                    uint p = a[0], q = a[1], r = b[0], t = b[1];
                    uint rb = (p & Two) + (q & Two) + (r & Two) + (t & Two) + Half;
                    uint ag = ((p >> 8) & Two) + ((q >> 8) & Two) + ((r >> 8) & Two) + ((t >> 8) & Two) + Half;
                    *o = ((rb >> 2) & Two) | ((ag << 6) & ~Two);
                }
            }
        }

        internal static Bitmap HalfGdi(Bitmap src)
        {
            int w = Math.Max(1, src.Width / 2), h = Math.Max(1, src.Height / 2);
            var bmp = new Bitmap(w, h, PixelFormat.Format32bppPArgb);
            try
            {
                using (var g = Graphics.FromImage(bmp))
                {
                    g.CompositingMode = CompositingMode.SourceCopy;
                    // At exactly 2:1 with half-pixel offsets, bilinear samples the centre of each 2x2 block,
                    // i.e. a box filter: the same quality as bicubic here at a fraction of the cost. It never
                    // samples outside the image, so no edge-clamping ImageAttributes are needed; leaving them
                    // out makes each halving 3-6x faster (measured), and mips are most of an image's load time.
                    g.InterpolationMode = InterpolationMode.Bilinear;
                    g.PixelOffsetMode = PixelOffsetMode.Half;
                    g.DrawImage(src, new Rectangle(0, 0, w, h), 0, 0, src.Width, src.Height, GraphicsUnit.Pixel);
                }
                return bmp;
            }
            catch { bmp.Dispose(); throw; }
        }
    }
}
