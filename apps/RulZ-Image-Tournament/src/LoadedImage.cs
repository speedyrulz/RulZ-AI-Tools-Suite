using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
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
        const int MaxTextChunk = 32 * 1024 * 1024; // a PNG text chunk with settings is not read beyond this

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
        public bool IsPngFile { get; private set; } // by its first bytes, whatever its name says
        // What the image was made with, as the PNG's text says; null if it doesn't, or for another format.
        public GenerationInfo Generation { get; private set; }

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
                Bitmap bmp;
                bool codec;
                // The file's bytes are let go before the halved copies are made.
                using (var data = FileCopy.Read(path))
                {
                    image.FileSize = data.Length;
                    bmp = DecodeDirect(data) ?? DecodeGdi(data);
                    codec = bmp == null;
                    if (codec) bmp = DecodeWic(data);
                    ReadGeneration(data, image); // from the bytes already in memory, after the pixels
                }
                // A codec may keep its decoded picture until its finalizer runs (WebP's does: 185 MB for 24 megapixels),
                // and WPF offers no other way to let go of it. The managed heap is small, so this takes milliseconds.
                if (codec) GC.Collect();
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
                    ? (NeedsExtension(path)
                        ? "Windows couldn't read this image. HEIC, HEIF and AVIF need an extension from the Microsoft Store. If it is installed, the file may be damaged."
                        : "Unsupported or damaged image.")
                    : ex is OverflowException || ex is OutOfMemoryException ? "The image is too large to open."
                    : ex.Message;
            }
            return image;
        }

        // The formats Windows only opens with a codec extension the user installs.
        static bool NeedsExtension(string path)
        {
            return new[] { ".heic", ".heif", ".avif" }.Contains(System.IO.Path.GetExtension(path), StringComparer.OrdinalIgnoreCase);
        }

        // GDI+ reports too little memory for the pixels as "Parameter is not valid."; the size itself is always valid here.
        internal static Bitmap NewBitmap(int w, int h)
        {
            try { return new Bitmap(w, h, PixelFormat.Format32bppPArgb); }
            catch (ArgumentException) { throw new OutOfMemoryException(); }
        }

        public void Dispose()
        {
            foreach (var m in _mips) m.Dispose();
            _mips.Clear();
            _sizes.Clear();
        }

        // WIC copying straight into our bitmap: the pixels GDI+ gives, without the decoded copy of its own that GDI+
        // holds meanwhile (a quarter to half the peak memory, measured). Only for the formats where the two agree byte
        // for byte; null for everything else, or if anything goes wrong, and then GDI+ decides.
        static Bitmap DecodeDirect(Stream data)
        {
            Bitmap bmp = null;
            try
            {
                PixelFormat format;
                Size size;
                int orientation = 0;
                // A PNG isn't opened with GDI+ at all: just for that it holds the whole file twice (measured).
                if (IsPng(data))
                {
                    if (!IsPlainPng(data, out format, out size)) return null;
                }
                else
                {
                    data.Position = 0;
                    using (var img = Image.FromStream(data, false, false)) // reads no pixels
                    {
                        if (!img.RawFormat.Equals(ImageFormat.Jpeg) && !img.RawFormat.Equals(ImageFormat.Bmp)) return null;
                        format = img.PixelFormat;
                        size = img.Size;
                        orientation = ExifOrientation(img);
                    }
                    if (format != PixelFormat.Format24bppRgb) return null;
                }

                data.Position = 0;
                var decoder = BitmapDecoder.Create(data, BitmapCreateOptions.PreservePixelFormat | BitmapCreateOptions.IgnoreColorProfile, BitmapCacheOption.None);
                BitmapFrame frame = decoder.Frames[0];
                var wanted = format == PixelFormat.Format24bppRgb ? System.Windows.Media.PixelFormats.Bgr24 : System.Windows.Media.PixelFormats.Bgra32;
                if (frame.Format != wanted || frame.PixelWidth != size.Width || frame.PixelHeight != size.Height) return null;
                bmp = CopyFrame(frame);
                Orient(bmp, orientation);
                return bmp;
            }
            catch (Exception ex)
            {
                if (bmp != null) bmp.Dispose();
                if (ex is ArgumentException || ex is OutOfMemoryException || ex is ExternalException || ex is NotSupportedException
                    || ex is FileFormatException || ex is InvalidOperationException || ex is IOException || ex is OverflowException) return null;
                throw;
            }
        }

        static bool IsPng(Stream data)
        {
            var head = new byte[8];
            data.Position = 0;
            return data.Read(head, 0, 8) == 8 && BigEndian(head, 0) == 0x89504E47 && BigEndian(head, 4) == 0x0D0A1A0A;
        }

        // The settings in a PNG's text. Only the two chunks GenerationInfo looks at are copied, behind a signature: the
        // file itself can be huge. Nothing here may stop the image from opening.
        static void ReadGeneration(Stream data, LoadedImage image)
        {
            try
            {
                if (!IsPng(data)) return;
                image.IsPngFile = true;
                var wanted = new List<KeyValuePair<long, int>>(); // where each chunk starts, and its whole size
                bool prompt = false, parameters = false, tooLarge = false;
                var head = new byte[8];
                var key = new byte[11]; // "parameters" and the zero after it
                long length = data.Length, total = 8;
                for (long at = 8; at + 8 <= length && !(prompt && parameters); )
                {
                    data.Position = at;
                    if (data.Read(head, 0, 8) != 8) break;
                    uint size = BigEndian(head, 0), type = BigEndian(head, 4);
                    if (size > length - at - 8 || type == 0x49454E44) break; // cut off, or IEND
                    if (type == 0x74455874 || type == 0x7A545874 || type == 0x69545874) // tEXt, zTXt, iTXt
                    {
                        int n = data.Read(key, 0, (int)Math.Min(size, (uint)key.Length));
                        int zero = Array.IndexOf(key, (byte)0, 0, n);
                        string keyword = zero > 0 ? System.Text.Encoding.ASCII.GetString(key, 0, zero) : "";
                        // Only the first block of each keyword counts.
                        bool first = keyword == "prompt" && !prompt || keyword == "parameters" && !parameters;
                        if (keyword == "prompt") prompt = true;
                        else if (keyword == "parameters") parameters = true;
                        if (first)
                        {
                            if (size > MaxTextChunk) tooLarge = true;
                            else
                            {
                                int whole = (int)Math.Min(12L + size, length - at);
                                wanted.Add(new KeyValuePair<long, int>(at, whole));
                                total += 12L + size;
                            }
                        }
                    }
                    at += 12L + size;
                }
                if (wanted.Count > 0)
                {
                    var png = new byte[total];
                    data.Position = 0;
                    data.Read(png, 0, 8);
                    int to = 8;
                    foreach (var chunk in wanted)
                    {
                        data.Position = chunk.Key;
                        data.Read(png, to, chunk.Value);
                        to += chunk.Value;
                    }
                    image.Generation = GenerationInfo.Read(png);
                }
                if (image.Generation == null && tooLarge) image.Generation = new GenerationInfo { Problem = "too large to read" };
            }
            catch (Exception) { } // e.g. no memory for the text: the image simply has no settings
        }

        // True for a whole 8-bit RGB or RGBA PNG with nothing in it that could make GDI+ decode other pixels, or turn
        // them: only chunks known to be harmless, and a gamma, if any, of the usual 1/2.2 (which GDI+ and WIC write
        // themselves). Reads the chunk headers and skips the data.
        static bool IsPlainPng(Stream png, out PixelFormat format, out Size size)
        {
            const uint IHDR = 0x49484452, PLTE = 0x504C5445, IDAT = 0x49444154, IEND = 0x49454E44, sRGB = 0x73524742,
                cHRM = 0x6348524D, pHYs = 0x70485973, iCCP = 0x69434350, tIME = 0x74494D45, gAMA = 0x67414D41,
                bKGD = 0x624B4744, tEXt = 0x74455874;
            format = PixelFormat.Undefined;
            size = Size.Empty;
            var b = new byte[13];
            for (long at = 8; ; )
            {
                png.Position = at;
                if (png.Read(b, 0, 8) != 8) return false;
                uint length = BigEndian(b, 0), type = BigEndian(b, 4);
                if (at + 12 + length > png.Length) return false; // cut short
                if (at == 8)
                {
                    if (type != IHDR || length != 13 || png.Read(b, 0, 13) != 13) return false;
                    uint w = BigEndian(b, 0), h = BigEndian(b, 4);
                    if (w < 1 || w > int.MaxValue || h < 1 || h > int.MaxValue || b[8] != 8 || (b[9] != 2 && b[9] != 6)) return false;
                    size = new Size((int)w, (int)h);
                    format = b[9] == 2 ? PixelFormat.Format24bppRgb : PixelFormat.Format32bppArgb;
                }
                else if (type == gAMA)
                {
                    if (length != 4 || png.Read(b, 0, 4) != 4 || BigEndian(b, 0) != 45455) return false;
                }
                else if (type == tEXt)
                {
                    // ImageMagick and others store EXIF data as text under "Raw profile type ...".
                    int n = (int)Math.Min(length, 11u);
                    if (png.Read(b, 0, n) != n || System.Text.Encoding.ASCII.GetString(b, 0, n) == "Raw profile") return false;
                }
                else if (type == IEND) return true;
                else if (type != IHDR && type != PLTE && type != IDAT && type != sRGB && type != cHRM && type != pHYs
                    && type != iCCP && type != tIME && type != bKGD) return false;
                at += 12L + length;
            }
        }

        static uint BigEndian(byte[] b, int at)
        {
            return (uint)b[at] << 24 | (uint)b[at + 1] << 16 | (uint)b[at + 2] << 8 | b[at + 3];
        }

        static Bitmap DecodeGdi(Stream data)
        {
            Bitmap bmp = null;
            try
            {
                int orientation;
                data.Position = 0;
                using (var img = Image.FromStream(data, false, true))
                {
                    bmp = ToPArgb(img);
                    orientation = ExifOrientation(img);
                }
                Orient(bmp, orientation); // only now that GDI+'s decoded copy is gone: turning takes another one
                return bmp;
            }
            catch (Exception ex)
            {
                if (bmp != null) bmp.Dispose(); // don't leave a full-size bitmap to the finalizer
                // GDI+ reports unknown formats as ArgumentException, or as OutOfMemoryException.
                if (ex is ArgumentException || ex is OutOfMemoryException || ex is ExternalException) return null;
                throw;
            }
        }

        // 0 if the image doesn't say.
        static int ExifOrientation(Image img)
        {
            if (Array.IndexOf(img.PropertyIdList, OrientationTag) < 0) return 0;
            byte[] v = img.GetPropertyItem(OrientationTag).Value;
            return v != null && v.Length >= 2 ? BitConverter.ToUInt16(v, 0) : 0;
        }

        // Windows Imaging Component handles formats GDI+ can't, e.g. WebP and HEIC (with codec installed).
        static Bitmap DecodeWic(Stream data)
        {
            data.Position = 0;
            // None: OnLoad keeps a decoded copy of every page or frame until a garbage collection.
            var decoder = BitmapDecoder.Create(data, BitmapCreateOptions.PreservePixelFormat | BitmapCreateOptions.IgnoreColorProfile, BitmapCacheOption.None);
            BitmapFrame frame = decoder.Frames[0];
            // Asked for premultiplied pixels, a codec may do the multiplying itself and round otherwise than WIC (WebP does,
            // by 1). From a cached copy it is always WIC that does it.
            bool opaque = frame.Format == System.Windows.Media.PixelFormats.Bgr24 || frame.Format == System.Windows.Media.PixelFormats.Bgr32;
            Bitmap bmp = CopyFrame(opaque ? (BitmapSource)frame : new CachedBitmap(frame, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad));
            try
            {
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

        static Bitmap CopyFrame(BitmapSource frame)
        {
            var src = new FormatConvertedBitmap(frame, System.Windows.Media.PixelFormats.Pbgra32, null, 0);
            int w = src.PixelWidth, h = src.PixelHeight;
            // GDI+ holds at most 2 GB in a bitmap and reports more as "Parameter is not valid."
            if ((long)w * h * 4 > int.MaxValue) throw new OverflowException();
            var bmp = NewBitmap(w, h);
            try
            {
                var bits = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
                try { src.CopyPixels(System.Windows.Int32Rect.Empty, bits.Scan0, checked(bits.Stride * h), bits.Stride); }
                finally { bmp.UnlockBits(bits); }
                return bmp;
            }
            catch { bmp.Dispose(); throw; }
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
            var bmp = NewBitmap(w, h);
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
            var bmp = NewBitmap(w, h);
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

        // The file's bytes outside the managed heap, so they are gone as soon as Dispose is called. A codec object still
        // waiting for its finalizer may hold the stream, so it refuses to read after that. Not derived from
        // MemoryStream, UnmanagedMemoryStream or FileStream: WPF treats those specially and may keep raw pointers.
        sealed class FileCopy : Stream
        {
            IntPtr _data;
            readonly int _length;
            long _position;

            FileCopy(int length)
            {
                _length = length;
                _data = Marshal.AllocHGlobal(Math.Max(1, length));
            }

            // Like File.ReadAllBytes, with the same errors.
            public static FileCopy Read(string path)
            {
                using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
                {
                    if (file.Length > int.MaxValue)
                        throw new IOException("The file is too long. This operation is currently limited to supporting files less than 2 gigabytes in size.");
                    var copy = new FileCopy((int)file.Length);
                    try
                    {
                        var chunk = new byte[65536];
                        for (int at = 0; at < copy._length; )
                        {
                            int n = file.Read(chunk, 0, Math.Min(chunk.Length, copy._length - at));
                            if (n == 0) throw new EndOfStreamException();
                            Marshal.Copy(chunk, 0, IntPtr.Add(copy._data, at), n);
                            at += n;
                        }
                        return copy;
                    }
                    catch { copy.Dispose(); throw; }
                }
            }

            public override bool CanRead { get { return _data != IntPtr.Zero; } }
            public override bool CanSeek { get { return _data != IntPtr.Zero; } }
            public override bool CanWrite { get { return false; } }
            public override long Length { get { return _length; } }
            public override long Position
            {
                get { return _position; }
                set { Seek(value, SeekOrigin.Begin); }
            }

            public override int Read(byte[] buffer, int offset, int count)
            {
                ThrowIfDisposed();
                if (buffer == null) throw new ArgumentNullException("buffer");
                if (offset < 0 || count < 0 || count > buffer.Length - offset) throw new ArgumentOutOfRangeException("count");
                int n = (int)Math.Max(0, Math.Min(count, _length - _position));
                if (n > 0) Marshal.Copy(IntPtr.Add(_data, (int)_position), buffer, offset, n);
                _position += n;
                return n;
            }

            public override long Seek(long offset, SeekOrigin origin)
            {
                ThrowIfDisposed();
                long to = origin == SeekOrigin.Begin ? offset : origin == SeekOrigin.Current ? _position + offset : _length + offset;
                if (to < 0) throw new IOException("Seek before the start of the file.");
                return _position = to;
            }

            void ThrowIfDisposed()
            {
                if (_data == IntPtr.Zero) throw new ObjectDisposedException("FileCopy");
            }

            public override void Flush() { }
            public override void SetLength(long value) { throw new NotSupportedException(); }
            public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }

            protected override void Dispose(bool disposing)
            {
                if (_data != IntPtr.Zero) Marshal.FreeHGlobal(_data);
                _data = IntPtr.Zero;
                base.Dispose(disposing);
            }
        }
    }
}
