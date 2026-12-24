using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace RulZImageGrid
{
    /// <summary>The limits of the grid's options, for their boxes and for what is read from a file.</summary>
    static class Limits
    {
        public const int Columns = 100, Padding = 5000, MinFont = 4, MaxFont = 2000, CaptionLines = 6;
    }

    /// <summary>All user-adjustable grid options. Sizes are in output pixels at 100% scale.</summary>
    public class GridSettings
    {
        public int Columns = 3;
        public int Padding = 20;
        public bool ShowCaptions = true;
        public double CaptionFont = 24;
        public int CaptionLines = 1; // the most lines a text under an image wraps onto before it ends in "…"
        public bool ShowColLabels = true;
        public bool ShowRowLabels = true;
        public double LabelFont = 30;
        public List<string> ColLabels = new List<string>();
        public List<string> RowLabels = new List<string>();
        public Color Background = Colors.White;
        public bool Transparent;
        public int TextColorMode; // 0 auto, 1 black, 2 white, 3 gray
        public bool Upscale = true;
        /// <summary>
        /// Keep rows and columns: an image stays in its slot whatever happens to the others, so it can't end up under
        /// another label. The grid then always has whole rows, with empty slots where there is no image.
        /// </summary>
        public bool KeepPlaces;
        public bool UserSized; // the padding and text sizes were set by hand, so automatic sizing leaves them alone

        public string ColLabel(int c) => c < ColLabels.Count ? ColLabels[c].Trim() : "";
        public string RowLabel(int r) => r < RowLabels.Count ? RowLabels[r].Trim() : "";

        public Color ResolveTextColor()
        {
            switch (TextColorMode)
            {
                case 1: return Colors.Black;
                case 2: return Colors.White;
                case 3: return Color.FromRgb(0x80, 0x80, 0x80);
            }
            if (Transparent) return Color.FromRgb(0x20, 0x20, 0x20);
            double lum = (0.299 * Background.R + 0.587 * Background.G + 0.114 * Background.B) / 255.0;
            return lum > 0.5 ? Color.FromRgb(0x1E, 0x1E, 0x1E) : Color.FromRgb(0xF0, 0xF0, 0xF0);
        }

        public GridSettings Clone()
        {
            var c = (GridSettings)MemberwiseClone();
            c.ColLabels = new List<string>(ColLabels);
            c.RowLabels = new List<string>(RowLabels);
            return c;
        }

        /// <summary>
        /// True when every option is the same. Compares all fields, so one added later can't be forgotten here (undo would
        /// then not notice it change).
        /// </summary>
        public bool SameAs(GridSettings other) => Fields.All(f =>
        {
            object a = f.GetValue(this), b = f.GetValue(other);
            // An empty label box is one empty line, a box never typed in is none: the same labels.
            if (a is List<string> x && b is List<string> y) return string.Join("\n", x) == string.Join("\n", y);
            return Equals(a, b);
        });

        static readonly System.Reflection.FieldInfo[] Fields =
            typeof(GridSettings).GetFields(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);

        /// <summary>
        /// The settings as saved. The editor keeps room for faint "Column 1" / "Row 1" placeholders, but a label
        /// set with nothing typed for any of the grid's columns (or rows) takes no space in the saved image.
        /// </summary>
        /// <param name="slotCount">The grid's slots, empty ones included: counting only the images would lose the last rows' labels.</param>
        public GridSettings ForExport(int slotCount)
        {
            var c = Clone();
            int cols = Math.Max(1, Columns);
            int rows = Math.Max(1, (int)Math.Ceiling(slotCount / (double)cols));
            if (!Enumerable.Range(0, cols).Any(i => ColLabel(i).Length > 0)) c.ShowColLabels = false;
            if (!Enumerable.Range(0, rows).Any(i => RowLabel(i).Length > 0)) c.ShowRowLabels = false;
            return c;
        }
    }

    /// <summary>
    /// One image ready to be drawn: what the loader returns and the renderer takes. The window keeps <see cref="Cell"/>s
    /// and makes these from them.
    /// </summary>
    public class ImageItem
    {
        public string Path;
        public string Name;
        public string Text;          // typed over the file name; null: not
        public int PixelW, PixelH;   // display size (after EXIF orientation)
        public int Orientation = 1;  // EXIF orientation tag
        public BitmapSource Thumb;
        internal bool Refused;       // see ImageRecord.Refused

        /// <summary>What is written under the image.</summary>
        public string Caption => Text ?? Name;

        /// <summary>An empty slot: it takes its place in the grid, and nothing is drawn there.</summary>
        public static ImageItem Gap() => new ImageItem { Name = "" };

        public bool IsEmpty => PixelW <= 0 || PixelH <= 0;
    }

    public static class TextMetrics
    {
        // One pair per thread: the editor draws every file name each rebuild, and the export runs on its own thread.
        [ThreadStatic] static Typeface regular, bold;

        public static Typeface Face(bool semiBold) => semiBold
            ? bold ?? (bold = new Typeface(new FontFamily("Segoe UI"), FontStyles.Normal, FontWeights.SemiBold, FontStretches.Normal))
            : regular ?? (regular = new Typeface(new FontFamily("Segoe UI"), FontStyles.Normal, FontWeights.Normal, FontStretches.Normal));

        public static FormattedText Make(string text, double size, bool bold, Brush brush, double pixelsPerDip = 1.0) =>
            new FormattedText(text ?? "", CultureInfo.CurrentUICulture, FlowDirection.LeftToRight,
                Face(bold), Math.Max(1, size), brush ?? Brushes.Black, pixelsPerDip);

        /// <summary>One line of text that ends in "…" where it doesn't fit the width.</summary>
        public static FormattedText Line(string text, double size, bool bold, Brush brush, double width, TextAlignment align, double pixelsPerDip = 1.0)
        {
            var ft = Make(text, size, bold, brush, pixelsPerDip);
            ft.MaxTextWidth = width;
            ft.MaxLineCount = 1;
            ft.Trimming = TextTrimming.CharacterEllipsis;
            ft.TextAlignment = align;
            return ft;
        }

        /// <summary>
        /// The text under an image: wrapped onto as many as <paramref name="lines"/> lines, then ended in "…". Measuring
        /// and drawing, on screen and in the export, all use this one, so they match.
        /// </summary>
        public static FormattedText Caption(string text, double size, Brush brush, double width, int lines, double pixelsPerDip = 1.0)
        {
            var ft = Line(lines > 1 ? Breakable(text, size, width) : text, size, false, brush, width, TextAlignment.Center, pixelsPerDip);
            ft.MaxLineCount = Math.Max(1, lines);
            return ft;
        }

        /// <summary>
        /// Lets words wider than the line break anywhere, by putting zero-width spaces in them: FormattedText wraps only
        /// between words when it trims, and a file name like ComfyUI_portrait_00012_ is one long word.
        /// </summary>
        static string Breakable(string text, double size, double width)
        {
            if (string.IsNullOrEmpty(text) || Width(text, size, false) <= width) return text;
            var words = text.Split(' ');
            for (int i = 0; i < words.Length; i++)
            {
                if (words[i].Length < 2 || Width(words[i], size, false) <= width) continue;
                // Only between plain letters, digits and signs (Latin, Greek, Cyrillic…), and never before an accent. A break
                // inside a joined emoji or between Arabic or Indian letters would change how they are drawn.
                var word = new StringBuilder();
                string before = null;
                for (var e = StringInfo.GetTextElementEnumerator(words[i]); e.MoveNext();)
                {
                    string part = e.GetTextElement();
                    if (before != null && before[0] < '\u0590' && part[0] < '\u0590') word.Append('\u200B');
                    word.Append(before = part);
                }
                words[i] = word.ToString();
            }
            return string.Join(" ", words);
        }

        // The heights measured for one size, width and number of lines: a rebuild asks for the same few hundred again.
        [ThreadStatic] static Dictionary<string, double> heights;
        [ThreadStatic] static (double size, double width, int lines) heightsFor;

        /// <summary>The height of a text under an image, as <see cref="Caption"/> lays it out.</summary>
        public static double CaptionHeight(string text, double size, double width, int lines)
        {
            if (string.IsNullOrEmpty(text)) return 0;
            if (heights == null || heights.Count > 5000 || heightsFor != (size, width, lines))
            {
                heights = new Dictionary<string, double>();
                heightsFor = (size, width, lines);
            }
            if (!heights.TryGetValue(text, out double h)) heights[text] = h = Caption(text, size, null, width, lines).Height;
            return h;
        }

        /// <summary>Draws the text under a tile. The export and the editor both use this, so they match.</summary>
        public static void DrawCaption(DrawingContext dc, GridLayout layout, int index, string text, double size,
            Brush brush, double pixelsPerDip = 1.0)
        {
            var cr = layout.CaptionRect(index);
            dc.DrawText(Caption(text, size, brush, cr.Width, layout.CaptionLines, pixelsPerDip), cr.TopLeft);
        }

        public static double LineHeight(double size, bool bold) => Make("Ag", size, bold, null).Height;

        public static double Width(string text, double size, bool bold) =>
            Make(text, size, bold, null).WidthIncludingTrailingWhitespace;
    }

    /// <summary>An image's file has another shape than when it was added.</summary>
    class ShapeChangedException : IOException
    {
        public ShapeChangedException(string message) : base(message) { }
    }

    /// <summary>A folder and the images in it, in name order.</summary>
    sealed class ImageFolder
    {
        public string Path, Name;
        public List<string> Files = new List<string>();
    }

    /// <summary>What was found in dropped or picked paths.</summary>
    sealed class FoundImages
    {
        public List<string> Files = new List<string>();             // all images, in the order to add them in
        public List<string> Failed = new List<string>();            // what couldn't be read, as messages
        public List<ImageFolder> Folders = new List<ImageFolder>(); // the folders that can be lined up, in name order; none: just add the images
        public int WithoutImages;                                   // folders left out of those, as they hold no images
    }

    public static class ImageLoader
    {
        public static readonly string[] Extensions =
            { ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".heic", ".heif", ".jfif", ".ico" };

        /// <summary>
        /// Longest side of the preview kept in memory for each image. The editor loads sharper copies of the
        /// tiles on screen when they're shown bigger than this, so it can stay small.
        /// </summary>
        public const int ThumbSide = 512;

        public static bool IsImage(string path) =>
            Extensions.Contains(System.IO.Path.GetExtension(path).ToLowerInvariant());

        /// <summary>Reads one image for <see cref="ReadInfoMany"/>; a test swaps in a slow stand-in.</summary>
        internal static Func<string, ImageItem> ReadOne = ReadInfo;

        static bool Rotated90(int o) => o >= 5 && o <= 8;

        /// <summary>
        /// The image files among dropped or picked paths. A folder adds its own images (not subfolders') in name order,
        /// img2 before img10. A folder or file that can't be read is listed in <c>failed</c> instead of stopping the rest.
        /// Can be slow on big or network folders, so the window calls it off the UI thread.
        /// </summary>
        public static (List<string> files, List<string> failed) FindImages(IEnumerable<string> paths)
        {
            var found = Find(paths);
            return (found.Files, found.Failed);
        }

        /// <summary>
        /// The same images, and the folders that can be lined up in rows or columns: two or more folders without loose
        /// images among them, or the subfolders of a single folder that holds no images itself.
        /// </summary>
        /// <param name="foldersAsked">Folders were asked for: the subfolders of a single folder count even beside images of its own.</param>
        /// <param name="stop">Asked before each path: true leaves the rest.</param>
        internal static FoundImages Find(IEnumerable<string> paths, bool foldersAsked = false, Func<bool> stop = null)
        {
            var found = new FoundImages();
            List<string> files = found.Files, failed = found.Failed;
            var folders = new List<ImageFolder>();
            foreach (var p in paths)
            {
                if (stop?.Invoke() ?? false) return found;
                try
                {
                    // Full paths: one given on the command line can be relative, and a file dialog changes the folder
                    // it is relative to.
                    if (File.Exists(p)) // asked first: hundreds of loose files then take one look at the disk each, not two
                    {
                        if (IsImage(p)) files.Add(System.IO.Path.GetFullPath(p)); // other files are skipped quietly
                    }
                    else if (Directory.Exists(p))
                    {
                        var folder = ListFolder(System.IO.Path.GetFullPath(p));
                        files.AddRange(folder.Files);
                        folders.Add(folder);
                    }
                    else // both say "no" when it's gone, offline or not ours to read
                        failed.Add($"{p}: not found, or no permission to open it");
                }
                catch (Exception ex) when (CantRead(ex)) { failed.Add(ex.Message); }
            }

            // A loose image has no row or column to go in, so with one among them everything is just added.
            if (files.Count > folders.Sum(f => f.Files.Count)) return found;
            folders = folders.GroupBy(f => f.Path, StringComparer.OrdinalIgnoreCase).Select(g => g.First()).ToList(); // given twice
            int needed = 2;
            bool inside = folders.Count == 1 && (foldersAsked || files.Count == 0);
            if (inside)
            {
                needed = 1;
                folders = Subfolders(folders[0].Path, failed, stop);
            }
            var full = folders.Where(f => f.Files.Count > 0).ToList();
            if (full.Count < needed) return found;
            found.WithoutImages = folders.Count - full.Count;
            // Folders of the same name in different places are told apart by the folder they are in.
            foreach (var same in full.GroupBy(f => f.Name, StringComparer.OrdinalIgnoreCase).Where(g => g.Count() > 1).ToList())
                foreach (var f in same)
                {
                    string parent = System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(f.Path) ?? "");
                    if (parent.Length > 0) f.Name = parent + "\\" + f.Name;
                }
            found.Folders = full.OrderBy(f => f.Name, new NaturalComparer()).ToList();
            if (inside) found.Files = found.Folders.SelectMany(f => f.Files).ToList();
            return found;
        }

        static bool CantRead(Exception ex) => ex is IOException || ex is UnauthorizedAccessException
            || ex is System.Security.SecurityException || ex is ArgumentException;

        static ImageFolder ListFolder(string path)
        {
            string plain = path.TrimEnd('\\', '/'), name = System.IO.Path.GetFileName(plain);
            return new ImageFolder
            {
                Path = name.Length > 0 ? plain : path, // a whole drive keeps its slash: "D:" alone is something else
                Name = name.Length > 0 ? name : path,
                Files = Directory.EnumerateFiles(path).Where(IsImage).OrderBy(f => System.IO.Path.GetFileName(f), new NaturalComparer()).ToList(),
            };
        }

        static List<ImageFolder> Subfolders(string path, List<string> failed, Func<bool> stop)
        {
            var list = new List<ImageFolder>();
            try
            {
                foreach (var d in new DirectoryInfo(path).EnumerateDirectories())
                {
                    if (stop?.Invoke() ?? false) break;
                    if ((d.Attributes & (FileAttributes.Hidden | FileAttributes.System)) != 0) continue;
                    try { list.Add(ListFolder(d.FullName)); }
                    catch (Exception ex) when (CantRead(ex)) { failed.Add(ex.Message); }
                }
            }
            catch (Exception ex) when (CantRead(ex)) { failed.Add(ex.Message); }
            return list;
        }

        /// <summary>
        /// Reads many images on several background threads at once. Results keep the order of <paramref name="files"/>.
        /// <paramref name="progress"/> is called from the worker threads with the number of files done so far.
        /// </summary>
        /// <param name="stop">Asked before each file, on the worker threads: true leaves the rest of the files unread.</param>
        public static async Task<(List<ImageItem> ok, List<string> failed)> ReadInfoMany(IList<string> files, Action<int> progress,
            Func<bool> stop = null)
        {
            var results = new ImageItem[files.Count];
            var errors = new string[files.Count];
            int done = 0;
            await OnWorkers(files.Count, i =>
            {
                try { results[i] = ReadOne(files[i]); }
                catch (Exception ex) { errors[i] = $"{System.IO.Path.GetFileName(files[i])}: {ex.Message}"; }
                progress?.Invoke(Interlocked.Increment(ref done));
            }, stop);
            return (results.Where(r => r != null).ToList(), errors.Where(e => e != null).ToList());
        }

        /// <summary>Does the work for each number under <paramref name="count"/>, in order, on several background threads at once.</summary>
        internal static Task OnWorkers(int count, Action<int> work, Func<bool> stop)
        {
            int next = -1;
            // A few threads give most of the speed-up; more would mostly add memory for big PNGs decoded at once.
            int workers = Math.Max(1, Math.Min(Math.Min(Environment.ProcessorCount, 6), count));
            var tasks = new Task<bool>[workers];
            for (int w = 0; w < workers; w++)
                tasks[w] = Renderer.RunSta(() =>
                {
                    int i;
                    while (!(stop?.Invoke() ?? false) && (i = Interlocked.Increment(ref next)) < count) work(i);
                    return true;
                });
            return Task.WhenAll(tasks);
        }

        /// <summary>Reads the size as shown (after the EXIF orientation) and the orientation, without decoding the picture.</summary>
        internal static (int w, int h, int orientation) ReadHeader(string path)
        {
            int w, h, orient = 1;
            using (var fs = Disk.OpenRead(path))
            {
                var dec = BitmapDecoder.Create(fs, BitmapCreateOptions.DelayCreation, BitmapCacheOption.None);
                var f = dec.Frames[0];
                w = f.PixelWidth;
                h = f.PixelHeight;
                try
                {
                    if (f.Metadata is BitmapMetadata md)
                    {
                        foreach (var q in new[] { "/app1/ifd/{ushort=274}", "/ifd/{ushort=274}" })
                        {
                            try
                            {
                                if (md.ContainsQuery(q))
                                {
                                    var o = md.GetQuery(q);
                                    if (o != null) orient = Convert.ToInt32(o);
                                    break;
                                }
                            }
                            catch { }
                        }
                    }
                }
                catch { }
            }
            if (orient < 1 || orient > 8) orient = 1;
            return Rotated90(orient) ? (h, w, orient) : (w, h, orient);
        }

        /// <summary>
        /// The orientation the image's file has now. An editor that turns the pixels resets the tag, and turning by the
        /// old one would turn the picture twice. A file that has another shape by now (cropped, replaced) is an error:
        /// drawn in its old place it would be stretched. The same shape in another size is fine.
        /// </summary>
        internal static int CurrentOrientation(ImageItem it) =>
            it.Refused ? throw new IOException(RefusedText) : CurrentOrientation(it.Path, it.PixelW, it.PixelH);

        /// <summary>What an image says that is on a network share the user chose not to look at.</summary>
        internal const string RefusedText = "it is on the network, and you chose not to look for it there.";

        /// <param name="wasW">The size as shown when the image was added.</param>
        internal static int CurrentOrientation(string path, int wasW, int wasH)
        {
            var (w, h, orientation) = ReadHeader(path);
            if (!SameShape(w, h, wasW, wasH))
                throw new ShapeChangedException($"its shape changed after it was added (from {wasW} × {wasH} to {w} × {h} px). " +
                    "Remove it from the grid and add it again.");
            return orientation;
        }

        /// <summary>The same shape, in any size: the height that goes with the width (or the other way round) is right to a pixel.</summary>
        internal static bool SameShape(int w, int h, int wasW, int wasH)
        {
            double sameH = (double)w * wasH / wasW, sameW = (double)h * wasW / wasH;
            return Math.Abs(h - sameH) <= 1 || Math.Abs(w - sameW) <= 1;
        }

        /// <summary>Reads dimensions and EXIF orientation, then loads a small thumbnail.</summary>
        public static ImageItem ReadInfo(string path)
        {
            var (w, h, orient) = ReadHeader(path);
            var item = new ImageItem
            {
                Path = path,
                Name = System.IO.Path.GetFileNameWithoutExtension(path),
                PixelW = w,
                PixelH = h,
                Orientation = orient,
            };
            item.Thumb = Load(path, orient, PreviewWidth(w, h));
            return item;
        }

        /// <summary>The width to load an image's preview in; 0 for full size, when the image is no bigger than a preview.</summary>
        public static int PreviewWidth(int w, int h)
        {
            double s = Math.Min(1.0, (double)ThumbSide / Math.Max(w, h));
            return s < 1 ? Math.Max(1, (int)Math.Round(w * s)) : 0;
        }

        /// <summary>
        /// Loads an image with orientation applied, to keep: it holds only the final pixels. displayWidth = 0 loads full
        /// resolution.
        /// </summary>
        public static BitmapSource Load(string path, int orientation, int displayWidth) =>
            Flatten(LoadForDrawing(path, orientation, displayWidth));

        /// <summary>
        /// A turned bitmap keeps the unturned one, and WPF keeps a turned copy once it is drawn: twice the memory. This
        /// copies the turned pixels into a plain bitmap. (A CachedBitmap would keep its source too.)
        /// </summary>
        static BitmapSource Flatten(BitmapSource src)
        {
            if (!(src is TransformedBitmap)) return src;
            int w = src.PixelWidth, h = src.PixelHeight;
            long stride = ((long)w * src.Format.BitsPerPixel + 31) / 32 * 4, size = stride * h;
            if (size > int.MaxValue) return src; // more than one copy can hold
            IntPtr buffer = Marshal.AllocHGlobal((int)size);
            try
            {
                src.CopyPixels(Int32Rect.Empty, buffer, (int)size, (int)stride);
                var flat = BitmapSource.Create(w, h, src.DpiX, src.DpiY, src.Format, src.Palette, buffer, (int)size, (int)stride);
                flat.Freeze();
                return flat;
            }
            finally { Marshal.FreeHGlobal(buffer); }
        }

        /// <summary>The same picture as <see cref="Load"/>, for drawing once: without the copy that saves memory later.</summary>
        internal static BitmapSource LoadForDrawing(string path, int orientation, int displayWidth)
        {
            var bi = new BitmapImage();
            using (var fs = Disk.OpenRead(path))
            {
                bi.BeginInit();
                bi.CacheOption = BitmapCacheOption.OnLoad;
                bi.StreamSource = fs; // stream-loaded images bypass WPF's URI cache (IgnoreImageCache would throw here)
                if (displayWidth > 0)
                {
                    if (Rotated90(orientation)) bi.DecodePixelHeight = displayWidth;
                    else bi.DecodePixelWidth = displayWidth;
                }
                bi.EndInit();
            }
            bi.Freeze();

            BitmapSource src = bi;
            Transform t = OrientationTransform(orientation);
            if (t != null)
            {
                try
                {
                    var tb = new TransformedBitmap(src, t);
                    tb.Freeze();
                    src = tb;
                }
                catch { }
            }
            return src;
        }

        static Transform OrientationTransform(int o)
        {
            var flip = new ScaleTransform(-1, 1);
            switch (o)
            {
                case 2: return flip;
                case 3: return new RotateTransform(180);
                case 4: return new ScaleTransform(1, -1);
                case 5: return new TransformGroup { Children = { new RotateTransform(90), flip } };
                case 6: return new RotateTransform(90);
                case 7: return new TransformGroup { Children = { new RotateTransform(270), flip } };
                case 8: return new RotateTransform(270);
            }
            return null;
        }
    }

    /// <summary>
    /// Computes where everything goes, in output pixels at 100% scale.
    /// Shared by the on-screen editor and the exporter so they always match.
    /// </summary>
    public class GridLayout
    {
        public int Cols, Rows, Count, CaptionLines = 1;
        public double P, CellW, CellH, CaptionGap, CaptionH, LabelGap, LabelLineH, ColHeaderH, RowHeaderW;
        public double X0, Y0, Width, Height;
        public bool Upscale;

        public static GridLayout Compute(GridSettings s, IList<ImageItem> items) =>
            Compute(s, items.Select(i => new Size(i.PixelW, i.PixelH)).ToList(), i => items[i].Caption);

        public static GridLayout Compute(GridSettings s, IList<Cell> cells) =>
            Compute(s, cells.Select(c => c.IsEmpty ? new Size(0, 0) : new Size(c.Image.PixelW, c.Image.PixelH)).ToList(), i => cells[i].Caption);

        /// <param name="sizes">The size of each image; 0 x 0 for an empty slot.</param>
        /// <param name="caption">The text under each image, asked for only when it can take more than one line.</param>
        public static GridLayout Compute(GridSettings s, IList<Size> sizes, Func<int, string> caption = null)
        {
            var L = new GridLayout();
            L.Count = sizes.Count;
            L.Cols = Math.Max(1, s.Columns);
            L.Rows = Math.Max(1, (int)Math.Ceiling(L.Count / (double)L.Cols));
            L.P = Math.Max(0, s.Padding);
            L.Upscale = s.Upscale;
            bool any = sizes.Any(z => z.Width > 0 && z.Height > 0);
            L.CellW = any ? Math.Round(sizes.Max(z => z.Width)) : 400;
            L.CellH = any ? Math.Round(sizes.Max(z => z.Height)) : 300;

            if (s.ShowCaptions)
            {
                L.CaptionGap = Math.Round(s.CaptionFont * 0.3);
                L.CaptionLines = Math.Max(1, Math.Min(Limits.CaptionLines, s.CaptionLines));
                double textH = TextMetrics.LineHeight(s.CaptionFont, false);
                // The same for every row, and no more than the longest text needs. One line needs no measuring.
                if (L.CaptionLines > 1 && caption != null)
                    for (int i = 0; i < sizes.Count; i++)
                        textH = Math.Max(textH, TextMetrics.CaptionHeight(caption(i), s.CaptionFont, L.CellW, L.CaptionLines));
                L.CaptionH = L.CaptionGap + Math.Ceiling(textH);
            }

            L.LabelGap = Math.Max(L.P, Math.Round(s.LabelFont * 0.4));
            L.LabelLineH = Math.Ceiling(TextMetrics.LineHeight(s.LabelFont, true));
            if (s.ShowColLabels)
                L.ColHeaderH = L.LabelLineH + L.LabelGap;
            if (s.ShowRowLabels)
            {
                double w = 0;
                for (int r = 0; r < L.Rows; r++)
                {
                    var text = s.RowLabel(r);
                    if (text.Length > 0) w = Math.Max(w, TextMetrics.Width(text, s.LabelFont, true));
                }
                if (w <= 0) w = TextMetrics.Width("Row 00", s.LabelFont, true); // room for the on-screen placeholder
                L.RowHeaderW = Math.Ceiling(w) + L.LabelGap;
            }

            L.X0 = L.P + L.RowHeaderW;
            L.Y0 = L.P + L.ColHeaderH;
            L.Width = L.X0 + L.Cols * L.CellW + (L.Cols - 1) * L.P + L.P;
            L.Height = L.Y0 + L.Rows * (L.CellH + L.CaptionH) + (L.Rows - 1) * L.P + L.P;
            return L;
        }

        public double RowStride => CellH + CaptionH + P;
        public double ColX(int c) => X0 + c * (CellW + P);
        public double RowY(int r) => Y0 + r * RowStride;

        public Rect CellRect(int i) => new Rect(ColX(i % Cols), RowY(i / Cols), CellW, CellH);

        public Rect CaptionRect(int i) =>
            new Rect(ColX(i % Cols), RowY(i / Cols) + CellH + CaptionGap, CellW, Math.Max(1, CaptionH - CaptionGap));

        /// <summary>Image fitted inside its cell, centred horizontally and sitting on the caption; the whole cell for an empty slot.</summary>
        public Rect ImageRect(int i, double w, double h)
        {
            var cell = CellRect(i);
            if (w <= 0 || h <= 0) return cell;
            double sc = Math.Min(CellW / w, CellH / h);
            if (!Upscale) sc = Math.Min(sc, 1);
            double iw = Math.Max(1, Math.Round(w * sc)), ih = Math.Max(1, Math.Round(h * sc));
            return new Rect(cell.X + Math.Round((CellW - iw) / 2), cell.Y + (CellH - ih), iw, ih);
        }

        public Rect ColHeaderRect(int c) => new Rect(ColX(c), P, CellW, LabelLineH);
        public Rect RowHeaderRect(int r) => new Rect(P, RowY(r), Math.Max(1, RowHeaderW - LabelGap), CellH);

        /// <summary>Index of the tile (which can be an empty slot) under the point, or -1.</summary>
        public int HitTest(Point p)
        {
            if (p.X < X0 || p.Y < Y0) return -1;
            int c = (int)Math.Floor((p.X - X0) / (CellW + P));
            int r = (int)Math.Floor((p.Y - Y0) / RowStride);
            if (c < 0 || c >= Cols || r < 0) return -1;
            if (p.X > ColX(c) + CellW || p.Y > RowY(r) + CellH + CaptionH) return -1;
            int i = r * Cols + c;
            return i < Count ? i : -1;
        }

        /// <summary>Index of the tile whose text is under the point, or -1.</summary>
        public int CaptionAt(Point p)
        {
            int i = CaptionH > 0 ? HitTest(p) : -1;
            return i >= 0 && p.Y > RowY(i / Cols) + CellH ? i : -1;
        }

        /// <summary>Nearest grid slot to the point, clamped to [0, maxIndex].</summary>
        public int DropIndex(Point p, int maxIndex)
        {
            int c = (int)Math.Floor((p.X - X0 + P / 2) / (CellW + P));
            int r = (int)Math.Floor((p.Y - Y0 + P / 2) / RowStride);
            c = Math.Max(0, Math.Min(Cols - 1, c));
            r = Math.Max(0, r);
            return Math.Max(0, Math.Min(maxIndex, r * Cols + c));
        }
    }
}
