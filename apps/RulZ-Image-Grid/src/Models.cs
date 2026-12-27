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
        public bool FitRows; // each row is as high as its own highest image, instead of all rows the same
        public int CropShape; // which of CropShapes.All the images are cropped to; 0 off
        /// <summary>
        /// The area shown enlarged, as shares of the whole image as displayed (<see cref="DetailArea"/>); null: none. It
        /// belongs to the grid's images as their labels do, so unlike the two options below it isn't remembered.
        /// </summary>
        public Rect? Detail;
        public bool DetailInstead; // the detail in place of the image, not under it
        public bool DetailOutline = true; // a line around the area on the image, with the detail under it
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

        // The heights measured for one size, width and number of lines: a rebuild asks for the same ones again. There is room
        // for the texts of the largest grid twice, as starting over halfway through a grid would measure all of it every time.
        const int MostHeights = 2 * GridFile.MaxCells;
        [ThreadStatic] static Dictionary<string, double> heights;
        [ThreadStatic] static (double size, double width, int lines) heightsFor;

        /// <summary>The height of a text under an image, as <see cref="Caption"/> lays it out.</summary>
        public static double CaptionHeight(string text, double size, double width, int lines)
        {
            if (string.IsNullOrEmpty(text)) return 0;
            if (heights == null || heights.Count > MostHeights || heightsFor != (size, width, lines))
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
        /// <summary>
        /// Every image, and every detail, is fitted in a box of <see cref="CellW"/> x <see cref="BoxH"/>. All tiles are as
        /// wide as the box. Without a detail they are also as high, or lower when each row has its own height; with a detail
        /// <see cref="RowHeight"/> says how high they are.
        /// </summary>
        public double CellW, BoxH;
        public double P, CaptionGap, LabelGap, LabelLineH, ColHeaderH, RowHeaderW;
        public double X0, Y0, Width, Height;
        public bool Upscale;
        int cropShape;
        Rect? detail; // null too when there is no image to show it of
        bool instead, outlined;

        // For all rows: how high their pictures are (images and details), how much of that the details under the images take
        // with the gap above them, and how high their texts.
        double pictureH, underH, captionH;

        // Only when each row has its own height, null otherwise: where the rows start below Y0, and the three numbers above.
        // They have one row more than the grid: the one that a drop below the last row starts.
        double[] starts, heights, unders, captions;

        public static GridLayout Compute(GridSettings s, IList<ImageItem> items) =>
            Compute(s, items.Select(i => new Size(i.PixelW, i.PixelH)).ToList(), i => items[i].Caption);

        public static GridLayout Compute(GridSettings s, IList<Cell> cells) =>
            Compute(s, cells.Select(c => c.IsEmpty ? new Size(0, 0) : new Size(c.Image.PixelW, c.Image.PixelH)).ToList(), i => cells[i].Caption);

        /// <param name="sizes">The size of each whole image, which a crop is taken from here; 0 x 0 for an empty slot.</param>
        /// <param name="caption">The text under each image, asked for only when it can take more than one line.</param>
        public static GridLayout Compute(GridSettings s, IList<Size> sizes, Func<int, string> caption = null)
        {
            var L = new GridLayout();
            L.Count = sizes.Count;
            L.Cols = Math.Max(1, s.Columns);
            L.Rows = Math.Max(1, (int)Math.Ceiling(L.Count / (double)L.Cols));
            L.P = Math.Max(0, s.Padding);
            L.Upscale = s.Upscale;
            L.cropShape = CropShapes.Known(s.CropShape);
            var shown = L.cropShape == 0 ? sizes : sizes.Select(z => L.Shown(z.Width, z.Height)).ToList();
            bool any = shown.Any(z => z.Width > 0 && z.Height > 0);
            L.CellW = any ? Math.Round(shown.Max(z => z.Width)) : 400;
            L.BoxH = any ? Math.Round(shown.Max(z => z.Height)) : 300;
            if (any && s.Detail != null)
            {
                L.detail = s.Detail;
                L.instead = s.DetailInstead;
                L.outlined = s.DetailOutline && !s.DetailInstead;
            }

            double lineH = 0;
            bool measure = false; // one line needs no measuring
            if (s.ShowCaptions)
            {
                L.CaptionGap = Math.Round(s.CaptionFont * 0.3);
                L.CaptionLines = Math.Max(1, Math.Min(Limits.CaptionLines, s.CaptionLines));
                lineH = TextMetrics.LineHeight(s.CaptionFont, false);
                measure = L.CaptionLines > 1 && caption != null;
            }
            // The room for the texts under some of the images: no more than the longest one needs.
            double TextRoom(int from, int to)
            {
                if (!s.ShowCaptions) return 0;
                double textH = lineH;
                if (measure)
                    for (int i = from; i < to; i++)
                        textH = Math.Max(textH, TextMetrics.CaptionHeight(caption(i), s.CaptionFont, L.CellW, L.CaptionLines));
                return L.CaptionGap + Math.Ceiling(textH);
            }
            L.LabelGap = Math.Max(L.P, Math.Round(s.LabelFont * 0.4));
            L.LabelLineH = Math.Ceiling(TextMetrics.LineHeight(s.LabelFont, true));
            bool HasLabel(int r) => s.ShowRowLabels && s.RowLabel(r).Length > 0;
            if (s.FitRows) L.FitRows(sizes, shown, TextRoom, HasLabel);
            else L.SameRows(sizes, TextRoom, HasLabel);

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
            // Where a next row would start is one padding below the last one: the bottom edge.
            L.Height = s.FitRows ? L.RowY(L.Rows) : L.Y0 + L.Rows * (L.pictureH + L.captionH) + (L.Rows - 1) * L.P + L.P;
            return L;
        }

        /// <summary>Gives all rows the same height: that of the box, with room for the highest detail or as high as that.</summary>
        void SameRows(IList<Size> sizes, Func<int, int, double> textRoom, Func<int, bool> hasLabel)
        {
            captionH = textRoom(0, Count);
            pictureH = BoxH;
            if (detail == null) return;
            double highest = HighestDetail(sizes, 0, Count);
            if (instead) pictureH = Enumerable.Range(0, Rows).Any(hasLabel) ? Math.Max(highest, LabelRoom) : highest;
            else pictureH += underH = DetailGap + highest;
        }

        /// <summary>Gives every row the height of its own images and texts, and at least that of its label if it has one.</summary>
        void FitRows(IList<Size> sizes, IList<Size> shown, Func<int, int, double> textRoom, Func<int, bool> hasLabel)
        {
            starts = new double[Rows + 1];
            heights = new double[Rows + 1];
            unders = new double[Rows + 1];
            captions = new double[Rows + 1];
            for (int r = 0; r < Rows; r++)
            {
                int from = r * Cols, to = Math.Min(Count, from + Cols);
                double details = detail == null ? 0 : HighestDetail(sizes, from, to);
                if (instead) heights[r] = details;
                else
                {
                    for (int i = from; i < to; i++)
                        if (shown[i].Width > 0 && shown[i].Height > 0) heights[r] = Math.Max(heights[r], Fitted(shown[i], Upscale).Height);
                    if (details > 0) unders[r] = DetailGap + details; // none for a row of empty slots
                }
                captions[r] = textRoom(from, to);
            }
            captions[Rows] = textRoom(0, 0);
            double highest = heights.Max();
            if (highest == 0) highest = BoxH; // no images at all
            for (int r = 0; r <= Rows; r++)
            {
                if (heights[r] == 0) heights[r] = highest; // only empty slots
                // Labels beside very low images would be drawn over each other. Not for the editor's placeholders: they aren't
                // exported, so the rows would differ. And never higher than without the option.
                if (r < Rows && hasLabel(r)) heights[r] = Math.Max(heights[r], LabelRoom);
                // The label is beside the image, so only now the detail under it.
                heights[r] += unders[r];
                if (r > 0) starts[r] = starts[r - 1] + heights[r - 1] + captions[r - 1] + P;
            }
        }

        double LabelRoom => Math.Min(BoxH, LabelLineH);

        /// <summary>Between an image and its detail: closer than the images are to each other, so it shows what belongs together.</summary>
        double DetailGap => Math.Round(P / 2);

        /// <summary>The height of the highest detail of these images; 0 when they are all empty slots.</summary>
        double HighestDetail(IList<Size> sizes, int from, int to)
        {
            double highest = 0;
            for (int i = from; i < to; i++)
                if (sizes[i].Width > 0 && sizes[i].Height > 0) highest = Math.Max(highest, FittedDetail(AreaOfDetail((int)sizes[i].Width, (int)sizes[i].Height)).Height);
            return highest;
        }

        Int32Rect AreaOfDetail(int w, int h) => DetailArea.In(detail.Value, w, h);

        /// <summary>A detail is there to be seen large, so it always fills the box, also where small images aren't enlarged.</summary>
        Size FittedDetail(Int32Rect area) => Fitted(new Size(area.Width, area.Height), true);

        /// <summary>The size of the part of an image that is shown.</summary>
        Size Shown(double w, double h)
        {
            if (cropShape == 0 || w <= 0 || h <= 0) return new Size(w, h);
            var area = CropShapes.Area((int)w, (int)h, cropShape);
            return new Size(area.Width, area.Height);
        }

        /// <summary>How big something of this size is drawn in the box that everything is fitted in.</summary>
        Size Fitted(Size shown, bool enlarge)
        {
            double sc = Math.Min(CellW / shown.Width, BoxH / shown.Height);
            if (!enlarge) sc = Math.Min(sc, 1);
            return new Size(Math.Max(1, Math.Round(shown.Width * sc)), Math.Max(1, Math.Round(shown.Height * sc)));
        }

        /// <summary>An area of each image is shown enlarged, under the image or in place of it.</summary>
        public bool HasDetail => detail != null;

        /// <summary>Each image has its detail under it, so a slot has two pictures.</summary>
        public bool DetailUnder => detail != null && !instead;

        /// <summary>
        /// The height of the tiles without their text, when all rows have the same height and there is no detail: only then it
        /// is also that of the box. <see cref="RowHeight"/> and <see cref="BoxH"/> always work.
        /// </summary>
        public double CellH => detail == null ? BoxH : throw new InvalidOperationException("With a detail the tiles aren't as high as the box that images are fitted in: use RowHeight or BoxH.");

        /// <summary>Every row has a height of its own.</summary>
        public bool RowsDiffer => starts != null;

        // There is no such number when the rows differ. Asking for it then is a mistake that must show, not a tile in the wrong place.
        double ForAllRows(double value) => starts == null ? value : throw new InvalidOperationException("Each row has its own height: use RowY, RowHeight and CaptionHeight.");

        /// <summary>The room for the text under every image, when all rows have the same height. <see cref="CaptionHeight"/> always works.</summary>
        public double CaptionH => ForAllRows(captionH);
        /// <summary>From one row to the next, when all rows have the same height. <see cref="RowY"/> always works.</summary>
        public double RowStride => ForAllRows(pictureH + captionH + P);

        public double ColX(int c) => X0 + c * (CellW + P);

        /// <summary>Where a row starts; also of rows past the last one, which are as high as a row of empty slots.</summary>
        public double RowY(int r) => Y0 + (starts == null ? r * RowStride : r <= Rows ? starts[r] : starts[Rows] + (r - Rows) * RowStep(Rows));

        /// <summary>The height of the pictures in a row, images and details: the tiles without their text.</summary>
        public double RowHeight(int r) => starts == null ? pictureH : heights[Math.Min(r, Rows)];

        /// <summary>How much of <see cref="RowHeight"/> the details under the images take, with the gap above them.</summary>
        double UnderHeight(int r) => starts == null ? underH : unders[Math.Min(r, Rows)];

        /// <summary>The room for the text under a row's images, with the gap above it.</summary>
        public double CaptionHeight(int r) => starts == null ? captionH : captions[Math.Min(r, Rows)];

        double RowStep(int r) => RowHeight(r) + CaptionHeight(r) + P;

        /// <summary>The most that one row takes, with its text and the padding under it.</summary>
        public double HighestRow => starts == null ? RowStride : Enumerable.Range(0, Rows).Max(r => RowStep(r));

        /// <summary>The height of the pictures in the lowest row and in the highest one.</summary>
        public double LowestRowHeight => starts == null ? pictureH : heights.Take(Rows).Min();
        public double HighestRowHeight => starts == null ? pictureH : heights.Take(Rows).Max();

        /// <summary>The row that starts at this distance below the first one's start, or last before it: -1 above the first one, and at most the one below the last.</summary>
        int RowAt(double y)
        {
            if (starts == null) return (int)Math.Floor(y / RowStride);
            int at = Array.BinarySearch(starts, y); // asked for with every move of a drag, over thousands of rows
            return at >= 0 ? at : ~at - 1;
        }

        public Rect CellRect(int i) => new Rect(ColX(i % Cols), RowY(i / Cols), CellW, RowHeight(i / Cols));

        /// <summary>A whole slot: the tile with its text.</summary>
        public Rect SlotRect(int i)
        {
            var r = CellRect(i);
            r.Height += CaptionHeight(i / Cols);
            return r;
        }

        public Rect CaptionRect(int i)
        {
            int r = i / Cols;
            return new Rect(ColX(i % Cols), RowY(r) + RowHeight(r) + CaptionGap, CellW, Math.Max(1, CaptionHeight(r) - CaptionGap));
        }

        /// <summary>
        /// Where the shown part of an image goes: fitted inside its cell, centred horizontally and sitting on the caption; the
        /// whole cell for an empty slot.
        /// </summary>
        /// <param name="w">The size of the whole image: the crop is taken from it here.</param>
        public Rect ImageRect(int i, double w, double h)
        {
            var cell = CellRect(i);
            if (w <= 0 || h <= 0) return cell;
            if (instead) throw new InvalidOperationException("The detail is shown in place of the image: use Parts.");
            return Placed(cell, Fitted(Shown(w, h), Upscale), cell.Height - UnderHeight(i / Cols));
        }

        /// <summary>Something of this size in the middle of a cell, sitting on the line this far below the cell's top.</summary>
        Rect Placed(Rect cell, Size fit, double bottom) =>
            new Rect(cell.X + Math.Round((CellW - fit.Width) / 2), cell.Y + (bottom - fit.Height), fit.Width, fit.Height);

        /// <summary>
        /// The pieces of the picture in a slot, for an image of this size: the image, then the detail under it if there is one;
        /// or only the detail, where that is shown in place of the image. None in an empty slot.
        /// </summary>
        public PicturePart[] Parts(int i, int w, int h)
        {
            if (w <= 0 || h <= 0) return new PicturePart[0];
            if (detail == null) return new[] { Image(i, w, h) };
            var area = AreaOfDetail(w, h);
            var fit = FittedDetail(area);
            var cell = CellRect(i);
            // Lower details than the row's highest stay with their image; the room they leave is above the text.
            double bottom = instead ? cell.Height : cell.Height - UnderHeight(i / Cols) + DetailGap + fit.Height;
            var part = new PicturePart(Placed(cell, fit, bottom), area, w, h);
            return instead ? new[] { part } : new[] { Image(i, w, h), part };
        }

        PicturePart Image(int i, int w, int h) => new PicturePart(ImageRect(i, w, h), CropShapes.Area(w, h, cropShape), w, h);

        /// <summary>
        /// The line around the detail's area on the image: what is between the two rectangles. Null when there is none to draw,
        /// also where a crop leaves all of the area out. It goes around the area, so that it hides nothing of a small one, but
        /// stays on the image: along the image's own edge it goes inside, and where the area goes on past a crop it is open.
        /// </summary>
        public (Rect Outer, Rect Inner)? Outline(int i, int w, int h)
        {
            if (detail == null || !outlined || w <= 0 || h <= 0) return null;
            var image = Image(i, w, h);
            Rect at = image.At;
            Int32Rect all = image.Area, area = AreaOfDetail(w, h);
            // In proportion to the tile, so it is as visible in a small picture of the grid as in a large one. Thinner on an image
            // that is much smaller than its tile.
            double line = Math.Max(1, Math.Min(Math.Round(Math.Max(CellW, BoxH) / 150), Math.Min(at.Width, at.Height) / 20));

            // One direction of it: the line's outer and inner edges at both ends.
            bool Along(int start, int length, int first, int count, double pos, double size, out double from, out double to, out double inFrom, out double inTo)
            {
                int a = Math.Max(start, first), b = Math.Min(start + length, first + count);
                double p = pos + (a - first) * size / count, q = pos + (b - first) * size / count, inside = (q - p) / 4;
                from = Math.Max(pos, p - line);
                to = Math.Min(pos + size, q + line);
                inFrom = start < first ? pos : p + Math.Min(inside, line - (p - from));
                inTo = start + length > first + count ? pos + size : q - Math.Min(inside, line - (to - q));
                return b > a;
            }
            if (!Along(area.X, area.Width, all.X, all.Width, at.X, at.Width, out double left, out double right, out double inLeft, out double inRight) ||
                !Along(area.Y, area.Height, all.Y, all.Height, at.Y, at.Height, out double top, out double bottom, out double inTop, out double inBottom)) return null;
            return (new Rect(new Point(left, top), new Point(right, bottom)), new Rect(new Point(inLeft, inTop), new Point(inRight, inBottom)));
        }

        public Rect ColHeaderRect(int c) => new Rect(ColX(c), P, CellW, LabelLineH);
        /// <summary>Beside the images, also when there are details under them.</summary>
        public Rect RowHeaderRect(int r) => new Rect(P, RowY(r), Math.Max(1, RowHeaderW - LabelGap), RowHeight(r) - UnderHeight(r));

        /// <summary>Index of the tile (which can be an empty slot) under the point, or -1.</summary>
        public int HitTest(Point p)
        {
            if (p.X < X0 || p.Y < Y0) return -1;
            int c = (int)Math.Floor((p.X - X0) / (CellW + P));
            int r = RowAt(p.Y - Y0);
            if (c < 0 || c >= Cols || r < 0) return -1;
            if (p.X > ColX(c) + CellW || p.Y > RowY(r) + RowHeight(r) + CaptionHeight(r)) return -1;
            int i = r * Cols + c;
            return i < Count ? i : -1;
        }

        /// <summary>Index of the tile whose text is under the point, or -1.</summary>
        public int CaptionAt(Point p)
        {
            int i = HitTest(p);
            if (i < 0) return -1;
            int r = i / Cols;
            return CaptionHeight(r) > 0 && p.Y > RowY(r) + RowHeight(r) ? i : -1;
        }

        /// <summary>Nearest grid slot to the point, clamped to [0, maxIndex].</summary>
        public int DropIndex(Point p, int maxIndex)
        {
            int c = (int)Math.Floor((p.X - X0 + P / 2) / (CellW + P));
            int r = RowAt(p.Y - Y0 + P / 2); // half of the padding above a row belongs to it
            c = Math.Max(0, Math.Min(Cols - 1, c));
            r = Math.Max(0, r);
            return Math.Max(0, Math.Min(maxIndex, r * Cols + c));
        }
    }
}
