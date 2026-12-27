using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace RulZImageGrid
{
    /// <summary>
    /// The facts about one image file: they never change once it has been read, so cells, undo steps and background
    /// threads can share one. It holds no pixels: the window keeps those, for the grid on screen only.
    /// </summary>
    public sealed class ImageRecord
    {
        public readonly string Path;
        public readonly string Name;         // the file name without its extension
        public readonly int PixelW, PixelH;  // display size (after EXIF orientation)
        public readonly int Orientation;     // EXIF orientation tag
        /// <summary>For an image that opening a grid file didn't find: the other place that file has for it, or null.</summary>
        public readonly string Beside;
        /// <summary>The image is on a network share that the user chose not to look at, so nothing may open or look for it.</summary>
        public readonly bool Refused;

        public ImageRecord(string path, string name, int pixelW, int pixelH, int orientation, string beside = null, bool refused = false)
        {
            Path = path;
            Name = name;
            PixelW = pixelW;
            PixelH = pixelH;
            Orientation = orientation;
            Beside = beside;
            Refused = refused;
        }
    }

    /// <summary>
    /// One place in the grid. A cell never changes: an edit makes a new one with the same <see cref="Id"/>, so undo steps
    /// can share the cells they have in common, and anything that runs in the background finds its cell by the id
    /// wherever it has moved to.
    /// </summary>
    public sealed class Cell
    {
        static int lastId;

        public readonly int Id;
        /// <summary>Null in an empty slot, which keeps its place in the grid without showing anything.</summary>
        public readonly ImageRecord Image;
        /// <summary>The text typed for this image; null shows the file name, and empty shows nothing.</summary>
        public readonly string Text;

        Cell(int id, ImageRecord image, string text)
        {
            Id = id;
            Image = image;
            Text = text;
        }

        public static Cell New(ImageRecord image, string text = null) => new Cell(Interlocked.Increment(ref lastId), image, text);

        /// <summary>An empty slot.</summary>
        public static Cell Gap() => New(null);

        public bool IsEmpty => Image == null;

        /// <summary>The same cell with another text under it.</summary>
        public Cell WithText(string text) => text == Text ? this : new Cell(Id, Image, text);

        /// <summary>The same cell, once its image is in another file.</summary>
        public Cell WithImage(ImageRecord image) => image == Image ? this : new Cell(Id, image, Text);

        /// <summary>What is written under the image; nothing in an empty slot.</summary>
        public string Caption => IsEmpty ? "" : Text ?? Image.Name;

        /// <summary>This cell for the renderer, which can use the preview where that is sharp enough (null if there is none).</summary>
        public ImageItem ToItem(BitmapSource thumb) => IsEmpty ? ImageItem.Gap() : new ImageItem
        {
            Path = Image.Path,
            Name = Image.Name,
            Text = Text,
            PixelW = Image.PixelW,
            PixelH = Image.PixelH,
            Orientation = Image.Orientation,
            Refused = Image.Refused,
            Thumb = thumb,
        };

        /// <summary>True when both are the same place with the same image and text.</summary>
        public bool SameAs(Cell other) => this == other || (Id == other.Id && Image == other.Image && Text == other.Text);
    }

    /// <summary>
    /// The grid that was started, opened or built, through all its changes: which file it is in, and what is in that file.
    /// Every state of it refers to it, so an undo to before a grid was opened or cleared also goes back to the file of then.
    /// </summary>
    sealed class GridDocument
    {
        /// <summary>The grid file, or null while it has none.</summary>
        public string Path;
        /// <summary>The grid as it is in the file.</summary>
        public GridState Saved;
        /// <summary>The grid as it started: its labels and gaps weren't made by hand.</summary>
        public GridState Start;

        /// <summary>
        /// The options that the grid file came with, and the ones the next start would have had without it: an option is
        /// remembered only when it was changed after the file was opened. Null when no file was opened.
        /// </summary>
        public GridSettings FromFile, Usual;

        /// <param name="before">The grid that was in the window, whose options go on in this one; null for the first.</param>
        public GridDocument(GridDocument before = null)
        {
            FromFile = before?.FromFile;
            Usual = before?.Usual;
        }

        /// <summary>
        /// True when closing <paramref name="now"/> would lose something: changes since it was saved or, when it never
        /// was, texts, labels, gaps or a detail made by hand. Images that were only dropped are quickly dropped again.
        /// </summary>
        public bool Unsaved(GridState now)
        {
            if (Path != null) return !now.SameAs(Saved);
            if (now.Cells.Any(c => c.Text != null)) return true;
            int last = now.Cells.Count - 1;
            while (last >= 0 && now.Cells[last].IsEmpty) last--; // the ones at the end only fill the last row
            var began = new HashSet<int>(Start.Cells.Select(c => c.Id));
            if (now.Cells.Take(last + 1).Any(c => c.IsEmpty && !began.Contains(c.Id))) return true;
            if (now.HasDetail) return true;
            // Labels that were there at the start count once there are images under them: they came from a grid before this one.
            return now.HasLabels && (!now.SameLabels(Start) || (now.Cells.Count > 0 && Start.Cells.Count == 0));
        }
    }

    /// <summary>
    /// A whole grid at one moment: its cells and its settings. Undo keeps a list of these. Never changed once made, and it
    /// holds no pixels, so keeping many costs little.
    /// </summary>
    public sealed class GridState
    {
        public readonly IReadOnlyList<Cell> Cells;
        internal readonly GridDocument Document;
        readonly GridSettings settings;

        public GridState(IEnumerable<Cell> cells, GridSettings settings) : this(cells, settings, null) { }

        internal GridState(IEnumerable<Cell> cells, GridSettings settings, GridDocument document)
        {
            Cells = cells.ToArray();
            this.settings = settings.Clone();
            Document = document;
        }

        /// <summary>A copy of the settings, to use and change.</summary>
        public GridSettings CopySettings() => settings.Clone();

        /// <summary>The same grid with other cells in it; itself when <paramref name="other"/> gives every cell back.</summary>
        internal GridState WithCells(Func<Cell, Cell> other)
        {
            var now = Cells.Select(other).ToArray();
            return now.SequenceEqual(Cells) ? this : new GridState(now, settings, Document);
        }

        /// <summary>True when both show the same grid with the same options.</summary>
        public bool SameAs(GridState other) => settings.SameAs(other.settings)
            && Cells.Count == other.Cells.Count && Cells.Zip(other.Cells, (a, b) => a.SameAs(b)).All(same => same);

        internal bool HasLabels => settings.ColLabels.Concat(settings.RowLabels).Any(l => l.Trim().Length > 0);
        internal bool HasDetail => settings.Detail != null;
        internal bool SameLabels(GridState other) =>
            settings.ColLabels.SequenceEqual(other.settings.ColLabels) && settings.RowLabels.SequenceEqual(other.settings.RowLabels);
    }

    /// <summary>
    /// The layout options that come back at the next start, in settings.ini. Labels, Keep rows and columns and the area of a
    /// detail are left out: they belong to one grid.
    /// An option at its default isn't stored.
    /// </summary>
    static class LayoutOptions
    {
        static readonly GridSettings Default = new GridSettings();
        static readonly string[] SizeKeys = { "gridPadding", "gridCaptionSize", "gridLabelSize" };
        const string SizesByHand = "gridSizesByHand";

        /// <summary>
        /// Puts the stored options in <paramref name="s"/>. The file can be edited by hand: a number past its limit
        /// becomes the limit, and anything that makes no sense is the default.
        /// </summary>
        public static void Read(Settings from, GridSettings s)
        {
            int Number(string key, int fallback, int min, int max) =>
                double.TryParse(from.Get(key, ""), NumberStyles.AllowLeadingSign | NumberStyles.AllowLeadingWhite | NumberStyles.AllowTrailingWhite,
                    CultureInfo.InvariantCulture, out double v) && !double.IsNaN(v) ? (int)Math.Max(min, Math.Min(max, v)) : fallback;
            bool Switch(string key, bool fallback)
            {
                string v = from.Get(key, "").Trim();
                return v == "1" || (v != "0" && fallback);
            }

            s.Columns = Number("gridColumns", Default.Columns, 1, Limits.Columns);
            s.CaptionLines = Number("gridTextLines", Default.CaptionLines, 1, Limits.CaptionLines);
            s.Upscale = Switch("gridEnlarge", Default.Upscale);
            s.FitRows = string.Equals(from.Get("gridRowHeight", "").Trim(), RowHeightName(true), StringComparison.OrdinalIgnoreCase);
            s.CropShape = Math.Max(0, CropShapes.Find(from.Get("gridCrop", "").Trim()));
            s.DetailInstead = string.Equals(from.Get("gridDetail", "").Trim(), DetailPlaceName(true), StringComparison.OrdinalIgnoreCase);
            s.DetailOutline = Switch("gridDetailOutline", Default.DetailOutline);
            s.ShowCaptions = Switch("gridCaptions", Default.ShowCaptions);
            s.ShowColLabels = Switch("gridColumnLabels", Default.ShowColLabels);
            s.ShowRowLabels = Switch("gridRowLabels", Default.ShowRowLabels);

            string color = from.Get("gridTextColor", "").Trim();
            int mode = Array.FindIndex(TextColors, c => string.Equals(c, color, StringComparison.OrdinalIgnoreCase));
            s.TextColorMode = Math.Max(0, mode);

            string back = from.Get("gridBackground", "").Trim();
            foreach (var b in MainWindow.Backgrounds)
                if (string.Equals(BackgroundName(b.Color, b.Transparent), back, StringComparison.OrdinalIgnoreCase))
                {
                    s.Background = b.Color;
                    s.Transparent = b.Transparent;
                }

            // The sizes count only when they were set by hand: automatic sizing picks its own for every new grid.
            s.UserSized = Switch(SizesByHand, false);
            if (!s.UserSized) return;
            s.Padding = Number(SizeKeys[0], Default.Padding, 0, Limits.Padding);
            s.CaptionFont = Number(SizeKeys[1], (int)Default.CaptionFont, Limits.MinFont, Limits.MaxFont);
            s.LabelFont = Number(SizeKeys[2], (int)Default.LabelFont, Limits.MinFont, Limits.MaxFont);
        }

        /// <summary>Puts the options in the settings; true when that changed anything, so the file needs writing.</summary>
        public static bool Store(GridSettings s, Settings to)
        {
            bool changed = false;
            void Put(string key, string value, string byDefault)
            {
                if (value == byDefault) value = null;
                if (to.Get(key, null) == value) return;
                changed = true;
                if (value == null) to.Remove(key);
                else to.Set(key, value);
            }
            string Text(double v) => v.ToString(CultureInfo.InvariantCulture);
            string Bit(bool v) => v ? "1" : "0";

            // The columns of a grid that keeps its rows and columns belong to that grid, as its labels do.
            if (!s.KeepPlaces) Put("gridColumns", Text(s.Columns), Text(Default.Columns));
            Put("gridTextLines", Text(s.CaptionLines), Text(Default.CaptionLines));
            Put("gridEnlarge", Bit(s.Upscale), Bit(Default.Upscale));
            Put("gridRowHeight", RowHeightName(s.FitRows), RowHeightName(Default.FitRows));
            Put("gridCrop", CropShapes.NameOf(s.CropShape), CropShapes.NameOf(Default.CropShape));
            Put("gridDetail", DetailPlaceName(s.DetailInstead), DetailPlaceName(Default.DetailInstead));
            Put("gridDetailOutline", Bit(s.DetailOutline), Bit(Default.DetailOutline));
            Put("gridCaptions", Bit(s.ShowCaptions), Bit(Default.ShowCaptions));
            Put("gridColumnLabels", Bit(s.ShowColLabels), Bit(Default.ShowColLabels));
            Put("gridRowLabels", Bit(s.ShowRowLabels), Bit(Default.ShowRowLabels));
            Put("gridTextColor", TextColors[Math.Max(0, Math.Min(TextColors.Length - 1, s.TextColorMode))], TextColors[Default.TextColorMode]);
            Put("gridBackground", BackgroundName(s.Background, s.Transparent), BackgroundName(Default.Background, Default.Transparent));
            bool others = changed;
            changed = false;
            Put(SizesByHand, Bit(s.UserSized), Bit(false));
            // Stored even at the default: 20 px set by hand is not the same as 20 px because nothing was set.
            Put(SizeKeys[0], s.UserSized ? Text(s.Padding) : null, null);
            Put(SizeKeys[1], s.UserSized ? Text(s.CaptionFont) : null, null);
            Put(SizeKeys[2], s.UserSized ? Text(s.LabelFont) : null, null);
            if (changed && s.UserSized)
            {
                // One size changed: all are saved, as another window may have gone back to automatic sizes meanwhile.
                to.Set(SizesByHand, Bit(true));
                to.Set(SizeKeys[0], Text(s.Padding));
                to.Set(SizeKeys[1], Text(s.CaptionFont));
                to.Set(SizeKeys[2], Text(s.LabelFont));
            }
            return changed || others;
        }

        internal static readonly string[] TextColors = { "auto", "black", "white", "gray" }; // in the order of GridSettings.TextColorMode

        internal static readonly string[] RowHeights = { "same", "fit" }; // GridSettings.FitRows off and on

        internal static string RowHeightName(bool fit) => RowHeights[fit ? 1 : 0];

        internal static readonly string[] DetailPlaces = { "under", "instead" }; // GridSettings.DetailInstead off and on

        internal static string DetailPlaceName(bool instead) => DetailPlaces[instead ? 1 : 0];

        internal static string BackgroundName(Color c, bool transparent) => transparent ? "transparent" : $"#{c.R:X2}{c.G:X2}{c.B:X2}";

        /// <summary>
        /// The options to store while a grid from a file is open. One that still has the file's value is the grid's, not the
        /// user's choice: the option of before stays. The sizes go together, as they are remembered together.
        /// </summary>
        public static GridSettings Own(GridSettings now, GridSettings fromFile, GridSettings usual)
        {
            var own = now.Clone();
            if (now.Columns == fromFile.Columns) own.Columns = usual.Columns;
            if (now.CaptionLines == fromFile.CaptionLines) own.CaptionLines = usual.CaptionLines;
            if (now.Upscale == fromFile.Upscale) own.Upscale = usual.Upscale;
            if (now.FitRows == fromFile.FitRows) own.FitRows = usual.FitRows;
            if (now.CropShape == fromFile.CropShape) own.CropShape = usual.CropShape;
            if (now.DetailInstead == fromFile.DetailInstead) own.DetailInstead = usual.DetailInstead;
            if (now.DetailOutline == fromFile.DetailOutline) own.DetailOutline = usual.DetailOutline;
            if (now.ShowCaptions == fromFile.ShowCaptions) own.ShowCaptions = usual.ShowCaptions;
            if (now.ShowColLabels == fromFile.ShowColLabels) own.ShowColLabels = usual.ShowColLabels;
            if (now.ShowRowLabels == fromFile.ShowRowLabels) own.ShowRowLabels = usual.ShowRowLabels;
            if (now.TextColorMode == fromFile.TextColorMode) own.TextColorMode = usual.TextColorMode;
            if (now.Background == fromFile.Background && now.Transparent == fromFile.Transparent)
                (own.Background, own.Transparent) = (usual.Background, usual.Transparent);
            bool sameSizes = now.Padding == fromFile.Padding && now.CaptionFont == fromFile.CaptionFont && now.LabelFont == fromFile.LabelFont;
            if (now.UserSized == fromFile.UserSized && (sameSizes || !now.UserSized)) // automatic sizes are never the user's
                (own.UserSized, own.Padding, own.CaptionFont, own.LabelFont) = (usual.UserSized, usual.Padding, usual.CaptionFont, usual.LabelFont);
            return own;
        }
    }
}
