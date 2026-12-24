using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Media;

namespace RulZImageGrid
{
    /// <summary>A grid file that can't be opened or written. The message says why, for the user.</summary>
    sealed class GridFileException : Exception
    {
        public GridFileException(string message, Exception inner = null) : base(message, inner) { }
    }

    /// <summary>One slot as a grid file has it.</summary>
    sealed class SavedCell
    {
        public bool IsGap;
        public string Relative, Full; // where the image is, from the grid file's folder and in full; one of them can be null
        public int Width, Height, Orientation = 1;
        public string Text;           // null: the file name
    }

    /// <summary>What a grid file holds.</summary>
    sealed class SavedGrid
    {
        public GridSettings Settings;
        public List<SavedCell> Cells;
    }

    /// <summary>
    /// Grid files (.rulzgrid): a grid's settings, labels and slots as JSON, with where its images are and not the images
    /// themselves. A file can come from anywhere, so all of it is checked, and it is used as a whole or not at all.
    /// </summary>
    static class GridFile
    {
        public const string Extension = ".rulzgrid";

        /// <summary>
        /// Goes up when a file can hold something that an older app would lose. Files with a lower number must always open;
        /// one with a higher number is refused.
        /// 2 (1.13.0): the settings have "rowHeight" and "crop".
        /// 3 (1.14.0): and "detail", "detailPlace" and "detailOutline".
        /// </summary>
        public const int Format = 3;

        internal const int MaxBytes = 16 << 20, MaxCells = 10000, MaxText = 10000, MaxSide = 1000000;
        const int MaxDepth = 100;

        public static bool Is(string path) => path != null && path.EndsWith(Extension, StringComparison.OrdinalIgnoreCase);

        // ───────────────────────── writing ─────────────────────────

        /// <summary>
        /// Saves a grid. The file is written next to its place and swapped in when it is whole, so a save that fails leaves
        /// the file that was there. Not for the UI thread: a network drive can be slow.
        /// </summary>
        public static void Write(GridState grid, string path)
        {
            byte[] data = Encoding.UTF8.GetBytes(Compose(grid, path));
            if (data.Length > MaxBytes) throw new GridFileException("The grid is too big for a grid file.");
            Parse(data); // never leave a file that can't be opened again
            using (var pending = Renderer.Prepare(path)) pending.Complete(data);
        }

        internal static string Compose(GridState grid, string path)
        {
            if (grid.Cells.Count > MaxCells) throw new GridFileException($"A grid file holds at most {MaxCells:N0} slots, and this grid has {grid.Cells.Count:N0}.");
            string at = GridPaths.Normalize(path), folder = at == null ? null : GridPaths.Folder(at);
            var s = grid.CopySettings();
            string Number(double v) => v.ToString("R", CultureInfo.InvariantCulture);
            string Exact(double v) => v.ToString("G17", CultureInfo.InvariantCulture); // "R" can be a last digit off in a 64-bit app
            string Bit(bool v) => v ? "true" : "false";
            string Lines(List<string> list) => "[" + string.Join(", ", list.Select(Quote)) + "]";

            // Put together here, as JavaScriptSerializer writes everything on one line. A line per slot keeps it readable.
            var json = new StringBuilder();
            json.Append("{\n");
            json.Append($"  \"format\": {Format},\n");
            json.Append($"  \"app\": {Quote("RulZ Image Grid " + typeof(GridFile).Assembly.GetName().Version.ToString(3))},\n");
            json.Append("  \"settings\": {\n");
            json.Append(string.Join(",\n", new[]
            {
                ("columns", Number(s.Columns)),
                ("keepRowsAndColumns", Bit(s.KeepPlaces)),
                ("padding", Number(s.Padding)),
                ("background", Quote(LayoutOptions.BackgroundName(s.Background, s.Transparent))),
                ("textColor", Quote(LayoutOptions.TextColors[Math.Max(0, Math.Min(LayoutOptions.TextColors.Length - 1, s.TextColorMode))])),
                ("enlarge", Bit(s.Upscale)),
                ("rowHeight", Quote(LayoutOptions.RowHeightName(s.FitRows))),
                ("crop", Quote(CropShapes.NameOf(s.CropShape))),
                ("detail", s.Detail is Rect d ? $"{{ \"x\": {Exact(d.X)}, \"y\": {Exact(d.Y)}, \"width\": {Exact(d.Width)}, \"height\": {Exact(d.Height)} }}" : "null"),
                ("detailPlace", Quote(LayoutOptions.DetailPlaceName(s.DetailInstead))),
                ("detailOutline", Bit(s.DetailOutline)),
                ("showText", Bit(s.ShowCaptions)),
                ("textSize", Number(s.CaptionFont)),
                ("textLines", Number(s.CaptionLines)),
                ("showColumnLabels", Bit(s.ShowColLabels)),
                ("showRowLabels", Bit(s.ShowRowLabels)),
                ("labelSize", Number(s.LabelFont)),
                ("sizesByHand", Bit(s.UserSized)),
            }.Select(p => $"    \"{p.Item1}\": {p.Item2}")));
            json.Append("\n  },\n");
            json.Append($"  \"columnLabels\": {Lines(s.ColLabels)},\n");
            json.Append($"  \"rowLabels\": {Lines(s.RowLabels)},\n");
            json.Append("  \"cells\": [");
            json.Append(string.Join(",", grid.Cells.Select(c => "\n    " + (c.IsEmpty ? "null" : CellText(c, folder))))); // null: an empty slot
            json.Append(grid.Cells.Count > 0 ? "\n  ]\n}\n" : "]\n}\n");
            return json.ToString();
        }

        static string CellText(Cell cell, string folder)
        {
            var image = cell.Image;
            string full = GridPaths.Normalize(image.Path), beside = image.Beside == null ? full : GridPaths.Normalize(image.Beside);
            if (full == null) throw new GridFileException($"\"{image.Path}\" is in a place that a grid file can't point to.");
            string relative = folder == null || beside == null ? null : GridPaths.Relative(folder, beside);
            return "{ " + (relative == null ? "" : $"\"relative\": {Quote(relative)}, ") + $"\"full\": {Quote(full)}, " +
                FormattableString.Invariant($"\"width\": {image.PixelW}, \"height\": {image.PixelH}, \"orientation\": {image.Orientation}") +
                (cell.Text == null ? "" : ", \"text\": " + Quote(cell.Text)) + " }";
        }

        /// <summary>A JSON string. Half of a surrogate pair, which a file name can have, goes in as a number: UTF-8 has no form for it.</summary>
        static string Quote(string s)
        {
            var b = new StringBuilder("\"");
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (c == '"' || c == '\\') b.Append('\\').Append(c);
                else if (char.IsHighSurrogate(c) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) b.Append(c).Append(s[++i]);
                else if (c < ' ' || c == '\u007F' || c == '\u2028' || c == '\u2029' || char.IsSurrogate(c)) b.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                else b.Append(c);
            }
            return b.Append('"').ToString();
        }

        // ───────────────────────── reading ─────────────────────────

        /// <summary>Reads a grid file; a <see cref="GridFileException"/> says why it can't be used. It looks at none of the images.</summary>
        public static SavedGrid Read(string path)
        {
            byte[] data;
            try
            {
                using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                {
                    if (fs.Length > MaxBytes) throw new GridFileException("This file is too big to be a grid file.");
                    data = new byte[fs.Length];
                    int got = 0, n;
                    while (got < data.Length && (n = fs.Read(data, got, data.Length - got)) > 0) got += n;
                    if (got < data.Length) Array.Resize(ref data, got);
                }
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is ArgumentException
                                       || ex is NotSupportedException || ex is System.Security.SecurityException)
            {
                throw new GridFileException("The file can't be read: " + ex.Message, ex);
            }
            return Parse(data);
        }

        // .NET's reader puts U+FFFD in place of half a surrogate pair, and then a file with one in its name isn't found again.
        // So it gets such a half as this character, which no text has a use for, and the half's number; Real makes it whole.
        const char Half = '\uFDD0';
        static readonly Regex Halves = new Regex(@"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}" + // a whole pair stays
            @"|\\u(?<number>[dD][89a-fA-F][0-9a-fA-F]{2}|[fF][dD][dD]0)|\\.|\uFDD0", RegexOptions.Singleline);

        internal static string HideHalves(string json)
        {
            if (json.IndexOf(Half) < 0 && json.IndexOf("\\ud", StringComparison.OrdinalIgnoreCase) < 0 && json.IndexOf("\\ufdd0", StringComparison.OrdinalIgnoreCase) < 0) return json;
            return Halves.Replace(json, m => m.Groups["number"].Success ? Half + m.Groups["number"].Value : m.Value[0] == Half ? Half + "fdd0" : m.Value);
        }

        /// <summary>A text of the file as it was before <see cref="HideHalves"/>.</summary>
        static string Real(string text) => text.IndexOf(Half) < 0 ? text
            : Regex.Replace(text, Half + "([0-9a-fA-F]{4})", m => ((char)Convert.ToInt32(m.Groups[1].Value, 16)).ToString());

        internal static SavedGrid Parse(byte[] data)
        {
            string json;
            try
            {
                int mark = data.Length >= 3 && data[0] == 0xEF && data[1] == 0xBB && data[2] == 0xBF ? 3 : 0; // some editors add it
                json = new UTF8Encoding(false, true).GetString(data, mark, data.Length - mark);
            }
            catch (ArgumentException ex) { throw NotAGrid(ex); }
            // The reader makes a date of this, and takes ages for many of them. A grid file never has one.
            if (json.Contains("\"\\/Date(")) throw NotAGrid(null);

            object root;
            try { root = new JavaScriptSerializer { MaxJsonLength = MaxBytes, RecursionLimit = MaxDepth }.DeserializeObject(HideHalves(json)); }
            catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException || ex is FormatException || ex is OverflowException) { throw NotAGrid(ex); }

            // The format number comes before all else: nothing else is known about a newer file.
            if (!(root is Dictionary<string, object> file) || !file.TryGetValue("format", out object number) || !AsNumber(number, out double format)) throw NotAGrid(null);
            if (format > Format)
                throw new GridFileException("This grid was saved by a newer version of RulZ Image Grid. Update RulZ Image Grid to open this.");
            if (format != Math.Floor(format) || !(format >= 1)) throw NotAGrid(null);

            var options = Get<Dictionary<string, object>>(file, "settings");
            var s = new GridSettings
            {
                Columns = Whole(options, "columns", 1, Limits.Columns),
                KeepPlaces = Get<bool>(options, "keepRowsAndColumns"),
                Padding = Whole(options, "padding", 0, Limits.Padding),
                Upscale = Get<bool>(options, "enlarge"),
                ShowCaptions = Get<bool>(options, "showText"),
                CaptionFont = Number(options, "textSize", Limits.MinFont, Limits.MaxFont),
                CaptionLines = Whole(options, "textLines", 1, Limits.CaptionLines),
                ShowColLabels = Get<bool>(options, "showColumnLabels"),
                ShowRowLabels = Get<bool>(options, "showRowLabels"),
                LabelFont = Number(options, "labelSize", Limits.MinFont, Limits.MaxFont),
                UserSized = Get<bool>(options, "sizesByHand"),
                ColLabels = Labels(file, "columnLabels"),
                RowLabels = Labels(file, "rowLabels"),
                TextColorMode = Array.IndexOf(LayoutOptions.TextColors, Get<string>(options, "textColor")),
            };
            if (s.TextColorMode < 0) throw Damaged("\"textColor\" isn't one of the text colors");
            // Files of before these options have none of them, and their grids look as they did then.
            bool Has(string name, int since) => format >= since || options.ContainsKey(name);
            if (Has("rowHeight", 2))
            {
                int rows = Array.IndexOf(LayoutOptions.RowHeights, Get<string>(options, "rowHeight"));
                if (rows < 0) throw Damaged("\"rowHeight\" isn't one of the row heights");
                s.FitRows = rows == 1;
            }
            if (Has("crop", 2))
            {
                s.CropShape = CropShapes.Find(Get<string>(options, "crop"));
                if (s.CropShape < 0) throw Damaged("\"crop\" isn't one of the shapes");
            }
            if (Has("detail", 3)) s.Detail = ReadDetail(options);
            if (Has("detailPlace", 3))
            {
                int place = Array.IndexOf(LayoutOptions.DetailPlaces, Get<string>(options, "detailPlace"));
                if (place < 0) throw Damaged("\"detailPlace\" isn't one of the places for a detail");
                s.DetailInstead = place == 1;
            }
            if (Has("detailOutline", 3)) s.DetailOutline = Get<bool>(options, "detailOutline");
            string back = Get<string>(options, "background");
            int known = Array.FindIndex(MainWindow.Backgrounds, b => string.Equals(LayoutOptions.BackgroundName(b.Color, b.Transparent), back, StringComparison.OrdinalIgnoreCase));
            if (known < 0) throw Damaged("\"background\" isn't one of the backgrounds");
            s.Background = MainWindow.Backgrounds[known].Color;
            s.Transparent = MainWindow.Backgrounds[known].Transparent;

            var slots = Get<object[]>(file, "cells");
            if (slots.Length > MaxCells) throw Damaged($"it has {slots.Length:N0} slots, and {MaxCells:N0} is the most there can be");
            return new SavedGrid { Settings = s, Cells = slots.Select(ReadCell).ToList() };
        }

        static Rect? ReadDetail(Dictionary<string, object> options)
        {
            if (options.TryGetValue("detail", out object none) && none == null) return null;
            var d = Get<Dictionary<string, object>>(options, "detail");
            double Share(string name) => Number(d, name, 0, 1);
            double x = Share("x"), y = Share("y"), width = Share("width"), height = Share("height");
            return DetailArea.IsValid(x, y, width, height) ? new Rect(x, y, width, height) : throw Damaged("\"detail\" isn't an area inside the image");
        }

        static SavedCell ReadCell(object value)
        {
            if (value == null) return new SavedCell { IsGap = true };
            if (!(value is Dictionary<string, object> d)) throw Damaged("a slot isn't an image or empty");
            var cell = new SavedCell
            {
                Relative = Optional(d, "relative"),
                Full = Optional(d, "full"),
                Width = Whole(d, "width", 1, MaxSide),
                Height = Whole(d, "height", 1, MaxSide),
                Orientation = Whole(d, "orientation", 1, 8),
                Text = Optional(d, "text"),
            };
            if (cell.Relative == null && cell.Full == null) throw Damaged("an image has no path");
            // Against a made-up folder: what is asked here is only whether it is a relative path.
            if (cell.Relative != null) CheckImage(cell.Relative, GridPaths.Combine(@"C:\grid", cell.Relative));
            if (cell.Full != null) CheckImage(cell.Full, GridPaths.Normalize(cell.Full));
            if (cell.Text != null) CheckText(cell.Text);
            return cell;
        }

        /// <summary>Only image files are ever opened, whatever a grid file names.</summary>
        static void CheckImage(string text, string path)
        {
            if (path != null && ImageLoader.IsImage(GridPaths.NameOf(path))) return;
            string shown = text.Length > 200 ? text.Substring(0, 200) + "…" : text;
            throw Damaged($"\"{shown}\" isn't " + (path == null ? "a path that a grid file can have" : "an image file"));
        }

        static void CheckText(string text)
        {
            if (text.Length > MaxText) throw new GridFileException($"A text or label is longer than the {MaxText:N0} characters a grid file can have.");
        }

        static List<string> Labels(Dictionary<string, object> from, string name)
        {
            var list = Get<object[]>(from, name);
            if (list.Length > MaxCells) throw Damaged($"\"{name}\" has more than {MaxCells:N0} lines");
            var labels = new List<string>();
            foreach (var v in list)
            {
                if (!(v is string text)) throw Damaged($"a line of \"{name}\" isn't text");
                text = Real(text);
                CheckText(text);
                labels.Add(text);
            }
            return labels;
        }

        static T Get<T>(Dictionary<string, object> from, string name)
        {
            if (!from.TryGetValue(name, out object v)) throw Damaged($"\"{name}\" is missing");
            return v is T t ? t : throw Damaged($"\"{name}\" has the wrong kind of value");
        }

        static string Optional(Dictionary<string, object> from, string name) =>
            from.TryGetValue(name, out object v) && v != null ? Real(v as string ?? throw Damaged($"\"{name}\" of an image isn't text")) : null;

        static bool AsNumber(object v, out double number)
        {
            bool ok = v is int || v is long || v is decimal || v is double;
            // The reader makes a decimal of most numbers, and converting one to a double can be a last digit off. Its text isn't.
            number = v is decimal d ? double.Parse(d.ToString(CultureInfo.InvariantCulture), NumberStyles.Float, CultureInfo.InvariantCulture)
                : ok ? Convert.ToDouble(v, CultureInfo.InvariantCulture) : 0;
            return ok;
        }

        static double Number(Dictionary<string, object> from, string name, double min, double max)
        {
            if (!AsNumber(Get<object>(from, name), out double v)) throw Damaged($"\"{name}\" isn't a number");
            if (!(v >= min && v <= max)) throw Damaged($"\"{name}\" has to be from {min:N0} to {max:N0}"); // not NaN either
            return v;
        }

        static int Whole(Dictionary<string, object> from, string name, int min, int max)
        {
            double v = Number(from, name, min, max);
            return v == Math.Floor(v) ? (int)v : throw Damaged($"\"{name}\" isn't a whole number");
        }

        static GridFileException Damaged(string what) => new GridFileException($"The file is damaged: {what}.");
        static GridFileException NotAGrid(Exception ex) => new GridFileException("This isn't a grid file, or it is damaged.", ex);
    }

    /// <summary>
    /// Finds the images of a grid file that was read: first by their path from the grid file's folder, then by their full
    /// path. Nothing here looks at another network share than the grid file's own before that is allowed.
    /// </summary>
    sealed class SavedImages
    {
        sealed class Spot
        {
            public SavedCell Cell;
            public string Beside, Full; // the two places it can be, in full; one can be null
            public string Share;        // the network share that Full is on, when looking there has to be allowed first
            public string Found;        // where it is
            public bool Refused;
            public int Width, Height, Orientation;
        }

        readonly List<Spot> spots;

        /// <param name="gridPath">The grid file, by its full path.</param>
        public SavedImages(SavedGrid grid, string gridPath)
        {
            string at = GridPaths.Normalize(gridPath), folder = at == null ? null : GridPaths.Folder(at), own = at == null ? null : GridPaths.Share(at);
            var shares = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase); // each drive or server is asked about once
            // What has to be allowed: judged by the path as it will be opened.
            string Foreign(string path)
            {
                string start = path[1] == ':' ? path.Substring(0, 2) : GridPaths.Share(path);
                if (!shares.TryGetValue(start, out string share)) shares[start] = share = GridPaths.Share(path);
                return share == null || string.Equals(share, own, StringComparison.OrdinalIgnoreCase) ? null : share;
            }
            spots = grid.Cells.Select(c =>
            {
                var spot = new Spot { Cell = c, Width = c.Width, Height = c.Height, Orientation = c.Orientation };
                if (c.IsGap) return spot;
                if (c.Relative != null && folder != null) spot.Beside = GridPaths.Combine(folder, c.Relative);
                if (spot.Beside != null && Foreign(spot.Beside) != null) spot.Beside = null; // can't be: it is on the grid file's own drive or share
                if (c.Full != null) spot.Full = GridPaths.Normalize(c.Full);
                if (spot.Full != null) spot.Share = Foreign(spot.Full);
                if (spot.Beside == null && spot.Full == null) throw new GridFileException("The images can't be looked for from where this file is. Move it to a folder on a drive.");
                return spot;
            }).ToList();
        }

        /// <summary>Looks in the places that need no question. Not for the UI thread.</summary>
        /// <param name="stop">Asked before each file: true leaves the rest.</param>
        public void Look(Func<bool> stop)
        {
            foreach (var s in spots)
            {
                if (stop()) return;
                if (s.Beside != null && Disk.Exists(s.Beside)) s.Found = s.Beside;
                else if (s.Full != null && s.Share == null && s.Full != s.Beside && Disk.Exists(s.Full)) s.Found = s.Full;
            }
        }

        /// <summary>The network shares that the images not found yet are said to be on: looking there has to be allowed first.</summary>
        public List<string> Shares => spots.Where(s => s.Found == null && s.Share != null).Select(s => s.Share)
            .Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(s => s, StringComparer.OrdinalIgnoreCase).ToList();

        /// <summary>Looks on those shares too, after the user has allowed it. Not for the UI thread.</summary>
        public void LookOnShares(Func<bool> stop)
        {
            foreach (var s in spots.Where(s => s.Found == null && s.Share != null))
            {
                if (stop()) return;
                if (Disk.Exists(s.Full)) s.Found = s.Full;
            }
        }

        /// <summary>Those shares are left alone: their images are never looked for, also not later by the grid itself.</summary>
        public void RefuseShares()
        {
            foreach (var s in spots.Where(s => s.Found == null && s.Share != null)) s.Refused = true;
        }

        /// <summary>
        /// Reads the size and orientation of what was found as they are now. An image whose shape changed keeps its saved
        /// size, so loading its preview says that it changed, as it does for an image on the grid.
        /// </summary>
        public System.Threading.Tasks.Task ReadSizes(Func<bool> stop)
        {
            var found = spots.Where(s => s.Found != null).ToList();
            return ImageLoader.OnWorkers(found.Count, i =>
            {
                var s = found[i];
                try
                {
                    var (w, h, orientation) = ImageLoader.ReadHeader(s.Found);
                    if (ImageLoader.SameShape(w, h, s.Width, s.Height)) (s.Width, s.Height, s.Orientation) = (w, h, orientation);
                }
                catch (Exception) { } // loading its preview says what is wrong with it
            }, stop);
        }

        /// <summary>The grid's cells, and the ids of those whose image was looked for and isn't there.</summary>
        public (List<Cell> cells, List<int> notFound) Cells()
        {
            var cells = new List<Cell>();
            var notFound = new List<int>();
            foreach (var s in spots)
            {
                if (s.Cell.IsGap)
                {
                    cells.Add(Cell.Gap());
                    continue;
                }
                string path = s.Found ?? s.Full ?? s.Beside;
                // Not found: both places are kept, so saving the grid again loses neither.
                string beside = s.Found == null && s.Beside != path ? s.Beside : null;
                var cell = Cell.New(new ImageRecord(path, Path.GetFileNameWithoutExtension(GridPaths.NameOf(path)), s.Width, s.Height, s.Orientation, beside, s.Refused), s.Cell.Text);
                cells.Add(cell);
                if (s.Found == null && !s.Refused) notFound.Add(cell.Id);
            }
            return (cells, notFound);
        }
    }
}
