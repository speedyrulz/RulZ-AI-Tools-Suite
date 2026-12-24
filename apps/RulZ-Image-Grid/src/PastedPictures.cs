using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Windows.Media.Imaging;

namespace RulZImageGrid
{
    /// <summary>
    /// The folder with the pictures that were pasted. A grid is made of files, so a pasted picture becomes one; saving the
    /// grid copies it to a folder beside the grid file. Only the user empties this folder (Clear pasted pictures…).
    /// </summary>
    static class PastedPictures
    {
        static string folder;

        /// <summary>In the app's own folder; a test sets another.</summary>
        internal static string Folder
        {
            get => folder ?? Path.Combine(Settings.Folder, "Pasted");
            set => folder = value;
        }

        internal static Func<DateTime> Now = () => DateTime.Now;
        internal static Action<string, string> CopyFile = (from, to) => File.Copy(from, to); // for a test, a disk that is full

        static readonly Regex Name = new Regex(@"\APasted [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}\.[0-9]{2}\.[0-9]{2}( \([0-9]+\))?\.png\z", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        // ───────────────────────── a new one ─────────────────────────

        /// <summary>Saves a picture under a name that is free, and returns its path. On the thread that made the picture.</summary>
        public static string Save(BitmapSource picture)
        {
            string into = Path.GetFullPath(Folder);
            Directory.CreateDirectory(into);
            return Finish(into, "Pasted " + Now().ToString("yyyy-MM-dd HH.mm.ss", CultureInfo.InvariantCulture), ".png", temp =>
            {
                var png = new PngBitmapEncoder();
                png.Frames.Add(BitmapFrame.Create(picture, null, null, null)); // the pixels only, nothing else that came along
                using (var fs = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    png.Save(fs);
                    fs.Flush(true);
                }
            });
        }

        /// <summary>Writes a file under a temporary name, and gives it the first free one of "name", "name (2)" and so on when it is whole.</summary>
        static string Finish(string into, string name, string ending, Action<string> write)
        {
            string temp = Renderer.SiblingName(Path.Combine(into, name), ".tmp");
            try
            {
                write(temp);
                for (int n = 1; ; n++)
                {
                    string path = Path.Combine(into, Numbered(name, n) + ending);
                    if (Taken(path)) continue;
                    try
                    {
                        File.Move(temp, path); // never replaces a file
                        return path;
                    }
                    catch (IOException) when (Taken(path)) { } // taken just now
                }
            }
            catch
            {
                Renderer.TryDelete(temp);
                throw;
            }
        }

        static string Numbered(string name, int n) => n == 1 ? name : name + " (" + n.ToString(CultureInfo.InvariantCulture) + ")";
        static bool Taken(string path) => File.Exists(path) || Directory.Exists(path);

        // ───────────────────────── saving a grid that uses them ─────────────────────────

        /// <summary>The image is a file directly in the folder. By its text only: it can be on a share that isn't to be looked at.</summary>
        static bool IsPasted(ImageRecord image)
        {
            if (image.Refused) return false;
            string at = GridPaths.Normalize(image.Path);
            if (at == null) return false;
            at = GridPaths.Folder(at);
            return new[] { Folder, Path.GetFullPath(Folder) }.Any(f => string.Equals(GridPaths.Normalize(f), at, StringComparison.OrdinalIgnoreCase));
        }

        /// <summary>
        /// Copies the pasted pictures of a grid to the folder that goes with its file, "my grid pictures" beside
        /// "my grid.rulzgrid". One that isn't there any more is left out: it is a missing image, as any other. Any other
        /// failure throws, and what was copied by then is used again by the next save. Slow: not for the UI thread.
        /// </summary>
        public static PictureCopies CopyFor(GridState grid, string gridFile)
        {
            var copies = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var pasted = grid.Cells.Where(c => !c.IsEmpty && IsPasted(c.Image)).Select(c => c.Image.Path).Distinct(StringComparer.OrdinalIgnoreCase).Where(File.Exists).ToList();
            if (pasted.Count == 0) return new PictureCopies(copies);
            string into = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(gridFile)), Path.GetFileNameWithoutExtension(gridFile) + " pictures");
            bool isNew = !Directory.Exists(into);
            Directory.CreateDirectory(into);
            try
            {
                foreach (string path in pasted)
                {
                    try { copies[path] = CopyTo(into, path); }
                    catch (FileNotFoundException) when (!File.Exists(path)) { } // gone just now
                }
            }
            finally
            {
                if (isNew && copies.Count == 0) RemoveEmpty(into);
            }
            return new PictureCopies(copies);
        }

        static string CopyTo(string into, string path)
        {
            string name = Path.GetFileNameWithoutExtension(path), ending = Path.GetExtension(path);
            for (int n = 1; ; n++)
            {
                string there = Path.Combine(into, Numbered(name, n) + ending);
                if (!Taken(there)) return Finish(into, name, ending, temp => CopyFile(path, temp));
                if (File.Exists(there) && SameContent(path, there)) return there; // from a save before this one
            }
        }

        static bool SameContent(string path, string other)
        {
            using (var a = File.OpenRead(path))
            {
                FileStream b;
                try { b = File.OpenRead(other); }
                catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException) { return false; } // can't tell: take another name
                using (b)
                {
                    if (a.Length != b.Length) return false;
                    byte[] one = new byte[1 << 16], two = new byte[1 << 16];
                    while (true)
                    {
                        int n = Fill(a, one);
                        if (n != Fill(b, two)) return false;
                        if (n == 0) return true;
                        for (int i = 0; i < n; i++) if (one[i] != two[i]) return false;
                    }
                }
            }
        }

        static int Fill(Stream from, byte[] part)
        {
            int n = 0, got;
            while (n < part.Length && (got = from.Read(part, n, part.Length - n)) > 0) n += got;
            return n;
        }

        static void RemoveEmpty(string made)
        {
            try { Directory.Delete(made); } // only when there is nothing in it
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException) { }
        }

        // ───────────────────────── clearing ─────────────────────────

        static bool IsLink(FileSystemInfo f) => (f.Attributes & FileAttributes.ReparsePoint) != 0;

        /// <summary>
        /// The pictures that pasting put in the folder, going by their names: those that <paramref name="inUse"/> has, and
        /// those that can go. Nothing else in the folder is looked at, nor anything that a link leads to.
        /// </summary>
        public static (List<FileInfo> free, List<FileInfo> used) Sort(ICollection<ImageRecord> inUse)
        {
            var free = new List<FileInfo>();
            var used = new List<FileInfo>();
            var home = new DirectoryInfo(Path.GetFullPath(Folder));
            if (!home.Exists || IsLink(home)) return (free, used);
            var paths = new HashSet<string>(inUse.Select(i => i.Path), StringComparer.OrdinalIgnoreCase);
            // The same file can be known by another path, through a linked folder or a short name: only the disk can tell.
            var sameName = inUse.Where(i => !i.Refused).ToLookup(i => GridPaths.NameOf(i.Path.Replace('/', '\\')),
                i => new ImageItem { Path = i.Path, PixelW = i.PixelW, PixelH = i.PixelH }, StringComparer.OrdinalIgnoreCase);
            foreach (var file in home.EnumerateFiles())
            {
                if (!Name.IsMatch(file.Name) || IsLink(file)) continue;
                (paths.Contains(file.FullName) || ExportWindow.IsSourceImage(file.FullName, sameName[file.Name]) ? used : free).Add(file);
            }
            return (free, used);
        }

        /// <summary>Deletes one of the pictures that <see cref="Sort"/> found; false when that fails.</summary>
        public static bool Delete(FileInfo file)
        {
            try
            {
                file.Refresh();
                if (!file.Exists) return true; // gone already
                if (IsLink(file)) return false;
                file.Delete();
                return true;
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException) { return false; }
        }
    }

    /// <summary>
    /// Puts the copies of pasted pictures in the place of the originals, in cells and whole grids. Those never change, so it
    /// gives new ones, and the same new one each time for the same old one: what was equal stays equal.
    /// </summary>
    sealed class PictureCopies
    {
        readonly Dictionary<string, string> paths; // the original → its copy
        readonly Dictionary<ImageRecord, ImageRecord> images = new Dictionary<ImageRecord, ImageRecord>();
        readonly Dictionary<Cell, Cell> cells = new Dictionary<Cell, Cell>();
        readonly Dictionary<GridState, GridState> grids = new Dictionary<GridState, GridState>();

        public PictureCopies(Dictionary<string, string> paths) { this.paths = paths; }

        public bool None => paths.Count == 0;

        ImageRecord Of(ImageRecord image)
        {
            if (image == null || image.Refused || !paths.TryGetValue(image.Path, out string copy)) return image;
            if (!images.TryGetValue(image, out var other))
                images[image] = other = new ImageRecord(copy, Path.GetFileNameWithoutExtension(copy), image.PixelW, image.PixelH, image.Orientation);
            return other;
        }

        public Cell Of(Cell cell)
        {
            var image = Of(cell.Image);
            if (image == cell.Image) return cell;
            if (!cells.TryGetValue(cell, out var other)) cells[cell] = other = cell.WithImage(image);
            return other;
        }

        /// <summary>The grid with the copies; itself when it has none of the originals.</summary>
        public GridState Of(GridState grid)
        {
            if (grid == null || None) return grid;
            if (!grids.TryGetValue(grid, out var other)) grids[grid] = other = grid.WithCells(Of);
            return other;
        }
    }
}
