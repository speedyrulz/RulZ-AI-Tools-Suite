using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace RulZImageGrid
{
    /// <summary>
    /// Looks for the images a grid is missing in a folder and its subfolders, by file name. Of several with the same name it
    /// takes the one whose folders are named like the ones the image was in, and then the one of the same size. It never
    /// guesses: what is left in doubt stays missing.
    /// </summary>
    sealed class MissingImages
    {
        /// <summary>A whole drive picked by mistake ends here. Not constant so a test needn't make as many.</summary>
        internal static int MostFolders = 20000;

        /// <summary>The new record for each one found.</summary>
        public readonly Dictionary<ImageRecord, ImageRecord> Found = new Dictionary<ImageRecord, ImageRecord>();
        public int InDoubt;      // images with several matches that nothing tells apart
        public int OtherShape;   // images whose only matches have another shape
        public bool StoppedEarly; // there were more folders than it looks in

        sealed class Match
        {
            public string Path;
            public int Width, Height, Orientation, Alike; // Alike: how many names at the end of the path are the same, the file's own included
        }

        /// <summary>Not for the UI thread; it needs an STA one, as it reads the images' sizes.</summary>
        /// <param name="stop">Asked before each folder and file: true ends the search.</param>
        /// <param name="inUse">The files of the grid's other images (whatever the case): a missing step2\a.png is not the step1\a.png that is there.</param>
        public static MissingImages Search(string folder, IEnumerable<ImageRecord> missing, Func<bool> stop, HashSet<string> inUse = null)
        {
            var result = new MissingImages();
            var images = missing.Distinct().ToList();
            var byName = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
            foreach (var image in images) byName[NameOf(image)] = new List<string>();
            result.ListFiles(folder, byName, stop);

            var headers = new Dictionary<string, (int w, int h, int orientation)?>(); // null: can't be opened, so it isn't the one
            (int w, int h, int orientation)? Header(string path)
            {
                if (headers.TryGetValue(path, out var known)) return known;
                try { known = ImageLoader.ReadHeader(path); }
                catch (Exception ex) when (!(ex is OutOfMemoryException)) { }
                return headers[path] = known;
            }
            var best = new Dictionary<ImageRecord, Match>();
            foreach (var image in images)
            {
                bool otherShape = false;
                var matches = new List<Match>();
                foreach (var path in byName[NameOf(image)])
                {
                    if (stop()) return result;
                    if (inUse != null && inUse.Contains(path) && !string.Equals(path, image.Path, StringComparison.OrdinalIgnoreCase)) continue;
                    if (!(Header(path) is (int w, int h, int orientation))) continue;
                    if (ImageLoader.SameShape(w, h, image.PixelW, image.PixelH))
                        matches.Add(new Match { Path = path, Width = w, Height = h, Orientation = orientation, Alike = Alike(path, image) });
                    else otherShape = true;
                }
                if (matches.Count == 0)
                {
                    if (otherShape) result.OtherShape++;
                    continue;
                }
                int nearest = matches.Max(m => m.Alike);
                matches = matches.Where(m => m.Alike == nearest).ToList();
                if (matches.Count > 1) matches = matches.Where(m => m.Width == image.PixelW && m.Height == image.PixelH).ToList();
                if (matches.Count == 1) best[image] = matches[0];
                else result.InDoubt++;
            }

            // One file for two images that were different files (step1\a.png and step2\a.png): only for the one it is more like.
            foreach (var same in best.GroupBy(b => b.Value.Path, StringComparer.OrdinalIgnoreCase))
            {
                int most = same.Max(b => b.Value.Alike);
                var likely = same.Where(b => b.Value.Alike == most).ToList();
                bool one = likely.Select(b => b.Key.Path).Distinct(StringComparer.OrdinalIgnoreCase).Count() == 1;
                foreach (var b in same)
                {
                    var m = b.Value;
                    if (one && m.Alike == most)
                        result.Found[b.Key] = new ImageRecord(m.Path, System.IO.Path.GetFileNameWithoutExtension(m.Path), m.Width, m.Height, m.Orientation);
                    else result.InDoubt++;
                }
            }
            return result;
        }

        static string NameOf(ImageRecord image) => image.Path.Substring(image.Path.LastIndexOf('\\') + 1);

        void ListFiles(string folder, Dictionary<string, List<string>> byName, Func<bool> stop)
        {
            var queue = new Queue<DirectoryInfo>(); // the nearest folders first
            queue.Enqueue(new DirectoryInfo(folder));
            for (int looked = 0; queue.Count > 0; looked++)
            {
                if (looked >= MostFolders)
                {
                    StoppedEarly = true;
                    return;
                }
                try
                {
                    foreach (var entry in queue.Dequeue().EnumerateFileSystemInfos())
                    {
                        if (stop()) return;
                        if (entry is DirectoryInfo sub)
                        {
                            // Not through links to other folders: they can go round in circles, or to another PC.
                            if ((sub.Attributes & (FileAttributes.Hidden | FileAttributes.System | FileAttributes.ReparsePoint)) == 0) queue.Enqueue(sub);
                        }
                        else if (byName.TryGetValue(entry.Name, out var paths)) paths.Add(entry.FullName);
                    }
                }
                catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException) { } // not ours to read: the others may have them
            }
        }

        static int Alike(string path, ImageRecord image)
        {
            int With(string old)
            {
                string[] a = path.Split('\\'), b = old.Split('\\');
                int n = 0;
                while (n < a.Length && n < b.Length && string.Equals(a[a.Length - 1 - n], b[b.Length - 1 - n], StringComparison.OrdinalIgnoreCase)) n++;
                return n;
            }
            return Math.Max(With(image.Path), image.Beside == null ? 0 : With(image.Beside));
        }
    }
}
