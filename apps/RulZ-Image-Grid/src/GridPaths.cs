using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

namespace RulZImageGrid
{
    /// <summary>
    /// Every look at an image file goes through these, so a test can see which files are touched, or stand in for a server.
    /// </summary>
    static class Disk
    {
        internal static Func<string, bool> Exists = File.Exists;
        internal static Func<string, Stream> OpenRead = File.OpenRead;
        /// <summary>For the texts in and beside an image: also when another program has the file open for writing, and without keeping that one from it.</summary>
        internal static Func<string, Stream> OpenShared = p => new FileStream(p, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    }

    /// <summary>
    /// The paths in a grid file. The file can come from someone else, and Windows signs in to a server just by looking at a
    /// path on it, so everything here works on the text of a path only. (Path.GetFullPath doesn't: it looks up short names
    /// such as PROGRA~1 on the disk, or on the server.)
    /// </summary>
    static class GridPaths
    {
        const int Longest = 32000; // what Windows can open

        /// <summary>
        /// A full path in its one plain form, C:\folder\file or \\server\share\file: with backslashes, and without "." and
        /// "..". Null for anything else: a relative path, a device (\\.\, CON), or a name that no file can have, which
        /// Windows might read as something else.
        /// </summary>
        public static string Normalize(string path)
        {
            if (string.IsNullOrEmpty(path) || path.Length > Longest) return null;
            string p = path.Replace('/', '\\');
            bool drive = p.StartsWith(@"\\?\", StringComparison.Ordinal);
            if (p.StartsWith(@"\\?\UNC\", StringComparison.OrdinalIgnoreCase))
            {
                p = @"\\" + p.Substring(8);
                drive = false;
            }
            else if (drive) p = p.Substring(4);

            string root = Root(p);
            if (root == null || (drive && root[1] != ':')) return null;
            var parts = new List<string>();
            foreach (var part in p.Substring(root.Length).Split('\\'))
            {
                if (part.Length == 0 || part == ".") continue;
                if (part == "..")
                {
                    if (parts.Count > 0) parts.RemoveAt(parts.Count - 1); // never past the drive or the share, as in Windows
                }
                else if (IsName(part)) parts.Add(part);
                else return null;
            }
            return parts.Count == 0 ? null : root + string.Join("\\", parts);
        }

        /// <summary>The start of a full path: C:\ or \\server\share\. Null when it has none.</summary>
        static string Root(string p)
        {
            if (p.Length > 3 && p[1] == ':' && p[2] == '\\' && (p[0] >= 'A' && p[0] <= 'Z' || p[0] >= 'a' && p[0] <= 'z')) return p.Substring(0, 3);
            if (!p.StartsWith(@"\\", StringComparison.Ordinal)) return null;
            int server = p.IndexOf('\\', 2), share = server < 0 ? -1 : p.IndexOf('\\', server + 1);
            if (share < 0 || !IsName(p.Substring(2, server - 2)) || !IsName(p.Substring(server + 1, share - server - 1))) return null;
            return p.Substring(0, share + 1);
        }

        static bool IsName(string name)
        {
            // Windows drops dots and spaces at the end of a name, so ".. " could be more than it seems.
            if (name.Length == 0 || name[name.Length - 1] == '.' || name[name.Length - 1] == ' ') return false;
            foreach (char c in name) if (c < ' ' || "<>:\"|?*\\/".IndexOf(c) >= 0) return false;
            int dot = name.IndexOf('.');
            return !Devices.Contains((dot < 0 ? name : name.Substring(0, dot)).TrimEnd(' '));
        }

        static readonly HashSet<string> Devices = new HashSet<string>(
            new[] { "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$" }.Concat("123456789\u00B9\u00B2\u00B3".SelectMany(n => new[] { "COM" + n, "LPT" + n })),
            StringComparer.OrdinalIgnoreCase);

        /// <summary>
        /// A path that is relative to a folder (which is in the form that <see cref="Normalize"/> gives), in full. Null when
        /// it isn't relative: it starts at a root, or names a drive or a device.
        /// </summary>
        public static string Combine(string folder, string relative)
        {
            if (string.IsNullOrEmpty(relative) || relative[0] == '\\' || relative[0] == '/' || relative.IndexOf(':') >= 0) return null;
            return Normalize(folder.TrimEnd('\\') + "\\" + relative);
        }

        /// <summary>The folder of a file; both in the form that <see cref="Normalize"/> gives, but a drive has no slash at its end.</summary>
        public static string Folder(string path) => path.Substring(0, path.LastIndexOf('\\'));

        public static string NameOf(string path) => path.Substring(path.LastIndexOf('\\') + 1);

        /// <summary>The way from a folder to a file, or null when they are on different drives or shares. Both in the form that <see cref="Normalize"/> gives.</summary>
        public static string Relative(string folder, string file)
        {
            string root = Root(file);
            string from = folder + "\\"; // so the folder can be the drive or the share itself
            if (!from.StartsWith(root, StringComparison.OrdinalIgnoreCase)) return null;
            string[] a = from.Substring(root.Length).Split(new[] { '\\' }, StringSplitOptions.RemoveEmptyEntries), b = file.Substring(root.Length).Split('\\');
            int same = 0;
            while (same < a.Length && same < b.Length - 1 && string.Equals(a[same], b[same], StringComparison.OrdinalIgnoreCase)) same++;
            return string.Join("\\", Enumerable.Repeat("..", a.Length - same).Concat(b.Skip(same)));
        }

        /// <summary>
        /// The network share a path is on, as \\server\share, or null when it is on this PC. Also for a drive letter that
        /// stands for a share; that letter itself ("Z:") when Windows doesn't say for which.
        /// </summary>
        public static string Share(string path) => path[1] == ':' ? DriveShare(char.ToUpperInvariant(path[0])) : Root(path).TrimEnd('\\');

        /// <summary>The share a drive letter stands for, or null for a drive of this PC; a test swaps in its own drives.</summary>
        internal static Func<char, string> DriveShare = FindDriveShare;

        /// <summary>Asks Windows' own lists only. (GetDriveType opens the drive, which can sign in to the server.)</summary>
        internal static string FindDriveShare(char letter)
        {
            string drive = letter + ":";
            for (int step = 0; step < 8; step++) // a drive can stand for a folder on another one (subst)
            {
                var text = new StringBuilder(1024);
                int length = text.Capacity;
                int result = WNetGetConnection(drive, text, ref length);
                // Unavailable: a remembered drive that isn't connected now. Looking at it can connect it.
                if (result == Ok || result == Unavailable || result == MoreData) return ShareName(text.ToString()) ?? drive;

                text = new StringBuilder(4096);
                if (QueryDosDevice(drive, text, text.Capacity) == 0) return null; // no such drive
                string target = text.ToString();
                if (target.StartsWith(@"\??\UNC\", StringComparison.OrdinalIgnoreCase)) return ShareName(@"\\" + target.Substring(8)) ?? drive;
                if (target.StartsWith(@"\??\", StringComparison.Ordinal) && target.Length >= 6 && target[5] == ':')
                {
                    drive = target.Substring(4, 2);
                    continue;
                }
                // Network drives are at \Device\LanmanRedirector\;Z:0000\server\share, \Device\Mup\… or alike.
                bool network = target.Contains(@"\;") || target.StartsWith(@"\Device\Mup", StringComparison.OrdinalIgnoreCase);
                return network ? drive : null;
            }
            return drive;
        }

        static string ShareName(string path)
        {
            string root = Root(path.TrimEnd('\\') + "\\");
            return root?.TrimEnd('\\');
        }

        const int Ok = 0, MoreData = 234, Unavailable = 1201;

        [DllImport("mpr.dll", CharSet = CharSet.Unicode, EntryPoint = "WNetGetConnectionW")]
        static extern int WNetGetConnection(string drive, StringBuilder remote, ref int length);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, EntryPoint = "QueryDosDeviceW")]
        static extern uint QueryDosDevice(string device, StringBuilder target, int length);
    }
}
