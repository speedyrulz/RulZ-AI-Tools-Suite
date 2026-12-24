using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // The app's colors. Dark (black and red, matching the RulZ logo) is the default; Light is white with the
    // same red. Code reads the current palette through Theme; MainForm.ApplyTheme re-colors the controls.
    sealed class Palette
    {
        public bool IsLight;
        public Color Back, Panel, Control, Hover, Border, BorderStrong, Text, Dim;
        public Color Accent, AccentText, AccentFill, AccentFillHover, AccentPressed, OnAccent, Overlay, ErrorText;
        // Only the new look's palettes (NewUi/NewPalettes.cs) set these.
        public Color Rail, Body, Faint, AccentSoft, AccentDisabledBg, AccentDisabledFg, Ok, Warn, WarnText,
            DangerBg, DangerText, DangerBorder, DangerHover;
        public string LogoResource, MarkResource;

        public static readonly Palette Dark = new Palette
        {
            // Values follow the launcher: bg, panel, panel-2 (Control), hover, border, border-strong, text, muted (Dim).
            Back = Color.FromArgb(5, 5, 5),
            Panel = Color.FromArgb(12, 12, 14),
            Control = Color.FromArgb(20, 20, 23),
            Hover = Color.FromArgb(28, 28, 33),
            Border = Color.FromArgb(35, 35, 40),
            BorderStrong = Color.FromArgb(52, 52, 59),
            Text = Color.FromArgb(242, 242, 243),
            Dim = Color.FromArgb(163, 163, 171),
            Accent = Color.FromArgb(237, 0, 13),          // the logo red
            AccentText = Color.FromArgb(255, 107, 114),   // red that stays readable on black
            AccentFill = Color.FromArgb(237, 0, 13),      // selected toggles and the Keep buttons: solid accent
            AccentFillHover = Color.FromArgb(255, 38, 51),
            AccentPressed = Color.FromArgb(200, 0, 11),
            OnAccent = Color.FromArgb(255, 255, 255),
            Overlay = Color.FromArgb(16, 16, 18),         // boxes behind text drawn over the images
            ErrorText = Color.FromArgb(255, 138, 142),
            LogoResource = "RulZ.ImageTournament.logo.png",
        };

        public static readonly Palette Light = new Palette
        {
            IsLight = true,
            Back = Color.FromArgb(255, 255, 255),
            Panel = Color.FromArgb(245, 245, 247),
            Control = Color.FromArgb(235, 235, 239),
            Hover = Color.FromArgb(226, 226, 231),
            Border = Color.FromArgb(217, 217, 222),
            BorderStrong = Color.FromArgb(196, 196, 203),
            Text = Color.FromArgb(17, 17, 20),
            Dim = Color.FromArgb(95, 96, 104),
            Accent = Color.FromArgb(237, 0, 13),
            AccentText = Color.FromArgb(200, 0, 11),      // a little darker so small text reads well on white
            AccentFill = Color.FromArgb(237, 0, 13),
            AccentFillHover = Color.FromArgb(200, 0, 11),
            AccentPressed = Color.FromArgb(168, 0, 10),
            OnAccent = Color.FromArgb(255, 255, 255),
            Overlay = Color.FromArgb(255, 255, 255),
            ErrorText = Color.FromArgb(180, 0, 10),
            LogoResource = "RulZ.ImageTournament.logo-light.png",
        };
    }

    static class Theme
    {
        public static Palette Current = Palette.Dark;

        public static bool IsLight { get { return Current.IsLight; } }
        public static Color Back { get { return Current.Back; } }
        public static Color Panel { get { return Current.Panel; } }
        public static Color Control { get { return Current.Control; } }
        public static Color Hover { get { return Current.Hover; } }
        public static Color Border { get { return Current.Border; } }
        public static Color BorderStrong { get { return Current.BorderStrong; } }
        public static Color Text { get { return Current.Text; } }
        public static Color Dim { get { return Current.Dim; } }
        public static Color Accent { get { return Current.Accent; } }
        public static Color AccentText { get { return Current.AccentText; } }
        public static Color AccentFill { get { return Current.AccentFill; } }
        public static Color AccentFillHover { get { return Current.AccentFillHover; } }
        public static Color AccentPressed { get { return Current.AccentPressed; } }
        public static Color OnAccent { get { return Current.OnAccent; } }
        public static Color ErrorText { get { return Current.ErrorText; } }

        // The UI face: Segoe UI Variable Text on Windows 11, Segoe UI where that family is not installed.
        public static readonly string UiFamily = FindUiFamily();

        static string FindUiFamily()
        {
            try
            {
                using (var f = new Font("Segoe UI Variable Text", 10f))
                    if (string.Equals(f.Name, "Segoe UI Variable Text", StringComparison.OrdinalIgnoreCase)) return f.Name;
            }
            catch (ArgumentException) { }
            return "Segoe UI";
        }

        public static Font Font(float points) { return new Font(UiFamily, points); }
        public static Font Font(float points, FontStyle style) { return new Font(UiFamily, points, style); }

        // Semibold (600) for labels and buttons, and the display face for titles and numbers. GDI+ reaches the
        // weights of Segoe UI Variable through their own family names; where those are missing, Segoe UI Semibold,
        // and bold as the last resort.
        static readonly string SemiboldFamily = FindFamily(UiFamily == "Segoe UI" ? null : "Segoe UI Variable Text Semibold", "Segoe UI Semibold");
        static readonly string DisplayFamily = FindFamily("Segoe UI Variable Display", "Segoe UI");
        static readonly string DisplaySemiboldFamily = FindFamily("Segoe UI Variable Display Semibold", SemiboldFamily);

        static string FindFamily(params string[] names)
        {
            foreach (var name in names)
            {
                if (name == null) continue;
                try
                {
                    using (var f = new Font(name, 10f))
                        if (string.Equals(f.Name, name, StringComparison.OrdinalIgnoreCase)) return f.Name;
                }
                catch (ArgumentException) { }
            }
            return null;
        }

        public static Font Semibold(float points)
        {
            return SemiboldFamily != null ? new Font(SemiboldFamily, points) : new Font(UiFamily, points, FontStyle.Bold);
        }

        public static Font Display(float points, bool semibold)
        {
            if (semibold) return DisplaySemiboldFamily != null ? new Font(DisplaySemiboldFamily, points) : new Font(UiFamily, points, FontStyle.Bold);
            return new Font(DisplayFamily ?? UiFamily, points);
        }

        // The R mark for the new look's rail (no mark for the old palettes).
        public static Bitmap LoadMark(Palette palette)
        {
            return palette.MarkResource == null ? null : LoadBitmap(palette.MarkResource);
        }

        // The translucent box behind text drawn over images.
        public static Color Overlay(int alpha) { return Color.FromArgb(alpha, Current.Overlay); }

        // The wordmark, embedded in the .exe by build.ps1: white lettering for dark, the original black for light.
        public static Bitmap LoadLogo(Palette palette) { return LoadBitmap(palette.LogoResource); }

        static Bitmap LoadBitmap(string resource)
        {
            using (var s = typeof(Theme).Assembly.GetManifestResourceStream(resource))
            {
                if (s == null) return null;
                using (var img = Image.FromStream(s)) return new Bitmap(img);
            }
        }
    }

    // Draws an image scaled to fit, keeping its aspect ratio, with high-quality filtering.
    sealed class LogoBox : System.Windows.Forms.Control
    {
        Image _image;

        public Image Image
        {
            get { return _image; }
            set { _image = value; Invalidate(); }
        }

        public LogoBox(Image image)
        {
            _image = image;
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer
                     | ControlStyles.ResizeRedraw | ControlStyles.SupportsTransparentBackColor, true);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            if (_image == null) return;
            float s = Math.Min((float)ClientSize.Width / _image.Width, (float)ClientSize.Height / _image.Height);
            float w = _image.Width * s, h = _image.Height * s;
            e.Graphics.InterpolationMode = System.Drawing.Drawing2D.InterpolationMode.HighQualityBicubic;
            e.Graphics.PixelOffsetMode = System.Drawing.Drawing2D.PixelOffsetMode.HighQuality;
            e.Graphics.DrawImage(_image, (ClientSize.Width - w) / 2, (ClientSize.Height - h) / 2, w, h);
        }
    }

    // Windows allows a name with half an emoji in it (a lone surrogate: some downloaders cut long titles there), which UTF-8
    // can't hold: writing one threw, or read back as another name. In the app's files such a half is written as |uD83D|;
    // "|" can't be in a Windows path. Every other text is written as it is.
    static class PathText
    {
        public static string Escape(string s)
        {
            if (s == null) return null;
            StringBuilder b = null; // made at the first lone surrogate
            for (int i = 0; i < s.Length; i++)
            {
                bool pair = char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]);
                if (!pair && char.IsSurrogate(s[i]))
                {
                    if (b == null) b = new StringBuilder(s, 0, i, s.Length + 16);
                    b.Append("|u").Append(((int)s[i]).ToString("X4", CultureInfo.InvariantCulture)).Append('|');
                    continue;
                }
                if (b != null) b.Append(s[i]);
                if (pair) { i++; if (b != null) b.Append(s[i]); }
            }
            return b == null ? s : b.ToString();
        }

        public static string Unescape(string s)
        {
            if (s == null || s.IndexOf("|u", StringComparison.Ordinal) < 0) return s;
            return System.Text.RegularExpressions.Regex.Replace(s, @"\|u(D[89A-F][0-9A-F]{2})\|",
                m => ((char)int.Parse(m.Groups[1].Value, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture)).ToString());
        }
    }

    // Simple key=value settings stored in %APPDATA%\RulZ Image Tournament.
    // If the RULZ_TOURNAMENT_DATA environment variable names a folder, <that folder>\RulZ Image Tournament is
    // used instead (for testing or a portable copy), and the normal settings and saved tournament are left alone.
    sealed class Settings
    {
        public static readonly string Folder = Path.Combine(DataRoot(), "RulZ Image Tournament");

        static string DataRoot()
        {
            string custom = Environment.GetEnvironmentVariable("RULZ_TOURNAMENT_DATA");
            if (!string.IsNullOrWhiteSpace(custom))
            {
                try { return Path.GetFullPath(Environment.ExpandEnvironmentVariables(custom.Trim().Trim('"'))); }
                catch (ArgumentException) { }
                catch (NotSupportedException) { }
            }
            return Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        }

        static string FilePath { get { return Path.Combine(Folder, "settings.ini"); } }

        readonly Dictionary<string, string> _values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        bool _changed; // a value differs from what was loaded or last saved

        public static Settings Load()
        {
            return LoadFrom(FilePath, 2000);
        }

        // A file another program holds for a moment (a backup or sync tool) is tried again for up to waitMs: starting with
        // no settings would ask for the look again and then write the defaults over the user's choices.
        internal static Settings LoadFrom(string path, int waitMs)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            while (true)
            {
                var s = new Settings();
                try
                {
                    using (var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                    using (var r = new StreamReader(f))
                        for (string line; (line = r.ReadLine()) != null; )
                        {
                            int eq = line.IndexOf('=');
                            if (eq > 0) s._values[line.Substring(0, eq).Trim()] = PathText.Unescape(line.Substring(eq + 1));
                        }
                    return s;
                }
                catch (FileNotFoundException) { return s; }
                catch (DirectoryNotFoundException) { return s; }
                catch (UnauthorizedAccessException) { return s; }
                catch (IOException) { if (clock.ElapsedMilliseconds >= waitMs) return s; }
                System.Threading.Thread.Sleep(100);
            }
        }

        // Written to a temporary file that then replaces the old one, so a crash mid-write (settings are now
        // saved whenever an option changes) can't leave a half-written file. False if it couldn't be written
        // (the folder is read-only, or another program has the file open); SaveError then says why.
        // Nothing is written when no value changed since the last time (the Losers folder box saves whenever it is left).
        public bool Save()
        {
            if (_changed || !File.Exists(FilePath)) _changed = !SaveTo(FilePath);
            return !_changed;
        }

        public string SaveError { get; private set; }

        internal bool SaveTo(string path)
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                string tmp = path + ".tmp";
                File.WriteAllLines(tmp, _values.Select(kv => kv.Key + "=" + PathText.Escape(kv.Value)));
                JournalFile.Replace(tmp, path);
                SaveError = null;
                return true;
            }
            catch (IOException ex) { SaveError = ex.Message; }
            catch (UnauthorizedAccessException ex) { SaveError = ex.Message; }
            return false;
        }

        public string Get(string key, string fallback)
        {
            string v;
            return _values.TryGetValue(key, out v) ? v : fallback;
        }

        public int GetInt(string key, int fallback)
        {
            int v;
            return int.TryParse(Get(key, null), NumberStyles.Integer, CultureInfo.InvariantCulture, out v) ? v : fallback;
        }

        public bool Has(string key) { return _values.ContainsKey(key); }

        public bool GetBool(string key, bool fallback)
        {
            bool v;
            return bool.TryParse(Get(key, null), out v) ? v : fallback;
        }

        public void Set(string key, object value)
        {
            string text = Convert.ToString(value, CultureInfo.InvariantCulture), old;
            if (_values.TryGetValue(key, out old) && old == text) return;
            _values[key] = text;
            _changed = true;
        }

        public void Remove(string key) { if (_values.Remove(key)) _changed = true; }
    }

    // Counts failed saves of one file in a row. A single failure is usually a backup or sync tool holding the
    // file for a moment, and the next try works; WarnAfter failures in a row mean the user should be told.
    sealed class SaveFailures
    {
        public const int WarnAfter = 3;

        public int InARow { get; private set; }

        // Records how a save went; true when the failures in a row have reached WarnAfter.
        public bool Record(bool saved)
        {
            InARow = saved ? 0 : InARow + 1;
            return InARow >= WarnAfter;
        }
    }

    // What was found in the saved tournament file at startup.
    enum SavedStateKind
    {
        None,       // no file
        Unreadable, // it couldn't be read (another program had it open): left alone
        Damaged,    // read, but not a tournament this version understands: moved aside (or left, if that failed)
        Finished,   // a tournament with no match left (the champion was decided): nothing to resume
        Resumable,
    }

    static class SavedState
    {
        // Reads the saved tournament at path. A file that can't be understood (damaged, hand-edited, or written
        // by a newer version with a different header) is never deleted: it is renamed to
        // "<name>.unreadable-<yyyyMMdd-HHmmss>" in the same folder, and keptAs says where it is now (the
        // original path if the rename failed). A file that can't be read at all is left exactly as it is.
        public static SavedStateKind Read(string path, DateTime now, out Tournament saved, out string keptAs)
        {
            saved = null;
            keptAs = null;
            try
            {
                // Opened directly rather than asking File.Exists first: File.Exists also says false when the
                // file can't be reached (access denied), and that save must be held, not taken as absent.
                using (var r = new StreamReader(path)) saved = Tournament.Load(r);
            }
            catch (FileNotFoundException) { return SavedStateKind.None; }
            catch (DirectoryNotFoundException) { return SavedStateKind.None; }
            catch (IOException) { return SavedStateKind.Unreadable; }
            catch (UnauthorizedAccessException) { return SavedStateKind.Unreadable; }
            // The app never saves an empty tournament, so one with no images left (e.g. a file cut short after
            // its header) is damaged, not finished.
            if (saved == null || saved.IsEmpty)
            {
                saved = null;
                keptAs = MoveAside(path, now);
                return SavedStateKind.Damaged;
            }
            saved.SetResults(ResultsFile.Read(Path.GetDirectoryName(path), saved.ResultsNumber, saved.Id, saved.MatchesPlayed));
            return saved.HasMatch ? SavedStateKind.Resumable : SavedStateKind.Finished;
        }

        static string MoveAside(string path, DateTime now)
        {
            string target = path + ".unreadable-" + now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
            try
            {
                string candidate = target;
                for (int i = 2; File.Exists(candidate) || Directory.Exists(candidate); i++) candidate = target + "-" + i;
                File.Move(path, candidate);
                return candidate;
            }
            catch (IOException) { return path; }
            catch (UnauthorizedAccessException) { return path; }
        }
    }

    // How much decoded image memory the cache may hold before it stops preloading the next match. The pair on
    // screen is always loaded; only the preloads wait. An 8192 x 8192 image with its halved copies is ~350 MB.
    static class DecodeBudget
    {
        public static long Limit(bool is64BitProcess)
        {
            return is64BitProcess ? 1536L * 1024 * 1024 : 400L * 1024 * 1024;
        }

        // The memory a decoded image's bitmaps take: 4 bytes a pixel (32-bit PArgb) over every halved copy.
        public static long Bytes(IEnumerable<Size> mips)
        {
            long total = 0;
            foreach (var m in mips) total += (long)m.Width * m.Height * 4;
            return total;
        }

        // What a cache holds. A decode still running isn't known yet, so each counts as much as the largest finished
        // one: as nothing, two very large preloads would both start and overshoot the limit.
        public static long Bytes(IEnumerable<long> finished, int running)
        {
            long total = 0, largest = 0;
            foreach (long bytes in finished)
            {
                total += bytes;
                largest = Math.Max(largest, bytes);
            }
            return total + running * largest;
        }

        public static bool MayPreload(long cachedBytes, bool is64BitProcess)
        {
            return cachedBytes < Limit(is64BitProcess);
        }
    }

    // Small journal files that must survive the app ending at any moment (a crash, a kill, Windows shutting down).
    static class JournalFile
    {
        // Appends a line (or several, joined by line breaks) and flushes it to disk before returning. If the file
        // ends in a line cut short (the app ended mid-write), that piece is cut off first: the new line would
        // otherwise be glued to it and ignored with it, and ending it with a line break instead would turn a cut
        // "C:\Pictures\a.jpg" into a complete "C:\Pictures". Throws IOException or UnauthorizedAccessException.
        public static void AppendLine(string path, string text)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            byte[] bytes = Encoding.UTF8.GetBytes(text + "\r\n");
            using (var fs = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read))
            {
                long whole = fs.Length;
                for (; whole > 0; whole--)
                {
                    fs.Seek(whole - 1, SeekOrigin.Begin);
                    if (fs.ReadByte() == '\n') break;
                }
                if (whole < fs.Length) fs.SetLength(whole);
                fs.Seek(0, SeekOrigin.End);
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(true);
            }
        }

        // The file's complete lines, or null when there is no file or it can't be read.
        public static List<string> ReadLines(string path)
        {
            try { return CompleteLines(File.ReadAllText(path, Encoding.UTF8)); }
            catch (IOException) { return null; }
            catch (UnauthorizedAccessException) { return null; }
        }

        // What comes after the last line break is a line cut short (or nothing), so it is left out. A cut-off
        // line that still ended in a line break can't happen: lines are written whole, break last.
        internal static List<string> CompleteLines(string text)
        {
            var lines = new List<string>();
            int end = text == null ? -1 : text.LastIndexOf('\n');
            if (end < 0) return lines;
            foreach (var line in text.Substring(0, end).Split('\n'))
            {
                string l = line.TrimEnd('\r');
                if (l.Length > 0) lines.Add(l);
            }
            return lines;
        }

        // Writes the lines to a temporary file that then replaces the old one, or deletes the file when there
        // are none, so a crash mid-write leaves the old file whole. Throws like AppendLine.
        public static void Rewrite(string path, IList<string> lines)
        {
            if (lines.Count == 0) { File.Delete(path); return; }
            string tmp = path + ".tmp";
            byte[] bytes = Encoding.UTF8.GetBytes(string.Join("\r\n", lines) + "\r\n");
            using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(true);
            }
            Replace(tmp, path);
        }

        // Puts a finished temporary file in the place of path, whether or not that exists yet.
        public static void Replace(string tmp, string path)
        {
            if (File.Exists(path)) File.Replace(tmp, path, null);
            else File.Move(tmp, path);
        }
    }

    // launches.txt in the data folder: the paths of launches queued before the window was shown (see
    // LaunchInbox). Those launches were told their paths were taken and have ended, so if this copy is killed or
    // crashes before its window is up, the paths would be lost; the next start reads them back from here. The
    // window deletes the file once a saved tournament.txt has the images (or the user turned them down).
    // One absolute path per line.
    static class QueuedLaunches
    {
        // False if they couldn't be written (the launch is still answered: this is a safety net).
        public static bool Append(string path, IEnumerable<string> paths)
        {
            var lines = paths.Where(IsUsable).Select(PathText.Escape).ToList();
            if (lines.Count == 0) return true;
            try { JournalFile.AppendLine(path, string.Join("\r\n", lines)); return true; }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        // Null when there is no file (or it can't be read). A line that can't be an absolute path a launch sent
        // (damaged) is left out: a cut-off "C:\Pictures" would otherwise add that whole folder.
        public static string[] Read(string path)
        {
            List<string> lines = JournalFile.ReadLines(path);
            return lines == null ? null : lines.Select(PathText.Unescape).Where(IsUsable).ToArray();
        }

        public static bool Delete(string path)
        {
            try { File.Delete(path); return true; }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        static bool IsUsable(string path)
        {
            if (string.IsNullOrEmpty(path) || path.IndexOfAny(Path.GetInvalidPathChars()) >= 0) return false;
            try { return Path.IsPathRooted(path) && string.Equals(Path.GetFullPath(path), path, StringComparison.OrdinalIgnoreCase); }
            catch (ArgumentException) { return false; }
            catch (NotSupportedException) { return false; }
            catch (IOException) { return false; }
            catch (System.Security.SecurityException) { return false; }
        }
    }

    // One pick in picks.txt (see PickJournal).
    sealed class PickEntry
    {
        public int Tournament;  // Tournament.Id of the tournament the pick was made in
        public int Played;      // Tournament.MatchesPlayed when the pick was made
        public bool KeepLeft;
        public string Left, Right;
    }

    // picks.txt in the data folder: picks written ahead of their file work. A pick moves, recycles or deletes its
    // loser first and is saved to tournament.txt afterwards, so if the app ends in between (Windows shutting down
    // stops waiting for it, a crash, a kill) the saved tournament still lists a loser whose file is gone, and
    // resuming would ask about a missing image. So each such pick writes a line here before touching the loser;
    // the line is pruned once tournament.txt has the pick, and resuming applies a line whose pick never got there
    // (Reconcile). tournament.txt itself is never changed by this.
    // A line: tournament id TAB played TAB keepLeft (0 or 1) TAB left TAB right TAB "." (the "." marks a complete line). Windows
    // paths can't contain tabs or line breaks. A line that doesn't parse (one cut short) is ignored.
    static class PickJournal
    {
        // A pick writes on a worker thread while the save timer may be pruning on the UI thread: one at a time, or
        // a prune's rewrite could drop a line written in the meantime.
        static readonly object Gate = new object();

        // Null if the line couldn't be read back (a path with a tab or line break: not a Windows path).
        public static string Format(PickEntry e)
        {
            if (e == null || !IsField(e.Left) || !IsField(e.Right) || e.Played < 0) return null;
            return e.Tournament.ToString(CultureInfo.InvariantCulture) + "\t" + e.Played.ToString(CultureInfo.InvariantCulture) + "\t" + (e.KeepLeft ? "1" : "0") + "\t" + PathText.Escape(e.Left) + "\t" + PathText.Escape(e.Right) + "\t.";
        }

        static bool IsField(string s)
        {
            return !string.IsNullOrEmpty(s) && s.IndexOfAny(new[] { '\t', '\r', '\n' }) < 0;
        }

        public static List<PickEntry> Parse(string text)
        {
            return Parse(JournalFile.CompleteLines(text));
        }

        public static List<PickEntry> Parse(IEnumerable<string> lines)
        {
            var entries = new List<PickEntry>();
            foreach (var line in lines)
            {
                PickEntry e = ParseLine(line);
                if (e != null) entries.Add(e);
            }
            return entries;
        }

        static PickEntry ParseLine(string line)
        {
            if (line == null) return null;
            string[] f = line.Split('\t');
            int id, played;
            if (f.Length != 6 || f[5] != "." || (f[2] != "0" && f[2] != "1") || f[3].Length == 0 || f[4].Length == 0
                || !int.TryParse(f[0], NumberStyles.None, CultureInfo.InvariantCulture, out id)
                || !int.TryParse(f[1], NumberStyles.None, CultureInfo.InvariantCulture, out played))
                return null;
            return new PickEntry { Tournament = id, Played = played, KeepLeft = f[2] == "1", Left = PathText.Unescape(f[3]), Right = PathText.Unescape(f[4]) };
        }

        // Written and flushed before the pick touches its loser. False if it couldn't be (the pick goes ahead).
        public static bool Append(string path, PickEntry e)
        {
            string line = Format(e);
            if (line == null) return false;
            lock (Gate)
            {
                try { JournalFile.AppendLine(path, line); return true; }
                catch (IOException) { return false; }
                catch (UnauthorizedAccessException) { return false; }
            }
        }

        // The journal's picks in the order they were made; none if there is no file or it can't be read.
        public static List<PickEntry> Read(string path)
        {
            lock (Gate)
            {
                List<string> lines = JournalFile.ReadLines(path);
                return lines == null ? new List<PickEntry>() : Parse(lines);
            }
        }

        // tournament.txt was just written with `played` matches decided: lines of earlier picks are dropped (the
        // file goes when none are left). Lines of this pick number and later stay: their picks may not be
        // recorded yet (a Windows shutdown saves without a pick whose file work is still running, and the save
        // timer can write one pick while the next one's file work runs). Never throws: a failed prune only leaves
        // lines that resuming skips (their pick numbers no longer match).
        // Lines of another tournament (one replaced or abandoned) go too.
        public static void Prune(string path, int tournament, int played) { Prune(path, tournament, played, null); }

        // current is asked while no line can be written: false if a pick was undone since `played` was read. The match may
        // have been decided again by now, and that pick's line has a lower number than `played`; the next save prunes.
        public static void Prune(string path, int tournament, int played, Func<bool> current)
        {
            // Runs on the UI thread too (from the save when closing). A worker writing its line holds the gate (on a slow drive, for
            // a while): then this prune is skipped rather than freezing the window; the next save prunes.
            if (!System.Threading.Monitor.TryEnter(Gate)) return;
            try
            {
                try
                {
                    if (current != null && !current()) return;
                    if (!File.Exists(path)) return;
                    List<string> lines = JournalFile.ReadLines(path);
                    if (lines == null) return;
                    var keep = Parse(lines).Where(e => e.Tournament == tournament && e.Played >= played).ToList();
                    if (keep.Count == lines.Count) return; // nothing to drop
                    JournalFile.Rewrite(path, keep.Select(Format).ToList());
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            finally { System.Threading.Monitor.Exit(Gate); }
        }

        // With the saved tournament it belongs to. False if it is still there.
        public static bool Delete(string path)
        {
            lock (Gate)
            {
                try { File.Delete(path); return true; }
                catch (IOException) { return false; }
                catch (UnauthorizedAccessException) { return false; }
            }
        }

        // Applies to a resumed tournament, in order, the journal's picks that its save doesn't have yet. A pick
        // is applied only when it was made on the tournament's current match (same pick number and pair), its
        // loser's file is gone (so the file work happened: a pick that failed, or was undone and its image moved
        // back, leaves the loser in place) and its winner's file is still there (when both are gone the drive is
        // probably not connected: the missing-files question handles that). Returns how many were applied.
        // Never throws: exists failing counts as "can't tell" and skips the line.
        public static int Reconcile(Tournament t, IEnumerable<PickEntry> entries, Func<string, bool> exists)
        {
            int applied = 0;
            if (t == null || entries == null) return 0;
            foreach (var e in entries)
            {
                if (e == null || !t.HasMatch || e.Tournament != t.Id || e.Played != t.MatchesPlayed
                    || !string.Equals(e.Left, t.Left, StringComparison.OrdinalIgnoreCase)
                    || !string.Equals(e.Right, t.Right, StringComparison.OrdinalIgnoreCase))
                    continue;
                string loser = e.KeepLeft ? e.Right : e.Left, winner = e.KeepLeft ? e.Left : e.Right;
                if (Exists(exists, loser) != 0 || Exists(exists, winner) != 1) continue;
                t.Choose(e.KeepLeft);
                applied++;
            }
            return applied;
        }

        // For Reconcile: true if the file is there, false only when Windows says this file is not found (its folder
        // is reachable). Throws when it can't tell: File.Exists answers false for an unplugged drive, a share that
        // dropped or a folder it may not read, and a loser there must never count as handled.
        public static bool FileExists(string path)
        {
            try { File.GetAttributes(path); return true; }
            catch (FileNotFoundException) { return false; }
        }

        // 1 there, 0 gone, -1 can't tell.
        static int Exists(Func<string, bool> exists, string path)
        {
            try { return exists(path) ? 1 : 0; }
            catch (Exception) { return -1; }
        }
    }

    // RULZ_BACKGROUND: set by a coding agent that launches the app to test it, so the window opens minimized on the
    // taskbar without taking focus. Off unless it is 1, true, yes or on.
    static class BackgroundMode
    {
        public static bool IsOn() { return Parse(Environment.GetEnvironmentVariable("RULZ_BACKGROUND")); }

        public static bool Parse(string value)
        {
            string v = (value ?? "").Trim().ToLowerInvariant();
            return v == "1" || v == "true" || v == "yes" || v == "on";
        }
    }

    static class NativeMethods
    {
        public const int EM_SETCUEBANNER = 0x1501;
        const int DWMWA_USE_IMMERSIVE_DARK_MODE = 20;

        [DllImport("shlwapi.dll", CharSet = CharSet.Unicode)]
        public static extern int StrCmpLogicalW(string a, string b);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        public static extern IntPtr SendMessage(IntPtr hWnd, int msg, IntPtr wParam, string lParam);

        [DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

        [DllImport("user32.dll")]
        static extern bool SetWindowPos(IntPtr hWnd, IntPtr after, int x, int y, int cx, int cy, uint flags);

        const uint SWP_NOSIZE = 0x1, SWP_NOMOVE = 0x2, SWP_NOZORDER = 0x4, SWP_NOACTIVATE = 0x10, SWP_FRAMECHANGED = 0x20;

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        static extern Microsoft.Win32.SafeHandles.SafeFileHandle CreateFile(string name, uint access, uint share, IntPtr security,
            uint disposition, uint flags, IntPtr template);

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool GetFileInformationByHandle(Microsoft.Win32.SafeHandles.SafeFileHandle file, out ByHandleInfo info);

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool GetFileInformationByHandleEx(Microsoft.Win32.SafeHandles.SafeFileHandle file, int infoClass, out FileIdInfo info, int size);

        [DllImport("user32.dll")]
        static extern bool ShowWindow(IntPtr hwnd, int command);

        [StructLayout(LayoutKind.Sequential)]
        struct ByHandleInfo
        {
            public uint Attributes;
            public System.Runtime.InteropServices.ComTypes.FILETIME Created, Accessed, Written;
            public uint VolumeSerial, SizeHigh, SizeLow, Links, IndexHigh, IndexLow;
        }

        // FILE_ID_INFO: the 64-bit volume serial and the full 128-bit file ID (ReFS IDs don't fit in 64 bits).
        [StructLayout(LayoutKind.Sequential)]
        struct FileIdInfo
        {
            public ulong VolumeSerial, IdLow, IdHigh;
        }

        struct FileIdentity
        {
            public ulong Volume, IdLow, IdHigh;
            public long Size, Written;
        }

        const uint FILE_READ_ATTRIBUTES = 0x80, FILE_SHARE_ALL = 0x7, OPEN_EXISTING = 3, FILE_FLAG_BACKUP_SEMANTICS = 0x02000000;
        const int FileIdInfoClass = 18, SW_RESTORE = 9;

        // Brings a minimized window back the way it was before (maximized if it was).
        public static void Restore(IntPtr hwnd)
        {
            ShowWindow(hwnd, SW_RESTORE);
        }

        // True when two paths are the same file on disk, even when spelled differently (a mapped drive and
        // its UNC path, a short 8.3 name, a junction or a hard link). The size and last-write time must match
        // too, as a second check against file systems whose IDs aren't unique: a wrong "same" would leave a
        // loser in place. When either file's ID can't be read (some NAS and WebDAV shares have none), the
        // cautious LooksLikeSameFile decides instead: calling two spellings of one file different would move
        // or delete the winner's file along with the loser.
        public static bool IsSameFile(string a, string b)
        {
            if (string.Equals(a, b, StringComparison.OrdinalIgnoreCase)) return true;
            FileIdentity x, y;
            bool knowA = Identify(a, out x), knowB = Identify(b, out y);
            if (knowA && knowB)
                return x.Volume == y.Volume && x.IdLow == y.IdLow && x.IdHigh == y.IdHigh && x.Size == y.Size && x.Written == y.Written;
            return LooksLikeSameFile(a, b);
        }

        // Without file IDs: the same file name, size and last-write time count as the same file. Two real
        // copies would then be taken for one, which only leaves a loser in place. Never throws: a missing,
        // locked or unreachable file is "not the same", so the pick goes ahead as it would have.
        internal static bool LooksLikeSameFile(string a, string b)
        {
            try
            {
                if (!string.Equals(Path.GetFileName(a), Path.GetFileName(b), StringComparison.OrdinalIgnoreCase)) return false;
                var x = new FileInfo(a);
                var y = new FileInfo(b);
                // Checked first: a missing file reports a 1601 write time instead of failing.
                if (!x.Exists || !y.Exists) return false;
                return x.Length == y.Length && x.LastWriteTimeUtc == y.LastWriteTimeUtc;
            }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
            catch (ArgumentException) { return false; }
            catch (NotSupportedException) { return false; }
            catch (System.Security.SecurityException) { return false; }
        }

        // A string naming a file or folder on disk however its path is spelled, or null if it can't be
        // opened or the file system has no usable file IDs.
        public static string FileKey(string path)
        {
            FileIdentity id;
            return Identify(path, out id) ? id.Volume.ToString("X") + ":" + id.IdHigh.ToString("X") + ":" + id.IdLow.ToString("X") : null;
        }

        static bool Identify(string path, out FileIdentity id)
        {
            id = new FileIdentity();
            using (var h = CreateFile(path, FILE_READ_ATTRIBUTES, FILE_SHARE_ALL, IntPtr.Zero, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, IntPtr.Zero))
            {
                ByHandleInfo info;
                if (h.IsInvalid || !GetFileInformationByHandle(h, out info)) return false;
                id.Volume = info.VolumeSerial;
                id.IdLow = (ulong)info.IndexHigh << 32 | info.IndexLow;
                id.Size = (long)info.SizeHigh << 32 | info.SizeLow;
                id.Written = (long)(uint)info.Written.dwHighDateTime << 32 | (uint)info.Written.dwLowDateTime;
                FileIdInfo full;
                if (GetFileInformationByHandleEx(h, FileIdInfoClass, out full, Marshal.SizeOf(typeof(FileIdInfo))))
                {
                    id.Volume = full.VolumeSerial;
                    id.IdLow = full.IdLow;
                    id.IdHigh = full.IdHigh;
                }
                // Some network and virtual file systems (WebDAV, some NAS and virtual-machine shares) report 0
                // for every file, which would make everything look like the same file.
                return (id.IdLow | id.IdHigh) != 0;
            }
        }

        // A dark or light title bar (Windows 10 20H1+ and 11). Redraws the frame so it also applies to an open window.
        public static void UseDarkTitleBar(IntPtr hwnd, bool dark)
        {
            int on = dark ? 1 : 0;
            try
            {
                DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ref on, sizeof(int));
                SetWindowPos(hwnd, IntPtr.Zero, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
            }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
        }

        // Rounded corners on Windows 11 (DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND); ignored elsewhere.
        public static void RoundCorners(IntPtr hwnd)
        {
            int round = 2;
            try { DwmSetWindowAttribute(hwnd, 33, ref round, sizeof(int)); }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
        }

        [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
        public static extern int SHCreateItemFromParsingName(string path, IntPtr pbc, ref Guid riid, out IShellItem item);
    }

    // The shell's object for a file or folder (FolderPicker and RecycleBin use it). The order of the methods is COM's.
    [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IShellItem
    {
        void BindToHandler(IntPtr pbc, ref Guid bhid, ref Guid riid, out IntPtr ppv);
        void GetParent(out IShellItem parent);
        void GetDisplayName(uint sigdn, out IntPtr name);
        void GetAttributes(uint mask, out uint attributes);
        void Compare(IShellItem other, uint hint, out int order);
    }

    // The modern Explorer-style folder picker (FolderBrowserDialog in .NET Framework is the old tree view).
    static class FolderPicker
    {
        const uint FOS_NOCHANGEDIR = 0x8, FOS_PICKFOLDERS = 0x20, FOS_FORCEFILESYSTEM = 0x40;
        const uint SIGDN_FILESYSPATH = 0x80058000;
        const int ERROR_CANCELLED = unchecked((int)0x800704C7);

        public static string Show(IWin32Window owner, string title, string initialFolder)
        {
            IFileDialog dialog;
            try { dialog = (IFileDialog)new FileOpenDialogRCW(); }
            catch (COMException) { return ShowLegacy(owner, title, initialFolder); }
            try
            {
                uint options;
                dialog.GetOptions(out options);
                dialog.SetOptions(options | FOS_NOCHANGEDIR | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
                dialog.SetTitle(title);
                if (!string.IsNullOrEmpty(initialFolder) && Directory.Exists(initialFolder))
                {
                    IShellItem item;
                    Guid iid = typeof(IShellItem).GUID;
                    if (NativeMethods.SHCreateItemFromParsingName(initialFolder, IntPtr.Zero, ref iid, out item) == 0)
                    {
                        dialog.SetFolder(item);
                        Marshal.ReleaseComObject(item);
                    }
                }
                int hr = dialog.Show(owner == null ? IntPtr.Zero : owner.Handle);
                if (hr == ERROR_CANCELLED) return null;
                if (hr != 0) Marshal.ThrowExceptionForHR(hr);
                IShellItem result;
                dialog.GetResult(out result);
                try
                {
                    IntPtr name;
                    result.GetDisplayName(SIGDN_FILESYSPATH, out name);
                    try { return Marshal.PtrToStringUni(name); }
                    finally { Marshal.FreeCoTaskMem(name); }
                }
                finally { Marshal.ReleaseComObject(result); }
            }
            finally { Marshal.ReleaseComObject(dialog); }
        }

        static string ShowLegacy(IWin32Window owner, string title, string initialFolder)
        {
            using (var d = new FolderBrowserDialog { Description = title, SelectedPath = initialFolder ?? "" })
                return d.ShowDialog(owner) == DialogResult.OK ? d.SelectedPath : null;
        }

        [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")]
        class FileOpenDialogRCW { }

        [ComImport, Guid("42f85136-db7e-439c-85f1-e4075d135fc8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        interface IFileDialog
        {
            [PreserveSig] int Show(IntPtr parent);
            void SetFileTypes(uint count, IntPtr filterSpec);
            void SetFileTypeIndex(uint index);
            void GetFileTypeIndex(out uint index);
            void Advise(IntPtr events, out uint cookie);
            void Unadvise(uint cookie);
            void SetOptions(uint options);
            void GetOptions(out uint options);
            void SetDefaultFolder(IShellItem item);
            void SetFolder(IShellItem item);
            void GetFolder(out IShellItem item);
            void GetCurrentSelection(out IShellItem item);
            void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
            void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string name);
            void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
            void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
            void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string label);
            void GetResult(out IShellItem item);
            void AddPlace(IShellItem item, int place);
            void SetDefaultExtension([MarshalAs(UnmanagedType.LPWStr)] string ext);
            void Close(int hr);
            void SetClientGuid(ref Guid guid);
            void ClearClientData();
            void SetFilter(IntPtr filter);
        }
    }
}
