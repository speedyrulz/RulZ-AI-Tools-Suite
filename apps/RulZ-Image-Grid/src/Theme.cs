using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace RulZImageGrid
{
    // The app's colors, shared with the other RulZ apps. Dark (black and red, matching the RulZ logo) is the
    // default; Light is white with the same red. Theme.Apply swaps these in as brush resources that
    // Theme.xaml and the code reference by name, so switching updates every open window at once.
    public sealed class Palette
    {
        public bool IsLight;
        public Color Back, Panel, Control, Hover, Border, BorderStrong, Text, Dim;
        public Color Accent, AccentText, AccentFill, AccentFillHover, AccentPressed, OnAccent, Workspace, WarnText, DangerText;
        // Only the new look uses these (NewUi/NewPalettes.cs); the old palettes leave them empty.
        public Color Rail, Body, Faint, AccentSoft, AccentDisabledBg, AccentDisabledFg, Ok, DangerBg, DangerBorder, DangerHover;
        public string LogoResource, MarkResource;

        public static readonly Palette Dark = new Palette
        {
            // Values follow the launcher (bg, panel, panel-2, hover, border, border-strong, text, muted).
            Back = Color.FromRgb(5, 5, 5),
            Panel = Color.FromRgb(12, 12, 14),
            Control = Color.FromRgb(20, 20, 23),         // panel-2: raised controls
            Hover = Color.FromRgb(28, 28, 33),
            Border = Color.FromRgb(35, 35, 40),          // hairlines
            BorderStrong = Color.FromRgb(52, 52, 59),    // control outlines, hovered borders
            Text = Color.FromRgb(242, 242, 243),
            Dim = Color.FromRgb(163, 163, 171),
            Accent = Color.FromRgb(237, 0, 13),          // the logo red
            AccentText = Color.FromRgb(255, 107, 114),   // red that stays readable on black
            AccentFill = Color.FromRgb(237, 0, 13),      // primary buttons
            AccentFillHover = Color.FromRgb(255, 38, 51),
            AccentPressed = Color.FromRgb(200, 0, 11),
            OnAccent = Color.FromRgb(255, 255, 255),
            Workspace = Color.FromRgb(5, 5, 5),          // behind the grid
            WarnText = Color.FromRgb(252, 214, 121),
            DangerText = Color.FromRgb(255, 138, 142),
            LogoResource = "RulZ.ImageGrid.logo.png",
        };

        public static readonly Palette Light = new Palette
        {
            IsLight = true,
            Back = Color.FromRgb(255, 255, 255),
            Panel = Color.FromRgb(245, 245, 247),
            Control = Color.FromRgb(235, 235, 239),
            Hover = Color.FromRgb(226, 226, 231),
            Border = Color.FromRgb(217, 217, 222),
            BorderStrong = Color.FromRgb(196, 196, 203),
            Text = Color.FromRgb(17, 17, 20),
            Dim = Color.FromRgb(95, 96, 104),
            Accent = Color.FromRgb(237, 0, 13),
            AccentText = Color.FromRgb(200, 0, 11),      // a little darker so small text reads well on white
            AccentFill = Color.FromRgb(237, 0, 13),
            AccentFillHover = Color.FromRgb(200, 0, 11),
            AccentPressed = Color.FromRgb(168, 0, 10),
            OnAccent = Color.FromRgb(255, 255, 255),
            Workspace = Color.FromRgb(226, 226, 231),
            WarnText = Color.FromRgb(138, 83, 0),
            DangerText = Color.FromRgb(180, 0, 10),
            LogoResource = "RulZ.ImageGrid.logo-light.png",
        };
    }

    public static class Theme
    {
        /// <summary>The UI face: Segoe UI Variable Text on Windows 11, Segoe UI elsewhere (WPF takes a fallback list).</summary>
        public const string UiFont = "Segoe UI Variable Text, Segoe UI";

        public static Palette Current = Palette.Dark;
        public static bool IsLight => Current.IsLight;
        public static event Action Changed;

        /// <summary>True while the new look (the design guide's comfortable look, src/NewUi) is in use.</summary>
        public static bool NewLook { get; private set; }

        /// <summary>
        /// The new look's page size, 0.75 to 1.10 (the design guide's slider, 90% until the user picks another). It
        /// scales each window's content on top of Windows' own scaling; the old look is always drawn at 100%.
        /// </summary>
        public static double Page = 0.9;

        static ResourceDictionary brushes, styles;

        /// <summary>Loads the control styles of the look in use (Theme.xaml or NewUi/NewTheme.xaml) and the starting palette.</summary>
        public static void Init(Application app, Palette palette, bool newLook = false)
        {
            NewLook = newLook;
            LoadStyles();
            Apply(palette);
        }

        /// <summary>The dark or light palette of the look in use.</summary>
        public static Palette PaletteFor(bool light) =>
            NewLook ? (light ? NewPalettes.Light : NewPalettes.Dark) : (light ? Palette.Light : Palette.Dark);

        /// <summary>Switches between the old and the new look, keeping dark or light. Open windows restyle at once.</summary>
        public static void SetLook(bool newLook)
        {
            if (newLook == NewLook) return;
            bool light = IsLight;
            NewLook = newLook;
            LoadStyles();
            Apply(PaletteFor(light));
        }

        static void LoadStyles()
        {
            string name = NewLook ? "RulZ.ImageGrid.NewTheme.xaml" : "RulZ.ImageGrid.Theme.xaml";
            ResourceDictionary d;
            using (var s = typeof(Theme).Assembly.GetManifestResourceStream(name))
                d = (ResourceDictionary)XamlReader.Load(s);
            Swap(ref styles, d, 0);
        }

        public static void Apply(Palette p)
        {
            Current = p;
            var d = new ResourceDictionary();
            void Add(string key, Color c) => d[key] = Ui.Frozen(c);
            Add("Back", p.Back);
            Add("Panel", p.Panel);
            Add("Control", p.Control);
            Add("Hover", p.Hover);
            Add("Border", p.Border);
            Add("BorderStrong", p.BorderStrong);
            Add("Text", p.Text);
            Add("Dim", p.Dim);
            Add("Accent", p.Accent);
            Add("AccentText", p.AccentText);
            Add("AccentFill", p.AccentFill);
            Add("AccentFillHover", p.AccentFillHover);
            Add("AccentPressed", p.AccentPressed);
            Add("OnAccent", p.OnAccent);
            Add("Workspace", p.Workspace);
            Add("WarnText", p.WarnText);
            Add("DangerText", p.DangerText);
            Add("Rail", p.Rail);
            Add("Body", p.Body);
            Add("Faint", p.Faint);
            Add("AccentSoft", p.AccentSoft);
            Add("AccentDisabledBg", p.AccentDisabledBg);
            Add("AccentDisabledFg", p.AccentDisabledFg);
            Add("Ok", p.Ok);
            Add("DangerBg", p.DangerBg);
            Add("DangerBorder", p.DangerBorder);
            Add("DangerHover", p.DangerHover);

            Swap(ref brushes, d, Application.Current.Resources.MergedDictionaries.Count);

            foreach (Window w in Application.Current.Windows) UseDarkTitleBar(w, !p.IsLight);
            Changed?.Invoke();
        }

        // In place: WPF restyles every open window for each change of this list, so removing and adding would do it twice.
        static void Swap(ref ResourceDictionary current, ResourceDictionary next, int firstTime)
        {
            var merged = Application.Current.Resources.MergedDictionaries;
            int at = current == null ? -1 : merged.IndexOf(current);
            if (at >= 0) merged[at] = next;
            else merged.Insert(firstTime, next);
            current = next;
        }

        /// <summary>Themes a window: background, text color and a matching title bar.</summary>
        public static void Attach(Window w)
        {
            w.SetResourceReference(Window.BackgroundProperty, "Back");
            w.SetResourceReference(Window.ForegroundProperty, "Text");
            w.FontFamily = new FontFamily(UiFont);
            w.FontSize = NewLook ? 16 : 14;
            w.SourceInitialized += (s, e) => UseDarkTitleBar(w, !IsLight);
            w.Loaded += (s, e) => ScaleContent(w);
        }

        /// <summary>
        /// Makes a window that hasn't opened yet no bigger than its screen has room for beside the taskbar: Windows moves
        /// a window that is too tall but never shrinks it, so its bottom buttons would be out of reach.
        /// </summary>
        /// <param name="owner">The window it opens over, whose screen is used; null for the screen the mouse is on, where WPF centres a window.</param>
        public static void LimitToScreen(Window w, Window owner)
        {
            var room = RoomFor(owner);
            w.Width = Math.Max(w.MinWidth, Math.Min(w.Width, room.Width));
            w.Height = Math.Max(w.MinHeight, Math.Min(w.Height, room.Height));
        }

        /// <summary>The space for windows on the owner's screen, or on the mouse's without an owner.</summary>
        public static Size RoomFor(Window owner)
        {
            var room = SystemParameters.WorkArea.Size; // the primary screen's, if Windows can't say
            var hwnd = owner == null ? IntPtr.Zero : new WindowInteropHelper(owner).Handle;
            IntPtr monitor = hwnd != IntPtr.Zero ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
                : GetCursorPos(out var mouse) ? MonitorFromPoint(mouse, MONITOR_DEFAULTTONEAREST) : IntPtr.Zero;
            var info = new MonitorInfo { Size = Marshal.SizeOf(typeof(MonitorInfo)) };
            try
            {
                if (monitor != IntPtr.Zero && GetMonitorInfo(monitor, ref info) && GetDpiForMonitor(monitor, 0, out uint dpiX, out uint dpiY) == 0)
                    room = new Size((info.WorkRight - info.WorkLeft) * 96.0 / dpiX, (info.WorkBottom - info.WorkTop) * 96.0 / dpiY);
            }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
            return room;
        }

        /// <summary>Draws the window's content at the page size in the new look, and at 100% in the old one.</summary>
        public static void ScaleContent(Window w)
        {
            if (!(w.Content is FrameworkElement content)) return;
            content.LayoutTransform = NewLook && Math.Abs(Page - 1) > 0.001 ? new ScaleTransform(Page, Page) : Transform.Identity;
        }

        /// <summary>The R mark alone, for the top of the new look's rail.</summary>
        public static BitmapSource LoadMark(Palette p) =>
            LoadResourceImage(p.MarkResource ?? (p.IsLight ? "RulZ.ImageGrid.mark-light.png" : "RulZ.ImageGrid.mark.png"));

        // The wordmark, embedded in the .exe by build.ps1: white lettering for dark, the original black for light.
        public static BitmapSource LoadLogo(Palette p) => LoadResourceImage(p.LogoResource);

        public static BitmapSource AppIcon() => LoadResourceImage("RulZ.ImageGrid.app.ico");

        static BitmapSource LoadResourceImage(string name)
        {
            using (var s = typeof(Theme).Assembly.GetManifestResourceStream(name))
            {
                if (s == null) return null;
                if (name.EndsWith(".ico"))
                    return BitmapFrame.Create(s, BitmapCreateOptions.None, BitmapCacheOption.OnLoad);
                var bi = new BitmapImage();
                bi.BeginInit();
                bi.CacheOption = BitmapCacheOption.OnLoad;
                bi.StreamSource = s;
                bi.EndInit();
                bi.Freeze();
                return bi;
            }
        }

        const int DWMWA_USE_IMMERSIVE_DARK_MODE = 20;
        const uint SWP_NOSIZE = 0x1, SWP_NOMOVE = 0x2, SWP_NOZORDER = 0x4, SWP_NOACTIVATE = 0x10, SWP_FRAMECHANGED = 0x20;

        [DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

        [DllImport("user32.dll")]
        static extern bool SetWindowPos(IntPtr hWnd, IntPtr after, int x, int y, int cx, int cy, uint flags);

        const uint MONITOR_DEFAULTTONEAREST = 2;

        [StructLayout(LayoutKind.Sequential)]
        struct MonitorInfo
        {
            public int Size, Left, Top, Right, Bottom, WorkLeft, WorkTop, WorkRight, WorkBottom;
            public uint Flags;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct MousePoint { public int X, Y; }

        [DllImport("user32.dll")]
        static extern bool GetCursorPos(out MousePoint p);

        [DllImport("user32.dll")]
        static extern IntPtr MonitorFromPoint(MousePoint p, uint flags);

        [DllImport("shcore.dll")]
        static extern int GetDpiForMonitor(IntPtr monitor, int type, out uint dpiX, out uint dpiY);

        [DllImport("user32.dll")]
        static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint flags);

        [DllImport("user32.dll", EntryPoint = "GetMonitorInfoW")]
        static extern bool GetMonitorInfo(IntPtr monitor, ref MonitorInfo info);

        // A dark or light title bar (Windows 10 20H1+ and 11). Redraws the frame so it also applies to an open window.
        static void UseDarkTitleBar(Window w, bool dark)
        {
            var hwnd = new WindowInteropHelper(w).Handle;
            if (hwnd == IntPtr.Zero) return;
            int on = dark ? 1 : 0;
            try
            {
                DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ref on, sizeof(int));
                SetWindowPos(hwnd, IntPtr.Zero, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
            }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
        }
    }

    // Simple key=value settings stored in %APPDATA%\RulZ Image Grid.
    // If the RULZ_IMAGEGRID_DATA environment variable names a folder, <that folder>\RulZ Image Grid is used
    // instead (for testing or a portable copy), and the normal settings are left alone.
    public sealed class Settings
    {
        public static readonly string Folder = Path.Combine(DataRoot(), "RulZ Image Grid");

        static string DataRoot()
        {
            string custom = Environment.GetEnvironmentVariable("RULZ_IMAGEGRID_DATA");
            if (!string.IsNullOrWhiteSpace(custom))
            {
                try { return Path.GetFullPath(Environment.ExpandEnvironmentVariables(custom.Trim().Trim('"'))); }
                catch (ArgumentException) { }
                catch (NotSupportedException) { }
            }
            return Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        }

        static string FilePath => Path.Combine(Folder, "settings.ini");

        readonly Dictionary<string, string> values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        readonly HashSet<string> changed = new HashSet<string>(StringComparer.OrdinalIgnoreCase); // set or removed since the last save

        public static Settings Load()
        {
            var s = new Settings();
            ReadInto(s.values, FilePath);
            return s;
        }

        static void ReadInto(Dictionary<string, string> into, string file)
        {
            foreach (var line in ReadLines(file))
            {
                int eq = line.IndexOf('=');
                if (eq > 0) into[line.Substring(0, eq).Trim()] = line.Substring(eq + 1);
            }
        }

        /// <summary>
        /// What to write: the file as it is now with this window's changes put in, so what another window of the app saved
        /// meanwhile stays. This window's own values are left as they were: with the other window's in their place, its
        /// options would all seem changed at its next save, and overwrite them after all.
        /// </summary>
        Dictionary<string, string> Merged(string file)
        {
            var all = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            ReadInto(all, file);
            if (all.Count == 0) return values; // no file, or none that can be read
            foreach (var key in changed)
                if (values.TryGetValue(key, out var v)) all[key] = v;
                else all.Remove(key);
            return all;
        }

        // A backup or sync program can hold the file for a moment. Taking that for a first run would ask for the look
        // again and then save over the other settings, so it is tried for up to half a second.
        static string[] ReadLines(string file)
        {
            for (int tries = 1; ; tries++)
            {
                try { return File.Exists(file) ? File.ReadAllLines(file) : new string[0]; }
                catch (IOException) when (tries < 6) { System.Threading.Thread.Sleep(100); }
                catch (IOException) { return new string[0]; }
                catch (UnauthorizedAccessException) { return new string[0]; }
            }
        }

        public void Save()
        {
            try
            {
                Directory.CreateDirectory(Folder);
                SaveTo(FilePath);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        /// <summary>
        /// Writes the settings to a temporary file next to <paramref name="file"/> and swaps it in, so a crash while
        /// writing never leaves the real file empty or cut short.
        /// </summary>
        internal void SaveTo(string file)
        {
            string tmp = file + "." + Path.GetRandomFileName() + ".tmp";
            try
            {
                var lines = Merged(file).Select(kv => kv.Key + "=" + kv.Value).ToList();
                File.WriteAllLines(tmp, lines, new UTF8Encoding(false));
                if (!File.Exists(file)) File.Move(tmp, file);
                else
                {
                    try { File.Replace(tmp, file, null, true); }
                    // Some network drives can't replace files: write it in place there, as before, rather than never
                    // saving the setting again.
                    catch (IOException) when (File.Exists(tmp)) { File.WriteAllLines(file, lines, new UTF8Encoding(false)); }
                }
                changed.Clear();
            }
            finally
            {
                // Gone already after a successful swap; left over only if something failed.
                try { if (File.Exists(tmp)) File.Delete(tmp); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }

        public bool Has(string key) => values.ContainsKey(key);

        public string Get(string key, string fallback) => values.TryGetValue(key, out var v) ? v : fallback;

        public void Set(string key, object value)
        {
            values[key] = Convert.ToString(value, CultureInfo.InvariantCulture);
            changed.Add(key);
        }

        public void Remove(string key)
        {
            values.Remove(key);
            changed.Add(key);
        }
    }
}
