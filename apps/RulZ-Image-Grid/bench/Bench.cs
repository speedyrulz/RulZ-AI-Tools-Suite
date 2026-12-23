// TEMPORARY measurements for the speed audit; removed before the merge. Compiled once with main's sources and once
// with this branch's, and run in turns on the same machine by bench\run.ps1.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static class Bench
{
    static string tag;
    static void Say(string name, double v, string note = "") => Console.WriteLine(FormattableString.Invariant($"BENCH|{tag}|{name}|{v:0.00}|{note}"));
    static double Ms(int n, Action a, bool warm = true)
    {
        if (warm) a();
        var t = new List<double>();
        for (int i = 0; i < n; i++) { GC.Collect(); GC.WaitForPendingFinalizers(); var w = Stopwatch.StartNew(); a(); t.Add(w.Elapsed.TotalMilliseconds); }
        t.Sort();
        return t[t.Count / 2];
    }
    static object Call(object o, string m, params object[] a) => o.GetType().GetMethod(m, BindingFlags.NonPublic | BindingFlags.Instance).Invoke(o, a);
    static T Get<T>(object o, string f) => (T)o.GetType().GetField(f, BindingFlags.NonPublic | BindingFlags.Instance).GetValue(o);
    static void Settle() => Dispatcher.CurrentDispatcher.Invoke(DispatcherPriority.ContextIdle, new Action(() => { }));
    static void Pump(int ms) { var w = Stopwatch.StartNew(); while (w.ElapsedMilliseconds < ms) { Settle(); Thread.Sleep(2); } }

    static BitmapSource Photo(int W, int H, int seed)
    {
        var px = new byte[W * H * 3]; var rnd = new Random(seed);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                int i = (y * W + x) * 3, v = (int)(128 + 90 * Math.Sin((x + seed * 40) / 97.0) * Math.Cos(y / 71.0));
                px[i] = (byte)(v + rnd.Next(6)); px[i + 1] = (byte)(v / 2 + 60 + rnd.Next(6)); px[i + 2] = (byte)(255 - v + rnd.Next(6) - 6 < 0 ? 0 : 249 - v + rnd.Next(6) < 0 ? 0 : 249 - v + rnd.Next(6));
            }
        var b = BitmapSource.Create(W, H, 96, 96, PixelFormats.Bgr24, null, px, W * 3); b.Freeze(); return b;
    }
    static List<string> Make(string dir, string name, int n, int w, int h, bool png)
    {
        var l = new List<string>();
        for (int i = 0; i < n; i++)
        {
            string p = Path.Combine(dir, name + i + (png ? ".png" : ".jpg"));
            l.Add(p);
            if (File.Exists(p)) continue;
            if (i >= 4) { File.Copy(l[i % 4], p); continue; }
            BitmapEncoder e = png ? new PngBitmapEncoder() : (BitmapEncoder)new JpegBitmapEncoder { QualityLevel = 92 };
            e.Frames.Add(BitmapFrame.Create(Photo(w, h, i + 1)));
            using (var fs = File.Create(p)) e.Save(fs);
        }
        return l;
    }
    static string Hash(BitmapSource b)
    {
        var buf = new byte[b.PixelWidth * 4 * b.PixelHeight]; b.CopyPixels(buf, b.PixelWidth * 4, 0);
        using (var s = SHA256.Create()) return BitConverter.ToString(s.ComputeHash(buf)).Replace("-", "").Substring(0, 16);
    }
    static string FileHash(string p) { using (var s = SHA256.Create()) using (var f = File.OpenRead(p)) return BitConverter.ToString(s.ComputeHash(f)).Replace("-", "").Substring(0, 16); }
    static double Peak() { var p = Process.GetCurrentProcess(); p.Refresh(); return p.PeakWorkingSet64 / 1048576.0; }

    [STAThread]
    static void Main(string[] a)
    {
        tag = a[0]; string dir = a[1]; string what = a[2];
        Directory.CreateDirectory(dir);
        Environment.SetEnvironmentVariable("RULZ_IMAGEGRID_DATA", Path.Combine(dir, "settings"));
        var jpg = Make(dir, "photo", 24, 4000, 3000, false);
        var png = Make(dir, "sample", 36, 1024, 1536, true);
        var small = Make(dir, "small", 300, 640, 480, false);
        if (what == "make") return;
        if (what == "io") Io(dir, jpg, png, small);
        if (what == "export") Export(dir, jpg, png);
        if (what == "ui") Ui(dir, small);
        if (what == "probe") Probe(dir, jpg, png, small);
    }

    static List<ImageItem> Read(List<string> f) => ImageLoader.ReadInfoMany(f, null).Result.ok;

    static void Io(string dir, List<string> jpg, List<string> png, List<string> small)
    {
        Say("add 24 photos 12 MP jpg", Ms(3, () => Read(jpg)));
        Say("add 36 samples 1.5 MP png", Ms(5, () => Read(png)));
        Say("add 300 small jpg", Ms(5, () => Read(small)));
        Say("find 300 loose files", Ms(9, () => ImageLoader.FindImages(small)));
        string plain = Path.Combine(Path.GetPathRoot(dir), "gridplain"); Directory.CreateDirectory(plain);
        var l = small.Select(f => { var q = Path.Combine(plain, Path.GetFileName(f)); if (!File.Exists(q)) File.Copy(f, q); return q; }).ToList();
        Say("find 300 loose files, plain path", Ms(15, () => ImageLoader.FindImages(l)));
        Say("one photo ReadInfo", Ms(7, () => ImageLoader.ReadInfo(jpg[0])), Hash(ImageLoader.ReadInfo(jpg[0]).Thumb));
        Say("one sample ReadInfo", Ms(7, () => ImageLoader.ReadInfo(png[0])), Hash(ImageLoader.ReadInfo(png[0]).Thumb));
    }

    static void Export(string dir, List<string> jpg, List<string> png)
    {
        var P = Read(png); var J = Read(jpg);
        void One(string name, List<ImageItem> it, GridSettings s, double scale, bool j)
        {
            s = s.ForExport(it.Count);
            string o = Path.Combine(dir, "out-" + tag + (j ? ".jpg" : ".png"));
            BitmapSource b = null;
            double render = Ms(3, () => { b = null; b = Renderer.Render(s, it, scale, j, null); });
            Say(name + ": draw", render, b.PixelWidth + "x" + b.PixelHeight + " " + Hash(b));
            Say(name + ": encode and write", Ms(3, () => Renderer.Save(b, o, j, 92, false)));
            b = null;
            Say(name + ": whole export", Ms(3, () => Renderer.Export(s, it, o, scale, j, 92, false, null).Wait()), FileHash(o));
        }
        One("36 samples 100% png", P, new GridSettings { Columns = 6 }, 1, false);
        Say("peak MB after samples", Peak());
        One("24 photos 25% jpg", J, new GridSettings { Columns = 6 }, 0.25, true);
        One("24 photos 50% png", J, new GridSettings { Columns = 6 }, 0.5, false);
        Say("peak MB after photos", Peak());
        var ps = new GridSettings { Columns = 6 }.ForExport(36);
        Say("preview 36 samples", Ms(7, () => Renderer.RunSta(() => Renderer.Render(ps, P, 0.08, false, null, true)).Wait()));
        var many = Enumerable.Range(0, 400).Select(i => P[i % 36]).ToList();
        Say("preview 400", Ms(5, () => Renderer.RunSta(() => Renderer.Render(new GridSettings { Columns = 20 }, many, 0.03, false, null, true)).Wait()));
    }

    static void Ui(string dir, List<string> small)
    {
        SynchronizationContext.SetSynchronizationContext(new DispatcherSynchronizationContext());
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        Theme.Init(app, Palette.Dark);
        var set = Settings.Load();
        var sw = Stopwatch.StartNew();
        var w = new MainWindow(set) { WindowStartupLocation = WindowStartupLocation.Manual, Left = 0, Top = 0 };
        Say("window: constructor (first)", sw.Elapsed.TotalMilliseconds);
        w.Show(); Settle();
        Say("window: shown (first)", sw.Elapsed.TotalMilliseconds);
        var th = ImageLoader.ReadInfo(small[0]);
        var many = Enumerable.Range(0, 1000).Select(i => new ImageItem { Path = th.Path, Name = "picture number " + i, PixelW = th.PixelW, PixelH = th.PixelH, Thumb = ImageLoader.Load(small[i % 300], 1, 512) }).ToList();
        var items = Get<List<ImageItem>>(w, "items"); var S = Get<GridSettings>(w, "S");
        items.AddRange(many);
        foreach (int cols in new[] { 25, 1 })
        {
            S.Columns = cols;
            Call(w, "Rebuild"); Settle();
            string n = $"1000 tiles, {cols} col: ";
            Say(n + "rebuild", Ms(7, () => Call(w, "Rebuild")));
            Say(n + "rebuild, layout and draw", Ms(7, () => { Call(w, "Rebuild"); w.UpdateLayout(); Settle(); }));
            Say(n + "UpdateInfo", Ms(9, () => Call(w, "UpdateInfo")));
            Say(n + "Compute", Ms(9, () => GridLayout.Compute(S, items)));
            int k = 0;
            Say(n + "type a row label", Ms(7, () => { w.rowLabelsBox.Text = "row " + (k++ % 10); w.UpdateLayout(); Settle(); }));
            Say(n + "select a tile", Ms(9, () => { Call(w, "Select", k++ % 1000); w.UpdateLayout(); Settle(); }));
        }
        S.Columns = 25; Call(w, "Rebuild"); w.FitNow(); Pump(1500);
        // a drag: the ghost follows the mouse (Canvas_MouseMove needs a real mouse, so its ghost lines are repeated in Drag)
        typeof(MainWindow).GetField("dragIndex", BindingFlags.NonPublic | BindingFlags.Instance).SetValue(w, 3);
        Call(w, "BeginDrag");
        var ghost = Get<Image>(w, "ghost"); var move = ghost.RenderTransform as TranslateTransform; int step = 0;
        bool own = move != null && !move.IsFrozen;
        w.UpdateLayout();
        Say("100 drag moves, 1000 tiles: layout", Ms(9, () => { for (int i = 0; i < 100; i++) { double x = step++ % 500; if (own) { move.X = x; move.Y = x; } else { Canvas.SetLeft(ghost, x); Canvas.SetTop(ghost, x); } w.UpdateLayout(); } }));
        Call(w, "EndDrag");
        var p = Process.GetCurrentProcess();
        double z = Get<double>(w, "zoom");
        for (int round = 0; round < 3; round++)
        {
            p.Refresh(); var c0 = p.TotalProcessorTime; sw.Restart();
            for (int i = 0; i < 30; i++) { Call(w, "SetZoom", z * (1 + (i % 10) * 0.05), true); w.UpdateLayout(); Pump(16); }
            double busy = sw.Elapsed.TotalMilliseconds; Pump(3000);
            p.Refresh(); Say("30 zoom steps, 1000 tiles: CPU", (p.TotalProcessorTime - c0).TotalMilliseconds, FormattableString.Invariant($"loop {busy:0} ms"));
        }
        w.Close();
    }

    static void Probe(string dir, List<string> jpg, List<string> png, List<string> small)
    {
        BitmapSource As(BitmapSource s, PixelFormat f) { if (s.Format == f) return s; var c = new CachedBitmap(new FormatConvertedBitmap(s, f, null, 0), BitmapCreateOptions.None, BitmapCacheOption.OnLoad); c.Freeze(); return c; }
        var rtb = new RenderTargetBitmap(6284, 9590, 96, 96, PixelFormats.Pbgra32);
        foreach (var (n, file, w) in new[] { ("png", png[0], 0), ("jpg", jpg[0], 1200) })
        {
            var src = ImageLoader.Load(file, 1, w);
            Say(n + " loads as " + src.Format + " type " + src.GetType().Name, 0);
            foreach (var f in new[] { src.Format, PixelFormats.Bgr32, PixelFormats.Pbgra32 })
            {
                Say($"{n}: convert to {f}", Ms(7, () => As(ImageLoader.Load(file, 1, w), f)) - Ms(7, () => ImageLoader.Load(file, 1, w)));
                foreach (var m in new[] { BitmapScalingMode.HighQuality, BitmapScalingMode.LowQuality, BitmapScalingMode.NearestNeighbor })
                {
                    var t = new List<double>();
                    for (int i = 0; i < 9; i++)
                    {
                        var s = As(ImageLoader.Load(file, 1, w), f); // a fresh one each time, as in a save
                        var v = new DrawingVisual(); RenderOptions.SetBitmapScalingMode(v, m);
                        using (var dc = v.RenderOpen()) dc.DrawImage(s, new Rect(20, 60 + i, s.PixelWidth, s.PixelHeight));
                        GC.Collect(); GC.WaitForPendingFinalizers();
                        var sw = Stopwatch.StartNew(); rtb.Render(v); t.Add(sw.Elapsed.TotalMilliseconds);
                    }
                    t.Sort(); Say($"{n}: draw 1:1 from {f}, {m}", t[4]);
                }
            }
        }
        var P = Read(png); var g = new GridSettings { Columns = 6 }.ForExport(36); BitmapSource b = null;
        var seam = typeof(Renderer).GetField("CopyAtFullSize", BindingFlags.NonPublic | BindingFlags.Static);
        foreach (bool on in new[] { false, true, false, true }) { seam.SetValue(null, on); Say("36 samples 100% draw, copy " + on, Ms(5, () => { b = null; b = Renderer.Render(g, P, 1, false, null); })); }
        // where finding files spends its time
        Say("300 File.Exists", Ms(9, () => { foreach (var f in small) File.Exists(f); }));
        Say("300 Directory.Exists", Ms(9, () => { foreach (var f in small) Directory.Exists(f); }));
        Say("300 GetFullPath", Ms(9, () => { foreach (var f in small) Path.GetFullPath(f); }));
        string plain = Path.Combine(Path.GetPathRoot(dir), "gridplain"); Directory.CreateDirectory(plain);
        var l = small.Select(f => { var q = Path.Combine(plain, Path.GetFileName(f)); File.Copy(f, q, true); return q; }).ToList();
        Say("300 GetFullPath, no short names in the path", Ms(9, () => { foreach (var f in l) Path.GetFullPath(f); }));
        Say("find 300, no short names in the path", Ms(9, () => ImageLoader.FindImages(l)));
        Say("find folder of 300", Ms(9, () => ImageLoader.FindImages(new[] { plain })));
    }
}
