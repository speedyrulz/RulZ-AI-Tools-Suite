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

    // How the parts behave, to decide what is worth changing.
    static void Probe(string dir, List<string> jpg, List<string> png, List<string> small)
    {
        Say("processors", Environment.ProcessorCount, "render tier " + (RenderCapability.Tier >> 16));
        BitmapSource Dec(Stream s, int w) { var bi = new BitmapImage(); bi.BeginInit(); bi.CacheOption = BitmapCacheOption.OnLoad; bi.StreamSource = s; if (w > 0) bi.DecodePixelWidth = w; bi.EndInit(); bi.Freeze(); return bi; }
        foreach (var (n, f) in new[] { ("photo", jpg[0]), ("sample", png[0]), ("small", small[0]) })
        {
            Say(n + " decode 341, FileStream 4K", Ms(9, () => { using (var fs = File.OpenRead(f)) Dec(fs, 341); }));
            Say(n + " decode 341, FileStream 256K", Ms(9, () => { using (var fs = new FileStream(f, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 18, FileOptions.SequentialScan)) Dec(fs, 341); }));
            Say(n + " decode 341, bytes", Ms(9, () => { using (var ms = new MemoryStream(File.ReadAllBytes(f))) Dec(ms, 341); }));
            Say(n + " decode full", Ms(5, () => { using (var fs = File.OpenRead(f)) Dec(fs, 0); }));
            Say(n + " header only", Ms(9, () => { using (var fs = File.OpenRead(f)) { var d = BitmapDecoder.Create(fs, BitmapCreateOptions.DelayCreation, BitmapCacheOption.None); var x = d.Frames[0].PixelWidth; var m = d.Frames[0].Metadata; } }));
        }
        var tile = ImageLoader.Load(png[0], 1, 0);
        foreach (int side in new[] { 1000, 4000, 8000 })
        {
            var rtb = new RenderTargetBitmap(side, side, 96, 96, PixelFormats.Pbgra32);
            DrawingVisual V(double w, double h, bool hq) { var v = new DrawingVisual(); if (hq) RenderOptions.SetBitmapScalingMode(v, BitmapScalingMode.HighQuality); using (var dc = v.RenderOpen()) dc.DrawImage(tile, new Rect(0, 0, w, h)); return v; }
            var s1 = V(100, 150, true); var full = V(1024, 1536, true); var up = V(1000, 1500, true);
            Say($"RTB {side}: tiny tile", Ms(9, () => rtb.Render(s1)));
            Say($"RTB {side}: 1024x1536 tile at 1:1", Ms(9, () => rtb.Render(full)));
            Say($"RTB {side}: 1024x1536 tile slightly scaled", Ms(9, () => rtb.Render(up)));
        }
        foreach (int th in new[] { 1, 2, 3, 4 })
            foreach (var (n, set) in new[] { ("photos to 1000", jpg), ("samples full", png) })
                Say($"decode {set.Count} {n}, {th} thread(s)", Ms(3, () =>
                {
                    int next = -1;
                    System.Threading.Tasks.Task.WaitAll(Enumerable.Range(0, th).Select(_ => (System.Threading.Tasks.Task)Renderer.RunSta(() => { int i; while ((i = Interlocked.Increment(ref next)) < set.Count) ImageLoader.Load(set[i], 1, set == jpg ? 1000 : 0); return true; })).ToArray());
                }));
        var big = new RenderTargetBitmap(6000, 6000, 96, 96, PixelFormats.Pbgra32);
        for (int i = 0; i < 20; i++) { var v = new DrawingVisual(); using (var dc = v.RenderOpen()) dc.DrawImage(tile, new Rect(i % 5 * 1100, i / 5 * 1500, 1024, 1500)); big.Render(v); }
        big.Freeze();
        void Enc(string n, Func<BitmapEncoder> mk, Func<BitmapSource> src, Func<Stream> to) =>
            Say("36 MP " + n, Ms(3, () => { var e = mk(); e.Frames.Add(BitmapFrame.Create(src())); using (var s = to()) e.Save(s); }));
        string o = Path.Combine(dir, "probe.bin");
        BitmapSource Conv(PixelFormat f) => new FormatConvertedBitmap(big, f, null, 0);
        Enc("png Bgr24 to file", () => new PngBitmapEncoder(), () => Conv(PixelFormats.Bgr24), () => File.Create(o));
        Enc("png Bgr24 to file 1M buffer", () => new PngBitmapEncoder(), () => Conv(PixelFormats.Bgr24), () => new FileStream(o, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20));
        Enc("png Bgr24 to null", () => new PngBitmapEncoder(), () => Conv(PixelFormats.Bgr24), () => Stream.Null is Stream ? new MemoryStream(200 << 20) : null);
        Enc("jpg Bgr24 to file", () => new JpegBitmapEncoder { QualityLevel = 92 }, () => Conv(PixelFormats.Bgr24), () => File.Create(o));
        Enc("jpg Bgr24 to file 1M buffer", () => new JpegBitmapEncoder { QualityLevel = 92 }, () => Conv(PixelFormats.Bgr24), () => new FileStream(o, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20));
        Say("36 MP Bgr24 convert only", Ms(3, () => { var c = Conv(PixelFormats.Bgr24); var buf = new byte[18000 * 100]; for (int y = 0; y < 6000; y += 100) c.CopyPixels(new Int32Rect(0, y, 6000, 100), buf, 18000, 0); }));
        // start-up parts
        var app = new Application();
        var asm = typeof(Theme).Assembly;
        foreach (var x in new[] { "RulZ.ImageGrid.Theme.xaml", "RulZ.ImageGrid.NewTheme.xaml" })
        {
            var w1 = Stopwatch.StartNew(); using (var s = asm.GetManifestResourceStream(x)) System.Windows.Markup.XamlReader.Load(s);
            Say(x + " first load", w1.Elapsed.TotalMilliseconds);
            Say(x + " later loads", Ms(5, () => { using (var s = asm.GetManifestResourceStream(x)) System.Windows.Markup.XamlReader.Load(s); }));
        }
        Say("LoadLogo", Ms(9, () => Theme.LoadLogo(Palette.Dark)));
        Say("AppIcon", Ms(9, () => Theme.AppIcon()));
    }
}
