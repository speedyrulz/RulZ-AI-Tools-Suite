// TEMPORARY measurements for the optimization audit; removed before the merge.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static class Bench
{
    static void Say(string s) => Console.WriteLine("BENCH " + s);
    static double Ms(int n, Action a)
    {
        a();
        var t = new List<double>();
        for (int i = 0; i < n; i++) { var w = Stopwatch.StartNew(); a(); t.Add(w.Elapsed.TotalMilliseconds); }
        t.Sort();
        return t[t.Count / 2];
    }
    static long Priv()
    {
        for (int i = 0; i < 3; i++) { GC.Collect(); GC.WaitForPendingFinalizers(); }
        var p = Process.GetCurrentProcess(); p.Refresh(); return p.PrivateMemorySize64;
    }
    static object Call(object o, string m, params object[] a) => o.GetType().GetMethod(m, BindingFlags.NonPublic | BindingFlags.Instance).Invoke(o, a);
    static T Get<T>(object o, string f) => (T)o.GetType().GetField(f, BindingFlags.NonPublic | BindingFlags.Instance).GetValue(o);
    static void Settle() => Dispatcher.CurrentDispatcher.Invoke(DispatcherPriority.ContextIdle, new Action(() => { }));

    public static void Run(string dir, List<string> files)
    {
        // photo-like source, rotated and not
        int W = 3000, H = 2000; var px = new byte[W * H * 3]; var rnd = new Random(1);
        for (int i = 0; i < px.Length; i++) px[i] = (byte)((i / 3 % W) / 12 + rnd.Next(8));
        string big = Path.Combine(dir, "big.jpg");
        var enc = new JpegBitmapEncoder(); enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(W, H, 96, 96, PixelFormats.Bgr24, null, px, W * 3)));
        using (var fs = File.Create(big)) enc.Save(fs);

        foreach (int o in new[] { 1, 6, 5 })
        {
            long a = Priv(); var keep = new List<BitmapSource>();
            for (int i = 0; i < 30; i++) keep.Add(ImageLoader.Load(big, o, o == 1 ? 512 : 341));
            long b = Priv();
            Say($"30 thumbs orientation {o}: {(b - a) / 30 / 1024} KB each, type {keep[0].GetType().Name} {keep[0].PixelWidth}x{keep[0].PixelHeight} {keep[0].Format}");
            var buf = new byte[512 * 512 * 4];
            Say($"  CopyPixels orientation {o}: {Ms(20, () => keep[0].CopyPixels(buf, keep[0].PixelWidth * 4, 0)):0.00} ms");
            GC.KeepAlive(keep);
        }
        Say($"ReadInfo big jpg {Ms(9, () => ImageLoader.ReadInfo(big)):0.0} ms; Load(512) alone {Ms(9, () => ImageLoader.Load(big, 1, 512)):0.0} ms");

        // cost of a tile render against the output size
        var it = ImageLoader.ReadInfo(files[0]);
        foreach (int side in new[] { 1000, 4000, 8000 })
        {
            var rtb = new RenderTargetBitmap(side, side, 96, 96, PixelFormats.Pbgra32);
            var v = new DrawingVisual(); using (var dc = v.RenderOpen()) dc.DrawImage(it.Thumb, new Rect(10, 10, 100, 70));
            var none = new DrawingVisual(); using (var dc = none.RenderOpen()) dc.PushTransform(new ScaleTransform(1, 1));
            Say($"RTB {side}: one small tile {Ms(9, () => rtb.Render(v)):0.0} ms, empty visual {Ms(9, () => rtb.Render(none)):0.0} ms");
        }

        var many = Enumerable.Range(0, 400).Select(i => new ImageItem { Path = it.Path, Name = "picture number " + i, PixelW = it.PixelW, PixelH = it.PixelH, Thumb = it.Thumb }).ToList();
        var gs = new GridSettings { Columns = 1 };
        var sizes = many.Select(i => new Size(i.PixelW, i.PixelH)).ToList();
        Say($"Compute 400 rows, no labels: {Ms(15, () => GridLayout.Compute(gs, sizes)):0.00} ms");
        gs.Columns = 10;
        Say($"Render preview 400 tiles: {Ms(3, () => Renderer.Render(gs, many, 0.1, false, null, true)):0} ms");

        // exported pixels, to compare before and after
        var ls = new GridSettings { Columns = 3, ColLabels = new List<string> { "Left", "A column label far too long to fit over its tile, so it is cut", "R" }, RowLabels = new List<string> { "one", "", "row three" } };
        var pic = Renderer.Render(ls.ForExport(7), files.Select(ImageLoader.ReadInfo).ToList(), 0.6, false, null);
        var all = new byte[pic.PixelWidth * 4 * pic.PixelHeight]; pic.CopyPixels(all, pic.PixelWidth * 4, 0);
        using (var sha = System.Security.Cryptography.SHA256.Create()) Say($"export {pic.PixelWidth}x{pic.PixelHeight} sha {BitConverter.ToString(sha.ComputeHash(all)).Replace("-", "").Substring(0, 24)}");

        // is a saved picture's memory given back while the app sits idle?
        long m0 = Priv();
        Renderer.RunSta(() =>
        {
            using (var p = Renderer.Prepare(Path.Combine(dir, "mem.png")))
                p.Complete(Renderer.Render(new GridSettings { Columns = 3 }, many.Take(9).ToList(), 5, false, null), false, 90, false);
            return true;
        }).Wait();
        long Now() { var p = Process.GetCurrentProcess(); p.Refresh(); return p.PrivateMemorySize64; }
        long m1 = Now(); System.Threading.Thread.Sleep(5000); long m2 = Now();
        var gc = Stopwatch.StartNew(); GC.Collect(); GC.WaitForPendingFinalizers(); gc.Stop();
        Say($"save memory over start: just after {(m1 - m0) >> 20} MB, idle 5 s {(m2 - m0) >> 20} MB, after one collection {(Now() - m0) >> 20} MB ({gc.ElapsedMilliseconds} ms)");

        foreach (bool look in new[] { false, true })
        {
            var w = new MainWindow(new Settings()) { WindowStartupLocation = WindowStartupLocation.Manual, Left = -30000, Top = 0, ShowActivated = false, ShowInTaskbar = false };
            w.Show();
            if (look) w.SwitchLook(true);
            Settle();
            Get<List<ImageItem>>(w, "items").AddRange(many);
            foreach (int cols in new[] { 10, 1 })
            {
                Get<GridSettings>(w, "S").Columns = cols;
                Call(w, "Rebuild"); Settle();
                Say($"look {look} cols {cols}: Rebuild 400 {Ms(11, () => Call(w, "Rebuild")):0.0} ms; with layout+render {Ms(11, () => { Call(w, "Rebuild"); w.UpdateLayout(); Settle(); }):0.0} ms; UpdateInfo {Ms(11, () => Call(w, "UpdateInfo")):0.00} ms");
            }
            int lab = 0; var box = Get<TextBox>(w, "colLabelsBox"); Get<GridSettings>(w, "S").Columns = 10; Call(w, "Rebuild"); Settle();
            Say($"look {look}: column label key {Ms(11, () => { box.Text = "L" + lab++; Settle(); w.UpdateLayout(); Settle(); }):0.0} ms");
            Say($"look {look}: Theme.Apply {Ms(11, () => Theme.Apply(Theme.Current)):0.0} ms; with layout {Ms(11, () => { Theme.Apply(Theme.Current); Settle(); }):0.0} ms");
            if (look) w.SwitchLook(false);
            bool on = false;
            Say($"look switch {Ms(7, () => { on = !on; w.SwitchLook(on); Settle(); }):0.0} ms");
            if (Theme.NewLook) w.SwitchLook(false);
            w.Close();
        }
        var load = typeof(Theme).GetMethod("LoadStyles", BindingFlags.NonPublic | BindingFlags.Static);
        Say($"LoadStyles old {Ms(9, () => load.Invoke(null, null)):0.0} ms; LoadLogo {Ms(9, () => Theme.LoadLogo(Palette.Dark)):0.00} ms; logo {Theme.LoadLogo(Palette.Dark).PixelWidth}x{Theme.LoadLogo(Palette.Dark).PixelHeight}");
    }
}
