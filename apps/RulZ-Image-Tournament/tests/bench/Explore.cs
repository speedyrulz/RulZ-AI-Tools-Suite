using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using RulZ.ImageTournament;
using Wic = System.Windows.Media.Imaging;

static class Explore
{
    const BindingFlags Any = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;

    static double Ms(Action a, int n)
    {
        var t = new List<double>();
        for (int i = 0; i < n; i++) { GC.Collect(); GC.WaitForPendingFinalizers(); var c = Stopwatch.StartNew(); a(); t.Add(c.Elapsed.TotalMilliseconds); }
        t.Sort(); return t[t.Count / 2];
    }
    static void Say(string s, params object[] a) { Console.WriteLine(s, a); }
    static object Call(object o, Type t, string m, params object[] a) { return t.GetMethod(m, Any).Invoke(o, a); }

    static byte[] Bytes(Bitmap b)
    {
        var d = b.LockBits(new Rectangle(Point.Empty, b.Size), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb);
        var r = new byte[d.Stride * b.Height]; Marshal.Copy(d.Scan0, r, 0, r.Length); b.UnlockBits(d); return r;
    }
    static string Diff(Bitmap a, Bitmap b)
    {
        byte[] x = Bytes(a), y = Bytes(b); if (x.Length != y.Length) return "size differs";
        long n = 0; int worst = 0;
        for (int i = 0; i < x.Length; i++) { int d = Math.Abs(x[i] - y[i]); if (d > 0) n++; if (d > worst) worst = d; }
        return n == 0 ? "identical" : n + " bytes differ, worst " + worst;
    }

    [STAThread]
    static void Main(string[] args)
    {
        string dir = args[0];
        Environment.SetEnvironmentVariable("RULZ_TOURNAMENT_DATA", Path.Combine(Path.GetTempPath(), "rulz-bench"));
        Application.EnableVisualStyles();
        Say("cores {0}, 64-bit {1}", Environment.ProcessorCount, Environment.Is64BitProcess);
        Decode(dir); Halve(); Paint(dir); State(); Scan();
    }

    static Bitmap Gdi(byte[] data, bool validate)
    {
        using (var ms = new MemoryStream(data)) using (var img = Image.FromStream(ms, false, validate))
            return (Bitmap)Call(null, typeof(LoadedImage), "ToPArgb", img);
    }
    static Bitmap WicDecode(byte[] data, Wic.BitmapCacheOption cache)
    {
        using (var ms = new MemoryStream(data))
        {
            var frame = Wic.BitmapDecoder.Create(ms, Wic.BitmapCreateOptions.PreservePixelFormat | Wic.BitmapCreateOptions.IgnoreColorProfile, cache).Frames[0];
            var src = new Wic.FormatConvertedBitmap(frame, System.Windows.Media.PixelFormats.Pbgra32, null, 0);
            var bmp = new Bitmap(src.PixelWidth, src.PixelHeight, PixelFormat.Format32bppPArgb);
            var d = bmp.LockBits(new Rectangle(Point.Empty, bmp.Size), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
            src.CopyPixels(System.Windows.Int32Rect.Empty, d.Scan0, d.Stride * d.Height, d.Stride); bmp.UnlockBits(d); return bmp;
        }
    }
    static void Decode(string dir)
    {
        Say("--- decode (ms)");
        foreach (var f in Directory.GetFiles(dir, "*-0.*").OrderBy(x => new FileInfo(x).Length))
        {
            byte[] data = File.ReadAllBytes(f); string n = Path.GetFileName(f); int k = 5;
            LoadedImage li = LoadedImage.Load(f);
            if (li.Error != null) { Say("{0}: {1}", n, li.Error); continue; }
            double all = Ms(() => LoadedImage.Load(f).Dispose(), k);
            Say("{0} {1}x{2}: Load {3:0.0}", n, li.Bitmap.Width, li.Bitmap.Height, all); li.Dispose();
            try
            {
                double a = Ms(() => Gdi(data, true).Dispose(), k), b = Ms(() => Gdi(data, false).Dispose(), k);
                using (var x = Gdi(data, true)) using (var y = Gdi(data, false)) Say("   gdi validated {0:0.0}  not validated {1:0.0}  {2}", a, b, Diff(x, y));
            }
            catch (Exception e) { Say("   gdi: " + (e.InnerException ?? e).Message); }
            try
            {
                double c = Ms(() => WicDecode(data, Wic.BitmapCacheOption.OnLoad).Dispose(), k), d = Ms(() => WicDecode(data, Wic.BitmapCacheOption.None).Dispose(), k);
                using (var x = WicDecode(data, Wic.BitmapCacheOption.OnLoad)) using (var y = WicDecode(data, Wic.BitmapCacheOption.None))
                {
                    string same = "";
                    try { using (var z = Gdi(data, true)) same = Diff(x, z); } catch (Exception) { }
                    Say("   wic OnLoad {0:0.0}  None {1:0.0}  {2}; vs gdi {3}", c, d, Diff(x, y), same);
                }
            }
            catch (Exception e) { Say("   wic: " + e.Message); }
        }
        // Do two decodes at once scale?
        foreach (var ext in new[] { "jpg", "png" })
        {
            string f0 = Path.Combine(dir, "12mp-0." + ext), f1 = Path.Combine(dir, "12mp-1." + ext);
            Say("pair 12mp {0}: one after the other {1:0.0}, at once {2:0.0}", ext,
                Ms(() => { LoadedImage.Load(f0).Dispose(); LoadedImage.Load(f1).Dispose(); }, 5),
                Ms(() => Task.WaitAll(Task.Run(() => LoadedImage.Load(f0).Dispose()), Task.Run(() => LoadedImage.Load(f1).Dispose())), 5));
        }
    }

    static unsafe void Swar(byte* sp, int ss, byte* dp, int ds, int w, int y0, int y1)
    {
        for (int y = y0; y < y1; y++)
        {
            uint* a = (uint*)(sp + (long)(2 * y) * ss), b = (uint*)((byte*)a + ss), o = (uint*)(dp + (long)y * ds), end = o + w;
            for (; o < end; o++, a += 2, b += 2)
            {
                uint p = a[0], q = a[1], r = b[0], s = b[1];
                uint l = (p & 0x00FF00FF) + (q & 0x00FF00FF) + (r & 0x00FF00FF) + (s & 0x00FF00FF) + 0x00020002;
                uint h = ((p >> 8) & 0x00FF00FF) + ((q >> 8) & 0x00FF00FF) + ((r >> 8) & 0x00FF00FF) + ((s >> 8) & 0x00FF00FF) + 0x00020002;
                *o = ((l >> 2) & 0x00FF00FF) | ((h << 6) & 0xFF00FF00);
            }
        }
    }
    static unsafe Bitmap HalfNew(Bitmap src, int threads)
    {
        int w = src.Width / 2, h = src.Height / 2;
        var bmp = new Bitmap(w, h, PixelFormat.Format32bppPArgb);
        var s = src.LockBits(new Rectangle(Point.Empty, src.Size), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb);
        var d = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
        if (threads <= 1) Swar((byte*)s.Scan0, s.Stride, (byte*)d.Scan0, d.Stride, w, 0, h);
        else Parallel.For(0, threads, i => Swar((byte*)s.Scan0, s.Stride, (byte*)d.Scan0, d.Stride, w, h * i / threads, h * (i + 1) / threads));
        bmp.UnlockBits(d); src.UnlockBits(s); return bmp;
    }
    static void Halve()
    {
        Say("--- halve 6000x4000 (ms)");
        using (var b = new Bitmap(6000, 4000, PixelFormat.Format32bppPArgb))
        {
            using (var g = Graphics.FromImage(b)) using (var br = new LinearGradientBrush(new Rectangle(0, 0, 6000, 4000), Color.FromArgb(3, 200, 9, 77), Color.White, 33f)) g.FillRectangle(br, 0, 0, 6000, 4000);
            Say("now {0:0.0}  swar {1:0.0}  2 threads {2:0.0}  4 threads {3:0.0}", Ms(() => LoadedImage.Half(b).Dispose(), 9), Ms(() => HalfNew(b, 1).Dispose(), 9), Ms(() => HalfNew(b, 2).Dispose(), 9), Ms(() => HalfNew(b, 4).Dispose(), 9));
            using (var x = LoadedImage.Half(b)) using (var y = HalfNew(b, 4)) Say(Diff(x, y));
        }
    }

    // DrawImage as in CompareView; mode 0 clamp everywhere, 1 no clamp, 2 interior without + frame with.
    static void Draw(Graphics g, LoadedImage image, RectangleF dest, Rectangle clip, int mode, ImageAttributes clamp, int margin)
    {
        Bitmap src = image.Bitmap;
        for (int i = 1; i < image.Mips.Count && dest.Width <= image.Mips[i].Width; i++) src = image.Mips[i];
        RectangleF visible = RectangleF.Intersect(dest, clip);
        float sx = dest.Width / src.Width, sy = dest.Height / src.Height;
        int x0 = Math.Max(0, (int)Math.Floor((visible.Left - dest.X) / sx) - 1), y0 = Math.Max(0, (int)Math.Floor((visible.Top - dest.Y) / sy) - 1);
        int x1 = Math.Min(src.Width, (int)Math.Ceiling((visible.Right - dest.X) / sx) + 1), y1 = Math.Min(src.Height, (int)Math.Ceiling((visible.Bottom - dest.Y) / sy) + 1);
        var c = new[] { new PointF(dest.X + x0 * sx, dest.Y + y0 * sy), new PointF(dest.X + x1 * sx, dest.Y + y0 * sy), new PointF(dest.X + x0 * sx, dest.Y + y1 * sy) };
        var r = new RectangleF(x0, y0, x1 - x0, y1 - y0);
        g.InterpolationMode = InterpolationMode.HighQualityBicubic; g.PixelOffsetMode = PixelOffsetMode.Half;
        g.SetClip(clip);
        if (mode == 1) g.DrawImage(src, c, r, GraphicsUnit.Pixel);
        else if (mode == 0) g.DrawImage(src, c, r, GraphicsUnit.Pixel, clamp);
        else
        {
            var inner = Rectangle.Intersect(clip, Rectangle.FromLTRB((int)Math.Ceiling(c[0].X) + margin, (int)Math.Ceiling(c[0].Y) + margin, (int)c[1].X - margin, (int)c[2].Y - margin));
            g.SetClip(inner); g.DrawImage(src, c, r, GraphicsUnit.Pixel);
            g.SetClip(clip); g.SetClip(inner, CombineMode.Exclude); g.DrawImage(src, c, r, GraphicsUnit.Pixel, clamp);
        }
        g.ResetClip();
    }
    static RectangleF Fit(Size s, Rectangle p, float z)
    {
        float k = Math.Min((float)p.Width / s.Width, (float)p.Height / s.Height) * z;
        return new RectangleF(p.X + p.Width / 2f - .5f * s.Width * k, p.Y + p.Height / 2f - .5f * s.Height * k, s.Width * k, s.Height * k);
    }
    static void Paint(string dir)
    {
        var clamp = new ImageAttributes(); clamp.SetWrapMode(WrapMode.TileFlipXY);
        foreach (var name in new[] { "1mp", "4mp", "12mp" })
        using (var A = LoadedImage.Load(Path.Combine(dir, name + "-0.jpg"))) using (var B = LoadedImage.Load(Path.Combine(dir, name + "-1.jpg")))
        foreach (var pane in new[] { new Rectangle(0, 0, 950, 900), new Rectangle(0, 0, 1915, 1950) })
        foreach (var z in new[] { 1f, 2.3f })
        {
            RectangleF d = Fit(A.Bitmap.Size, pane, z);
            using (var t0 = new Bitmap(pane.Width, pane.Height, PixelFormat.Format32bppRgb)) using (var t1 = new Bitmap(pane.Width, pane.Height, PixelFormat.Format32bppRgb))
            using (var t2 = new Bitmap(pane.Width, pane.Height, PixelFormat.Format32bppRgb))
            using (var g0 = Graphics.FromImage(t0)) using (var g1 = Graphics.FromImage(t1)) using (var g2 = Graphics.FromImage(t2))
            {
                double now = Ms(() => { Draw(g0, A, d, pane, 0, clamp, 0); g0.Flush(FlushIntention.Sync); }, 5);
                double no = Ms(() => { Draw(g1, A, d, pane, 1, clamp, 0); g1.Flush(FlushIntention.Sync); }, 5);
                string dn = Diff(t0, t1);
                double mix = Ms(() => { Draw(g2, A, d, pane, 2, clamp, 16); g2.Flush(FlushIntention.Sync); }, 5);
                string dm = Diff(t0, t2);
                double seq = Ms(() => { Draw(g0, A, d, pane, 0, clamp, 0); Draw(g1, B, d, pane, 0, clamp, 0); }, 3);
                var c2 = (ImageAttributes)clamp.Clone();
                double par = Ms(() => Task.WaitAll(Task.Run(() => Draw(g0, A, d, pane, 0, clamp, 0)), Task.Run(() => Draw(g1, B, d, pane, 0, c2, 0))), 3);
                Say("paint {0} pane {1}x{2} zoom {3}: clamp {4:0.0}  none {5:0.0} ({6})  inner+frame {7:0.0} ({8})  two panes in turn {9:0.0}, at once {10:0.0}",
                    name, pane.Width, pane.Height, z, now, no, dn, mix, dm, seq, par);
            }
        }
        // The whole control, as a pick shows it, and a repaint of the kept picture.
        Theme.Current = Palette.Dark;
        using (var A = LoadedImage.Load(Path.Combine(dir, "12mp-0.jpg"))) using (var B = LoadedImage.Load(Path.Combine(dir, "12mp-1.jpg")))
        foreach (var size in new[] { new Size(1900, 900), new Size(3840, 1950) })
        using (var v = new CompareView { Size = size, BackColor = Color.Black })
        using (var t = new Bitmap(size.Width, size.Height, PixelFormat.Format32bppRgb)) using (var g = Graphics.FromImage(t))
        {
            var e = new PaintEventArgs(g, v.ClientRectangle);
            v.ShowPair(A, B, true); Call(v, typeof(CompareView), "OnPaint", e);
            Say("view {0}x{1}: new pair {2:0.0}, kept {3:0.0}, fast {4:0.0}", size.Width, size.Height,
                Ms(() => { Call(v, typeof(CompareView), "DropStill"); Call(v, typeof(CompareView), "OnPaint", e); }, 5),
                Ms(() => Call(v, typeof(CompareView), "OnPaint", e), 9),
                Ms(() => { typeof(CompareView).GetField("_fast", Any).SetValue(v, true); Call(v, typeof(CompareView), "OnPaint", e); typeof(CompareView).GetField("_fast", Any).SetValue(v, false); }, 5));
        }
    }

    static void State()
    {
        Say("--- tournament");
        foreach (int n in new[] { 1000, 10000, 50000 })
        {
            var names = Enumerable.Range(0, n).Select(i => @"C:\Users\someone\Pictures\AI images\2026-12\a long prompt used as a file name, detailed, 8k (" + i + ").png").ToList();
            var t = new Tournament(); t.Start(names);
            string file = Path.Combine(Path.GetTempPath(), "bench-t.txt");
            double save = Ms(() => { using (var fs = new FileStream(file + ".tmp", FileMode.Create, FileAccess.Write)) using (var w = new StreamWriter(fs)) { t.Save(w); w.Flush(); fs.Flush(true); } JournalFile.Replace(file + ".tmp", file); }, 7);
            double text = Ms(() => { using (var w = new StringWriter()) t.Save(w); }, 7);
            double load = Ms(() => { using (var r = new StreamReader(file)) Tournament.Load(r); }, 7);
            var snap = t.TakeSnapshot(); t.Choose(true);
            double undo = Ms(() => t.Restore(snap), 7);
            Say("{0} images: save {1:0.0} (text alone {2:0.0})  load {3:0.0}  undo {4:0.0}", n, save, text, load, undo);
        }
        string j = Path.Combine(Path.GetTempPath(), "bench-picks.txt"); File.Delete(j); int k = 0;
        Say("journal append {0:0.00}", Ms(() => PickJournal.Append(j, new PickEntry { Tournament = 1, Played = k++, Left = @"C:\a.png", Right = @"C:\b.png" }), 30));
    }

    static void Scan()
    {
        string root = Path.Combine(Path.GetTempPath(), "bench-scan"); if (Directory.Exists(root)) Directory.Delete(root, true);
        for (int d = 0; d < 20; d++) { string f = Path.Combine(root, "folder " + d); Directory.CreateDirectory(f); for (int i = 0; i < 1000; i++) File.WriteAllBytes(Path.Combine(f, "image_" + (i * 7919 % 1000) + "_a prompt.png"), new byte[0]); }
        var m = typeof(MainForm).GetMethod("CollectImages", Any);
        List<string> got = null;
        Say("scan 20,000 files in 20 folders: {0:0} ms", Ms(() => got = (List<string>)m.Invoke(null, new object[] { new[] { root }, true, "" }), 5));
        var rnd = new Random(1); var mixed = got.OrderBy(x => rnd.Next()).ToList();
        Say("natural sort alone: {0:0} ms", Ms(() => new List<string>(mixed).Sort((a, b) => Native(a, b)), 5));
        Say("File.Exists on them: {0:0} ms, at once {1:0} ms", Ms(() => got.Count(p => !File.Exists(p)), 3), Ms(() => got.AsParallel().AsOrdered().Where(p => !File.Exists(p)).ToList(), 3));
    }
    [DllImport("shlwapi.dll", CharSet = CharSet.Unicode, EntryPoint = "StrCmpLogicalW")] static extern int Native(string a, string b);
}
