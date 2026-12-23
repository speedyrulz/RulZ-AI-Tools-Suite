using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using RulZ.ImageTournament;
using Wpf = System.Windows.Media.Imaging;

// Temporary measurement: peak private memory of one decode, each in a process of its own.
static unsafe class Bench
{
    [StructLayout(LayoutKind.Sequential)]
    struct Counters { public uint cb, Faults; public UIntPtr PeakWs, Ws, a, b, c, d, Pagefile, PeakPagefile, Private; }
    [DllImport("psapi.dll")] static extern bool GetProcessMemoryInfo(IntPtr p, out Counters c, uint size);
    static double Mb(bool peak) { Counters c; GetProcessMemoryInfo(Process.GetCurrentProcess().Handle, out c, (uint)Marshal.SizeOf(typeof(Counters))); return (ulong)(peak ? c.PeakPagefile : c.Pagefile) / 1048576.0; }

    static string Hash(IEnumerable<Bitmap> all)
    {
        using (var sha = SHA1.Create())
        {
            var sb = "";
            foreach (var b in all)
            {
                var d = b.LockBits(new Rectangle(Point.Empty, b.Size), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb);
                using (var s = new UnmanagedMemoryStream((byte*)d.Scan0, (long)d.Stride * d.Height)) sb += BitConverter.ToString(sha.ComputeHash(s), 0, 3).Replace("-", "") + ".";
                b.UnlockBits(d);
            }
            return sb;
        }
    }

    static Bitmap Gdi(byte[] data, bool validate, int strip)
    {
        using (var ms = new MemoryStream(data))
        using (var img = (Bitmap)Image.FromStream(ms, false, validate))
        {
            var bmp = new Bitmap(img.Width, img.Height, PixelFormat.Format32bppPArgb);
            var all = new Rectangle(Point.Empty, bmp.Size);
            var bits = bmp.LockBits(all, ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
            int n = strip == 0 ? bmp.Height : strip;
            for (int y = 0; y < bmp.Height; y += n)
            {
                int h = Math.Min(n, bmp.Height - y);
                var part = new BitmapData { Width = bmp.Width, Height = h, Stride = bits.Stride, PixelFormat = PixelFormat.Format32bppPArgb, Scan0 = bits.Scan0 + y * bits.Stride };
                img.LockBits(new Rectangle(0, y, bmp.Width, h), ImageLockMode.ReadOnly | ImageLockMode.UserInputBuffer, PixelFormat.Format32bppPArgb, part);
                img.UnlockBits(part);
            }
            bmp.UnlockBits(bits);
            return bmp;
        }
    }

    static Bitmap Wic(byte[] data, Wpf.BitmapCacheOption cache)
    {
        using (var ms = new MemoryStream(data))
        {
            var decoder = Wpf.BitmapDecoder.Create(ms, Wpf.BitmapCreateOptions.PreservePixelFormat | Wpf.BitmapCreateOptions.IgnoreColorProfile, cache);
            var frame = decoder.Frames[0];
            var src = new Wpf.FormatConvertedBitmap(frame, System.Windows.Media.PixelFormats.Pbgra32, null, 0);
            int w = src.PixelWidth, h = src.PixelHeight;
            var bmp = new Bitmap(w, h, PixelFormat.Format32bppPArgb);
            var bits = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb);
            try { src.CopyPixels(System.Windows.Int32Rect.Empty, bits.Scan0, bits.Stride * h, bits.Stride); } finally { bmp.UnlockBits(bits); }
            return bmp;
        }
    }

    [STAThread]
    static int Main(string[] args)
    {
        if (args.Length == 2) { One(args[0], args[1]); return 0; }
        string dir = Path.Combine(Path.GetTempPath(), "rulz-bench-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var files = Make(dir);
        foreach (var f in files)
        {
            Console.WriteLine("== " + Path.GetFileName(f) + " " + new FileInfo(f).Length / 1024 + " KB");
            foreach (var v in new[] { "app", "gdi", "gdi-novalidate", "gdi-novalidate-strips", "gdi-strips", "wic-onload", "wic-none" })
            {
                var p = Process.Start(new ProcessStartInfo(typeof(Bench).Assembly.Location, v + " \"" + f + "\"") { UseShellExecute = false, RedirectStandardOutput = true });
                Console.Write(p.StandardOutput.ReadToEnd());
                p.WaitForExit();
            }
        }
        Directory.Delete(dir, true);
        return 0;
    }

    static void One(string variant, string file)
    {
        byte[] data = File.ReadAllBytes(file);
        // everything loaded and jitted first, on a tiny picture
        byte[] tiny; using (var b = new Bitmap(8, 8)) using (var ms = new MemoryStream()) { b.Save(ms, ImageFormat.Png); tiny = ms.ToArray(); }
        Gdi(tiny, true, 0).Dispose(); Wic(tiny, Wpf.BitmapCacheOption.OnLoad).Dispose(); Hash(new Bitmap[0]);
        GC.Collect();
        double start = Mb(false);
        var clock = Stopwatch.StartNew();
        LoadedImage image = null; Bitmap one = null; string hash = null;
        try
        {
            switch (variant)
            {
                case "app": data = null; image = LoadedImage.Load(file); break;
                case "gdi": one = Gdi(data, true, 0); break;
                case "gdi-novalidate": one = Gdi(data, false, 0); break;
                case "gdi-novalidate-strips": one = Gdi(data, false, 64); break;
                case "gdi-strips": one = Gdi(data, true, 64); break;
                case "wic-onload": one = Wic(data, Wpf.BitmapCacheOption.OnLoad); break;
                case "wic-none": one = Wic(data, Wpf.BitmapCacheOption.None); break;
            }
        }
        catch (Exception ex) { hash = ex.GetType().Name + ": " + ex.Message; }
        long ms2 = clock.ElapsedMilliseconds;
        double peak = Mb(true), after = Mb(false);
        if (image != null) hash = image.Error ?? Hash(image.Mips);
        else if (one != null) hash = Hash(new[] { one });
        if (image != null) image.Dispose();
        if (one != null) one.Dispose();
        Console.WriteLine("{0,-22} peak +{1,6:0} MB  held +{2,6:0} MB  after dispose +{3,6:0} MB  {4,6} ms  {5}", variant, peak - start, after - start, Mb(false) - start, ms2, hash);
    }

    static List<string> Make(string dir)
    {
        var files = new List<string>();
        Func<string, string> at = n => { string p = Path.Combine(dir, n); files.Add(p); return p; };
        using (var b = new Bitmap(6000, 4000, PixelFormat.Format24bppRgb))
        {
            var d = b.LockBits(new Rectangle(0, 0, 6000, 4000), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
            uint r = 1;
            for (int y = 0; y < 4000; y++)
            {
                byte* o = (byte*)d.Scan0 + y * (long)d.Stride;
                for (int x = 0; x < 18000; x++) { r = r * 1664525 + 1013904223; o[x] = (byte)(x / 90 + y / 40 + (r >> 28)); }
            }
            b.UnlockBits(d);
            b.Save(at("a.jpg"), ImageFormat.Jpeg);
            b.Save(at("a24.png"), ImageFormat.Png);
            b.Save(at("a24.bmp"), ImageFormat.Bmp);
            using (var c = b.Clone(new Rectangle(0, 0, 6000, 4000), PixelFormat.Format32bppArgb)) c.Save(at("a32.png"), ImageFormat.Png);
            var item = (PropertyItem)System.Runtime.Serialization.FormatterServices.GetUninitializedObject(typeof(PropertyItem));
            item.Id = 0x112; item.Type = 3; item.Len = 2; item.Value = new byte[] { 6, 0 };
            b.SetPropertyItem(item);
            b.Save(at("rot6.jpg"), ImageFormat.Jpeg);
            item.Value = new byte[] { 3, 0 }; b.SetPropertyItem(item);
            b.Save(at("rot3.jpg"), ImageFormat.Jpeg);
        }
        var src = new Wpf.BitmapImage(new Uri(Path.Combine(dir, "a24.png")));
        var jxr = new Wpf.WmpBitmapEncoder { Lossless = true };
        jxr.Frames.Add(Wpf.BitmapFrame.Create(src));
        using (var s = File.Create(at("a.jxr"))) jxr.Save(s);
        var tif = new Wpf.TiffBitmapEncoder { Compression = Wpf.TiffCompressOption.None };
        var part = new Wpf.CroppedBitmap(src, new System.Windows.Int32Rect(0, 0, 2000, 2000));
        for (int i = 0; i < 6; i++) tif.Frames.Add(Wpf.BitmapFrame.Create(new Wpf.FormatConvertedBitmap(part, System.Windows.Media.PixelFormats.Rgba128Float, null, 0)));
        using (var s = File.Create(at("pages6-float.tif"))) tif.Save(s);
        File.Copy("tests\\bench.webp", at("a.webp"));
        foreach (var n in new[] { "a.jpg", "a24.png", "a.jxr", "a.webp", "pages6-float.tif" })
        {
            byte[] all = File.ReadAllBytes(Path.Combine(dir, n));
            File.WriteAllBytes(at("cut-" + n), all.Take(all.Length / 2).ToArray());
        }
        return files;
    }
}
