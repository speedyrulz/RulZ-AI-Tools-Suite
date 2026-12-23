using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading;
using System.Windows.Forms;
using RulZ.ImageTournament;

static unsafe class Bench2
{
    [StructLayout(LayoutKind.Sequential)]
    struct Counters { public uint cb, Faults; public UIntPtr PeakWs, Ws, a, b, c, d, Pagefile, PeakPagefile; }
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
                using (var s = new UnmanagedMemoryStream((byte*)d.Scan0, (long)d.Stride * d.Height)) sb += b.Width + "x" + b.Height + ":" + BitConverter.ToString(sha.ComputeHash(s)).Replace("-", "") + ".";
                b.UnlockBits(d);
            }
            return sb;
        }
    }

    const BindingFlags Any = BindingFlags.Static | BindingFlags.NonPublic;
    static object T(string m, params object[] a) { return typeof(AppTests).GetMethods(Any).First(x => x.Name == m && x.GetParameters().Length == a.Length).Invoke(null, a); }

    [STAThread]
    static int Main(string[] args)
    {
        if (args[0] == "hashes")
        {
            foreach (var f in Directory.GetFiles(args[1]).OrderBy(x => x, StringComparer.Ordinal))
                using (var i = LoadedImage.Load(f)) Console.WriteLine(Path.GetFileName(f) + " " + (i.Error ?? Hash(i.Mips)));
            return 0;
        }
        if (args[0] == "make") { Make(args[1]); return 0; }
        if (args[0] == "load")
        {
            string tiny = args[1] + ".tiny";
            using (var b = new Bitmap(8, 8)) b.Save(tiny, ImageFormat.Png);
            LoadedImage.Load(tiny).Dispose(); File.Delete(tiny); Hash(new Bitmap[0]);
            double start = Mb(false);
            var clock = Stopwatch.StartNew();
            var image = LoadedImage.Load(args[1]);
            long ms = clock.ElapsedMilliseconds;
            double peak = Mb(true), after = Mb(false);
            string hash = image.Error ?? Hash(image.Mips);
            image.Dispose();
            Console.WriteLine("RESULT {0,-12} peak {1,5:0} MB  held {2,5:0} MB  after dispose {3,5:0} MB  {4,5} ms  {5}", Path.GetFileName(args[1]), peak - start, after - start, Mb(false) - start, ms, hash.Substring(0, Math.Min(24, hash.Length)));
            return 0;
        }
        // app: a whole tournament of the folder's images in the real window
        string temp = Path.Combine(Path.GetTempPath(), "rulz-b2-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        typeof(AppTests).GetField("_temp", Any).SetValue(null, temp);
        Environment.SetEnvironmentVariable("RULZ_TOURNAMENT_DATA", temp);
        Environment.SetEnvironmentVariable("RULZ_SEND_DIR", " ");
        WindowsFormsSynchronizationContext.AutoInstall = false;
        SynchronizationContext.SetSynchronizationContext(new WindowsFormsSynchronizationContext());
        var form = (MainForm)T("Open", new object[] { new[] { "loserAction=3" } });
        form.Location = Point.Empty; form.Size = new Size(3840, 2160);
        double begin = Mb(false);
        Func<string, object> get = f => typeof(MainForm).GetField(f, BindingFlags.Instance | BindingFlags.NonPublic).GetValue(form);
        T("Add", form, Directory.GetFiles(args[1]).OrderBy(x => x, StringComparer.Ordinal).ToArray());
        var steady = new List<string>(); var picks = new List<string>();
        for (int n = 0; ; n++)
        {
            Func<bool> ready = () => (bool)get("_ready");
            var c2 = Stopwatch.StartNew();
            while (!ready() && c2.ElapsedMilliseconds < 60000) { Application.DoEvents(); Thread.Sleep(2); }
            if (n > 0) picks.Add(c2.ElapsedMilliseconds.ToString());
            T("Pump", 3500);
            steady.Add((Mb(false) - begin).ToString("0"));
            if (n == Directory.GetFiles(args[1]).Length - 2) break;
            T("Pick", form, true);
        }
        T("Pick", form, true); T("Pump", 2000);
        Console.WriteLine("RESULT app {0} view {1}: peak {2:0} MB; between picks {3} MB; champion {4:0} MB; wait after pick {5} ms", Path.GetFileName(args[1]), ((Control)get("_view")).Size, Mb(true) - begin, string.Join("/", steady), Mb(false) - begin, string.Join("/", picks));
        Environment.Exit(0);
        return 0;
    }

    static void Noise(Bitmap b, uint seed)
    {
        var d = b.LockBits(new Rectangle(Point.Empty, b.Size), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        uint r = seed;
        for (int y = 0; y < b.Height; y++)
        {
            byte* o = (byte*)d.Scan0 + y * (long)d.Stride;
            for (int x = 0; x < b.Width * 3; x++) { r = r * 1664525 + 1013904223; o[x] = (byte)(x / 90 + y / 40 + (r >> 29)); }
        }
        b.UnlockBits(d);
    }

    static void Make(string dir)
    {
        foreach (var s in new[] { "one", "png24mp", "jpg24mp", "jpg121mp" }) Directory.CreateDirectory(Path.Combine(dir, s));
        using (var b = new Bitmap(6000, 4000, PixelFormat.Format24bppRgb))
        {
            Noise(b, 1);
            b.Save(Path.Combine(dir, "one\\24mp.png"), ImageFormat.Png);
            b.Save(Path.Combine(dir, "one\\24mp.jpg"), ImageFormat.Jpeg);
            b.Save(Path.Combine(dir, "one\\24mp.bmp"), ImageFormat.Bmp);
            b.Save(Path.Combine(dir, "one\\24mp.tif"), ImageFormat.Tiff);
            for (int i = 0; i < 6; i++) { File.Copy(Path.Combine(dir, "one\\24mp.png"), Path.Combine(dir, "png24mp\\" + i + ".png")); File.Copy(Path.Combine(dir, "one\\24mp.jpg"), Path.Combine(dir, "jpg24mp\\" + i + ".jpg")); }
            var jxr = new System.Windows.Media.Imaging.WmpBitmapEncoder { Lossless = true };
            using (var m = File.OpenRead(Path.Combine(dir, "one\\24mp.png")))
            {
                jxr.Frames.Add(System.Windows.Media.Imaging.BitmapFrame.Create(m));
                using (var s = File.Create(Path.Combine(dir, "one\\24mp.jxr"))) jxr.Save(s);
            }
            foreach (int o in new[] { 3, 6 })
            {
                var item = (PropertyItem)System.Runtime.Serialization.FormatterServices.GetUninitializedObject(typeof(PropertyItem));
                item.Id = 0x112; item.Type = 3; item.Len = 2; item.Value = new byte[] { (byte)o, 0 };
                b.SetPropertyItem(item); b.Save(Path.Combine(dir, "one\\24mp-rot" + o + ".jpg"), ImageFormat.Jpeg);
            }
        }
        using (var b = new Bitmap(11000, 11000, PixelFormat.Format24bppRgb))
        {
            Noise(b, 5); string f = Path.Combine(dir, "jpg121mp\\0.jpg"); b.Save(f, ImageFormat.Jpeg);
            for (int i = 1; i < 6; i++) File.Copy(f, Path.Combine(dir, "jpg121mp\\" + i + ".jpg"));
        }
    }
}
