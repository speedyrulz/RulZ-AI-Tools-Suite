using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using RulZ.ImageTournament;

static class Wic
{
    [STAThread]
    static void Main(string[] a)
    {
        string p = Path.Combine(a[0], a[2]); byte[] data = File.ReadAllBytes(p);
        var decode = typeof(LoadedImage).GetMethod(a[2].EndsWith("wdp") ? "DecodeWic" : "DecodeGdi", BindingFlags.Static | BindingFlags.NonPublic);
        foreach (bool pool in new[] { false, true })
        {
            var d = new List<double>(); var h = new List<double>(); var l = new List<double>();
            for (int i = 0; i < 16; i++)
            {
                Action one = () =>
                {
                    var c = Stopwatch.StartNew(); var b = (Bitmap)decode.Invoke(null, new object[] { data }); double t = c.Elapsed.TotalMilliseconds;
                    c.Restart(); var s = LoadedImage.Half(b); double u = c.Elapsed.TotalMilliseconds; b.Dispose(); s.Dispose();
                    GC.Collect(); GC.WaitForPendingFinalizers();
                    c.Restart(); LoadedImage.Load(p).Dispose(); double v = c.Elapsed.TotalMilliseconds;
                    if (i > 0) { d.Add(t); h.Add(u); l.Add(v); }
                };
                GC.Collect(); GC.WaitForPendingFinalizers();
                if (pool) Task.Run(one).Wait(); else one();
            }
            d.Sort(); h.Sort(); l.Sort();
            Console.WriteLine("{0,-7} {1} {2}: decode {3:0.0}, first halving {4:0.0}, whole load {5:0.0} (fastest {6:0.0})", a[1], a[2], pool ? "worker" : "main  ", d[7], h[7], l[7], l[0]);
        }
    }
}
