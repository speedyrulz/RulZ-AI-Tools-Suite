using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;
using RulZ.ImageTournament;
using Timer = System.Windows.Forms.Timer;

// Built once with the old sources and once with the new ones: private members are reached by name.
static class Compare
{
    const BindingFlags Any = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
    static string _who, _data;
    static double Ms(Action a, int n)
    {
        var t = new List<double>();
        for (int i = 0; i < n; i++) { GC.Collect(); GC.WaitForPendingFinalizers(); var c = Stopwatch.StartNew(); a(); t.Add(c.Elapsed.TotalMilliseconds); }
        return Mid(t);
    }
    static double Mid(List<double> t) { t.Sort(); return t[t.Count / 2]; }
    static void Say(string s, double ms) { Console.WriteLine("{0}|{1}|{2:0.0}", _who, s, ms); }
    static object Get(object o, string f) { return o.GetType().GetField(f, Any).GetValue(o); }
    static void Set(object o, string f, object v) { o.GetType().GetField(f, Any).SetValue(o, v); }
    static void Call(object o, string m, params object[] a) { o.GetType().GetMethod(m, Any).Invoke(o, a); }

    [STAThread]
    static void Main(string[] args)
    {
        string dir = args[0]; _who = args[1];
        _data = Path.Combine(Path.GetTempPath(), "rulz-bench-" + _who);
        if (Directory.Exists(_data)) Directory.Delete(_data, true);
        Environment.SetEnvironmentVariable("RULZ_TOURNAMENT_DATA", _data); Environment.SetEnvironmentVariable("RULZ_SEND_DIR", " ");
        Run(dir);
    }
    static void Run(string dir)
    {
        Application.EnableVisualStyles();
        // DoEvents without a message loop takes this away otherwise, and the window's awaits go on in another thread.
        WindowsFormsSynchronizationContext.AutoInstall = false;
        SynchronizationContext.SetSynchronizationContext(new WindowsFormsSynchronizationContext());
        AppDomain.CurrentDomain.UnhandledException += (o, e) => { Console.WriteLine("CRASH " + e.ExceptionObject); Environment.Exit(3); };
        foreach (var f in new[] { "1mp-0.jpg", "4mp-0.png", "12mp-0.jpg", "12mp-0.png", "24mp-0.jpg", "12mp-0.wdp", "12mp-turned.jpg" })
        {
            string p = Path.Combine(dir, f);
            using (var i = LoadedImage.Load(p)) if (i.Error != null) { Console.WriteLine(f + ": " + i.Error); continue; }
            Say("load " + f, Ms(() => LoadedImage.Load(p).Dispose(), 7));
        }
        using (var b = new Bitmap(6000, 4000, PixelFormat.Format32bppPArgb)) Say("halve 6000x4000", Ms(() => LoadedImage.Half(b).Dispose(), 15));
        View(dir); Save(); Scan(); Resume(dir); Picks(dir, "12mp-?.jpg", 900); Picks(dir, "12mp-?.jpg", 400);
    }
    static void View(string dir)
    {
        using (var A = LoadedImage.Load(Path.Combine(dir, "12mp-0.jpg"))) using (var B = LoadedImage.Load(Path.Combine(dir, "12mp-1.jpg")))
        foreach (var size in new[] { new Size(1900, 900), new Size(3840, 1950) })
        using (var form = new Form { ClientSize = new Size(1000, 700) }) using (var v = new CompareView { Size = size, BackColor = Color.Black })
        {
            form.Controls.Add(v); form.Show(); Application.DoEvents();
            v.ShowPair(A, B, true); v.Update();
            string s = size.Width + "x" + size.Height + " ";
            Say(s + "new pair", Ms(() => { Set(v, "_stillOf", null); v.Invalidate(); v.Update(); }, 15));
            Say(s + "repaint, same pictures", Ms(() => { v.Invalidate(); v.Update(); }, 60));
            foreach (var mode in new[] { ViewMode.SideBySide, ViewMode.Split })
            {
                v.Mode = mode; v.ResetView(); v.ZoomBy(1.01f);
                Say(s + mode + " zoom step, fitted", Ms(() => { v.ZoomBy(1.001f); v.Update(); }, 9));
                v.ZoomBy(4f);
                Say(s + mode + " zoom step, 4x", Ms(() => { v.ZoomBy(1.001f); v.Update(); }, 9));
            }
        }
    }
    static void Open(string[] settings, out MainForm form)
    {
        string f = Path.Combine(_data, "RulZ Image Tournament"); Directory.CreateDirectory(f);
        File.WriteAllLines(Path.Combine(f, "settings.ini"), new[] { "theme=dark", "ui=new", "loserAction=3" }.Concat(settings));
        form = new MainForm(new string[0]);
    }
    static List<string> Names(int n) { return Enumerable.Range(0, n).Select(i => @"C:\Users\someone\Pictures\AI images\2026-12\a long prompt used as a file name, detailed, 8k (" + i + ").png").ToList(); }
    static void Save()
    {
        MainForm form; Open(new string[0], out form); form.Show(); Application.DoEvents();
        foreach (int n in new[] { 1000, 10000, 50000 })
        {
            var t = new Tournament(); t.Start(Names(n)); Set(form, "_t", t);
            Say("window held up by a save, " + n + " images", Ms(() =>
            {
                Set(form, "_stateDue", true); Call(form, "OnSaveTimer");
                // let a write in the background end, outside the time taken
            }, 1));
            var times = new List<double>();
            for (int i = 0; i < 9; i++)
            {
                var wait = Stopwatch.StartNew(); while (wait.ElapsedMilliseconds < 400) { Application.DoEvents(); Thread.Sleep(5); }
                ((Timer)Get(form, "_saveTimer")).Stop();
                Set(form, "_stateDue", true); var c = Stopwatch.StartNew(); Call(form, "OnSaveTimer"); times.Add(c.Elapsed.TotalMilliseconds);
            }
            Say("window held up by a save, " + n + " images, median", Mid(times));
        }
        Set(form, "_t", new Tournament()); form.Close(); form.Dispose();
    }
    static void Scan()
    {
        string root = Path.Combine(Path.GetTempPath(), "bench-scan");
        if (!Directory.Exists(root)) for (int d = 0; d < 20; d++) { string f = Path.Combine(root, "folder " + d); Directory.CreateDirectory(f); for (int i = 0; i < 1000; i++) File.WriteAllBytes(Path.Combine(f, "image_" + (d == 0 ? i.ToString("0000") : i.ToString()) + "_a prompt.png"), new byte[0]); }
        var m = typeof(MainForm).GetMethod("CollectImages", Any); List<string> got = null;
        Say("scan 20,000 files", Ms(() => got = (List<string>)m.Invoke(null, new object[] { new[] { root }, true, "" }), 5));
        Say("scan 1,000 files already in order", Ms(() => m.Invoke(null, new object[] { new[] { Path.Combine(root, "folder 0") }, true, "" }), 15));
        var missing = typeof(MainForm).GetMethod("MissingFiles", Any);
        Say("resume: are 20,000 files there", Ms(() => { if (missing != null) missing.Invoke(null, new object[] { got }); else got.Where(p => !File.Exists(p)).ToList(); }, 3));
    }
    static void Resume(string dir)
    {
        var times = new List<double>();
        for (int run = 0; run < 5; run++)
        {
            var t = new Tournament(); t.Start(Directory.GetFiles(dir, "12mp-?.png"));
            string f = Path.Combine(_data, "RulZ Image Tournament"); Directory.CreateDirectory(f);
            using (var w = new StreamWriter(Path.Combine(f, "tournament.txt"))) t.Save(w);
            MainForm form; Open(new string[0], out form);
            var c = new Stopwatch(); var timer = new Timer { Interval = 1500 };
            timer.Tick += delegate { foreach (Form o in Application.OpenForms.Cast<Form>().ToList()) if (o != form) { timer.Stop(); c.Start(); o.DialogResult = DialogResult.Yes; } };
            timer.Start(); form.Show();
            var limit = Stopwatch.StartNew(); while (!(bool)Get(form, "_ready") && limit.ElapsedMilliseconds < 20000) { Application.DoEvents(); Thread.Sleep(1); }
            times.Add(c.Elapsed.TotalMilliseconds); Set(form, "_t", new Tournament()); form.Close(); form.Dispose();
        }
        Say("Resume pressed until the pair is there (12mp png)", Mid(times));
    }
    static void Picks(string dir, string which, int pause)
    {
        foreach (var old in new[] { "tournament.txt", "picks.txt" }) File.Delete(Path.Combine(_data, "RulZ Image Tournament", old)); // no Resume question
        string many = Path.Combine(Path.GetTempPath(), "bench-many"); Directory.CreateDirectory(many); int k = 0;
        foreach (var p in Directory.GetFiles(dir, which)) for (int i = 0; i < 16; i++) { string to = Path.Combine(many, "p" + k++ + Path.GetExtension(p)); if (!File.Exists(to)) File.Copy(p, to); }
        MainForm form; Open(new[] { "maximized=true" }, out form); form.Show(); Application.DoEvents();
        var view = (Control)Get(form, "_view"); int painted = 0; view.Paint += delegate { painted++; };
        Call(form, "AddPaths", new object[] { new[] { many } });
        var times = new List<double>(); var stalls = new List<double>();
        for (int i = 0; i < 13; i++)
        {
            double worst = 0; var c = Stopwatch.StartNew();
            while (c.ElapsedMilliseconds < pause || !(bool)Get(form, "_ready") && c.ElapsedMilliseconds < 20000) { var one = Stopwatch.StartNew(); Application.DoEvents(); worst = Math.Max(worst, one.Elapsed.TotalMilliseconds); Thread.Sleep(1); }
            if (i > 0) stalls.Add(worst);
            object before = Get(view, "_left"); c.Restart(); Call(form, "Choose", true);
            while (ReferenceEquals(before, Get(view, "_left")) || !(bool)Get(form, "_ready")) { Application.DoEvents(); if (c.ElapsedMilliseconds > 9000) break; }
            view.Update(); if (i > 0) times.Add(c.Elapsed.TotalMilliseconds);
        }
        string s = "picks " + pause + " ms apart, view " + view.Width + "x" + view.Height + ": ";
        Say(s + "key to new pair on screen", Mid(times)); Say(s + "longest hold-up between picks", Mid(stalls));
        form.Close(); form.Dispose();
    }
}
