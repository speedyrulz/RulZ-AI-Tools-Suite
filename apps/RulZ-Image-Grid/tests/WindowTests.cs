// Tests that need the main window: it is shown off screen and driven by calling its handlers, the way a click or
// key press would. Run from ImageGridTests.Main (.\build.ps1 -Test).
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static class WindowTests
{
    const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
    static Action<bool, string> Check;

    public static void Run(string dir, List<string> files, Action<bool, string> check)
    {
        Check = check;
        // Keep the tests away from the user's real settings.
        Environment.SetEnvironmentVariable("RULZ_IMAGEGRID_DATA", Path.Combine(dir, "settings"));
        // Without this the window's awaits resume on the thread pool and fail with "a different thread owns it".
        SynchronizationContext.SetSynchronizationContext(new DispatcherSynchronizationContext());
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        Theme.Init(app, Palette.Dark);

        var w = ShowWindow();
        Check(w.IsVisible, "the main window opens (off screen)");
        w.Close();

        ClearAllDuringLoad(dir, files);
        SharpenWorkers(files);
        SharpenKeepsFinishedDecode(files);
    }

    // Clear All while images are still loading: they must not appear when the load ends.
    static void ClearAllDuringLoad(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "forty");
        Directory.CreateDirectory(folder);
        for (int k = 0; k < 80; k++) File.Copy(files[k % files.Count], Path.Combine(folder, $"p{k:00}.jpg"));

        var w = ShowWindow();
        var items = Get<List<ImageItem>>(w, "items");

        // Grid still empty (the first load is running): Clear All needs no confirmation and still stops the load.
        // Cleared just as the files have been read, before they are added (the case that failed).
        int cleared = 0;
        MainWindow.AfterFilesRead = () => { if (cleared++ == 0) { Check(items.Count == 0 && Get<int>(w, "loading") == 1, "the load is under way, grid empty"); Call(w, "ClearAll"); } };
        try
        {
            w.AddFiles(new[] { folder });
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the load ends");
        }
        finally { MainWindow.AfterFilesRead = null; }
        Check(cleared == 1, "the load got as far as reading its files");
        Check(items.Count == 0, $"Clear All on an empty grid cancels the load that is running (items: {items.Count})");

        // A later load works as normal.
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Check(items.Count == files.Count, "adding images after a Clear All works");

        // Grid with images and a second load running (cleared before it has even listed the folder).
        w.AddFiles(new[] { folder });
        w.ClearAllNow(); // straight away, while the folder is still being listed
        Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the second load ends");
        Check(items.Count == 0, $"Clear All during a load leaves the grid empty (items: {items.Count})");
        Check(Get<TextBlock>(w, "statusText").Text == "Cleared.", "and the status isn't overwritten with Added: " + Get<TextBlock>(w, "statusText").Text);
        w.Close();
    }

    // A refresh that arrives while a decode runs (same view) stops the batch, but the decode that was running is
    // kept: no tile is decoded twice. Dropping it made the rerun decode the same photo again.
    static void SharpenKeepsFinishedDecode(List<string> files)
    {
        var perPath = new System.Collections.Concurrent.ConcurrentDictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        MainWindow.SharpenLoad = (path, orientation, width) =>
        {
            perPath.AddOrUpdate(path, 1, (k, n) => n + 1);
            Thread.Sleep(300);
            int w = width == 0 ? 600 : width;
            var bmp = BitmapSource.Create(w, w * 2 / 3, 96, 96, PixelFormats.Bgr24, null, new byte[w * (w * 2 / 3) * 3], w * 3);
            bmp.Freeze();
            return bmp;
        };
        MainWindow win = null;
        try
        {
            win = ShowWindow();
            win.AddFiles(files);
            PumpUntil(() => Get<int>(win, "loading") == 0, 20000);
            Call(win, "SetZoom", 4.0, true);
            Get<System.Windows.Controls.ScrollViewer>(win, "scroller").ScrollToHorizontalOffset(500);
            Pump(100);
            var timer = Get<DispatcherTimer>(win, "sharpenTimer");
            timer.Stop();
            perPath.Clear();
            Call(win, "RefreshSharpness");
            Pump(100); // the first decode is under way
            Call(win, "RefreshSharpness"); // the same view again
            var quiet = DateTime.UtcNow;
            bool settled = PumpUntil(() =>
            {
                if (timer.IsEnabled || Get<bool>(win, "sharpenBusy")) quiet = DateTime.UtcNow;
                return (DateTime.UtcNow - quiet).TotalMilliseconds > 500;
            }, 15000);
            var wanted = Get<Dictionary<ImageItem, int>>(win, "wanted");
            var sharp = Get<Dictionary<ImageItem, BitmapSource>>(win, "sharp");
            Check(settled && wanted.Count > 0, "the zoomed-in view wants sharp tiles and settles");
            Check(perPath.Count > 0 && perPath.Values.All(n => n == 1),
                "a decode that finished while the view refreshed is kept, not decoded again: " +
                string.Join(", ", perPath.Select(kv => Path.GetFileName(kv.Key) + "=" + kv.Value)));
            Check(wanted.All(kv => sharp.ContainsKey(kv.Key)), "and every tile in view has its sharp copy");
        }
        finally
        {
            MainWindow.SharpenLoad = ImageLoader.Load;
            win?.Close();
        }
    }

    // Sharp copies: one worker at a time, however often the view changes.
    static void SharpenWorkers(List<string> files)
    {
        int current = 0, most = 0, calls = 0;
        MainWindow.SharpenLoad = (path, orientation, width) =>
        {
            int now = Interlocked.Increment(ref current);
            int seen;
            while ((seen = Volatile.Read(ref most)) < now && Interlocked.CompareExchange(ref most, now, seen) != seen) { }
            Interlocked.Increment(ref calls);
            Thread.Sleep(300); // a slow decode of a big photo
            Interlocked.Decrement(ref current);
            int w = width == 0 ? 600 : width;
            var bmp = BitmapSource.Create(w, w * 2 / 3, 96, 96, PixelFormats.Bgr24, null, new byte[w * (w * 2 / 3) * 3], w * 3);
            bmp.Freeze();
            return bmp;
        };
        MainWindow win = null;
        try
        {
            win = ShowWindow();
            win.AddFiles(files);
            PumpUntil(() => Get<int>(win, "loading") == 0, 20000);
            var sharp = Get<Dictionary<ImageItem, BitmapSource>>(win, "sharp");
            var timer = Get<DispatcherTimer>(win, "sharpenTimer");
            var scroller = Get<System.Windows.Controls.ScrollViewer>(win, "scroller");

            Call(win, "SetZoom", 4.0, true); // tiles shown bigger than their 512 px previews
            Pump(100);
            // The view changes again and again while a decode is still running.
            for (int k = 0; k < 6; k++)
            {
                scroller.ScrollToHorizontalOffset(k % 2 == 0 ? 0 : 500);
                Pump(50);
                Call(win, "RefreshSharpness");
            }
            // Settled: no timer, no decode running, for a while.
            var quiet = DateTime.UtcNow;
            bool settled = PumpUntil(() =>
            {
                if (timer.IsEnabled || Volatile.Read(ref current) != 0) quiet = DateTime.UtcNow;
                return (DateTime.UtcNow - quiet).TotalMilliseconds > 700;
            }, 15000);
            Check(settled, "the sharpening settles");
            Check(Volatile.Read(ref most) == 1, $"never more than one sharp decode at a time (most at once: {most}, decodes: {calls})");
            var wanted = Get<Dictionary<ImageItem, int>>(win, "wanted");
            Check(wanted.Count > 0, "the zoomed-in view wants sharp tiles");
            Check(sharp.Count > 0 && wanted.All(kv => sharp.TryGetValue(kv.Key, out var b) && b.PixelWidth >= kv.Value),
                $"every tile in view ends up with a sharp copy ({sharp.Count} copies, {wanted.Count} wanted)");
        }
        finally
        {
            MainWindow.SharpenLoad = ImageLoader.Load;
            win?.Close();
        }
    }

    static MainWindow ShowWindow()
    {
        var w = new MainWindow(new Settings())
        {
            WindowStartupLocation = WindowStartupLocation.Manual,
            Left = -30000,
            Top = 0,
            ShowActivated = false,
            ShowInTaskbar = false,
        };
        w.Show();
        Pump(100);
        return w;
    }

    /// <summary>Lets the window's dispatcher run (timers, BeginInvokes, finished awaits) for about this long.</summary>
    static void Pump(int ms)
    {
        var end = DateTime.UtcNow.AddMilliseconds(ms);
        do
        {
            var frame = new DispatcherFrame();
            Dispatcher.CurrentDispatcher.BeginInvoke(DispatcherPriority.ContextIdle, new Action(() => frame.Continue = false));
            Dispatcher.PushFrame(frame);
            Thread.Sleep(5);
        } while (DateTime.UtcNow < end);
    }

    /// <summary>Pumps until the condition holds or the time is up; returns whether it held.</summary>
    static bool PumpUntil(Func<bool> done, int ms)
    {
        var end = DateTime.UtcNow.AddMilliseconds(ms);
        while (!done())
        {
            if (DateTime.UtcNow > end) return false;
            Pump(20);
        }
        return true;
    }

    static T Get<T>(object o, string field) => (T)o.GetType().GetField(field, Private).GetValue(o);
    static object Call(object o, string method, params object[] args) => o.GetType().GetMethod(method, Private).Invoke(o, args);
}
