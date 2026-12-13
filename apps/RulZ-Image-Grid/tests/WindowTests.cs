// Tests that need the main window: it is shown off screen and driven by calling its handlers, the way a click or
// key press would. Run from ImageGridTests.Main (.\build.ps1 -Test).
using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Windows;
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
