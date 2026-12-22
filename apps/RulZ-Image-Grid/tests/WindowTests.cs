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
using System.Windows.Controls.Primitives;
using System.Windows.Input;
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
        SwitchLooks(files);
        TypedNumbers(files);
        FitsAHugeGrid(files);
        SmallScreens(files);
        ButtonsAndStatus(dir, files);
        AltGrIsNotCtrl();
        LongMessages();
        PageSizeOnClose();
    }

    // The new look's preview: switching both ways keeps the images, every layout setting, the selection and the
    // zoom; the page size is stored only when it is not 90%; every icon's shape parses.
    static void SwitchLooks(List<string> files)
    {
        foreach (var name in Icons.Shapes.Keys)
        {
            var b = Icons.Geometry(name).Bounds;
            Check(!b.IsEmpty && b.Left >= -0.5 && b.Top >= -0.5 && b.Right <= 24.5 && b.Bottom <= 24.5, $"icon {name} parses inside its 24-unit box ({b})");
        }
        Check(Program.CleanPageSize(50) == 75 && Program.CleanPageSize(93) == 95 && Program.CleanPageSize(200) == 110
            && Program.CleanPageSize(90) == 90, "page sizes are clamped to 75-110% and rounded to 5%");

        var w = ShowWindow();
        var items = Get<List<ImageItem>>(w, "items");
        var S = Get<GridSettings>(w, "S");
        var settings = Get<Settings>(w, "settings");
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Check(w.CurrentLayout is OldLayout && !Theme.NewLook, "the old look is the default");

        w.columnsBox.Value = 2;
        w.bgCombo.SelectedIndex = 3;
        w.textColorCombo.SelectedIndex = 2;
        w.captionsCheck.IsChecked = false;
        w.colLabelsBox.Text = "Left" + Environment.NewLine + "Right";
        Call(w, "Select", 1);
        Call(w, "SetZoom", 0.5, true);
        Pump(100);

        w.SwitchLook(true);
        Pump(200);
        Check(Theme.NewLook && w.CurrentLayout is NewLayout && settings.Get("ui", "") == "new", "Try the new UI switches to the new look and remembers it");
        Check(items.Count == files.Count, "the images stay after the switch");
        Check(w.columnsBox.Value == 2 && S.Columns == 2, "the columns stay");
        Check(w.bgCombo.SelectedIndex == 3 && S.Background == Colors.Black && w.textColorCombo.SelectedIndex == 2, "the background and text colour stay");
        Check(w.captionsCheck.IsChecked == false && !S.ShowCaptions, "the file-name switch stays");
        Check(w.colLabelsBox.Text.Replace("\r", "") == "Left\nRight" && S.ColLabels.Count == 2, "the column labels stay: " + w.colLabelsBox.Text);
        Check(Get<int>(w, "selected") == 1, "the selection stays");
        Check(Math.Abs(Get<double>(w, "zoom") - 0.5) < 1e-9, "the zoom stays");
        var zoomT = Get<ScaleTransform>(w, "zoomT");
        Check(Math.Abs(zoomT.ScaleX - 0.5 / 0.9) < 1e-6, $"100% stays one image pixel per screen pixel at the 90% page size ({zoomT.ScaleX})");
        var scroller = Get<ScrollViewer>(w, "scroller");
        var status = Get<TextBlock>(w, "statusText");
        Check(scroller.IsVisible && status.IsVisible, "the grid and the status line are placed in the new look");
        Check(((FrameworkElement)w.Content).LayoutTransform is ScaleTransform st && Math.Abs(st.ScaleX - 0.9) < 1e-9, "the new look is drawn at 90% by default");

        w.SetPageSize(110);
        Pump(100);
        Check(Math.Abs(Theme.Page - 1.1) < 1e-9 && settings.Get("pageSize", "") == "110", "a page size of 110% is applied and stored");
        Check(Math.Abs(zoomT.ScaleX - 0.5 / 1.1) < 1e-6, "the grid's scale makes up for the page size");
        w.SetPageSize(90);
        Check(!settings.Has("pageSize"), "90% is the default, so it is not stored");

        w.SwitchLook(false);
        Pump(200);
        Check(!Theme.NewLook && w.CurrentLayout is OldLayout && settings.Get("ui", "") == "old", "Back to the old UI switches back and remembers it");
        Check(items.Count == files.Count && w.columnsBox.Value == 2 && w.bgCombo.SelectedIndex == 3, "the images and settings stay on the way back");
        Check(Math.Abs(zoomT.ScaleX - 0.5) < 1e-6, "the old look is drawn at 100%");
        Check(((FrameworkElement)w.Content).LayoutTransform == null || ((FrameworkElement)w.Content).LayoutTransform.Value.IsIdentity, "with no page scaling");
        w.Close();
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

    // A number past the limit means the limit, not the digits typed before it went past ("250" used to leave 25).
    static void TypedNumbers(List<string> files)
    {
        var w = ShowWindow();
        var S = Get<GridSettings>(w, "S");
        foreach (var t in new[] { "2", "25", "250" }) w.columnsBox.Box.Text = t;
        Check(w.columnsBox.Value == 100 && S.Columns == 100, $"250 columns becomes the most there can be, 100 (got {S.Columns})");
        w.paddingBox.Box.Text = "99999999999999";
        Check(S.Padding == 5000, $"a number too long for an integer becomes the limit too (got {S.Padding})");
        w.columnsBox.Box.Text = "";
        w.columnsBox.Box.Text = "0";
        Check(S.Columns == 100, "an empty box or a number under the limit changes nothing");
        w.columnsBox.Box.Text = "4";
        Check(S.Columns == 4, "a number inside the limits is used as typed");

        w.SwitchLook(true); // its message boxes are windows of the app, which a test can close
        var items = files.Take(2).Select(ImageLoader.ReadInfo).ToList();
        var ex = new ExportWindow(w, S.ForExport(2), items) { ShowActivated = false };
        ex.Show();
        Pump(100);
        var box = Get<TextBox>(ex, "scaleBox");
        foreach (var t in new[] { "2", "25", "250" }) box.Text = t;
        Check(Get<double>(ex, "percent") == 200, $"a 250% export scale becomes 200% (got {Get<double>(ex, "percent")})");
        box.Text = "NaN";
        box.Text = "";
        Check(Get<double>(ex, "percent") == 200, "text that is not a number leaves the scale alone");
        // Enter presses Save without the box losing the focus: it must show the scale that is saved.
        items[0].Path += ".gone"; // stops the save at its message, before the Windows save dialog
        string shown = null;
        WithDialog(d => shown = box.Text, () => { Call(ex, "Save"); PumpUntil(() => shown != null, 5000); });
        Check(shown == "200", "saving puts the scale that is used back in the box: " + (shown ?? "no message"));
        ex.Close();
        w.SwitchLook(false);
        w.Close();
    }

    // Fit shows the whole grid even when that takes a zoom under 1%.
    static void FitsAHugeGrid(List<string> files)
    {
        var w = ShowWindow();
        var items = Get<List<ImageItem>>(w, "items");
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        foreach (var it in items) it.PixelH = 60000;
        w.columnsBox.Value = 1;
        Call(w, "Rebuild");
        w.FitNow();
        Pump(100);
        var layout = Get<GridLayout>(w, "layout");
        double shown = layout.Height * Get<ScaleTransform>(w, "zoomT").ScaleY;
        Check(shown <= w.scroller.ActualHeight, $"Fit shows all of a {layout.Height:0} px high grid ({shown:0} px in a view of {w.scroller.ActualHeight:0})");
        Check(Math.Abs(Math.Exp(w.zoomSlider.Value) - Get<double>(w, "zoom")) < 1e-6, "and the slider agrees with the zoom");
        double fit = Get<double>(w, "zoom");
        Call(w, "SetZoom", fit / 2, true);
        Check(Math.Abs(Get<double>(w, "zoom") - fit) < 1e-9, "zooming out stops at the whole grid");
        Call(w, "SetZoom", 0.5, true);
        Check(Math.Abs(Get<double>(w, "zoom") - 0.5) < 1e-9, "and zooming in still works");
        w.Close();
    }

    // Windows open no bigger than the screen has room for, or their bottom buttons are under the taskbar.
    static void SmallScreens(List<string> files)
    {
        var room = SystemParameters.WorkArea;
        var w = ShowWindow();
        Check(w.Width <= room.Width && w.Height <= room.Height, $"the main window fits the screen ({w.Width} x {w.Height} in {room.Width} x {room.Height})");
        w.SwitchLook(true);
        var ex = new ExportWindow(w, new GridSettings(), files.Take(1).Select(ImageLoader.ReadInfo).ToList());
        Check(ex.Width <= room.Width && ex.Height <= room.Height, $"the Export window fits the screen ({ex.Width} x {ex.Height} in {room.Width} x {room.Height})");
        ex.Close();
        w.SwitchLook(false);
        w.Close();
    }

    // The new look's header buttons follow the grid, and the status line follows the selection.
    static void ButtonsAndStatus(string dir, List<string> files)
    {
        var w = ShowWindow();
        w.SwitchLook(true);
        Pump(100);
        var items = Get<List<ImageItem>>(w, "items");
        var remove = Get<Button>(w.CurrentLayout, "removeButton");
        var clear = Get<Button>(w.CurrentLayout, "clearButton");

        Check(!clear.IsEnabled, "Clear all is off while there is nothing to clear");
        w.AddFiles(new[] { Path.Combine(dir, "forty") });
        Check(Get<int>(w, "loading") == 1 && clear.IsEnabled, "Clear all can stop the first load");
        if (clear.IsEnabled) clear.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Check(items.Count == 0 && !clear.IsEnabled, $"and it did ({items.Count} images)");
        w.ClearAllNow();

        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Call(w, "Select", 0);
        Check(remove.IsEnabled && w.statusText.Text.StartsWith("Selected: "), "selecting a tile turns Remove on and names it");
        Call(w, "Select", -1);
        Check(!remove.IsEnabled && !w.statusText.Text.StartsWith("Selected: "), "deselecting it takes both back: " + w.statusText.Text);
        Call(w, "Select", 0);
        w.ClearAllNow();
        Check(!remove.IsEnabled, "Remove is off once the grid is empty");
        Check(w.statusText.Text == "Cleared.", "and the status still says so: " + w.statusText.Text);
        w.SwitchLook(false);
        w.Close();
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    static extern bool SetKeyboardState(byte[] keys);

    // AltGr reaches the app as Ctrl+Alt: typing AltGr+E (the euro sign, or a Polish letter) is not Ctrl+E.
    static void AltGrIsNotCtrl()
    {
        var w = ShowWindow();
        w.SwitchLook(true);
        bool Press(Key key, params int[] held)
        {
            var state = new byte[256];
            foreach (int vk in held) state[vk] = 0x80;
            var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(w), 0, key) { RoutedEvent = Keyboard.PreviewKeyDownEvent };
            // The grid is empty, so Export only says there is nothing to export; WithDialog closes that.
            WithDialog(d => { }, () => { SetKeyboardState(state); w.RaiseEvent(e); });
            SetKeyboardState(new byte[256]);
            return e.Handled;
        }
        const int Ctrl = 0x11, LeftCtrl = 0xA2, Alt = 0x12, RightAlt = 0xA5;
        Check(Press(Key.E, Ctrl, LeftCtrl), "Ctrl+E opens the export");
        Check(!Press(Key.E, Ctrl, LeftCtrl, Alt, RightAlt), "AltGr+E is left to the box being typed in");
        w.SwitchLook(false);
        w.Close();
    }

    // The new look's messages can list fifteen long paths: all of the text can be reached.
    static void LongMessages()
    {
        var w = ShowWindow();
        w.SwitchLook(true);
        string text = string.Join("\n", Enumerable.Range(1, 40).Select(n => "line " + n));
        double shown = 0, needed = 0;
        WithDialog(d =>
        {
            var body = Descendants(d).OfType<TextBlock>().First(t => t.Text == text);
            shown = body.ActualHeight;
            needed = 40 * body.LineHeight;
        }, () => Dialogs.Show(w, "Long", text, MessageBoxButton.OK, MessageBoxImage.Warning));
        Check(needed > 0 && shown >= needed - 1, $"a long message is not cut off ({shown:0} of {needed:0} px)");
        w.SwitchLook(false);
        w.Close();
    }

    // Closing the Settings panel straight after moving the page-size slider still applies it.
    static void PageSizeOnClose()
    {
        var w = ShowWindow();
        w.SwitchLook(true);
        Pump(100);
        Get<Button>(w.CurrentLayout, "settingsButton").RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
        Pump(50);
        var panel = Get<Border>(w.CurrentLayout, "sidePanel");
        Descendants(panel).OfType<Slider>().Single().Value = 100;
        Call(w.CurrentLayout, "ClosePanel", false);
        Pump(700);
        Check(Get<Settings>(w, "settings").Get("pageSize", "") == "100" && Math.Abs(Theme.Page - 1) < 1e-9, $"the page size chosen just before closing is kept ({Theme.Page})");
        w.SetPageSize(90);
        w.SwitchLook(false);
        w.Close();
    }

    /// <summary>Runs something that may open one of the new look's dialogs: looks at the dialog, then closes it.</summary>
    static void WithDialog(Action<Window> look, Action act)
    {
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(100) };
        timer.Tick += (s, e) =>
        {
            foreach (var d in Application.Current.Windows.OfType<NewDialog>().Where(d => d.IsLoaded).ToList())
            {
                try { look(d); }
                finally { d.Close(); }
            }
        };
        timer.Start();
        try { act(); }
        finally { timer.Stop(); }
    }

    static IEnumerable<DependencyObject> Descendants(DependencyObject o)
    {
        for (int i = 0; i < VisualTreeHelper.GetChildrenCount(o); i++)
        {
            var c = VisualTreeHelper.GetChild(o, i);
            yield return c;
            foreach (var d in Descendants(c)) yield return d;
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
