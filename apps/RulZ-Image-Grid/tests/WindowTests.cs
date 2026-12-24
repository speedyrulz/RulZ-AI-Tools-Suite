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

static partial class WindowTests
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
        // Many tests close a window with labels, texts or gaps on it: nobody is there to answer the question about saving.
        usualAsk = MainWindow.AskSave;
        MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;

        var w = ShowWindow();
        Check(w.IsVisible, "the main window opens (off screen)");
        w.Close();

        ClearAllDuringLoad(dir, files);
        SharpenWorkers(files);
        SharpenKeepsFinishedDecode(files);
        SharpenInViewFirst(files);
        SwitchLooks(files);
        TypedNumbers(files);
        FitsAHugeGrid(files);
        SmallScreens(files);
        ButtonsAndStatus(dir, files);
        AltGrIsNotCtrl();
        LongMessages();
        PageSizeOnClose();
        ClearStopsReading(dir);
        LessRebuilding(files);
        KeptHeaders(files);
        ThemeSwaps();
        StartingLook();
        MemoryAfterClearAll(files);
        SharpenChangedFile(dir, files);
        ShowMissingFile(dir, files);
        LockedSettings();
        UndoTests(dir, files);
        SlotTests(dir, files);
        FitWindowTests(dir);
        DetailWindowTests(dir);
        NumbersTests(dir);
        FileTests(dir, files);
        ClipboardWindowTests(dir);
    }

    // Zooming in on an image that was cropped since it was added keeps its small copy instead of a stretched picture.
    static void SharpenChangedFile(string dir, List<string> files)
    {
        string path = Path.Combine(dir, "zoomed.jpg");
        void Write(int width, int height)
        {
            var enc = new JpegBitmapEncoder();
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(width, height, 96, 96, PixelFormats.Bgr24, null, new byte[width * height * 3], width * 3)));
            using (var fs = File.Create(path)) enc.Save(fs);
        }
        Write(1200, 800);
        var w = ShowWindow();
        try
        {
            w.AddFiles(new[] { path });
            PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
            var sharp = Get<Dictionary<int, BitmapSource>>(w, "sharp");
            w.ZoomActualSize();
            Check(PumpUntil(() => sharp.Count == 1, 10000), "100% loads a sharper copy");
            w.FitNow();
            w.ClearAllNow();
            w.AddFiles(new[] { path });
            PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
            Write(1200, 1200);
            w.ZoomActualSize();
            Pump(1500);
            Check(sharp.Count == 0, "a cropped file is not stretched over its tile");
        }
        finally { w.Close(); File.Delete(path); }
    }

    // Show in File Explorer on a file that is gone says so, instead of opening some other folder.
    static void ShowMissingFile(string dir, List<string> files)
    {
        var w = ShowWindow();
        w.SwitchLook(true);
        string said = null, gone = Path.Combine(dir, "gone away.jpg");
        var show = typeof(MainWindow).GetMethod("ShowInExplorer", Private);
        Check(show != null, "Show in File Explorer looks for the file first");
        if (show != null)
            WithDialog(d => said = string.Join(" ", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () =>
            {
                show.Invoke(w, new object[] { gone });
                PumpUntil(() => said != null, 5000);
            });
        Check(said != null && said.Contains("gone away.jpg"), "a file that is gone is reported: " + (said ?? "nothing said"));
        w.SwitchLook(false);
        w.Close();
    }

    // A settings file another program holds for a moment as the app starts is not taken for a first run.
    static void LockedSettings()
    {
        var s = new Settings();
        s.Set("theme", "light");
        s.Set("ui", "new");
        s.Save();
        string file = Path.Combine(Settings.Folder, "settings.ini");
        Check(File.Exists(file), "the test's settings are saved");
        var held = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.None);
        var release = new Thread(() => { Thread.Sleep(150); held.Dispose(); });
        release.Start();
        var read = Settings.Load();
        release.Join();
        Check(read.Get("theme", "") == "light" && read.Get("ui", "") == "new", "settings locked for a moment are still read");
        File.Delete(file);
    }

    // The memory of removed images is given back soon, though the app then sits idle and never collects garbage itself.
    static void MemoryAfterClearAll(List<string> files)
    {
        var win = ShowWindow();
        try
        {
            win.AddFiles(files);
            PumpUntil(() => Get<int>(win, "loading") == 0, 20000);
            var thumbs = Thumbs(win);
            Check(thumbs.Count == files.Count && thumbs.All(t => t.IsAlive), "the grid holds its images");
            // These few are too small to be worth a collection: as if a lot had been let go of before them.
            typeof(MainWindow).GetField("letGo", Private).SetValue(win, MainWindow.GiveBackBytes);
            Call(win, "ClearAllNow");
            Check(PumpUntil(() => thumbs.All(t => !t.IsAlive), 5000), $"Clear All gives the images' memory back ({thumbs.Count(t => t.IsAlive)} kept)");
            Check(Get<long>(win, "letGo") == 0, "and the count starts again");
        }
        finally { win.Close(); }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)] // so no local here keeps an image alive
    static List<WeakReference> Thumbs(MainWindow win) =>
        Get<Dictionary<int, BitmapSource>>(win, "thumbs").Values.Select(t => new WeakReference(t)).ToList();

    // Starting in a look loads that look only: its styles and its colours, one change of the app's resources each.
    static void StartingLook()
    {
        var app = Application.Current;
        int changes = 0;
        System.Collections.Specialized.NotifyCollectionChangedEventHandler count = (s, e) => changes++;
        var merged = (System.Collections.Specialized.INotifyCollectionChanged)app.Resources.MergedDictionaries;
        Settings With(string ui, string theme)
        {
            var s = new Settings();
            if (ui != null) s.Set("ui", ui);
            if (theme != null) s.Set("theme", theme);
            return s;
        }
        merged.CollectionChanged += count;
        try
        {
            foreach (bool light in new[] { false, true })
            {
                string name = light ? "light" : "dark";
                Theme.Init(app, Palette.Dark); // the old look, as the app's own defaults are
                changes = 0;
                Program.StartLook(app, With("new", name), null);
                Check(changes == 2, $"starting in the new look ({name}) doesn't load the old one first ({changes} resource changes, 2 needed)");
                Check(Theme.NewLook && Theme.Current == (light ? NewPalettes.Light : NewPalettes.Dark) && app.TryFindResource("RailButton") != null,
                    $"and starts in the new look's {name} colours and styles");

                changes = 0;
                Program.StartLook(app, With(light ? "old" : null, name), null);
                Check(changes == 2 && !Theme.NewLook && Theme.Current == (light ? Palette.Light : Palette.Dark) && app.TryFindResource("RailButton") == null,
                    $"starting in the old look ({name}) loads just that ({changes} resource changes)");
            }

            // A first run asks in the old look, whatever the settings say, then starts in the look they name.
            var first = With("new", null);
            bool askedInOld = false;
            Program.StartLook(app, first, () => { askedInOld = !Theme.NewLook && app.TryFindResource("RailButton") == null; return Palette.Light; });
            Check(askedInOld, "the first-run question is asked in the old look");
            Check(Theme.NewLook && Theme.Current == NewPalettes.Light && first.Get("theme", "") == "light", "and its answer is used and remembered in the new look");
        }
        finally
        {
            merged.CollectionChanged -= count;
            Theme.Init(app, Palette.Dark);
        }
    }

    // Clear All stops the reading itself: the files not read yet stay unread instead of being decoded and dropped.
    static void ClearStopsReading(string dir)
    {
        int read = 0;
        ImageLoader.ReadOne = path => { Interlocked.Increment(ref read); Thread.Sleep(50); return ImageLoader.ReadInfo(path); };
        var w = ShowWindow();
        try
        {
            w.AddFiles(new[] { Path.Combine(dir, "forty") }); // 80 images
            Check(PumpUntil(() => Volatile.Read(ref read) > 0, 20000), "the slow load starts reading");
            w.ClearAllNow();
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the cleared load ends");
            Check(read < 40, $"Clear All leaves the rest of the images unread ({read} of 80 read)");
            Check(Get<List<Cell>>(w, "cells").Count == 0 && w.statusText.Text == "Cleared.", "and adds none of those it had read");
        }
        finally { ImageLoader.ReadOne = ImageLoader.ReadInfo; w.Close(); }
    }

    // A change redraws only what it affects, and what is kept shows the same as a grid built from nothing.
    static void LessRebuilding(List<string> files)
    {
        var w = ShowWindow();
        var cells = Get<List<Cell>>(w, "cells");
        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs");
        var tiles = Get<List<Image>>(w, "tileImages");
        var canvas = Get<Canvas>(w, "canvas");
        CaptionLayer Captions() => canvas.Children.OfType<CaptionLayer>().Single();
        TextBlock Header(int c) => canvas.Children.OfType<TextBlock>().ElementAt(c); // the column headers come first
        string Info() => Get<TextBlock>(w.CurrentLayout, "infoText").Text;
        void SameAsFresh(string what)
        {
            var layout = Get<GridLayout>(w, "layout");
            bool ok = tiles.Count == cells.Count && canvas.Children.OfType<Image>().SequenceEqual(tiles);
            for (int i = 0; ok && i < cells.Count; i++)
            {
                var r = layout.ImageRect(i, cells[i].Image.PixelW, cells[i].Image.PixelH);
                ok = tiles[i].Source == thumbs[cells[i].Id] && tiles[i].Opacity == 1 && tiles[i].Width == r.Width && tiles[i].Height == r.Height
                    && Canvas.GetLeft(tiles[i]) == r.X && Canvas.GetTop(tiles[i]) == r.Y;
            }
            Check(ok, "every tile shows its own image in its own place after " + what);
        }
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Pump(50);

        // Typing a column label changes that header only.
        var names = Captions();
        string before = Info();
        w.colLabelsBox.Text = "Left";
        Pump(50);
        Check(Captions() == names, "typing a column label doesn't rebuild the tiles and file names");
        Check(Header(0).Text == "Left" && Header(0).Opacity == 1 && Header(0).FontStyle == FontStyles.Normal, "the header shows the label");
        Check(Header(1).Text == "Column 2" && Header(1).Opacity < 1 && Header(1).FontStyle == FontStyles.Italic, "the others keep their placeholders");
        string typed = Info();
        Check(typed != before, "the saved size now has room for the labels");
        Call(w, "Rebuild");
        Check(Info() == typed && Header(0).Text == "Left", "a full rebuild shows the same");
        w.colLabelsBox.Text = "";
        Pump(50);
        Check(Header(0).Text == "Column 1" && Header(0).Opacity < 1 && Header(0).FontStyle == FontStyles.Italic && Info() == before, "deleting the label brings the placeholder back");
        w.columnsBox.Value = 2;
        w.colLabelsBox.Text = "A" + Environment.NewLine + "B"; // while a rebuild is waiting
        Pump(50);
        Check(Header(0).Text == "A" && Header(1).Text == "B", "a label typed while a rebuild waits is shown too");
        w.colLabelsCheck.IsChecked = false;
        w.colLabelsBox.Text = "C";
        Pump(50);
        w.colLabelsCheck.IsChecked = true;
        Pump(50);
        Check(Header(0).Text == "C", "a label typed while the labels are off is there when they come back");

        // Other changes keep the picture elements.
        var first = tiles[0];
        w.paddingBox.Value += 10;
        Pump(50);
        Check(tiles[0] == first, "a new padding moves the tiles instead of making them again");
        SameAsFresh("a new padding");
        cells.Reverse();
        Call(w, "Rebuild");
        SameAsFresh("a new order");
        Call(w, "Select", 2);
        w.RemoveSelected();
        SameAsFresh("removing an image");
        w.AddFiles(files.Take(2), 1);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        SameAsFresh("adding images");

        // Esc during a drag puts everything back without a rebuild.
        Call(w, "Select", 1);
        names = Captions();
        typeof(MainWindow).GetField("dragIndex", Private).SetValue(w, 1);
        Call(w, "BeginDrag");
        int during = canvas.Children.Count;
        Check(tiles[1].Opacity < 1, "a dragged tile is dimmed");
        w.RaiseEvent(new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(w), 0, Key.Escape) { RoutedEvent = Keyboard.PreviewKeyDownEvent });
        Check(Captions() == names, "Esc during a drag doesn't rebuild the grid");
        Check(canvas.Children.Count == during - 2 && !Get<bool>(w, "dragging") && Get<int>(w, "dragIndex") == -1, "the drag's picture and marker are gone");
        Check(Get<System.Windows.Shapes.Rectangle>(w, "selRect").Visibility == Visibility.Visible, "the selection outline is back");
        SameAsFresh("a cancelled drag");

        w.ClearAllNow();
        Check(canvas.Children.Count == 0 && tiles.Count == 0, "Clear All leaves no picture elements behind");
        w.Close();
    }

    // Each change of the app's resources makes WPF restyle every open window, so a switch makes as few as it can.
    static void ThemeSwaps()
    {
        var w = ShowWindow();
        int changes = 0;
        System.Collections.Specialized.NotifyCollectionChangedEventHandler count = (s, e) => changes++;
        var merged = (System.Collections.Specialized.INotifyCollectionChanged)Application.Current.Resources.MergedDictionaries;
        merged.CollectionChanged += count;
        try
        {
            w.SetLightMode(true);
            Check(changes == 1, $"switching to light restyles the windows once (was {changes})");
            Check(((SolidColorBrush)w.Background).Color == Palette.Light.Back, "and shows the light colours");
            changes = 0;
            var old = Get<Image>(w.CurrentLayout, "logoImage");
            var logo = old.Source;
            w.SwitchLook(true);
            Check(changes == 2, $"switching the look changes the styles and the colours once each (was {changes})");
            Check(old.Source == logo, "the outgoing look doesn't load a logo for the new one");
            Check(((SolidColorBrush)w.Background).Color == NewPalettes.Light.Back && w.TryFindResource("RailButton") != null, "and shows the new look's styles and colours");
            Check(Application.Current.Resources.MergedDictionaries.Count == 2, "no old dictionary is left behind");
            Pump(50);
            Get<Button>(w.CurrentLayout, "settingsButton").RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            Check(Get<CheckBox>(w.CurrentLayout, "settingsLight") != null, "the Settings panel has its switch");
            Call(w.CurrentLayout, "ClosePanel", false);
            Check(Get<CheckBox>(w.CurrentLayout, "settingsLight") == null, "a closed Settings panel is let go");
            w.SetLightMode(false);
            w.SwitchLook(false);
        }
        finally { merged.CollectionChanged -= count; w.Close(); }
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
        var cells = Get<List<Cell>>(w, "cells");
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
        Check(cells.Count == files.Count, "the images stay after the switch");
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
        Check(cells.Count == files.Count && w.columnsBox.Value == 2 && w.bgCombo.SelectedIndex == 3, "the images and settings stay on the way back");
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
        var cells = Get<List<Cell>>(w, "cells");

        // Grid still empty (the first load is running): Clear All needs no confirmation and still stops the load.
        // Cleared just as the files have been read, before they are added (the case that failed).
        int cleared = 0;
        MainWindow.AfterFilesRead = () => { if (cleared++ == 0) { Check(cells.Count == 0 && Get<int>(w, "loading") == 1, "the load is under way, grid empty"); Call(w, "ClearAll"); } };
        try
        {
            w.AddFiles(new[] { folder });
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the load ends");
        }
        finally { MainWindow.AfterFilesRead = null; }
        Check(cleared == 1, "the load got as far as reading its files");
        Check(cells.Count == 0, $"Clear All on an empty grid cancels the load that is running (items: {cells.Count})");

        // A later load works as normal.
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Check(cells.Count == files.Count, "adding images after a Clear All works");

        // Grid with images and a second load running (cleared before it has even listed the folder).
        w.AddFiles(new[] { folder });
        w.ClearAllNow(); // straight away, while the folder is still being listed
        Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the second load ends");
        Check(cells.Count == 0, $"Clear All during a load leaves the grid empty (items: {cells.Count})");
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
            var wanted = Get<Dictionary<int, int>>(win, "wanted");
            var sharp = Get<Dictionary<int, BitmapSource>>(win, "sharp");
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
            var sharp = Get<Dictionary<int, BitmapSource>>(win, "sharp");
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
            var wanted = Get<Dictionary<int, int>>(win, "wanted");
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

    // The tiles in view are sharpened before the ones just outside it.
    static void SharpenInViewFirst(List<string> files)
    {
        var order = new List<string>();
        var win = ShowWindow();
        try
        {
            var S = Get<GridSettings>(win, "S");
            S.Columns = 1;
            win.AddFiles(files);
            PumpUntil(() => Get<int>(win, "loading") == 0, 20000);
            var scroller = Get<ScrollViewer>(win, "scroller");
            var timer = Get<DispatcherTimer>(win, "sharpenTimer");
            Call(win, "SetZoom", 2.0, true);
            win.UpdateLayout();
            var layout = Get<GridLayout>(win, "layout");
            scroller.ScrollToVerticalOffset((layout.RowY(4) - 10) * 2); // the fourth image ends just above the view
            win.UpdateLayout();
            Call(win, "RefreshSharpness");
            PumpUntil(() => !Get<bool>(win, "sharpenBusy") && !timer.IsEnabled, 10000);
            Get<Dictionary<int, BitmapSource>>(win, "sharp").Clear();
            MainWindow.SharpenLoad = (path, orientation, width) =>
            {
                lock (order) order.Add(path);
                return ImageLoader.Load(path, orientation, width);
            };
            Call(win, "RefreshSharpness");
            PumpUntil(() => !Get<bool>(win, "sharpenBusy"), 10000);
            var view = scroller.TransformToDescendant(Get<Canvas>(win, "canvas")).TransformBounds(new Rect(0, 0, scroller.ViewportWidth, scroller.ViewportHeight));
            var cells = Get<List<Cell>>(win, "cells");
            var seen = order.Select(p => layout.ImageRect(cells.FindIndex(c => c.Image.Path == p), 600, 400).IntersectsWith(view)).ToList();
            Check(seen.Contains(true) && seen.Contains(false), "the view has tiles in it and tiles just outside it: " + string.Join(", ", seen));
            Check(seen.SequenceEqual(seen.OrderByDescending(x => x)), "the tiles in view are sharpened first: " + string.Join(", ", seen));
        }
        finally
        {
            MainWindow.SharpenLoad = ImageLoader.Load;
            win.Close();
        }
    }

    // Row and column headers are kept by a rebuild, and end up as new ones would; so does the size shown for the saved image.
    static void KeptHeaders(List<string> files)
    {
        var w = ShowWindow();
        var S = Get<GridSettings>(w, "S");
        var cells = Get<List<Cell>>(w, "cells");
        var canvas = Get<Canvas>(w, "canvas");
        S.UserSized = true; // or adding images picks the sizes
        Insert(w, files.Select(ImageLoader.ReadInfo));
        string State(MainWindow m) => string.Join("\n", Get<Canvas>(m, "canvas").Children.OfType<TextBlock>().Select(t => string.Join("|",
            t.Text, t.ToolTip, t.Width, t.Height, Canvas.GetLeft(t), Canvas.GetTop(t), t.FontSize, t.FontStyle, t.Opacity, t.Foreground, t.TextAlignment)));
        void Same(string what)
        {
            Call(w, "Rebuild");
            // the same grid in a window that never had another one
            var fresh = ShowWindow();
            var F = Get<GridSettings>(fresh, "S");
            foreach (var f in typeof(GridSettings).GetFields()) f.SetValue(F, f.GetValue(S));
            Insert(fresh, (List<ImageItem>)Call(w, "ItemsToDraw"));
            Call(fresh, "Rebuild");
            Check(State(w) == State(fresh), "the headers are right after " + what);
            fresh.Close();
            var saved = GridLayout.Compute(S.ForExport(cells.Count), cells);
            string size = $"{Math.Round(saved.Width):N0} × {Math.Round(saved.Height):N0} px";
            string info = Get<TextBlock>(w.CurrentLayout, "infoText").Text;
            Check(info.EndsWith(size), $"and so is the saved size after {what} ({size}): {info}");
            var kids = canvas.Children.Cast<UIElement>().Take(cells.Count).ToList();
            Check(kids.All(k => k is Image) && kids.SequenceEqual(Get<List<Image>>(w, "tileImages")), "and the pictures come first");
        }
        Same("the first rebuild");
        var first = canvas.Children.OfType<TextBlock>().ToList();
        Same("another rebuild");
        Check(canvas.Children.OfType<TextBlock>().SequenceEqual(first), "a rebuild keeps the headers it has");
        S.RowLabels = new List<string> { "one", "", "a much longer row label" };
        Same("typing row labels");
        S.Columns = 2;
        Same("fewer columns, more rows");
        S.ColLabels = new List<string> { "", "B" };
        S.LabelFont = 41;
        S.Background = Colors.Black;
        Same("a column label, another size and colour");
        S.Columns = 5;
        S.Padding = 33;
        Same("more columns, fewer rows");
        S.RowLabels = new List<string> { "", "", "", "past the end" };
        Same("a row label past the grid's end");
        S.ShowColLabels = false;
        Same("column labels off");
        S.ShowRowLabels = false;
        S.ShowColLabels = true;
        cells.RemoveRange(2, 3);
        Same("row labels off and images removed");
        S.ShowRowLabels = true;
        S.ShowCaptions = false;
        Insert(w, files.Select(ImageLoader.ReadInfo));
        Same("row labels back and images added");
        w.Close();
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
        var cells = Get<List<Cell>>(w, "cells");
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        var high = (List<ImageItem>)Call(w, "ItemsToDraw");
        foreach (var it in high) it.PixelH = 60000;
        Get<GridSettings>(w, "S").UserSized = true; // the sizes stay as they were for the real images
        cells.Clear();
        Insert(w, high);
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
        var cells = Get<List<Cell>>(w, "cells");
        var remove = Get<Button>(w.CurrentLayout, "removeButton");
        var clear = Get<Button>(w.CurrentLayout, "clearButton");

        Check(!clear.IsEnabled, "Clear all is off while there is nothing to clear");
        w.AddFiles(new[] { Path.Combine(dir, "forty") });
        Check(Get<int>(w, "loading") == 1 && clear.IsEnabled, "Clear all can stop the first load");
        if (clear.IsEnabled) clear.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Check(cells.Count == 0 && !clear.IsEnabled, $"and it did ({cells.Count} images)");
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
        bool? cut = null;
        WithDialog(d =>
        {
            var body = Descendants(d).OfType<TextBlock>().First(t => t.Text == text);
            cut = LayoutInformation.GetLayoutClip(body) != null; // ActualHeight counts the part that is cut off too
        }, () => Dialogs.Show(w, "Long", text, MessageBoxButton.OK, MessageBoxImage.Warning));
        Check(cut == false, "a long message is not cut off");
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

    static MainWindow ShowWindow(Settings settings = null)
    {
        var w = new MainWindow(settings ?? new Settings())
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

    /// <summary>Puts images that were read elsewhere at the end of the grid.</summary>
    static void Insert(MainWindow w, IEnumerable<ImageItem> images) =>
        Call(w, "InsertImages", Get<List<Cell>>(w, "cells").Count, images.ToList());

    static T Get<T>(object o, string field) => (T)o.GetType().GetField(field, Private).GetValue(o);
    static object Call(object o, string method, params object[] args) => o.GetType().GetMethod(method, Private).Invoke(o, args);
}
