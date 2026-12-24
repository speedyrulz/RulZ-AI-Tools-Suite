// Window tests for 1.14.0: marking a detail, and how it is shown, in both looks.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static partial class WindowTests
{
    const string MarkItem = "Mark a detail…", ClearItem = "Clear detail";

    static void DetailWindowTests(string dir)
    {
        string folder = Path.Combine(dir, "detailwindow");
        var files = new List<string>();
        foreach (var (name, w, h) in new[] { ("a", 400, 100), ("b", 400, 100), ("c", 300, 400), ("d", 200, 50) })
            files.Add(FitTests.Picture(folder, name + ".png", w, h, FitTests.Pattern));
        foreach (bool newLook in new[] { false, true })
        {
            DetailControls(files, newLook);
            BoxInTheWindow(files, newLook);
            MixedShapes(folder, files, newLook);
            DetailThatFailsToLoad(files, newLook);
        }
        MarkedWhileLoading(files);
        DetailOnScreen(files);
        OutlineOnScreen(files);
        DraggingWithDetails(files);
        GoneWithTheImages(files);
        NothingToMarkOn(folder, files);
        SharpDetails(folder);
        SharpDetailsLimit(folder);
        DetailInGridFiles(folder, files);
        DetailOptionsRemembered(files);
        Directory.Delete(folder, true); // fails if an image was left open
    }

    static ContextMenu MenuOf(MainWindow w, int i) => (ContextMenu)Call(w, "TileMenu", Cells(w)[i]);

    /// <summary>Picks "Mark a detail…" for an image, and answers the window that opens. It is cancelled if it is still open then.</summary>
    /// <param name="loaded">Wait until the image itself is there, or its message.</param>
    static int MarkWindow(MainWindow w, int i, Action<DetailWindow> answer, bool loaded = true)
    {
        int opened = 0;
        var preview = Get<Dictionary<int, BitmapSource>>(w, "thumbs")[Cells(w)[i].Id];
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(20) };
        timer.Tick += (s, e) =>
        {
            var d = Application.Current.Windows.OfType<DetailWindow>().FirstOrDefault(x => x.IsLoaded);
            if (d == null) return;
            timer.Stop(); // the answer can pump messages itself
            opened++;
            try
            {
                if (loaded) Check(PumpUntil(() => d.surface.Picture != preview, 20000), "the image is loaded, or can't be");
                answer(d);
            }
            finally { if (d.IsVisible) d.Close(); }
        };
        timer.Start();
        try { Click(MenuOf(w, i), MarkItem); }
        finally { timer.Stop(); }
        return opened;
    }

    /// <summary>Marks a detail on an image, all the way to the grid.</summary>
    static void Mark(MainWindow w, int i, Action<DetailWindow> draw)
    {
        int opened = MarkWindow(w, i, d =>
        {
            draw(d);
            Check(d.okButton.IsEnabled, "Show detail is on: " + d.areaText.Text);
            Press(d.okButton);
            Check(!d.IsVisible, "and closes the window");
        });
        Check(opened == 1, $"the window opens ({opened})");
    }

    static void Press(Button b) => b.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));

    /// <summary>Where a point of the image is in the window.</summary>
    static Point OnScreen(DetailWindow d, double x, double y)
    {
        var (at, scale) = d.surface.View();
        return new Point(at.X + x * scale, at.Y + y * scale);
    }

    /// <summary>What the mouse handlers do when it is pressed at one place of the image, moved to another and let go.</summary>
    static void Drag(DetailWindow d, Point from, Point to)
    {
        d.surface.Press(OnScreen(d, from.X, from.Y));
        d.surface.DragTo(OnScreen(d, (from.X + to.X) / 2, (from.Y + to.Y) / 2));
        d.surface.DragTo(OnScreen(d, to.X, to.Y));
        d.surface.Release();
    }

    /// <summary>Draws a box of exactly these pixels.</summary>
    static void Drag(DetailWindow d, int x, int y, int width, int height) => Drag(d, new Point(x + 0.25, y + 0.25), new Point(x + width - 0.25, y + height - 0.25));

    // From marking to clearing, with every step undone and redone.
    static void DetailControls(List<string> files, bool newLook)
    {
        string look = newLook ? "new look" : "old look", wrong;
        var w = ShowWindow();
        w.SwitchLook(newLook);
        w.AddFiles(files);
        Check(Loaded(w), "the images are added");
        w.columnsBox.Value = 2;
        Pump(50);
        string Info() => Get<TextBlock>(w.CurrentLayout, newLook ? "lineText" : "infoText").Text;
        GridLayout Layout() => Get<GridLayout>(w, "layout");
        void InfoSays(string tiles, string when)
        {
            var saved = GridLayout.Compute(Now(w).ForExport(Cells(w).Count), Cells(w));
            string size = $"{Math.Round(saved.Width):N0} × {Math.Round(saved.Height):N0} px";
            Check(Info().Contains(tiles) && Info().Contains(size), $"{look}, {when}: the info says {tiles} and {size}: {Info()}");
        }

        Check(w.detailCombo.Parent != null && w.detailOutlineCheck.Parent != null && w.clearDetailButton.Parent != null, "the options are in the " + look);
        Check(AutomationProperties.GetName(w.detailCombo) == "Detail" && (string)w.detailOutlineCheck.Content == "Red outline on the whole image" && (string)w.clearDetailButton.Content == ClearItem, "with names for a screen reader");
        Check(w.detailCombo.Items.Cast<string>().SequenceEqual(new[] { "Under each image", "Instead of the image" }) && w.detailCombo.SelectedIndex == 0 && w.detailOutlineCheck.IsChecked == true, "under each image and with an outline at first");
        Check(!w.detailCombo.IsEnabled && !w.detailOutlineCheck.IsEnabled && !w.clearDetailButton.IsEnabled, look + ": all off without a detail");
        Check(new FrameworkElement[] { w.detailCombo, w.detailOutlineCheck, w.clearDetailButton }.All(c => ((string)c.ToolTip).Contains("Right-click an image") && ToolTipService.GetShowOnDisabled(c)), "and saying how to get one");
        Check(Descendants(w).OfType<TextBlock>().Count(t => t.Text == MainWindow.DetailHint) <= 1, "the hint is there once at most");
        Check(Headers(MenuOf(w, 0)).Last() == MarkItem && !Headers(MenuOf(w, 0)).Contains(ClearItem), look + ": the menu has it: " + string.Join(", ", Headers(MenuOf(w, 0))));

        // Cancelled, in both ways, and without a box.
        string start = Shown(w), undo = UndoName(w);
        Check(MarkWindow(w, 1, d => { Drag(d, 10, 10, 50, 50); d.insteadRadio.IsChecked = true; Press(d.cancelButton); Check(!d.IsVisible, "Cancel closes the window"); }) == 1, "the window opens");
        Check(MarkWindow(w, 1, d => { Drag(d, 10, 10, 50, 50); d.Close(); }) == 1 && Shown(w) == start && UndoName(w) == undo && !w.detailCombo.IsEnabled, look + ": cancelled, nothing changes");

        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs").ToDictionary(t => t.Key, t => t.Value);
        var elements = Get<List<Image>>(w, "tileImages").ToList();
        Mark(w, 1, d => Drag(d, 100, 10, 160, 80));
        Pump(50);
        Check(Now(w).Detail == new Rect(0.25, 0.1, 0.4, 0.8) && !Now(w).DetailInstead && Now(w).DetailOutline && UndoName(w) == "marking a detail", $"{look}: the marked area, in shares ({Now(w).Detail}, {UndoName(w)})");
        Check(Layout().DetailUnder && Layout().Parts(0, 400, 100)[1].Area == new Int32Rect(100, 10, 160, 80) && Layout().Parts(2, 300, 400)[1].Area == new Int32Rect(75, 40, 120, 320) && Layout().Parts(3, 200, 50)[1].Area == new Int32Rect(50, 5, 80, 40), "is the same area of every image");
        Check(InStep(w, out wrong), $"{look}: every tile shows both (not: {wrong})");
        Check(Get<Dictionary<int, BitmapSource>>(w, "thumbs").All(t => thumbs[t.Key] == t.Value) && Get<List<Image>>(w, "tileImages").SequenceEqual(elements), "no preview is loaded again, and the picture elements stay");
        InfoSays($"400 × {Layout().RowHeight(0):N0} px", "with details");
        Check(Status(w).Contains("detail"), "the status says what happened: " + Status(w));
        Check(w.detailCombo.IsEnabled && w.detailOutlineCheck.IsEnabled && w.clearDetailButton.IsEnabled && w.detailCombo.ToolTip == null, look + ": the options are on");
        Check(Headers(MenuOf(w, 0)).Skip(Headers(MenuOf(w, 0)).Count - 2).SequenceEqual(new[] { MarkItem, ClearItem }), "and it can be cleared in the menu");
        string marked = Shown(w);

        // Its options, each a step.
        w.detailOutlineCheck.IsChecked = false;
        Pump(50);
        Check(!Now(w).DetailOutline && UndoName(w) == "red outline" && Get<object>(w, "outlineLayer") == null && InStep(w, out wrong), look + ": without the outline");
        w.detailCombo.SelectedIndex = 1;
        Pump(50);
        Check(Now(w).DetailInstead && UndoName(w) == "place of the detail" && Get<List<Image>>(w, "detailImages").Count == 0 && Get<List<Image>>(w, "tileImages").SequenceEqual(elements) && InStep(w, out wrong), look + ": instead of the image");
        Check(!w.detailOutlineCheck.IsEnabled && (string)w.detailOutlineCheck.ToolTip == MainWindow.NoOutlineWhy, "there is no image for an outline then, and it says so");
        InfoSays($"400 × {Layout().RowHeight(0):N0} px", "with only details");
        w.rowHeightCombo.SelectedIndex = 1;
        Pump(50);
        Check(Layout().LowestRowHeight < Layout().HighestRowHeight, "the rows fit the details");
        InfoSays($"400 px wide, {Layout().LowestRowHeight:N0} to {Layout().HighestRowHeight:N0} px high", "with only details, fitting each row");
        w.Undo();
        w.Undo();
        w.Undo();
        Pump(50);
        Check(Shown(w) == marked && w.detailCombo.SelectedIndex == 0 && w.detailOutlineCheck.IsChecked == true && w.detailOutlineCheck.IsEnabled && InStep(w, out wrong), look + ": undone, one by one");
        w.Undo();
        Pump(50);
        Check(Shown(w) == start && !w.detailCombo.IsEnabled && Get<List<Image>>(w, "detailImages").Count == 0 && InStep(w, out wrong), look + ": the marking was one step");
        for (int i = 0; i < 3; i++) w.Redo();
        Pump(50);
        Check(Now(w).Detail == new Rect(0.25, 0.1, 0.4, 0.8) && Now(w).DetailInstead && !Now(w).DetailOutline && InStep(w, out wrong), look + ": all come back");

        // The other look starts with them.
        w.SwitchLook(!newLook);
        Pump(100);
        Check(w.detailCombo.IsEnabled && w.detailCombo.SelectedIndex == 1 && w.detailOutlineCheck.IsChecked == false && !w.detailOutlineCheck.IsEnabled && w.clearDetailButton.IsEnabled, "the other look shows the same choices");
        w.SwitchLook(newLook);
        Pump(100);

        // Marking again starts from what there is; accepted as it is, it changes nothing, also on an image of another size.
        string now = Shown(w);
        undo = UndoName(w);
        foreach (int i in new[] { 1, 2, 3 })
            Mark(w, i, d =>
            {
                var record = Cells(w)[i].Image;
                Check(d.surface.Box.Area == DetailArea.In(Now(w).Detail.Value, record.PixelW, record.PixelH), $"the box starts where the detail is ({d.surface.Box.Area})");
                Check(d.insteadRadio.IsChecked == true && d.outlineCheck.IsChecked == false && !d.outlineCheck.IsEnabled, "with the choices as they are");
            });
        Check(Shown(w) == now && UndoName(w) == undo, look + ": accepted as it was, nothing changes");
        Mark(w, 1, d => { d.underRadio.IsChecked = true; d.outlineCheck.IsChecked = true; d.surface.Arrow(Key.Right, ModifierKeys.None); });
        Pump(50);
        Check(Now(w).Detail == new Rect(101 / 400.0, 0.1, 0.4, 0.8) && !Now(w).DetailInstead && Now(w).DetailOutline && w.detailCombo.SelectedIndex == 0 && w.detailOutlineCheck.IsChecked == true && InStep(w, out wrong), look + ": all of it can be changed there");
        w.Undo();
        Check(Shown(w) == now && w.detailCombo.SelectedIndex == 1, "in one step");
        w.Redo();
        Pump(50);

        // Cleared from the menu and from the panel.
        marked = Shown(w);
        foreach (string from in new[] { "menu", "panel" })
        {
            if (from == "menu") Click(MenuOf(w, 0), ClearItem);
            else Press(w.clearDetailButton);
            Pump(50);
            Check(Now(w).Detail == null && UndoName(w) == "clearing the detail" && !w.clearDetailButton.IsEnabled && !Headers(MenuOf(w, 0)).Contains(ClearItem) && Layout().RowHeight(0) == 400 && InStep(w, out wrong), $"{look}: cleared from the {from}");
            w.Undo();
            Pump(50);
            Check(Shown(w) == marked && w.clearDetailButton.IsEnabled && InStep(w, out wrong), "and back in one step");
        }
        w.SwitchLook(false);
        w.Close();
    }

    // The window itself: its box follows the mouse and the keyboard, and what it says follows the box.
    static void BoxInTheWindow(List<string> files, bool newLook)
    {
        string look = newLook ? "new look" : "old look";
        var w = ShowWindow();
        w.SwitchLook(newLook);
        Insert(w, Read(new[] { files[2] })); // 300 x 400
        MarkWindow(w, 0, d =>
        {
            var box = d.surface.Box;
            Check(d.Title == "Mark a detail" && d.Owner == w && d.okButton.IsDefault && d.cancelButton.IsCancel && !d.ShowInTaskbar, look + ": a window of the app, with Enter and Esc");
            Check((string)d.okButton.Content == "Show detail" && (string)d.cancelButton.Content == "Cancel" && ((Panel)d.okButton.Parent).Children.IndexOf(d.okButton) == 0, "and its buttons");
            Check(AutomationProperties.GetName(d.surface) != "" && d.surface.Focusable, "the image has a name and takes the keyboard");
            Check(Descendants(d).OfType<Button>().Count(b => b.Style == d.okButton.Style) == 1, "one main button");
            var work = Theme.RoomFor(w);
            Check(d.Width <= work.Width && d.Height <= work.Height, $"it fits the screen ({d.Width} x {d.Height} on {work.Width} x {work.Height})");
            var (at, scale) = d.surface.View();
            Check(at.Left >= 0 && at.Top >= 0 && at.Right <= d.surface.ActualWidth && at.Bottom <= d.surface.ActualHeight && Math.Abs(at.Width * 4 - at.Height * 3) < 0.01
                && (at.Width > d.surface.ActualWidth - 30 || at.Height > d.surface.ActualHeight - 30), $"the image is as large as fits ({at} in {d.surface.ActualWidth} x {d.surface.ActualHeight})");

            Check(box.Area == null && !d.okButton.IsEnabled && d.areaText.Text.Contains("nothing"), look + ": nothing is marked at first: " + d.areaText.Text);
            Drag(d, 30, 40, 100, 200);
            Check(box.Area == new Int32Rect(30, 40, 100, 200) && d.okButton.IsEnabled && d.areaText.Text == "Area: 100 × 200 px of 300 × 400", $"a drag marks what it goes over ({box.Area}): {d.areaText.Text}");
            Drag(d, new Point(80, 140), new Point(90, 120));
            Check(box.Area == new Int32Rect(40, 20, 100, 200), $"a drag inside moves the box ({box.Area})");
            Drag(d, new Point(140, 220), new Point(200, 300));
            Check(box.Area == new Int32Rect(40, 20, 160, 280) && d.areaText.Text.StartsWith("Area: 160 × 280 px"), $"a corner resizes it ({box.Area})");
            Drag(d, new Point(40, 150), new Point(-500, 150));
            Check(box.Area == new Int32Rect(0, 20, 200, 280), $"an edge too, up to the image's own ({box.Area})");
            var p = OnScreen(d, 280, 380);
            d.surface.Press(p);
            d.surface.DragTo(new Point(p.X + 2, p.Y + 2));
            d.surface.Release();
            Check(box.Area == null && !d.okButton.IsEnabled && d.areaText.Text.Contains("nothing"), "a click beside it is no box");
            d.surface.DragTo(OnScreen(d, 10, 10));
            Check(box.Area == null, "a mouse that isn't down draws nothing");

            Drag(d, 30, 40, 100, 200);
            foreach (var (key, with, want) in new[]
            {
                (Key.Left, ModifierKeys.None, new Int32Rect(29, 40, 100, 200)), (Key.Down, ModifierKeys.None, new Int32Rect(29, 41, 100, 200)), (Key.Right, ModifierKeys.Control, new Int32Rect(39, 41, 100, 200)),
                (Key.Up, ModifierKeys.Control, new Int32Rect(39, 31, 100, 200)), (Key.Right, ModifierKeys.Shift, new Int32Rect(39, 31, 101, 200)), (Key.Up, ModifierKeys.Shift, new Int32Rect(39, 31, 101, 199)),
                (Key.Left, ModifierKeys.Shift | ModifierKeys.Control, new Int32Rect(39, 31, 91, 199)), (Key.Down, ModifierKeys.Shift | ModifierKeys.Control, new Int32Rect(39, 31, 91, 209)),
            })
                Check(d.surface.Arrow(key, with) && box.Area == want, $"{with} {key}: {box.Area}");
            Check(d.areaText.Text.StartsWith("Area: 91 × 209 px"), "the line follows the keyboard: " + d.areaText.Text);
            Check(!d.surface.Arrow(Key.Enter, ModifierKeys.None) && !d.surface.Arrow(Key.Tab, ModifierKeys.None) && !d.surface.Arrow(Key.Left, ModifierKeys.Alt) && box.Area == new Int32Rect(39, 31, 91, 209), "other keys are the window's");

            // The keys as Windows sends them.
            SetKeyboardState(new byte[256]);
            bool Handled(Key key)
            {
                var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(d), 0, key) { RoutedEvent = Keyboard.KeyDownEvent };
                d.surface.RaiseEvent(e);
                return e.Handled;
            }
            Check(Handled(Key.Right) && box.Area == new Int32Rect(40, 31, 91, 209), $"an arrow key moves the box, and not the focus ({box.Area})");

            // Tab goes the way the window is read.
            var order = Descendants(d).Where(x => x == d.underRadio || x == d.outlineCheck || x == d.okButton || x == d.cancelButton).ToList();
            Check(order.SequenceEqual(new DependencyObject[] { d.underRadio, d.outlineCheck, d.okButton, d.cancelButton }), "the choices come before the buttons");

            Check(d.underRadio.IsChecked == true && d.outlineCheck.IsChecked == true && d.outlineCheck.IsEnabled && d.outlineWhy.Visibility != Visibility.Visible, "under each image, with an outline");
            d.insteadRadio.IsChecked = true;
            Check(d.underRadio.IsChecked == false && !d.outlineCheck.IsEnabled && d.outlineWhy.Visibility == Visibility.Visible && d.outlineWhy.Text == MainWindow.NoOutlineWhy, "instead of it there is nothing to outline, and it says why");
            d.underRadio.IsChecked = true;
            Check(d.insteadRadio.IsChecked == false && d.outlineCheck.IsEnabled && d.outlineCheck.IsChecked == true, "and back");

            if (newLook)
            {
                var small = Descendants(d).OfType<TextBlock>().Where(t => t.IsVisible && t.Text != "" && t.FontSize < 14).Select(t => $"{t.Text} ({t.FontSize})").ToList();
                Check(small.Count == 0, "no small text in the new look: " + string.Join(", ", small));
                Check(d.okButton.ActualHeight >= 40 && d.cancelButton.ActualHeight >= 40, $"and buttons of 40 or more ({d.okButton.ActualHeight})");
            }
            BoxCanBeSeen(d);
        });
        w.SwitchLook(false);
        w.Close();
    }

    // Around the box there is light and dark on every image, also on one that is all white, black or gray.
    static void BoxCanBeSeen(DetailWindow d)
    {
        var usual = d.surface.Picture;
        foreach (byte v in new byte[] { 0, 128, 255 })
        {
            d.surface.Picture = BitmapSource.Create(1, 1, 96, 96, PixelFormats.Bgr24, null, new[] { v, v, v }, 3);
            var picture = new RenderTargetBitmap((int)Math.Ceiling(d.surface.ActualWidth), (int)Math.Ceiling(d.surface.ActualHeight), 96, 96, PixelFormats.Pbgra32);
            for (int i = 0; i < VisualTreeHelper.GetChildrenCount(d.surface); i++) picture.Render((Visual)VisualTreeHelper.GetChild(d.surface, i)); // the image, then the box
            var a = d.surface.Box.Area.Value;
            var left = OnScreen(d, a.X, a.Y + a.Height * 0.3); // beside the handles
            var px = FitTests.Cut(picture, new Int32Rect((int)left.X - 6, (int)left.Y, 7, 1));
            var reds = Enumerable.Range(0, 7).Select(i => (int)px[i * 4 + 2]).ToList();
            Check(reds.Max() > 200 && reds.Min() < 90, $"the box can be seen on an image of {v} ({string.Join(" ", reds)})");
        }
        d.surface.Picture = usual;
    }

    static void MixedShapes(string folder, List<string> files, bool newLook)
    {
        var w = ShowWindow();
        w.SwitchLook(newLook);
        void Warns(IEnumerable<string> images, bool want, string what)
        {
            w.ClearAllNow();
            Insert(w, Read(images));
            foreach (int i in Enumerable.Range(0, Cells(w).Count))
                Check(MarkWindow(w, i, d => Check((d.warning.Visibility == Visibility.Visible) == want && d.warning.Text == "Your images have different shapes, so the area may not show the same spot in each.", what + ": " + d.warning.Visibility)) == 1, "the window opens");
        }
        Warns(new[] { files[0], files[3] }, false, "two sizes of one shape");
        Warns(new[] { files[0], FitTests.Picture(folder, "rounded.png", 133, 33, FitTests.Pattern) }, false, "a size that was rounded");
        Warns(new[] { files[0], files[2] }, true, "two shapes");
        w.SwitchLook(false);
        w.Close();
    }

    // A file that can't be read says so, and there is only Cancel.
    static void DetailThatFailsToLoad(List<string> files, bool newLook)
    {
        var w = ShowWindow();
        w.SwitchLook(newLook);
        Insert(w, Read(files.Take(2)));
        string before = Shown(w);
        try
        {
            foreach (var (error, says) in new (Exception, string)[] { (new IOException("x"), "can't be opened"), (new OutOfMemoryException(), "can't be opened") })
            {
                DetailWindow.PictureLoad = (image, width) => throw error;
                Check(MarkWindow(w, 0, d =>
                {
                    Check(d.message.Visibility == Visibility.Visible && d.message.Text.Contains(says) && d.surface.Picture == null, "it says so: " + d.message.Text);
                    Drag(d, 10, 10, 50, 50);
                    d.surface.Arrow(Key.Right, ModifierKeys.None);
                    Check(d.surface.Box.Area == null && !d.okButton.IsEnabled && d.cancelButton.IsEnabled, "nothing can be marked on it");
                }) == 1, "the window opens");
            }
            // Gone since the grid was made, with a detail marked already.
            DetailWindow.PictureLoad = DetailWindow.Load;
            Now(w).Detail = new Rect(0, 0, 0.5, 0.5);
            Call(w, "Record", "x", false, false);
            before = Shown(w);
            string moved = files[0] + ".moved";
            File.Move(files[0], moved);
            try
            {
                Check(MarkWindow(w, 0, d => Check(d.message.Text.Contains("can't be found") && d.surface.Box.Area != null && !d.okButton.IsEnabled, "a file that is gone: " + d.message.Text)) == 1, "the window opens");
            }
            finally { File.Move(moved, files[0]); }
            Check(Shown(w) == before, "and the grid stays as it was");
        }
        finally
        {
            DetailWindow.PictureLoad = DetailWindow.Load;
            w.SwitchLook(false);
            w.Close();
        }
    }

    // The window doesn't wait for the image: the preview can be marked, and it can be closed.
    static void MarkedWhileLoading(List<string> files)
    {
        var w = WithImages(files.Take(2));
        var preview = Get<Dictionary<int, BitmapSource>>(w, "thumbs")[Cells(w)[0].Id];
        var go = new ManualResetEventSlim();
        int asked = 0, ended = 0;
        bool onUi = false;
        var ui = Thread.CurrentThread;
        DetailWindow.PictureLoad = (image, width) =>
        {
            onUi = Thread.CurrentThread == ui;
            asked = width;
            go.Wait(20000);
            var bmp = ImageLoader.Load(image.Path, 1, 0);
            Interlocked.Increment(ref ended);
            return bmp;
        };
        try
        {
            long before = Get<long>(w, "letGo");
            Check(MarkWindow(w, 0, d =>
            {
                Check(PumpUntil(() => asked > 0, 10000) && !onUi, "the image is loaded in the background");
                Check(asked <= 400 && asked >= Math.Min(400, (int)d.surface.View().at.Width), $"as large as it is shown ({asked})");
                Check(d.surface.Picture == preview && d.message.Visibility != Visibility.Visible, "its preview is there meanwhile");
                Drag(d, 100, 10, 160, 80);
                Check(d.okButton.IsEnabled, "and can be marked");
                Press(d.okButton);
            }, false) == 1, "the window opens");
            Check(Now(w).Detail == new Rect(0.25, 0.1, 0.4, 0.8) && ended == 0, "the window closes before the image is there");
            go.Set();
            Check(PumpUntil(() => Get<long>(w, "letGo") >= before + 400 * 100 * 3, 10000) && ended == 1, "and lets go of it when it comes");

            // The other way around: closed with the image, which isn't kept either.
            before = Get<long>(w, "letGo");
            Check(MarkWindow(w, 0, d => { }) == 1 && Get<long>(w, "letGo") >= before + 400 * 100 * 3, "the loaded image isn't kept");
            Check(InStep(w, out string wrong), "the grid still has its previews: " + wrong);
        }
        finally
        {
            go.Set();
            DetailWindow.PictureLoad = DetailWindow.Load;
            w.Close();
        }
    }

    static Int32Rect Pixels(Rect r) => new Int32Rect((int)r.X, (int)r.Y, (int)r.Width, (int)r.Height);

    // What the window shows is what the export draws: the same places and, where nothing is resized, the same pixels.
    static void DetailOnScreen(List<string> files)
    {
        var w = WithImages(new[] { files[0], files[1], files[3] });
        w.columnsBox.Value = 2;
        w.upscaleCheck.IsChecked = false;
        w.detailOutlineCheck.IsChecked = false;
        int same = 0;
        foreach (int crop in new[] { 0, 1 }) // tiles of 400 x 100 and of 100 x 100
            foreach (bool instead in new[] { false, true })
                foreach (bool fit in new[] { false, true })
                {
                    w.cropCombo.SelectedIndex = crop;
                    w.rowHeightCombo.SelectedIndex = fit ? 1 : 0;
                    w.detailCombo.SelectedIndex = instead ? 1 : 0;
                    Now(w).Detail = DetailArea.Share(new Int32Rect(260, 0, 100, 100), 400, 100); // 100 high in both, and outside the square crop
                    Call(w, "Rebuild");
                    Pump(50);
                    string what = $"crop {crop}, instead {instead}, fit {fit}", wrong;
                    Check(InStep(w, out wrong), $"{what}: every tile shows its parts (not: {wrong})");
                    var layout = Get<GridLayout>(w, "layout");
                    var saved = Renderer.Render(Now(w), (List<ImageItem>)Call(w, "ItemsToDraw"), 1, false, null);
                    for (int i = 0; i < 3; i++)
                    {
                        var parts = layout.Parts(i, Cells(w)[i].Image.PixelW, Cells(w)[i].Image.PixelH);
                        for (int n = 0; n < parts.Length; n++)
                        {
                            var element = Get<List<Image>>(w, n == 0 ? "tileImages" : "detailImages")[i];
                            var r = parts[n].At;
                            Check(Canvas.GetLeft(element) == r.X && Canvas.GetTop(element) == r.Y && element.Width == r.Width && element.Height == r.Height, $"{what}: part {n} of tile {i} is where the export draws it");
                            var shown = (BitmapSource)element.Source;
                            if (shown.PixelWidth != r.Width || shown.PixelHeight != r.Height) continue; // resized: two pictures of it differ a little
                            same++;
                            Check(FitTests.Cut(shown, new Int32Rect(0, 0, shown.PixelWidth, shown.PixelHeight)).SequenceEqual(FitTests.Cut(saved, Pixels(r))), $"{what}: part {n} of tile {i} shows what the export draws");
                        }
                    }
                }
        Check(same >= 28, $"most parts were compared by pixel ({same})");
        w.Close();
    }

    // The outlines on screen are where the export has them.
    static void OutlineOnScreen(List<string> files)
    {
        var w = WithImages(files);
        w.columnsBox.Value = 2;
        w.captionsCheck.IsChecked = w.colLabelsCheck.IsChecked = w.rowLabelsCheck.IsChecked = false; // two pictures of a text aren't exactly the same
        foreach (int crop in new[] { 0, 1 })
        {
            w.cropCombo.SelectedIndex = crop;
            Now(w).Detail = new Rect(0.25, 0.25, 0.25, 0.5);
            Call(w, "Rebuild");
            Pump(50);
            var layout = Get<GridLayout>(w, "layout");
            var layer = Get<Canvas>(w, "canvas").Children.OfType<OutlineLayer>().Single();
            var screen = new RenderTargetBitmap((int)layout.Width, (int)layout.Height, 96, 96, PixelFormats.Pbgra32);
            screen.Render(layer);
            var items = (List<ImageItem>)Call(w, "ItemsToDraw");
            byte[] Saved(bool outline)
            {
                var s = Now(w).Clone();
                s.DetailOutline = outline;
                return ImageGridTests.Bytes(Renderer.Render(s, items, 1, false, null), PixelFormats.Pbgra32, out _);
            }
            byte[] line = ImageGridTests.Bytes(screen, PixelFormats.Pbgra32, out _), with = Saved(true), without = Saved(false);
            Check(line.Length == with.Length && with.Length == without.Length, "the same size");
            int solid = 0, wrong = 0;
            for (int i = 0; i < line.Length; i += 4)
            {
                bool Same(byte[] a) => a[i] == with[i] && a[i + 1] == with[i + 1] && a[i + 2] == with[i + 2];
                if (line[i + 3] == 255) { solid++; if (!Same(line)) wrong++; }
                else if (line[i + 3] == 0 && !Same(without)) wrong++;
            }
            Check(solid > 500 && wrong == 0, $"crop {crop}: {wrong} pixels of the outlines differ from the export ({solid} in the lines)");
        }
        w.Close();
    }

    static void DraggingWithDetails(List<string> files)
    {
        var w = WithImages(files);
        w.columnsBox.Value = 2;
        w.rowHeightCombo.SelectedIndex = 1;
        Mark(w, 0, d => Drag(d, 0, 0, 200, 100));
        Pump(50);
        GridLayout Layout() => Get<GridLayout>(w, "layout");
        void Around(string rect, int i, string what)
        {
            var o = Get<System.Windows.Shapes.Rectangle>(w, rect);
            var slot = Layout().SlotRect(i);
            double more = (o.Width - slot.Width) / 2;
            Check(more > 0 && Math.Abs(o.Height - slot.Height - 2 * more) < 1e-6 && Math.Abs(Canvas.GetTop(o) - slot.Y + more) < 1e-6 && Math.Abs(Canvas.GetLeft(o) - slot.X + more) < 1e-6,
                $"{what} goes around slot {i}, image, detail and text: {Canvas.GetLeft(o)},{Canvas.GetTop(o)} {o.Width} x {o.Height}, {slot}");
        }
        Call(w, "Select", 2);
        Around("selRect", 2, "the selection");
        typeof(MainWindow).GetField("dragIndex", Private).SetValue(w, 2);
        Call(w, "BeginDrag");
        List<Image> tiles = Get<List<Image>>(w, "tileImages"), details = Get<List<Image>>(w, "detailImages");
        var layer = Get<OutlineLayer>(w, "outlineLayer");
        var ghost = Get<Image>(w, "ghost");
        var parts = Layout().Parts(2, 300, 400);
        var all = Rect.Union(parts[0].At, parts[1].At);
        Check(Math.Abs(ghost.Width - all.Width * 0.6) < 1e-6 && Math.Abs(ghost.Height - all.Height * 0.6) < 1e-6 && ghost.Source is DrawingImage g && Math.Abs(g.Drawing.Bounds.Width - all.Width) < 1e-6 && Math.Abs(g.Drawing.Bounds.Height - all.Height) < 1e-6,
            $"the image and its detail are dragged together ({ghost.Width} x {ghost.Height}, {all})");
        Check(tiles[2].Opacity < 1 && details[2].Opacity == tiles[2].Opacity && layer.DimmedSlot == 2 && details[1].Opacity == 1, "both stay behind faintly");
        var under = Layout().Parts(1, 400, 100)[1].At;
        int target = Layout().DropIndex(new Point(under.X + 5, under.Bottom - 5), 3);
        Check(target == 1, "over a detail is over its tile");
        Call(w, "PositionOutline", Get<System.Windows.Shapes.Rectangle>(w, "dropMarker"), target, 3.0);
        Around("dropMarker", 1, "the drop marker");
        Call(w, "EndDrag");
        Check(tiles.Concat(details).All(t => t.Opacity == 1) && layer.DimmedSlot == -1, "and are back after it");
        Call(w, "MoveTile", 2, target);
        Pump(50);
        Check(string.Join(" ", Cells(w).Select(c => c.Image.Name)) == "a c b d" && InStep(w, out string wrong), "moved, every tile shows its own two");
        Around("selRect", 1, "the selection");

        // An empty slot has neither, and removing the images from the end leaves no elements behind.
        Call(w, "LeaveGap", Cells(w)[1].Id);
        Pump(50);
        Check(Cells(w)[1].IsEmpty && InStep(w, out wrong) && details.Count == 4 && details[1].Source == null, "nothing in an empty slot");
        w.keepCheck.IsChecked = false;
        Pump(50);
        Call(w, "Select", Cells(w).Count - 1);
        w.RemoveSelected();
        Pump(50);
        Check(details.Count == Cells(w).Count && Get<Canvas>(w, "canvas").Children.OfType<Image>().SequenceEqual(tiles.Concat(details)) && InStep(w, out wrong), $"the elements go with their tiles ({details.Count})");
        w.Close();
    }

    // The next grid has nothing to do with a detail of this one; an undo has it back.
    static void GoneWithTheImages(List<string> files)
    {
        var w = WithImages(files.Take(2));
        Mark(w, 0, d => { Drag(d, 0, 0, 200, 100); d.insteadRadio.IsChecked = true; });
        Pump(50);
        string marked = Shown(w);
        foreach (string how in new[] { "Clear All", "removing every image" })
        {
            if (how == "Clear All") w.ClearAllNow();
            else
                while (Cells(w).Count > 0)
                {
                    Call(w, "Select", 0);
                    w.RemoveSelected();
                }
            Pump(50);
            Check(Now(w).Detail == null && !w.detailCombo.IsEnabled && !w.clearDetailButton.IsEnabled && Now(w).DetailInstead, how + " takes the area, but not where a detail is shown");
            for (int i = 0; i < (how == "Clear All" ? 1 : 2); i++) w.Undo();
            Check(PumpUntil(() => PreviewsLoaded(w), 10000) && Shown(w) == marked && w.detailCombo.IsEnabled && InStep(w, out _), "an undo has it back after " + how);
        }
        w.ClearAllNow();
        w.AddFiles(files.Take(1));
        Loaded(w);
        Check(Now(w).Detail == null, "images added after that have none");
        w.Close();
    }

    // Images that can't be opened: off, with the reason. And their tiles say it once.
    static void NothingToMarkOn(string folder, List<string> files)
    {
        string broken = Path.Combine(folder, "broken.png"), path = Path.Combine(folder, "gone.rulzgrid");
        File.WriteAllText(broken, "no picture");
        string turned = FitTests.Picture(folder, "turned.png", 300, 300, FitTests.Pattern);
        var images = new[] { files[0], Path.Combine(folder, "gone.png"), broken, turned }.Select(f => Cell.New(new ImageRecord(f, "x", 400, 100, 1))).ToList();
        images.Add(Cell.Gap());
        GridFile.Write(new GridState(images, new GridSettings { Columns = 5, KeepPlaces = true, ShowColLabels = false, ShowRowLabels = false, Detail = new Rect(0.25, 0, 0.25, 1) }), path);
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Open(w, path);
            var unreadable = Get<Dictionary<int, string>>(w, "unreadable");
            Check(PumpUntil(() => unreadable.Count == 3 && Get<Dictionary<int, BitmapSource>>(w, "thumbs").Count == 1, 20000), $"three can't be read ({unreadable.Count})");
            Pump(50);
            string why = null;
            bool On(int i)
            {
                var item = MenuOf(w, i).Items.OfType<MenuItem>().Single(m => (string)m.Header == MarkItem);
                why = (string)item.ToolTip;
                Check(ToolTipService.GetShowOnDisabled(item), "its tip shows when it is off too");
                return item.IsEnabled;
            }
            Check(On(0), "the first image can be marked");
            Check(!On(1) && why.Contains("can't be found"), "one that is gone can't, and says why: " + why);
            Check(!On(2) && why.Contains("can't be opened"), "nor one that is broken: " + why);
            Check(!On(3) && why.Contains("another shape") && why.Contains("add it again"), "nor one of another shape than before: " + why);
            Check(!Headers(MenuOf(w, 4)).Contains(MarkItem), "an empty slot has nothing to mark: " + string.Join(", ", Headers(MenuOf(w, 4))));

            var layout = Get<GridLayout>(w, "layout");
            Image tile = Get<List<Image>>(w, "tileImages")[1], detail = Get<List<Image>>(w, "detailImages")[1];
            Check(tile.Source is DrawingImage && detail.Source is DrawingImage && tile.Source != detail.Source, "both places have a placeholder");
            Check(HasText(((DrawingImage)tile.Source).Drawing) && !HasText(((DrawingImage)detail.Source).Drawing), "of which the image's says why");
            // No outline where there is no image.
            var layer = Get<OutlineLayer>(w, "outlineLayer");
            var screen = new RenderTargetBitmap((int)layout.Width, (int)layout.Height, 96, 96, PixelFormats.Pbgra32);
            screen.Render(layer);
            Check(FitTests.Cut(screen, Pixels(layout.CellRect(0))).Any(b => b > 0) && new[] { 1, 2, 3, 4 }.All(i => FitTests.Cut(screen, Pixels(layout.CellRect(i))).All(b => b == 0)), "only the image that is there has an outline");
            w.SwitchLook(false);
            w.Close();
        }
        File.Delete(broken);
        File.Delete(turned);
    }

    static bool HasText(Drawing d) => d is GlyphRunDrawing || (d is DrawingGroup g && g.Children.Any(HasText));

    // A detail shows a small part of a large image: one sharp copy has the pixels for it, and for the image above it.
    static void SharpDetails(string folder)
    {
        string path = FitTests.Picture(folder, "large.png", 2000, 500, FitTests.Pattern);
        int loads = 0;
        MainWindow.SharpenLoad = (p, orientation, width) =>
        {
            Interlocked.Increment(ref loads);
            return ImageLoader.Load(p, orientation, width);
        };
        var w = WithImages(new[] { path });
        try
        {
            var sharp = Get<Dictionary<int, BitmapSource>>(w, "sharp");
            var thumb = Get<Dictionary<int, BitmapSource>>(w, "thumbs").Single().Value;
            var timer = Get<DispatcherTimer>(w, "sharpenTimer");
            int id = Cells(w)[0].Id;
            bool Settled() => PumpUntil(() => !timer.IsEnabled && !Get<bool>(w, "sharpenBusy") && !Get<bool>(w, "rebuildPending"), 15000);
            double dpi = VisualTreeHelper.GetDpi(w).DpiScaleX;
            w.columnsBox.Value = 1;
            Call(w, "SetZoom", 0.2 / dpi, true); // the image 400 wide: its preview is enough
            Check(Settled() && PumpUntil(() => sharp.Count == 0, 10000), "the image alone needs no sharp copy");
            foreach (int place in new[] { 0, 1 })
            {
                loads = 0;
                Now(w).Detail = DetailArea.Share(new Int32Rect(600, 100, 400, 100), 2000, 500); // shown five times as large
                w.detailCombo.SelectedIndex = place;
                Call(w, "Rebuild");
                Check(Settled() && PumpUntil(() => sharp.ContainsKey(id), 10000), $"with a detail it does (place {place})");
                Settled();
                int need = Get<Dictionary<int, int>>(w, "wanted")[id];
                Check(Math.Abs(need - 2000) <= 1 && sharp[id].PixelWidth == 2000 && Volatile.Read(ref loads) == 1, $"for the part that needs the most, loaded once ({need}, {sharp[id].PixelWidth}, {loads} loads)");
                var shown = Get<List<Image>>(w, "tileImages").Concat(Get<List<Image>>(w, "detailImages")).Select(i => i.Source).ToList();
                Check(shown.Count == 2 - place && shown.All(s => CopyOf(s) == sharp[id]) && ((BitmapSource)shown.Last()).PixelWidth == 400, "and every part of the tile shows it");
                Check(InStep(w, out string wrong), "the right area of it: " + wrong);
                w.ClearDetail();
                Check(Settled() && PumpUntil(() => sharp.Count == 0, 10000) && Get<Dictionary<int, BitmapSource>>(w, "thumbs")[id] == thumb && CopyOf(Get<List<Image>>(w, "tileImages")[0].Source) == thumb, "without the detail the preview is enough again, and was never loaded again");
            }
        }
        finally
        {
            MainWindow.SharpenLoad = ImageLoader.Load;
            w.Close();
        }
    }

    // As with a crop, the images are loaded whole for a small part of them, so their copies have a limit.
    static void SharpDetailsLimit(string folder)
    {
        long usual = MainWindow.SharpBytes;
        var w = WithImages(Enumerable.Range(0, 3).Select(i => FitTests.Picture(folder, $"limit {i}.png", 2000, 500, FitTests.Pattern)).ToList());
        try
        {
            var sharp = Get<Dictionary<int, BitmapSource>>(w, "sharp");
            var timer = Get<DispatcherTimer>(w, "sharpenTimer");
            bool Settled() => PumpUntil(() => !timer.IsEnabled && !Get<bool>(w, "sharpenBusy") && !Get<bool>(w, "rebuildPending"), 15000);
            w.columnsBox.Value = 3;
            Now(w).Detail = DetailArea.Share(new Int32Rect(600, 100, 200, 50), 2000, 500); // ten times as large
            Call(w, "Rebuild");
            Pump(50);
            Call(w, "SetZoom", 0.1 / VisualTreeHelper.GetDpi(w).DpiScaleX, true); // all three in view
            Check(Settled() && PumpUntil(() => sharp.Count == 3, 10000), $"three details get sharp copies ({sharp.Count})");
            MainWindow.SharpBytes = 2 * Renderer.BytesOf(2000, 500, 2000) + 100;
            Call(w, "RefreshSharpness");
            Check(Settled() && sharp.Count == 2, $"two when there is room for two ({sharp.Count})");
            MainWindow.SharpBytes = 1;
            Call(w, "RefreshSharpness");
            Check(Settled() && sharp.Count == 1, $"one, however little there is ({sharp.Count})");
            Check(InStep(w, out string wrong), "the others show their preview again: " + wrong);
        }
        finally
        {
            MainWindow.SharpBytes = usual;
            w.Close();
        }
    }

    static void DetailInGridFiles(string folder, List<string> files)
    {
        string path = Path.Combine(folder, "detail.rulzgrid");
        var w = WithImages(files);
        w.captionsCheck.IsChecked = false; // two pictures of a text aren't exactly the same
        Mark(w, 2, d => { Drag(d, 100, 50, 70, 130); d.outlineCheck.IsChecked = true; });
        Pump(50);
        var area = Now(w).Detail;
        Check(SaveAt(w, path) && !w.Title.Contains("*"), "a grid with a detail is saved: " + Status(w));
        w.ClearDetail();
        Check(w.Title.Contains("*"), "clearing it is a change to save");
        w.Undo();
        Check(!w.Title.Contains("*") && Now(w).Detail == area, "and undoing that isn't");
        var pixels = Pixels(w);
        w.Close();
        w = ShowWindow();
        Open(w, path);
        PumpUntil(() => PreviewsLoaded(w), 10000);
        Check(area == new Rect(100 / 300.0, 0.125, 70 / 300.0, 0.325) && Now(w).Detail == area && w.detailCombo.IsEnabled && InStep(w, out _), $"opened again, it has the same area ({Now(w).Detail})");
        Check(Pixels(w).SequenceEqual(pixels), "and gives the same picture");
        w.Close();
    }

    // The next start has the options, but not the area.
    static void DetailOptionsRemembered(List<string> files)
    {
        var settings = new Settings();
        var w = WithImages(files.Take(2), settings);
        Mark(w, 0, d => { Drag(d, 0, 0, 200, 100); d.outlineCheck.IsChecked = false; d.insteadRadio.IsChecked = true; });
        w.Close();
        Check(settings.Get("gridDetail", "") == "instead" && settings.Get("gridDetailOutline", "") == "0", "where a detail is shown is remembered");
        w = WithImages(files.Take(2), settings);
        Check(Now(w).Detail == null && Now(w).DetailInstead && !Now(w).DetailOutline && w.detailCombo.SelectedIndex == 1 && !w.detailCombo.IsEnabled, "but the area belonged to that grid");
        Check(MarkWindow(w, 0, d => Check(d.surface.Box.Area == null && d.insteadRadio.IsChecked == true && d.outlineCheck.IsChecked == false, "the window starts with the options, and no box")) == 1, "the window opens");
        w.Close();
    }
}
