// Window tests for 1.13.0: row height and crop to shape, in both looks.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static partial class WindowTests
{
    static void FitWindowTests(string dir)
    {
        string folder = Path.Combine(dir, "fitwindow");
        var files = new List<string>();
        foreach (var (name, w, h) in new[] { ("a", 400, 100), ("b", 400, 100), ("c", 300, 400), ("d", 41, 30) })
            files.Add(FitTests.Picture(folder, name + ".png", w, h, FitTests.Pattern));
        foreach (bool newLook in new[] { false, true }) FitControls(files, newLook);
        FitOnScreen(files);
        DraggingBetweenRows(files);
        SharpCrops(folder);
        SharpCropsLimit(folder);
        AutoSizeOfCrops(folder);
        FitInGridFiles(folder, files);
        Directory.Delete(folder, true);
    }

    static void FitControls(List<string> files, bool newLook)
    {
        string look = newLook ? "new look" : "old look";
        var w = ShowWindow();
        w.SwitchLook(newLook);
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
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

        Check(w.rowHeightCombo.Parent != null && w.cropCombo.Parent != null, "both options are in the " + look);
        Check(AutomationProperties.GetName(w.rowHeightCombo) == "Row height" && AutomationProperties.GetName(w.cropCombo) == "Crop to shape", "with names for a screen reader");
        Check(w.rowHeightCombo.Items.Cast<string>().SequenceEqual(new[] { "Same for every row", "Fit each row" }) && w.rowHeightCombo.SelectedIndex == 0, "the row heights, as they always were at first");
        Check(w.cropCombo.Items.Cast<string>().SequenceEqual(new[] { "Off", "1:1", "4:5", "3:4", "2:3", "3:2", "4:3", "16:9", "9:16" }) && w.cropCombo.SelectedIndex == 0, "the shapes, off at first");
        InfoSays("400 × 400 px", "at first");
        string start = Shown(w);

        w.rowHeightCombo.SelectedIndex = 1;
        Pump(50);
        Check(Now(w).FitRows && Layout().RowHeight(0) == 100 && Layout().RowHeight(1) == 400 && UndoName(w) == "row height", $"{look}: each row fits its images ({UndoName(w)})");
        InfoSays("400 px wide, 100 to 400 px high", "fitting each row");
        w.cropCombo.SelectedIndex = 1;
        Pump(50);
        Check(Now(w).CropShape == 1 && Layout().CellW == 300 && Layout().CellH == 300 && UndoName(w) == "crop to shape", $"{look}: the images are cropped ({UndoName(w)})");
        InfoSays("300 × 300 px", "cropped");
        Check(InStep(w, out string wrong), $"{look}: every tile shows its image (not: {wrong})");

        w.Undo();
        Check(Now(w).CropShape == 0 && w.cropCombo.SelectedIndex == 0 && Now(w).FitRows && UndoName(w) == "row height", look + ": the crop was one step");
        w.Undo();
        Check(Shown(w) == start && w.rowHeightCombo.SelectedIndex == 0 && !Layout().RowsDiffer, look + ": and so was the row height");
        w.Redo();
        w.Redo();
        Check(w.rowHeightCombo.SelectedIndex == 1 && w.cropCombo.SelectedIndex == 1 && Now(w).FitRows && Now(w).CropShape == 1 && InStep(w, out wrong), look + ": both come back");

        // The other look starts with them.
        w.SwitchLook(!newLook);
        Pump(100);
        Check(w.rowHeightCombo.SelectedIndex == 1 && w.cropCombo.SelectedIndex == 1 && UndoName(w) == "crop to shape", "the other look shows the same choices");
        w.SwitchLook(false);
        w.Close();
    }

    // What the window shows is what the export draws: the same places and, at 100%, the same pixels.
    static void FitOnScreen(List<string> files)
    {
        var w = WithImages(files);
        w.columnsBox.Value = 2;
        w.upscaleCheck.IsChecked = false;
        w.rowHeightCombo.SelectedIndex = 1;
        for (int shape = 0; shape < CropShapes.All.Length; shape++)
        {
            w.cropCombo.SelectedIndex = shape;
            Pump(50);
            var layout = Get<GridLayout>(w, "layout");
            var tiles = Get<List<Image>>(w, "tileImages");
            var saved = Renderer.Render(Now(w), (List<ImageItem>)Call(w, "ItemsToDraw"), 1, false, null);
            for (int i = 0; i < files.Count; i++)
            {
                var image = Cells(w)[i].Image;
                var r = layout.ImageRect(i, image.PixelW, image.PixelH);
                var shown = (BitmapSource)tiles[i].Source;
                bool place = Canvas.GetLeft(tiles[i]) == r.X && Canvas.GetTop(tiles[i]) == r.Y && tiles[i].Width == r.Width && tiles[i].Height == r.Height;
                Check(place && shown.PixelWidth == r.Width && shown.PixelHeight == r.Height, $"{MainWindow.CropNames[shape]}: tile {i} is where the layout says, with the pixels of its area");
                if (shown.PixelWidth != r.Width || shown.PixelHeight != r.Height) continue;
                Check(FitTests.Cut(shown, new Int32Rect(0, 0, shown.PixelWidth, shown.PixelHeight)).SequenceEqual(FitTests.Cut(saved, new Int32Rect((int)r.X, (int)r.Y, (int)r.Width, (int)r.Height))),
                    $"{MainWindow.CropNames[shape]}: tile {i} shows what the export draws");
            }
        }
        w.Close();
    }

    // Rows of different heights: the outlines go around whole slots, and a tile moved to another row changes both.
    static void DraggingBetweenRows(List<string> files)
    {
        var w = WithImages(files);
        w.columnsBox.Value = 2;
        w.rowHeightCombo.SelectedIndex = 1;
        Pump(50);
        GridLayout Layout() => Get<GridLayout>(w, "layout");
        void Around(string rect, int i, string what)
        {
            var o = Get<System.Windows.Shapes.Rectangle>(w, rect);
            var slot = Layout().SlotRect(i);
            double more = (o.Width - slot.Width) / 2;
            Check(more > 0 && Math.Abs(o.Height - slot.Height - 2 * more) < 1e-6 && Math.Abs(Canvas.GetTop(o) - slot.Y + more) < 1e-6 && Math.Abs(Canvas.GetLeft(o) - slot.X + more) < 1e-6,
                $"{what} goes around slot {i}: {Canvas.GetLeft(o)},{Canvas.GetTop(o)} {o.Width} x {o.Height}, {slot}");
        }
        Check(Layout().SlotRect(0).Height + 300 == Layout().SlotRect(2).Height, "the second row is 300 higher than the first");
        foreach (int i in new[] { 0, 2, 3 })
        {
            Call(w, "Select", i);
            Around("selRect", i, "the selection");
        }

        w.cropCombo.SelectedIndex = 1; // now 100, 100, 300 and 30 square, enlarged to 300
        w.upscaleCheck.IsChecked = false;
        Pump(50);
        Check(Layout().RowHeight(0) == 100 && Layout().RowHeight(1) == 300, "the rows go by the crops");
        typeof(MainWindow).GetField("dragIndex", Private).SetValue(w, 0);
        Call(w, "BeginDrag");
        var ghost = Get<Image>(w, "ghost");
        Check(((BitmapSource)ghost.Source).PixelWidth == 100 && ghost.Width == 60 && ghost.Height == 60, "the dragged picture shows the crop, too");
        var slot3 = Layout().SlotRect(3);
        int target = Layout().DropIndex(new Point(slot3.X + 5, slot3.Y + 5), 3);
        Check(target == 3 && Layout().DropIndex(new Point(slot3.X + 5, slot3.Bottom - 5), 3) == 3 && Layout().DropIndex(new Point(slot3.X + 5, slot3.Y - Layout().P), 3) == 1, "the slot under the pointer is found over the whole height of its row");
        Call(w, "PositionOutline", Get<System.Windows.Shapes.Rectangle>(w, "dropMarker"), target, 3.0);
        Around("dropMarker", 3, "the drop marker");
        Call(w, "EndDrag");
        Call(w, "MoveTile", 0, target);
        Check(string.Join(" ", Cells(w).Select(c => c.Image.Name)) == "b c d a" && Layout().RowHeight(0) == 300 && Layout().RowHeight(1) == 100, "after the move each row fits what is in it now");
        Around("selRect", 3, "the selection");
        Check(InStep(w, out string wrong), "and every tile shows its image: not " + wrong);

        // The dashed outline of an empty slot is as high as its row.
        Call(w, "LeaveGap", Cells(w)[2].Id); // beside "a", which is 100 high
        Pump(50);
        var gap = Get<Canvas>(w, "canvas").Children.OfType<GapLayer>().Single();
        var picture = new RenderTargetBitmap((int)Layout().Width, (int)Layout().Height, 96, 96, PixelFormats.Pbgra32);
        picture.Render(gap);
        var px = ImageGridTests.Bytes(picture, PixelFormats.Bgra32, out int stride);
        var cell = Layout().CellRect(2);
        double top = double.MaxValue, bottom = -1;
        for (int i = 3; i < px.Length; i += 4)
            if (px[i] > 0) { top = Math.Min(top, i / stride); bottom = Math.Max(bottom, i / stride); }
        Check(Cells(w)[2].IsEmpty && Layout().CellH == 300 && cell.Height == 100 && Math.Abs(top - cell.Top) <= 1 && Math.Abs(bottom + 1 - cell.Bottom) <= 1, $"an empty slot is outlined in its row's height ({top} to {bottom}, {cell})");
        w.Close();
    }

    // A crop shows a small part of a large image: the sharp copy has the pixels for that part.
    static void SharpCrops(string folder)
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
            w.columnsBox.Value = 1;
            w.cropCombo.SelectedIndex = 1;
            Pump(50);
            Call(w, "SetZoom", 0.5, true);
            double dpi = VisualTreeHelper.GetDpi(w).DpiScaleX;
            Check(Settled() && PumpUntil(() => sharp.ContainsKey(id), 10000), "a cropped tile gets a sharp copy");
            var tile = Get<List<Image>>(w, "tileImages")[0];
            int need = Math.Min(2000, (int)Math.Ceiling(250 * dpi * 4));
            Check(Get<Dictionary<int, int>>(w, "wanted")[id] == need, $"for a tile 250 pixels wide that shows a quarter of the image, {need} are needed ({Get<Dictionary<int, int>>(w, "wanted")[id]})");
            Check(sharp[id].PixelWidth >= need && CopyOf(tile.Source) == sharp[id] && ((BitmapSource)tile.Source).PixelWidth >= Math.Min(500, 250 * dpi),
                $"and the tile shows its area of that copy ({((BitmapSource)tile.Source).PixelWidth} of {sharp[id].PixelWidth} pixels)");

            // Another crop of the same height needs no other copy, and never another preview.
            var copy = sharp[id];
            int before = Volatile.Read(ref loads);
            foreach (int shape in new[] { 8, 7, 0, 1 })
            {
                w.cropCombo.SelectedIndex = shape;
                Pump(50);
                Check(Settled() && sharp.TryGetValue(id, out var now) && now == copy && Volatile.Read(ref loads) == before, $"{MainWindow.CropNames[shape]} is shown from the copy that is there");
                Check(Get<Dictionary<int, BitmapSource>>(w, "thumbs")[id] == thumb && CopyOf(tile.Source) == copy, "with the same preview behind it");
                Check((tile.Source == copy) == (shape == 0), "an image that isn't cropped is shown as it was loaded");
            }
        }
        finally
        {
            MainWindow.SharpenLoad = ImageLoader.Load;
            w.Close();
        }
    }

    // Cropped images are loaded whole, so their sharp copies have a limit; the tile nearest to the middle always gets its own.
    static void SharpCropsLimit(string folder)
    {
        long usual = MainWindow.SharpBytes;
        var w = WithImages(Enumerable.Range(0, 3).Select(i => FitTests.Picture(folder, $"limit {i}.png", 2000, 500, FitTests.Pattern)).ToList());
        try
        {
            var sharp = Get<Dictionary<int, BitmapSource>>(w, "sharp");
            var timer = Get<DispatcherTimer>(w, "sharpenTimer");
            bool Settled() => PumpUntil(() => !timer.IsEnabled && !Get<bool>(w, "sharpenBusy") && !Get<bool>(w, "rebuildPending"), 15000);
            w.columnsBox.Value = 3;
            w.cropCombo.SelectedIndex = 1;
            Pump(50);
            // Small enough for all three to be in view, big enough for each to need more than its preview.
            double dpi = VisualTreeHelper.GetDpi(w).DpiScaleX;
            Call(w, "SetZoom", 0.4 / dpi, true);
            Check(Settled() && PumpUntil(() => sharp.Count == 3, 10000), $"three cropped tiles get sharp copies ({sharp.Count})");
            int width = (int)Math.Ceiling(Get<Dictionary<int, int>>(w, "wanted").Values.Max() * 1.5); // loaded with headroom
            MainWindow.SharpBytes = 2 * Renderer.BytesOf(2000, 500, width) + 100;
            Call(w, "RefreshSharpness");
            Check(Settled() && sharp.Count == 2, $"two when there is room for two ({sharp.Count})");
            MainWindow.SharpBytes = 1;
            Call(w, "RefreshSharpness");
            Check(Settled() && sharp.Count == 1, $"one, however little there is ({sharp.Count})");
            Check(InStep(w, out string wrong), "the others show their preview again: " + wrong);
            w.cropCombo.SelectedIndex = 0;
            Pump(50);
            Call(w, "SetZoom", 0.6 / dpi, true);
            Check(Settled() && PumpUntil(() => sharp.Count == Get<Dictionary<int, int>>(w, "wanted").Count && sharp.Count > 0, 10000), "without a crop there is no limit: the window is one");
        }
        finally
        {
            MainWindow.SharpBytes = usual;
            w.Close();
        }
    }

    // The automatic sizes suit what is shown. Like the other options, a crop doesn't change them by itself.
    static void AutoSizeOfCrops(string folder)
    {
        var w = WithImages(new[] { FitTests.Picture(folder, "high.png", 500, 2000, FitTests.Pattern) });
        Check(Now(w).CaptionFont == 100, $"sizes for the whole image ({Now(w).CaptionFont})");
        w.cropCombo.SelectedIndex = 1;
        Pump(50);
        Check(Now(w).CaptionFont == 100, "a crop leaves the sizes alone");
        w.AutoSizeNow();
        Check(Now(w).CaptionFont == 25, $"Auto-size picks them for the crop ({Now(w).CaptionFont})");
        w.Close();
    }

    static void FitInGridFiles(string folder, List<string> files)
    {
        string path = Path.Combine(folder, "fit.rulzgrid");
        var w = WithImages(files);
        w.rowHeightCombo.SelectedIndex = 1;
        w.cropCombo.SelectedIndex = 7;
        Pump(50);
        Check(SaveAt(w, path), "a grid with both options is saved");
        var pixels = Pixels(w);
        w.Close();
        w = ShowWindow();
        Open(w, path);
        PumpUntil(() => PreviewsLoaded(w), 10000);
        Check(Now(w).FitRows && Now(w).CropShape == 7 && w.rowHeightCombo.SelectedIndex == 1 && w.cropCombo.SelectedIndex == 7 && InStep(w, out _), "opened again, it has them");
        Check(Pixels(w).SequenceEqual(pixels), "and gives the same picture");
        w.Close();
    }
}
