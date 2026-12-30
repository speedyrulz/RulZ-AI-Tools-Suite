// Window tests for 1.8.0: empty slots, Keep rows and columns, grids from folders and the Arrange menu.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static partial class WindowTests
{
    static void SlotTests(string dir, List<string> files)
    {
        GapsInANormalGrid(files);
        KeepingPlaces(files);
        Swapping(files);
        AskingFirst(files);
        ArrangeMenus(files);
        GapsInTheExportWindow(files);
        FromFolders(dir);
        FromFoldersChoices(dir);
        FromFoldersStopped(dir);
        FromFoldersWhileLoading(dir);
        KeepIsNotRemembered();
    }

    /// <summary>The slots as text: the number of each test image (img3 is 3), - for an empty one.</summary>
    static string Slots(MainWindow w) => string.Join(" ", Cells(w).Select(c => c.IsEmpty ? "-" : c.Image.Name.Replace("img", "")));
    static int IdOf(MainWindow w, int img) => Cells(w).Single(c => !c.IsEmpty && c.Image.Name == "img" + img).Id;

    /// <summary>Does something that is one undo step, and checks that undo and redo go exactly back and forth.</summary>
    static void Step(MainWindow w, string what, Action act, string slots)
    {
        string before = Shown(w), wrong;
        act();
        Check(Slots(w) == slots, $"{what}: {Slots(w)} (expected {slots})");
        string after = Shown(w);
        w.Undo();
        PumpUntil(() => PreviewsLoaded(w), 10000);
        Check(Shown(w) == before && InStep(w, out _), $"undoing {what} gives the grid before it:\n  {Shown(w)}\n  {before}");
        w.Redo();
        PumpUntil(() => PreviewsLoaded(w), 10000);
        Check(Shown(w) == after, "redoing gives it again: " + what);
        Check(InStep(w, out wrong), $"the window shows it after {what} (not: {wrong})");
    }

    static bool PreviewsLoaded(MainWindow w) => Get<Dictionary<int, BitmapSource>>(w, "thumbs").Count == Cells(w).Count(c => !c.IsEmpty);
    static List<ImageItem> Read(IEnumerable<string> files) => files.Select(ImageLoader.ReadInfo).ToList();

    static void GapsInANormalGrid(List<string> files)
    {
        var w = WithImages(files.Take(5));
        var canvas = Get<Canvas>(w, "canvas");
        void LeaveGap(int img) => Call(w, "LeaveGap", IdOf(w, img));
        Check(!canvas.Children.OfType<GapLayer>().Any(), "no outlines without empty slots");
        Step(w, "leaving a gap", () => LeaveGap(2), "1 - 3 4 5");
        Check(canvas.Children.OfType<GapLayer>().Count() == 1 && Get<List<Image>>(w, "tileImages")[1].Source == null, "an empty slot shows an outline and no image");
        Call(w, "Select", 1);
        Check(Status(w).Contains("empty slot in row 1, column 2") && Get<int>(w, "selected") == 1, "it can be selected: " + Status(w));
        var info = Get<TextBlock>(w.CurrentLayout, "infoText").Text;
        Check(info.StartsWith("4 images, 1 empty slot · 3 × 2 grid"), "the numbers count images and gaps apart: " + info);
        var menu = (ContextMenu)Call(w, "TileMenu", Cells(w)[1]);
        Check(Headers(menu).SequenceEqual(new[] { "Remove gap" }) && ((MenuItem)menu.Items[0]).IsEnabled, "its menu only removes it");
        Call(w, "EditText", Cells(w)[1].Id);
        Call(w, "SetText", Cells(w)[1].Id, "x");
        Check(Cells(w)[1].Text == null, "it has no text to edit");
        Call(w, "SetZoom", 2.0, true);
        Pump(300); // sharpening skips it
        w.FitNow();

        Step(w, "dragging an image onto a gap", () => Call(w, "MoveTile", 3, 1), "1 4 3 - 5");
        Step(w, "dragging the last image onto a gap", () => Call(w, "MoveTile", 4, 3), "1 4 3 5");
        Step(w, "dragging an image onto another", () => Call(w, "MoveTile", 3, 0), "5 1 4 3");
        Step(w, "removing the last image and leaving a gap", () => LeaveGap(3), "5 1 4");
        LeaveGap(1);
        Step(w, "dropping one file on a gap", () => Call(w, "InsertImages", 1, Read(files.Skip(5).Take(1))), "5 6 4");
        LeaveGap(6);
        Step(w, "dropping two files on a gap", () => Call(w, "InsertImages", 1, Read(files.Take(2))), "5 1 2 - 4");
        Call(w, "Select", 3);
        Step(w, "removing a gap", w.RemoveSelected, "5 1 2 4");
        LeaveGap(1);
        Step(w, "sorting", w.SortByName, "2 4 5");
        Call(w, "LeaveGap", IdOf(w, 4));
        Call(w, "Select", 2);
        Step(w, "removing the image after a gap", w.RemoveSelected, "2");
        Step(w, "leaving a gap for the only image", () => LeaveGap(2), "");
        Check(!canvas.Children.OfType<GapLayer>().Any() && UndoName(w) == "remove", "a grid without images is an empty grid");
        w.Close();
    }

    static void KeepingPlaces(List<string> files)
    {
        var w = WithImages(files.Take(5));
        Check(w.keepCheck.IsVisible && w.keepCheck.IsChecked == false && !Now(w).KeepPlaces, "Keep rows and columns is in the panel, and off");
        Step(w, "keeping rows and columns", () => w.keepCheck.IsChecked = true, "1 2 3 4 5 -");
        Step(w, "removing keeps the others in place", () => { Call(w, "Select", 1); w.RemoveSelected(); }, "1 - 3 4 5 -");
        Call(w, "Select", 1);
        w.RemoveSelected();
        Check(Slots(w) == "1 - 3 4 5 -" && Status(w).Contains("empty already"), "removing a gap would shift the rest, so it says why not: " + Status(w));
        var gap = (MenuItem)((ContextMenu)Call(w, "TileMenu", Cells(w)[1])).Items[0];
        Check((string)gap.Header == "Remove gap" && !gap.IsEnabled && gap.ToolTip != null, "and the menu item is off");
        Check(Headers((ContextMenu)Call(w, "TileMenu", Cells(w)[0])).SequenceEqual(new[] { "Edit text", "Move right", "Move down", "Remove and leave a gap", "Show in File Explorer", "Mark a detail…" }), "an image's menu only removes it with a gap");
        Step(w, "dragging swaps", () => Call(w, "MoveTile", 0, 4), "5 - 3 4 1 -");
        Step(w, "dragging onto a gap", () => Call(w, "MoveTile", 0, 5), "- - 3 4 1 5");
        Check(Get<int>(w, "selected") == 5 || Get<int>(w, "selected") == -1, "the selection follows");

        Check((int)Call(w, "FirstSlot", 2) == 0 && (int)Call(w, "FirstSlot", 1) == 1 && (int)Call(w, "FirstSlot", -1) == -1, "the marker shows the slot a dropped file will fill");
        Step(w, "a file fills the gap it is dropped on", () => Call(w, "InsertImages", 1, Read(files.Skip(5).Take(1))), "- 6 3 4 1 5");
        Step(w, "files that don't fit start a new row", () => Call(w, "InsertImages", 2, Read(new[] { files[1], files[6] })), "2 6 3 4 1 5 7 - -");
        Check((int)Call(w, "FirstSlot", 0) == 7, "the next gap is in the new row");
        Step(w, "leaving another gap", () => Call(w, "LeaveGap", IdOf(w, 6)), "2 - 3 4 1 5 7 - -");
        Call(w, "LeaveGap", IdOf(w, 5));
        Step(w, "filling from the drop point on, then the others", () => Call(w, "InsertImages", 8, Read(new[] { files[4], files[5] })), "2 6 3 4 1 - 7 - 5");

        // Through AddFiles, dropped on a gap.
        w.AddFiles(new[] { files[0] }, 5);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Check(Slots(w) == "2 6 3 4 1 1 7 - 5", "a dropped file fills the gap it is dropped on: " + Slots(w));

        Step(w, "switching it off drops only the gaps at the end", () => w.keepCheck.IsChecked = false, "2 6 3 4 1 1 7 - 5");
        w.keepCheck.IsChecked = true;
        Step(w, "Clear All", w.ClearAllNow, "");
        Check(!Now(w).KeepPlaces && w.keepCheck.IsChecked == false, "an empty grid has nothing to keep");
        w.Close();
    }

    static void Swapping(List<string> files)
    {
        var w = WithImages(files.Take(5));
        w.colLabelsBox.Text = "A" + Environment.NewLine + "B";
        w.rowLabelsBox.Text = "one";
        w.colLabelsCheck.IsChecked = false;
        string start = Shown(w);
        Step(w, "swapping rows and columns", w.SwapRowsAndColumns, "1 4 2 5 3");
        Check(Now(w).Columns == 2 && w.rowLabelsBox.Text.Replace("\r", "") == "A\nB" && w.colLabelsBox.Text == "one", "the labels go along");
        Check(Now(w).ShowColLabels && !Now(w).ShowRowLabels, "and whether they are shown");
        Step(w, "swapping back", w.SwapRowsAndColumns, "1 2 3 4 5");
        Check(Shown(w) == start, $"swapping twice gives the same grid:\n  {Shown(w)}\n  {start}");

        // Gaps, columns without images, and Keep rows and columns.
        Call(w, "LeaveGap", IdOf(w, 2));
        w.columnsBox.Value = 7;
        start = Shown(w);
        Step(w, "swapping a grid with empty columns", w.SwapRowsAndColumns, "1 - 3 4 5 - -");
        w.SwapRowsAndColumns();
        Check(Shown(w) == start, "gives those back too: " + Slots(w));
        w.columnsBox.Value = 3;
        w.keepCheck.IsChecked = true;
        start = Shown(w);
        Step(w, "swapping with Keep rows and columns", w.SwapRowsAndColumns, "1 4 - 5 3 -");
        w.SwapRowsAndColumns();
        Check(Shown(w) == start && Now(w).KeepPlaces, "and back: " + Slots(w));
        w.Close();
    }

    static void Press(Window d, string button) =>
        Descendants(d).OfType<Button>().Single(b => (b.Content as string) == button).RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));

    // Changing the columns, or sorting, would move images under other labels: asked first.
    static void AskingFirst(List<string> files)
    {
        var w = ShowWindow();
        w.SwitchLook(true); // its messages are windows of the app
        Check(w.keepCheck.IsVisible || w.keepCheck.Parent != null, "the new look has the option too");
        w.AddFiles(files.Take(5));
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        w.keepCheck.IsChecked = true;
        string start = Shown(w);
        int asked = 0, usual = MainWindow.AskColumnsMs;
        void Answering(string button, Action act)
        {
            int before = asked;
            WithDialog(d => { asked++; Press(d, button); }, () => { act(); PumpUntil(() => asked > before, 5000); });
            Pump(200);
        }
        try
        {
            MainWindow.AskColumnsMs = 100;
            Answering("Cancel", () => { w.columnsBox.Value = 4; w.columnsBox.Value = 5; });
            Check(asked == 1 && Shown(w) == start && w.columnsBox.Value == 3, $"changing the columns asks once, and Cancel puts the number back ({asked}, {w.columnsBox.Value})");
            Answering("Change columns", () => w.columnsBox.Value = 2);
            Check(asked == 2 && Slots(w) == "1 2 3 4 5" && Now(w).Columns == 2 && !Now(w).KeepPlaces && w.keepCheck.IsChecked == false, "OK changes them and switches the option off: " + Slots(w));
            w.Undo();
            Check(Shown(w) == start && w.columnsBox.Value == 3 && w.keepCheck.IsChecked == true, "in one step");

            w.columnsBox.Value = 4;
            w.Undo(); // before the question comes: the number goes back, and nothing is asked
            WithDialog(d => asked++, () => Pump(400));
            Check(asked == 2, "an undo before the question takes it back");
            w.Redo();
            Check(Shown(w) == start, "and forth");

            Answering("Cancel", w.SortByName);
            Check(asked == 3 && Shown(w) == start, "sorting asks too");
            Call(w, "LeaveGap", IdOf(w, 3));
            Answering("Sort", w.SortByName);
            Check(asked == 4 && Slots(w) == "1 2 4 5" && !Now(w).KeepPlaces && w.keepCheck.IsChecked == false, "and closes the gaps: " + Slots(w));
            WithDialog(d => asked++, () => { w.SortByName(); w.columnsBox.Value = 4; Pump(400); });
            Check(asked == 4 && Now(w).Columns == 4, "with the option off nothing is asked");
        }
        finally
        {
            MainWindow.AskColumnsMs = usual;
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void ArrangeMenus(List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Pump(100);
            var button = Get<Button>(w.CurrentLayout, "arrangeButton");
            Check(button.IsVisible && button.ActualWidth > 0, "the Arrange button is there");
            var items = w.ArrangeMenu().Items.OfType<MenuItem>().ToList();
            Check(items.Select(i => (string)i.Header).SequenceEqual(new[] { "From folders…", "Swap rows and columns", "By numbers in the names…", "Text from generation settings…", "Sort A–Z" })
                && items[0].IsEnabled && !items[1].IsEnabled && !items[2].IsEnabled && !items[3].IsEnabled && !items[4].IsEnabled, "with an empty grid only From folders is on");
            var menu = w.ShowArrangeMenu(button);
            Check(menu.IsOpen && menu.PlacementTarget == button, "the menu opens under its button");
            menu.IsOpen = false;
            Pump(50);
            Insert(w, Read(files.Take(3).Reverse()));
            Click(w.ArrangeMenu(), "Sort A–Z");
            Check(Slots(w) == "1 2 3", "its Sort sorts: " + Slots(w));
            Click(w.ArrangeMenu(), "Swap rows and columns");
            Check(Now(w).Columns == 1 && w.columnsBox.Value == 1, "and its Swap swaps");

            var one = ImageLoader.ReadInfo(files[0]);
            Insert(w, Enumerable.Repeat(one, 97));
            Check(((MenuItem)w.ArrangeMenu().Items[1]).IsEnabled, "100 rows can be swapped");
            Insert(w, new[] { one });
            var swap = (MenuItem)w.ArrangeMenu().Items[1];
            Check(!swap.IsEnabled && ((string)swap.ToolTip).Contains("101 rows"), "101 can't, and it says why: " + swap.ToolTip);
            string before = Shown(w);
            w.SwapRowsAndColumns();
            Check(Shown(w) == before, "nor any other way");
            w.SwitchLook(false);
            w.Close();
        }
    }

    // The export window with gaps: its preview is drawn, and only real files are looked for.
    static void GapsInTheExportWindow(List<string> files)
    {
        var w = WithImages(files.Take(4));
        w.SwitchLook(true);
        Call(w, "LeaveGap", IdOf(w, 2));
        var items = (List<ImageItem>)Call(w, "ItemsToDraw");
        Check(items.Count == 4 && items[1].IsEmpty, "the export gets the empty slot");
        var ex = new ExportWindow(w, Now(w).ForExport(items.Count), items) { ShowActivated = false };
        ex.Show();
        var preview = Get<Image>(ex, "previewImg");
        Check(PumpUntil(() => preview.Source != null, 10000), "the preview is drawn: " + Get<TextBlock>(ex, "previewNote").Text);
        items[0].Path += ".gone";
        string said = null;
        WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => { Call(ex, "Save"); PumpUntil(() => said != null, 5000); });
        Check(said != null && said.Contains("img1.jpg.gone") && !said.Contains("img3"), "only the missing image is listed: " + said);
        ex.Close();
        w.SwitchLook(false);
        w.Close();
    }

    static string Solid(string folder, string name, Color c)
    {
        Directory.CreateDirectory(folder);
        const int width = 40, height = 30;
        var px = new byte[width * height * 3];
        for (int i = 0; i < px.Length; i += 3) { px[i] = c.B; px[i + 1] = c.G; px[i + 2] = c.R; }
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(width, height, 96, 96, PixelFormats.Bgr24, null, px, width * 3)));
        string path = Path.Combine(folder, name);
        using (var fs = File.Create(path)) enc.Save(fs);
        return path;
    }

    /// <summary>Drops folders on the window and answers the questions: the folder window by <paramref name="answer"/>, messages by closing them. Returns the messages' text. Use it in the new look.</summary>
    static string Drop(MainWindow w, string[] paths, Action<FolderWindow> answer, bool asked = false)
    {
        string said = "";
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(50) };
        timer.Tick += (s, e) =>
        {
            foreach (var f in Application.Current.Windows.OfType<FolderWindow>().Where(d => d.IsLoaded).ToList())
            {
                try { answer(f); }
                finally { if (f.IsVisible) f.Close(); }
            }
        };
        timer.Start();
        try
        {
            WithDialog(d => said += string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () =>
            {
                w.AddFiles(paths, -1, asked);
                Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the folders are dealt with");
            });
        }
        finally { timer.Stop(); }
        return said;
    }

    static void Ok(FolderWindow f)
    {
        Check(f.okButton.IsEnabled, "OK is on: " + f.warning.Text);
        f.okButton.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
    }

    // Three folders, one without an image the others have and one with a file that can't be opened.
    static void FromFolders(string dir)
    {
        string root = Path.Combine(dir, "steps");
        string[] steps = { "step1", "step2", "step10" }, names = { "a", "b", "c" };
        Color Of(int r, int c) => Color.FromRgb((byte)(60 + r * 90), (byte)(60 + c * 90), 30);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                if (!(r == 1 && c == 1)) Solid(Path.Combine(root, steps[r]), names[c] + ".png", Of(r, c));
        File.WriteAllText(Path.Combine(root, "step10", "a.png"), "not an image");
        var paths = new[] { "step10", "step2", "step1" }.Select(s => Path.Combine(root, s)).ToArray();

        var w = ShowWindow();
        w.SwitchLook(true);
        Insert(w, Read(new[] { Path.Combine(root, "step1", "a.png") }));
        Pump(50);
        w.rowLabelsBox.Text = "old";
        w.colLabelsCheck.IsChecked = false;
        string before = Shown(w), summary = null;
        long usual = Renderer.BandBytes;
        try
        {
            foreach (bool rows in new[] { true, false })
            {
                string said = Drop(w, paths, f =>
                {
                    Check(f.rowsRadio.IsChecked == true && f.nameRadio.IsChecked == true, "it starts with a row per folder, by name");
                    if (!rows) f.columnsRadio.IsChecked = true;
                    summary = f.summary.Text;
                    Check(f.warning.Text.Contains("replaces"), "it says that the grid is replaced: " + f.warning.Text);
                    Ok(f);
                });
                Check(summary == "3 folders, 3 names, 1 empty slot", "it counts them: " + summary);
                Check(said.Contains("a.png") && said.Contains("left empty"), "the file that can't be opened is listed: " + said);
                Check(Status(w) == "Made a 3 × 3 grid from 3 folders, with 2 empty slots. 1 could not be opened.", "the status: " + Status(w));
                var cells = Cells(w);
                var S = Now(w);
                Check(S.KeepPlaces && w.keepCheck.IsChecked == true && S.Columns == 3 && S.ShowColLabels && S.ShowRowLabels, "the grid keeps its rows and columns, and shows its labels");
                Check((rows ? S.RowLabels : S.ColLabels).SequenceEqual(steps) && (rows ? S.ColLabels : S.RowLabels).SequenceEqual(names), "folders and file names are the labels");
                Check(InStep(w, out string wrong), "the window shows it (not: " + wrong + ")");

                var items = (List<ImageItem>)Call(w, "ItemsToDraw");
                var export = S.ForExport(cells.Count);
                var layout = GridLayout.Compute(export, items);
                var whole = new FormatConvertedBitmap(Renderer.Render(export, items, 1, false, null), PixelFormats.Bgr24, null, 0);
                Renderer.BandBytes = 0;
                using (var bands = new Renderer.BandedPicture(export, items, 1, false, false, null))
                {
                    Renderer.BandBytes = usual;
                    int stride = bands.PixelWidth * 3;
                    byte[] a = new byte[stride * bands.PixelHeight], b = new byte[a.Length];
                    whole.CopyPixels(a, stride, 0);
                    bands.CopyPixels(new Int32Rect(0, 0, bands.PixelWidth, bands.PixelHeight), b, stride, 0);
                    for (int i = 0; i < 9; i++)
                    {
                        int folder = rows ? i / 3 : i % 3, name = rows ? i % 3 : i / 3;
                        bool empty = (folder == 1 && name == 1) || (folder == 2 && name == 0);
                        Check(cells[i].IsEmpty == empty && (empty || cells[i].Image.Path == Path.GetFullPath(Path.Combine(root, steps[folder], names[name] + ".png"))), $"slot {i} holds the right file");
                        var r = layout.CellRect(i);
                        int at = (int)(r.Y + r.Height / 2) * stride + (int)(r.X + r.Width / 2) * 3;
                        var want = empty ? Colors.White : Of(folder, name);
                        foreach (var px in new[] { a, b })
                            Check(px[at] == want.B && px[at + 1] == want.G && px[at + 2] == want.R, $"slot {i} is right in the saved image, drawn {(px == a ? "whole" : "in bands")}");
                    }
                }
                string after = Shown(w);
                w.Undo();
                Check(Shown(w) == before, "one undo brings the old grid back");
                PumpUntil(() => PreviewsLoaded(w), 10000);
                w.Redo();
                Check(Shown(w) == after, "and one redo the new one");
                PumpUntil(() => PreviewsLoaded(w), 10000);
                w.Undo();
                PumpUntil(() => PreviewsLoaded(w), 10000);
            }
        }
        finally { Renderer.BandBytes = usual; w.SwitchLook(false); w.Close(); }
        Directory.Delete(root, true); // fails if a file was left open
    }

    static void FromFoldersChoices(string dir)
    {
        string root = Path.Combine(dir, "choices");
        string a = Path.Combine(root, "A"), b = Path.Combine(root, "B"), bad = Path.Combine(root, "bad"), bad2 = Path.Combine(root, "bad2");
        foreach (var f in new[] { "x1.png", "x2.png", "a name that is much too long for a label.png" }) Solid(a, f, Colors.Red);
        foreach (var f in new[] { "y1.png", "y2.png" }) Solid(b, f, Colors.Blue);
        foreach (var d in new[] { bad, bad2 })
        {
            Directory.CreateDirectory(d);
            File.WriteAllText(Path.Combine(d, "x.png"), "not an image");
        }
        // Both looks, without a file that can't be opened: the old look's message is not a window the test can close.
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Drop(w, new[] { b, a }, f =>
            {
                Check(f.positionRadio.IsChecked == true && f.summary.Text == "2 folders, 3 positions, 1 empty slot", "names that don't match are lined up by position: " + f.summary.Text);
                f.nameRadio.IsChecked = true;
                Check(f.summary.Text == "2 folders, 5 names, 5 empty slots" && f.Chosen.ColLabels.Count == 0, "by name can still be chosen: " + f.summary.Text);
                Check(f.ActualHeight <= SystemParameters.WorkArea.Height + 1, $"the window fits the screen ({f.ActualHeight})");
                f.addRadio.IsChecked = true;
                Check(!f.nameRadio.IsEnabled && f.Chosen == null && f.summary.Text == "5 images from 2 folders, one after another.", "just adding needs no lining up: " + f.summary.Text);
                Ok(f);
            });
            Check(Cells(w).Count == 5 && !Now(w).KeepPlaces && Cells(w)[0].Image.Name == "y1" && UndoName(w) == "adding 5 images", "just adding works as it always did");

            string before = Shown(w);
            Drop(w, new[] { a, b }, f => f.Close());
            Check(Shown(w) == before && Status(w) == "Nothing was added.", "Cancel changes nothing: " + Status(w));

            Drop(w, new[] { root }, f => { f.columnsRadio.IsChecked = true; f.addRadio.IsChecked = true; f.Close(); });
            Drop(w, new[] { a, Path.Combine(b, "y1.png") }, f => Check(false, "a folder and a loose image are just added"));
            Check(Cells(w).Count == 9, "all of them: " + Cells(w).Count);
            w.SwitchLook(false);
            w.Close();
        }

        // 20 folders of 26 images, all with a name of their own: one grid by position, but 10,400 slots by name.
        {
            string many = Path.Combine(root, "many");
            for (int d = 0; d < 20; d++)
            {
                Directory.CreateDirectory(Path.Combine(many, "f" + d));
                for (int k = 0; k < 26; k++) File.WriteAllText(Path.Combine(many, "f" + d, $"f{d}_{k}.png"), "only listed, never opened");
            }
            var w = ShowWindow();
            w.SwitchLook(true);
            Drop(w, new[] { many }, f =>
            {
                Check(f.positionRadio.IsChecked == true && f.okButton.IsEnabled, "by position they fit: " + f.warning.Text);
                f.nameRadio.IsChecked = true;
                foreach (var direction in new[] { f.rowsRadio, f.columnsRadio })
                {
                    direction.IsChecked = true;
                    f.UpdateLayout();
                    Check(!f.okButton.IsEnabled && f.warning.Text == $"That takes {10400:N0} slots, and a grid holds at most {10000:N0}. Choose \"By position\" instead.", "a grid that could never be saved can't be made: " + f.warning.Text);
                    Check(f.summary.Text == $"20 folders, 520 names, {9880:N0} empty slots", "and what it would take is shown: " + f.summary.Text);
                }
                f.positionRadio.IsChecked = true;
                Check(f.okButton.IsEnabled, "the other choice turns OK on again");
                f.Close();
            });
            w.SwitchLook(false);
            w.Close();
        }

        {
            var w = ShowWindow();
            w.SwitchLook(true);
            Insert(w, Read(new[] { Path.Combine(a, "x1.png") }));
            string before = Shown(w);
            string said = Drop(w, new[] { bad, bad2 }, Ok);
            Check(Shown(w) == before && said.Contains("x.png"), "when nothing can be opened the grid stays as it was");
            said = Drop(w, new[] { a }, f => Check(false, "one folder can't be lined up"), asked: true);
            Check(Shown(w) == before && said.Contains("two or more folders"), "picking one folder of images explains itself: " + said);

            MainWindow.PickFolders = owner => new[] { a, b };
            try
            {
                bool opened = false;
                var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(50) };
                timer.Tick += (s, e) => { foreach (var f in Application.Current.Windows.OfType<FolderWindow>().Where(d => d.IsLoaded).ToList()) { opened = true; Ok(f); } };
                timer.Start();
                try { Click(w.ArrangeMenu(), "From folders…"); PumpUntil(() => Get<int>(w, "loading") == 0, 20000); }
                finally { timer.Stop(); }
                Check(opened && Cells(w).Count == 6 && Now(w).Columns == 3 && Now(w).RowLabels.SequenceEqual(new[] { "A", "B" }) && Now(w).ColLabels.Count == 0,
                    "Arrange > From folders does the same, and names that aren't used leave no labels");
            }
            finally { MainWindow.PickFolders = FolderPicker.Ask; }
            w.SwitchLook(false);
            w.Close();
        }

        // Too many columns: refused, with the way that does fit.
        string wide = Path.Combine(root, "wide");
        string[] two = { Path.Combine(wide, "1"), Path.Combine(wide, "2") };
        foreach (var d in two)
        {
            Directory.CreateDirectory(d);
            for (int i = 0; i < 101; i++) File.WriteAllText(Path.Combine(d, i + ".png"), "");
        }
        var win = ShowWindow();
        Drop(win, two, f =>
        {
            Check(f.columnsRadio.IsChecked == true && f.okButton.IsEnabled, "it starts with the direction that fits");
            f.rowsRadio.IsChecked = true;
            Check(!f.okButton.IsEnabled && f.warning.Text.Contains("101 columns") && f.warning.Text.Contains("Each folder is a column"), "the other is refused: " + f.warning.Text);
            f.addRadio.IsChecked = true;
            Check(f.okButton.IsEnabled && f.warning.Text == "", "just adding is always possible");
            f.Close();
        });
        win.Close();
        Directory.Delete(root, true);
    }

    // Clear All while folders are listed or read: nothing is asked any more, and nothing appears.
    static void FromFoldersStopped(string dir)
    {
        string root = Path.Combine(dir, "stopped");
        string[] two = { Path.Combine(root, "1"), Path.Combine(root, "2") };
        foreach (var d in two) for (int i = 0; i < 10; i++) Solid(d, i + ".png", Colors.Red);
        var w = ShowWindow();
        w.SwitchLook(true);
        int windows = 0, read = 0;
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(30) };
        timer.Tick += (s, e) => { foreach (var f in Application.Current.Windows.OfType<FolderWindow>().Where(d => d.IsLoaded).ToList()) { windows++; Ok(f); } };
        timer.Start();
        ImageLoader.ReadOne = path => { Interlocked.Increment(ref read); Thread.Sleep(50); return ImageLoader.ReadInfo(path); };
        try
        {
            w.AddFiles(two);
            w.ClearAllNow();
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the listing ends");
            Pump(100);
            Check(windows == 0 && Cells(w).Count == 0 && Status(w) == "Cleared.", "Clear All while the folders are listed asks nothing: " + Status(w));

            w.AddFiles(two);
            Check(PumpUntil(() => Volatile.Read(ref read) > 0, 20000), "the files are being read");
            w.ClearAllNow();
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the reading ends");
            Check(windows == 1 && Cells(w).Count == 0 && !Now(w).KeepPlaces && Status(w) == "Cleared.", "Clear All while they are read leaves the grid empty: " + Status(w));
        }
        finally
        {
            timer.Stop();
            ImageLoader.ReadOne = ImageLoader.ReadInfo;
            w.SwitchLook(false);
            w.Close();
        }
        Directory.Delete(root, true);
    }

    // A load that was still running when the folders were chosen doesn't fill their empty slots, and the number of columns
    // goes with the grid.
    static void FromFoldersWhileLoading(string dir)
    {
        string root = Path.Combine(dir, "while loading"), loose = Path.Combine(root, "loose");
        string[] two = { Path.Combine(root, "1"), Path.Combine(root, "2") };
        foreach (var f in new[] { "a.png", "b.png", "c.png", "d.png" }) Solid(two[0], f, Colors.Red);
        foreach (var f in new[] { "a.png", "b.png" }) Solid(two[1], f, Colors.Blue);
        Solid(loose, "late.png", Colors.Lime);
        var w = ShowWindow();
        w.SwitchLook(true);
        int usual = Now(w).Columns;
        var go = new ManualResetEventSlim();
        ImageLoader.ReadOne = path => { if (path.EndsWith("late.png")) go.Wait(20000); return ImageLoader.ReadInfo(path); };
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(30) };
        timer.Tick += (s, e) => { foreach (var f in Application.Current.Windows.OfType<FolderWindow>().Where(d => d.IsLoaded).ToList()) Ok(f); };
        timer.Start();
        try
        {
            w.AddFiles(new[] { Path.Combine(loose, "late.png") });
            Pump(100);
            w.AddFiles(two);
            Check(PumpUntil(() => Cells(w).Count == 8, 20000), "the folders are done first");
            string grid = Shown(w);
            go.Set();
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "then the image from before");
            Check(Shown(w) == grid && Cells(w).Count(c => c.IsEmpty) == 2, "which stays out of the folders' empty slots");
            Check(Now(w).Columns == 4 && usual != 4, "the grid has a column per name");
            w.ClearAllNow();
            Check(Now(w).Columns == usual && w.columnsBox.Value == usual, "the next grid starts with the usual columns: " + Now(w).Columns);
            w.Undo();
            Check(Shown(w) == grid, "and an undo brings the grid back with its own");
        }
        finally
        {
            go.Set();
            timer.Stop();
            ImageLoader.ReadOne = ImageLoader.ReadInfo;
            PumpUntil(() => PreviewsLoaded(w), 10000);
            w.SwitchLook(false);
            w.Close();
        }
        Directory.Delete(root, true);
    }

    static void KeepIsNotRemembered()
    {
        var kept = new Settings();
        LayoutOptions.Store(new GridSettings { Columns = 5 }, kept);
        Check(!LayoutOptions.Store(new GridSettings { Columns = 37, KeepPlaces = true }, kept), "the columns of a grid that keeps them are not the next start's");
        var s = new GridSettings();
        LayoutOptions.Read(kept, s);
        Check(s.Columns == 5 && !s.KeepPlaces, "nor is Keep rows and columns");
    }
}
