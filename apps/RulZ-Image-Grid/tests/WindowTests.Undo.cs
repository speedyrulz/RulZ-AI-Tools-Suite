// Window tests for 1.7.0: undo and redo, the text under an image, and the layout options that come back.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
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
    static void UndoTests(string dir, List<string> files)
    {
        UndoEverything(files);
        UndoBursts(files);
        UndoWhileLoading(files);
        UndoLoadsPreviews(dir, files);
        UndoKeys(files);
        UndoAfterLookSwitch(files);
        EditingText(files);
        GridButtons();
        RememberedOptions(files);
        CaptionsOnScreen(files);
    }

    static MainWindow WithImages(IEnumerable<string> files, Settings settings = null)
    {
        var w = ShowWindow(settings);
        w.AddFiles(files);
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        Pump(50);
        return w;
    }

    static List<Cell> Cells(MainWindow w) => Get<List<Cell>>(w, "cells");
    static GridSettings Now(MainWindow w) => Get<GridSettings>(w, "S");
    static string UndoName(MainWindow w) => Get<History>(w, "history").UndoName;
    static string RedoName(MainWindow w) => Get<History>(w, "history").RedoName;
    static string Status(MainWindow w) => w.statusText.Text;

    /// <summary>Everything an undo must bring back, as text.</summary>
    static string Shown(MainWindow w)
    {
        var s = Now(w);
        var options = typeof(GridSettings).GetFields().Select(f => f.GetValue(s) is List<string> l ? string.Join("/", l) : f.GetValue(s)?.ToString() ?? "none");
        return string.Join(" ", Cells(w).Select(c => c.Id + ":" + c.Caption)) + " | " + string.Join(" ", options);
    }

    /// <summary>The loaded copy a tile shows a part of, or all of.</summary>
    static ImageSource CopyOf(ImageSource shown) => shown is CroppedBitmap c ? c.Source : shown;

    /// <summary>The controls and the tiles show the current settings and images.</summary>
    static bool InStep(MainWindow w, out string wrong)
    {
        var s = Now(w);
        var cells = Cells(w);
        var tiles = Get<List<Image>>(w, "tileImages");
        var details = Get<List<Image>>(w, "detailImages");
        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs");
        string Lines(IEnumerable<string> l) => string.Join("\n", l);
        var bad = new List<string>();
        void Is(bool ok, string what) { if (!ok) bad.Add(what); }
        Is(w.columnsBox.Value == s.Columns && w.columnsBox.Box.Text == s.Columns.ToString(), "columns");
        Is(w.keepCheck.IsChecked == s.KeepPlaces, "keep rows and columns");
        Is(w.paddingBox.Value == s.Padding, "padding");
        Is(w.captionFontBox.Value == s.CaptionFont && w.labelFontBox.Value == s.LabelFont, "text sizes");
        Is(w.captionLinesBox.Value == s.CaptionLines, "lines of text");
        Is(w.captionsCheck.IsChecked == s.ShowCaptions && w.upscaleCheck.IsChecked == s.Upscale, "switches");
        Is(w.rowHeightCombo.SelectedIndex == (s.FitRows ? 1 : 0) && w.cropCombo.SelectedIndex == s.CropShape, "row height and crop");
        Is(w.detailCombo.SelectedIndex == (s.DetailInstead ? 1 : 0) && w.detailOutlineCheck.IsChecked == s.DetailOutline, "detail options");
        Is(w.detailCombo.IsEnabled == (s.Detail != null) && w.clearDetailButton.IsEnabled == (s.Detail != null) && w.detailOutlineCheck.IsEnabled == (s.Detail != null && !s.DetailInstead), "detail options on or off");
        Is(w.colLabelsCheck.IsChecked == s.ShowColLabels && w.rowLabelsCheck.IsChecked == s.ShowRowLabels, "label switches");
        Is(w.colLabelsBox.Text.Replace("\r", "") == Lines(s.ColLabels) && w.rowLabelsBox.Text.Replace("\r", "") == Lines(s.RowLabels), "labels");
        Is(MainWindow.Backgrounds[w.bgCombo.SelectedIndex].Color == s.Background && w.textColorCombo.SelectedIndex == s.TextColorMode, "colours");
        // On a screen with high scaling a tile can already show its sharp copy.
        var sharp = Get<Dictionary<int, BitmapSource>>(w, "sharp");
        var layout = Get<GridLayout>(w, "layout");
        // The whole copy, or exactly the area of it that the crop shows; and the same for a detail under it.
        bool Shows(int i, BitmapSource copy)
        {
            var parts = layout.Parts(i, cells[i].Image.PixelW, cells[i].Image.PixelH);
            bool Part(PicturePart part, Image element) => element.Width == part.At.Width && element.Height == part.At.Height && (part.IsWhole ? element.Source == copy
                : element.Source is CroppedBitmap c && c.Source == copy && c.SourceRect == part.AreaIn(copy.PixelWidth, copy.PixelHeight));
            return Part(parts[0], tiles[i]) && parts.Length == 1 + (details.Count > 0 ? 1 : 0) && (parts.Length == 1 || Part(parts[1], details[i]));
        }
        Is(details.Count == (s.Detail != null && !s.DetailInstead ? cells.Count : 0) && details.Where((d, i) => cells[i].IsEmpty).All(d => d.Source == null), "details");
        Is(tiles.Count == cells.Count && thumbs.Count == cells.Count(c => !c.IsEmpty) && cells.Select((c, i) => c.IsEmpty ? tiles[i].Source == null
            : thumbs.TryGetValue(c.Id, out var t) && Shows(i, sharp.TryGetValue(c.Id, out var b) ? b : t)).All(x => x), "tiles");
        wrong = string.Join(", ", bad);
        return bad.Count == 0;
    }

    // Every action is one step; undoing them all goes back through every grid there was, and redoing them returns.
    static void UndoEverything(List<string> files)
    {
        var w = ShowWindow();
        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs");
        var states = new List<string> { Shown(w) };
        Check(UndoName(w) == null && RedoName(w) == null, "a new window has nothing to undo");
        void Do(string what, Action act)
        {
            act();
            PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
            Pump(20);
            states.Add(Shown(w));
            Check(states[states.Count - 1] != states[states.Count - 2], what + " changes the grid");
            Check(UndoName(w) != null && RedoName(w) == null, what + " can be undone");
        }
        Do("adding images", () => w.AddFiles(files.Take(4)));
        Do("adding more in the middle", () => w.AddFiles(files.Skip(4), 1));
        Do("moving a tile", () => Call(w, "MoveTile", 5, 0));
        Check(Status(w).StartsWith("Moved \"") && Get<int>(w, "selected") == 0, "a moved tile stays selected: " + Status(w));
        Do("sorting", w.SortByName);
        Do("removing a tile", () => { Call(w, "Select", 2); w.RemoveSelected(); });
        Do("a text", () => Call(w, "SetText", Cells(w)[1].Id, "My text"));
        Do("columns", () => w.columnsBox.Value = 2);
        Do("padding", () => w.paddingBox.Value += 10);
        Do("the background", () => w.bgCombo.SelectedIndex = 3);
        Do("a transparent background", () => w.bgCombo.SelectedIndex = 4);
        Do("the text colour", () => w.textColorCombo.SelectedIndex = 2);
        Do("enlarging", () => w.upscaleCheck.IsChecked = false);
        Do("fitting each row", () => w.rowHeightCombo.SelectedIndex = 1);
        Check(UndoName(w) == "row height", "a row height is one step: " + UndoName(w));
        Do("a crop", () => w.cropCombo.SelectedIndex = 1);
        Check(UndoName(w) == "crop to shape", "and so is a crop: " + UndoName(w));
        Do("another crop", () => w.cropCombo.SelectedIndex = 7);
        Do("a detail", () => Mark(w, 1, d => Drag(d, 60, 40, 240, 200)));
        Check(UndoName(w) == "marking a detail", "and so is a detail: " + UndoName(w));
        Do("the detail instead", () => w.detailCombo.SelectedIndex = 1);
        Do("the detail under again", () => w.detailCombo.SelectedIndex = 0);
        Do("no outline", () => w.detailOutlineCheck.IsChecked = false);
        Do("no detail", w.ClearDetail);
        Do("another detail", () => Mark(w, 0, d => Drag(d, 10, 20, 400, 60)));
        Do("file names off", () => w.captionsCheck.IsChecked = false);
        Do("file names on", () => w.captionsCheck.IsChecked = true);
        Do("the file name size", () => w.captionFontBox.Value += 6);
        Do("lines of text", () => w.captionLinesBox.Value = 3);
        Do("the label size", () => w.labelFontBox.Value += 6);
        Do("column labels", () => w.colLabelsBox.Text = "A" + Environment.NewLine + "B");
        Do("row labels", () => w.rowLabelsBox.Text = "one");
        Do("column labels off", () => w.colLabelsCheck.IsChecked = false);
        Do("row labels off", () => w.rowLabelsCheck.IsChecked = false);
        Do("auto-size", w.AutoSizeNow);
        Do("clearing", w.ClearAllNow);

        int steps = states.Count - 1;
        for (int i = steps - 1; i >= 0; i--)
        {
            string name = UndoName(w);
            w.Undo();
            Check(Status(w) == $"Undid: {name}.", "an undo says what it undid: " + Status(w));
            Check(PumpUntil(() => thumbs.Count == Cells(w).Count, 10000), "the previews are back after undoing " + name);
            Check(Shown(w) == states[i], $"undoing {name} gives the grid before it:\n  {Shown(w)}\n  {states[i]}");
            Check(InStep(w, out string wrong), $"the window shows it after undoing {name} (not: {wrong})");
        }
        Check(UndoName(w) == null && Cells(w).Count == 0, "every step was one action");
        w.Undo();
        Check(Status(w) == "Nothing to undo." && Shown(w) == states[0], "an undo too many does nothing");
        Pump(50);
        Check(RedoName(w) != null, "showing the settings in the controls records no new steps");
        for (int i = 1; i <= steps; i++)
        {
            string name = RedoName(w);
            w.Redo();
            Check(Status(w) == $"Redid: {name}.", "a redo says what it redid: " + Status(w));
            PumpUntil(() => thumbs.Count == Cells(w).Count, 10000);
            Check(Shown(w) == states[i], "redoing gives the grid after " + name);
            Check(InStep(w, out string wrong), $"the window shows it after redoing {name} (not: {wrong})");
        }
        w.Redo();
        Check(Status(w) == "Nothing to redo." && Shown(w) == states[steps], "a redo too many does nothing");

        // A new change after an undo: the undone steps are gone.
        w.Undo();
        w.columnsBox.Value = 7;
        Check(RedoName(w) == null && UndoName(w) == "columns", "a change after an undo ends the redoing");

        // The same tile stays selected.
        PumpUntil(() => thumbs.Count == Cells(w).Count, 10000);
        int last = Cells(w).Count - 1, id = Cells(w)[last].Id;
        Call(w, "MoveTile", last, 0);
        w.Undo();
        Check(Get<int>(w, "selected") == last && Cells(w)[last].Id == id, "the selected tile stays selected where the undo puts it");
        w.Close();
    }

    // Typing in a box, or holding a number button, is one step; two changes with a pause between them are two.
    static void UndoBursts(List<string> files)
    {
        var w = WithImages(files.Take(3));
        int usual = History.BurstMs;
        try
        {
            History.BurstMs = 60000; // however slow the machine is
            int columns = Now(w).Columns;
            for (int i = 0; i < 5; i++) { w.columnsBox.Value++; Pump(10); }
            foreach (var t in new[] { "L", "Le", "Left" }) { w.colLabelsBox.Text = t; Pump(10); }
            foreach (var t in new[] { "T", "To", "Top" }) { w.rowLabelsBox.Text = t; Pump(10); }
            w.Undo();
            Check(w.rowLabelsBox.Text == "" && w.colLabelsBox.Text == "Left", "typing a row label is one step");
            w.Undo();
            Check(w.colLabelsBox.Text == "" && Now(w).Columns == columns + 5, "typing a column label is one step");
            Check(Get<Canvas>(w, "canvas").Children.OfType<TextBlock>().First().Text == "Column 1", "and its header shows it undone");
            w.Undo();
            Check(Now(w).Columns == columns && UndoName(w).StartsWith("adding"), "holding a number button is one step");

            w.columnsBox.Value = columns + 1;
            w.columnsBox.Value = columns;
            Check(UndoName(w).StartsWith("adding"), "a change taken back at once is no step");

            History.BurstMs = -1; // always a pause
            w.columnsBox.Value = 5;
            w.columnsBox.Value = 6;
            w.Undo();
            Check(Now(w).Columns == 5, "after a pause it is a new step");
        }
        finally { History.BurstMs = usual; w.Close(); }
    }

    // An undo leaves a load that is running alone: its images still arrive, as a step of their own.
    static void UndoWhileLoading(List<string> files)
    {
        var w = WithImages(files.Take(3));
        var go = new ManualResetEventSlim();
        ImageLoader.ReadOne = path => { go.Wait(20000); return ImageLoader.ReadInfo(path); };
        try
        {
            w.columnsBox.Value = 2;
            Pump(20);
            w.AddFiles(files.Skip(3), 1);
            Pump(100);
            w.Undo();
            Check(Now(w).Columns == 3 && Get<int>(w, "loading") == 1, "a change can be undone while images load");
            w.Undo();
            Check(Cells(w).Count == 0 && Get<int>(w, "loading") == 1, "and so can the images already there");
            w.Redo();
            go.Set();
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "the load goes on and ends");
            Check(Cells(w).Count == files.Count && Path.GetFileName(Cells(w)[1].Image.Path) == Path.GetFileName(files[3]), $"its images are added where they were dropped ({Cells(w).Count})");
            Check(RedoName(w) == null && UndoName(w) == $"adding {files.Count - 3} images", "as a new step: " + UndoName(w));
            w.Undo();
            Check(Cells(w).Select(c => Path.GetFileName(c.Image.Path)).SequenceEqual(files.Take(3).Select(Path.GetFileName)), "which can be undone by itself");
        }
        finally { go.Set(); ImageLoader.ReadOne = ImageLoader.ReadInfo; w.Close(); }
    }

    // Undo steps hold no pictures: a tile that comes back shows a placeholder until its preview is loaded again.
    static void UndoLoadsPreviews(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "undo previews");
        Directory.CreateDirectory(folder);
        var copies = files.Take(6).Select((f, k) => { string p = Path.Combine(folder, "u" + k + ".jpg"); File.Copy(f, p); return p; }).ToList();
        var w = WithImages(copies);
        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs");
        var why = Get<Dictionary<int, string>>(w, "unreadable");
        var tiles = Get<List<Image>>(w, "tileImages");
        var go = new ManualResetEventSlim();
        int running = 0, most = 0, loads = 0;
        var gate = new object();
        MainWindow.PreviewLoad = image =>
        {
            lock (gate) { loads++; most = Math.Max(most, ++running); }
            try { go.Wait(20000); return MainWindow.LoadPreview(image); }
            finally { lock (gate) running--; }
        };
        try
        {
            w.ClearAllNow();
            Check(thumbs.Count == 0, "Clear All keeps no previews");
            File.Delete(copies[1]);
            File.WriteAllText(copies[2], "not an image any more");
            var square = new JpegBitmapEncoder(); // cropped in another program meanwhile
            square.Frames.Add(BitmapFrame.Create(BitmapSource.Create(300, 300, 96, 96, PixelFormats.Bgr24, null, new byte[300 * 300 * 3], 900)));
            using (var fs = File.Create(copies[3])) square.Save(fs);
            w.Undo();
            Check(Cells(w).Count == 6 && thumbs.Count == 0 && tiles.Count == 6 && tiles.All(t => t.Source is DrawingImage && t.Width > 0),
                "the tiles are back at once, with a placeholder each");
            Pump(100);
            Check(why.Count == 0, "nothing is reported missing before it was looked for");
            go.Set();
            Check(PumpUntil(() => thumbs.Count + why.Count == 6, 20000), $"the previews are loaded again ({thumbs.Count} + {why.Count})");
            Check(loads == 6 && most <= 4, $"each once, a few at a time ({loads}, {most} at once)");
            Check(why.Count == 3 && why[Cells(w)[3].Id] == "Its shape changed" && why[Cells(w)[1].Id] == "File not found" && why[Cells(w)[2].Id] == "Can't be opened", "a file that is gone says so: " + string.Join(", ", why.Values));
            Check(tiles[1].Source is DrawingImage && tiles[0].Source == thumbs[Cells(w)[0].Id] && !(tiles[0].Source is DrawingImage), "on its tile; the others show their image");
            Check(thumbs[Cells(w)[0].Id].PixelWidth == ImageLoader.ThumbSide, "at the size of a preview");
            w.UpdateLayout();
            Pump(50);

            // The export still says which files are gone, and its preview doesn't need the grid's previews.
            var items = (List<ImageItem>)Call(w, "ItemsToDraw");
            string message = null;
            try { Renderer.Render(Now(w), items, 0.2, false, null, useThumbs: true); } catch (IOException ex) { message = ex.Message; }
            Check(message != null && message.Contains("u1.jpg"), "a render without the file or a preview names the file: " + message);

            // A file that is back is found by the next undo.
            File.Copy(files[1], copies[1]);
            w.columnsBox.Value = 2;
            w.Undo();
            Check(PumpUntil(() => thumbs.ContainsKey(Cells(w)[1].Id), 10000), "a file that is back is shown again");

            // Removed again while its preview loads: dropped.
            PumpUntil(() => Get<HashSet<int>>(w, "previewsLoading").Count == 0, 10000);
            w.ClearAllNow();
            go.Reset();
            w.Undo();
            w.ClearAllNow();
            go.Set();
            Check(PumpUntil(() => Get<HashSet<int>>(w, "previewsLoading").Count == 0, 10000) && thumbs.Count == 0, "previews of tiles removed meanwhile are not kept");
        }
        finally { go.Set(); MainWindow.PreviewLoad = MainWindow.LoadPreview; w.Close(); }
        Directory.Delete(folder, true); // fails if a load left a file open
    }

    static void UndoKeys(List<string> files)
    {
        var w = WithImages(files.Take(3));
        const int Ctrl = 0x11, LeftCtrl = 0xA2, Shift = 0x10, LeftShift = 0xA0, Alt = 0x12, RightAlt = 0xA5;
        bool Press(Key key, params int[] held)
        {
            var state = new byte[256];
            foreach (int vk in held) state[vk] = 0x80;
            var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(w), 0, key) { RoutedEvent = Keyboard.PreviewKeyDownEvent };
            SetKeyboardState(state);
            try { w.RaiseEvent(e); }
            finally { SetKeyboardState(new byte[256]); }
            return e.Handled;
        }
        try
        {
            Keyboard.ClearFocus();
            w.columnsBox.Value = 2;
            Check(!Press(Key.Z) && Now(w).Columns == 2, "Z alone does nothing");
            Check(!Press(Key.Z, Ctrl, LeftCtrl, Alt, RightAlt) && Now(w).Columns == 2, "AltGr+Z is not Ctrl+Z");
            Check(Press(Key.Z, Ctrl, LeftCtrl) && Now(w).Columns == 3, "Ctrl+Z undoes");
            Check(Press(Key.Y, Ctrl, LeftCtrl) && Now(w).Columns == 2, "Ctrl+Y redoes");
            Press(Key.Z, Ctrl, LeftCtrl);
            Check(Press(Key.Z, Ctrl, LeftCtrl, Shift, LeftShift) && Now(w).Columns == 2, "and so does Ctrl+Shift+Z");

            typeof(MainWindow).GetField("dragIndex", Private).SetValue(w, 1);
            Check(Press(Key.Z, Ctrl, LeftCtrl) && Now(w).Columns == 2 && Get<int>(w, "dragIndex") == 1, "not while a tile is held down");
            Call(w, "EndDrag");

            // The window is never activated here, so Windows may not give it the focus: only checked when it does.
            if (w.colLabelsBox.Focus() && Keyboard.FocusedElement == w.colLabelsBox)
                Check(!Press(Key.Z, Ctrl, LeftCtrl) && Now(w).Columns == 2, "in a box Ctrl+Z is the box's own");
            Keyboard.ClearFocus();
        }
        finally { w.Close(); }
    }

    static void UndoAfterLookSwitch(List<string> files)
    {
        var w = WithImages(files.Take(3));
        w.columnsBox.Value = 2;
        w.bgCombo.SelectedIndex = 3;
        w.SwitchLook(true);
        Pump(100);
        w.captionLinesBox.Value = 4;
        w.Undo();
        w.Undo();
        w.Undo();
        Check(Now(w).Columns == 3 && w.columnsBox.Value == 3 && w.bgCombo.SelectedIndex == 0 && w.captionLinesBox.Value == 1, "steps from before a look switch undo in the other look");
        Pump(50);
        w.SwitchLook(false);
        Pump(100);
        w.Redo();
        Check(w.columnsBox.Value == 2 && InStep(w, out _), "and redo back in the first");
        w.Close();
    }

    static List<string> Headers(ContextMenu m) => m.Items.OfType<MenuItem>().Select(i => (string)i.Header).ToList();
    static void Click(ContextMenu m, string header) =>
        m.Items.OfType<MenuItem>().Single(i => (string)i.Header == header).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));

    static void EditingText(List<string> files)
    {
        var w = WithImages(files.Take(3));
        var cells = Cells(w);
        int id = cells[0].Id;
        ContextMenu Menu() => (ContextMenu)Call(w, "TileMenu", cells[0]);
        string[] Drawn() => Get<string[]>(Get<Canvas>(w, "canvas").Children.OfType<CaptionLayer>().Single(), "texts");

        Check(Headers(Menu()).SequenceEqual(new[] { "Edit text", "Move right", "Remove from grid", "Remove and leave a gap", "Show in File Explorer", "Mark a detail…" }), "a tile's menu: " + string.Join(", ", Headers(Menu())));

        // Through the menu and its dialog, the way a click would.
        string prompt = null, asked = null;
        void Answer(string text)
        {
            var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(100) };
            timer.Tick += (s, e) =>
            {
                foreach (var d in Application.Current.Windows.OfType<InputDialog>().Where(d => d.IsLoaded).ToList())
                {
                    var box = Get<TextBox>(d, "box");
                    prompt = Descendants(d).OfType<TextBlock>().Select(t => t.Text).FirstOrDefault(t => t.Contains("empty"));
                    asked = box.Text;
                    if (text != null) box.Text = text;
                    d.DialogResult = text != null;
                }
            };
            timer.Start();
            try { Click(Menu(), "Edit text"); }
            finally { timer.Stop(); }
        }
        Answer("  zzz first  ");
        Check(asked == "img1" && prompt != null, "the dialog starts with the file name and says what empty means: " + prompt);
        Check(cells[0].Text == "zzz first" && cells[0].Id == id && cells[0].Image.Name == "img1", "the text is changed, the file name is not: " + cells[0].Text);
        Check(Drawn().SequenceEqual(new[] { "zzz first", "img2", "img3" }), "and drawn under its image");
        Check(Status(w) == "Changed the text under \"img1\"." && UndoName(w) == "text", "the status names the file: " + Status(w));
        Answer(null);
        Check(cells[0].Text == "zzz first" && asked == "zzz first", "Cancel leaves it alone");

        w.SortByName();
        Check(cells[0].Id == id, "sorting still goes by the file name");
        var items = (List<ImageItem>)Call(w, "ItemsToDraw");
        Check(items[0].Caption == "zzz first" && items[0].Name == "img1", "the export gets the text");

        Check(Headers(Menu()).Contains("Use the file name again"), "a changed text can be put back");
        Click(Menu(), "Use the file name again");
        Check(cells[0].Text == null && Drawn()[0] == "img1" && !Headers(Menu()).Contains("Use the file name again"), "and it is the file name again");
        Answer("");
        Check(cells[0].Text == "" && Drawn()[0] == "", "an empty text shows nothing");
        Call(w, "SetText", id, "img1");
        Check(cells[0].Text == null, "typing the file name is the same as using it");

        Call(w, "Select", 0);
        w.RemoveSelected();
        Call(w, "SetText", id, "late");
        Check(cells.Count == 2 && cells.All(c => c.Text == null), "a dialog that ends after its tile is gone changes nothing");

        w.captionsCheck.IsChecked = false;
        Pump(50);
        Check(!Headers(Menu()).Contains("Edit text"), "no text to edit while file names are off");
        w.Close();
    }

    // Both looks have the Grid button, and the old toolbar has room for it.
    static void GridButtons()
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Pump(100);
            var button = Get<Button>(w.CurrentLayout, "gridButton");
            Check(button.IsVisible && button.ActualWidth > 0, "the Grid button is there");
            var menu = w.GridMenu();
            var items = menu.Items.OfType<MenuItem>().ToList();
            Check(items.Count == 8 && items.Take(2).All(i => !i.IsEnabled) && items[0].InputGestureText == "Ctrl+Z" && items[1].InputGestureText == "Ctrl+Y",
                "its menu shows the keys, and is off while there is nothing to undo");
            w.columnsBox.Value++;
            menu = w.GridMenu();
            Check(Headers(menu).SequenceEqual(new[] { "Undo: columns", "Redo", "Copy grid", "Paste", "Save grid", "Save grid as…", "Open grid…", "Find missing images…" }), "the menu says what it undoes: " + string.Join(", ", Headers(menu)));
            Click(menu, "Undo: columns");
            Check(Headers(w.GridMenu()).Take(2).SequenceEqual(new[] { "Undo", "Redo: columns" }), "and undoes it");
            menu = w.ShowGridMenu(button);
            Check(menu.IsOpen && menu.PlacementTarget == button, "the menu opens under its button");
            menu.IsOpen = false;
            Pump(50);
            if (!newLook)
            {
                // Added up, as the test's screen can be narrower than the window's default width (1320, less its border and
                // the toolbar's margins). The app's name, second in the row, hides when it is in the way.
                var left = ((Panel)button.Parent).Children.Cast<UIElement>().Where((c, i) => i != 1);
                var right = ((Panel)Get<CheckBox>(w.CurrentLayout, "lightCheck").Parent).Children.Cast<UIElement>();
                double need = left.Concat(right).Sum(c => c.DesiredSize.Width);
                Check(need > 500 && need <= 1320 - 16 - 24, $"the old toolbar's buttons fit at the default width ({need:0} px)");
            }
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void RememberedOptions(List<string> files)
    {
        // Straight to and from the settings.
        var s = new GridSettings();
        var kept = new Settings();
        Check(!LayoutOptions.Store(s, kept) && !kept.Has("gridColumns"), "options at their defaults are not stored");
        s.Columns = 5; s.Background = Colors.Black; s.TextColorMode = 3; s.Upscale = false; s.ShowCaptions = false; s.CaptionLines = 4; s.FitRows = true; s.CropShape = 2; s.DetailInstead = true; s.DetailOutline = false;
        s.ShowColLabels = false; s.ShowRowLabels = false; s.Padding = 77; s.CaptionFont = 55; s.LabelFont = 66;
        s.ColLabels = new List<string> { "mine" };
        s.Detail = new Rect(0.1, 0.2, 0.3, 0.4);
        Check(LayoutOptions.Store(s, kept) && !LayoutOptions.Store(s, kept), "storing says whether anything changed");
        var back = new GridSettings();
        LayoutOptions.Read(kept, back);
        Check(back.Padding == 20 && back.CaptionFont == 24 && back.LabelFont == 30 && back.ColLabels.Count == 0 && back.Detail == null, "sizes the app picked, labels and the area of a detail are not remembered");
        s.UserSized = true;
        LayoutOptions.Store(s, kept);
        LayoutOptions.Read(kept, back);
        s.ColLabels.Clear();
        s.Detail = null;
        Check(back.SameAs(s), "everything else is, and sizes set by hand");
        s.Transparent = true;
        s.Background = Colors.Transparent;
        LayoutOptions.Store(s, kept);
        LayoutOptions.Read(kept, back = new GridSettings());
        Check(back.Transparent, "a transparent background too");
        s.UserSized = false;
        LayoutOptions.Store(s, kept);
        Check(!kept.Has("gridPadding") && !kept.Has("gridCaptionSize"), "sizes that are no longer by hand are forgotten");

        // A file edited by hand.
        GridSettings Reads(params string[] pairs)
        {
            var from = new Settings();
            for (int i = 0; i < pairs.Length; i += 2) from.Set(pairs[i], pairs[i + 1]);
            var g = new GridSettings();
            LayoutOptions.Read(from, g);
            return g;
        }
        foreach (var junk in new[] { "", "x", "NaN", "1,5", "--1", "blue" })
            Check(Reads("gridColumns", junk, "gridTextLines", junk, "gridEnlarge", junk, "gridRowHeight", junk, "gridCrop", junk, "gridDetail", junk, "gridDetailOutline", junk, "gridCaptions", junk, "gridTextColor", junk, "gridBackground", junk,
                "gridPadding", junk, "gridColumnLabels", junk, "gridRowLabels", junk, "gridSizesByHand", junk).SameAs(new GridSettings()), $"'{junk}' for every option gives the defaults");
        Check(kept.Get("gridRowHeight", "") == "fit" && kept.Get("gridCrop", "") == "4:5", "row height and crop are stored by name");
        Check(kept.Get("gridDetail", "") == "instead" && kept.Get("gridDetailOutline", "") == "0", "and so is where a detail is shown");
        Check(Reads("gridDetail", " Instead ").DetailInstead && !Reads("gridDetail", "under").DetailInstead && !Reads("gridDetailOutline", "0").DetailOutline, "which are read again");
        for (int i = 0; i < CropShapes.All.Length; i++)
            Check(Reads("gridCrop", CropShapes.All[i].Name).CropShape == i, CropShapes.All[i].Name + " is read by its name");
        var low = Reads("gridColumns", "-4", "gridTextLines", "0", "gridSizesByHand", "1", "gridPadding", "-1", "gridCaptionSize", "0", "gridLabelSize", "junk");
        Check(low.Columns == 1 && low.CaptionLines == 1 && low.Padding == 0 && low.CaptionFont == 4 && low.LabelFont == 30, "numbers under the limit become the limit");
        var high = Reads("gridColumns", "99999999999999999999", "gridTextLines", "7", "gridSizesByHand", "1", "gridPadding", "6000", "gridCaptionSize", "9999");
        Check(high.Columns == 100 && high.CaptionLines == 6 && high.Padding == 5000 && high.CaptionFont == 2000, "and so do numbers over it");

        // Through the window: written once the changes have settled, or when it closes.
        var settings = new Settings();
        var w = WithImages(files.Take(2), settings);
        Pump(1300);
        Check(!settings.Has("gridSizesByHand"), "automatic sizes are not stored");
        w.columnsBox.Value = 4;
        w.columnsBox.Value = 5;
        w.colLabelsBox.Text = "mine";
        Check(!settings.Has("gridColumns"), "a change is not written at once");
        Check(PumpUntil(() => settings.Has("gridColumns"), 5000) && settings.Get("gridColumns", "") == "5", "but soon after");
        Check(File.ReadAllLines(Path.Combine(Settings.Folder, "settings.ini")).Contains("gridColumns=5"), "to the file");
        w.paddingBox.Value = 90;
        w.captionLinesBox.Value = 2;
        w.Close();
        Check(settings.Get("gridPadding", "") == "90" && settings.Get("gridTextLines", "") == "2", "closing the window writes what is left");

        w = WithImages(files.Take(2), settings);
        Check(w.columnsBox.Value == 5 && w.captionLinesBox.Value == 2 && w.paddingBox.Value == 90 && Now(w).Padding == 90 && w.colLabelsBox.Text == "",
            "the next window starts with them, and sizes set by hand win over automatic ones");
        Check(UndoName(w) == "adding 2 images", "which is no undo step");
        w.AutoSizeNow();
        Pump(50);
        Check(!Now(w).UserSized && Now(w).Padding == 18, $"Auto-size picks sizes for the images again ({Now(w).Padding})");
        w.Close();
        Check(!settings.Has("gridPadding") && !settings.Has("gridSizesByHand"), "and forgets the ones set by hand");
    }

    // The wrapped texts look the same on screen as in the export: both are drawn here and compared.
    static void CaptionsOnScreen(List<string> files)
    {
        var w = WithImages(files.Take(3));
        w.bgCombo.SelectedIndex = 4; // transparent, so only the texts are compared
        w.colLabelsCheck.IsChecked = w.rowLabelsCheck.IsChecked = false;
        w.captionLinesBox.Value = 3;
        double before = Get<GridLayout>(w, "layout").CaptionH;
        Call(w, "SetText", Cells(w)[1].Id, string.Join(" ", Enumerable.Repeat("a long text that wraps", 12)));
        Call(w, "SetText", Cells(w)[2].Id, new string('m', 400));
        Pump(50);
        var layout = Get<GridLayout>(w, "layout");
        Check(layout.CaptionLines == 3 && layout.CaptionH > before * 2, $"the texts get room for three lines ({layout.CaptionH}, was {before})");
        var layer = Get<Canvas>(w, "canvas").Children.OfType<CaptionLayer>().Single();
        if (VisualTreeHelper.GetDpi(w).PixelsPerDip == 1)
        {
            var screen = new RenderTargetBitmap((int)layout.Width, (int)layout.Height, 96, 96, PixelFormats.Pbgra32);
            screen.Render(layer);
            var saved = Renderer.Render(Now(w), (List<ImageItem>)Call(w, "ItemsToDraw"), 1, false, null);
            for (int i = 0; i < 3; i++)
            {
                var r = layout.CaptionRect(i);
                var area = new Int32Rect((int)r.X, (int)r.Y, (int)r.Width, (int)r.Height);
                int stride = area.Width * 4;
                byte[] a = new byte[stride * area.Height], b = new byte[a.Length];
                screen.CopyPixels(area, a, stride, 0);
                saved.CopyPixels(area, b, stride, 0);
                int far = 0;
                for (int k = 0; k < a.Length; k++) if (Math.Abs(a[k] - b[k]) > 32) far++;
                Check(a.Any(v => v != 0) && far == 0, $"text {i + 1} is the same on screen and in the export ({far} bytes differ)");
            }
        }
        w.Close();
    }
}
