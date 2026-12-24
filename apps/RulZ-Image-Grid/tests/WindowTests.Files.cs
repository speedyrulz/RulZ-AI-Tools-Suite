// Window tests for 1.9.0: saving and opening grids, the question about unsaved changes, and finding missing images.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static partial class WindowTests
{
    static Func<MainWindow, string, string, MessageBoxResult> usualAsk; // the question itself; the other tests answer it by "Don't save"

    static void FileTests(string dir, List<string> files)
    {
        dir = Path.Combine(dir, "window grids");
        Directory.CreateDirectory(dir);
        dir = Path.GetFullPath(dir);
        var pickSave = MainWindow.PickSaveFile;
        var pickOpen = MainWindow.PickOpenFile;
        var pickFolder = MainWindow.PickFolder;
        var ask = MainWindow.AskSave;
        var look = ShowWindow();
        look.SwitchLook(true); // the windows made after this have the new look, whose messages a test can answer
        try
        {
            SaveAndReopen(dir);
            Unsaved(dir);
            ClosingAsks(dir);
            SlowSaves(dir);
            FailedSaves(dir);
            SessionEnd(dir);
            OpeningAsks(dir);
            ChangedMeanwhile(dir);
            FailedWhileClosing(dir);
            HugeMissing(dir);
            DamagedFile(dir);
            NetworkImages(dir);
            ManyShares(dir);
            FindMissing(dir);
            FileOptions(dir);
            DroppedGrids(dir);
            ClearingAsks(dir);
            GridMenuItems(dir);
        }
        finally
        {
            MainWindow.PickSaveFile = pickSave;
            MainWindow.PickOpenFile = pickOpen;
            MainWindow.PickFolder = pickFolder;
            MainWindow.AskSave = ask;
            MainWindow.WriteGrid = GridFile.Write;
            look.SwitchLook(false);
            look.Close();
        }
    }

    static bool Loaded(MainWindow w) => PumpUntil(() => Get<int>(w, "loading") == 0, 20000);

    static void Open(MainWindow w, string path)
    {
        w.OpenGrid(path);
        Check(Loaded(w), "opening ends");
    }

    static bool SaveAt(MainWindow w, string path)
    {
        MainWindow.PickSaveFile = (o, now) => path;
        w.SaveGridAs();
        return PumpUntil(() => Get<int>(w, "saves") == 0, 20000) && Status(w).StartsWith("Saved the grid");
    }

    /// <summary>A folder with four small pictures, each of one color.</summary>
    static List<string> Pictures(string folder) => new[] { ("a", Colors.Red), ("b", Colors.Lime), ("c", Colors.Blue), ("d", Colors.Orange) }
        .Select(p => Solid(folder, p.Item1 + ".png", p.Item2)).ToList();

    /// <summary>The picture an export would save.</summary>
    static byte[] Pixels(MainWindow w)
    {
        var items = (List<ImageItem>)Call(w, "ItemsToDraw");
        var bmp = Renderer.Render(Now(w).ForExport(items.Count), items, 1, false, null);
        int stride = (bmp.PixelWidth * bmp.Format.BitsPerPixel + 7) / 8;
        var px = new byte[stride * bmp.PixelHeight];
        bmp.CopyPixels(px, stride, 0);
        return px;
    }

    const string App = "RulZ Image Grid";

    // Saved, closed and opened again, a grid exports the same pixels: also after its folder was moved.
    static void SaveAndReopen(string dir)
    {
        string home = Path.Combine(dir, "home"), moved = Path.Combine(dir, "moved here"), path = Path.Combine(home, "my grid.rulzgrid");
        var w = WithImages(Pictures(Path.Combine(home, "pictures")));
        w.columnsBox.Value = 3;
        w.bgCombo.SelectedIndex = 2;
        w.colLabelsBox.Text = "one\r\n\"two\" עברית";
        w.rowLabelsBox.Text = "row";
        Call(w, "LeaveGap", Cells(w)[1].Id);
        Call(w, "SetText", Cells(w)[2].Id, "日本 & <text>");
        Call(w, "SetText", Cells(w)[3].Id, "");
        Check(w.Title == App, "a grid without a file has the plain title");
        Check(SaveAt(w, path) && File.Exists(path), "the grid is saved: " + Status(w));
        Check(w.Title == "my grid.rulzgrid - " + App, "the title names the file: " + w.Title);
        string shown = string.Join("|", Cells(w).Select(c => c.Caption));
        var before = Pixels(w);
        w.Close();
        Check(!w.IsVisible, "a saved grid closes without a question");

        w = ShowWindow();
        Open(w, path);
        Check(string.Join("|", Cells(w).Select(c => c.Caption)) == shown && Cells(w)[1].IsEmpty, "texts and gaps are back: " + string.Join("|", Cells(w).Select(c => c.Caption)));
        Check(Pixels(w).SequenceEqual(before), "the reopened grid exports the same pixels");
        Check(PumpUntil(() => PreviewsLoaded(w), 10000), "its previews are loaded");
        Check(InStep(w, out string wrong), "the controls show its options: " + wrong);
        Check(w.Title == "my grid.rulzgrid - " + App && UndoName(w) == "opening a grid", "and nothing is unsaved: " + w.Title);
        w.Undo();
        Check(Cells(w).Count == 0 && w.Title == App, "one undo takes the opening back, the file with it: " + w.Title);
        w.Redo();
        Check(Cells(w).Count == 4 && w.Title == "my grid.rulzgrid - " + App, "and a redo brings both again");
        PumpUntil(() => PreviewsLoaded(w), 10000); // a file that is still being read keeps its folder where it is
        w.Close();

        Directory.Move(home, moved);
        w = ShowWindow();
        Open(w, Path.Combine(moved, "my grid.rulzgrid"));
        Check(Cells(w).Where(c => !c.IsEmpty).All(c => c.Image.Path.Contains("moved here")) && Pixels(w).SequenceEqual(before), "after moving the folder too: " + Status(w));

        // Saved in another folder, the relative paths start from there.
        string other = Path.Combine(dir, "other", "copy.rulzgrid");
        Directory.CreateDirectory(Path.GetDirectoryName(other));
        Check(SaveAt(w, other) && GridFile.Read(other).Cells[0].Relative == @"..\moved here\pictures\a.png", "Save as works the relative paths out again: " + GridFile.Read(other).Cells[0].Relative);
        w.Close();
    }

    // "Changed" compares the grid with the saved one, so going back to that is no change.
    static void Unsaved(string dir)
    {
        string path = Path.Combine(dir, "u.rulzgrid"), clean = "u.rulzgrid - " + App, changed = "u.rulzgrid* - " + App;
        var w = WithImages(Pictures(Path.Combine(dir, "u")));
        w.columnsBox.Value = 2;
        SaveAt(w, path);
        Check(w.Title == clean, "saved: " + w.Title);
        w.columnsBox.Value = 4;
        Check(w.Title == changed, "a change shows in the title: " + w.Title);
        w.Undo();
        Check(w.Title == clean, "undone back to the saved grid, it is no change");
        w.Undo();
        Check(w.Title == changed, "further back it is one again");
        w.Redo();
        Check(w.Title == clean, "and forward to it, not");
        w.colLabelsBox.Text = "x";
        Check(w.Title == changed, "a label is a change");
        w.colLabelsBox.Text = "";
        Check(w.Title == clean, "until it is gone");

        w.colLabelsBox.Text = "ab";
        w.SaveGrid();
        PumpUntil(() => Get<int>(w, "saves") == 0, 20000);
        w.colLabelsBox.Text = "abc"; // typing on, straight after saving
        w.Undo();
        Check(w.Title == clean && Now(w).ColLabels[0] == "ab", "typing after a save undoes to what was saved: " + w.Title);
        w.Close();
    }

    /// <summary>Closes the window and answers the question; what it said, or null when there was none.</summary>
    static string CloseAnd(MainWindow w, string button)
    {
        string said = null;
        WithDialog(d =>
        {
            said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text));
            Press(d, button);
        }, () => { w.Close(); Pump(300); PumpUntil(() => Get<int>(w, "saves") == 0, 20000); Pump(300); });
        return said;
    }

    static void ClosingAsks(string dir)
    {
        var pictures = Pictures(Path.Combine(dir, "closing"));
        string path = Path.Combine(dir, "closing.rulzgrid");
        MainWindow.AskSave = usualAsk;
        try
        {
            var w = WithImages(pictures);
            w.columnsBox.Value = 2;
            Check(CloseAnd(w, "Cancel") == null && !w.IsVisible, "a grid of dropped images closes without a question");

            w = WithImages(pictures);
            w.colLabelsBox.Text = "mine";
            string said = CloseAnd(w, "Cancel");
            Check(said != null && said.Contains("isn't saved yet") && w.IsVisible, "with a label it asks, and Cancel keeps the window: " + said);
            MainWindow.PickSaveFile = (o, now) => null;
            CloseAnd(w, "Save");
            Check(w.IsVisible, "so does cancelling the file dialog");
            MainWindow.PickSaveFile = (o, now) => path;
            CloseAnd(w, "Save");
            Check(!w.IsVisible && GridFile.Read(path).Settings.ColLabels.SequenceEqual(new[] { "mine" }), "Save saves, then closes");

            w = ShowWindow();
            Open(w, path);
            w.colLabelsBox.Text = "other";
            said = CloseAnd(w, "Don't save");
            Check(said != null && said.Contains("closing.rulzgrid") && !w.IsVisible && GridFile.Read(path).Settings.ColLabels[0] == "mine", "Don't save closes and leaves the file: " + said);

            w = ShowWindow();
            Open(w, path);
            w.colLabelsBox.Text = "third";
            MainWindow.PickSaveFile = (o, now) => { Check(false, "a grid with a file isn't asked for another"); return null; };
            CloseAnd(w, "Save");
            Check(!w.IsVisible && GridFile.Read(path).Settings.ColLabels[0] == "third", "Save writes the same file");
        }
        finally { MainWindow.AskSave = (o, title, text) => MessageBoxResult.No; }
    }

    // A save on a slow drive: the window goes on, and what happens meanwhile is not in the file.
    static void SlowSaves(string dir)
    {
        string path = Path.Combine(dir, "slow.rulzgrid");
        var go = new ManualResetEventSlim(true);
        MainWindow.WriteGrid = (grid, to) => { go.Wait(20000); GridFile.Write(grid, to); };
        int asked = 0;
        MainWindow.AskSave = (o, title, text) => { asked++; return MessageBoxResult.Cancel; };
        var w = WithImages(Pictures(Path.Combine(dir, "slow")));
        try
        {
            SaveAt(w, path);
            w.columnsBox.Value = 2;
            go.Reset();
            w.SaveGrid();
            w.columnsBox.Value = 4;
            go.Set();
            PumpUntil(() => Get<int>(w, "saves") == 0, 20000);
            Check(GridFile.Read(path).Settings.Columns == 2 && w.Title.Contains("*"), "a change during a save is not in the file, and still unsaved: " + w.Title);
            w.Undo();
            Check(!w.Title.Contains("*"), "the grid as it was saved is not");

            go.Reset();
            w.SaveGrid();
            w.ClearAllNow();
            go.Set();
            PumpUntil(() => Get<int>(w, "saves") == 0, 20000);
            Check(w.Title == App && GridFile.Read(path).Cells.Count == 4, "a grid cleared during a save is saved whole, and the empty one has no file: " + w.Title);
            w.Undo();
            Check(w.Title == "slow.rulzgrid - " + App, "an undo comes back to the saved one: " + w.Title);

            w.columnsBox.Value = 1;
            go.Reset();
            w.SaveGrid();
            w.Close();
            Pump(200);
            Check(w.IsVisible, "closing waits for a save that is running");
            go.Set();
            Check(PumpUntil(() => !w.IsVisible, 10000) && asked == 0 && GridFile.Read(path).Settings.Columns == 1, $"and then goes on by itself (asked {asked})");
        }
        finally
        {
            go.Set();
            MainWindow.WriteGrid = GridFile.Write;
            MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;
            if (w.IsVisible) w.Close();
        }
    }

    static void FailedSaves(string dir)
    {
        string folder = Path.Combine(dir, "failing"), path = Path.Combine(folder, "f.rulzgrid");
        var w = WithImages(Pictures(folder));
        w.colLabelsBox.Text = "x";
        MainWindow.PickSaveFile = (o, now) => path;
        MainWindow.WriteGrid = (grid, to) => throw new IOException("the disk is full");
        try
        {
            string said = null;
            WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => { w.SaveGrid(); PumpUntil(() => said != null, 10000); });
            Check(said != null && said.Contains("the disk is full") && w.Title == App && !File.Exists(path), "a save that fails says why, and the grid has no file: " + said);
            int asked = 0;
            MainWindow.AskSave = (o, title, text) => { asked++; return MessageBoxResult.Yes; };
            said = null;
            WithDialog(d => said = "", () => { w.Close(); PumpUntil(() => said != null, 10000); Pump(300); });
            Check(asked == 1 && w.IsVisible, $"and Save on closing keeps the window then (asked {asked})");

            MainWindow.PickSaveFile = (o, now) => Path.Combine(folder, "a.png");
            said = null;
            WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => { w.SaveGrid(); PumpUntil(() => said != null, 10000); });
            Check(said != null && said.Contains(".rulzgrid"), "a grid is never saved over an image: " + said);
            Check(Directory.GetFiles(folder).Length == 4, "no file is left behind");
        }
        finally
        {
            MainWindow.WriteGrid = GridFile.Write;
            MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;
            w.Close();
        }
    }

    // Windows shutting down: held up only when something would be lost, and then the question comes.
    static void SessionEnd(string dir)
    {
        int asked = 0;
        MainWindow.AskSave = (o, title, text) => { asked++; return MessageBoxResult.Cancel; };
        var w = WithImages(Pictures(Path.Combine(dir, "session")));
        try
        {
            Check(!(bool)Call(w, "HoldsSessionEnd"), "with nothing to lose Windows can shut down");
            w.colLabelsBox.Text = "x";
            Check((bool)Call(w, "HoldsSessionEnd") && asked == 0, "with something to lose it is told to wait, at once");
            Pump(200);
            Check(asked == 1 && w.IsVisible, $"and the question comes after that ({asked})");
        }
        finally { MainWindow.AskSave = (o, title, text) => MessageBoxResult.No; w.Close(); }
    }

    static void OpeningAsks(string dir)
    {
        string one = Path.Combine(dir, "one.rulzgrid"), two = Path.Combine(dir, "two.rulzgrid");
        var pictures = Pictures(Path.Combine(dir, "opening"));
        var w = WithImages(pictures.Take(2));
        SaveAt(w, two);
        w.ClearAllNow();
        w.AddFiles(pictures);
        Loaded(w);
        SaveAt(w, one);
        var answer = MessageBoxResult.Cancel;
        int asked = 0;
        MainWindow.AskSave = (o, title, text) => { asked++; return answer; };
        try
        {
            Open(w, two);
            Check(asked == 0 && Cells(w).Count == 2, "a saved grid makes way without a question");
            Open(w, one);
            w.columnsBox.Value = 1;
            Open(w, two);
            Check(asked == 1 && Cells(w).Count == 4 && w.Title.StartsWith("one.rulzgrid*"), "with changes it asks, and Cancel leaves the grid: " + w.Title);
            answer = MessageBoxResult.No;
            Open(w, two);
            Check(asked == 2 && Cells(w).Count == 2 && GridFile.Read(one).Settings.Columns == 3, "Don't save opens the other");
            w.Undo();
            Check(Cells(w).Count == 4 && Now(w).Columns == 1 && w.Title.StartsWith("one.rulzgrid*"), "and Undo has the changes still: " + w.Title);
            answer = MessageBoxResult.Yes;
            Open(w, one);
            Check(asked == 3 && Now(w).Columns == 1 && w.Title == "one.rulzgrid - " + App, "Save, and opening that same file, shows what was saved: " + Now(w).Columns);
        }
        finally { MainWindow.AskSave = (o, title, text) => MessageBoxResult.No; w.Close(); }
    }

    // The window can be used while a grid is opened or made from folders: what is changed then is asked about too.
    static void ChangedMeanwhile(string dir)
    {
        string one = Path.Combine(dir, "mean one.rulzgrid"), two = Path.Combine(dir, "mean two.rulzgrid"), folder = Path.Combine(dir, "meanwhile", "x");
        var pictures = Pictures(folder);
        Pictures(Path.Combine(dir, "meanwhile", "y"));
        var w = WithImages(pictures.Take(2));
        SaveAt(w, two);
        w.ClearAllNow();
        w.AddFiles(pictures);
        Loaded(w);
        SaveAt(w, one);
        var answer = MessageBoxResult.Cancel;
        int asked = 0;
        MainWindow.AskSave = (o, title, text) => { asked++; return answer; };
        var exists = Disk.Exists;
        var go = new ManualResetEventSlim();
        Disk.Exists = p => { go.Wait(20000); return exists(p); };
        void OpenWhile(string path, string label)
        {
            go.Reset();
            w.OpenGrid(path);
            Check(PumpUntil(() => Status(w).StartsWith("Looking for the images"), 10000) && asked == 0, "the images are looked for: " + Status(w));
            w.colLabelsBox.Text = label;
            go.Set();
            Loaded(w);
        }
        try
        {
            OpenWhile(two, "late");
            Check(asked == 1 && Cells(w).Count == 4 && Now(w).ColLabels[0] == "late" && w.Title.StartsWith("mean one.rulzgrid*"), $"a change while a grid is opened is asked about ({asked}): {w.Title}");
            w.Undo();

            asked = 0;
            answer = MessageBoxResult.Yes;
            OpenWhile(one, "saved late");
            Check(asked == 1 && Now(w).ColLabels.SequenceEqual(new[] { "saved late" }) && w.Title == "mean one.rulzgrid - " + App, $"saved to the very file that is opened, it is in the grid ({asked}): {w.Title}");

            asked = 0;
            answer = MessageBoxResult.No;
            OpenWhile(two, "lost");
            Check(asked == 1 && Cells(w).Count == 2 && w.Title == "mean two.rulzgrid - " + App, $"Don't save opens the other, after one question ({asked}): {w.Title}");

            asked = 0;
            answer = MessageBoxResult.Cancel;
            MainWindow.AfterFilesRead = () => w.colLabelsBox.Text = "during";
            Drop(w, new[] { folder, Path.Combine(dir, "meanwhile", "y") }, Ok);
            MainWindow.AfterFilesRead = null;
            Check(asked == 1 && Cells(w).Count == 2 && Now(w).ColLabels[0] == "during" && Status(w) == "Nothing was added.", $"so is one while folders are read ({asked}): {Status(w)}");
            w.Undo();

            // A change while the answer "Save" is carried out.
            asked = 0;
            answer = MessageBoxResult.Yes;
            w.colLabelsBox.Text = "first";
            bool changed = false;
            MainWindow.WriteGrid = (grid, to) =>
            {
                if (!changed) w.Dispatcher.Invoke(() => { changed = true; w.colLabelsBox.Text = "second"; });
                GridFile.Write(grid, to);
            };
            w.ClearAll();
            PumpUntil(() => Cells(w).Count == 0, 20000);
            Check(asked == 2 && Cells(w).Count == 0 && GridFile.Read(two).Settings.ColLabels[0] == "second", $"a change during the save is asked about and saved ({asked})");
        }
        finally
        {
            go.Set();
            Disk.Exists = exists;
            MainWindow.AfterFilesRead = null;
            MainWindow.WriteGrid = GridFile.Write;
            MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;
            w.Close();
        }
    }

    // Closed during a save that then fails: the window stays, with the message and without another question.
    static void FailedWhileClosing(string dir)
    {
        var w = WithImages(Pictures(Path.Combine(dir, "failed closing")));
        SaveAt(w, Path.Combine(dir, "failed closing.rulzgrid"));
        var go = new ManualResetEventSlim();
        int asked = 0;
        MainWindow.AskSave = (o, title, text) => { asked++; return MessageBoxResult.No; };
        MainWindow.WriteGrid = (grid, to) => { go.Wait(20000); throw new IOException("the drive is gone"); };
        try
        {
            string said = null;
            WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () =>
            {
                w.SaveGrid();
                w.Close();
                Pump(100);
                go.Set();
                PumpUntil(() => said != null, 10000);
                PumpUntil(() => Get<int>(w, "saves") == 0, 10000);
                Pump(300);
            });
            Check(said != null && said.Contains("the drive is gone") && w.IsVisible && asked == 0, $"a save that fails while closing keeps the window ({asked}): {said}");
        }
        finally
        {
            go.Set();
            MainWindow.WriteGrid = GridFile.Write;
            MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;
            w.Close();
        }
    }

    // The biggest size a file can give for an image that isn't there.
    static void HugeMissing(string dir)
    {
        string path = Path.Combine(dir, "huge.rulzgrid");
        GridFile.Write(new GridState(new[] { Cell.New(new ImageRecord(Path.Combine(dir, "no such.png"), "x", GridFile.MaxSide, GridFile.MaxSide, 1)) }, new GridSettings()), path);
        var w = ShowWindow();
        string said = null;
        WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => Open(w, path));
        Check(said == null && Cells(w).Count == 1 && Status(w).Contains("1 is missing"), "a missing image of the biggest size is shown: " + (said ?? Status(w)));
        w.Close();
    }

    // More shares than a message can list: none is looked at. And their names can't look like something else.
    static void ManyShares(string dir)
    {
        string path = Path.Combine(dir, "many.rulzgrid");
        GridFile.Write(new GridState(Enumerable.Range(1, 16).Select(i => Cell.New(new ImageRecord($@"\\server{i}\s\a.png", "a", 40, 30, 1))), new GridSettings()), path);
        var exists = Disk.Exists;
        int touched = 0;
        Disk.Exists = p => { if (!p.StartsWith(@"\\")) return exists(p); Interlocked.Increment(ref touched); return false; };
        var w = ShowWindow();
        try
        {
            string said = null;
            WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => Open(w, path));
            Check(said != null && said.Contains("16 different network shares") && Cells(w).Count == 16 && Cells(w).All(c => c.Image.Refused) && touched == 0, $"too many shares are all left alone ({touched}): {said}");
        }
        finally { Disk.Exists = exists; w.Close(); }
        Check(MainWindow.PlainShare("\\\\a\\my share") == "\\\\a\\my share", "a usual share is shown as it is");
        Check(MainWindow.PlainShare("\\\\a\\b\u2028c\u202Ed   e\u00A0f") == "\\\\a\\b?c?d ??e?f", "odd signs in a share's name are shown as question marks: " + MainWindow.PlainShare("\\\\a\\b\u2028c\u202Ed   e\u00A0f"));
    }

    static void DamagedFile(string dir)
    {
        string bad = Path.Combine(dir, "bad.rulzgrid"), newer = Path.Combine(dir, "newer.rulzgrid");
        File.WriteAllText(bad, "{ \"format\": 1, \"settings\": ");
        File.WriteAllText(newer, "{ \"format\": 4 }");
        var w = WithImages(Pictures(Path.Combine(dir, "bad")));
        w.colLabelsBox.Text = "x";
        int asked = 0;
        MainWindow.AskSave = (o, title, text) => { asked++; return MessageBoxResult.No; };
        string before = Shown(w), undo = UndoName(w);
        foreach (var (path, words) in new[] { (bad, "damaged"), (newer, "Update RulZ Image Grid to open this"), (Path.Combine(dir, "gone.rulzgrid"), "can't be read") })
        {
            string said = null;
            WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => Open(w, path));
            Check(said != null && said.Contains(words), $"{Path.GetFileName(path)}: {said}");
            Check(Shown(w) == before && UndoName(w) == undo && asked == 0 && w.Title == App, "the grid is left alone, and nothing is asked");
        }
        MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;
        w.Close();
    }

    // Images on someone's server: asked first, and after a no nothing the window does looks at them.
    static void NetworkImages(string dir)
    {
        string folder = Path.Combine(dir, "network"), path = Path.Combine(folder, "n.rulzgrid");
        var pictures = Pictures(folder);
        const string Evil = @"\\evil\share";
        var cells = pictures.Take(2).Select(p => Cell.New(new ImageRecord(p, "x", 40, 30, 1)))
            .Concat(new[] { "one", "two" }.Select(n => Cell.New(new ImageRecord(Evil + "\\" + n + ".png", n, 4000, 3000, 1))));
        GridFile.Write(new GridState(cells, new GridSettings()), path);
        var exists = Disk.Exists;
        var open = Disk.OpenRead;
        var touched = new List<string>();
        Disk.Exists = p => { if (!p.StartsWith(@"\\")) return exists(p); lock (touched) touched.Add(p); return false; };
        Disk.OpenRead = p => { if (!p.StartsWith(@"\\")) return open(p); lock (touched) touched.Add(p); throw new IOException("a test's server"); };
        var w = ShowWindow();
        try
        {
            string said = null;
            WithDialog(d => { said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)); Press(d, "Don't look"); }, () => Open(w, path));
            Check(said != null && said.Contains(Evil) && !said.Contains("one.png"), "the question names the share, not the files: " + said);
            Check(PumpUntil(() => Get<Dictionary<int, BitmapSource>>(w, "thumbs").Count == 2, 10000) && Cells(w).Count == 4, "the images of this PC are shown, the others keep their slots");
            Check(Status(w).Contains("2 are missing"), "and are counted as missing: " + Status(w));

            w.columnsBox.Value = 2;
            w.Undo();
            w.Undo();
            w.Redo();
            w.ZoomActualSize();
            Pump(600);
            w.FitNow();
            var show = ((ContextMenu)Call(w, "TileMenu", Cells(w)[2])).Items.OfType<MenuItem>().Single(i => (string)i.Header == "Show in File Explorer");
            Check(!show.IsEnabled, "Show in File Explorer is off for them");
            var mark = ((ContextMenu)Call(w, "TileMenu", Cells(w)[2])).Items.OfType<MenuItem>().Single(i => (string)i.Header == MarkItem);
            Check(!mark.IsEnabled && ((string)mark.ToolTip).Contains("on the network"), "and so is marking a detail, with the reason: " + mark.ToolTip);
            var items = (List<ImageItem>)Call(w, "ItemsToDraw");
            Check(!ExportWindow.IsSourceImage(Path.Combine(folder, "out.png"), items) && ExportWindow.IsSourceImage(pictures[0], items), "an export target is compared with the others only");
            var ex = new ExportWindow(w, Now(w).ForExport(items.Count), items) { ShowActivated = false };
            ex.Show();
            Pump(500);
            said = null;
            WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => { Call(ex, "Save"); PumpUntil(() => said != null, 10000); });
            ex.Close();
            Check(said != null && said.Contains(Evil + @"\one.png"), "the export lists them as missing: " + said);
            MainWindow.PickFolder = o => folder;
            w.FindMissingImages();
            Loaded(w);
            Check(SaveAt(w, Path.Combine(folder, "again.rulzgrid")), "the grid can be saved again");
            Check(GridFile.Read(Path.Combine(folder, "again.rulzgrid")).Cells[2].Full == Evil + @"\one.png", "with their paths");
            lock (touched) Check(touched.Count == 0, "nothing on the server was touched: " + string.Join(", ", touched));

            WithDialog(d => Press(d, "Look there"), () => Open(w, path));
            lock (touched) Check(touched.Distinct().Count() == 2, "after a yes they are looked for");
            Check(Status(w).Contains("2 are missing"), "and what isn't there is missing: " + Status(w));
        }
        finally
        {
            Disk.Exists = exists;
            Disk.OpenRead = open;
            w.Close();
        }
    }

    static void FindMissing(string dir)
    {
        string home = Path.Combine(dir, "find"), path = Path.Combine(home, "f.rulzgrid"), now = Path.Combine(dir, "found here");
        var w = WithImages(Pictures(Path.Combine(home, "old")));
        Call(w, "SetText", Cells(w)[1].Id, "my b");
        SaveAt(w, path);
        w.Close();
        Directory.CreateDirectory(now);
        Directory.CreateDirectory(Path.Combine(now, "deep"));
        File.Move(Path.Combine(home, "old", "b.png"), Path.Combine(now, "deep", "b.png"));
        File.Move(Path.Combine(home, "old", "c.png"), Path.Combine(now, "c.png"));
        File.Delete(Path.Combine(home, "old", "d.png"));

        w = ShowWindow();
        try
        {
            Open(w, path);
            var why = Get<Dictionary<int, string>>(w, "unreadable");
            Check(Cells(w).Count == 4 && why.Count == 3 && why.Values.All(v => v == "File not found") && Cells(w)[1].Image.PixelW == 40, "missing images keep their slots at the saved size: " + string.Join(", ", why.Values));
            Check(Status(w).Contains("3 are missing"), Status(w));
            MainWindow.PickFolder = o => now;
            w.FindMissingImages();
            Loaded(w);
            Check(Status(w).StartsWith("Found 2 missing images, 1 is still missing"), "it says how many were found: " + Status(w));
            Check(Cells(w)[1].Image.Path.EndsWith(@"deep\b.png") && Cells(w)[1].Caption == "my b", "a found image keeps its text");
            Check(PumpUntil(() => Get<Dictionary<int, BitmapSource>>(w, "thumbs").Count == 3, 10000), "and shows its picture");
            Check(UndoName(w) == "finding missing images" && w.Title.Contains("*"), "it is one step, and a change to save");
            w.Undo();
            Check(!w.Title.Contains("*") && PumpUntil(() => why.Count == 3, 10000), "an undo has them missing again");

            var open = Disk.OpenRead;
            var go = new ManualResetEventSlim();
            Disk.OpenRead = p => { go.Wait(20000); return open(p); };
            try
            {
                w.FindMissingImages();
                Pump(100);
                w.ClearAllNow();
                go.Set();
                Loaded(w);
                Check(Cells(w).Count == 0 && Status(w) == "Cleared.", "Clear All ends a search: " + Status(w));
            }
            finally { go.Set(); Disk.OpenRead = open; }
        }
        finally { w.Close(); }
    }

    // What a grid file says is not what the next start begins with, unless it was changed by hand after that.
    static void FileOptions(string dir)
    {
        string path = Path.Combine(dir, "options.rulzgrid");
        var pictures = Pictures(Path.Combine(dir, "options"));
        GridFile.Write(new GridState(pictures.Select(p => Cell.New(new ImageRecord(p, "x", 40, 30, 1))),
            new GridSettings { Columns = 2, Background = Colors.Black, CaptionLines = 3, Padding = 7, UserSized = true }), path);
        var settings = new Settings();
        settings.Set("gridColumns", 4);
        var w = ShowWindow(settings);
        Open(w, path);
        Check(Now(w).Columns == 2 && w.columnsBox.Value == 2 && Now(w).Padding == 7, "the grid has the file's options");
        w.Close();
        Check(settings.Get("gridColumns", "") == "4" && !settings.Has("gridBackground") && !settings.Has("gridPadding") && !settings.Has("gridTextLines"), "the next start doesn't");

        w = ShowWindow(settings);
        Open(w, path);
        w.captionLinesBox.Value = 5;
        w.ClearAllNow();
        w.Close();
        Check(settings.Get("gridColumns", "") == "4" && settings.Get("gridTextLines", "") == "5" && !settings.Has("gridBackground"), "but it does have what was changed by hand");

        // An undo to before the file: the options of then are the user's own again.
        w = ShowWindow(settings);
        w.bgCombo.SelectedIndex = 1;
        Open(w, path);
        w.Undo();
        w.Close();
        Check(settings.Get("gridBackground", "") == "#EEEEEE" && settings.Get("gridColumns", "") == "4", "a change from before opening is remembered: " + settings.Get("gridBackground", ""));
    }

    // Dropped, or on the command line: a grid file alone opens; among other files it is left out.
    static void DroppedGrids(string dir)
    {
        string path = Path.Combine(dir, "dropped.rulzgrid");
        var pictures = Pictures(Path.Combine(dir, "dropped"));
        GridFile.Write(new GridState(pictures.Take(3).Select(p => Cell.New(new ImageRecord(p, "x", 40, 30, 1))), new GridSettings()), path);
        var w = ShowWindow();
        w.OpenOrAdd(new[] { pictures[3], path });
        Loaded(w);
        Check(Cells(w).Count == 1 && w.Title == App, "a grid file among images is left out");
        string said = null;
        WithDialog(d => said = string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text)), () => { w.OpenOrAdd(new[] { path, path }); PumpUntil(() => said != null, 10000); });
        Check(said != null && said.Contains("one grid") && Cells(w).Count == 1, "two grids are refused: " + said);

        string folder = Environment.CurrentDirectory;
        try
        {
            Environment.CurrentDirectory = dir; // as on the command line
            w.OpenOrAdd(new[] { "dropped.rulzgrid" });
            Environment.CurrentDirectory = Path.GetPathRoot(dir);
            Loaded(w);
        }
        finally { Environment.CurrentDirectory = folder; }
        Check(Cells(w).Count == 3 && w.Title == "dropped.rulzgrid - " + App, "one grid opens, also by a relative path: " + w.Title);
        w.columnsBox.Value = 1;
        w.SaveGrid();
        PumpUntil(() => Get<int>(w, "saves") == 0, 20000);
        Check(GridFile.Read(path).Settings.Columns == 1, "and is saved where it was");
        w.Close();
    }

    static void ClearingAsks(string dir)
    {
        var pictures = Pictures(Path.Combine(dir, "clearing", "one"));
        Pictures(Path.Combine(dir, "clearing", "two"));
        var answer = MessageBoxResult.Cancel;
        string said = null;
        MainWindow.AskSave = (o, title, text) => { said = text; return answer; };
        var w = WithImages(pictures);
        try
        {
            w.colLabelsBox.Text = "x";
            w.ClearAll();
            Check(Cells(w).Count == 4 && said != null && said.StartsWith("Every image comes off the grid."), "Clear All asks about saving, and Cancel keeps the grid: " + said);

            string[] folders = { Path.Combine(dir, "clearing", "one"), Path.Combine(dir, "clearing", "two") };
            said = null;
            Drop(w, folders, Ok);
            Check(said != null && Cells(w).Count == 4 && Status(w) == "Nothing was added.", "a grid from folders asks too: " + Status(w));
            answer = MessageBoxResult.No;
            Drop(w, folders, Ok);
            Check(Cells(w).Count == 8 && w.Title == App, "Don't save makes it");
            said = null;
            w.Close();
            Check(said == null && !w.IsVisible, "and what the folders gave is not asked about");

            w = WithImages(pictures);
            w.colLabelsBox.Text = "x";
            w.ClearAll();
            Check(Cells(w).Count == 0, "Don't save clears");
            string path = Path.Combine(dir, "clearing.rulzgrid"), offered = "none";
            w.Undo();
            SaveAt(w, path);
            WithDialog(d => Press(d, "Remove all"), w.ClearAll);
            Check(Cells(w).Count == 0 && w.Title == App, "a saved grid is cleared after the usual question, and lets go of its file");
            w.AddFiles(pictures.Take(1));
            Loaded(w);
            MainWindow.PickSaveFile = (o, now) => { offered = now; return null; };
            w.SaveGrid();
            Pump(50);
            Check(offered == null && GridFile.Read(path).Cells.Count == 4, "so the next grid is not saved over it");
        }
        finally { MainWindow.AskSave = (o, title, text) => MessageBoxResult.No; if (w.IsVisible) w.Close(); }
    }

    static void GridMenuItems(string dir)
    {
        var w = ShowWindow();
        string On() => string.Join(", ", w.GridMenu().Items.OfType<MenuItem>().Where(i => i.IsEnabled).Select(i => (string)i.Header));
        Check(On() == "Paste, Open grid…", "an empty grid can only be pasted in or opened: " + On());
        var pictures = Pictures(Path.Combine(dir, "menu"));
        w.AddFiles(pictures);
        Loaded(w);
        Check(On() == "Undo: adding 4 images, Copy grid, Paste, Save grid, Save grid as…, Open grid…", "with images it can be copied and saved: " + On());
        string path = Path.Combine(dir, "menu.rulzgrid");
        MainWindow.PickSaveFile = (o, now) => path;
        Click(w.GridMenu(), "Save grid");
        Check(PumpUntil(() => w.Title == "menu.rulzgrid - " + App, 10000), "Save grid saves");

        // Ctrl+S, but not AltGr+S, which types a letter.
        bool Key(Key key, params int[] held)
        {
            var state = new byte[256];
            foreach (int vk in held) state[vk] = 0x80;
            var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(w), 0, key) { RoutedEvent = Keyboard.PreviewKeyDownEvent };
            SetKeyboardState(state);
            try { w.RaiseEvent(e); }
            finally { SetKeyboardState(new byte[256]); }
            return e.Handled;
        }
        w.columnsBox.Value = 2;
        Check(!Key(System.Windows.Input.Key.S, 0x11, 0xA2, 0x12, 0xA5) && w.Title.Contains("*"), "AltGr+S is not Ctrl+S");
        Check(Key(System.Windows.Input.Key.S, 0x11, 0xA2) && PumpUntil(() => w.Title == "menu.rulzgrid - " + App, 10000) && GridFile.Read(path).Settings.Columns == 2, "Ctrl+S saves");

        w.ClearAllNow();
        File.Delete(pictures[0]);
        MainWindow.PickOpenFile = o => path;
        Click(w.GridMenu(), "Open grid…");
        Loaded(w);
        Check(Cells(w).Count == 4 && On().EndsWith("Find missing images…"), "with one missing it can be looked for: " + On());
        w.Close();
    }
}
