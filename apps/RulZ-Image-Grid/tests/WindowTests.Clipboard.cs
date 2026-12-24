// Window tests for 1.10.0: pasting and copying, saving a grid with pasted pictures, clearing those, and the Copy button of
// the Export window. The clipboard is a stand-in.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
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
    static void ClipboardWindowTests(string dir)
    {
        dir = Path.Combine(dir, "window clipboard");
        Directory.CreateDirectory(dir);
        dir = Path.GetFullPath(dir);
        var pickSave = MainWindow.PickSaveFile;
        Check(PastedPictures.Folder == Path.Combine(Settings.Folder, "Pasted") && Settings.Folder.StartsWith(Path.GetFullPath(Path.GetDirectoryName(dir)), StringComparison.OrdinalIgnoreCase),
            "pasted pictures are kept beside the settings, wherever those are: " + PastedPictures.Folder);
        MainWindow.AskSave = (o, title, text) => MessageBoxResult.No;
        var look = ShowWindow();
        look.SwitchLook(true); // the windows made after this have the new look, whose messages a test can answer
        try
        {
            int n = 0;
            foreach (var test in new Action<string>[]
            {
                CopyAndPasteKeys, PastedFiles, NothingToPaste, QuickPastes, ClearedWhilePasting, PasteNotSaved, CopiedAsItWas, CopyRefusals,
                SavingPasted, SavingPastedTwice, SavingPastedFails, EditedWhileSavingPasted, ClearingPasted, ClearingWaits, ExportCopies,
            })
            {
                string home = Path.Combine(dir, "test " + ++n);
                Directory.CreateDirectory(home);
                using (new ClipboardTests.StandIn(Path.Combine(home, "Pasted"))) test(home);
            }
        }
        finally
        {
            MainWindow.PickSaveFile = pickSave;
            MainWindow.WriteGrid = GridFile.Write;
            look.SwitchLook(false);
            look.Close();
        }
        foreach (bool newLook in new[] { false, true }) ClearButton(newLook);
    }

    static void Clip(Color c) => ClipboardImages.Read = () => ClipboardTests.With(("PNG", ClipboardTests.Png(40, 30, c)));

    static bool Pasted(MainWindow w) => PumpUntil(() => Get<int>(w, "loading") == 0, 20000);

    /// <summary>A window with a pasted picture of each of these colors.</summary>
    static MainWindow WithPasted(params Color[] colors)
    {
        var w = ShowWindow();
        foreach (var c in colors)
        {
            Clip(c);
            w.Paste();
            Pasted(w);
        }
        PumpUntil(() => PreviewsLoaded(w), 10000);
        return w;
    }

    static string[] PastedFilesNow() => Directory.Exists(PastedPictures.Folder) ? Directory.GetFiles(PastedPictures.Folder) : new string[0];
    static string Said(Window d) => string.Join("\n", Descendants(d).OfType<TextBlock>().Select(t => t.Text));
    static bool InPasted(Cell c) => !c.IsEmpty && c.Image.Path.StartsWith(PastedPictures.Folder, StringComparison.OrdinalIgnoreCase);
    static IEnumerable<GridState> Steps(MainWindow w) => Get<History>(w, "history").States;

    static bool Press(MainWindow w, Key key, params int[] held)
    {
        var state = new byte[256];
        foreach (int vk in held) state[vk] = 0x80;
        var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(w), 0, key) { RoutedEvent = Keyboard.PreviewKeyDownEvent };
        SetKeyboardState(state);
        try { w.RaiseEvent(e); }
        finally { SetKeyboardState(new byte[256]); }
        return e.Handled;
    }

    static void CopyAndPasteKeys(string dir)
    {
        const int Ctrl = 0x11, LeftCtrl = 0xA2, Alt = 0x12, RightAlt = 0xA5;
        int read = 0, wrote = 0;
        ClipboardImages.Read = () => { Interlocked.Increment(ref read); return ClipboardTests.With(("PNG", ClipboardTests.Png(40, 30, Colors.Red))); };
        ClipboardImages.Write = d => Interlocked.Increment(ref wrote);
        var w = ShowWindow();
        try
        {
            Keyboard.ClearFocus();
            Check(!Press(w, Key.V) && !Press(w, Key.V, Ctrl, LeftCtrl, Alt, RightAlt) && Get<int>(w, "loading") == 0, "V and AltGr+V paste nothing");
            Check(Press(w, Key.V, Ctrl, LeftCtrl) && Pasted(w) && Cells(w).Count == 1 && read == 1, $"Ctrl+V pastes ({Cells(w).Count})");
            Check(UndoName(w) == "adding an image" && Status(w) == "Added 1 image." && Cells(w)[0].Caption.StartsWith("Pasted "), "a picture is added as an image, in one step: " + Status(w));
            Check(PastedFilesNow().SequenceEqual(new[] { Cells(w)[0].Image.Path }), "from its file in the Pasted folder");
            Check(Pixels(w).Length > 0 && ClipboardTests.Pixels(Get<Dictionary<int, BitmapSource>>(w, "thumbs")[Cells(w)[0].Id]).Take(4).SequenceEqual(new byte[] { 0, 0, 255, 255 }), "and shows that picture");

            Check(Press(w, Key.C, Ctrl, LeftCtrl) && PumpUntil(() => !Get<bool>(w, "copying"), 20000) && wrote == 1 && Status(w).StartsWith("Copied the grid as a "), "Ctrl+C copies: " + Status(w));

            typeof(MainWindow).GetField("dragIndex", Private).SetValue(w, 0);
            Check(Press(w, Key.V, Ctrl, LeftCtrl) && Press(w, Key.C, Ctrl, LeftCtrl) && Get<int>(w, "loading") == 0 && !Get<bool>(w, "copying"), "neither does anything while a tile is held down");
            Call(w, "EndDrag");

            Check(MainWindow.IsTextEditor(new TextBox()) && MainWindow.IsTextEditor(new RichTextBox()) && MainWindow.IsTextEditor(new PasswordBox())
                && !MainWindow.IsTextEditor(new Button()) && !MainWindow.IsTextEditor(null), "a box to type in has keys of its own");
            // The window is never activated here, so Windows may not give it the focus: only checked when it does.
            if (w.columnsBox.Box.Focus() && Keyboard.FocusedElement == w.columnsBox.Box)
                Check(!Press(w, Key.V, Ctrl, LeftCtrl) && !Press(w, Key.C, Ctrl, LeftCtrl) && Get<int>(w, "loading") == 0 && !Get<bool>(w, "copying"), "in a box Ctrl+V and Ctrl+C are the box's own");
            Keyboard.ClearFocus();
            Check(read == 1 && wrote == 1, $"and the clipboard was left alone ({read}, {wrote})");

            Click(w.GridMenu(), "Paste");
            Pasted(w);
            Click(w.GridMenu(), "Copy grid");
            PumpUntil(() => !Get<bool>(w, "copying"), 20000);
            Check(Cells(w).Count == 2 && wrote == 2, "the Grid menu has both");
            var keys = w.GridMenu().Items.OfType<MenuItem>().Where(i => (string)i.Header == "Copy grid" || (string)i.Header == "Paste").Select(i => i.InputGestureText);
            Check(string.Join(" ", keys) == "Ctrl+C Ctrl+V", "with their keys");
        }
        finally { w.Close(); }
    }

    static void PastedFiles(string dir)
    {
        var pictures = Pictures(Path.Combine(dir, "pictures"));
        ClipboardImages.Read = () => { var d = new DataObject(); d.SetData(DataFormats.FileDrop, pictures.Skip(1).ToArray(), false); return d; };
        var w = WithImages(pictures.Take(1));
        w.Paste();
        Pasted(w);
        Check(string.Join(" ", Cells(w).Select(c => c.Image.Name)) == "a b c d" && UndoName(w) == "adding 3 images", "copied files are added at the end, where they are: " + string.Join(" ", Cells(w).Select(c => c.Image.Name)));
        Check(Cells(w).Select(c => c.Image.Path).SequenceEqual(pictures) && PastedFilesNow().Length == 0, "without a copy of them");

        string path = Path.Combine(dir, "g.rulzgrid");
        SaveAt(w, path);
        w.ClearAllNow();
        ClipboardImages.Read = () => { var d = new DataObject(); d.SetData(DataFormats.FileDrop, new[] { path }, false); return d; };
        w.Paste();
        Check(PumpUntil(() => w.Title == "g.rulzgrid - " + App, 20000) && Cells(w).Count == 4, "a copied grid file is opened, as when it is dropped: " + w.Title);
        Pasted(w);
        w.Close();
    }

    static void NothingToPaste(string dir)
    {
        var w = ShowWindow();
        int dialogs = 0;
        WithDialog(d => dialogs++, () =>
        {
            ClipboardImages.Read = () => { var d = new DataObject(); d.SetText("https://example.com/a.png"); return d; };
            w.Paste();
            Pasted(w);
            Check(Status(w) == "There is no image or file on the clipboard to paste.", "text is nothing to paste: " + Status(w));
            ClipboardImages.Read = () => ClipboardTests.With(("PNG", new byte[50]));
            w.Paste();
            Pasted(w);
            Check(Status(w).StartsWith("Nothing was pasted: ") && Status(w).Contains("damaged"), "a damaged picture is said to be: " + Status(w));
            ClipboardImages.RetryMs = 100;
            ClipboardImages.Read = () => throw new COMException("held", unchecked((int)0x800401D0));
            w.Paste();
            Pasted(w);
            Check(Status(w).Contains("another app is using the clipboard"), "so is a clipboard that is held: " + Status(w));
            Pump(150);
        });
        Check(dialogs == 0 && Cells(w).Count == 0 && UndoName(w) == null && PastedFilesNow().Length == 0, $"none of it opens a message or leaves anything ({dialogs})");
        w.Close();
    }

    // The first picture is slow to come, and the second is there first: they still go in as they were pasted.
    static void QuickPastes(string dir)
    {
        var slow = new ManualResetEventSlim(false);
        int asked = 0;
        ClipboardImages.Read = () =>
        {
            bool first = Interlocked.Increment(ref asked) == 1;
            if (first) slow.Wait(20000);
            return ClipboardTests.With(("PNG", ClipboardTests.Png(40, 30, first ? Colors.Red : Colors.Blue)));
        };
        var w = ShowWindow();
        w.Paste();
        PumpUntil(() => Volatile.Read(ref asked) == 1, 10000);
        w.Paste();
        Check(PumpUntil(() => PastedFilesNow().Any(f => f.EndsWith(".png")), 20000), "the second is read while the first is still coming");
        Pump(100);
        Check(Cells(w).Count == 0, "but waits for its turn");
        slow.Set();
        Check(Pasted(w) && Cells(w).Count == 2, $"both arrive ({Cells(w).Count})");
        string Color(Cell c) { using (var fs = File.OpenRead(c.Image.Path)) return string.Join(" ", ClipboardTests.Pixels(ClipboardTests.Decode(fs)).Take(3)); }
        Check(Cells(w).Count == 2 && Color(Cells(w)[0]) == "0 0 255" && Color(Cells(w)[1]) == "255 0 0", "in the order they were pasted in");
        w.Undo();
        Check(Cells(w).Count == 1, "each is an undo step of its own");
        w.Close();
    }

    static void ClearedWhilePasting(string dir)
    {
        var slow = new ManualResetEventSlim(false);
        bool asked = false;
        ClipboardImages.Read = () => { asked = true; slow.Wait(20000); return ClipboardTests.With(("PNG", ClipboardTests.Png(40, 30, Colors.Red))); };
        var w = ShowWindow();
        w.Paste();
        PumpUntil(() => asked, 10000);
        w.ClearAll();
        slow.Set();
        Check(Pasted(w) && Cells(w).Count == 0 && Status(w) == "Cleared.", $"Clear All stops a paste that is still coming ({Cells(w).Count}): " + Status(w));
        Check(PastedFilesNow().Length == 0, "and nothing is saved for it");
        Clip(Colors.Blue);
        w.Paste();
        Check(Pasted(w) && Cells(w).Count == 1, "the next one works again");

        // Closed meanwhile: it ends quietly.
        slow.Reset();
        asked = false;
        ClipboardImages.Read = () => { asked = true; slow.Wait(20000); return new DataObject(); };
        w.Paste();
        PumpUntil(() => asked, 10000);
        w.Close();
        slow.Set();
        Check(Pasted(w), "a paste ends after its window is closed");
    }

    static void PasteNotSaved(string dir)
    {
        File.WriteAllText(PastedPictures.Folder, "a file where the folder should be");
        Clip(Colors.Red);
        var w = ShowWindow();
        string said = null;
        WithDialog(d => said = Said(d), () => { w.Paste(); PumpUntil(() => said != null, 10000); });
        Check(said != null && said.Contains("Couldn't save the picture") && Pasted(w) && Cells(w).Count == 0, "a picture that can't be saved is said to be: " + said);
        File.Delete(PastedPictures.Folder);
        w.Close();
    }

    static void CopiedAsItWas(string dir)
    {
        var slow = new ManualResetEventSlim(false);
        int wrote = 0;
        IDataObject got = null;
        ClipboardImages.Write = d => { Interlocked.Increment(ref wrote); slow.Wait(20000); got = d; };
        var w = WithImages(Pictures(Path.Combine(dir, "pictures")));
        w.columnsBox.Value = 2;
        w.bgCombo.SelectedIndex = 4; // transparent
        var before = Pixels(w);
        w.CopyGrid();
        w.columnsBox.Value = 4;
        w.CopyGrid();
        PumpUntil(() => wrote > 0, 20000);
        w.CopyGrid();
        Check(Get<bool>(w, "copying") && w.columnsBox.Value == 4, "the window can be used during a copy");
        slow.Set();
        Check(PumpUntil(() => !Get<bool>(w, "copying"), 20000) && wrote == 1, $"a second Ctrl+C doesn't start another ({wrote})");
        var png = ClipboardTests.Decode((Stream)got.GetData("PNG", false));
        var px = new FormatConvertedBitmap(png, PixelFormats.Pbgra32, null, 0);
        var bytes = new byte[px.PixelWidth * px.PixelHeight * 4];
        px.CopyPixels(bytes, px.PixelWidth * 4, 0);
        // Text edges are see-through: unmultiplied for the PNG and back, those can differ by one.
        Check(bytes.Length == before.Length && bytes.Zip(before, (a, b) => Math.Abs(a - b)).Max() <= 1, "what is copied is the grid as it was when the key was pressed");
        Check(Status(w).StartsWith($"Copied the grid as a {png.PixelWidth:N0} × {png.PixelHeight:N0} px image.") && Status(w).Contains("press Ctrl+C again"),
            "the status says the size, and that the grid was copied as it was: " + Status(w));
        w.CopyGrid();
        PumpUntil(() => !Get<bool>(w, "copying"), 20000);
        Check(Status(w).StartsWith("Copied the grid as a ") && Status(w).EndsWith(" px image."), "a copy by itself says only the size: " + Status(w));

        // A grid of more than 40 megapixels.
        string big = GridFileTests.Picture(Path.Combine(dir, "big.png"), 9000, 5000);
        Get<List<Cell>>(w, "cells").Clear();
        w.AddFiles(new[] { big });
        Loaded(w);
        w.CopyGrid();
        PumpUntil(() => !Get<bool>(w, "copying"), 60000);
        png = ClipboardTests.Decode((Stream)got.GetData("PNG", false));
        long size = (long)png.PixelWidth * png.PixelHeight;
        Check(size <= 40000000 && size > 39000000 && Status(w).Contains($"scaled down to {png.PixelWidth:N0} × {png.PixelHeight:N0} px"), $"a big grid is scaled down to 40 megapixels, and the status says so ({size:N0}): " + Status(w));
        w.Close();
    }

    static void CopyRefusals(string dir)
    {
        var w = ShowWindow();
        w.CopyGrid();
        Check(!Get<bool>(w, "copying") && Status(w).Contains("nothing to copy"), "an empty grid says there is nothing to copy: " + Status(w));

        var looked = new List<string>();
        var exists = Disk.Exists;
        var pictures = Pictures(Path.Combine(dir, "pictures"));
        w.AddFiles(pictures.Take(2));
        Loaded(w);
        PumpUntil(() => PreviewsLoaded(w), 10000);
        const string Share = @"\\nowhere.invalid\pictures\x.png";
        Cells(w).Add(Cell.New(new ImageRecord(Share, "x", 40, 30, 1, refused: true)));
        File.Delete(pictures[0]);
        Disk.Exists = p => { lock (looked) looked.Add(p); return exists(p); };
        try
        {
            string said = null;
            WithDialog(d => said = Said(d), () => { w.CopyGrid(); PumpUntil(() => said != null, 10000); });
            Check(said != null && said.Contains("so the grid can't be copied") && said.Contains(pictures[0]) && said.Contains(Share) && !said.Contains(pictures[1]), "missing and refused images are listed: " + said);
            Check(!looked.Contains(Share) && looked.Contains(pictures[0]), "a refused one is never looked at");
            Check(PumpUntil(() => !Get<bool>(w, "copying"), 10000), "and the copy has ended");
        }
        finally { Disk.Exists = exists; }
        Cells(w).RemoveAll(c => c.Image.Path != pictures[1]);

        ClipboardImages.RetryMs = 100;
        ClipboardImages.Write = d => throw new COMException("held", unchecked((int)0x800401D0));
        w.CopyGrid();
        PumpUntil(() => !Get<bool>(w, "copying"), 20000);
        Check(Status(w).StartsWith("The grid was not copied: ") && Status(w).Contains("another app is using the clipboard"), "a clipboard that is held is said to be: " + Status(w));
        w.Close();
    }

    static void SavingPasted(string dir)
    {
        string path = Path.Combine(dir, "g.rulzgrid"), pictures = Path.Combine(dir, "g pictures"), ordinary = Pictures(Path.Combine(dir, "own"))[0];
        var plain = WithImages(new[] { ordinary });
        Check(SaveAt(plain, Path.Combine(dir, "plain.rulzgrid")) && !Directory.Exists(Path.Combine(dir, "plain pictures")), "a grid without pasted pictures gets no folder");
        plain.Close();

        var w = WithPasted(Colors.Red, Colors.Blue, Colors.Lime);
        w.AddFiles(new[] { ordinary });
        Loaded(w);
        Call(w, "SetText", Cells(w)[0].Id, "typed");
        w.Undo(); // so there is something to redo
        w.Undo();
        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs").ToDictionary(p => p.Key, p => p.Value);
        var tiles = Get<List<Image>>(w, "tileImages").ToList();
        string undo = UndoName(w), redo = RedoName(w), shown = Shown(w);
        var originals = PastedFilesNow();
        var before = Pixels(w);
        int steps = Steps(w).Count();
        Check(SaveAt(w, path), "a grid with pasted pictures is saved: " + Status(w));
        Check(Directory.GetFiles(pictures).Length == 3, "with a copy of each beside it");
        Check(GridFile.Read(path).Cells.All(c => c.Relative.StartsWith(@"g pictures\") && c.Full.StartsWith(pictures)), "and the file names the copies");
        Check(Cells(w).All(c => Path.GetDirectoryName(c.Image.Path) == pictures), "as the grid on screen does");
        Check(!Steps(w).Any(g => g.Cells.Any(InPasted)), "and every step that can come back");
        Check(!Steps(w).SelectMany(g => new[] { Get<GridDocument>(g, "Document").Saved, Get<GridDocument>(g, "Document").Start }).Any(g => g != null && g.Cells.Any(InPasted)), "and what they are compared with");
        Check(UndoName(w) == undo && RedoName(w) == redo && Steps(w).Count() == steps && Shown(w) == shown && w.Title == "g.rulzgrid - " + App, "that is no step, and nothing is unsaved: " + w.Title);
        Check(Get<Dictionary<int, BitmapSource>>(w, "thumbs").All(p => thumbs.TryGetValue(p.Key, out var t) && t == p.Value) && Get<List<Image>>(w, "tileImages").SequenceEqual(tiles), "the previews stay, and the tiles aren't drawn again");
        Check(originals.All(File.Exists), "the pasted pictures stay as well");

        Directory.Delete(PastedPictures.Folder, true); // nothing may need them now
        Check(Pixels(w).SequenceEqual(before), "the grid looks the same without them");
        w.Redo();
        w.Redo();
        Check(Cells(w).Count == 4 && Cells(w)[0].Text == "typed" && w.Title.Contains("*"), "redo brings the later steps back, which are not in the file");
        while (UndoName(w) != null) w.Undo();
        w.Redo();
        w.Redo();
        w.Redo();
        Check(PumpUntil(() => PreviewsLoaded(w), 10000) && Pixels(w).SequenceEqual(before) && !w.Title.Contains("*"), "the saved step is the saved grid again: " + w.Title);

        // Another place: the copies are ordinary images by now.
        string there = Path.Combine(dir, "other");
        Directory.CreateDirectory(there);
        Check(SaveAt(w, Path.Combine(there, "h.rulzgrid")) && Directory.GetFileSystemEntries(there).Length == 1 && Cells(w).All(c => Path.GetDirectoryName(c.Image.Path) == pictures), "saved elsewhere, the pictures stay where they are");
        w.Close();

        w = ShowWindow();
        Open(w, path);
        Check(Cells(w).Count == 3 && !Cells(w).Any(c => (bool)Call(w, "IsMissing", c)) && Pixels(w).SequenceEqual(before), "the file opens with its pictures");
        w.Close();
    }

    // Two saves right after each other: the second still has the grid from before the first one made its copies.
    static void SavingPastedTwice(string dir)
    {
        string path = Path.Combine(dir, "g.rulzgrid"), pictures = Path.Combine(dir, "g pictures");
        var go = new ManualResetEventSlim(false);
        MainWindow.PickSaveFile = (o, now) => path;
        MainWindow.WriteGrid = (grid, to) => { go.Wait(20000); GridFile.Write(grid, to); };
        var w = WithPasted(Colors.Red, Colors.Blue);
        try
        {
            w.SaveGrid();
            w.columnsBox.Value = 1;
            w.SaveGrid();
            Pump(50);
            go.Set();
            PumpUntil(() => Get<int>(w, "saves") == 0, 20000);
            Check(w.Title == "g.rulzgrid - " + App && Directory.GetFiles(pictures).Length == 2 && GridFile.Read(path).Settings.Columns == 1, $"both saves use the same copies, and nothing is unsaved: {w.Title}, {Directory.GetFiles(pictures).Length} files");
            Check(Get<System.Collections.ICollection>(w, "saving").Count == 0, "and nothing of them is kept");
            w.Undo();
            Check(w.Title.Contains("*") && !Cells(w).Any(InPasted), "the grid of before is another one, also with the copies");
        }
        finally
        {
            go.Set();
            MainWindow.WriteGrid = GridFile.Write;
            w.Close();
        }
    }

    static void SavingPastedFails(string dir)
    {
        string path = Path.Combine(dir, "g.rulzgrid"), pictures = Path.Combine(dir, "g pictures");
        var w = WithPasted(Colors.Red);
        SaveAt(w, path);
        byte[] file = File.ReadAllBytes(path);
        Clip(Colors.Blue);
        w.Paste();
        Pasted(w);
        PumpUntil(() => PreviewsLoaded(w), 10000);
        var before = Cells(w).ToList();
        PastedPictures.CopyFile = (from, to) => throw new IOException("the disk is full");
        string said = null;
        WithDialog(d => said = Said(d), () => { w.SaveGrid(); PumpUntil(() => said != null, 10000); });
        PumpUntil(() => Get<int>(w, "saves") == 0, 10000);
        Check(said != null && said.Contains("Couldn't save the grid") && said.Contains("the disk is full"), "a copy that fails is a save that fails: " + said);
        Check(File.ReadAllBytes(path).SequenceEqual(file) && Directory.GetFiles(pictures).Length == 1, "the file is as it was");
        Check(Cells(w).SequenceEqual(before) && InPasted(Cells(w)[1]) && w.Title.Contains("*"), "and so is the grid, still unsaved: " + w.Title);

        // The file itself fails after the copies were made: the grid keeps the originals too.
        PastedPictures.CopyFile = (from, to) => File.Copy(from, to);
        MainWindow.WriteGrid = (grid, to) => throw new IOException("the disk is full");
        said = null;
        WithDialog(d => said = Said(d), () => { w.SaveGrid(); PumpUntil(() => said != null, 10000); });
        PumpUntil(() => Get<int>(w, "saves") == 0, 10000);
        Check(Cells(w).SequenceEqual(before), "when the file fails after the copies, the grid keeps the originals");
        MainWindow.WriteGrid = GridFile.Write;

        // One that is gone doesn't stop a save.
        File.Delete(before[1].Image.Path);
        foreach (string f in Directory.GetFiles(pictures).Where(f => f != before[0].Image.Path)) File.Delete(f);
        w.SaveGrid();
        PumpUntil(() => Get<int>(w, "saves") == 0, 10000);
        Check(!w.Title.Contains("*") && GridFile.Read(path).Cells[1].Full == before[1].Image.Path, "a pasted picture that is gone is saved as a missing image: " + w.Title);
        w.Close();
    }

    static void EditedWhileSavingPasted(string dir)
    {
        string path = Path.Combine(dir, "g.rulzgrid");
        var go = new ManualResetEventSlim(false);
        MainWindow.PickSaveFile = (o, now) => path;
        MainWindow.WriteGrid = (grid, to) => { go.Wait(20000); GridFile.Write(grid, to); };
        var w = WithPasted(Colors.Red, Colors.Blue);
        try
        {
            w.SaveGrid();
            Call(w, "SetText", Cells(w)[1].Id, "while saving");
            Clip(Colors.Lime);
            w.Paste();
            Pasted(w);
            string shown = Shown(w);
            go.Set();
            PumpUntil(() => Get<int>(w, "saves") == 0, 20000);
            Check(Shown(w) == shown && w.Title.Contains("*"), "what was done during a save is still there, and unsaved: " + w.Title);
            Check(!InPasted(Cells(w)[0]) && !InPasted(Cells(w)[1]) && InPasted(Cells(w)[2]), "the saved pictures are the copies, the new one isn't yet");
            Check(GridFile.Read(path).Cells.Count == 2 && GridFile.Read(path).Cells[1].Text == null, "the file has the grid of before");
            w.Undo();
            w.Undo();
            Check(!w.Title.Contains("*") && Cells(w).Count == 2 && Cells(w)[1].Text == null, "undone, the grid is the saved one: " + w.Title);
        }
        finally
        {
            go.Set();
            MainWindow.WriteGrid = GridFile.Write;
            w.Close();
        }
    }

    static void ClearingPasted(string dir)
    {
        var w = ShowWindow();
        bool Ended() => PumpUntil(() => !Get<bool>(w, "clearingPasted"), 10000);
        w.ClearPastedPictures();
        Check(Ended() && Status(w) == "There are no pasted pictures to clear.", "with nothing to clear it says so: " + Status(w));

        foreach (var c in new[] { Colors.Red, Colors.Blue, Colors.Lime })
        {
            Clip(c);
            w.Paste();
            Pasted(w);
        }
        PumpUntil(() => PreviewsLoaded(w), 10000);
        w.Undo();
        w.ClearPastedPictures();
        Check(Ended() && Status(w).Contains("nothing to clear") && PastedFilesNow().Length == 3, "what is on the grid or can be redone is all kept: " + Status(w));

        // Two of nobody's, one of somebody else.
        string free = Path.Combine(PastedPictures.Folder, "Pasted 2020-01-02 03.04.05.png"), held = Path.Combine(PastedPictures.Folder, "Pasted 2020-01-02 03.04.05 (2).png"), foreign = Path.Combine(PastedPictures.Folder, "holiday.png");
        foreach (string f in new[] { free, held, foreign }) File.WriteAllBytes(f, new byte[3000]);
        string said = null;
        bool safe = false;
        void Answer(string button) => WithDialog(d =>
        {
            said = Said(d);
            var buttons = Descendants(d).OfType<Button>().ToList();
            safe = buttons.Single(b => (string)b.Content == "Keep them").IsDefault && !buttons.Single(b => (string)b.Content == "Delete").IsDefault;
            Press(d, button);
        }, () => { w.ClearPastedPictures(); Ended(); });
        Answer("Keep them");
        Check(said != null && said.Contains("5 pasted pictures") && said.Contains("3 are kept") && said.Contains("Delete 2 pictures?") && said.Contains("6 KB") && said.Contains("isn't saved to a file"), "the question says how many, how big, and what they may be needed for: " + said);
        Check(safe, "Enter keeps them");
        Check(PastedFilesNow().Length == 6 && Status(w).Contains("left alone"), "no answer but a yes deletes any: " + Status(w));
        using (new FileStream(held, FileMode.Open, FileAccess.Read, FileShare.Read)) Answer("Delete");
        Check(!File.Exists(free) && File.Exists(held) && File.Exists(foreign) && PastedFilesNow().Length == 5, "a yes deletes the ones nothing uses, and no other file");
        Check(Status(w).StartsWith("Deleted 1 pasted picture (3 KB).") && Status(w).Contains("3 in use were kept") && Status(w).Contains("1 couldn't be deleted"), "and it says what was done: " + Status(w));

        // One that comes back to use while the question is open.
        WithDialog(d =>
        {
            Cells(w).Add(ClipboardTests.At(held));
            Press(d, "Delete");
        }, () => { w.ClearPastedPictures(); Ended(); });
        Check(File.Exists(held), "what is used is worked out again after the answer: " + Status(w));
        Cells(w).RemoveAt(Cells(w).Count - 1);
        w.Close();
    }

    static void ClearingWaits(string dir)
    {
        var w = WithPasted(Colors.Red);
        Directory.CreateDirectory(PastedPictures.Folder);
        string free = Path.Combine(PastedPictures.Folder, "Pasted 2020-01-02 03.04.05.png");
        File.WriteAllBytes(free, new byte[10]);
        int dialogs = 0;
        WithDialog(d => { dialogs++; Press(d, "Delete"); }, () =>
        {
            foreach (string busy in new[] { "loading", "saves" })
            {
                var field = typeof(MainWindow).GetField(busy, Private);
                field.SetValue(w, 1);
                w.ClearPastedPictures();
                PumpUntil(() => !Get<bool>(w, "clearingPasted"), 10000);
                Check(Status(w).Contains("wait until"), $"nothing is cleared during that ({busy}): " + Status(w));
                field.SetValue(w, 0);
            }
            Pump(150);
        });
        Check(dialogs == 0 && File.Exists(free), "nor asked");
        // A paste that starts while the question is open.
        WithDialog(d => { typeof(MainWindow).GetField("loading", Private).SetValue(w, 1); Press(d, "Delete"); }, () =>
        {
            w.ClearPastedPictures();
            PumpUntil(() => !Get<bool>(w, "clearingPasted"), 10000);
        });
        typeof(MainWindow).GetField("loading", Private).SetValue(w, 0);
        Check(File.Exists(free) && Status(w).Contains("wait until"), "and that is asked again after the answer: " + Status(w));
        w.Close();
    }

    static void ExportCopies(string dir)
    {
        IDataObject got = null;
        var slow = new ManualResetEventSlim(true);
        ClipboardImages.Write = d => { slow.Wait(20000); got = d; };
        var w = WithImages(Pictures(Path.Combine(dir, "pictures")));
        var s = Now(w).ForExport(4);
        (s.Transparent, s.Background) = (true, Colors.Transparent);
        var items = (List<ImageItem>)Call(w, "ItemsToDraw");
        ExportWindow Window(List<ImageItem> of)
        {
            var win = new ExportWindow(w, s, of) { ShowActivated = false };
            win.Show();
            Pump(100);
            return win;
        }
        var ex = Window(items);
        Button Copy() => Get<Button>(ex, "copyBtn");
        Button Save() => Get<Button>(ex, "saveBtn");
        string Says() => Get<TextBlock>(ex, "statusText").Text;
        void PressCopy() => Copy().RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
        bool Ended() => PumpUntil(() => !Get<bool>(ex, "busy") && !Get<bool>(ex, "checking"), 20000);

        Check(Copy().IsEnabled && ((Panel)Copy().Parent).Children.IndexOf(Copy()) == ((Panel)Save().Parent).Children.IndexOf(Save()) + 1, "Copy is beside Save");
        Get<TextBox>(ex, "scaleBox").Text = "50";
        Get<RadioButton>(ex, "jpgRadio").IsChecked = true;
        PressCopy();
        Check(Ended() && got != null && ex.IsVisible, "copying leaves the window open: " + Says());
        var png = ClipboardTests.Decode((Stream)got.GetData("PNG", false));
        Check(png.PixelWidth == Math.Round(GridLayout.Compute(s, items).Width / 2) && Says() == $"Copied as a {png.PixelWidth:N0} × {png.PixelHeight:N0} px image.", "it has the scale that is set, and the window says so: " + Says());
        Check(ClipboardTests.Pixels(png)[3] == 0, "and stays see-through, whatever the format for files is");
        Check(Copy().IsEnabled && Save().IsEnabled && ex.SavedPath == null, "both buttons are on again");

        // While it runs, and stopped.
        got = null;
        slow.Reset();
        var encoding = new ManualResetEventSlim(false);
        Renderer.EncodeWriteHook = () => { encoding.Set(); slow.Wait(20000); };
        try
        {
            PressCopy();
            Check(PumpUntil(() => encoding.IsSet, 20000), "the copy is under way");
            Check(!Copy().IsEnabled && !Save().IsEnabled && (string)Get<Button>(ex, "cancelBtn").Content == "Stop", "during a copy both are off, and it can be stopped");
            ex.Close();
            Check(ex.IsVisible, "closing the window stops the copy first");
            slow.Set();
            Check(Ended() && Says() == "Copy stopped." && got == null && ex.IsVisible, "a stopped copy leaves the clipboard alone, and the window says so: " + Says());
        }
        finally
        {
            slow.Set();
            Renderer.EncodeWriteHook = null;
        }

        ClipboardImages.RetryMs = 100;
        ClipboardImages.Write = d => throw new COMException("held", unchecked((int)0x800401D0));
        PressCopy();
        Check(Ended() && Says().StartsWith("Not copied: ") && Copy().IsEnabled, "a clipboard that is held is said to be: " + Says());

        items[0].Path += ".gone";
        string said = null;
        WithDialog(d => said = Said(d), () => { PressCopy(); PumpUntil(() => said != null, 10000); });
        Check(said != null && said.Contains("so the grid can't be copied") && said.Contains("a.png.gone"), "a missing image is named, as for a save: " + said);
        Ended();
        ex.Close();
        Check(!ex.IsVisible, "then the window closes");

        // 9,000 × 5,000 px and the space around it: 45 megapixels and more.
        ex = Window(new List<ImageItem> { new ImageItem { Path = items[1].Path, Name = "big", PixelW = 9000, PixelH = 5000, Thumb = items[1].Thumb } });
        string Warns() => Get<TextBlock>(ex, "warnText").Text;
        Check(!Copy().IsEnabled && Save().IsEnabled && Warns().Contains("Copy works up to 40 megapixels"), "above 40 megapixels Copy is off and the window says why, while Save goes on: " + Warns());
        Get<TextBox>(ex, "scaleBox").Text = "50";
        Check(Copy().IsEnabled && !Warns().Contains("Copy works"), "at a lower scale it is on again");
        ex.Close();
        w.Close();
    }

    // Both looks have the button, and the keys are in the new look's help.
    static void ClearButton(bool newLook)
    {
        var w = ShowWindow();
        w.SwitchLook(newLook);
        Pump(100);
        if (newLook)
        {
            Get<Button>(w.CurrentLayout, "helpButton").RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            Pump(50);
            var help = Descendants(Get<Border>(w.CurrentLayout, "sidePanel")).OfType<TextBlock>().Select(t => t.Text).ToList();
            Check(help.Contains("Ctrl+C") && help.Contains("Ctrl+V"), "Help names the keys");
            Get<Button>(w.CurrentLayout, "settingsButton").RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            Pump(50);
        }
        using (new ClipboardTests.StandIn(Path.Combine(Settings.Folder, "no such folder")))
        {
            var button = Descendants(w).OfType<Button>().Where(b => (b.Content as string) == "Clear pasted pictures…").ToList();
            Check(button.Count == 1, $"the settings have the button ({(newLook ? "new" : "old")} look)");
            if (button.Count == 1)
            {
                button[0].RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                Check(PumpUntil(() => Status(w) == "There are no pasted pictures to clear.", 10000), "and it works: " + Status(w));
            }
        }
        w.SwitchLook(false);
        w.Close();
    }
}
