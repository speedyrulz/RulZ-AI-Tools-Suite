// Tests for 1.8.0 that need no window: empty slots in the layout and the export, lining up groups in rows or columns,
// and finding folders. Run from ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;
using Matrix = RulZImageGrid.Matrix; // WPF has one too

static class SlotTests
{
    static Action<bool, string> Check;

    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        Layout();
        Exports(dir);
        OnlyGaps(dir);
        LiningUp();
        TooManySlots();
        Folders(dir);
        PickerInterface();
    }

    static void Layout()
    {
        var s = new GridSettings { Columns = 3, Padding = 20, ShowColLabels = false, RowLabels = new List<string> { "", "", "last" } };
        Size image = new Size(100, 50), none = new Size(0, 0);
        var sizes = new List<Size> { image, none, image, none, none, none, none, none, none };
        var L = GridLayout.Compute(s, sizes);
        Check(L.CellW == 100 && L.CellH == 50 && L.Rows == 3 && L.Count == 9, "empty slots take their place and don't change the tiles' size");
        Check(L.ImageRect(1, 0, 0) == L.CellRect(1), "an empty slot is as big as its cell");
        Check(L.HitTest(L.CellRect(4).TopLeft + new Vector(5, 5)) == 4, "an empty slot can be pointed at");
        Check(s.ForExport(9).ShowRowLabels, "the label of a last row without images is saved");
        Check(!s.ForExport(6).ShowRowLabels, "one past the grid's end is not");

        L = GridLayout.Compute(s, Enumerable.Repeat(none, 6).ToList());
        Check(L.CellW == 400 && L.CellH == 300 && !double.IsNaN(L.Width) && L.Height > 600, "a grid of empty slots only has tiles of the usual size");

        s.CaptionLines = 3;
        L = GridLayout.Compute(s, new List<Cell> { Cell.Gap(), Cell.New(new ImageRecord("x.png", "x", 100, 50, 1)) });
        Check(L.CellW == 100 && Cell.Gap().Caption == "" && Cell.Gap().ToItem(null).IsEmpty, "an empty cell has no text and no image");
    }

    static bool IsBackground(byte[] px, int stride, Rect area, double scale, Color c)
    {
        for (int y = (int)Math.Ceiling(area.Top * scale) + 1; y < area.Bottom * scale - 1; y++)
            for (int x = (int)Math.Ceiling(area.Left * scale) + 1; x < area.Right * scale - 1; x++)
                if (px[y * stride + x * 3] != c.B || px[y * stride + x * 3 + 1] != c.G || px[y * stride + x * 3 + 2] != c.R) return false;
        return true;
    }

    // Grids with gaps, whole empty rows among them: the same file drawn whole and in bands, with nothing in the gaps.
    static void Exports(string dir)
    {
        string folder = Path.Combine(dir, "gaps");
        Directory.CreateDirectory(folder);
        var n = ImageGridTests.Noise(folder, 5);
        ImageItem Gap() => ImageItem.Gap();
        var grids = new Dictionary<string, List<ImageItem>>
        {
            { "a gap in a row", new List<ImageItem> { n[0], Gap(), n[1], n[2], n[3], n[4] } },
            { "empty rows", new List<ImageItem> { Gap(), Gap(), Gap(), n[0], Gap(), n[1], Gap(), Gap(), Gap(), Gap(), Gap(), Gap(), Gap(), n[2], Gap(), Gap(), Gap(), Gap() } },
        };
        long usual = Renderer.BandBytes;
        string file = Path.Combine(folder, "out.png");
        try
        {
            foreach (var kv in grids)
                foreach (double scale in new[] { 1, 0.5 })
                {
                    var items = kv.Value;
                    int rows = items.Count / 3;
                    var s = new GridSettings
                    {
                        Columns = 3, Padding = 12, Background = Color.FromRgb(200, 220, 240), ColLabels = new List<string> { "A", "B", "C" },
                        RowLabels = Enumerable.Range(1, rows).Select(r => "row " + r).ToList(),
                    }.ForExport(items.Count);
                    string what = $"{kv.Key} at {scale}";
                    var layout = GridLayout.Compute(s, items);
                    Check(s.ShowRowLabels && layout.Rows == rows, "every row has its label: " + what);
                    Check(Renderer.CanDrawInBands(layout, items, scale), "gaps don't stop a grid from being drawn in bands: " + what);

                    var log = new List<string>();
                    Renderer.BandBytes = usual;
                    var whole = ImageGridTests.Bytes(Renderer.Render(s, items, scale, false, m => log.Add(m)), PixelFormats.Bgr24, out int stride);
                    int images = items.Count(i => !i.IsEmpty);
                    Check(log.SequenceEqual(Enumerable.Range(1, images).Select(i => $"Loading image {i} of {images}…")), "only images are counted while loading: " + string.Join(", ", log));
                    Renderer.BandBytes = 0;
                    using (var p = new Renderer.BandedPicture(s, items, scale, false, false, null))
                    {
                        Check(p.BandHeight < layout.RowStride * scale * 2.5, $"an empty row makes no bigger band ({p.BandHeight} lines): {what}");
                        double guess = Renderer.EstimateExportBytes(layout, items, scale);
                        Check(guess > 0 && !double.IsNaN(guess) && guess < p.PixelWidth * 4.0 * p.PixelHeight * 2, "the memory estimate makes sense: " + what);
                    }
                    Renderer.Export(s, items, file, scale, false, 90, false, null).Wait();
                    byte[] banded;
                    using (var fs = File.OpenRead(file))
                        banded = ImageGridTests.Bytes(BitmapDecoder.Create(fs, BitmapCreateOptions.None, BitmapCacheOption.OnLoad).Frames[0], PixelFormats.Bgr24, out _);
                    string wrong = ImageGridTests.Differs(whole, banded, stride);
                    Check(wrong == null, $"{what}: the same whole and in bands: {wrong}");
                    for (int i = 0; i < items.Count; i++)
                    {
                        var area = layout.CellRect(i);
                        if (items[i].IsEmpty) area.Height += layout.CaptionH;
                        Check(IsBackground(whole, stride, area, scale, s.Background) == items[i].IsEmpty
                            && IsBackground(banded, stride, area, scale, s.Background) == items[i].IsEmpty, $"slot {i} shows {(items[i].IsEmpty ? "only the background" : "its image")}: {what}");
                    }
                }
        }
        finally { Renderer.BandBytes = usual; }
        Check(!ExportWindow.IsSourceImage(Path.Combine(folder, "new.png"), grids["empty rows"]) && !ExportWindow.IsSourceImage(file, grids["empty rows"])
            && ExportWindow.IsSourceImage(n[2].Path, grids["empty rows"]), "a gap is no source image");
        Directory.Delete(folder, true);
    }

    static void OnlyGaps(string dir)
    {
        var items = Enumerable.Range(0, 5).Select(i => ImageItem.Gap()).ToList();
        var s = new GridSettings { Columns = 2, RowLabels = new List<string> { "a" } };
        var layout = GridLayout.Compute(s, items);
        Check(Renderer.EstimateExportBytes(layout, items, 1) > 0 && Renderer.Render(s, items, 0.2, false, null, useThumbs: true).PixelWidth > 0, "a grid of only gaps can be drawn");
        long usual = Renderer.BandBytes;
        string file = Path.Combine(dir, "only gaps.png");
        try
        {
            Renderer.BandBytes = 0;
            Renderer.Export(s, items, file, 1, false, 90, false, null).Wait();
            Check(new FileInfo(file).Length > 0, "and saved");
        }
        finally { Renderer.BandBytes = usual; }
        File.Delete(file);
    }

    static MatrixGroup<string> Group(string name, params string[] files)
    {
        var g = new MatrixGroup<string>(name);
        foreach (var f in files) g.Add(Path.GetFileNameWithoutExtension(f), name + ":" + f, Path.GetExtension(f));
        return g;
    }

    static string Slots(MatrixGrid<string> g) => string.Join(" ", g.Slots.Select(x => x ?? "-"));

    static void LiningUp()
    {
        var three = new[] { Group("A", "img10.png", "img1.png", "img2.png"), Group("B", "IMG2.jpg", "img1.webp"), Group("C", "img10.PNG") };
        var g = Matrix.Arrange(three, true, true);
        Check(g.Columns == 3 && g.Rows == 3 && Slots(g) == "A:img1.png A:img2.png A:img10.png B:img1.webp B:IMG2.jpg - - - C:img10.PNG", "groups as rows, by name: " + Slots(g));
        Check(g.ColLabels.SequenceEqual(new[] { "img1", "img2", "img10" }) && g.RowLabels.SequenceEqual(new[] { "A", "B", "C" }) && g.EmptySlots == 3 && g.Across == 3, "with the labels of both sides");
        g = Matrix.Arrange(three, false, true);
        Check(Slots(g) == "A:img1.png B:img1.webp - A:img2.png B:IMG2.jpg - A:img10.png - C:img10.PNG" && g.ColLabels[0] == "A" && g.RowLabels[2] == "img10", "groups as columns: " + Slots(g));
        g = Matrix.Arrange(three, true, false);
        Check(Slots(g) == "A:img1.png A:img2.png A:img10.png B:img1.webp B:IMG2.jpg - C:img10.PNG - -" && g.ColLabels.Count == 0, "by position, in name order: " + Slots(g));

        // The same name with two extensions in one folder counts as two, and goes with its own kind elsewhere.
        g = Matrix.Arrange(new[] { Group("A", "x.jpg", "x.png", "y.png"), Group("B", "x.png", "y.jpg") }, true, true);
        Check(Slots(g) == "A:x.jpg A:x.png A:y.png - B:x.png B:y.jpg" && g.ColLabels.SequenceEqual(new[] { "x.jpg", "x.png", "y" }), "two extensions are two names: " + Slots(g) + " " + string.Join(",", g.ColLabels));
        // Nothing is ever dropped, not even keys that are the same in every way.
        g = Matrix.Arrange(new[] { new MatrixGroup<string>("A").Add("k", "1").Add("K", "2"), new MatrixGroup<string>("B").Add("k", "3") }, true, true);
        Check(Slots(g) == "1 2 3 -", "two items with the same key both get a slot: " + Slots(g));

        Check(Matrix.KeysMatch(new[] { Group("A", "1.png", "2.png", "3.png"), Group("B", "1.png", "2.png", "4.png") }), "half of the names in two folders is enough to go by name");
        Check(!Matrix.KeysMatch(new[] { Group("A", "1.png", "3.png"), Group("B", "1.png", "4.png") }), "under half is not");
        Check(!Matrix.KeysMatch(new[] { Group("A", "1.png") }), "one folder alone has nothing to match");

        var wide = new[] { Group("A", Enumerable.Range(1, 101).Select(i => i + ".png").ToArray()), Group("B", "1.png") };
        Check(Matrix.Arrange(wide, true, true).TooWide && !Matrix.Arrange(wide, false, true).TooWide, "more than 100 columns is too wide, and the other direction is not");
        g = Matrix.Arrange(new MatrixGroup<string>[0], true, true);
        Check(g.Slots.Length == 0 && g.Columns == 0, "no groups give no grid");

        g = FolderGrid.Arrange(new[] { Group("A", "short.png", new string('n', 24) + ".png") }, true, true);
        Check(g.ColLabels.Count == 2, "file names of up to 24 characters become labels");
        g = FolderGrid.Arrange(new[] { Group("A", "short.png", new string('n', 25) + ".png") }, false, true);
        Check(g.RowLabels.Count == 0 && g.ColLabels.Single() == "A", "longer ones leave their side without labels; the folder names stay");
    }

    // A grid file holds 10,000 slots, so a grid of more could never be saved.
    static void TooManySlots()
    {
        MatrixGroup<string>[] Folders(int count, int images, bool sameNames) => Enumerable.Range(1, count)
            .Select(f => Group("f" + f, Enumerable.Range(1, images).Select(k => (sameNames ? "p" : "f" + f + "_") + k + ".png").ToArray())).ToArray();
        var g = Matrix.Arrange(Folders(100, 100, true), false, true);
        Check(!g.TooBig && g.SlotCount == 10000 && g.Slots.Length == 10000 && g.EmptySlots == 0, $"100 folders of 100 images fit exactly ({g.SlotCount})");
        foreach (bool rows in new[] { false, true })
        {
            g = Matrix.Arrange(Folders(20, 26, false), rows, true);
            Check(g.TooBig && g.Slots == null && g.SlotCount == 10400 && g.EmptySlots == 9880 && g.Across == 520, $"520 names in 20 folders take too many slots, which are not made ({g.SlotCount}, {g.EmptySlots})");
            g = Matrix.Arrange(Folders(20, 26, false), rows, false);
            Check(!g.TooBig && !g.TooWide && g.Slots.Length == 520, "by position they fit");
        }
        g = Matrix.Arrange(Folders(47000, 1, false), true, true);
        Check(g.TooBig && g.SlotCount == 2209000000, $"more slots than a whole number holds are counted right ({g.SlotCount})");
    }

    static void Folders(string dir)
    {
        string root = Path.Combine(dir, "folders to line up");
        string In(params string[] parts) => Path.Combine(new[] { root }.Concat(parts).ToArray());
        void Put(string folder, params string[] names)
        {
            Directory.CreateDirectory(folder);
            foreach (var f in names) File.WriteAllText(Path.Combine(folder, f), "only listed, never opened");
        }
        Put(In("step10"), "b.png", "a.png");
        Put(In("step2"), "a.png", "img10.png", "img2.png", "notes.txt");
        Put(In("nothing"), "notes.txt");
        Put(In("own"), "mine.png");
        Put(In("own", "one"), "1.png");
        Put(In("own", "two"), "2.png");
        Put(In("other", "step2"), "a.png");
        string Names(FoundImages f) => string.Join(" ", f.Folders.Select(x => x.Name + "=" + string.Join(",", x.Files.Select(Path.GetFileName))));
        string Files(FoundImages f) => string.Join(" ", f.Files.Select(Path.GetFileName));

        var found = ImageLoader.Find(new[] { In("step10"), In("step2") });
        Check(Names(found) == "step2=a.png,img2.png,img10.png step10=a.png,b.png", "two folders can be lined up, in name order: " + Names(found));
        Check(Files(found) == "a.png b.png a.png img2.png img10.png", "just adding them keeps the order they were given in: " + Files(found));
        found = ImageLoader.Find(new[] { In("step10"), In("step2"), In("step2", "a.png") });
        Check(found.Folders.Count == 0 && found.Files.Count == 6, "with a loose image among them everything is just added");
        found = ImageLoader.Find(new[] { In("step10"), In("step2"), In("step2", "notes.txt"), In("nothing") });
        Check(found.Folders.Count == 2 && found.WithoutImages == 1, "another loose file doesn't matter, and a folder without images is left out");
        Check(ImageLoader.Find(new[] { In("step2"), In("nothing") }).Folders.Count == 0, "one folder with images is just added");
        Check(ImageLoader.Find(new[] { In("step2"), In("step2") + Path.DirectorySeparatorChar }).Folders.Count == 0, "and so is one given twice");

        found = ImageLoader.Find(new[] { root });
        Check(Names(found) == "own=mine.png step2=a.png,img2.png,img10.png step10=a.png,b.png" && found.Files.Count == 6, "a folder that only holds folders offers those: " + Names(found));
        found = ImageLoader.Find(new[] { In("own") });
        Check(found.Folders.Count == 0 && Files(found) == "mine.png", "one with images of its own doesn't");
        found = ImageLoader.Find(new[] { In("own") }, foldersAsked: true);
        Check(Names(found) == "one=1.png two=2.png" && Files(found) == "1.png 2.png", "unless folders were asked for: " + Names(found));
        found = ImageLoader.Find(new[] { In("step2"), In("other", "step2") });
        Check(Names(found).Contains(@"other\step2=a.png") && Names(found).Contains(@"folders to line up\step2="), "folders of the same name show where they are: " + Names(found));
        Check(ImageLoader.Find(new[] { In("step2"), In("step10") }, stop: () => true).Files.Count == 0, "a stop leaves the folders unread");
        found = ImageLoader.Find(new[] { In("step2"), In("gone") });
        Check(found.Failed.Count == 1 && found.Files.Count == 3, "a folder that is gone is reported");
        Directory.Delete(root, true);
    }

    // Windows' folder dialog is made and set up, but not shown: a method in the wrong place in the interface shows here.
    static void PickerInterface()
    {
        string wrong = null;
        uint options = 0;
        try { options = FolderPicker.Options(); }
        catch (Exception ex) { wrong = ex.Message; }
        const uint want = FolderPicker.PickFolders | FolderPicker.AllowMultiSelect;
        Check((options & want) == want, $"the dialog for picking several folders is set up ({options:X}, {wrong})");
    }
}
