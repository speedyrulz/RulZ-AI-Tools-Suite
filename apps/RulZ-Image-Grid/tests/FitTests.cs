// Tests for 1.13.0, "Better fit for mixed shapes": the crop to a shape and rows that fit their images. This file has the
// ones about numbers only; FitTests.Pixels.cs has the pictures. Run from ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using RulZImageGrid;

static partial class FitTests
{
    static Action<bool, string> Check;

    static void Numbers()
    {
        Defaults();
        CropAreas();
        CropInTheLayout();
        FittedRows();
        FittedTexts();
        PointsInRows();
        PartsOfImages();
        LoadedWidths();
        ExportMemory();
    }

    internal static GridSettings Plain(int columns, int padding) =>
        new GridSettings { Columns = columns, Padding = padding, ShowCaptions = false, ShowColLabels = false, ShowRowLabels = false };

    static int Shape(string name)
    {
        int i = CropShapes.Find(name);
        Check(i >= 0, "there is a shape " + name);
        return i;
    }

    internal static ImageItem Item(int w, int h, string text = null) => new ImageItem { PixelW = w, PixelH = h, Name = "x", Text = text };

    static void Defaults()
    {
        var s = new GridSettings();
        Check(!s.FitRows && s.CropShape == 0, "both options start as every grid was before");
        Check(string.Join(" ", CropShapes.All.Select(c => c.Name)) == "off 1:1 4:5 3:4 2:3 3:2 4:3 16:9 9:16", "the shapes and their order, which settings and files depend on");
        Check(CropShapes.Find("2:1") < 0 && CropShapes.Find("") < 0 && CropShapes.Find(null) < 0, "other names are no shape");
        foreach (int odd in new[] { -1, 9, int.MaxValue, int.MinValue }) Check(CropShapes.Area(5, 7, odd) == new Int32Rect(0, 0, 5, 7), $"shape {odd} is off");
    }

    static void CropAreas()
    {
        foreach (var (w, h, shape, x, y, cw, ch) in new[]
        {
            (600, 400, "off", 0, 0, 600, 400), (600, 400, "1:1", 100, 0, 400, 400), (600, 400, "4:5", 140, 0, 320, 400), (600, 400, "3:4", 150, 0, 300, 400),
            (600, 400, "2:3", 166, 0, 267, 400), (600, 400, "3:2", 0, 0, 600, 400), (600, 400, "4:3", 33, 0, 533, 400), (600, 400, "16:9", 0, 31, 600, 338), (600, 400, "9:16", 187, 0, 225, 400),
            (400, 600, "1:1", 0, 100, 400, 400), (400, 600, "2:3", 0, 0, 400, 600), (400, 600, "16:9", 0, 187, 400, 225), (1001, 667, "16:9", 0, 52, 1001, 563),
            (1, 1, "16:9", 0, 0, 1, 1), (1, 1, "9:16", 0, 0, 1, 1), (1000, 1, "9:16", 499, 0, 1, 1), (1, 1000, "16:9", 0, 499, 1, 1), (2, 1, "1:1", 0, 0, 1, 1), (3, 2, "1:1", 0, 0, 2, 2),
            (1000000, 999999, "9:16", 218750, 0, 562499, 999999),
        })
        {
            var a = CropShapes.Area(w, h, Shape(shape));
            Check(a == new Int32Rect(x, y, cw, ch), $"{shape} of {w} x {h} is {cw} x {ch} at {x},{y} (got {a})");
        }

        // Every small size: the whole of one side, and of the other the number of pixels that comes closest to the shape.
        for (int shape = 1; shape < CropShapes.All.Length; shape++)
        {
            var (name, a, b) = CropShapes.All[shape];
            string wrong = null;
            for (int w = 1; w <= 40; w++)
                for (int h = 1; h <= 40; h++)
                {
                    var got = CropShapes.Area(w, h, shape);
                    double wide = (double)h * a / b, high = (double)w * b / a; // the sides that would be exact
                    bool cutWidth = wide < w;
                    bool ok = cutWidth ? got.Height == h && got.Width >= 1 && got.Width <= w && Math.Abs(got.Width - Math.Max(1, wide)) <= 0.5
                                       : got.Width == w && got.Height >= 1 && got.Height <= h && Math.Abs(got.Height - Math.Max(1, high)) <= 0.5;
                    ok &= got.X >= 0 && got.Y >= 0 && w - got.Width - 2 * got.X is int right && (right == 0 || right == 1) && h - got.Height - 2 * got.Y is int under && (under == 0 || under == 1);
                    if (!ok) wrong = wrong ?? $"{w} x {h}: {got}";
                }
            Check(wrong == null, $"{name} is the largest area around the middle of any image: {wrong}");
        }
    }

    // The tiles get their size from what is shown of the images.
    static void CropInTheLayout()
    {
        var s = Plain(2, 10);
        s.CropShape = Shape("1:1");
        var sizes = new List<Size> { new Size(600, 400), new Size(300, 500), new Size(0, 0), new Size(50, 90) }; // shown: 400, 300, -, 50 square
        var L = GridLayout.Compute(s, sizes);
        Check(L.CellW == 400 && L.CellH == 400 && L.Width == 830 && L.Height == 830, $"tiles are as big as the largest crop ({L.CellW} x {L.CellH})");
        Check(L.ImageRect(0, 600, 400) == new Rect(10, 10, 400, 400) && L.ImageRect(1, 300, 500) == new Rect(420, 10, 400, 400), "the crops fill them");
        s.Upscale = false;
        L = GridLayout.Compute(s, sizes);
        Check(L.ImageRect(1, 300, 500) == new Rect(470, 110, 300, 300) && L.ImageRect(3, 50, 90) == new Rect(595, 770, 50, 50), "or keep their own size");
        var items = new[] { Item(600, 400), Item(300, 500), Item(0, 0), Item(50, 90) };
        var M = GridLayout.Compute(s, items);
        Check(M.CellW == 400 && M.Width == L.Width && M.Height == L.Height, "the same from the images themselves");
    }

    static readonly List<Size> Mixed = new List<Size>
    {
        new Size(800, 200), new Size(400, 100), new Size(80, 10),
        new Size(450, 600), new Size(0, 0), new Size(800, 200),
        new Size(0, 0), new Size(0, 0), new Size(0, 0),
        new Size(100, 50),
    };

    static void FittedRows()
    {
        var s = Plain(3, 20);
        s.FitRows = true;
        foreach (bool enlarge in new[] { true, false })
        {
            s.Upscale = enlarge;
            string how = enlarge ? "enlarged" : "not enlarged";
            var L = GridLayout.Compute(s, Mixed);
            double last = enlarge ? 400 : 50;
            Check(L.CellW == 800 && L.CellH == 600 && L.Rows == 4 && L.RowsDiffer, "the box the images are fitted in is as without the option");
            Check(string.Join(" ", Enumerable.Range(0, 4).Select(L.RowHeight)) == "200 600 600 " + last, $"each row is as high as its highest image, one of gaps as the highest row; {how}: " + string.Join(" ", Enumerable.Range(0, 4).Select(L.RowHeight)));
            Check(string.Join(" ", Enumerable.Range(0, 5).Select(L.RowY)) == "20 240 860 1480 " + (1500 + last), $"and starts below the one before it; {how}");
            Check(L.Width == 2480 && L.Height == 1500 + last, $"the size of the grid; {how} ({L.Width} x {L.Height})");
            Check(L.ImageRect(0, 800, 200) == new Rect(20, 20, 800, 200), "an image that is as high as its row");
            Check(L.ImageRect(1, 400, 100) == (enlarge ? new Rect(840, 20, 800, 200) : new Rect(1040, 120, 400, 100)), $"a smaller one, {how}");
            Check(L.ImageRect(2, 80, 10) == (enlarge ? new Rect(1660, 120, 800, 100) : new Rect(2020, 210, 80, 10)), $"a lower one sits on the row's bottom, {how}: {L.ImageRect(2, 80, 10)}");
            Check(L.CellRect(4) == new Rect(840, 240, 800, 600) && L.ImageRect(4, 0, 0) == L.CellRect(4), "an empty slot is as high as its row");
            Check(L.CellRect(12) == new Rect(20, 1500 + last, 800, 600), "a row below the last one is as high as one of empty slots");
            Check(L.HighestRow == 620 && L.LowestRowHeight == Math.Min(200, last), "the highest and the lowest row");
            foreach (var asked in new Func<double>[] { () => L.RowStride, () => L.CaptionH })
            {
                bool threw = false;
                try { asked(); } catch (InvalidOperationException) { threw = true; }
                Check(threw, "a number for all rows can't be asked for when they differ");
            }

            // Only the heights change: every image is as big as without the option, and at the same x.
            var today = s.Clone();
            today.FitRows = false;
            var T = GridLayout.Compute(today, Mixed);
            Check(!T.RowsDiffer && T.RowStride == 620 && T.CaptionH == 0 && T.Height == 4 * 620 + 20 && T.HighestRow == 620 && T.LowestRowHeight == 600, "without the option all rows are the same");
            for (int i = 0; i < Mixed.Count; i++)
            {
                Rect a = L.ImageRect(i, Mixed[i].Width, Mixed[i].Height), b = T.ImageRect(i, Mixed[i].Width, Mixed[i].Height);
                Check(a.X == b.X && a.Width == b.Width && (Mixed[i].Width == 0 || a.Height == b.Height) && L.CellRect(i).Height <= T.CellRect(i).Height, $"image {i} is as big as without the option, {how}");
                Check(a.Top >= L.CellRect(i).Top && a.Bottom == L.CellRect(i).Bottom, $"and in its own row, {how}");
            }
        }

        // One size: nothing to remove, so nothing changes.
        var same = Enumerable.Repeat(new Size(333, 217), 5).ToList();
        var labels = new GridSettings { Columns = 2, FitRows = true, RowLabels = new List<string> { "a", "b" } };
        var fit = GridLayout.Compute(labels, same);
        labels.FitRows = false;
        var usual = GridLayout.Compute(labels, same);
        Check(fit.Width == usual.Width && fit.Height == usual.Height && Enumerable.Range(0, 8).All(i => fit.SlotRect(i) == usual.SlotRect(i) && fit.CaptionRect(i) == usual.CaptionRect(i))
            && Enumerable.Range(0, 3).All(r => fit.RowHeaderRect(r) == usual.RowHeaderRect(r)), "images of one size: every place is the same with and without the option");

        // Labels: a row's label has the height of its row.
        var wide = new GridSettings { Columns = 3, Padding = 20, FitRows = true };
        var W = GridLayout.Compute(wide, Mixed);
        Check(W.Y0 == 20 + W.ColHeaderH && W.RowHeaderRect(0) == new Rect(20, W.Y0, W.RowHeaderW - W.LabelGap, 200) && W.RowHeaderRect(1).Y == W.RowY(1) && W.RowHeaderRect(1).Height == 600, "a row's label is beside its images");
        Check(W.RowY(1) == W.Y0 + 200 + W.CaptionHeight(0) + 20, "with the texts between the rows");
        Check(W.CaptionRect(0) == new Rect(W.X0, W.Y0 + 200 + W.CaptionGap, 800, W.CaptionHeight(0) - W.CaptionGap) && W.SlotRect(0).Bottom == W.CaptionRect(0).Bottom, "right below their images");

        // Very low images: a row is at least as high as its label, so labels aren't drawn over each other.
        var strips = new List<Size> { new Size(1920, 10), new Size(1920, 10), new Size(1920, 1080), new Size(1920, 10) };
        var low = new GridSettings { Columns = 1, Padding = 0, ShowCaptions = false, ShowColLabels = false, LabelFont = 60, FitRows = true, RowLabels = new List<string> { "a", "b", "", "" } };
        var S = GridLayout.Compute(low, strips);
        double line = S.LabelLineH;
        Check(line > 10 && S.RowHeight(0) == line && S.RowHeight(1) == line && S.RowY(1) == S.RowY(0) + line, $"rows of strips have room for their labels ({S.RowHeight(0)}, {line})");
        Check(S.RowHeight(2) == 1080 && S.RowHeight(3) == 10, "a high row and one without a label stay as high as their images");
        Check(S.ImageRect(0, 1920, 10).Bottom == S.CellRect(0).Bottom && S.ImageRect(0, 1920, 10).Height == 10, "the image is as big as before, at the bottom of its row");
        low.ShowRowLabels = false;
        Check(GridLayout.Compute(low, strips).RowHeight(0) == 10, "labels that aren't shown take no room");
        low.ShowRowLabels = true;
        low.RowLabels.Clear();
        Check(GridLayout.Compute(low, strips).Height == GridLayout.Compute(low.ForExport(strips.Count), strips).Height, "nor do the placeholders, which the export hasn't got");
        low.RowLabels.Add("a");
        Check(GridLayout.Compute(low, strips.Take(2).ToList()).RowHeight(0) == 10, "and a row is never higher than without the option");

        // No images, and none at all.
        s = Plain(2, 5);
        s.FitRows = true;
        var none = GridLayout.Compute(s, new List<Size> { new Size(0, 0), new Size(0, 0), new Size(0, 0) });
        Check(none.CellW == 400 && none.RowHeight(0) == 300 && none.RowHeight(1) == 300 && none.Height == 615, "a grid of only gaps has the usual tiles");
        Check(GridLayout.Compute(s, new List<Size>()).Height == 310, "and so has an empty one");

        // With a crop, the rows go by what is shown.
        s.CropShape = Shape("16:9");
        var both = GridLayout.Compute(s, new List<Size> { new Size(1600, 1600), new Size(160, 90), new Size(100, 900), new Size(0, 0) }); // shown: 1600 x 900, 160 x 90, 100 x 56
        Check(both.CellH == 900 && both.RowHeight(0) == 900 && both.RowHeight(1) == 896, $"both options together ({both.RowHeight(0)}, {both.RowHeight(1)})");
    }

    // Texts of several lines: each row has the room that its own longest text needs.
    static void FittedTexts()
    {
        string longText = string.Join(" ", Enumerable.Repeat("a long text that wraps", 12));
        var texts = new[] { "short", "one", longText, "x", "", null };
        var sizes = Enumerable.Repeat(new Size(300, 200), 6).ToList();
        var s = new GridSettings { Columns = 2, Padding = 10, CaptionLines = 3, FitRows = true, ShowColLabels = false, ShowRowLabels = false };
        var L = GridLayout.Compute(s, sizes, i => texts[i]);
        double line = L.CaptionGap + Math.Ceiling(TextMetrics.LineHeight(s.CaptionFont, false));
        double three = L.CaptionGap + Math.Ceiling(TextMetrics.CaptionHeight(longText, s.CaptionFont, 300, 3));
        Check(three > line * 2 && L.CaptionHeight(0) == line && L.CaptionHeight(1) == three && L.CaptionHeight(2) == line, $"only the row with the long text has room for it ({L.CaptionHeight(0)}, {L.CaptionHeight(1)}, {L.CaptionHeight(2)})");
        Check(L.RowY(2) - L.RowY(1) == 200 + three + 10 && L.RowY(1) - L.RowY(0) == 200 + line + 10 && L.Height == 10 + 3 * 210 + 2 * line + three, "and the rows are that far apart");
        Check(L.CaptionRect(2) == new Rect(10, L.RowY(1) + 200 + L.CaptionGap, 300, three - L.CaptionGap), "the text is below its image");
        Check(L.SlotRect(2).Height == 200 + three && L.CaptionHeight(3) == line, "an outline goes around both; a row below the last has one line");
        Check(L.HighestRow == 200 + three + 10, "the highest row counts its text");

        int asked = 0;
        s.CaptionLines = 1;
        L = GridLayout.Compute(s, sizes, i => { asked++; return texts[i]; });
        Check(asked == 0 && Enumerable.Range(0, 3).All(r => L.CaptionHeight(r) == line), "one line needs no measuring");
        s.ShowCaptions = false;
        L = GridLayout.Compute(s, sizes, i => texts[i]);
        Check(L.CaptionHeight(1) == 0 && L.RowY(1) == L.RowY(0) + 210, "texts that are off take no room");
    }

    // Which tile is at a point, against a plain search through all rows, on and around every edge.
    static void PointsInRows()
    {
        var random = new Random(3);
        var many = Enumerable.Range(0, 101).Select(i => i % 7 == 3 ? new Size(0, 0) : new Size(20 + random.Next(300), 20 + random.Next(300))).ToList();
        foreach (var sizes in new[] { Mixed, many, many.Take(1).ToList() })
            foreach (bool fit in new[] { true, false })
                foreach (int padding in new[] { 0, 1, 20 })
                    foreach (int lines in new[] { 0, 1, 3 }) // 0: no texts
                    {
                        var s = new GridSettings { Columns = 3, Padding = padding, FitRows = fit, ShowCaptions = lines > 0, CaptionLines = Math.Max(1, lines), ShowColLabels = lines > 0, ShowRowLabels = lines > 0 };
                        var L = GridLayout.Compute(s, sizes, i => i % 5 == 0 ? "a text that is much too long for its line and wraps" : "x");
                        string wrong = null;
                        var ys = new List<double> { -50, 0 };
                        for (int r = 0; r <= L.Rows + 2; r++)
                            foreach (double edge in new[] { L.RowY(r), L.RowY(r) + L.RowHeight(r), L.RowY(r) + L.RowHeight(r) + L.CaptionHeight(r), L.RowY(r) - padding / 2.0 })
                                ys.AddRange(new[] { edge - 1, edge - 0.25, edge, edge + 0.25, edge + 1 });
                        var xs = Enumerable.Range(0, 4).SelectMany(c => new[] { L.ColX(c) - 0.25, L.ColX(c), L.ColX(c) + L.CellW, L.ColX(c) + L.CellW + 0.25, L.ColX(c) - padding / 2.0 }).ToList();
                        foreach (double y in ys)
                            foreach (double x in xs)
                            {
                                var p = new Point(x, y);
                                int hit = SlowHit(L, p), text = hit >= 0 && L.CaptionHeight(hit / 3) > 0 && y > L.RowY(hit / 3) + L.RowHeight(hit / 3) ? hit : -1;
                                if (L.HitTest(p) != hit) wrong = wrong ?? $"tile {L.HitTest(p)} instead of {hit} at {p}";
                                if (L.CaptionAt(p) != text) wrong = wrong ?? $"text {L.CaptionAt(p)} instead of {text} at {p}";
                                foreach (int max in new[] { sizes.Count - 1, sizes.Count })
                                    if (L.DropIndex(p, max) != SlowDrop(L, p, max)) wrong = wrong ?? $"drop at {L.DropIndex(p, max)} instead of {SlowDrop(L, p, max)} at {p}";
                            }
                        Check(wrong == null, $"points around every edge; {sizes.Count} slots, fit {fit}, padding {padding}, lines {lines}: {wrong}");
                    }
    }

    internal static int SlowHit(GridLayout L, Point p)
    {
        if (p.X < L.X0 || p.Y < L.Y0) return -1;
        int hit = -1;
        // The last one that has the point: two that touch share their edge.
        for (int i = 0; i < L.Count; i++)
        {
            double x = L.ColX(i % L.Cols), y = L.RowY(i / L.Cols);
            if (p.X >= x && p.X <= x + L.CellW && p.Y >= y && p.Y <= y + L.RowHeight(i / L.Cols) + L.CaptionHeight(i / L.Cols)) hit = i;
        }
        // On an edge shared with a slot that isn't there, it is that one's.
        if (hit >= 0 && L.P == 0 && (p.Y == L.RowY(hit / L.Cols + 1) || p.X == L.ColX(hit % L.Cols + 1))) return -1;
        return hit;
    }

    internal static int SlowDrop(GridLayout L, Point p, int max)
    {
        int c = 0, r = 0;
        while (c < L.Cols - 1 && p.X >= L.ColX(c + 1) - L.P / 2) c++;
        while (r < L.Rows + 10 && p.Y >= L.RowY(r + 1) - L.P / 2) r++;
        return Math.Max(0, Math.Min(max, r * L.Cols + c));
    }

    // What a tile shows of its image, and the same area in smaller copies of it.
    static void PartsOfImages()
    {
        var s = Plain(1, 10);
        s.CropShape = Shape("1:1");
        var L = GridLayout.Compute(s, new List<Size> { new Size(600, 400) });
        var parts = L.Parts(0, 600, 400);
        Check(parts.Length == 1 && parts[0].Area == new Int32Rect(100, 0, 400, 400) && parts[0].At == L.ImageRect(0, 600, 400) && !parts[0].IsWhole, "a tile has one part: the crop, where the image goes");
        Check(L.Parts(0, 0, 0).Length == 0, "an empty slot has none");
        Check(L.Parts(0, 300, 300)[0].IsWhole && GridLayout.Compute(Plain(1, 10), new List<Size> { new Size(600, 400) }).Parts(0, 600, 400)[0].IsWhole, "an image of that shape is shown whole, and so is every one without a crop");

        string wrong = null;
        for (int shape = 1; shape < CropShapes.All.Length; shape++)
            foreach (var (w, h) in new[] { (601, 400), (400, 601), (37, 23), (1, 9), (9, 1), (5000, 20) })
            {
                var area = CropShapes.Area(w, h, shape);
                var part = new PicturePart(new Rect(0, 0, 1, 1), area, w, h);
                if (part.AreaIn(w, h) != area) wrong = wrong ?? $"{w} x {h}: {part.AreaIn(w, h)} instead of {area} at full size";
                for (int width = 1; width <= Math.Min(w, 700); width++)
                {
                    int height = Math.Max(1, h * width / w);
                    var a = part.AreaIn(width, height);
                    if (a.X < 0 || a.Y < 0 || a.Width < 1 || a.Height < 1 || a.X + a.Width > width || a.Y + a.Height > height) wrong = wrong ?? $"{w} x {h}: {a} is not in {width} x {height}";
                    // Within half a pixel of the copy, or the one pixel that there is at least.
                    double left = (double)area.X * width / w, right = (double)(area.X + area.Width) * width / w;
                    if (a.Width > 1 && (Math.Abs(a.X - left) > 0.5001 || Math.Abs(a.X + a.Width - right) > 0.5001)) wrong = wrong ?? $"{w} x {h} in {width}: {a}, {left} to {right}";
                    if (a.Width == 1 && (a.X > left + 0.5001 || a.X + 1 < right - 0.5001)) wrong = wrong ?? $"{w} x {h} in {width}: {a}, {left} to {right}";
                }
            }
        Check(wrong == null, "the same area in a copy of any size: " + wrong);
    }

    // Images are loaded whole, so a cropped one is loaded larger than its tile.
    static void LoadedWidths()
    {
        var s = Plain(1, 0);
        int Width(int w, int h, double scale)
        {
            var items = new[] { Item(w, h) };
            return Renderer.WidthToLoad(GridLayout.Compute(s, items), 0, items[0], scale);
        }
        Check(Width(4000, 1000, 0.5) == 2000 && Width(4000, 1000, 2) == 4000 && Width(4000, 1000, 0.0001) == 1, "without a crop: the width of the tile, and no more than the image has");
        s.CropShape = Shape("1:1");
        Check(Width(4000, 1000, 1) == 4000 && Width(4000, 1000, 0.5) == 2000 && Width(4000, 1000, 0.25) == 1000 && Width(4000, 1000, 3) == 4000, $"a tile of a quarter of the image's width needs four times its own ({Width(4000, 1000, 0.5)})");
        Check(Width(1000, 4000, 0.5) == 500 && Width(1000, 1000, 0.5) == 500, "cut at the top and bottom, no more than its own");
    }

    static void ExportMemory()
    {
        long usual = Renderer.BandBytes;
        try
        {
            Renderer.BandBytes = 0; // one row at a time
            // Rows that fit, drawn in bands: the highest one counts. The images are 100 x 900 and 1000 x 100.
            var items = new[] { Item(1000, 100), Item(100, 900), Item(1000, 100), Item(1000, 100) };
            var s = Plain(1, 10);
            s.Upscale = false;
            s.FitRows = true;
            double tiles = 4 * 1000 * 900 * 4.0;
            double Estimate() => Renderer.EstimateExportBytes(GridLayout.Compute(s, items), items, 1);
            Check(Renderer.CanDrawInBands(GridLayout.Compute(s, items), items, 1) && Estimate() == 1020 * 910 * 4.0 + tiles, $"the highest row and the images ({Estimate()})");
            s.CropShape = Shape("1:1");
            Check(!Renderer.CanDrawInBands(GridLayout.Compute(s, items), items, 1), "a grid with cropped images is drawn whole");

            // Cropped images: counted as they are loaded, not as the little that is shown.
            items = new[] { Item(4000, 1000), Item(4000, 1000) };
            Check(Estimate() == 1020 * 2030 * 4.0 + 2 * 4000 * 1000 * 4.0, $"cropped images count whole ({Estimate()})");
            items = new[] { Item(1000, 1000), Item(1000, 1000) };
            Check(Renderer.CanDrawInBands(GridLayout.Compute(s, items), items, 1), "images that have the shape already are not cropped, so they still go in bands");
        }
        finally { Renderer.BandBytes = usual; }
    }
}
