// Tests for 1.14.0, "Zoomed detail crops": the marked area, where details go in the grid, and the box that is drawn on an
// image. This file has the ones about numbers only; DetailTests.Pixels.cs has the pictures. Run from ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using RulZImageGrid;

static partial class DetailTests
{
    static Action<bool, string> Check;

    static void Numbers()
    {
        AreasInImages();
        ValidAreas();
        UnderEachImage();
        InPlaceOfTheImage();
        AllLayouts();
        PointsWithDetails();
        NoSuchNumbers();
        WithoutImages();
        OutlineOnTheImage();
        WidthsForDetails();
        ExportMemoryForDetails();
        DrawingTheBox();
        MovingTheBox();
        ResizingTheBox();
        BoxByKeyboard();
        AnyDragStaysInside();
    }

    static GridSettings Plain(int columns, int padding, Rect? detail, bool instead = false)
    {
        var s = FitTests.Plain(columns, padding);
        s.Detail = detail;
        s.DetailInstead = instead;
        return s;
    }

    /// <summary>Runs something that has to fail, and says whether it did in the way it should.</summary>
    static bool Fails(Action act)
    {
        try { act(); return false; }
        catch (InvalidOperationException) { return true; }
    }

    // ───────────────────────── the area ─────────────────────────

    // The marked pixels come back exactly for the image they were marked on, and as the nearest whole pixels in any other.
    static void AreasInImages()
    {
        string wrong = null;
        // Every area of small images, and many of large ones.
        for (int w = 1; w <= 9; w++)
            for (int h = 1; h <= 9; h++)
                for (int x = 0; x < w; x++)
                    for (int y = 0; y < h; y++)
                        for (int r = x + 1; r <= w; r++)
                            for (int b = y + 1; b <= h; b++)
                                Same(new Int32Rect(x, y, r - x, b - y), w, h);
        var random = new Random(1);
        for (int n = 0; n < 200000; n++)
        {
            int w = 1 + random.Next(n % 2 == 0 ? 9000 : 1000000), h = 1 + random.Next(n % 3 == 0 ? 9000 : 1000000), x = random.Next(w), y = random.Next(h);
            Same(new Int32Rect(x, y, 1 + random.Next(w - x), 1 + random.Next(h - y)), w, h);
        }
        void Same(Int32Rect area, int w, int h)
        {
            var back = DetailArea.In(DetailArea.Share(area, w, h), w, h);
            if (back != area) wrong = wrong ?? $"{area} of {w} x {h} came back as {back}";
        }
        Check(wrong == null, "the marked pixels come back: " + wrong);

        // In another size every side is within half a pixel of its place, or there is one pixel; always inside.
        for (int n = 0; n < 100000 && wrong == null; n++)
        {
            int w = 1 + random.Next(3000), h = 1 + random.Next(3000), x = random.Next(w), y = random.Next(h);
            var share = DetailArea.Share(new Int32Rect(x, y, 1 + random.Next(w - x), 1 + random.Next(h - y)), w, h);
            int w2 = 1 + random.Next(n % 2 == 0 ? 20 : 5000), h2 = 1 + random.Next(n % 3 == 0 ? 20 : 5000);
            var a = DetailArea.In(share, w2, h2);
            bool inside = a.X >= 0 && a.Y >= 0 && a.Width >= 1 && a.Height >= 1 && a.X + a.Width <= w2 && a.Y + a.Height <= h2;
            bool Near(double start, double length, int side, int first, int count) =>
                (Math.Abs(first - start * side) <= 0.5001 && Math.Abs(first + count - (start + length) * side) <= 0.5001) || (count == 1 && first <= start * side + 0.5001 && first + 1 >= (start + length) * side - 0.5001);
            if (!inside || !Near(share.X, share.Width, w2, a.X, a.Width) || !Near(share.Y, share.Height, h2, a.Y, a.Height)) wrong = $"{share} in {w2} x {h2} is {a}";
        }
        Check(wrong == null, "the same area in an image of another size: " + wrong);

        // Images of one shape line up: the same spot at twice, half and a third of the size.
        var marked = DetailArea.Share(new Int32Rect(300, 120, 240, 60), 1200, 600);
        Check(DetailArea.In(marked, 2400, 1200) == new Int32Rect(600, 240, 480, 120) && DetailArea.In(marked, 600, 300) == new Int32Rect(150, 60, 120, 30) && DetailArea.In(marked, 400, 200) == new Int32Rect(100, 40, 80, 20), "the same spot at other sizes");
        Check(DetailArea.In(marked, 1, 1) == new Int32Rect(0, 0, 1, 1) && DetailArea.In(new Rect(0.99, 0.99, 0.01, 0.01), 3, 2) == new Int32Rect(2, 1, 1, 1), "never less than a pixel, and never past the edge");
        Check(DetailArea.In(new Rect(0, 0, 1, 1), 777, 5) == new Int32Rect(0, 0, 777, 5), "all of the image is all of it in every size");
        // Two areas side by side stay side by side, whatever they are rounded to.
        for (int w = 3; w < 200; w++)
        {
            var left = DetailArea.In(DetailArea.Share(new Int32Rect(0, 0, 400, 10), 1001, 10), w, 10);
            var right = DetailArea.In(DetailArea.Share(new Int32Rect(400, 0, 601, 10), 1001, 10), w, 10);
            if (left.X + left.Width != right.X || right.X + right.Width != w) wrong = wrong ?? $"{left} and {right} in {w}";
        }
        Check(wrong == null, "areas that touch: " + wrong);
    }

    static void ValidAreas()
    {
        Check(DetailArea.IsValid(0, 0, 1, 1) && DetailArea.IsValid(0.5, 0.25, 0.5, 0.75) && DetailArea.IsValid(0.7, 0.1, 0.30000000000000004, 0.1), "areas inside an image");
        foreach (var (x, y, w, h) in new (double, double, double, double)[]
        {
            (-0.01, 0, 0.5, 0.5), (0, -0.01, 0.5, 0.5), (0, 0, 0, 1), (0, 0, 1, 0), (0, 0, -1, 1), (0.6, 0, 0.5, 1), (0, 0.6, 1, 0.5), (1.0, 0, 0.1, 0.1),
            (double.NaN, 0, 1, 1), (0, double.NaN, 1, 1), (0, 0, double.NaN, 1), (0, 0, 1, double.NaN), (0, 0, double.PositiveInfinity, 1), (double.NegativeInfinity, 0, 1, 1),
        })
            Check(!DetailArea.IsValid(x, y, w, h), $"{x}, {y}, {w}, {h} is no area of an image");
    }

    // ───────────────────────── the layout ─────────────────────────

    static readonly Rect Middle = new Rect(0.25, 0.25, 0.5, 0.5);
    static readonly Rect TopStrip = new Rect(0, 0, 1, 0.25);

    static void UnderEachImage()
    {
        // 400 x 200, 200 x 200, an empty slot, and a small one of 100 x 50, in two columns.
        var sizes = new List<Size> { new Size(400, 200), new Size(200, 200), new Size(0, 0), new Size(100, 50) };
        var s = Plain(2, 20, Middle);
        s.Upscale = false;
        var L = GridLayout.Compute(s, sizes);
        Check(L.HasDetail && L.DetailUnder && L.CellW == 400 && L.BoxH == 200, "the box that images are fitted in is the same as without a detail");
        Check(L.RowHeight(0) == 410 && L.RowY(1) == 450 && L.Height == 880 && L.Width == 860, $"a row has the images, half the padding, and the details as high as the box ({L.RowHeight(0)}, {L.RowY(1)}, {L.Height})");
        Check(L.CellRect(1) == new Rect(440, 20, 400, 410) && L.SlotRect(1) == L.CellRect(1), "a tile is both");
        var p = L.Parts(1, 200, 200);
        Check(p.Length == 2 && p[0].At == new Rect(540, 20, 200, 200) && p[0].IsWhole && p[1].At == new Rect(540, 230, 200, 200) && p[1].Area == new Int32Rect(50, 50, 100, 100), $"the image, and its detail enlarged under it ({p[1].At}, {p[1].Area})");
        p = L.Parts(3, 100, 50);
        Check(p[0].At == new Rect(590, 600, 100, 50) && p[1].At == new Rect(440, 660, 400, 200), $"a small image stays small, but its detail fills the box ({p[0].At}, {p[1].At})");
        Check(L.Parts(2, 0, 0).Length == 0 && L.CellRect(2) == new Rect(20, 450, 400, 410), "an empty slot has the same room and nothing in it");
        Check(L.ImageRect(3, 100, 50) == p[0].At && L.RowHeaderRect(1).Y == 450 && L.RowHeaderRect(1).Height == 200, "a row's label is beside the images, not the details");

        // A flat area makes flat details: only the room they need, and they stay with their image.
        s.Detail = TopStrip; // 400 x 50 and 200 x 50, which is enlarged to 400 x 100; and 100 x 13
        L = GridLayout.Compute(s, sizes);
        Check(L.RowHeight(0) == 200 + 10 + 100 && L.RowHeight(1) == 310, $"the highest detail makes the room ({L.RowHeight(0)})");
        Check(L.Parts(0, 400, 200)[1].At == new Rect(20, 230, 400, 50) && L.Parts(1, 200, 200)[1].At == new Rect(440, 230, 400, 100), "a lower one is as close to its image as the others");
        s.FitRows = true;
        L = GridLayout.Compute(s, sizes);
        Check(L.RowHeight(0) == 310 && L.RowHeight(1) == 50 + 10 + 52 && L.RowY(1) == 350 && L.Height == 350 + 112 + 20, $"each row has its own room for them ({L.RowHeight(1)})");
        Check(L.RowHeight(2) == 200 && L.HighestRowHeight == 310 && L.LowestRowHeight == 112 && L.HighestRow == 330, "the row below the last has none, and the highest and lowest count both pictures");

        // A row with only empty slots needs no room for details when each row has its own height.
        var gaps = new List<Size> { new Size(400, 200), new Size(0, 0), new Size(0, 0), new Size(0, 0), new Size(100, 50) };
        Check(GridLayout.Compute(s, gaps).RowHeight(1) == 200 && GridLayout.Compute(s, gaps).RowHeight(0) == 260, "a row of empty slots");
        s.FitRows = false;
        Check(GridLayout.Compute(s, gaps).RowHeight(1) == GridLayout.Compute(s, gaps).RowHeight(0), "but not when all are the same");

        // The detail counts from the whole image, whatever the crop leaves of it.
        s = Plain(1, 10, new Rect(0, 0, 0.1, 0.5));
        s.CropShape = CropShapes.Find("1:1");
        L = GridLayout.Compute(s, new List<Size> { new Size(600, 300) });
        p = L.Parts(0, 600, 300);
        Check(L.CellW == 300 && p[0].Area == new Int32Rect(150, 0, 300, 300) && p[1].Area == new Int32Rect(0, 0, 60, 150) && p[1].At == new Rect(100, 315, 120, 300), $"a detail outside the crop ({p[1].Area} at {p[1].At})");
    }

    static void InPlaceOfTheImage()
    {
        var sizes = new List<Size> { new Size(400, 200), new Size(200, 200), new Size(0, 0), new Size(100, 200) };
        var s = Plain(2, 20, TopStrip, true); // 400 x 50; 200 x 50 as 400 x 100; 100 x 50 as 400 x 200
        var L = GridLayout.Compute(s, sizes);
        Check(L.HasDetail && !L.DetailUnder && L.BoxH == 200 && L.RowHeight(0) == 200 && L.Height == 460, "the tiles are as high as the highest detail");
        var p = L.Parts(0, 400, 200);
        Check(p.Length == 1 && p[0].At == new Rect(20, 170, 400, 50) && p[0].Area == new Int32Rect(0, 0, 400, 50), $"the only picture is the detail, at the bottom of the tile ({p[0].At})");
        s.FitRows = true;
        L = GridLayout.Compute(s, sizes);
        Check(L.RowHeight(0) == 100 && L.RowHeight(1) == 200 && L.RowY(1) == 140 && L.Parts(0, 400, 200)[0].At == new Rect(20, 70, 400, 50), "or as high as the highest of their row");
        Check(L.RowHeight(2) == 200 && L.RowHeaderRect(0).Height == 100, "the row below the last is as high as the highest, and a label is beside the details");
        // Not one of them needs the height of its image.
        L = GridLayout.Compute(Plain(2, 20, new Rect(0, 0, 1, 0.1), true), sizes.Take(2).ToList()); // 400 x 20, and 200 x 20 as 400 x 40
        Check(L.RowHeight(0) == 40 && L.Height == 80, $"no room is left for images that aren't shown ({L.RowHeight(0)})");

        // Labels beside low details need their own height, as beside low images.
        foreach (bool fit in new[] { false, true })
        {
            var t = Plain(2, 20, new Rect(0, 0, 1, 0.1), true);
            t.FitRows = fit;
            t.ShowRowLabels = true;
            t.LabelFont = 100; // a line of about 133, between the 80 of the highest detail and the 200 of the images
            double low = GridLayout.Compute(t, sizes).RowHeight(0);
            t.RowLabels = new List<string> { "a label" };
            L = GridLayout.Compute(t, sizes);
            Check(low < L.LabelLineH && L.RowHeight(0) == L.LabelLineH, $"fit {fit}: a row is at least as high as its label ({low}, {L.RowHeight(0)}, {L.LabelLineH})");
        }
    }

    // Every combination of options, against the rules worked out here in the plainest way.
    static void AllLayouts()
    {
        var random = new Random(4);
        string wrong = null;
        int tried = 0;
        foreach (bool instead in new[] { false, true })
            foreach (bool fit in new[] { false, true })
                foreach (int shape in new[] { 0, 1, 7 })
                    foreach (bool labels in new[] { false, true })
                        foreach (int lines in new[] { 0, 1, 3 })
                            foreach (int padding in new[] { 0, 7, 40 })
                                for (int n = 0; n < 12; n++)
                                {
                                    var sizes = Enumerable.Range(0, 1 + random.Next(14)).Select(i => random.Next(4) == 0 || (n % 3 == 0 && i >= 3 && i < 6) ? new Size(0, 0)
                                        : new Size(1 + random.Next(n % 2 == 0 ? 40 : 3000), 1 + random.Next(n % 2 == 0 ? 40 : 3000))).ToList();
                                    if (sizes.All(z => z.Width == 0)) sizes[0] = new Size(50, 70);
                                    int x = random.Next(100), y = random.Next(100);
                                    var share = DetailArea.Share(new Int32Rect(x, y, 1 + random.Next(100 - x), 1 + random.Next(100 - y)), 100, 100);
                                    var s = new GridSettings
                                    {
                                        Columns = 3, Padding = padding, FitRows = fit, CropShape = shape, Upscale = n % 5 != 0, ShowCaptions = lines > 0, CaptionLines = Math.Max(1, lines),
                                        ShowColLabels = labels, ShowRowLabels = labels, RowLabels = new List<string> { "one", "", "three" }, Detail = share, DetailInstead = instead,
                                    };
                                    wrong = wrong ?? Differs(s, sizes, i => i % 4 == 1 ? "a text that is much too long for its line and wraps, and then goes on" : "x");
                                    tried++;
                                }
        Check(wrong == null && tried > 2000, $"every place in {tried} grids: {wrong}");
    }

    /// <summary>What is wrong with the layout of a grid with a detail, or null.</summary>
    static string Differs(GridSettings s, List<Size> sizes, Func<int, string> text)
    {
        var L = GridLayout.Compute(s, sizes, text);
        // The same grid without the detail: the box and the texts are the same.
        var plain = s.Clone();
        plain.Detail = null;
        var was = GridLayout.Compute(plain, sizes, text);
        if (L.CellW != was.CellW || L.BoxH != was.CellH || L.X0 != was.X0 || L.Y0 != was.Y0 || L.Width != was.Width || L.LabelLineH != was.LabelLineH) return "the box or what is around the tiles changed";

        double Clamp(double v) => Math.Max(1, Math.Round(v));
        Size Fit(double w, double h, bool enlarge)
        {
            double k = Math.Min(L.CellW / w, L.BoxH / h);
            if (!enlarge) k = Math.Min(k, 1);
            return new Size(Clamp(w * k), Clamp(h * k));
        }
        bool Is(int i) => i < sizes.Count && sizes[i].Width > 0;
        Int32Rect Crop(int i) => CropShapes.Area((int)sizes[i].Width, (int)sizes[i].Height, s.CropShape);
        Int32Rect Area(int i) => DetailArea.In(s.Detail.Value, (int)sizes[i].Width, (int)sizes[i].Height);
        Size Image(int i) => Fit(Crop(i).Width, Crop(i).Height, s.Upscale);
        Size Detail(int i) => Fit(Area(i).Width, Area(i).Height, true);

        double gap = Math.Round(s.Padding / 2.0);
        double Highest(IEnumerable<int> of, Func<int, Size> size) => of.Where(Is).Select(i => size(i).Height).DefaultIfEmpty(0).Max();
        bool Label(int r) => s.ShowRowLabels && s.RowLabel(r).Length > 0;
        var everything = Enumerable.Range(0, sizes.Count);
        double y = L.Y0, lowest = double.MaxValue, highest = 0;
        for (int r = 0; r < L.Rows; r++)
        {
            var row = everything.Where(i => i / 3 == r);
            var count = s.FitRows ? row : everything;
            double details = Highest(count, Detail), images = Highest(count, Image);
            double top; // the images, or the details in their place
            if (s.DetailInstead) top = details > 0 ? details : Highest(everything, Detail);
            else top = s.FitRows && images > 0 ? images : L.BoxH;
            if ((s.FitRows && Label(r)) || (!s.FitRows && s.DetailInstead && Enumerable.Range(0, L.Rows).Any(Label))) top = Math.Max(top, Math.Min(L.BoxH, L.LabelLineH));
            double under = !s.DetailInstead && details > 0 ? gap + details : 0, all = top + under;
            lowest = Math.Min(lowest, all);
            highest = Math.Max(highest, all);

            if (L.RowY(r) != y || L.RowHeight(r) != all) return $"row {r} is at {L.RowY(r)}, {L.RowHeight(r)} high, instead of {y}, {all}";
            if (L.CaptionHeight(r) != was.CaptionHeight(r)) return $"the room for the texts of row {r} changed";
            if (L.RowHeaderRect(r) != new Rect(L.P, y, Math.Max(1, L.RowHeaderW - L.LabelGap), top)) return $"the label of row {r} is at {L.RowHeaderRect(r)}";
            foreach (int i in row)
            {
                double x = L.X0 + i % 3 * (L.CellW + s.Padding);
                if (L.CellRect(i) != new Rect(x, y, L.CellW, all) || L.SlotRect(i) != new Rect(x, y, L.CellW, all + L.CaptionHeight(r))) return $"slot {i} is at {L.SlotRect(i)}";
                if (L.CaptionRect(i) != new Rect(x, y + all + L.CaptionGap, L.CellW, Math.Max(1, L.CaptionHeight(r) - L.CaptionGap))) return $"text {i} is at {L.CaptionRect(i)}";
                var parts = L.Parts(i, (int)sizes[i].Width, (int)sizes[i].Height);
                if (parts.Length != (!Is(i) ? 0 : s.DetailInstead ? 1 : 2)) return $"slot {i} has {parts.Length} parts";
                if (!Is(i)) continue;
                double Left(Size z) => x + Math.Round((L.CellW - z.Width) / 2);
                Size m = Image(i), d = Detail(i);
                var detail = parts[parts.Length - 1];
                var place = new Rect(Left(d), s.DetailInstead ? y + all - d.Height : y + top + gap, d.Width, d.Height);
                if (detail.At != place || detail.Area != Area(i)) return $"detail {i} is {detail.Area} at {detail.At} instead of {Area(i)} at {place}";
                if (!s.DetailInstead && (parts[0].At != new Rect(Left(m), y + top - m.Height, m.Width, m.Height) || parts[0].Area != Crop(i))) return $"image {i} is {parts[0].Area} at {parts[0].At}";
                if (parts.Any(p => p.At.Left < x || p.At.Right > x + L.CellW || p.At.Top < y || p.At.Bottom > y + all)) return $"tile {i} goes past its slot";
            }
            y += all + L.CaptionHeight(r) + s.Padding;
        }
        if (Math.Abs(L.Height - y) > 1e-6) return $"the grid is {L.Height} high instead of {y}";
        if (L.LowestRowHeight != lowest || L.HighestRowHeight != highest) return $"rows from {L.LowestRowHeight} to {L.HighestRowHeight} instead of {lowest} to {highest}";
        return null;
    }

    // Which tile, text or slot is at a point, against a plain search, on and around every edge.
    static void PointsWithDetails()
    {
        var random = new Random(3);
        var many = Enumerable.Range(0, 60).Select(i => i % 7 == 3 || (i >= 12 && i < 15) ? new Size(0, 0) : new Size(20 + random.Next(300), 20 + random.Next(300))).ToList();
        foreach (bool instead in new[] { false, true })
            foreach (bool fit in new[] { true, false })
                foreach (int padding in new[] { 0, 1, 20 })
                    foreach (int lines in new[] { 0, 3 })
                    {
                        var s = new GridSettings
                        {
                            Columns = 3, Padding = padding, FitRows = fit, ShowCaptions = lines > 0, CaptionLines = Math.Max(1, lines), ShowColLabels = lines > 0, ShowRowLabels = lines > 0,
                            Detail = new Rect(0.1, 0.2, 0.6, 0.15), DetailInstead = instead,
                        };
                        var L = GridLayout.Compute(s, many, i => i % 5 == 0 ? "a text that is much too long for its line and wraps" : "x");
                        string wrong = null;
                        var ys = new List<double> { -50, 0 };
                        for (int r = 0; r <= L.Rows + 2; r++)
                            foreach (double edge in new[] { L.RowY(r), L.RowHeaderRect(r).Bottom, L.RowY(r) + L.RowHeight(r), L.RowY(r) + L.RowHeight(r) + L.CaptionHeight(r), L.RowY(r) - padding / 2.0 })
                                ys.AddRange(new[] { edge - 0.25, edge, edge + 0.25 });
                        foreach (double y in ys)
                            foreach (double x in Enumerable.Range(0, 4).SelectMany(c => new[] { L.ColX(c) - 0.25, L.ColX(c), L.ColX(c) + L.CellW, L.ColX(c) + L.CellW + 0.25 }))
                            {
                                var p = new Point(x, y);
                                int hit = FitTests.SlowHit(L, p), text = hit >= 0 && L.CaptionHeight(hit / 3) > 0 && y > L.RowY(hit / 3) + L.RowHeight(hit / 3) ? hit : -1;
                                if (L.HitTest(p) != hit) wrong = wrong ?? $"tile {L.HitTest(p)} instead of {hit} at {p}";
                                if (L.CaptionAt(p) != text) wrong = wrong ?? $"text {L.CaptionAt(p)} instead of {text} at {p}";
                                if (L.DropIndex(p, many.Count) != FitTests.SlowDrop(L, p, many.Count)) wrong = wrong ?? $"drop at {L.DropIndex(p, many.Count)} instead of {FitTests.SlowDrop(L, p, many.Count)} at {p}";
                            }
                        for (int i = 0; i < many.Count; i++)
                            foreach (var part in L.Parts(i, (int)many[i].Width, (int)many[i].Height))
                                if (L.HitTest(new Point(part.At.X + part.At.Width / 2, part.At.Y + part.At.Height / 2)) != i) wrong = wrong ?? $"the middle of a part of {i} isn't on its tile";
                        Check(wrong == null, $"points around every edge; instead {instead}, fit {fit}, padding {padding}, lines {lines}: {wrong}");
                    }
    }

    // Numbers that mean something else with a detail fail when they are asked for, so a wrong use shows.
    static void NoSuchNumbers()
    {
        var sizes = new List<Size> { new Size(300, 200), new Size(200, 300) };
        var none = GridLayout.Compute(Plain(1, 10, null), sizes);
        Check(!none.HasDetail && !none.DetailUnder && none.CellH == 300 && none.BoxH == 300 && none.Parts(0, 300, 200).Length == 1 && none.Outline(0, 300, 200) == null, "without a detail a tile is as high as the box, and has one part");
        var under = GridLayout.Compute(Plain(1, 10, Middle), sizes);
        var instead = GridLayout.Compute(Plain(1, 10, Middle, true), sizes);
        Check(Fails(() => under.CellH.ToString()) && Fails(() => instead.CellH.ToString()), "with one it isn't");
        Check(under.ImageRect(0, 300, 200) == under.Parts(0, 300, 200)[0].At && Fails(() => instead.ImageRect(0, 300, 200)) && instead.ImageRect(0, 0, 0) == instead.CellRect(0), "an image that isn't shown has no place");
        Check(under.RowStride == under.RowHeight(0) + 10 && under.CaptionH == 0, "rows that are all the same still have one distance");
    }

    static void WithoutImages()
    {
        foreach (var sizes in new[] { new List<Size>(), new List<Size> { new Size(0, 0), new Size(0, 0) } })
            foreach (bool fit in new[] { false, true })
                foreach (bool instead in new[] { false, true })
                {
                    var s = Plain(2, 10, Middle, instead);
                    s.FitRows = fit;
                    var L = GridLayout.Compute(s, sizes);
                    Check(!L.HasDetail && L.CellW == 400 && L.RowHeight(0) == 300 && L.Height == 320 && L.Outline(0, 0, 0) == null, $"without images there is nothing to show a detail of (fit {fit}, instead {instead})");
                }
    }

    // ───────────────────────── the outline ─────────────────────────

    static void OutlineOnTheImage()
    {
        (Rect Outer, Rect Inner)? Of(Int32Rect area, int shape = 0, bool outline = true, bool instead = false)
        {
            var s = Plain(1, 10, DetailArea.Share(area, 600, 300), instead);
            s.CropShape = shape;
            s.DetailOutline = outline;
            return GridLayout.Compute(s, new List<Size> { new Size(600, 300) }).Outline(0, 600, 300);
        }
        bool Like((Rect Outer, Rect Inner)? got, Rect outer, Rect inner)
        {
            bool Near(Rect a, Rect b) => Math.Abs(a.Left - b.Left) < 1e-9 && Math.Abs(a.Top - b.Top) < 1e-9 && Math.Abs(a.Right - b.Right) < 1e-9 && Math.Abs(a.Bottom - b.Bottom) < 1e-9;
            return got != null && Near(got.Value.Outer, outer) && Near(got.Value.Inner, inner);
        }
        Rect Box(double left, double top, double right, double bottom) => new Rect(10 + left, 10 + top, right - left, bottom - top); // the image starts at 10, 10

        // Tiles 600 wide: the line is 4 thick, and all of it is around the area.
        var o = Of(new Int32Rect(100, 50, 200, 100));
        Check(Like(o, Box(96, 46, 304, 154), Box(100, 50, 300, 150)), $"around the area: {o}");
        o = Of(new Int32Rect(300, 100, 1, 1));
        Check(Like(o, Box(296, 96, 305, 105), Box(300, 100, 301, 101)), $"a single pixel can still be seen: {o}");
        o = Of(new Int32Rect(0, 0, 600, 300));
        Check(Like(o, Box(0, 0, 600, 300), Box(4, 4, 596, 296)), $"along the image's own edges it is inside: {o}");
        o = Of(new Int32Rect(2, 100, 50, 200));
        Check(Like(o, Box(0, 96, 56, 300), Box(4, 100, 52, 296)), $"or partly inside, where there is less room than it needs: {o}");
        o = Of(new Int32Rect(0, 0, 4, 2));
        Check(Like(o, Box(0, 0, 8, 6), Box(1, 0.5, 4, 2)), $"but it takes no more than a quarter of a small area: {o}");
        Check(Of(new Int32Rect(100, 50, 200, 100), outline: false) == null && Of(new Int32Rect(100, 50, 200, 100), instead: true) == null, "none when it is off, or when the image isn't shown");

        // A square crop shows 150 to 450. What is outside it has no line.
        int square = CropShapes.Find("1:1"); // tiles 300 wide: 2 thick
        o = Of(new Int32Rect(200, 50, 100, 100), square);
        Check(Like(o, Box(48, 48, 152, 152), Box(50, 50, 150, 150)), $"on a cropped image: {o}");
        o = Of(new Int32Rect(100, 50, 200, 100), square);
        Check(Like(o, Box(0, 48, 152, 152), Box(0, 50, 150, 150)), $"open at the side where the area goes on: {o}");
        o = Of(new Int32Rect(0, 100, 600, 100), square);
        Check(Like(o, Box(0, 98, 300, 202), Box(0, 100, 300, 200)), $"or at both: {o}");
        foreach (int x in new[] { 0, 50, 450, 500 })
            Check(Of(new Int32Rect(x, 0, 100, 300), square) == null, $"none for an area that is cut off ({x})");
        Check(Of(new Int32Rect(449, 0, 100, 300), square) != null && Of(new Int32Rect(51, 0, 100, 300), square) != null, "but one for a single line of it");

        // In step with the tiles, and never more than fits a much smaller image.
        double Thick(int w, int h, int most)
        {
            var s = Plain(2, 0, Middle);
            s.Upscale = false;
            var got = GridLayout.Compute(s, new List<Size> { new Size(w, h), new Size(most, 10) }).Outline(0, w, h).Value;
            return got.Inner.Left - got.Outer.Left;
        }
        Check(Thick(6000, 3000, 6000) == 40 && Thick(1500, 1500, 1500) == 10 && Thick(100, 100, 100) == 1, "as thick as suits the tiles");
        Check(Thick(200, 100, 6000) == 5, $"thinner on an image that is much smaller ({Thick(200, 100, 6000)})");

        // Whatever the grid, the line is on the image's shown part and around the shown part of the area.
        var random = new Random(8);
        string wrong = null;
        for (int n = 0; n < 20000; n++)
        {
            int w = 1 + random.Next(n % 3 == 0 ? 20 : 2000), h = 1 + random.Next(n % 3 == 0 ? 20 : 2000), x = random.Next(w), y = random.Next(h);
            var area = new Int32Rect(x, y, 1 + random.Next(w - x), 1 + random.Next(h - y));
            var s = Plain(2, 5, DetailArea.Share(area, w, h));
            s.CropShape = random.Next(CropShapes.All.Length);
            s.Upscale = n % 2 == 0;
            var L = GridLayout.Compute(s, new List<Size> { new Size(w, h), new Size(1 + random.Next(2000), 1 + random.Next(2000)) });
            var image = L.Parts(0, w, h)[0];
            var crop = image.Area;
            var got = L.Outline(0, w, h);
            bool shown = area.X < crop.X + crop.Width && area.X + area.Width > crop.X && area.Y < crop.Y + crop.Height && area.Y + area.Height > crop.Y;
            if (shown != (got != null)) wrong = wrong ?? $"{area} of {w} x {h}, showing {crop}: {got}";
            if (got == null) continue;
            var (outer, inner) = got.Value;
            const double tiny = 1e-6;
            bool Holds(Rect a, Rect b) => b.Left >= a.Left - tiny && b.Top >= a.Top - tiny && b.Right <= a.Right + tiny && b.Bottom <= a.Bottom + tiny;
            double k = image.At.Width / crop.Width, v = image.At.Height / crop.Height;
            var on = new Rect(new Point(image.At.X + Math.Max(0, area.X - crop.X) * k, image.At.Y + Math.Max(0, area.Y - crop.Y) * v),
                new Point(image.At.X + Math.Min(crop.Width, area.X + area.Width - crop.X) * k, image.At.Y + Math.Min(crop.Height, area.Y + area.Height - crop.Y) * v));
            if (!Holds(image.At, outer) || !Holds(outer, on) || !Holds(on, inner) || inner.Width < on.Width / 2 - tiny || inner.Height < on.Height / 2 - tiny)
                wrong = wrong ?? $"{area} of {w} x {h}, showing {crop} at {image.At}: {outer} and {inner} around {on}";
        }
        Check(wrong == null, "an outline on any image: " + wrong);
    }

    // ───────────────────────── loading ─────────────────────────

    static void WidthsForDetails()
    {
        int Width(int w, int h, double scale, Rect share, bool instead, int shape = 0)
        {
            var s = Plain(1, 0, share, instead);
            s.CropShape = shape;
            var items = new[] { FitTests.Item(w, h) };
            return Renderer.WidthToLoad(GridLayout.Compute(s, items), 0, items[0], scale);
        }
        foreach (bool instead in new[] { false, true })
        {
            Check(Width(4000, 1000, 0.1, Middle, instead) == 800 && Width(4000, 1000, 1, Middle, instead) == 4000 && Width(4000, 1000, 5, Middle, instead) == 4000, $"half of the image as wide as the tile needs twice the tile, and no more than there is (instead {instead})");
            Check(Width(4000, 1000, 0.01, new Rect(0, 0, 0.01, 0.01), instead) == 4000, "a small area needs all the pixels there are");
        }
        // A high area fills only a part of the tile's width: the image itself is what needs the most then.
        Check(Width(4000, 1000, 0.1, new Rect(0, 0, 0.5, 1), true) == 400 && Width(4000, 1000, 0.1, new Rect(0, 0, 1, 1), false) == 400, "no more than its own");
        Check(Width(4000, 1000, 0.1, new Rect(0, 0, 1, 1), true, 1) == 100 && Width(4000, 1000, 0.1, new Rect(0, 0, 1, 1), false, 1) == 400, "the part that needs the most decides, with a crop too");
    }

    static void ExportMemoryForDetails()
    {
        long usual = Renderer.BandBytes;
        try
        {
            Renderer.BandBytes = 0;
            var items = new[] { FitTests.Item(4000, 1000), FitTests.Item(4000, 1000) };
            foreach (bool instead in new[] { false, true })
            {
                var s = Plain(1, 10, Middle, instead);
                var L = GridLayout.Compute(s, items);
                double lines = instead ? 2 * 1010 + 10 : 2 * 2015 + 10;
                Check(L.Height == lines && !Renderer.CanDrawInBands(L, items, 1), $"a grid with details is drawn whole (instead {instead}, {L.Height})");
                Check(Renderer.EstimateExportBytes(L, items, 1) == 4020 * lines * 4.0 + 2 * 4000 * 1000 * 4.0, $"its images count once, as they are loaded ({Renderer.EstimateExportBytes(L, items, 1)})");
                Check(Math.Abs(Renderer.EstimateExportBytes(L, items, 0.1) - (402 * lines * 0.1 * 4 + 2 * 800 * 200 * 4)) < 1, $"at a smaller scale at the size they are loaded in then ({Renderer.EstimateExportBytes(L, items, 0.1)})");
                s.Detail = new Rect(0, 0, 1, 1); // also when all of each image is the detail
                Check(!Renderer.CanDrawInBands(GridLayout.Compute(s, items), items, 1), "however it would be drawn");
            }
        }
        finally { Renderer.BandBytes = usual; }
    }

    // ───────────────────────── the box ─────────────────────────

    static DetailBox Drawn(int w, int h, double x0, double y0, double x1, double y1, double least = 2)
    {
        var box = new DetailBox(w, h);
        box.Press(new Point(x0, y0), 5, least);
        box.DragTo(new Point((x0 + x1) / 2, y1));
        box.DragTo(new Point(x1, y1));
        box.Release();
        return box;
    }

    static void DrawingTheBox()
    {
        foreach (var (x0, y0, x1, y1) in new[] { (10.5, 20.5, 39.5, 69.5), (39.5, 69.5, 10.5, 20.5), (10.5, 69.5, 39.5, 20.5), (39.5, 20.5, 10.5, 69.5) })
            Check(Drawn(200, 100, x0, y0, x1, y1).Area == new Int32Rect(10, 20, 30, 50), $"a box from {x0}, {y0} to {x1}, {y1} has every pixel it touches ({Drawn(200, 100, x0, y0, x1, y1).Area})");
        Check(Drawn(200, 100, -50, -50, 500, 500).Area == new Int32Rect(0, 0, 200, 100), "it stops at the edges of the image");
        Check(Drawn(200, 100, 150.5, 90.5, 900, 900).Area == new Int32Rect(150, 90, 50, 10), "wherever the mouse goes");
        Check(Drawn(200, 100, 50, 50, 50, 50).Area == null && Drawn(200, 100, 50, 50, 51.5, 80).Area == null && Drawn(200, 100, 50, 50, 80, 51.5).Area == null, "a click, or hardly more, is no box");
        Check(Drawn(200, 100, 50, 50, 52, 52).Area == new Int32Rect(50, 50, 2, 2), "a little more is one");
        Check(Drawn(1, 1, 0.1, 0.1, 0.9, 0.9, 0.5).Area == new Int32Rect(0, 0, 1, 1), "an image of one pixel has one box");

        var box = Drawn(200, 100, 10, 10, 60, 60);
        box.DragTo(new Point(150, 90));
        Check(box.Area == new Int32Rect(10, 10, 50, 50), "a mouse that isn't down does nothing");
        box.Press(new Point(150, 80), 5, 2);
        Check(box.Area == null, "a press beside the box starts another one");
        box.DragTo(new Point(190, 95));
        box.Release();
        Check(box.Area == new Int32Rect(150, 80, 40, 15), "which takes its place");
    }

    static void MovingTheBox()
    {
        DetailBox Moved(params (double x, double y)[] to)
        {
            var box = new DetailBox(200, 100, new Int32Rect(50, 30, 40, 20));
            box.Press(new Point(70, 40), 5, 2);
            foreach (var (x, y) in to) box.DragTo(new Point(x, y));
            box.Release();
            return box;
        }
        Check(Moved().Area == new Int32Rect(50, 30, 40, 20) && Moved((70.4, 39.6)).Area == new Int32Rect(50, 30, 40, 20), "a click inside leaves it as it is");
        Check(Moved((80, 45)).Area == new Int32Rect(60, 35, 40, 20), "a drag inside moves it");
        Check(Moved((-500, -500)).Area == new Int32Rect(0, 0, 40, 20) && Moved((500, 500)).Area == new Int32Rect(160, 80, 40, 20), "up to the edges, with its size");
        Check(Moved((500, 500), (70, 40)).Area == new Int32Rect(50, 30, 40, 20), "and back again to where it was");
        Check(Moved(Enumerable.Range(1, 40).Select(i => (70 + i * 0.25, 40.0)).ToArray()).Area == new Int32Rect(60, 30, 40, 20), "in many small steps as far as in one");
    }

    static void ResizingTheBox()
    {
        var start = new Int32Rect(50, 30, 40, 20); // to 90, 50
        foreach (var (grip, x, y, smaller, larger) in new[]
        {
            (BoxGrip.Left, 50.0, 40.0, new Int32Rect(57, 30, 33, 20), new Int32Rect(43, 30, 47, 20)),
            (BoxGrip.Right, 90, 40, new Int32Rect(50, 30, 33, 20), new Int32Rect(50, 30, 47, 20)),
            (BoxGrip.Top, 70, 30, new Int32Rect(50, 33, 40, 17), new Int32Rect(50, 27, 40, 23)),
            (BoxGrip.Bottom, 70, 50, new Int32Rect(50, 30, 40, 17), new Int32Rect(50, 30, 40, 23)),
            (BoxGrip.Left | BoxGrip.Top, 50, 30, new Int32Rect(57, 33, 33, 17), new Int32Rect(43, 27, 47, 23)),
            (BoxGrip.Right | BoxGrip.Top, 90, 30, new Int32Rect(50, 33, 33, 17), new Int32Rect(50, 27, 47, 23)),
            (BoxGrip.Left | BoxGrip.Bottom, 50, 50, new Int32Rect(57, 30, 33, 17), new Int32Rect(43, 30, 47, 23)),
            (BoxGrip.Right | BoxGrip.Bottom, 90, 50, new Int32Rect(50, 30, 33, 17), new Int32Rect(50, 30, 47, 23)),
        })
        {
            // Towards the middle of the box, and away from it.
            double inX = x < 70 ? 7 : x > 70 ? -7 : 0, inY = y < 40 ? 3 : y > 40 ? -3 : 0;
            DetailBox By(double dx, double dy, double offX = 0, double offY = 0)
            {
                var b = new DetailBox(200, 100, start);
                Check(b.GripAt(new Point(x + offX, y + offY), 5) == grip, $"{grip} is at {x + offX}, {y + offY}: {b.GripAt(new Point(x + offX, y + offY), 5)}");
                b.Press(new Point(x + offX, y + offY), 5, 2);
                b.DragTo(new Point(x + offX + dx, y + offY + dy));
                b.Release();
                return b;
            }
            Check(By(inX, inY).Area == smaller && By(-inX, -inY).Area == larger, $"{grip} makes it smaller and larger ({By(inX, inY).Area}, {By(-inX, -inY).Area})");
            Check(By(inX, inY, 3, -3).Area == smaller && By(inX, inY, -3, 3).Area == smaller, $"{grip}: taken hold of a little beside the edge it moves as far");
            Check(By(0, 0).Area == start, $"{grip}: a click on it changes nothing");
            // As far as it goes: one pixel is left, or the image ends.
            var least = By(inX * 100, inY * 100).Area.Value;
            var most = By(-inX * 100, -inY * 100).Area.Value;
            Check(least.Width == (inX == 0 ? 40 : 1) && least.Height == (inY == 0 ? 20 : 1), $"{grip} leaves at least a pixel ({least})");
            Check(least.X >= 50 && least.Y >= 30 && least.X + least.Width <= 90 && least.Y + least.Height <= 50, $"{grip}: on the side that wasn't held ({least})");
            Check(most.X == (inX > 0 ? 0 : 50) && most.Y == (inY > 0 ? 0 : 30) && most.X + most.Width == (inX < 0 ? 200 : 90) && most.Y + most.Height == (inY < 0 ? 100 : 50), $"{grip} stops at the image's edge ({most})");
        }

        var box = new DetailBox(200, 100, start);
        Check(box.GripAt(new Point(70, 40), 5) == BoxGrip.Move && box.GripAt(new Point(44, 40), 5) == BoxGrip.New && box.GripAt(new Point(70, 56), 5) == BoxGrip.New && box.GripAt(new Point(97, 57), 5) == BoxGrip.New, "the inside moves it, and beside it is nothing");
        Check(new DetailBox(200, 100, new Int32Rect(50, 50, 2, 2)).GripAt(new Point(51, 51), 20) == BoxGrip.Move, "the smallest box can be moved as well");
        Check(new DetailBox(200, 100).GripAt(new Point(5, 5), 5) == BoxGrip.New, "without a box there is nothing to take hold of");
    }

    static void BoxByKeyboard()
    {
        var box = new DetailBox(200, 100, new Int32Rect(50, 30, 40, 20));
        box.Move(1, 0); box.Move(0, -1); box.Move(10, 10);
        Check(box.Area == new Int32Rect(61, 39, 40, 20), $"moved by pixels ({box.Area})");
        box.Resize(1, 0); box.Resize(0, -1); box.Resize(-10, 10);
        Check(box.Area == new Int32Rect(61, 39, 31, 29), $"resized at the right and bottom ({box.Area})");
        box.Resize(1000, 1000);
        Check(box.Area == new Int32Rect(61, 39, 139, 61), "up to the image's edges");
        box.Move(5, 5);
        Check(box.Area == new Int32Rect(61, 39, 139, 61), "where it can't be moved any further");
        box.Resize(-1000, -1000);
        Check(box.Area == new Int32Rect(61, 39, 1, 1), "down to a pixel");
        box.Move(-1000, 1000);
        Check(box.Area == new Int32Rect(0, 99, 1, 1), "to every corner");

        foreach (bool resize in new[] { false, true })
        {
            box = new DetailBox(200, 100);
            if (resize) box.Resize(1, 0); else box.Move(1, 0);
            Check(box.Area == new Int32Rect(75, 37, 50, 25), $"without a box, a key puts one in the middle ({box.Area})");
            box = new DetailBox(1, 3);
            box.Move(0, 1);
            Check(box.Area == new Int32Rect(0, 1, 1, 1), $"in the smallest images too ({box.Area})");
        }
    }

    // Whatever is done, there is no box or it is inside the image with at least a pixel.
    static void AnyDragStaysInside()
    {
        var random = new Random(6);
        string wrong = null;
        for (int n = 0; n < 3000; n++)
        {
            int w = 1 + random.Next(n % 2 == 0 ? 5 : 500), h = 1 + random.Next(n % 3 == 0 ? 5 : 500);
            var box = new DetailBox(w, h);
            Point Any() => new Point((random.NextDouble() * 2 - 0.5) * w, (random.NextDouble() * 2 - 0.5) * h);
            for (int k = 0; k < 20; k++)
            {
                switch (random.Next(5))
                {
                    case 0: box.Move(random.Next(-w, w + 1), random.Next(-h, h + 1)); break;
                    case 1: box.Resize(random.Next(-w, w + 1), random.Next(-h, h + 1)); break;
                    default:
                        box.Press(Any(), random.NextDouble() * 10, random.NextDouble() * 2);
                        for (int m = random.Next(4); m > 0; m--) box.DragTo(Any());
                        box.Release();
                        break;
                }
                if (box.Area is Int32Rect a && (a.X < 0 || a.Y < 0 || a.Width < 1 || a.Height < 1 || a.X + a.Width > w || a.Y + a.Height > h)) wrong = wrong ?? $"{a} in {w} x {h}";
            }
        }
        Check(wrong == null, "a box is always inside its image: " + wrong);
    }
}
