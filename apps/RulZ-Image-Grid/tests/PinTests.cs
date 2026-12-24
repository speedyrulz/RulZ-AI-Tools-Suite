// Pins what a grid looks like: positions and sizes for fixed inputs, and the exact pixels of grids without text.
// Written against 1.6.5, before the grid became a list of cells. Every new option starts at what the app did then, so
// the expected values here never change; a release that needs to change one breaks the grids people already have.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static class PinTests
{
    static Action<bool, string> Check;

    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        PlainLayout();
        TextLayout();
        PointsToTiles();
        string folder = Path.Combine(dir, "pins");
        Directory.CreateDirectory(folder);
        Pixels(folder);
        Directory.Delete(folder, true);
    }

    static GridSettings Plain(int columns, int padding) =>
        new GridSettings { Columns = columns, Padding = padding, ShowCaptions = false, ShowColLabels = false, ShowRowLabels = false };

    static void Same(Rect got, double x, double y, double w, double h, string what) =>
        Check(got == new Rect(x, y, w, h), $"pinned: {what} is at {x},{y} and {w} x {h} (got {got})");

    // No text: every number is fixed.
    static void PlainLayout()
    {
        var sizes = new List<Size> { new Size(400, 300), new Size(400, 300), new Size(100, 100), new Size(400, 300), new Size(200, 500) };
        var s = Plain(3, 20);
        var L = GridLayout.Compute(s, sizes);
        Check(L.Cols == 3 && L.Rows == 2 && L.Count == 5 && L.CellW == 400 && L.CellH == 500, "pinned: a tile is as wide as the widest image and as high as the highest");
        Check(L.X0 == 20 && L.Y0 == 20 && L.Width == 1280 && L.Height == 1060 && L.RowStride == 520, $"pinned: the size of a grid without text ({L.Width} x {L.Height})");
        Check(L.CaptionH == 0 && L.CaptionGap == 0 && L.ColHeaderH == 0 && L.RowHeaderW == 0, "pinned: text that is off takes no room");
        Same(L.CellRect(0), 20, 20, 400, 500, "the first tile");
        Same(L.CellRect(4), 440, 540, 400, 500, "the fifth tile");
        Same(L.ImageRect(0, 400, 300), 20, 220, 400, 300, "an image as wide as its tile");
        Same(L.ImageRect(2, 100, 100), 860, 120, 400, 400, "an enlarged image");
        Same(L.ImageRect(4, 200, 500), 540, 540, 200, 500, "an image as high as its tile");
        s.Upscale = false;
        L = GridLayout.Compute(s, sizes);
        Same(L.ImageRect(2, 100, 100), 1010, 420, 100, 100, "a small image that isn't enlarged");

        L = GridLayout.Compute(Plain(2, 7), new List<Size> { new Size(333, 217), new Size(100, 77), new Size(50, 217) });
        Check(L.Width == 687 && L.Height == 455, $"pinned: the size of a grid with odd numbers ({L.Width} x {L.Height})");
        Same(L.ImageRect(1, 100, 77), 373, 7, 282, 217, "an image enlarged to a size with a fraction");
        Same(L.ImageRect(2, 50, 217), 149, 231, 50, 217, "an image centred on half a pixel");

        L = GridLayout.Compute(Plain(4, 0), new List<Size> { new Size(10, 10) });
        Check(L.Width == 40 && L.Height == 10 && L.Rows == 1, "pinned: columns without images keep their room");
        L = GridLayout.Compute(Plain(3, 20), new List<Size>());
        Check(L.Width == 1280 && L.Height == 340 && L.Rows == 1, "pinned: an empty grid");
    }

    // Text sizes depend on the fonts installed, so these are pinned as sums over the measured heights and widths.
    static void TextLayout()
    {
        var sizes = Enumerable.Repeat(new Size(400, 300), 5).ToList();
        foreach (int size in new[] { 12, 24, 77 })
        {
            var s = new GridSettings
            {
                Columns = 2, Padding = 10, CaptionFont = size, LabelFont = size + 6,
                ColLabels = new List<string> { "Left" }, RowLabels = new List<string> { "a", "a much longer label" },
            };
            double gap = size == 12 ? 4 : size == 24 ? 7 : 23, labelGap = size == 12 ? 10 : size == 24 ? 12 : 33;
            double caption = gap + Math.Ceiling(TextMetrics.LineHeight(size, false));
            double line = Math.Ceiling(TextMetrics.LineHeight(size + 6, true));
            double rowW = Math.Ceiling(TextMetrics.Width("a much longer label", size + 6, true)) + labelGap;
            var L = GridLayout.Compute(s, sizes);
            string at = " at text size " + size;
            Check(L.CaptionGap == gap && L.CaptionH == caption, $"pinned: the room for file names{at} ({L.CaptionGap}, {L.CaptionH})");
            Check(L.LabelGap == labelGap && L.LabelLineH == line && L.ColHeaderH == line + labelGap && L.RowHeaderW == rowW, "pinned: the room for labels" + at);
            Check(L.X0 == 10 + rowW && L.Y0 == 10 + line + labelGap, "pinned: where the tiles start" + at);
            Check(L.Width == 10 + rowW + 2 * 400 + 2 * 10 && L.Height == 10 + line + labelGap + 3 * (300 + caption) + 3 * 10, "pinned: the size of a grid with text" + at);
            Same(L.CaptionRect(3), L.X0 + 410, L.Y0 + 310 + caption + 300 + gap, 400, caption - gap, "a file name" + at);
            Same(L.ColHeaderRect(1), L.X0 + 410, 10, 400, line, "a column label" + at);
            Same(L.RowHeaderRect(1), 10, L.Y0 + 310 + caption, rowW - labelGap, 300, "a row label" + at);
        }
        var none = GridLayout.Compute(new GridSettings(), sizes);
        Check(none.RowHeaderW == Math.Ceiling(TextMetrics.Width("Row 00", 30, true)) + 20, "pinned: the room for the row placeholders");
    }

    static void PointsToTiles()
    {
        var L = GridLayout.Compute(Plain(3, 20), Enumerable.Repeat(new Size(100, 50), 5).ToList());
        Check(L.HitTest(new Point(21, 21)) == 0 && L.HitTest(new Point(261, 91)) == -1, "pinned: a point over the empty slot is no tile");
        Check(L.HitTest(new Point(141, 91)) == 4 && L.HitTest(new Point(130, 30)) == -1 && L.HitTest(new Point(5, 5)) == -1, "pinned: the tile under a point");
        Check(L.DropIndex(new Point(-50, -50), 4) == 0 && L.DropIndex(new Point(135, 30), 4) == 1 && L.DropIndex(new Point(900, 900), 4) == 4, "pinned: the slot nearest to a point");
    }

    static readonly Color Back = Color.FromRgb(200, 220, 240);
    static readonly Color[] Colours = { Colors.Red, Color.FromRgb(0, 128, 0), Colors.Blue, Color.FromRgb(17, 34, 51), Colors.White };

    static List<ImageItem> Images(string dir, string name, params (int w, int h)[] sizes) => sizes.Select((z, k) =>
    {
        var c = Colours[k];
        var px = new byte[z.w * z.h * 3];
        for (int i = 0; i < px.Length; i += 3) { px[i] = c.B; px[i + 1] = c.G; px[i + 2] = c.R; }
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(z.w, z.h, 96, 96, PixelFormats.Bgr24, null, px, z.w * 3)));
        string path = Path.Combine(dir, name + k + ".png");
        using (var fs = File.Create(path)) enc.Save(fs);
        return ImageLoader.ReadInfo(path);
    }).ToList();

    // Every pixel is its tile's colour or the background: worked out here, not by the app.
    static void Pixels(string dir)
    {
        var s = Plain(2, 6);
        s.Background = Back;
        var same = Images(dir, "same", (40, 30), (40, 30), (40, 30), (40, 30), (40, 30));
        var at100 = new[] { (6, 6, 40, 30), (52, 6, 40, 30), (6, 42, 40, 30), (52, 42, 40, 30), (6, 78, 40, 30) };
        var at50 = at100.Select(r => (r.Item1 / 2, r.Item2 / 2, r.Item3 / 2, r.Item4 / 2)).ToArray();
        long usual = Renderer.BandBytes;
        try
        {
            foreach (bool see in new[] { false, true })
            {
                s.Transparent = see;
                string back = see ? "a transparent" : "a coloured";
                Compare(Renderer.Render(s, same, 1, false, null), 98, 114, at100, 0, see, $"a grid drawn whole on {back} background");
                Compare(Renderer.Render(s, same, 0.5, false, null), 49, 57, at50, 0, see, $"the same at 50% on {back} background");
                Renderer.BandBytes = 0; // one grid row per band
                foreach (double scale in new[] { 1, 0.5 })
                    using (var p = new Renderer.BandedPicture(s, same, scale, false, true, null))
                    {
                        Check(p.BandHeight < p.PixelHeight, "pinned: the picture is drawn in bands");
                        Compare(p, scale == 1 ? 98 : 49, scale == 1 ? 114 : 57, scale == 1 ? at100 : at50, 0, see, $"a grid drawn in bands at {scale:P0} on {back} background");
                    }
                Renderer.BandBytes = usual;
            }
            s.Transparent = false;
            // The 20 x 30 image keeps its size, the 20 x 15 one is enlarged. WPF may blend an enlarged image's outermost pixels.
            var mixed = Images(dir, "mixed", (40, 30), (20, 15), (20, 30));
            Compare(Renderer.Render(s, mixed, 1, false, null), 98, 78, new[] { (6, 6, 40, 30), (52, 6, 40, 30), (16, 42, 20, 30) }, 1, false, "a grid with an enlarged image");
        }
        finally { Renderer.BandBytes = usual; }
    }

    static void Compare(BitmapSource bmp, int w, int h, (int x, int y, int w, int h)[] tiles, int edge, bool transparent, string what)
    {
        Check(bmp.PixelWidth == w && bmp.PixelHeight == h, $"pinned: the size of {what} ({bmp.PixelWidth} x {bmp.PixelHeight})");
        if (bmp.PixelWidth != w || bmp.PixelHeight != h) return;
        // A picture drawn in bands is Bgra32 already, and only gives its pixels itself.
        BitmapSource src = bmp.Format == PixelFormats.Bgra32 ? bmp : new FormatConvertedBitmap(bmp, PixelFormats.Bgra32, null, 0);
        var px = new byte[w * h * 4];
        src.CopyPixels(new Int32Rect(0, 0, w, h), px, w * 4, 0);
        int wrong = 0;
        string first = null;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                var c = transparent ? Color.FromArgb(0, 0, 0, 0) : Back;
                bool skip = false;
                for (int k = 0; k < tiles.Length; k++)
                {
                    var t = tiles[k];
                    if (x >= t.x && x < t.x + t.w && y >= t.y && y < t.y + t.h) c = Colours[k];
                    bool near = x >= t.x - edge && x < t.x + t.w + edge && y >= t.y - edge && y < t.y + t.h + edge;
                    bool inside = x >= t.x + edge && x < t.x + t.w - edge && y >= t.y + edge && y < t.y + t.h - edge;
                    skip |= near && !inside;
                }
                if (skip) continue;
                int i = (y * w + x) * 4;
                var got = Color.FromArgb(px[i + 3], px[i + 2], px[i + 1], px[i]);
                if (got == c) continue;
                wrong++;
                first = first ?? $"{got} instead of {c} at {x},{y}";
            }
        Check(wrong == 0, $"pinned: every pixel of {what} ({wrong} wrong, first {first})");
    }
}
