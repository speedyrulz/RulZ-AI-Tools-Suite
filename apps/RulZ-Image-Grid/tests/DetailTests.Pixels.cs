// The pictures of grids with details: exactly the marked pixels, the red outline, and each file read once.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static partial class DetailTests
{
    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        Numbers();
        string folder = Path.Combine(dir, "detail");
        Directory.CreateDirectory(folder);
        MarkedPixels(folder);
        TurnedDetails(folder);
        OtherSizes(folder);
        NoTrace(folder);
        OutlinePixels(folder);
        MadeSmallWell(folder);
        ReadOnce(folder);
        PreviewsForDetails(folder);
        Directory.Delete(folder, true); // fails if an image was left open
    }

    static byte[] Whole(BitmapSource bmp) => ImageGridTests.Bytes(bmp, PixelFormats.Pbgra32, out _);

    /// <summary>Where a part is in the picture; null when that isn't on whole pixels.</summary>
    static Int32Rect? OnPixels(Rect at, double scale)
    {
        var v = new[] { at.X, at.Y, at.Width, at.Height }.Select(x => x * scale).ToArray();
        return v.All(x => x == Math.Round(x)) ? new Int32Rect((int)v[0], (int)v[1], (int)v[2], (int)v[3]) : (Int32Rect?)null;
    }

    // The image above a small detail is loaded for the detail, and made much smaller when it is drawn. All of its pixels must
    // count then: of these stripes, one black column in eight, only a few would be seen otherwise.
    static void MadeSmallWell(string folder)
    {
        string path = FitTests.Picture(folder, "stripes.png", 800, 800, (x, y) => x % 8 == 3 ? Colors.Black : Colors.White);
        var items = new List<ImageItem> { ImageLoader.ReadInfo(path) };
        var s = Plain(1, 0, new Rect(0.5, 0.5, 0.125, 0.125), false);
        s.DetailOutline = false;
        var saved = Renderer.Render(s, items, 0.125, false, null);
        var image = GridLayout.Compute(s, items).Parts(0, 800, 800)[0].At;
        Check(OnPixels(image, 0.125) is Int32Rect r && r.Width == 100, $"the image is made eight times smaller ({image})");
        var shown = FitTests.Cut(saved, new Int32Rect(10, 10, 80, 80)).Where((b, i) => i % 4 == 0).ToList();
        Check(shown.All(b => b > 200 && b < 245), $"and is an even gray ({shown.Min()} to {shown.Max()})");
    }

    // Where nothing is resized, a detail is exactly the pixels that were marked in the file.
    static void MarkedPixels(string folder)
    {
        string path = FitTests.Picture(folder, "marked.png", 60, 40, FitTests.Pattern);
        var items = new List<ImageItem> { ImageLoader.ReadInfo(path), ImageLoader.ReadInfo(path) };
        var file = ImageLoader.Load(path, 1, 0);
        string target = Path.Combine(folder, "saved.png");
        foreach (bool instead in new[] { false, true })
            foreach (bool fit in new[] { false, true })
                foreach (var area in new[] { new Int32Rect(15, 10, 30, 20), new Int32Rect(0, 0, 30, 20), new Int32Rect(30, 20, 30, 20), new Int32Rect(7, 13, 30, 20) })
                {
                    // Half of the image's sides, so it is enlarged twice; in a picture of half the size that is as it was.
                    var s = Plain(1, 4, DetailArea.Share(area, 60, 40), instead);
                    s.FitRows = fit;
                    s.DetailOutline = false;
                    Renderer.Export(s, items, target, 0.5, false, 90, false, null).Wait();
                    var saved = ImageLoader.Load(target, 1, 0);
                    var L = GridLayout.Compute(s, items);
                    for (int i = 0; i < items.Count; i++)
                    {
                        var at = OnPixels(L.Parts(i, 60, 40).Last().At, 0.5);
                        Check(at is Int32Rect r && r.Width == area.Width && r.Height == area.Height && FitTests.Cut(saved, r).SequenceEqual(FitTests.Cut(file, area)), $"{area} of image {i} is saved as it is in the file (instead {instead}, fit {fit}, at {at})");
                    }
                }

        // With a crop to a square the tiles are 40 pixels, so a square of 40 is its own size at 100%: also one that the crop cuts off.
        foreach (bool instead in new[] { false, true })
            foreach (int x in new[] { 0, 10, 13, 20 })
            {
                var area = new Int32Rect(x, 0, 40, 40);
                var s = Plain(2, 6, DetailArea.Share(area, 60, 40), instead);
                s.CropShape = CropShapes.Find("1:1");
                s.DetailOutline = false;
                var saved = Renderer.Render(s, items, 1, false, null);
                var parts = GridLayout.Compute(s, items).Parts(1, 60, 40);
                Check(OnPixels(parts.Last().At, 1) is Int32Rect r && FitTests.Cut(saved, r).SequenceEqual(FitTests.Cut(file, area)), $"with a crop the detail still counts from the whole image ({x}, instead {instead})");
                if (!instead) Check(OnPixels(parts[0].At, 1) is Int32Rect c && FitTests.Cut(saved, c).SequenceEqual(FitTests.Cut(file, new Int32Rect(10, 0, 40, 40))), "and the crop above it is as without one");
            }
    }

    // The area is of the photo as it is shown, whichever way the camera was held.
    static void TurnedDetails(string folder)
    {
        const int w = 40, h = 24;
        var px = new byte[w * h * 3];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) { px[(y * w + x) * 3] = (byte)(x * 6); px[(y * w + x) * 3 + 1] = (byte)(y * 9); }
        string path = Path.Combine(folder, "turned.jpg");
        for (int o = 1; o <= 8; o++)
        {
            var meta = new BitmapMetadata("jpg");
            meta.SetQuery("/app1/ifd/{ushort=274}", (ushort)o);
            var enc = new JpegBitmapEncoder { QualityLevel = 100 };
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3), null, meta, null));
            using (var fs = File.Create(path)) enc.Save(fs);

            var it = ImageLoader.ReadInfo(path);
            var shown = ImageLoader.Load(path, o, 0);
            Check(it.Orientation == o && it.PixelW == (o >= 5 ? h : w), $"orientation {o} is read");
            foreach (bool instead in new[] { false, true })
            {
                // Not in the middle, so an area that isn't turned along is another one.
                var s = Plain(1, 4, new Rect(0.25, 0.5, 0.5, 0.25), instead);
                s.DetailOutline = false;
                var part = GridLayout.Compute(s, new[] { it }).Parts(0, it.PixelW, it.PixelH).Last();
                var want = o >= 5 ? new Int32Rect(6, 20, 12, 10) : new Int32Rect(10, 12, 20, 6);
                var saved = Renderer.Render(s, new List<ImageItem> { it }, 0.5, false, null);
                Check(part.Area == want && OnPixels(part.At, 0.5) is Int32Rect r && FitTests.Cut(saved, r).SequenceEqual(FitTests.Cut(shown, want)), $"a detail of a photo with orientation {o} is what is shown there (instead {instead}, {part.Area} at {part.At})");
            }
        }
    }

    // The same picture in two sizes shows the same spot, each with its own pixels.
    static void OtherSizes(string folder)
    {
        string small = FitTests.Picture(folder, "small.png", 60, 40, FitTests.Pattern);
        string large = FitTests.Picture(folder, "large.png", 120, 80, (x, y) => FitTests.Pattern(x / 2, y / 2)); // every pixel four times
        var items = new List<ImageItem> { ImageLoader.ReadInfo(small), ImageLoader.ReadInfo(large) };
        var s = Plain(2, 8, DetailArea.Share(new Int32Rect(15, 10, 30, 20), 60, 40));
        s.DetailOutline = false;
        var L = GridLayout.Compute(s, items);
        Check(L.Parts(0, 60, 40)[1].Area == new Int32Rect(15, 10, 30, 20) && L.Parts(1, 120, 80)[1].Area == new Int32Rect(30, 20, 60, 40), "the same spot in both");
        // At half the size the large one is as it is in its file, and at a quarter the small one.
        foreach (var (i, scale, area) in new[] { (1, 0.5, new Int32Rect(30, 20, 60, 40)), (0, 0.25, new Int32Rect(15, 10, 30, 20)) })
        {
            var saved = Renderer.Render(s, items, scale, false, null);
            Check(OnPixels(L.Parts(i, items[i].PixelW, items[i].PixelH)[1].At, scale) is Int32Rect r && FitTests.Cut(saved, r).SequenceEqual(FitTests.Cut(ImageLoader.Load(items[i].Path, 1, 0), area)), $"image {i} has the pixels of its own file at {scale}");
        }
        // Enlarged, what is beside the area never shows in it.
        string middle = FitTests.Picture(folder, "middle.png", 300, 100, (x, y) => x >= 100 && x < 200 && y >= 20 && y < 60 ? Colors.Blue : Colors.Red);
        var one = new List<ImageItem> { ImageLoader.ReadInfo(middle) };
        foreach (bool preview in new[] { false, true })
            foreach (double scale in new[] { 1, 0.5, 2 })
            {
                var t = Plain(1, 10, DetailArea.Share(new Int32Rect(100, 20, 100, 40), 300, 100), true);
                t.Background = Colors.Black;
                var px = ImageGridTests.Bytes(Renderer.Render(t, one, scale, false, null, useThumbs: preview), PixelFormats.Bgra32, out _);
                int red = 0, blue = 0;
                for (int i = 0; i < px.Length; i += 4) { red = Math.Max(red, px[i + 2]); if (px[i] > 250) blue++; }
                Check(red <= 2 && blue > 240 * 90 * scale * scale, $"only the area shows at {scale}, preview {preview} (red up to {red}, {blue} blue pixels)");
            }
    }

    // Without a detail its options change no pixel.
    static void NoTrace(string folder)
    {
        var items = ImageGridTests.Noise(folder, 7, mixed: true);
        items.Insert(2, ImageItem.Gap());
        foreach (double scale in new[] { 1, 0.35, 1.5 })
            foreach (bool fit in new[] { false, true })
            {
                var s = Plain(3, 7, null);
                s.FitRows = fit;
                var usual = Whole(Renderer.Render(s, items, scale, false, null));
                foreach (bool instead in new[] { false, true })
                    foreach (bool outline in new[] { false, true })
                    {
                        s.DetailInstead = instead;
                        s.DetailOutline = outline;
                        Check(Whole(Renderer.Render(s, items, scale, false, null)).SequenceEqual(usual), $"no detail, no difference: instead {instead}, outline {outline}, fit {fit}, at {scale}");
                    }
                s.Detail = Middle;
                Check(!Whole(Renderer.Render(s, items, scale, false, null)).SequenceEqual(usual), "with one there is");
            }
    }

    static void OutlinePixels(string folder)
    {
        string path = FitTests.Picture(folder, "gray.png", 600, 300, (x, y) => Color.FromRgb(90, 100, 110));
        var items = new List<ImageItem> { ImageLoader.ReadInfo(path) };
        var red = ((SolidColorBrush)Ui.Red).Color;
        Check(red == Color.FromRgb(237, 0, 13), "the app's red");

        // The pixels that the outline changes, as an area with a hole; all of them red.
        void Has(Int32Rect area, int shape, Int32Rect outer, Int32Rect inner, string what)
        {
            var s = Plain(1, 10, DetailArea.Share(area, 600, 300));
            s.CropShape = shape;
            var on = ImageGridTests.Bytes(Renderer.Render(s, items, 1, false, null), PixelFormats.Bgra32, out int stride);
            s.DetailOutline = false;
            var off = ImageGridTests.Bytes(Renderer.Render(s, items, 1, false, null), PixelFormats.Bgra32, out _);
            Check(on.Length == off.Length, "an outline changes no place");
            int wrong = 0, line = 0;
            for (int i = 0; i < on.Length; i += 4)
            {
                int x = i % stride / 4 - 10, y = i / stride - 10; // from the image's corner
                bool In(Int32Rect r) => x >= r.X && y >= r.Y && x < r.X + r.Width && y < r.Y + r.Height;
                bool inLine = In(outer) && !In(inner);
                if (inLine) line++;
                if (inLine ? on[i] != red.B || on[i + 1] != red.G || on[i + 2] != red.R || on[i + 3] != 255 : on[i] != off[i] || on[i + 1] != off[i + 1] || on[i + 2] != off[i + 2] || on[i + 3] != off[i + 3]) wrong++;
            }
            Check(wrong == 0, $"{what}: {wrong} pixels are wrong, of a line of {line}");
        }
        Has(new Int32Rect(100, 50, 200, 100), 0, new Int32Rect(96, 46, 208, 108), new Int32Rect(100, 50, 200, 100), "a line around the area, and nothing else");
        Has(new Int32Rect(0, 0, 600, 300), 0, new Int32Rect(0, 0, 600, 300), new Int32Rect(4, 4, 592, 292), "a line inside the image's edges");
        int square = CropShapes.Find("1:1");
        Has(new Int32Rect(100, 50, 200, 100), square, new Int32Rect(0, 48, 152, 104), new Int32Rect(0, 50, 150, 100), "a line that is cut off with the image");
        Has(new Int32Rect(0, 50, 100, 100), square, new Int32Rect(0, 0, 0, 0), new Int32Rect(0, 0, 0, 0), "no line for an area outside the crop");

        // It still shows in a very small picture of the grid.
        var small = Plain(1, 10, DetailArea.Share(new Int32Rect(200, 100, 200, 100), 600, 300));
        var px = ImageGridTests.Bytes(Renderer.Render(small, items, 0.1, false, null), PixelFormats.Bgra32, out _);
        int most = 0;
        for (int i = 0; i < px.Length; i += 4) most = Math.Max(most, px[i + 2] - px[i + 1]);
        Check(most > 60, $"the line can be seen at a tenth of the size ({most})");
    }

    // An image with a detail is read no more often than one without: both are drawn from one copy.
    static void ReadOnce(string folder)
    {
        var items = Enumerable.Range(0, 5).Select(i => ImageLoader.ReadInfo(FitTests.Picture(folder, $"once{i}.png", 200 + i, 100, FitTests.Pattern))).ToList();
        var usual = Disk.OpenRead;
        var opened = new List<string>();
        Disk.OpenRead = p =>
        {
            lock (opened) opened.Add(Path.GetFileName(p));
            return usual(p);
        };
        try
        {
            string Reads(GridSettings s)
            {
                opened.Clear();
                Renderer.Export(s, items, Path.Combine(folder, "target.png"), 1, false, 90, false, null).Wait();
                return string.Join(" ", opened.OrderBy(n => n));
            }
            string without = Reads(Plain(2, 5, null));
            Check(items.All(it => without.Contains(Path.GetFileName(it.Path))), "every file is read: " + without);
            foreach (bool instead in new[] { false, true })
            {
                string with = Reads(Plain(2, 5, Middle, instead));
                Check(with == without, $"and with a detail just as often (instead {instead}): {with}");
            }
        }
        finally { Disk.OpenRead = usual; }
    }

    // The export window's preview uses the small copies in memory only where they are sharp enough for the detail too.
    static void PreviewsForDetails(string folder)
    {
        string path = FitTests.Picture(folder, "wide.png", 1000, 250, (x, y) => Colors.Red);
        var items = new List<ImageItem> { ImageLoader.ReadInfo(path) };
        FitTests.Picture(folder, "wide.png", 1000, 250, (x, y) => Colors.Blue); // shows whether the file is read again
        Check(items[0].Thumb.PixelWidth == 512, "the copy in memory is 512 wide, of which half shows 256");
        foreach (bool instead in new[] { false, true })
            foreach (var (scale, reads) in new[] { (0.25, false), (0.3, true) }) // a detail 250 and 300 wide: 500 and 600 of the image
            {
                var c = FitTests.Cut(Renderer.Render(Plain(1, 0, Middle, instead), items, scale, false, null, useThumbs: true), new Int32Rect(5, 5, 1, 1));
                Check(c[0] == (reads ? 255 : 0) && c[2] == (reads ? 0 : 255), $"at {scale} the file is {(reads ? "" : "not ")}read for the preview (instead {instead})");
            }
    }
}
