// The pictures of grids with cropped images and rows that fit: exact pixels, and the same whole and in bands.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static partial class FitTests
{
    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        Numbers();
        string folder = Path.Combine(dir, "fit");
        Directory.CreateDirectory(folder);
        ExactCrops(folder);
        TurnedCrops(folder);
        NothingBleedsIn(folder);
        SameWithoutEffect(folder);
        PartsOfCopies(folder);
        PreviewsForCrops(folder);
        FittedInBands(folder);
        Directory.Delete(folder, true); // fails if an image was left open
    }

    /// <summary>Saves a PNG with these pixels.</summary>
    internal static string Picture(string folder, string name, int w, int h, Func<int, int, Color> at)
    {
        Directory.CreateDirectory(folder);
        var px = new byte[w * h * 3];
        for (int y = 0, i = 0; y < h; y++)
            for (int x = 0; x < w; x++, i += 3)
            {
                var c = at(x, y);
                px[i] = c.B; px[i + 1] = c.G; px[i + 2] = c.R;
            }
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3)));
        string path = Path.Combine(folder, name);
        using (var fs = File.Create(path)) enc.Save(fs);
        return path;
    }

    /// <summary>A color for every place, so a pixel that is off by one shows.</summary>
    internal static Color Pattern(int x, int y) => Color.FromRgb((byte)(x * 37 + y), (byte)(y * 53 + x * 3), (byte)((x ^ y) * 11));

    /// <summary>The pixels of an area of a picture.</summary>
    internal static byte[] Cut(BitmapSource bmp, Int32Rect area)
    {
        var px = ImageGridTests.Bytes(bmp, PixelFormats.Bgra32, out int stride);
        var cut = new byte[area.Width * area.Height * 4];
        for (int y = 0; y < area.Height; y++) Buffer.BlockCopy(px, (area.Y + y) * stride + area.X * 4, cut, y * area.Width * 4, area.Width * 4);
        return cut;
    }

    // At 100% a crop is exactly the file's own pixels: odd and tiny sizes, in every shape.
    static void ExactCrops(string folder)
    {
        foreach (var (w, h) in new[] { (1, 1), (2, 1), (1, 7), (5, 3), (37, 23), (23, 38), (64, 64) })
        {
            string path = Picture(folder, $"exact{w}x{h}.png", w, h, Pattern);
            var items = new List<ImageItem> { ImageLoader.ReadInfo(path) };
            var file = ImageLoader.Load(path, 1, 0);
            for (int shape = 0; shape < CropShapes.All.Length; shape++)
            {
                var s = Plain(1, 3);
                s.CropShape = shape;
                var area = CropShapes.Area(w, h, shape);
                var saved = Renderer.Render(s, items, 1, false, null);
                bool size = saved.PixelWidth == area.Width + 6 && saved.PixelHeight == area.Height + 6;
                Check(size, $"{CropShapes.All[shape].Name} of {w} x {h} makes a tile of the crop's size ({saved.PixelWidth - 6} x {saved.PixelHeight - 6})");
                if (size) Check(Cut(saved, new Int32Rect(3, 3, area.Width, area.Height)).SequenceEqual(Cut(file, area)), $"{CropShapes.All[shape].Name} of {w} x {h} has the file's own pixels");
            }
        }

        // Several sizes in one grid, through a saved file.
        var mixed = ImageGridTests.Noise(folder, 7, mixed: true);
        foreach (bool fit in new[] { false, true })
        {
            var s = Plain(3, 5);
            s.Upscale = false;
            s.CropShape = Shape("4:5");
            s.FitRows = fit;
            string target = Path.Combine(folder, "mixed.png");
            Renderer.Export(s, mixed, target, 1, false, 90, false, null).Wait();
            var saved = ImageLoader.Load(target, 1, 0);
            var L = GridLayout.Compute(s, mixed);
            for (int i = 0; i < mixed.Count; i++)
            {
                var part = L.Parts(i, mixed[i].PixelW, mixed[i].PixelH).Single();
                var at = new Int32Rect((int)part.At.X, (int)part.At.Y, (int)part.At.Width, (int)part.At.Height);
                Check(at.Width == part.Area.Width && at.Height == part.Area.Height && Cut(saved, at).SequenceEqual(Cut(ImageLoader.Load(mixed[i].Path, 1, 0), part.Area)),
                    $"image {i} is saved with its own pixels in its place, fit {fit}");
            }
        }
    }

    // The crop is taken from the photo as it is shown, whichever way the camera was held.
    static void TurnedCrops(string folder)
    {
        const int w = 41, h = 27;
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
            for (int shape = 1; shape < CropShapes.All.Length; shape++)
            {
                var s = Plain(1, 2);
                s.CropShape = shape;
                var area = CropShapes.Area(it.PixelW, it.PixelH, shape);
                var saved = Renderer.Render(s, new List<ImageItem> { it }, 1, false, null);
                Check(saved.PixelWidth == area.Width + 4 && saved.PixelHeight == area.Height + 4 && Cut(saved, new Int32Rect(2, 2, area.Width, area.Height)).SequenceEqual(Cut(shown, area)),
                    $"{CropShapes.All[shape].Name} of a photo with orientation {o} is the middle of what is shown");
            }
        }
    }

    // What is next to the crop never shows in it, also when the image is made smaller or bigger.
    static void NothingBleedsIn(string folder)
    {
        string path = Picture(folder, "middle.png", 300, 100, (x, y) => x >= 100 && x < 200 ? Colors.Blue : Colors.Red);
        var items = new List<ImageItem> { ImageLoader.ReadInfo(path) };
        var s = Plain(1, 10);
        s.CropShape = Shape("1:1");
        s.Background = Colors.Black;
        foreach (bool preview in new[] { false, true })
            foreach (double scale in new[] { 1, 0.5, 0.37, 3 })
            {
                var px = ImageGridTests.Bytes(Renderer.Render(s, items, scale, false, null, useThumbs: preview), PixelFormats.Bgra32, out int stride);
                int red = 0, blue = 0;
                for (int i = 0; i < px.Length; i += 4) { red = Math.Max(red, px[i + 2]); if (px[i] > 250) blue++; }
                Check(red <= 2 && blue > 90 * 90 * scale * scale, $"only the middle shows at {scale}, preview {preview} (red up to {red}, {blue} blue pixels)");
            }
    }

    // Options that change nothing for these images give the same bytes as leaving them alone.
    static void SameWithoutEffect(string folder)
    {
        var items = ImageGridTests.Noise(folder, 5); // 160 x 120, which is 4:3
        foreach (double scale in new[] { 1, 0.35, 1.5 })
        {
            var s = Plain(2, 7);
            var usual = ImageGridTests.Bytes(Renderer.Render(s, items, scale, false, null), PixelFormats.Pbgra32, out _);
            s.CropShape = Shape("4:3");
            Check(ImageGridTests.Bytes(Renderer.Render(s, items, scale, false, null), PixelFormats.Pbgra32, out _).SequenceEqual(usual), $"a crop to the shape the images have changes no pixel at {scale}");
            s.FitRows = true;
            Check(ImageGridTests.Bytes(Renderer.Render(s, items, scale, false, null), PixelFormats.Pbgra32, out _).SequenceEqual(usual), $"rows that all have the same height change no pixel at {scale}");
            s.CropShape = 0;
            s.FitRows = false;
            Check(ImageGridTests.Bytes(Renderer.Render(s, items, scale, false, null), PixelFormats.Pbgra32, out _).SequenceEqual(usual), $"both options back at their defaults give the first picture at {scale}");
        }
    }

    // What the editor and the export draw comes from here.
    static void PartsOfCopies(string folder)
    {
        string path = Picture(folder, "parts.png", 90, 40, Pattern);
        var full = ImageLoader.Load(path, 1, 0);
        var area = CropShapes.Area(90, 40, Shape("1:1"));
        var part = new PicturePart(new Rect(0, 0, 40, 40), area, 90, 40);
        var shown = part.From(full);
        Check(shown is CroppedBitmap && shown.IsFrozen && shown.PixelWidth == 40 && Cut(shown, new Int32Rect(0, 0, 40, 40)).SequenceEqual(Cut(full, area)), "a part shows its area of the image");
        Check(part.From(full, shown) == shown, "asked again for the same it is the same picture");
        var small = ImageLoader.Load(path, 1, 45);
        Check(part.From(small, shown) != shown && part.From(small, shown).PixelWidth == 20, "another copy of the image gives another one");
        var other = new PicturePart(new Rect(0, 0, 20, 40), CropShapes.Area(90, 40, Shape("9:16")), 90, 40);
        Check(other.From(full, shown) != shown && other.From(full, shown).PixelWidth == other.Area.Width, "and so does another crop");
        var whole = new PicturePart(new Rect(0, 0, 90, 40), new Int32Rect(0, 0, 90, 40), 90, 40);
        Check(whole.From(full, shown) == full && whole.From(small) == small, "a whole image is drawn from the loaded picture itself, as before");
    }

    // The export window's preview uses the small copies in memory only where they are sharp enough for the crop.
    static void PreviewsForCrops(string folder)
    {
        string path = Picture(folder, "wide.png", 1000, 250, (x, y) => Colors.Red);
        var items = new List<ImageItem> { ImageLoader.ReadInfo(path) };
        Picture(folder, "wide.png", 1000, 250, (x, y) => Colors.Blue); // shows whether the file is read again
        Check(items[0].Thumb.PixelWidth == 512, "the copy in memory is 512 wide, of which a square crop shows 128");
        var s = Plain(1, 0);
        s.CropShape = Shape("1:1");
        foreach (var (scale, reads) in new[] { (0.5, false), (0.6, true) }) // 125 and 150 pixels of the crop: 500 and 600 of the image
        {
            var c = Cut(Renderer.Render(s, items, scale, false, null, useThumbs: true), new Int32Rect(60, 60, 1, 1));
            Check(c[0] == (reads ? 255 : 0) && c[2] == (reads ? 0 : 255), $"at {scale} the file is {(reads ? "" : "not ")}read for the preview");
        }
    }

    // Rows of different heights drawn a row at a time give the picture that drawing it whole does.
    static void FittedInBands(string folder)
    {
        var items = ImageGridTests.Noise(folder, 11, mixed: true); // 160 x 120, 90 x 150 and 200 x 60
        items = new[] { items[2], items[5], items[0], items[1], items[8], ImageItem.Gap(), ImageItem.Gap(), ImageItem.Gap(), items[3], items[4], items[6], items[9] }.ToList();
        items[3].Text = string.Join(" ", Enumerable.Repeat("\u00c5gj\u1ea4 text", 12));
        string whole = Path.Combine(folder, "whole"), banded = Path.Combine(folder, "banded");
        long usual = Renderer.BandBytes;
        try
        {
            Renderer.BandBytes = 0; // one grid row per band
            foreach (int columns in new[] { 2, 1, 5 })
                foreach (int padding in new[] { 0, 20 })
                    foreach (int lines in new[] { 1, 3 })
                    {
                        var s = new GridSettings
                        {
                            Columns = columns, Padding = padding, LabelFont = 90, CaptionLines = lines, FitRows = true, Upscale = false, Background = Color.FromRgb(200, 220, 240),
                            ColLabels = new List<string> { "\u00c5g" }, RowLabels = new List<string> { "\u00c5g", "", "j|", "\u1ea4g" },
                        }.ForExport(items.Count);
                        var layout = GridLayout.Compute(s, items);
                        Check(layout.LowestRowHeight < layout.CellH, "the rows of this test differ");
                        Check(Renderer.CanDrawInBands(layout, items, 1), "rows that differ are drawn in bands");
                        foreach (var (name, jpg, alpha) in new[] { ("PNG", false, false), ("transparent PNG", false, true), ("JPG", true, false) })
                        {
                            s.Transparent = alpha;
                            string what = $"{name}, {columns} column(s), padding {padding}, {lines} line(s)";
                            Renderer.Save(Renderer.Render(s, items, 1, jpg, null), whole, jpg, 90, alpha);
                            Renderer.Export(s, items, banded, 1, jpg, 90, alpha, null).Wait();
                            BitmapSource a = ImageLoader.Load(whole, 1, 0), b = ImageLoader.Load(banded, 1, 0);
                            Check(a.PixelWidth == b.PixelWidth && a.PixelHeight == b.PixelHeight && a.PixelHeight == (int)Math.Round(layout.Height), "a file drawn in bands has the same size: " + what);
                            string wrong = ImageGridTests.Differs(ImageGridTests.Bytes(a, PixelFormats.Pbgra32, out int stride), ImageGridTests.Bytes(b, PixelFormats.Pbgra32, out _), stride, jpg);
                            Check(wrong == null, $"a file drawn in bands shows the same picture: {what}: {wrong}");
                        }

                        // Without text there is nothing that WPF draws a little differently each time: the same bytes.
                        var bare = s.Clone();
                        bare.ShowCaptions = bare.ShowColLabels = bare.ShowRowLabels = false;
                        Renderer.Export(bare, items, banded, 1, false, 90, false, null).Wait();
                        Check(ImageGridTests.Bytes(Renderer.Render(bare, items, 1, false, null), PixelFormats.Bgra32, out _).SequenceEqual(ImageGridTests.Bytes(ImageLoader.Load(banded, 1, 0), PixelFormats.Bgra32, out _)),
                            $"and without text exactly the same, {columns} column(s), padding {padding}");
                    }
        }
        finally { Renderer.BandBytes = usual; }
    }
}
