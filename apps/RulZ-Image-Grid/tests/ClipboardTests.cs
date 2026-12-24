// Tests for 1.10.0 that need no window: the bitmaps on the clipboard, which of them is used, the size of a copied grid, and
// the files of pasted pictures. The clipboard is a stand-in, and the folder is in the tests' own. Run from ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.Collections.Specialized;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static class ClipboardTests
{
    static Action<bool, string> Check;

    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        dir = Path.Combine(dir, "clipboard");
        Directory.CreateDirectory(dir);
        dir = Path.GetFullPath(dir);
        using (new StandIn(Path.Combine(dir, "Pasted")))
        {
            BitmapForms();
            BrokenBitmaps();
            BitmapOnWhite();
            WhichForm();
            BadPictures();
            FilesOrPicture(dir);
            HeldClipboard();
            CopiedSize();
            CopiedGrid(dir);
            StoppedCopy(dir);
            PastedNames();
            Transparency();
            CopiesForASave(dir);
            FailingCopies(dir);
            WhatCanGo(dir);
        }
    }

    /// <summary>Puts a clipboard and a Pasted folder of the test's own in place, and the usual ones back.</summary>
    internal sealed class StandIn : IDisposable
    {
        readonly Func<IDataObject> read = ClipboardImages.Read;
        readonly Action<IDataObject> write = ClipboardImages.Write;
        readonly Action<string, string> copy = PastedPictures.CopyFile;
        readonly Func<DateTime> now = PastedPictures.Now;
        readonly int retry = ClipboardImages.RetryMs, pause = ClipboardImages.PauseMs;

        public StandIn(string pasted)
        {
            PastedPictures.Folder = pasted;
            ClipboardImages.Read = () => new DataObject();
            ClipboardImages.Write = d => throw new InvalidOperationException("the test expected nothing to be copied");
            ClipboardImages.RetryMs = 5000; // long enough on a busy PC; the tests where it runs out set less
            ClipboardImages.PauseMs = 1;
        }

        public void Dispose()
        {
            PastedPictures.Folder = null;
            (ClipboardImages.Read, ClipboardImages.Write, PastedPictures.CopyFile, PastedPictures.Now) = (read, write, copy, now);
            (ClipboardImages.RetryMs, ClipboardImages.PauseMs) = (retry, pause);
        }
    }

    // ───────────────────────── making data ─────────────────────────

    static byte[] Words(params int[] values) => values.SelectMany(BitConverter.GetBytes).ToArray();

    /// <summary>A bitmap as on the clipboard: a header of this many bytes, what comes after it (masks or colors), and the lines as stored.</summary>
    static byte[] Bitmap(int width, int height, int bits, byte[] lines, int header = 40, int compression = 0, byte[] after = null, uint[] masks = null, int colors = 0)
    {
        var d = new byte[header];
        Buffer.BlockCopy(Words(header, width, height, 1 | bits << 16, compression, 0, 0, 0, colors, 0), 0, d, 0, 40);
        if (masks != null) Buffer.BlockCopy(masks, 0, d, 40, masks.Length * 4);
        return d.Concat(after ?? new byte[0]).Concat(lines).ToArray();
    }

    internal static byte[] Png(int width, int height, PixelFormat format, byte[] pixels)
    {
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(width, height, 96, 96, format, null, pixels, pixels.Length / height)));
        var s = new MemoryStream();
        enc.Save(s);
        return s.ToArray();
    }

    /// <summary>A PNG of one color; an alpha under 255 makes it see-through.</summary>
    internal static byte[] Png(int width, int height, Color c) =>
        Png(width, height, PixelFormats.Bgra32, Enumerable.Repeat(new[] { c.B, c.G, c.R, c.A }, width * height).SelectMany(p => p).ToArray());

    internal static DataObject With(params (string format, byte[] bytes)[] forms)
    {
        var data = new DataObject();
        foreach (var (format, bytes) in forms) data.SetData(format, new MemoryStream(bytes), false);
        return data;
    }

    static readonly string DibV5 = DataFormats.GetDataFormat(17).Name;
    static string Dib24 => DataFormats.Dib;

    /// <summary>One 32-bit pixel as a clipboard bitmap.</summary>
    static byte[] Dot(byte b, byte g, byte r, byte a) => Bitmap(1, 1, 32, new[] { b, g, r, a });

    /// <summary>What a paste would take: "files", "nothing", "error: …", or the first pixel as blue green red alpha.</summary>
    static string Taken(Func<IDataObject> clipboard)
    {
        ClipboardImages.Read = clipboard;
        try
        {
            return Renderer.RunSta(() =>
            {
                var found = ClipboardImages.Take(() => false);
                if (found.Files != null) return "files";
                return found.Picture == null ? "nothing" : string.Join(" ", Pixels(found.Picture).Take(4));
            }).GetAwaiter().GetResult();
        }
        catch (ClipboardException ex) { return "error: " + ex.Message; }
    }

    static string Taken(IDataObject data) => Taken(() => data);

    internal static byte[] Pixels(BitmapSource bmp)
    {
        var c = new FormatConvertedBitmap(bmp, PixelFormats.Bgra32, null, 0);
        var px = new byte[c.PixelWidth * c.PixelHeight * 4];
        c.CopyPixels(px, c.PixelWidth * 4, 0);
        return px;
    }

    internal static BitmapSource Decode(Stream s)
    {
        s.Position = 0;
        return BitmapDecoder.Create(s, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad).Frames[0];
    }

    // ───────────────────────── bitmaps ─────────────────────────

    static string Show(byte[] d)
    {
        var b = Dib.Read(d);
        var px = b.HasAlpha ? b.Pixels : b.Pixels.Where((v, i) => i % 4 != 3).ToArray(); // the fourth byte means nothing then
        return $"{b.Width}x{b.Height}{(b.HasAlpha ? " alpha" : "")}: " + string.Join(" ", px);
    }

    static void Reads(byte[] d, string want, string what)
    {
        string got;
        try { got = Show(d); }
        catch (Exception ex) { got = ex.GetType().Name + ": " + ex.Message; }
        Check(got == want, $"{what}: got {got}, not {want}");
    }

    static void BitmapForms()
    {
        byte[] two = { 1, 2, 3, 0, 4, 5, 6, 0 }; // one line of two pixels, or two lines of one
        Reads(Bitmap(2, 1, 32, two), "2x1: 1 2 3 4 5 6", "with every alpha at zero a picture is opaque");
        Reads(Bitmap(2, 1, 32, new byte[] { 1, 2, 3, 0, 4, 5, 6, 9 }), "2x1 alpha: 1 2 3 0 4 5 6 9", "one alpha above zero makes them all count");
        Reads(Bitmap(2, 1, 32, new byte[] { 1, 2, 3, 255, 4, 5, 6, 255 }), "2x1: 1 2 3 4 5 6", "all at the top is opaque");
        Reads(Bitmap(1, 2, 32, two), "1x2: 4 5 6 1 2 3", "the bottom line comes first");
        Reads(Bitmap(1, -2, 32, two), "1x2: 1 2 3 4 5 6", "unless the height is negative");
        Reads(Bitmap(1, 2, 24, new byte[] { 1, 2, 3, 99, 4, 5, 6, 99 }), "1x2: 4 5 6 1 2 3", "24-bit lines are filled up to four bytes");

        byte[] colors = { 0, 0, 0, 0, 10, 20, 30, 0, 40, 50, 60, 0 };
        Reads(Bitmap(3, 1, 8, new byte[] { 2, 1, 0, 0 }, after: colors, colors: 3), "3x1: 40 50 60 10 20 30 0 0 0", "256 colors");
        Reads(Bitmap(3, 1, 4, new byte[] { 0x21, 0x10, 0, 0 }, after: colors, colors: 3), "3x1: 40 50 60 10 20 30 10 20 30", "16 colors");
        Reads(Bitmap(3, 1, 1, new byte[] { 0xA0, 0, 0, 0 }, after: colors.Skip(4).ToArray(), colors: 2), "3x1: 40 50 60 10 20 30 40 50 60", "two colors");
        Reads(Bitmap(1, 1, 8, new byte[] { 200, 0, 0, 0 }, after: colors, colors: 3), "1x1: 0 0 0", "a color past the last one is black");

        Reads(Bitmap(2, 1, 16, new byte[] { 0x00, 0x7C, 0x1F, 0x00 }), "2x1: 0 0 255 255 0 0", "15-bit color");
        uint[] masks565 = { 0xF800, 0x7E0, 0x1F };
        Reads(Bitmap(2, 1, 16, new byte[] { 0x00, 0xF8, 0xE0, 0x07 }, compression: 3, after: Words(0xF800, 0x7E0, 0x1F)), "2x1: 0 0 255 0 255 0", "16-bit color, its masks after the header");
        Reads(Bitmap(2, 1, 16, new byte[] { 0x00, 0xF8, 0xE0, 0x07 }, header: 124, compression: 3, masks: masks565), "2x1: 0 0 255 0 255 0", "and inside a newer header");
        Reads(Bitmap(1, 1, 32, new byte[] { 1, 2, 3, 0 }, compression: 3, after: Words(0xFF, 0xFF00, 0xFF0000)), "1x1: 3 2 1", "masks that put red first");

        uint[] full = { 0xFF0000, 0xFF00, 0xFF, 0xFF000000 };
        Reads(Bitmap(1, 1, 32, new byte[] { 1, 2, 3, 128 }, header: 124, compression: 3, masks: full), "1x1 alpha: 1 2 3 128", "the newest header, with an alpha mask");
        Reads(Bitmap(1, 1, 32, new byte[] { 1, 2, 3, 0 }, header: 124, compression: 3, masks: full), "1x1: 1 2 3", "zeros are opaque there too");
        Reads(Bitmap(1, 1, 32, new byte[] { 1, 2, 3, 128 }, header: 124, compression: 3, masks: full.Take(3).ToArray()), "1x1: 1 2 3", "without an alpha mask the fourth byte means nothing");
        Reads(Bitmap(1, 1, 32, new byte[] { 1, 2, 3, 128 }, header: 124, compression: 3, masks: full, after: Words(0xFF0000, 0xFF00, 0xFF)), "1x1 alpha: 1 2 3 128", "masks repeated after the header are not pixels");
        byte[] oldest = new byte[] { 12, 0, 0, 0, 1, 0, 1, 0, 1, 0, 24, 0, 7, 8, 9, 0 };
        Reads(oldest, "1x1: 7 8 9", "the oldest header");
    }

    static void BrokenBitmaps()
    {
        void Bad(byte[] d, string what)
        {
            string got = "it was read";
            try { Dib.Read(d); }
            catch (Exception ex) { got = ex.GetType().Name; }
            Check(got == "FormatException", $"{what} is refused plainly: {got}");
        }
        var good = Bitmap(3, 3, 24, new byte[36]);
        for (int n = 0; n < good.Length; n++) Bad(good.Take(n).ToArray(), $"a bitmap cut off after {n} bytes");
        Bad(Bitmap(0, 1, 32, new byte[4]), "no width");
        Bad(Bitmap(-1, 1, 32, new byte[4]), "a negative width");
        Bad(Bitmap(1, int.MinValue, 32, new byte[4]), "the lowest height there is");
        Bad(Bitmap(int.MaxValue, int.MaxValue, 32, new byte[4]), "the biggest size there is");
        Bad(Bitmap(1, 1, 7, new byte[4]), "7 bits a pixel");
        Bad(Bitmap(1, 1, 8, new byte[4], colors: 100000), "too many colors");
        Bad(Bitmap(1, 1, 32, new byte[4], colors: -1), "a list of colors past the end");
        Bad(Bitmap(1, 1, 24, new byte[4], compression: 4), "a JPEG inside");
        Bad(Bitmap(1, 1, 32, new byte[4], compression: 3, after: Words(0xF0F, 0xF0, 0)), "a mask in pieces");
        Bad(Bitmap(1, 1, 32, new byte[4], compression: 3), "masks that aren't there");
        // Whatever a header says, it ends in a picture or that one error, and never reads past the data.
        var random = new Random(1);
        int odd = 0;
        for (int n = 0; n < 20000; n++)
        {
            var d = Bitmap(random.Next(1, 9), random.Next(-9, 9), new[] { 1, 4, 8, 16, 24, 32 }[random.Next(6)], new byte[random.Next(300)], random.Next(4) == 0 ? 124 : 40, random.Next(3) == 0 ? 3 : 0);
            for (int k = 0; k < 2; k++) d[random.Next(Math.Min(d.Length, 56))] = (byte)random.Next(256);
            try
            {
                var (w, h) = Dib.Size(d);
                if (Math.Abs(w * h) < 1000000) Dib.Read(d);
            }
            catch (FormatException) { }
            catch (Exception) { odd++; }
        }
        Check(odd == 0, $"made-up headers never cause another error ({odd})");
    }

    static void BitmapOnWhite()
    {
        // Three pixels and two lines, so the lines need filling up: opaque, see-through, half red (multiplied by its alpha).
        byte[][] lines = { new byte[] { 10, 20, 30, 255, 0, 0, 0, 0, 0, 0, 128, 128 }, new byte[] { 1, 1, 1, 255, 2, 2, 2, 255, 3, 3, 3, 255 } };
        var d = Dib.OnWhite(3, 2, y => lines[y]);
        Check(d.Length == 40 + 24, $"lines are filled up to four bytes ({d.Length})");
        Reads(d, "3x2: 10 20 30 255 255 255 127 127 255 1 1 1 2 2 2 3 3 3", "see-through parts are white, and the lines are in order");
    }

    // ───────────────────────── what is taken ─────────────────────────

    static void WhichForm()
    {
        byte[] red = Png(2, 2, Colors.Red), v5 = Dot(1, 1, 1, 0), dib = Dot(2, 2, 2, 0);
        Check(Taken(With(("PNG", red), (DibV5, v5), (Dib24, dib))) == "0 0 255 255", "the PNG comes first");
        Check(Taken(With(("image/png", red), (Dib24, dib))) == "0 0 255 255", "also under its other name");
        Check(Taken(With((Dib24, dib), (DibV5, v5))) == "1 1 1 255", "then the newer bitmap");
        Check(Taken(With((Dib24, dib))) == "2 2 2 255", "then the older one");
        Check(Taken(With(("PNG", Png(1, 1, Color.FromArgb(100, 7, 8, 9))), (Dib24, dib))) == "9 8 7 100", "a PNG keeps its transparency");
        Check(Taken(With((DibV5, Dot(9, 8, 7, 100)))) == "9 8 7 100", "so does a bitmap that has any");

        var windows = new DataObject();
        var bmp = BitmapSource.Create(1, 1, 96, 96, PixelFormats.Bgr32, null, new byte[] { 5, 6, 7, 0 }, 4);
        bmp.Freeze();
        windows.SetData(DataFormats.Bitmap, bmp, false);
        Check(Taken(windows) == "5 6 7 255", "last comes Windows' own bitmap: " + Taken(windows));
        var clear = BitmapSource.Create(1, 1, 96, 96, PixelFormats.Bgra32, null, new byte[] { 5, 6, 7, 0 }, 4);
        clear.Freeze();
        windows.SetData(DataFormats.Bitmap, clear, false);
        Check(Taken(windows) == "5 6 7 255", "which isn't invisible with every alpha at zero either: " + Taken(windows));

        var text = new DataObject();
        text.SetText("https://example.com/picture.png");
        text.SetData(DataFormats.Html, "<img src=\"https://example.com/picture.png\">");
        Check(Taken(text) == "nothing" && Taken(new DataObject()) == "nothing" && Taken((IDataObject)null) == "nothing", "an address or text is nothing to paste");
    }

    static void BadPictures()
    {
        byte[] dib = Dot(2, 2, 2, 0), png = Png(4, 4, Colors.Red);
        byte[] Sized(int width, int height)
        {
            var d = (byte[])png.Clone();
            for (int i = 0; i < 4; i++)
            {
                d[16 + i] = (byte)(width >> 24 - 8 * i);
                d[20 + i] = (byte)(height >> 24 - 8 * i);
            }
            return d;
        }
        var body = (byte[])png.Clone();
        for (int i = 33; i < body.Length; i++) body[i] = 0; // the header is right, and nothing after it
        foreach (var (bad, what) in new[] { (new byte[] { 1, 2, 3 }, "a few bytes"), (png.Take(30).ToArray(), "a cut-off PNG"), (body, "a PNG without its pixels"), (Sized(0, 5), "a PNG without a width") })
        {
            Check(Taken(With(("PNG", bad), (Dib24, dib))) == "2 2 2 255", $"after {what} the next form is used");
            string said = Taken(With(("PNG", bad)));
            Check(said.StartsWith("error: ") && said.Contains("damaged"), $"{what} by itself is said to be damaged: {said}");
        }
        // Never decoded: that would take gigabytes.
        long before = Process.GetCurrentProcess().PeakWorkingSet64;
        foreach (var huge in new[]
        {
            With(("PNG", Sized(60000, 60000))), With(("PNG", Sized(int.MaxValue, int.MaxValue))), With(("PNG", Sized(1, 70000))),
            With((Dib24, Bitmap(60000, 60000, 32, new byte[4]))), With((Dib24, Bitmap(60000, -60000, 1, new byte[4]))), With((DibV5, Bitmap(int.MaxValue, int.MinValue, 32, new byte[4], header: 124))),
        })
        {
            string said = Taken(huge);
            Check(said.StartsWith("error: ") && said.Contains("too big") && said.Contains("100 megapixels") && said.Contains("on a side"), "a huge picture is refused, with the limit: " + said);
        }
        long more = Process.GetCurrentProcess().PeakWorkingSet64 - before;
        Check(more < 200L << 20, $"and takes no memory ({more >> 20} MB)");
    }

    static void FilesOrPicture(string dir)
    {
        string text = Path.Combine(dir, "notes.txt"), image = Path.Combine(dir, "one.png");
        File.WriteAllText(text, "x");
        File.WriteAllBytes(image, Png(2, 2, Colors.Blue));
        DataObject Files(string file, bool picture)
        {
            var d = picture ? With(("PNG", Png(1, 1, Colors.Red))) : new DataObject();
            d.SetData(DataFormats.FileDrop, new[] { file }, false);
            return d;
        }
        Check(Taken(Files(image, false)) == "files" && Taken(Files(image, true)) == "files", "copied files come before a picture");
        Check(Taken(Files(Path.Combine(dir, "a.rulzgrid"), true)) == "files", "a grid file too");
        Check(Taken(Files(dir, true)) == "files", "and a folder with images");
        Check(Taken(Files(text, true)) == "0 0 255 255", "with nothing in them that can be used, the picture is taken");
        Check(Taken(Files(text, false)) == "files", "without a picture they go the usual way, which says what is wrong");
    }

    static void HeldClipboard()
    {
        const int CantOpen = unchecked((int)0x800401D0);
        var data = With(("PNG", Png(1, 1, Colors.Red)));
        int asked = 0;
        Check(Taken(() => ++asked < 4 ? throw new COMException("held", CantOpen) : data) == "0 0 255 255" && asked == 4, $"a clipboard that is held is asked again ({asked})");
        asked = 0;
        ClipboardImages.RetryMs = 300;
        string said = Taken(() => { asked++; throw new COMException("held", CantOpen); });
        Check(asked > 2 && said.Contains("another app is using the clipboard"), $"and in the end it says so: {said} ({asked})");
        Check(Taken(() => throw new ExternalException("odd")).Contains("odd"), "another failure is named");
        ClipboardImages.RetryMs = 5000;
    }

    // ───────────────────────── copying the grid ─────────────────────────

    static void CopiedSize()
    {
        long Size(double width, double height, double scale) => (long)Math.Max(1, Math.Round(width * scale)) * (long)Math.Max(1, Math.Round(height * scale));
        const long Most = 40000000;
        Check(ClipboardImages.FitScale(8000, 5000, 1) == 1, "exactly 40 megapixels is not scaled down");
        Check(ClipboardImages.FitScale(8001, 5000, 1) < 1, "one column more is");
        Check(ClipboardImages.FitScale(8001, 5000, 0.5) == 0.5 && ClipboardImages.FitScale(100, 100, 2) == 2, "a scale that fits stays");
        var random = new Random(2);
        string over = null, small = null;
        for (int n = 0; n < 20000; n++)
        {
            double w = Math.Exp(random.NextDouble() * 11) + random.NextDouble(), h = Math.Exp(random.NextDouble() * 11), at = random.NextDouble() * 2 + 0.01;
            double scale = ClipboardImages.FitScale(w, h, at);
            if (Size(w, h, scale) > Most) over = $"{w} x {h} at {at}";
            if (scale > at || (scale < at && Math.Min(w, h) * scale > 200 && Size(w, h, scale) < Most * 0.98)) small = $"{w} x {h} at {at}: {Size(w, h, scale)}";
        }
        Check(over == null, "never above 40 megapixels, rounding included: " + over);
        Check(small == null, "nor much below it: " + small);
        Check(Size(1e9, 3, ClipboardImages.FitScale(1e9, 3, 1)) <= Most, "nor for a strip a few pixels high");
    }

    static (GridSettings, List<ImageItem>) Grid(string dir, bool transparent)
    {
        string path = Path.Combine(dir, "blue.png");
        File.WriteAllBytes(path, Png(40, 30, Colors.Blue));
        var s = new GridSettings { Columns = 1, Padding = 10, ShowCaptions = false, ShowColLabels = false, ShowRowLabels = false, Transparent = transparent };
        s.Background = transparent ? Colors.Transparent : Colors.Black;
        return (s, new List<ImageItem> { ImageLoader.ReadInfo(path) });
    }

    static void CopiedGrid(string dir)
    {
        IDataObject got = null;
        int tries = 0;
        ClipboardImages.Write = d => { if (++tries < 3) throw new COMException("held", unchecked((int)0x800401D0)); got = d; };
        foreach (bool transparent in new[] { true, false })
        {
            var (s, items) = Grid(dir, transparent);
            (tries, got) = (0, null);
            var size = ClipboardImages.CopyGrid(s, items, 1, null, CancellationToken.None).GetAwaiter().GetResult();
            Check(got != null && tries == 3 && size == (60, 50), $"the grid is on the clipboard, though that was held at first: {size} after {tries}");
            if (got == null) continue;
            var png = Decode((Stream)got.GetData("PNG", false));
            var px = Pixels(png);
            Check(px.SequenceEqual(Pixels(Renderer.Render(s, items, 1, false, null))), "the PNG is the picture an export makes");
            Check(px[3] == (transparent ? 0 : 255), "a transparent background stays so: " + string.Join(" ", px.Take(4)));
            var plain = Dib.Read(((MemoryStream)got.GetData(DataFormats.Dib, false)).ToArray());
            int middle = (25 * 60 + 30) * 4;
            Check(plain.Width == 60 && plain.Height == 50 && !plain.HasAlpha, "the plain bitmap has the same size and no transparency");
            Check(plain.Pixels.Take(3).All(v => v == (transparent ? 255 : 0)) && plain.Pixels[middle] == 255 && plain.Pixels[middle + 1] == 0, "and is white where the grid is see-through");
        }
        ClipboardImages.Write = d => throw new COMException("held", unchecked((int)0x800401D0));
        ClipboardImages.RetryMs = 300;
        string said = null;
        var (s2, items2) = Grid(dir, false);
        try { ClipboardImages.CopyGrid(s2, items2, 1, null, CancellationToken.None).GetAwaiter().GetResult(); }
        catch (ClipboardException ex) { said = ex.Message; }
        ClipboardImages.RetryMs = 5000;
        Check(said != null && said.Contains("another app"), "a clipboard that stays held is said to be: " + said);
    }

    static void StoppedCopy(string dir)
    {
        bool wrote = false, stopped = false;
        ClipboardImages.Write = d => wrote = true;
        var cts = new CancellationTokenSource();
        var (s, items) = Grid(dir, false);
        // Stopped at the last moment: the picture is drawn, and on its way.
        try { ClipboardImages.CopyGrid(s, items, 1, m => { if (m.Contains("clipboard")) cts.Cancel(); }, cts.Token).GetAwaiter().GetResult(); }
        catch (OperationCanceledException) { stopped = true; }
        Check(stopped && !wrote, "a copy that is stopped leaves the clipboard alone");
    }

    // ───────────────────────── files ─────────────────────────

    static string SavePasted(byte[] png) => Renderer.RunSta(() => PastedPictures.Save(Decode(new MemoryStream(png)))).GetAwaiter().GetResult();

    static string Names(string folder) => !Directory.Exists(folder) ? "no folder"
        : string.Join(", ", new DirectoryInfo(folder).GetFileSystemInfos().Select(f => f.Name).OrderBy(n => n, StringComparer.Ordinal));

    static void PastedNames()
    {
        string folder = PastedPictures.Folder;
        PastedPictures.Now = () => new DateTime(2026, 12, 24, 14, 32, 5);
        const string Name = "Pasted 2026-12-24 14.32.05";
        Check(SavePasted(Png(1, 1, Colors.Red)) == Path.Combine(folder, Name + ".png"), "the name says when it was pasted: " + Names(folder));
        Directory.CreateDirectory(Path.Combine(folder, Name + " (2).png")); // a folder can have the name too
        File.WriteAllText(Path.Combine(folder, Name + " (3).png"), "someone's");
        Check(SavePasted(Png(1, 1, Colors.Lime)) == Path.Combine(folder, Name + " (4).png"), "a name that is taken is left alone: " + Names(folder));
        Check(File.ReadAllText(Path.Combine(folder, Name + " (3).png")) == "someone's" && Names(folder) == $"{Name} (2).png, {Name} (3).png, {Name} (4).png, {Name}.png",
            "nothing is replaced, and no temporary file stays: " + Names(folder));
        var culture = Thread.CurrentThread.CurrentCulture;
        string arabic = null;
        Renderer.RunSta(() =>
        {
            Thread.CurrentThread.CurrentCulture = new System.Globalization.CultureInfo("ar-SA");
            return arabic = PastedPictures.Save(Decode(new MemoryStream(Png(1, 1, Colors.Red))));
        }).GetAwaiter().GetResult();
        Check(arabic == Path.Combine(folder, Name + " (5).png"), "the date is written the same in every language: " + arabic);
        Directory.Delete(folder, true);

        // A picture that can't be written leaves nothing behind.
        File.WriteAllText(folder, "a file where the folder should be");
        bool failed = false;
        try { SavePasted(Png(1, 1, Colors.Red)); }
        catch (IOException) { failed = true; }
        Check(failed, "a folder that can't be made is an error");
        File.Delete(folder);
    }

    static void Transparency()
    {
        byte[] px = { 10, 20, 30, 0, 40, 50, 60, 1, 70, 80, 90, 128, 100, 110, 120, 255 };
        ClipboardImages.Read = () => With(("PNG", Png(2, 2, PixelFormats.Bgra32, px)));
        string path = Renderer.RunSta(() => PastedPictures.Save(ClipboardImages.Take(() => false).Picture)).GetAwaiter().GetResult();
        using (var fs = File.OpenRead(path)) Check(Pixels(Decode(fs)).SequenceEqual(px), "a pasted PNG has the same pixels in its file, see-through ones included");
        ClipboardImages.Read = () => With((Dib24, Dot(1, 2, 3, 0)));
        path = Renderer.RunSta(() => PastedPictures.Save(ClipboardImages.Take(() => false).Picture)).GetAwaiter().GetResult();
        using (var fs = File.OpenRead(path)) Check(Pixels(Decode(fs)).SequenceEqual(new byte[] { 1, 2, 3, 255 }), "a bitmap with every alpha at zero is a visible picture in its file");
        Directory.Delete(PastedPictures.Folder, true);
    }

    internal static Cell At(string path, bool refused = false) => Cell.New(new ImageRecord(path, Path.GetFileNameWithoutExtension(path), 1, 1, 1, refused: refused));

    static void CopiesForASave(string dir)
    {
        string home = Path.Combine(dir, "home"), file = Path.Combine(home, "my grid.rulzgrid"), pictures = Path.Combine(home, "my grid pictures");
        Directory.CreateDirectory(home);
        PastedPictures.Now = () => new DateTime(2026, 1, 2, 3, 4, 5);
        string plain = Path.Combine(dir, "plain.png");
        File.WriteAllBytes(plain, Png(1, 1, Colors.Red));
        var ordinary = new GridState(new[] { At(plain), Cell.Gap() }, new GridSettings());
        var none = PastedPictures.CopyFor(ordinary, file);
        Check(none.None && none.Of(ordinary) == ordinary && Names(home) == "", "without pasted pictures nothing changes and no folder is made");

        string one = SavePasted(Png(1, 1, Colors.Red)), two = SavePasted(Png(1, 1, Colors.Blue)), gone = SavePasted(Png(1, 1, Colors.Lime));
        string deeper = Path.Combine(PastedPictures.Folder, "deeper", "x.png");
        Directory.CreateDirectory(Path.GetDirectoryName(deeper));
        File.Copy(plain, deeper);
        File.Delete(gone);
        var grid = new GridState(new[] { At(one), At(plain), Cell.Gap(), At(two), At(one.ToUpperInvariant()), At(gone), At(deeper), At(two, refused: true) }, new GridSettings { Columns = 7 });
        string NewPath(string old) => Path.Combine(pictures, Path.GetFileName(old));
        var copies = PastedPictures.CopyFor(grid, file);
        var now = copies.Of(grid);
        Check(Names(pictures) == Path.GetFileName(two) + ", " + Path.GetFileName(one), "each pasted picture is copied once, beside the grid file: " + Names(pictures));
        Check(now.Cells[0].Image.Path == NewPath(one) && now.Cells[3].Image.Path == NewPath(two) && string.Equals(now.Cells[4].Image.Path, NewPath(one), StringComparison.OrdinalIgnoreCase), "and the grid uses the copies");
        Check(new[] { 1, 2, 5, 6, 7 }.All(i => now.Cells[i] == grid.Cells[i]), "everything else is as it was: an ordinary image, a gap, a missing picture, one in a folder inside, a refused one");
        Check(now.Cells.Select(c => c.Id).SequenceEqual(grid.Cells.Select(c => c.Id)) && now.CopySettings().Columns == 7, "the cells are the same places");
        Check(copies.Of(grid) == now && copies.Of(grid.Cells[0]) == now.Cells[0], "the same thing gives the same copy each time");
        Check(copies.Of(now) == now, "a grid that has the copies stays as it is");
        Check(File.Exists(one) && File.Exists(two), "the pasted pictures stay where they are");

        PastedPictures.CopyFile = (from, to) => throw new IOException("copied again");
        Check(PastedPictures.CopyFor(grid, file).Of(grid).Cells[0].Image.Path == NewPath(one), "a copy with the same content is used again");
        PastedPictures.CopyFile = (from, to) => File.Copy(from, to);
        File.WriteAllBytes(NewPath(one), Png(1, 1, Colors.Lime)); // somebody else's now
        byte[] theirs = File.ReadAllBytes(NewPath(one));
        string other = PastedPictures.CopyFor(grid, file).Of(grid).Cells[0].Image.Path;
        Check(other == Path.Combine(pictures, Path.GetFileNameWithoutExtension(one) + " (3).png") && File.ReadAllBytes(other).SequenceEqual(File.ReadAllBytes(one)), "beside another picture of that name it takes the first free one: " + other);
        Check(File.ReadAllBytes(NewPath(one)).SequenceEqual(theirs), "and leaves that picture alone");
        Directory.Delete(home, true);
        Directory.Delete(PastedPictures.Folder, true);
    }

    static void FailingCopies(string dir)
    {
        string home = Path.Combine(dir, "failing"), file = Path.Combine(home, "f.rulzgrid");
        Directory.CreateDirectory(home);
        string one = SavePasted(Png(1, 1, Colors.Red));
        var grid = new GridState(new[] { At(one) }, new GridSettings());
        PastedPictures.CopyFile = (from, to) => { File.WriteAllText(to, "half"); throw new IOException("the disk is full"); };
        string said = null;
        try { PastedPictures.CopyFor(grid, file); }
        catch (IOException ex) { said = ex.Message; }
        Check(said == "the disk is full" && Names(home) == "", $"a copy that fails says why and leaves nothing behind: {said}, {Names(home)}");
        PastedPictures.CopyFile = (from, to) => { File.Delete(from); throw new FileNotFoundException(); };
        Check(PastedPictures.CopyFor(grid, file).None && Names(home) == "", "one that goes missing just then is a missing image, not an error");
        PastedPictures.CopyFile = (from, to) => File.Copy(from, to);
        Directory.Delete(home, true);
        Directory.Delete(PastedPictures.Folder, true);
    }

    static void WhatCanGo(string dir)
    {
        string folder = PastedPictures.Folder;
        Check(PastedPictures.Sort(new ImageRecord[0]).free.Count == 0, "without the folder there is nothing to clear");
        PastedPictures.Now = () => new DateTime(2026, 5, 6, 7, 8, 9);
        string used = SavePasted(Png(1, 1, Colors.Red)), free = SavePasted(Png(1, 1, Colors.Red)), linked = SavePasted(Png(1, 1, Colors.Red));
        foreach (string foreign in new[] { "holiday.png", "Pasted.png", "Pasted 2026-05-06 07.08.09.jpg", "Pasted 2026-05-06 07.08.09 copy.png", "xPasted 2026-05-06 07.08.09.png", "Pasted 2026-05-06 07.08.09 ().png" })
            File.WriteAllText(Path.Combine(folder, foreign), "x");
        string inside = Path.Combine(folder, "more", "Pasted 2026-05-06 07.08.09.png");
        Directory.CreateDirectory(Path.GetDirectoryName(inside));
        File.WriteAllText(inside, "x");
        string link = Path.Combine(dir, "way in");
        using (var p = Process.Start(new ProcessStartInfo("cmd.exe", $"/c mklink /J \"{link}\" \"{folder}\"") { UseShellExecute = false, RedirectStandardOutput = true }))
        {
            p.StandardOutput.ReadToEnd();
            p.WaitForExit();
        }
        try
        {
            var inUse = new[] { At(used.ToUpperInvariant()).Image, At(Path.Combine(link, Path.GetFileName(linked))).Image, At(@"\\nowhere.invalid\s\" + Path.GetFileName(free), refused: true).Image };
            var (can, kept) = PastedPictures.Sort(inUse);
            Check(string.Join("|", can.Select(f => f.FullName)) == free, "only a picture that pasting made, that nothing uses, can go: " + string.Join("|", can.Select(f => f.Name)));
            Check(kept.Select(f => f.FullName).OrderBy(f => f).SequenceEqual(new[] { used, linked }.OrderBy(f => f)), "one that is used by another path is kept too: " + string.Join("|", kept.Select(f => f.Name)));
            PastedPictures.Folder = link;
            var through = PastedPictures.Sort(new ImageRecord[0]);
            Check(through.free.Count + through.used.Count == 0, "nothing is cleared through a link to another folder");
            PastedPictures.Folder = folder;

            using (new FileStream(free, FileMode.Open, FileAccess.Read, FileShare.Read)) Check(!PastedPictures.Delete(can[0]) && File.Exists(free), "a file that is held isn't deleted, and that is said");
            Check(PastedPictures.Delete(can[0]) && !File.Exists(free) && PastedPictures.Delete(can[0]), "once it is free it is; one that is gone already is no failure");
        }
        finally { Directory.Delete(link); } // the junction only
        Directory.Delete(folder, true);
    }
}
