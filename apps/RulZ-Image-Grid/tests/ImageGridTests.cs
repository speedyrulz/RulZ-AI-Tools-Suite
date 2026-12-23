// Tests for the parts of RulZ Image Grid that don't need a window: export layout, saving, loading, previews and
// background threads. Run with .\build.ps1 -Test (the release workflow does this before packaging).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static class ImageGridTests
{
    static int failures;

    static void Check(bool ok, string what)
    {
        if (!ok) { failures++; Console.WriteLine("FAIL: " + what); }
    }

    [STAThread]
    static int Main()
    {
        string dir = Path.Combine(Path.GetTempPath(), "RulZImageGridTests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            ExportLabelSpace();
            BackgroundSwitch();
            var files = MakeImages(dir, 7, 600, 400);
            Loading(dir, files);
            Saving(dir, files);
            Previews(files);
            BackgroundThreads(files);
            FindingImages(dir, files);
            RelativePaths(dir, files);
            IconFiles(dir);
            SavingKeepsOtherFiles(dir, files);
            MissingFiles(dir, files);
            Compositing(dir);
            LoadingAhead(dir, files);
            FullSizeCopies(dir, files);
            Formats();
            Framework();
            StoppingASave(dir, files);
            PreparingASave(dir, files);
            SourceImageAsTarget(dir, files);
            SettingsFile(dir);
            MemoryAfterASave(dir, files);
            WindowTests.Run(dir, files, Check); // last: it creates the WPF Application
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        Console.WriteLine(failures == 0 ? "All Image Grid tests passed." : failures + " Image Grid test(s) failed.");
        return failures == 0 ? 0 : 1;
    }

    // RULZ_BACKGROUND is on for 1, true, yes and on (any case, spaces ignored) and off for everything else.
    static void BackgroundSwitch()
    {
        foreach (var on in new[] { "1", "true", "TRUE", " yes ", "On" })
            Check(BackgroundMode.Parse(on), "RULZ_BACKGROUND '" + on + "' is on");
        foreach (var off in new[] { null, "", "0", "false", "no", "off", "2", "maybe" })
            Check(!BackgroundMode.Parse(off), "RULZ_BACKGROUND '" + off + "' is off");
    }

    static List<string> MakeImages(string dir, int n, int w, int h)
    {
        var files = new List<string>();
        for (int k = 1; k <= n; k++)
        {
            var px = new byte[w * h * 3];
            for (int i = 0; i < px.Length; i++) px[i] = (byte)(i * k);
            var enc = new JpegBitmapEncoder { QualityLevel = 85 };
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3)));
            string path = Path.Combine(dir, "img" + k + ".jpg");
            using (var fs = File.Create(path)) enc.Save(fs);
            files.Add(path);
        }
        return files;
    }

    // Label rows and columns with nothing typed take no space in the saved image; the editor keeps room for them.
    static void ExportLabelSpace()
    {
        var sizes = Enumerable.Repeat(new Size(400, 300), 5).ToList(); // 3 columns → 2 rows
        var s = new GridSettings { Columns = 3, Padding = 20 };

        var editor = GridLayout.Compute(s, sizes);
        Check(editor.ColHeaderH > 0 && editor.RowHeaderW > 0, "the editor keeps room for the label placeholders");

        var saved = GridLayout.Compute(s.ForExport(5), sizes);
        Check(saved.X0 == 20 && saved.Y0 == 20, "no labels typed: the saved image has no label space");
        Check(saved.Width == 3 * 400 + 4 * 20, "no labels typed: saved width is tiles plus padding");
        Check(saved.Height == 2 * (300 + saved.CaptionH) + 3 * 20, "no labels typed: saved height is tiles, captions plus padding");

        var col = s.Clone();
        col.ColLabels = new List<string> { "", "B" };
        var c = GridLayout.Compute(col.ForExport(5), sizes);
        Check(c.ColHeaderH > 0 && c.RowHeaderW == 0, "one column label typed: column labels kept, empty row labels dropped");

        var past = s.Clone();
        past.ColLabels = new List<string> { "", "", "", "D" }; // a fourth label with three columns
        past.RowLabels = new List<string> { "", "  ", "C" };   // whitespace, then a label for a third row that doesn't exist
        var p = GridLayout.Compute(past.ForExport(5), sizes);
        Check(p.ColHeaderH == 0 && p.RowHeaderW == 0, "labels past the grid's end or only spaces don't count");

        var hidden = s.Clone();
        hidden.ShowColLabels = false;
        hidden.ColLabels = new List<string> { "A" };
        Check(!hidden.ForExport(5).ShowColLabels, "a label set switched off stays off");

        s.ForExport(5);
        Check(s.ShowColLabels && s.ShowRowLabels, "ForExport leaves the editor's settings alone");
    }

    static void Loading(string dir, List<string> files)
    {
        string broken = Path.Combine(dir, "broken.jpg");
        File.WriteAllBytes(broken, new byte[] { 1, 2, 3, 4, 5 });
        var input = files.AsEnumerable().Reverse().ToList();
        input.Insert(3, broken);

        int calls = 0, highest = 0;
        var result = ImageLoader.ReadInfoMany(input, n =>
        {
            Interlocked.Increment(ref calls);
            int seen;
            while ((seen = Volatile.Read(ref highest)) < n && Interlocked.CompareExchange(ref highest, n, seen) != seen) { }
        }).Result;

        Check(result.ok.Select(i => i.Path).SequenceEqual(input.Where(f => f != broken)), "loaded images keep the order they were given in");
        Check(result.failed.Count == 1 && result.failed[0].StartsWith("broken.jpg: "), "an unreadable file is reported by name");
        Check(calls == input.Count && highest == input.Count, "progress is reported once per file, up to the total");

        var it = result.ok[0];
        Check(it.PixelW == 600 && it.PixelH == 400 && it.Name == "img7", "size and name are read");
        Check(Math.Max(it.Thumb.PixelWidth, it.Thumb.PixelHeight) == ImageLoader.ThumbSide, "the in-memory preview is ThumbSide on its long side");
        Check(it.Thumb.IsFrozen, "the preview can be used from any thread");
        File.Delete(broken);
    }

    static void Saving(string dir, List<string> files)
    {
        var items = files.Take(2).Select(ImageLoader.ReadInfo).ToList();
        var bmp = Renderer.Render(new GridSettings().ForExport(items.Count), items, 0.5, false, null);
        string target = Path.Combine(dir, "grid.png");

        Renderer.Save(bmp, target, false, 90, false);
        Check(File.Exists(target) && !File.Exists(target + ".tmp"), "a new file is saved with no .tmp left behind");
        Check(Decode(target).PixelWidth == bmp.PixelWidth, "the saved PNG has the rendered size");

        Renderer.Save(bmp, target, true, 90, false); // JPG data over the existing file
        Check(!File.Exists(target + ".tmp") && Decode(target).PixelHeight == bmp.PixelHeight, "an existing file is replaced");

        long before = new FileInfo(target).Length;
        File.SetAttributes(target, FileAttributes.ReadOnly);
        bool threw = false;
        try { Renderer.Save(bmp, target, false, 90, false); }
        catch (UnauthorizedAccessException) { threw = true; }
        catch (IOException) { threw = true; }
        File.SetAttributes(target, FileAttributes.Normal);
        Check(threw, "saving over a read-only file reports an error");
        Check(new FileInfo(target).Length == before, "a failed save leaves the old file as it was");
        Check(!File.Exists(target + ".tmp"), "a failed save leaves no .tmp behind");
    }

    static BitmapSource Decode(string path)
    {
        using (var fs = File.OpenRead(path))
            return BitmapDecoder.Create(fs, BitmapCreateOptions.None, BitmapCacheOption.OnLoad).Frames[0];
    }

    static void Previews(List<string> files)
    {
        var items = files.Select(ImageLoader.ReadInfo).ToList();
        var s = new GridSettings();
        var fromDisk = Renderer.Render(s, items, 0.2, false, null);
        var fromThumbs = Renderer.Render(s, items, 0.2, false, null, useThumbs: true);
        Check(fromThumbs.PixelWidth == fromDisk.PixelWidth && fromThumbs.PixelHeight == fromDisk.PixelHeight,
            "a preview drawn from the in-memory previews has the same size");

        // An image no bigger than its in-memory preview is never read again for the preview, even where it is enlarged.
        string small = Solid(Path.GetDirectoryName(files[0]), "small.png", 100, 100, Colors.Red);
        string large = Solid(Path.GetDirectoryName(files[0]), "large.png", 400, 400, Colors.Green);
        var two = new[] { small, large }.Select(ImageLoader.ReadInfo).ToList();
        Solid(Path.GetDirectoryName(files[0]), "small.png", 100, 100, Colors.Blue); // shows whether the file is read again
        var px = new byte[4];
        Renderer.Render(new GridSettings { Columns = 2, Padding = 0, ShowColLabels = false, ShowRowLabels = false }, two, 1, false, null, useThumbs: true)
            .CopyPixels(new Int32Rect(200, 200, 1, 1), px, 4, 0);
        Check(px[2] == 255 && px[0] == 0, "an enlarged small image in the preview comes from memory, not from its file");
        File.Delete(small);
        File.Delete(large);

        var cts = new CancellationTokenSource();
        cts.Cancel();
        bool cancelled = false;
        try { Renderer.Render(s, items, 0.2, false, null, cancel: cts.Token); }
        catch (OperationCanceledException) { cancelled = true; }
        Check(cancelled, "a cancelled render stops");
    }

    // Each background render used to leave its thread's WPF dispatcher behind: about a dozen handles per call.
    static void BackgroundThreads(List<string> files)
    {
        var items = files.Take(3).Select(ImageLoader.ReadInfo).ToList();
        var s = new GridSettings();
        Func<BitmapSource> work = () => Renderer.Render(s, items, 0.1, false, null, useThumbs: true);
        for (int i = 0; i < 5; i++) Renderer.RunSta(work).Wait(); // warm up
        int Handles()
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            Thread.Sleep(100);
            var p = Process.GetCurrentProcess();
            p.Refresh();
            return p.HandleCount;
        }
        int before = Handles();
        for (int i = 0; i < 60; i++) Renderer.RunSta(work).Wait();
        int grew = Handles() - before;
        Check(grew < 40, $"60 background renders don't leak handles (grew by {grew})");
    }

    // Dropped folders add their images in name order; paths that are gone are skipped.
    static void FindingImages(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "folder");
        Directory.CreateDirectory(Path.Combine(folder, "sub"));
        File.Copy(files[0], Path.Combine(folder, "img10.jpg"));
        File.Copy(files[1], Path.Combine(folder, "img2.jpg"));
        File.Copy(files[2], Path.Combine(folder, "sub", "img1.jpg"));
        File.WriteAllText(Path.Combine(folder, "notes.txt"), "not an image");
        var found = ImageLoader.FindImages(new[] { folder, Path.Combine(dir, "gone.jpg"), files[3] });
        var names = found.files.Select(Path.GetFileName).ToList();
        Check(names.SequenceEqual(new[] { "img2.jpg", "img10.jpg", Path.GetFileName(files[3]) }),
            "a folder adds its own images in name order, then the loose files: " + string.Join(", ", names));
        Check(found.failed.Count == 1 && found.failed[0].Contains("gone.jpg"), "a path that can't be found is reported, the rest still added");
        Directory.Delete(folder, true);
    }

    // Paths given on the command line can be relative. A file dialog changes the working folder, so they are kept in full:
    // otherwise the export can't find the image, or doesn't notice it is about to be saved over.
    static void RelativePaths(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "relative"), old = Environment.CurrentDirectory;
        Directory.CreateDirectory(folder);
        File.Copy(files[0], Path.Combine(folder, "r.jpg"));
        try
        {
            Environment.CurrentDirectory = dir;
            var found = ImageLoader.FindImages(new[] { Path.Combine("relative", "r.jpg"), "relative" }).files;
            Check(found.Count == 2 && found.All(f => string.Equals(f, Path.Combine(folder, "r.jpg"), StringComparison.OrdinalIgnoreCase)),
                "relative files and folders are added by their full path: " + string.Join(", ", found));
        }
        finally { Environment.CurrentDirectory = old; }
        Directory.Delete(folder, true);
    }

    // An icon file holds one picture in several sizes, often the smallest first: the largest is the one to show.
    static void IconFiles(string dir)
    {
        // One size, the classic way: a bitmap header (twice the height, for the mask), 32-bit pixels, an empty mask.
        byte[] Entry(int side, Color c)
        {
            using (var ms = new MemoryStream())
            using (var w = new BinaryWriter(ms))
            {
                w.Write(40); w.Write(side); w.Write(side * 2); w.Write((short)1); w.Write((short)32);
                for (int i = 0; i < 6; i++) w.Write(0);
                for (int i = 0; i < side * side; i++) { w.Write(c.B); w.Write(c.G); w.Write(c.R); w.Write((byte)255); }
                w.Write(new byte[(side + 31) / 32 * 4 * side]);
                w.Flush();
                return ms.ToArray();
            }
        }
        byte[] small = Entry(16, Colors.Red), large = Entry(64, Colors.Blue);
        string path = Path.Combine(dir, "two.ico");
        using (var w = new BinaryWriter(File.Create(path)))
        {
            w.Write((short)0); w.Write((short)1); w.Write((short)2);
            int offset = 6 + 2 * 16;
            foreach (var (side, data) in new[] { (16, small), (64, large) })
            {
                w.Write((byte)side); w.Write((byte)side); w.Write((short)0); w.Write((short)1); w.Write((short)32);
                w.Write(data.Length); w.Write(offset);
                offset += data.Length;
            }
            w.Write(small); w.Write(large);
        }
        var it = ImageLoader.ReadInfo(path);
        Check(it.PixelW == 64 && it.PixelH == 64, $"an icon file is added at its largest size ({it.PixelW} x {it.PixelH})");
        foreach (var bmp in new[] { it.Thumb, ImageLoader.Load(path, 1, 0), ImageLoader.Load(path, 1, 20) })
        {
            var px = new byte[4];
            new FormatConvertedBitmap(bmp, PixelFormats.Bgra32, null, 0).CopyPixels(new Int32Rect(5, 5, 1, 1), px, 4, 0);
            Check(px[0] == 255 && px[2] == 0 && bmp.IsFrozen, "and its largest picture is the one loaded");
        }
        File.Delete(path);
    }

    // The temporary file a save writes first can't clash with the user's own files, and nothing is left behind.
    static void SavingKeepsOtherFiles(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "save");
        Directory.CreateDirectory(folder);
        var items = files.Take(2).Select(ImageLoader.ReadInfo).ToList();
        var bmp = Renderer.Render(new GridSettings().ForExport(items.Count), items, 0.25, false, null);
        string target = Path.Combine(folder, "grid.png");
        File.WriteAllText(target + ".tmp", "keep me");
        Renderer.Save(bmp, target, false, 90, false); // new file
        Renderer.Save(bmp, target, true, 90, false);  // replacing it
        Check(File.ReadAllText(target + ".tmp") == "keep me", "saving leaves a file named like the old temporary file alone");
        var left = Directory.GetFiles(folder).Select(Path.GetFileName).OrderBy(n => n).ToList();
        Check(left.SequenceEqual(new[] { "grid.png", "grid.png.tmp" }), "no temporary or backup files are left: " + string.Join(", ", left));

        // Open in another program that doesn't let it be replaced: File.Replace fails, and so does the swap by hand.
        long before = new FileInfo(target).Length;
        bool threw = false;
        using (new FileStream(target, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            try { Renderer.Save(bmp, target, false, 90, false); }
            catch (IOException) { threw = true; }
            catch (UnauthorizedAccessException) { threw = true; }
        }
        Check(threw, "saving over a file another program has open reports an error");
        Check(new FileInfo(target).Length == before, "that file is left as it was");
        left = Directory.GetFiles(folder).Select(Path.GetFileName).OrderBy(n => n).ToList();
        Check(left.SequenceEqual(new[] { "grid.png", "grid.png.tmp" }), "and nothing is left behind: " + string.Join(", ", left));

        // A read-only file is refused, never quietly replaced (renaming it aside would work, so this guards the swap).
        var original = File.ReadAllBytes(target);
        File.SetAttributes(target, FileAttributes.ReadOnly);
        threw = false;
        try { Renderer.Save(bmp, target, false, 90, false); }
        catch (IOException) { threw = true; }
        catch (UnauthorizedAccessException) { threw = true; }
        finally { File.SetAttributes(target, FileAttributes.Normal); }
        Check(threw, "saving over a read-only file reports an error");
        Check(File.ReadAllBytes(target).SequenceEqual(original), "and leaves it unchanged");
        left = Directory.GetFiles(folder).Select(Path.GetFileName).OrderBy(n => n).ToList();
        Check(left.SequenceEqual(new[] { "grid.png", "grid.png.tmp" }), "with nothing left behind: " + string.Join(", ", left));
        Directory.Delete(folder, true);
    }

    // An image moved or deleted after it was added: the preview falls back to its in-memory copy, the export says which.
    static void MissingFiles(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "missing");
        Directory.CreateDirectory(folder);
        var copies = files.Take(2).Select((f, k) => { var p = Path.Combine(folder, "m" + k + ".jpg"); File.Copy(f, p); return p; }).ToList();
        var items = copies.Select(ImageLoader.ReadInfo).ToList();
        File.Delete(copies[1]);
        var s = new GridSettings().ForExport(items.Count);

        string message = null;
        try { Renderer.Render(s, items, 1.0, false, null); }
        catch (IOException ex) { message = ex.Message; }
        Check(message != null && message.Contains("m1.jpg"), "exporting with a missing image names it: " + (message ?? "no error"));

        BitmapSource preview = null;
        try { preview = Renderer.Render(s, items, 1.0, false, null, useThumbs: true); } catch (Exception) { }
        Check(preview != null, "the preview of a grid with a missing image still renders (from the in-memory copy)");
        Directory.Delete(folder, true);
    }

    // Tiles are drawn into the output one at a time: the background mustn't cover them, labels and names still show.
    static void Compositing(string dir)
    {
        string red = Solid(dir, "red.png", 200, 100, Colors.Red), blue = Solid(dir, "blue.png", 200, 100, Colors.Blue);
        var items = new[] { red, blue }.Select(ImageLoader.ReadInfo).ToList();
        var s = new GridSettings { Columns = 2, Padding = 20, ColLabels = new List<string> { "Label" } }.ForExport(items.Count);
        var bmp = Renderer.Render(s, items, 1.0, false, null);
        var layout = GridLayout.Compute(s, items.Select(i => new Size(i.PixelW, i.PixelH)).ToList());

        Color At(double x, double y)
        {
            var px = new byte[4];
            bmp.CopyPixels(new Int32Rect((int)x, (int)y, 1, 1), px, 4, 0);
            return Color.FromArgb(px[3], px[2], px[1], px[0]);
        }
        var r0 = layout.ImageRect(0, 200, 100);
        var r1 = layout.ImageRect(1, 200, 100);
        Check(At(r0.X + r0.Width / 2, r0.Y + r0.Height / 2) == Colors.Red, "the first tile shows its image");
        Check(At(r1.X + r1.Width / 2, r1.Y + r1.Height / 2) == Colors.Blue, "the second tile shows its image");
        Check(At(layout.P / 2, layout.Height / 2) == Colors.White, "the padding is the background color");

        bool Dark(Rect r)
        {
            for (int y = (int)r.Top; y < (int)r.Bottom; y++)
                for (int x = (int)r.Left; x < (int)r.Right; x++)
                    if (At(x, y).R < 100) return true;
            return false;
        }
        Check(Dark(layout.ColHeaderRect(0)), "the column label is drawn");
        Check(Dark(layout.CaptionRect(0)), "the file name is drawn");
    }

    // A render loads its images on a few threads: in order, only a little ahead, and stopping with the render.
    static void LoadingAhead(string dir, List<string> files)
    {
        var item = ImageLoader.ReadInfo(files[0]);
        var bmp = item.Thumb;
        List<Renderer.LoadAhead.Job> Jobs(int n, int width = 100) =>
            Enumerable.Range(0, n).Select(i => new Renderer.LoadAhead.Job(i, item, width)).ToList();
        bool Within(Action a) { var t = new Thread(() => a()) { IsBackground = true }; t.Start(); return t.Join(20000); }

        int started = 0, running = 0, most = 0, furthest = 0, taken = 0;
        var results = new BitmapSource[30];
        var given = new BitmapSource[30];
        for (int i = 0; i < 30; i++) { given[i] = BitmapSource.Create(1, 1, 96, 96, PixelFormats.Gray8, null, new byte[] { (byte)i }, 1); given[i].Freeze(); }
        var gate = new object();
        bool done = Within(() =>
        {
            using (var a = new Renderer.LoadAhead(Jobs(30), j =>
            {
                lock (gate) { started++; most = Math.Max(most, ++running); furthest = Math.Max(furthest, j.Index - taken); }
                Thread.Sleep((j.Index * 7) % 11); // finish out of order
                lock (gate) running--;
                return given[j.Index];
            }, default))
                for (int i = 0; i < 30; i++) { results[i] = a.Take(i); lock (gate) taken = i + 1; }
        });
        Check(done && results.SequenceEqual(given) && started == 30, "images loaded ahead arrive in order, each loaded once");
        Check(most <= 4 && (most > 1 || Environment.ProcessorCount == 1), $"on a few threads at once ({most})");
        Check(furthest <= 6, $"and never far ahead of the drawing ({furthest})");

        // Images too big to keep several of: one at a time, but it never waits for ever.
        var huge = new ImageItem { Path = item.Path, PixelW = 12000, PixelH = 12000 }; // 549 MB each
        most = running = 0;
        done = Within(() =>
        {
            using (var a = new Renderer.LoadAhead(Enumerable.Range(0, 5).Select(i => new Renderer.LoadAhead.Job(i, huge, 0)).ToList(), j =>
            {
                lock (gate) most = Math.Max(most, ++running);
                Thread.Sleep(20);
                return bmp;
            }, default))
                for (int i = 0; i < 5; i++) { a.Take(i); lock (gate) running--; }
        });
        Check(done && most <= 2, $"images over the memory limit are not loaded ahead of each other ({most} at once)");

        // An error comes out at its own image, as itself, and nothing past it is started for long.
        string error = null;
        started = 0;
        int before = 0;
        done = Within(() =>
        {
            using (var a = new Renderer.LoadAhead(Jobs(200), j =>
            {
                Interlocked.Increment(ref started);
                if (j.Index >= 5) throw new IOException("image " + j.Index);
                return bmp;
            }, default))
                try { for (int i = 0; i < 200; i++) { a.Take(i); before++; } }
                catch (IOException ex) { error = ex.Message; }
        });
        Check(done && error == "image 5" && before == 5 && started < 20, $"the first image that can't be read stops the render ({error}, {before} before it, {started} started)");

        // A stop wakes a render that is waiting, and Dispose waits for the load under way.
        var cts = new CancellationTokenSource();
        bool stopped = false;
        int inside = 0, left = -1;
        done = Within(() =>
        {
            try
            {
                using (var a = new Renderer.LoadAhead(Jobs(10), j =>
                {
                    Interlocked.Increment(ref inside);
                    Thread.Sleep(200);
                    cts.Cancel();
                    Thread.Sleep(200);
                    Interlocked.Decrement(ref inside);
                    return bmp;
                }, cts.Token))
                    for (int i = 0; i < 10; i++) a.Take(i);
            }
            catch (OperationCanceledException) { stopped = true; }
            left = Volatile.Read(ref inside);
        });
        Check(done && stopped && left == 0, $"a stopped render ends with no load still running ({left})");

        // Many different images: every tile is the one that belongs there.
        var solid = Enumerable.Range(0, 12).Select(i => Solid(dir, "tile" + i + ".png", 60 + i, 40, Color.FromRgb((byte)(i * 20), 10, 200))).ToList();
        var tiles = solid.Select(ImageLoader.ReadInfo).ToList();
        var s = new GridSettings { Columns = 5, ShowCaptions = false };
        var grid = Renderer.Render(s, tiles, 1, false, null);
        var layout = GridLayout.Compute(s, tiles);
        bool right = true;
        for (int i = 0; i < tiles.Count; i++)
        {
            var r = layout.ImageRect(i, tiles[i].PixelW, tiles[i].PixelH);
            var px = new byte[4];
            grid.CopyPixels(new Int32Rect((int)(r.X + r.Width / 2), (int)(r.Y + r.Height / 2), 1, 1), px, 4, 0);
            right &= px[2] == i * 20;
        }
        Check(right, "every tile of a render shows its own image");
        foreach (var f in solid) File.Delete(f); // fails if a render left one open
    }

    // Tiles drawn at their own size are copied instead of filtered: the picture must be the same to the last bit.
    static void FullSizeCopies(string dir, List<string> files)
    {
        var rnd = new Random(3);
        var paths = new List<string>();
        foreach (var (w, h, alpha) in new[] { (301, 200, true), (301, 200, false), (150, 199, true), (77, 31, false) })
        {
            var f = alpha ? PixelFormats.Bgra32 : PixelFormats.Bgr24;
            int stride = w * f.BitsPerPixel / 8;
            var px = new byte[stride * h];
            rnd.NextBytes(px);
            var enc = new PngBitmapEncoder();
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 72, 72, f, null, px, stride)));
            paths.Add(Path.Combine(dir, "noise" + paths.Count + ".png"));
            using (var fs = File.Create(paths.Last())) enc.Save(fs);
        }
        var items = paths.Concat(files.Take(2)).Select(ImageLoader.ReadInfo).ToList();
        foreach (var it in items.Take(1).ToList()) // a rotated one too
            items.Add(new ImageItem { Path = it.Path, Name = "turned", PixelW = it.PixelH, PixelH = it.PixelW, Orientation = 6, Thumb = it.Thumb });
        foreach (bool upscale in new[] { false, true })
            foreach (bool transparent in new[] { false, true })
            {
                var s = new GridSettings { Columns = 3, Padding = 7, Upscale = upscale, Transparent = transparent, RowLabels = new List<string> { "row" } };
                byte[] Pixels(bool copy)
                {
                    Renderer.CopyAtFullSize = copy;
                    try
                    {
                        var b = Renderer.Render(s, items, 1, false, null);
                        var px = new byte[b.PixelWidth * 4 * b.PixelHeight];
                        b.CopyPixels(px, b.PixelWidth * 4, 0);
                        return px;
                    }
                    finally { Renderer.CopyAtFullSize = true; }
                }
                Check(Pixels(true).SequenceEqual(Pixels(false)), $"tiles copied at 100% are the same as filtered ones (enlarge {upscale}, transparent {transparent})");
            }
        foreach (var f in paths) File.Delete(f);
    }

    static string Solid(string dir, string name, int w, int h, Color c)
    {
        var px = new byte[w * h * 3];
        for (int i = 0; i < px.Length; i += 3) { px[i] = c.B; px[i + 1] = c.G; px[i + 2] = c.R; }
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3)));
        string path = Path.Combine(dir, name);
        using (var fs = File.Create(path)) enc.Save(fs);
        return path;
    }

    static void Formats()
    {
        Check(ExportWindow.FormatOf(@"C:\a\grid.PNG") == false && ExportWindow.FormatOf("grid.jpeg") == true
              && ExportWindow.FormatOf("grid.bmp") == null, "the typed file name decides PNG or JPG");

        bool Encodes(int w)
        {
            try
            {
                var enc = new JpegBitmapEncoder();
                enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, 1, 96, 96, PixelFormats.Bgr24, null, new byte[w * 3], w * 3)));
                using (var ms = new MemoryStream()) enc.Save(ms);
                return true;
            }
            catch (ArgumentException) { return false; }
        }
        Check(Encodes(ExportWindow.JpegMaxSide), "a JPG as wide as the export allows can be saved");
        Check(!Encodes(ExportWindow.JpegMaxSide + 1), "the JPG limit is the encoder's real limit");
    }

    static List<string> Names(string folder) => Directory.GetFiles(folder).Select(Path.GetFileName).OrderBy(n => n).ToList();

    // A save can be stopped: nothing new at the target, the old file untouched, no temporary files left.
    static void StoppingASave(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "stop");
        Directory.CreateDirectory(folder);
        var items = files.Take(2).Select(ImageLoader.ReadInfo).ToList();
        var bmp = Renderer.Render(new GridSettings().ForExport(items.Count), items, 0.25, false, null);
        string target = Path.Combine(folder, "grid.png");
        Renderer.Save(bmp, target, false, 90, false);
        var original = File.ReadAllBytes(target);

        bool Stops(Action<CancellationTokenSource> save, Action<CancellationTokenSource> arm = null)
        {
            var cts = new CancellationTokenSource();
            arm?.Invoke(cts);
            try { save(cts); }
            catch (OperationCanceledException) { return true; }
            finally { Renderer.EncodeWriteHook = null; }
            return false;
        }

        Check(Stops(c => Renderer.Save(bmp, target, false, 90, false, c.Token), c => c.Cancel()), "a save with a stop already asked for throws OperationCanceledException");
        Check(File.ReadAllBytes(target).SequenceEqual(original), "a stopped save leaves the old file byte for byte as it was");
        Check(Names(folder).SequenceEqual(new[] { "grid.png" }), "a stopped save leaves no other files: " + string.Join(", ", Names(folder)));

        int writes = 0;
        Check(Stops(c => Renderer.Save(bmp, target, true, 90, false, c.Token),
                    c => Renderer.EncodeWriteHook = () => { writes++; c.Cancel(); }), "a save stopped while it is encoding throws OperationCanceledException");
        Check(writes > 0, "the stop really came during the encode");
        Check(File.ReadAllBytes(target).SequenceEqual(original), "a save stopped mid-encode leaves the old file as it was");
        Check(Names(folder).SequenceEqual(new[] { "grid.png" }), "a save stopped mid-encode leaves no other files: " + string.Join(", ", Names(folder)));

        string fresh = Path.Combine(folder, "new.png");
        writes = 0;
        Check(Stops(c => Renderer.Save(bmp, fresh, false, 90, false, c.Token),
                    c => Renderer.EncodeWriteHook = () => { writes++; c.Cancel(); }), "a new file's save can be stopped mid-encode");
        Check(!File.Exists(fresh) && Names(folder).SequenceEqual(new[] { "grid.png" }), "a stopped save of a new file leaves nothing: " + string.Join(", ", Names(folder)));

        Renderer.Save(bmp, target, false, 90, false, new CancellationTokenSource().Token); // a token not cancelled changes nothing
        Check(Decode(target).PixelWidth == bmp.PixelWidth && Names(folder).SequenceEqual(new[] { "grid.png" }), "a save with a live token still works");
        Directory.Delete(folder, true);
    }

    // The target folder is checked before the render, not after it.
    static void PreparingASave(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "prepare");
        Directory.CreateDirectory(folder);
        string gone = Path.Combine(dir, "no such folder", "grid.png");
        bool threw = false;
        try { Renderer.Prepare(gone).Dispose(); }
        catch (IOException ex) { threw = ex.Message.Contains("grid.png"); }
        Check(threw, "preparing a save into a folder that doesn't exist fails at once, naming the file");

        string target = Path.Combine(folder, "grid.png");
        var items = files.Take(2).Select(ImageLoader.ReadInfo).ToList();
        using (var pending = Renderer.Prepare(target))
        {
            Check(Names(folder).Count == 1 && !File.Exists(target), "preparing creates only the temporary file");
            var bmp = Renderer.Render(new GridSettings().ForExport(items.Count), items, 0.25, false, null);
            pending.Complete(bmp, false, 90, false);
        }
        Check(Names(folder).SequenceEqual(new[] { "grid.png" }) && Decode(target).PixelWidth > 0, "a prepared save completes into the target and leaves nothing else");

        using (Renderer.Prepare(target)) { }
        Check(Names(folder).SequenceEqual(new[] { "grid.png" }), "a prepared save that is dropped removes its temporary file and leaves the target");
        Directory.Delete(folder, true);
    }

    // Saving over one of the grid's own images is refused.
    static void SourceImageAsTarget(string dir, List<string> files)
    {
        var items = files.Take(3).Select(ImageLoader.ReadInfo).ToList();
        string first = files[0], folder = Path.GetDirectoryName(first);
        Check(ExportWindow.IsSourceImage(first, items), "the exact path of a source image is found");
        Check(ExportWindow.IsSourceImage(first.ToUpperInvariant(), items), "a source image is found whatever the case");
        Check(ExportWindow.IsSourceImage(Path.Combine(folder, "sub", "..", Path.GetFileName(first)), items), "a source image is found through a .. path");
        Check(!ExportWindow.IsSourceImage(Path.Combine(folder, "other.png"), items), "a file next to a source image is not a match");
        Check(!ExportWindow.IsSourceImage(files[5], items), "an image that is not in the grid is not a match");
        Check(!ExportWindow.IsSourceImage("a|b<c>.png", items), "an invalid path is not a match");
    }

    // The finished picture's memory is given back after a save, not whenever the idle app next collects garbage.
    static void MemoryAfterASave(string dir, List<string> files)
    {
        long Now() { var p = Process.GetCurrentProcess(); p.Refresh(); return p.PrivateMemorySize64 >> 20; }
        var items = files.Take(4).Select(ImageLoader.ReadInfo).ToList();
        var s = new GridSettings { Columns = 2 }.ForExport(items.Count);
        string target = Path.Combine(dir, "memory.jpg");
        Renderer.Export(s, items, target, 0.2, true, 90, false, null).Wait(); // warm up
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long before = Now(), left = 0;
        for (int round = 0; round < 3; round++)
        {
            Renderer.Export(s, items, target, 6, true, 90, false, null).Wait(); // a picture of about 150 MB
            for (int i = 0; i < 40 && (left = Now() - before) > 60; i++) Thread.Sleep(50);
            Check(left <= 60, $"save {round + 1} gives its picture's memory back ({left} MB kept)");
        }
        Check(Decode(target).PixelWidth == (int)Math.Round(GridLayout.Compute(s, items).Width * 6), "and the picture is saved");
        File.Delete(target);
    }

    // settings.ini is replaced as a whole file, never written in place.
    static void SettingsFile(string dir)
    {
        string folder = Path.Combine(dir, "ini");
        Directory.CreateDirectory(folder);
        string file = Path.Combine(folder, "settings.ini");
        var s = new Settings();
        s.Set("theme", "dark");
        s.Set("size", 5);
        s.SaveTo(file);
        var bytes = File.ReadAllBytes(file);
        Check(File.ReadAllLines(file).SequenceEqual(new[] { "theme=dark", "size=5" }), "the settings file holds what was set");
        Check(bytes.Length > 0 && bytes[0] == (byte)'t', "the settings file has no byte order mark");
        Check(Names(folder).SequenceEqual(new[] { "settings.ini" }), "saving settings the first time leaves no temporary file: " + string.Join(", ", Names(folder)));

        s.Set("theme", "light");
        s.SaveTo(file);
        Check(File.ReadAllLines(file).SequenceEqual(new[] { "theme=light", "size=5" }), "saving again replaces the file's content");
        Check(Names(folder).SequenceEqual(new[] { "settings.ini" }), "replacing the settings file leaves no temporary or backup file: " + string.Join(", ", Names(folder)));

        // A failed swap (the file is held open by another program) leaves the old file whole and no temporary file.
        bool threw = false;
        using (new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            try { s.Set("theme", "dark"); s.SaveTo(file); }
            catch (IOException) { threw = true; }
            catch (UnauthorizedAccessException) { threw = true; }
        }
        Check(threw, "saving over a settings file another program holds open fails");
        Check(File.ReadAllLines(file).SequenceEqual(new[] { "theme=light", "size=5" }), "a failed settings save leaves the old file whole");
        Check(Names(folder).SequenceEqual(new[] { "settings.ini" }), "a failed settings save leaves no temporary file: " + string.Join(", ", Names(folder)));
        Directory.Delete(folder, true);
    }

    // Without TargetFrameworkAttribute .NET falls back to pre-4.6.2 behaviour (no per-monitor DPI, no long paths).
    static void Framework()
    {
        Check((AppDomain.CurrentDomain.SetupInformation.TargetFrameworkName ?? "").Contains("v4.8"), "the app targets .NET Framework 4.8");
        Check(!(AppContext.TryGetSwitch("Switch.System.IO.UseLegacyPathHandling", out bool legacy) && legacy), "long paths are not blocked by legacy path handling");
    }
}
