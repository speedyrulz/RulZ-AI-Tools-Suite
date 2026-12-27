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
        // Keep the tests away from the user's real settings and pasted pictures, which some of them would delete. Before
        // anything else, as the app asks for the folder only once, the first time it needs it.
        Environment.SetEnvironmentVariable("RULZ_IMAGEGRID_DATA", Path.Combine(dir, "settings"));
        if (!AwayFromRealSettings(dir)) return 1;
        try
        {
            PinTests.Run(dir, Check);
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
            Formats();
            Framework();
            StoppingASave(dir, files);
            PreparingASave(dir, files);
            SourceImageAsTarget(dir, files);
            SourceImageThroughAnotherPath(dir, files);
            ChangedFiles(dir);
            ExplorerPath();
            SettingsFile(dir);
            SettingsOfTwoWindows(dir);
            MemoryAfterASave(dir, files);
            BandedExport(dir);
            WholeExport(dir);
            BandedReading(dir);
            BandedFailures(dir, files);
            RotatedImages(dir);
            UndoSteps();
            WrappedText(dir);
            TextHeightsKept();
            SlotTests.Run(dir, Check);
            FitTests.Run(dir, Check);
            DetailTests.Run(dir, Check);
            NamePartsTests.Run(Check);
            GenerationTests.Run(dir, Check);
            GridFileTests.Run(dir, Check);
            ClipboardTests.Run(dir, Check);
            WindowTests.Run(dir, files, Check); // last: it creates the WPF Application
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        Console.WriteLine(failures == 0 ? "All Image Grid tests passed." : failures + " Image Grid test(s) failed.");
        return failures == 0 ? 0 : 1;
    }

    // On its own: .NET can look up the folder already when it compiles a method that names it, which has to be after Main set the variable.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static bool AwayFromRealSettings(string dir)
    {
        if (Settings.Folder.StartsWith(Path.GetFullPath(dir), StringComparison.OrdinalIgnoreCase)) return true;
        Console.WriteLine("FAIL: the tests would use the real settings, so none was run: " + Settings.Folder);
        return false;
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

    // The same file reached another way (here a folder junction; a mapped drive or a network path is the same case).
    static void SourceImageThroughAnotherPath(string dir, List<string> files)
    {
        string real = Path.Combine(dir, "real"), link = Path.Combine(dir, "link");
        Directory.CreateDirectory(real);
        string photo = Path.Combine(real, "photo.jpg"), copy = Path.Combine(real, "copy.jpg");
        File.Copy(files[0], photo);
        File.Copy(files[0], copy);
        using (var p = Process.Start(new ProcessStartInfo("cmd.exe", $"/c mklink /J \"{link}\" \"{real}\"") { UseShellExecute = false, RedirectStandardOutput = true }))
        {
            p.StandardOutput.ReadToEnd();
            p.WaitForExit();
        }
        try
        {
            Check(File.Exists(Path.Combine(link, "photo.jpg")), "the test's folder junction works");
            var items = new List<ImageItem> { ImageLoader.ReadInfo(photo) };
            Check(ExportWindow.IsSourceImage(Path.Combine(link, "photo.jpg"), items), "a source image is found through a folder junction");
            Check(!ExportWindow.IsSourceImage(Path.Combine(link, "copy.jpg"), items), "a file with the same content is not a match");
            Check(!ExportWindow.IsSourceImage(Path.Combine(link, "new.jpg"), items), "a file that isn't there yet is not a match");
            // This PC's own disk as a network path; only an administrator can open it (the release workflow is one).
            string share = @"\\localhost\" + real[0] + "$" + real.Substring(2);
            if (!File.Exists(Path.Combine(share, "photo.jpg"))) Console.WriteLine("Skipped: saving over a source image through a network path (no access to " + share + ")");
            else
            {
                Check(ExportWindow.IsSourceImage(Path.Combine(share, "photo.jpg"), items), "a source image is found through a network path");
                Check(!ExportWindow.IsSourceImage(Path.Combine(share, "copy.jpg"), items), "another file on the network path is not a match");
                Console.WriteLine("Checked a source image through " + share);
            }
            using (new FileStream(copy, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                Check(!ExportWindow.IsSourceImage(copy, items), "a file that can't be opened is not a match");
        }
        finally { Directory.Delete(link); } // the junction only
        Directory.Delete(real, true);
    }

    // An image edited in another program after it was added: turned the way its file says now, and never stretched.
    static void ChangedFiles(string dir)
    {
        string path = Path.Combine(dir, "edited.jpg");
        var s = new GridSettings { Columns = 1, Padding = 0, ShowCaptions = false, ShowColLabels = false, ShowRowLabels = false };
        // Left half red, right half blue, as stored.
        void Write(int w, int h, ushort orientation, bool blueFirst = false)
        {
            var px = new byte[w * h * 3];
            for (int i = 0; i < w * h; i++) px[i * 3 + ((i % w < w / 2) != blueFirst ? 2 : 0)] = 255;
            var md = new BitmapMetadata("jpg");
            md.SetQuery("/app1/ifd/{ushort=274}", orientation);
            var enc = new JpegBitmapEncoder { QualityLevel = 100 };
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3), null, md, null));
            using (var fs = File.Create(path)) enc.Save(fs);
        }
        string Try(IList<ImageItem> items, out BitmapSource bmp, bool preview = false)
        {
            bmp = null;
            try { bmp = Renderer.Render(s, items, 1, false, null, useThumbs: preview); return null; }
            catch (IOException ex) { return ex.Message; }
        }
        bool RedAt(BitmapSource bmp, int x, int y)
        {
            var px = new byte[4];
            bmp.CopyPixels(new Int32Rect(x, y, 1, 1), px, 4, 0);
            return px[2] > 200 && px[0] < 60;
        }

        // 180 degrees by the tag, then the same picture with its pixels turned and the tag reset, as image editors do.
        Write(1200, 800, 3);
        var added = new List<ImageItem> { ImageLoader.ReadInfo(path) };
        Check(added[0].Orientation == 3, "the test photo is marked as turned");
        string error = Try(added, out var before);
        Check(error == null && !RedAt(before, 100, 400) && RedAt(before, 1100, 400), "a turned photo is drawn turned: " + error);
        Write(1200, 800, 1, blueFirst: true);
        error = Try(added, out var after);
        Check(error == null && !RedAt(after, 100, 400) && RedAt(after, 1100, 400), "a photo turned by an editor since is not turned twice: " + error);

        // A bigger or smaller copy of the same shape still goes in.
        Write(600, 400, 1);
        error = Try(added, out after);
        Check(error == null && RedAt(after, 100, 400), "a resized photo still goes in: " + error);

        // Cropped to another shape: an error that names it, not a stretched picture.
        Write(800, 800, 1);
        error = Try(added, out after);
        Check(error != null && error.Contains("edited.jpg") && error.Contains("shape"), "a cropped photo is reported, not stretched: " + (error ?? "no error"));
        Check(Try(added, out after, preview: true) == null, "its preview still renders");
        File.Delete(path);
    }

    // Show in File Explorer starts Windows' own Explorer, not a program of that name in the current folder.
    static void ExplorerPath()
    {
        var info = MainWindow.ExplorerAt(@"C:\a b\c.png");
        Check(string.Equals(info.FileName, Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "explorer.exe"), StringComparison.OrdinalIgnoreCase)
              && File.Exists(info.FileName), "Explorer is started by its full path: " + info.FileName);
        Check(!info.UseShellExecute && info.Arguments == "/select,\"C:\\a b\\c.png\"", "with the file to show: " + info.Arguments);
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

    internal static byte[] Bytes(BitmapSource bmp, PixelFormat format, out int stride)
    {
        var c = new FormatConvertedBitmap(bmp, format, null, 0);
        stride = (c.PixelWidth * format.BitsPerPixel + 7) / 8;
        var px = new byte[stride * c.PixelHeight];
        c.CopyPixels(px, stride, 0);
        return px;
    }

    // What is wrong with b, or null when it is the same picture as a. WPF doesn't draw text exactly the same twice, so a
    // few bytes may differ a little (up to about 470 measured between two runs of the same code, whatever the size of the
    // picture); a line that is missing, doubled or moved may not. A JPG spreads a small difference
    // over the block around it, so only the bigger ones are counted there.
    internal static string Differs(byte[] a, byte[] b, int stride, bool jpg = false)
    {
        if (a.Length != b.Length) return $"{b.Length} bytes instead of {a.Length}";
        int count = 0, most = 0, row = 0;
        for (int i = 0; i < a.Length; i++)
        {
            if (i % stride == 0) row = 0;
            int d = Math.Abs(a[i] - b[i]);
            most = Math.Max(most, d);
            if (d > (jpg ? 4 : 0)) count++;
            if (d > 4 && ++row > stride * 0.05) return $"line {i / stride} is different";
        }
        if (most > (jpg ? 40 : 32)) return $"a byte is {most} off";
        return count > Math.Max(1000, a.Length * 0.0005) ? $"{count} of {a.Length} bytes are different" : null;
    }

    // Images where every line looks different from the ones around it, all in one size or in several shapes.
    internal static List<ImageItem> Noise(string dir, int n, bool mixed = false)
    {
        var random = new Random(7);
        var sizes = new[] { (160, 120), (90, 150), (200, 60) };
        return Enumerable.Range(0, n).Select(k =>
        {
            var (w, h) = sizes[mixed ? k % sizes.Length : 0];
            var px = new byte[w * h * 3];
            random.NextBytes(px);
            var enc = new PngBitmapEncoder();
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3)));
            string path = Path.Combine(dir, "\u00c5gj\u1ea4 " + k + ".png"); // tall and deep letters in the captions
            using (var fs = File.Create(path)) enc.Save(fs);
            return ImageLoader.ReadInfo(path);
        }).ToList();
    }

    // The export draws a few grid rows at a time: the file must be the one a picture drawn whole gives.
    static void BandedExport(string dir)
    {
        string folder = Path.Combine(dir, "bands");
        Directory.CreateDirectory(folder);
        var items = Noise(folder, 7);
        string whole = Path.Combine(folder, "whole"), banded = Path.Combine(folder, "banded");
        long usual = Renderer.BandBytes;
        try
        {
            Renderer.BandBytes = 0; // one grid row per band
            foreach (int columns in new[] { 3, 1 }) // 3: the last row has one image
                foreach (int padding in new[] { 0, 20 })
                    foreach (double scale in new[] { 1, 0.35 }) // 0.35: file names and labels start inside a pixel
                    {
                        var s = new GridSettings
                        {
                            Columns = columns, Padding = padding, LabelFont = 200, Background = Color.FromRgb(200, 220, 240),
                            ColLabels = new List<string> { "\u00c5g" }, RowLabels = new List<string> { "\u00c5g", "", "j|", "\u1ea4g" },
                        }.ForExport(items.Count);
                        var layout = GridLayout.Compute(s, items);
                        Check(layout.LabelLineH > layout.RowStride + 20, "the row labels of this test reach over the rows next to them");
                        Check(Renderer.CanDrawInBands(layout, items, scale), "images of one size are drawn in bands");
                        foreach (var (name, jpg, alpha) in new[] { ("PNG", false, false), ("transparent PNG", false, true), ("JPG", true, false) })
                        {
                            s.Transparent = alpha;
                            string what = $"{name}, {columns} column(s), padding {padding}, scale {scale}";
                            Renderer.Save(Renderer.Render(s, items, scale, jpg, null), whole, jpg, 90, alpha);
                            Renderer.Export(s, items, banded, scale, jpg, 90, alpha, null).Wait();
                            BitmapSource a = Decode(whole), b = Decode(banded);
                            Check(a.Format == b.Format && a.PixelWidth == b.PixelWidth && a.PixelHeight == b.PixelHeight
                                  && a.DpiX == b.DpiX && a.DpiY == b.DpiY, "a file drawn in bands has the same size and format: " + what);
                            var pa = Bytes(a, PixelFormats.Pbgra32, out int stride);
                            var pb = Bytes(b, PixelFormats.Pbgra32, out _);
                            string wrong = Differs(pa, pb, stride, jpg);
                            Check(wrong == null, $"a file drawn in bands shows the same picture: {what}: {wrong}");
                            if (scale != 1 || jpg) continue;

                            // The comparison does notice a doubled line, and a picture one line off.
                            int line = (int)layout.ImageRect(0, items[0].PixelW, items[0].PixelH).Bottom - 10;
                            Buffer.BlockCopy(pb, (line - 1) * stride, pb, line * stride, stride);
                            Check(Differs(pa, pb, stride) != null, "a doubled line is noticed: " + what);
                            Buffer.BlockCopy(pa, 0, pb, stride, pa.Length - stride);
                            Check(Differs(pa, pb, stride) != null, "a picture one line lower is noticed: " + what);
                        }
                    }
        }
        finally { Renderer.BandBytes = usual; }
        Directory.Delete(folder, true); // fails if an export left an image open
    }

    // WPF rounds a resized image differently in a band, so a grid with one is still drawn whole.
    static void WholeExport(string dir)
    {
        string folder = Path.Combine(dir, "whole");
        Directory.CreateDirectory(folder);
        var same = Noise(folder, 4);
        var s = new GridSettings { Columns = 2 }.ForExport(4);
        bool Bands(List<ImageItem> items, double scale, bool enlarge = true)
        {
            s.Upscale = enlarge;
            return Renderer.CanDrawInBands(GridLayout.Compute(s, items), items, scale);
        }
        Check(Bands(same, 1) && Bands(same, 0.5), "images of one size, pixel for pixel: in bands");
        Check(!Bands(same, 1.5), "a scale above 100% enlarges the images: whole");
        Check(!Bands(same, 0.333), "a scale that gives sizes with a fraction: whole");
        Check(Renderer.EstimateExportBytes(GridLayout.Compute(s, same), same, 1.5) > 1.5 * 1.5 * 4 * GridLayout.Compute(s, same).Width * GridLayout.Compute(s, same).Height,
            "the memory shown for those has room for the whole picture");
        var mixed = Noise(folder, 4, mixed: true);
        Check(!Bands(mixed, 1) && Bands(mixed, 1, enlarge: false), "images of several sizes: whole when the smaller ones are enlarged");
        // Enlarged to 1578 x 1080 in its tile, so 789 x 540 at 50%, but WPF loads it as 789 x 539.
        var odd = new List<ImageItem> { new ImageItem { PixelW = 1216, PixelH = 832 }, new ImageItem { PixelW = 1920, PixelH = 1080 } };
        Check(!Bands(odd, 0.5), "an image that is loaded one line shorter than its tile: whole");
        s.Upscale = true;
        var log = new List<string>();
        string target = Path.Combine(folder, "grid.png");
        Renderer.Export(s, mixed, target, 1, false, 90, false, m => { lock (log) log.Add(m); }).Wait();
        string wrong = Differs(Bytes(Renderer.Render(s, mixed, 1, false, null), PixelFormats.Bgr24, out int stride), Bytes(Decode(target), PixelFormats.Bgr24, out _), stride);
        Check(wrong == null && log.Count == 5 && log[4].StartsWith("Encoding"), $"a grid drawn whole is saved as before: {wrong}, {string.Join(", ", log)}");
        Directory.Delete(folder, true);
    }

    // The encoder may ask for any lines of a picture drawn in bands, in any portions.
    static void BandedReading(string dir)
    {
        string folder = Path.Combine(dir, "reading");
        Directory.CreateDirectory(folder);
        var items = Noise(folder, 8);
        var s = new GridSettings { Columns = 1, LabelFont = 60, RowLabels = new List<string> { "A", "B", "C" } }.ForExport(items.Count);
        long usual = Renderer.BandBytes;
        try
        {
            Renderer.BandBytes = 0;
            int firsts = 0, encoding = 0;
            void Progress(string m)
            {
                if (m.StartsWith("Loading image 1 of")) firsts++;
                if (m.StartsWith("Encoding")) encoding++;
            }
            using (var p = new Renderer.BandedPicture(s, items, 1, false, false, Progress))
            {
                int w = p.PixelWidth, h = p.PixelHeight, stride = w * 3;
                Check(p.Format == PixelFormats.Bgr24, "a picture without transparency is given to the encoder as 24-bit");
                Check(p.BandHeight < h / 4, $"a band is much smaller than the picture ({p.BandHeight} of {h} lines)");
                double guess = Renderer.EstimateExportBytes(GridLayout.Compute(s, items), items, 1), real = 4.0 * w * p.BandHeight + 8 * 160 * 120 * 4;
                Check(guess > real * 0.7 && guess < real * 1.3, $"the memory shown for the band and the images is about right ({guess:0} for {real:0})");

                var expected = Bytes(Renderer.Render(s, items, 1, false, null), PixelFormats.Bgr24, out _);
                var all = new byte[stride * h];
                p.CopyPixels(new Int32Rect(0, 0, w, h), all, stride, 0);
                string wrong = Differs(expected, all, stride);
                Check(wrong == null, "all lines asked for at once are the picture: " + wrong);
                Check(p.LargestRequest == h, "the largest request is known");
                Check(firsts == 1 && encoding == 1, $"each image is loaded once, then the encoding is reported ({firsts}, {encoding})");

                var again = new byte[stride * h];
                p.CopyPixels(Int32Rect.Empty, again, stride, 0); // no size: all of it
                wrong = Differs(expected, again, stride);
                Check(wrong == null && firsts == 2, $"asked again, it starts again and gives the same: {firsts}, {wrong}");

                // Odd portions, some over several bands, into a wider buffer that starts further on.
                var pieces = new byte[stride * h];
                int y = 0;
                for (int k = 0; y < h; k++)
                {
                    int n = Math.Min(h - y, new[] { 1, 7, 31, 2, 401, 13 }[k % 6]), wide = stride + 3;
                    var part = new byte[5 + n * wide];
                    p.CopyPixels(new Int32Rect(0, y, w, n), part, wide, 5);
                    for (int i = 0; i < n; i++) Buffer.BlockCopy(part, 5 + i * wide, pieces, (y + i) * stride, stride);
                    Check(part.Take(5).All(v => v == 0), "nothing is written before the offset");
                    y += n;
                }
                wrong = Differs(expected, pieces, stride);
                Check(wrong == null && firsts == 3, $"the picture is the same in odd portions: {firsts}, {wrong}");

                // Part of the width, back near the top.
                var corner = new byte[40 * 3 * 50];
                p.CopyPixels(new Int32Rect(w - 60, 90, 40, 50), corner, 40 * 3, 0);
                var same = new byte[corner.Length];
                for (int i = 0; i < 50; i++) Buffer.BlockCopy(expected, (90 + i) * stride + (w - 60) * 3, same, i * 40 * 3, 40 * 3);
                wrong = Differs(same, corner, 40 * 3);
                Check(wrong == null, "part of the width is the right part: " + wrong);

                bool threw = false;
                try { p.CopyPixels(new Int32Rect(0, h - 1, w, 2), new byte[stride * 2], stride, 0); }
                catch (ArgumentException) { threw = true; }
                Check(threw, "lines past the end are refused");
            }

            using (var p = new Renderer.BandedPicture(s, items, 1, false, false, null))
            {
                string target = Path.Combine(folder, "out.png");
                Renderer.Save(p, target, false, 90, false);
                Check(p.LargestRequest > 0 && Decode(target).PixelHeight == p.PixelHeight, "the encoder takes the picture from the bands");
                Renderer.Save(p, target, true, 90, false);
                Check(p.LargestRequest <= 64, $"the PNG and JPG encoders ask for a few lines at a time, not the whole picture ({p.LargestRequest} of {p.PixelHeight})");
            }

            Renderer.BandBytes = usual;
            using (var p = new Renderer.BandedPicture(s, items, 1, false, true, null))
            {
                Check(p.Format == PixelFormats.Bgra32, "a transparent picture is given to the encoder with its transparency");
                Check(p.BandHeight == p.PixelHeight, "a small picture is drawn in one go");
            }
        }
        finally { Renderer.BandBytes = usual; }
        Directory.Delete(folder, true);
    }

    // An error or a stop part way through a save drawn in bands: reported as itself, and the old file is left alone.
    static void BandedFailures(string dir, List<string> files)
    {
        string folder = Path.Combine(dir, "failing"), sources = Path.Combine(dir, "failing sources");
        Directory.CreateDirectory(folder);
        Directory.CreateDirectory(sources);
        var items = files.Take(6).Select((f, k) =>
        {
            string copy = Path.Combine(sources, "f" + k + ".jpg");
            File.Copy(f, copy);
            return ImageLoader.ReadInfo(copy);
        }).ToList();
        var s = new GridSettings { Columns = 1 }.ForExport(items.Count);
        string target = Path.Combine(folder, "grid.png");
        long usual = Renderer.BandBytes;
        Exception Fails(Action<string> report, CancellationToken cancel, bool jpg)
        {
            try { Renderer.Export(s, items, target, 0.5, jpg, 90, false, report, cancel).GetAwaiter().GetResult(); }
            catch (Exception ex) { return ex; }
            return null;
        }
        try
        {
            Renderer.BandBytes = 0;
            foreach (bool old in new[] { false, true })
                foreach (bool jpg in new[] { false, true })
                {
                    var before = new byte[] { 1, 2, 3 };
                    if (old) File.WriteAllBytes(target, before);
                    bool Kept() => old ? Names(folder).SequenceEqual(new[] { "grid.png" }) && File.ReadAllBytes(target).SequenceEqual(before)
                                       : Names(folder).Count == 0;

                    string last = null;
                    var cts = new CancellationTokenSource();
                    var ex = Fails(m => { last = m; if (m.StartsWith("Loading image 4 ")) cts.Cancel(); }, cts.Token, jpg);
                    Check(ex is OperationCanceledException && last.StartsWith("Loading image 4 "), $"a stop between two bands ends the save as a stop ({ex?.GetType().Name}, {last})");
                    Check(Kept(), "a save stopped between two bands leaves the folder as it was: " + string.Join(", ", Names(folder)));

                    File.Move(items[4].Path, items[4].Path + ".away");
                    ex = Fails(m => last = m, default, jpg);
                    File.Move(items[4].Path + ".away", items[4].Path);
                    Check(ex is IOException && ex.Message.Contains("f4.jpg") && last.StartsWith("Loading image 5 "),
                        $"an image that is missing part way through is named ({ex?.GetType().Name}: {ex?.Message}, {last})");
                    Check(Kept(), "and that save leaves the folder as it was: " + string.Join(", ", Names(folder)));
                }
            Check(Fails(null, default, false) == null && Decode(target).PixelWidth > 0, "with all images there the same save works");
        }
        finally { Renderer.BandBytes = usual; }
        Directory.Delete(folder, true);
        Directory.Delete(sources, true); // fails if a failed save left an image open
    }

    // A turned photo is kept as plain pixels: a TransformedBitmap would keep the unturned photo as well.
    static void RotatedImages(string dir)
    {
        const int w = 40, h = 24;
        var px = new byte[w * h * 3];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) { px[(y * w + x) * 3] = (byte)(x * 6); px[(y * w + x) * 3 + 1] = (byte)(y * 10); }
        string path = Path.Combine(dir, "turned.jpg");
        var seen = new HashSet<string>();
        for (int o = 2; o <= 8; o++)
        {
            var meta = new BitmapMetadata("jpg");
            meta.SetQuery("/app1/ifd/{ushort=274}", (ushort)o);
            var enc = new JpegBitmapEncoder { QualityLevel = 100 };
            enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, px, w * 3), null, meta, null));
            using (var fs = File.Create(path)) enc.Save(fs);

            var it = ImageLoader.ReadInfo(path);
            Check(it.Orientation == o && it.PixelW == (o >= 5 ? h : w), $"orientation {o} is read from the photo ({it.Orientation})");
            foreach (var (kept, width) in new[] { (it.Thumb, 0), (ImageLoader.Load(path, o, 12), 12) })
            {
                var turned = ImageLoader.LoadForDrawing(path, o, width);
                Check(turned is TransformedBitmap, $"orientation {o} is turned for drawing");
                Check(!(kept is TransformedBitmap) && kept.IsFrozen, $"orientation {o} is kept as plain pixels, usable from any thread");
                Check(kept.PixelWidth == turned.PixelWidth && kept.PixelHeight == turned.PixelHeight && kept.Format == turned.Format,
                    $"orientation {o} keeps its size and format");
                var a = Bytes(turned, PixelFormats.Bgra32, out _);
                Check(a.SequenceEqual(Bytes(kept, PixelFormats.Bgra32, out _)), $"orientation {o} keeps its pixels");
                if (width == 0) seen.Add(it.PixelW + ":" + Convert.ToBase64String(a));
            }
        }
        Check(seen.Count == 7, $"every orientation gives another picture ({seen.Count})");
        File.Delete(path);
    }

    static Cell NewCell(string name) => Cell.New(new ImageRecord(@"C:\none\" + name + ".png", name, 10, 10, 1));

    // The undo list by itself: what makes a step, what joins the last one, and how many are kept.
    static void UndoSteps()
    {
        var s = new GridSettings();
        var cells = new List<Cell> { NewCell("a"), NewCell("b") };
        GridState Columns(int n) { var c = s.Clone(); c.Columns = n; return new GridState(cells, c); }
        var start = Columns(1);
        var h = new History(start);
        h.Record(Columns(1), "nothing");
        Check(h.UndoName == null, "a change that makes no difference is no step");
        s.ColLabels = new List<string> { "" };
        Check(Columns(1).SameAs(start), "an emptied label box is the same as one never used");
        Check(!new GridState(cells.AsEnumerable().Reverse(), start.CopySettings()).SameAs(start), "another order is another grid");
        var edited = cells[0].WithText("x");
        Check(edited.Id == cells[0].Id && edited.Caption == "x" && edited.Image == cells[0].Image && cells[0].Caption == "a" && cells[1].Id != cells[0].Id,
            "an edit keeps the cell's identity and leaves the old cell alone");
        Check(!new GridState(new[] { edited, cells[1] }, start.CopySettings()).SameAs(start), "another text is another grid");
        foreach (var f in typeof(GridSettings).GetFields())
        {
            var c = start.CopySettings();
            object v = f.GetValue(c);
            f.SetValue(c, v is bool b ? !b : v is int i ? i + 1 : v is double d ? d + 1 : v is Color ? Colors.Red : f.FieldType == typeof(Rect?) ? new Rect(0.1, 0.2, 0.3, 0.4) : (object)new List<string> { "q" });
            Check(!c.SameAs(start.CopySettings()), $"a change of {f.Name} is noticed");
        }

        for (int n = 2; n <= 61; n++) h.Record(Columns(n), "to " + n);
        int undone = 0;
        while (h.Undo() != null) undone++;
        Check(undone == History.MaxSteps && h.Current.CopySettings().Columns == 11, $"the last {History.MaxSteps} steps are kept ({undone})");
        while (h.Redo() != null) undone--;
        Check(undone == 0 && h.Current.CopySettings().Columns == 61, "and all of them can be redone");

        int usual = History.BurstMs;
        try
        {
            History.BurstMs = 60000;
            h = new History(start);
            h.Record(Columns(2), "columns", "k");
            h.Record(Columns(3), "columns", "k");
            h.Record(Columns(4), "other", "other");
            Check(h.Undo() == "other" && h.Current.CopySettings().Columns == 3 && h.Undo() == "columns" && h.Current.SameAs(start), "one kind of change is one step, another kind is another");
            h.Redo();
            h.Record(Columns(5), "columns", "k");
            Check(h.RedoName == null && h.Undo() != null && h.Current.CopySettings().Columns == 3, "an undo or redo ends the step");
            h.Record(Columns(6), "columns", "k");
            h.EndBurst();
            h.Record(Columns(7), "columns", "k");
            h.Undo();
            Check(h.Current.CopySettings().Columns == 6, "and so does leaving the box");
            History.BurstMs = -1; // always a pause
            h.Record(Columns(8), "columns", "k");
            h.Record(Columns(9), "columns", "k", true);
            h.Undo();
            Check(h.Current.CopySettings().Columns == 6, "typing on in the same box after a pause is still one step");
        }
        finally { History.BurstMs = usual; }
    }

    // Lines of text: longer texts wrap, every row gets the room the longest text needs, and bands draw it the same.
    static void WrappedText(string dir)
    {
        string folder = Path.Combine(dir, "wrap");
        Directory.CreateDirectory(folder);
        var items = Noise(folder, 6);
        var s = new GridSettings { Columns = 2, CaptionFont = 14 }.ForExport(items.Count);
        foreach (var it in items) it.Text = "ab";
        double gap = Math.Round(14 * 0.3), one = GridLayout.Compute(s, items).CaptionH;
        items[1].Text = "a text with a number of words that needs a few lines under its image";
        items[4].Text = "ComfyUI_portrait_of_a_woman_00012_with_no_spaces_at_all_in_its_name_so_it_must_break_inside_the_word"
            + string.Concat(Enumerable.Repeat("_and_on", 10));
        items[5].Text = "";
        Check(GridLayout.Compute(s, items).CaptionH == one, "at one line the room does not depend on the texts");
        double last = one;
        for (int lines = 2; lines <= 6; lines++)
        {
            s.CaptionLines = lines;
            var L = GridLayout.Compute(s, items);
            double most = items.Max(i => TextMetrics.Caption(i.Caption, 14, null, L.CellW, lines).Height);
            Check(L.CaptionH == gap + Math.Ceiling(most) && L.CaptionH > last, $"{lines} lines get the room they need ({L.CaptionH})");
            Check(L.CaptionH <= gap + Math.Ceiling(lines * TextMetrics.LineHeight(14, false)) + 1, $"and no more than {lines} lines ({L.CaptionH})");
            Check(L.RowY(1) - L.RowY(0) == L.CellH + L.CaptionH + L.P && L.RowY(2) - L.RowY(1) == L.RowStride, "the same for every row");
            Check(Renderer.CanDrawInBands(L, items, 1) && Renderer.EstimateExportBytes(L, items, 1) > 0, "wrapped texts can be drawn in bands");
            var r = L.CaptionRect(3);
            Check(L.CaptionAt(new Point(r.X + 5, r.Y + 1)) == 3 && L.CaptionAt(new Point(r.X + 5, r.Bottom - 1)) == 3 && L.CaptionAt(new Point(r.X + 5, r.Y - gap - 5)) == -1
                && L.CaptionAt(new Point(1, 1)) == -1, "a point on a text is told from one on its image");
            last = L.CaptionH;
        }
        var few = items.Where(i => i.Text == "ab").ToList();
        Check(GridLayout.Compute(s, few).CaptionH == one, "short texts take one line, whatever the limit");
        var name = items[4].Text;
        Check(TextMetrics.Caption(name, 14, null, 160, 2).Height > TextMetrics.LineHeight(14, false) * 1.5, "a long name without spaces goes on on the next line");
        Check(TextMetrics.Caption(name, 14, null, 160, 6).Width <= 160.5, "and stays inside its tile");
        string family = "\U0001F468\u200D\U0001F469\u200D\U0001F467", arabic = new string('\u0628', 80);
        Check(TextMetrics.Caption(family + new string('a', 80), 14, null, 160, 3).Text.StartsWith(family, StringComparison.Ordinal), "a joined emoji is not taken apart");
        Check(TextMetrics.Caption(arabic, 14, null, 160, 3).Text == arabic, "nor are letters that join");

        long usual = Renderer.BandBytes;
        try
        {
            Renderer.BandBytes = 0;
            s.CaptionLines = 4;
            foreach (double scale in new[] { 1, 0.35 })
                using (var p = new Renderer.BandedPicture(s, items, scale, false, false, null))
                {
                    Check(p.BandHeight < p.PixelHeight, "the picture is drawn in bands");
                    var whole = Bytes(Renderer.Render(s, items, scale, false, null), PixelFormats.Bgr24, out int stride);
                    var banded = new byte[stride * p.PixelHeight];
                    p.CopyPixels(new Int32Rect(0, 0, p.PixelWidth, p.PixelHeight), banded, stride, 0);
                    string wrong = Differs(whole, banded, stride);
                    Check(wrong == null, $"wrapped texts are the same drawn in bands at {scale}: {wrong}");
                }
        }
        finally { Renderer.BandBytes = usual; }

        // A grid of several hundred images: laid out again without measuring every text again.
        var many = Enumerable.Range(0, 600).Select(k => new Size(160, 120)).ToList();
        string Text(int i) => "image number " + i + " with a text of several lines under it";
        s.CaptionLines = 1;
        int asked = 0;
        GridLayout.Compute(s, many, i => { asked++; return Text(i); });
        Check(asked == 0, "at one line no text is looked at");
        s.CaptionLines = 3;
        GridLayout.Compute(s, many, Text);
        var watch = Stopwatch.StartNew();
        for (int i = 0; i < 10; i++) GridLayout.Compute(s, many, Text);
        Check(watch.ElapsedMilliseconds < 500, $"laying out 600 wrapped texts again is quick ({watch.ElapsedMilliseconds / 10.0} ms)");
        Directory.Delete(folder, true);
    }

    // The texts of the largest grid are measured once, not again at every rebuild.
    static void TextHeightsKept()
    {
        var field = typeof(TextMetrics).GetField("heights", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
        var sizes = Enumerable.Repeat(new Size(160, 120), GridFile.MaxCells).ToList();
        var s = new GridSettings { Columns = 100, CaptionLines = 2, CaptionFont = 13 };
        GridLayout.Compute(s, sizes, i => "n" + i);
        var kept = (Dictionary<string, double>)field.GetValue(null);
        int measured = kept.Count;
        s.Padding++;
        GridLayout.Compute(s, sizes, i => "n" + i);
        Check(measured == GridFile.MaxCells && field.GetValue(null) == kept && kept.Count == measured, $"the text heights of a full grid are all kept for the next rebuild ({measured} of {GridFile.MaxCells})");
    }

    // Two windows of the app are two programs, each with the settings it started with. Neither undoes what the other saved.
    static void SettingsOfTwoWindows(string dir)
    {
        string folder = Path.Combine(dir, "ini of two");
        Directory.CreateDirectory(folder);
        string file = Path.Combine(folder, "settings.ini");
        Settings Opened()
        {
            var o = new Settings();
            o.Set("theme", "dark");
            LayoutOptions.Store(new GridSettings { Columns = 3 }, o);
            o.SaveTo(file);
            return o;
        }
        string Saved() => string.Join(" ", File.ReadAllLines(file).OrderBy(l => l, StringComparer.Ordinal));
        Settings a = Opened(), b = Opened();
        string start = Saved();

        a.Set("theme", "light");
        LayoutOptions.Store(new GridSettings { Columns = 6 }, a);
        a.SaveTo(file);
        string ofA = Saved();
        Check(ofA != start && ofA.Contains("theme=light"), "the first window's choices are saved: " + ofA);
        LayoutOptions.Store(new GridSettings { Columns = 3, ShowCaptions = false }, b);
        b.SaveTo(file);
        Check(Saved().Contains("gridCaptions=0") && Saved().Contains("gridColumns=6") && Saved().Contains("theme=light"), "the second one's go beside them: " + Saved());
        LayoutOptions.Store(new GridSettings { Columns = 3, ShowCaptions = false, CaptionLines = 2 }, b);
        b.SaveTo(file);
        Check(Saved().Contains("gridTextLines=2") && Saved().Contains("gridColumns=6") && Saved().Contains("theme=light"), "also when it saves again: " + Saved());
        LayoutOptions.Store(new GridSettings { Columns = 6, CaptionLines = 1 }, a);
        a.Remove("theme");
        a.SaveTo(file);
        Check(!Saved().Contains("theme=") && Saved().Contains("gridCaptions=0"), "an option that is taken out goes from the file: " + Saved());

        // Sizes set by hand are remembered together, though the other window went back to automatic ones.
        var sized = new GridSettings { Columns = 6, UserSized = true, Padding = 40, CaptionFont = 30, LabelFont = 50 };
        LayoutOptions.Store(sized, b);
        b.SaveTo(file);
        File.WriteAllLines(file, File.ReadAllLines(file).Where(l => !l.StartsWith("gridSizesByHand") && !l.StartsWith("gridPadding") && !l.StartsWith("gridCaptionSize") && !l.StartsWith("gridLabelSize")));
        sized.Padding = 45;
        LayoutOptions.Store(sized, b);
        b.SaveTo(file);
        Check(new[] { "gridSizesByHand=1", "gridPadding=45", "gridCaptionSize=30", "gridLabelSize=50" }.All(l => File.ReadAllLines(file).Contains(l)), "sizes set by hand are saved together: " + Saved());

        File.Delete(file);
        b.Set("theme", "light");
        b.SaveTo(file);
        Check(Saved().Contains("theme=light") && Saved().Contains("gridPadding=45"), "a file that is gone is written whole: " + Saved());
        Directory.Delete(folder, true);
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
