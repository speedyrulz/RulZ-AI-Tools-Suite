using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;
using RulZ.ImageTournament;
using Timer = System.Windows.Forms.Timer;

// The standings and quick cull windows and the grid they share. Needs an STA thread with a WindowsFormsSynchronizationContext.
static class WindowTests
{
    static Action<bool, string> _check;
    static string _temp;

    public static void Run(Action<bool, string> check, string temp)
    {
        _check = check;
        _temp = Path.Combine(temp, "windows");
        Directory.CreateDirectory(_temp);
        Palette theme = Theme.Current;
        var decode = ThumbLoader.Decode;
        try
        {
            foreach (Action test in new Action[] { Layout, Scrolling, KeysOnTiles, Marks, OnlyVisibleDecoded, ScrolledAway, AfterDispose, LeastUsedGoes, OneLarge,
                Decoding, CopyDown, CopyCancelled, CopyNotices, WindowsOpen, CullByHand, CullAnswers, NamesHidden, CopyFromWindow, CloseWhileCopying, OwnerClosesWhileCopying, Csv, WinsShown, WinsByKeys, WinsCsv, NoWins, TabsWhileCopying })
            {
                ThumbLoader.Decode = decode;
                Theme.Current = theme;
                try { test(); }
                catch (Exception ex)
                {
                    if (ex is TargetInvocationException) ex = ex.InnerException;
                    check(false, "windows, " + test.Method.Name + " threw " + ex);
                }
            }
        }
        finally { ThumbLoader.Decode = decode; Theme.Current = theme; }
    }

    // ---------- helpers ----------

    static void Check(bool ok, string what) { _check(ok, "windows: " + what); }

    static bool WaitFor(Func<bool> done)
    {
        var clock = Stopwatch.StartNew();
        while (!done())
        {
            if (clock.ElapsedMilliseconds > 10000) return false;
            Application.DoEvents();
            Thread.Sleep(2);
        }
        return true;
    }

    static object Call(object o, string method, params object[] args)
    {
        return o.GetType().GetMethod(method, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic).Invoke(o, args);
    }

    static void Key(ThumbGrid grid, Keys key)
    {
        Call(grid, "OnKeyDown", new KeyEventArgs(key));
        Call(grid, "OnKeyUp", new KeyEventArgs(key));
    }

    static void Click(ThumbGrid grid, int tile)
    {
        Rectangle r = grid.Tiles.TileAt(tile);
        Call(grid, "OnMouseDown", new MouseEventArgs(MouseButtons.Left, 1, r.X + r.Width / 2, r.Y + r.Height / 2 - grid.ScrollY, 0));
    }

    static void Click(ButtonBase b) { Call(b, "OnClick", EventArgs.Empty); }

    static string Picture(string name, int width, int height)
    {
        string path = Path.Combine(_temp, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        using (var b = new Bitmap(width, height))
        {
            using (Graphics g = Graphics.FromImage(b)) g.Clear(Color.FromArgb(30, 120, 200));
            using (var f = new FileStream(path, FileMode.Create)) b.Save(f, ImageFormat.Png);
        }
        return path;
    }

    static List<string> Pictures(int n) { return Enumerable.Range(1, n).Select(i => Picture("pic-" + i + ".png", 60 + i * 7 % 50, 40 + i * 11 % 60)).ToList(); }

    static StandingEntry Entry(string path, int place, LoserFate fate)
    {
        return new StandingEntry { Path = path, File = fate == LoserFate.Kept || fate == LoserFate.Moved ? path : null, Fate = fate, Place = place };
    }

    static StandingGroup Group(string title, int top, params StandingEntry[] entries)
    {
        var g = new StandingGroup { Title = title, Top = top };
        g.Entries.AddRange(entries);
        return g;
    }

    // Champion, runner-up, a last 4 with a recycled image, and a last 8 with one from a crash.
    static Standings Eight()
    {
        List<string> p = Pictures(8);
        var s = new Standings { Incomplete = true, Culled = 37 };
        s.Groups.Add(Group("Champion", 1, Entry(p[0], 1, LoserFate.Kept)));
        s.Groups.Add(Group("Runner-up", 2, Entry(p[1], 2, LoserFate.Moved)));
        s.Groups.Add(Group("Last 4", 4, Entry(p[2], 3, LoserFate.Moved), Entry(p[3], 3, LoserFate.Recycled)));
        s.Results = Played();
        s.Groups.Add(Group("Last 8", 8, Entry(p[4], 5, LoserFate.Moved), Entry(p[5], 5, LoserFate.Unknown), Entry(p[6], 5, LoserFate.Moved), Entry(p[7], 5, LoserFate.Kept)));
        return s;
    }

    // Matches between 30 models with long names, two folders of the same name, and some without settings.
    static List<MatchResult> Played()
    {
        var played = new List<MatchResult>();
        for (int i = 0; i < 400; i++)
            played.Add(new MatchResult
            {
                Round = 1, Left = @"C:\one\out\" + i + ".png", Right = (i % 4 == 0 ? @"C:\one\out\b" : @"C:\two\out\") + i + ".png", Outcome = i % 3 == 0 ? MatchOutcome.Right : MatchOutcome.Left,
                LeftMade = i % 10 == 9 ? null : ShortSettings.Of(i == 1 ? "seldom" : "orchard_" + i % 30, "euler", new[] { "rust" }),
                RightMade = i % 10 == 8 ? ShortSettings.None : ShortSettings.Of("orchard_" + i * 7 % 30 + " with quite a long name that doesn't fit in a narrow window at all", i % 2 == 0 ? "heun" : "euler", i % 5 == 0 ? new string[0] : new[] { "rust", "dew" }),
            });
        return played;
    }

    static ThumbGrid GridOf(Form form, IEnumerable<string> paths, SemaphoreSlim slots)
    {
        var grid = new ThumbGrid(new LookKit(false, 96), slots, 0) { Dock = DockStyle.Fill };
        var g = new ThumbGroup();
        foreach (string p in paths) g.Items.Add(new ThumbItem { Path = p, Caption = Path.GetFileName(p) });
        form.ClientSize = new Size(900, 600);
        form.ShowInTaskbar = false;
        form.Controls.Add(grid);
        grid.SetGroups(new[] { g });
        form.Show();
        return grid;
    }

    // Every tile in view has its picture.
    static bool Settled(ThumbGrid grid)
    {
        int first, last;
        Bitmap image;
        grid.Tiles.Visible(grid.ScrollY, grid.ScrollY + grid.ClientSize.Height, out first, out last);
        return last >= first && Enumerable.Range(first, last - first + 1).All(i => grid.Items[i].Path == null || grid.Loader.TryGet(grid.Items[i].Path, out image));
    }

    static IEnumerable<string> Names(int n) { return Enumerable.Range(0, n).Select(i => i.ToString("0000") + ".png"); }

    // Opens a window modally and calls step on every tick until it says it is done; then the window is closed if it is still
    // open. False when that took more than ten seconds.
    static bool Drive(Action show, Func<bool> step)
    {
        bool done = false, late = false;
        Exception error = null;
        var clock = Stopwatch.StartNew();
        using (var timer = new Timer { Interval = 15 })
        {
            timer.Tick += delegate
            {
                try { if (!done) done = step(); }
                catch (Exception ex) { error = ex; done = true; }
                late = clock.ElapsedMilliseconds > 10000;
                if (!done && !late) return;
                timer.Stop();
                foreach (Form f in Application.OpenForms.Cast<Form>().Where(f => f is LookWindow).ToList()) f.Close();
            };
            timer.Start();
            show();
        }
        if (error != null) throw new InvalidOperationException("step failed: " + error, error);
        return !late;
    }

    static T Find<T>() where T : Form { return Application.OpenForms.OfType<T>().FirstOrDefault(); }

    // ---------- the grid ----------

    static GridLayout Made(int width, params int[] counts)
    {
        var l = new GridLayout { Pad = 10, Gap = 5, GroupGap = 20, TitleHeight = 30, Tile = new Size(100, 80) };
        l.Arrange(width, counts, counts.Select(c => true).ToList());
        return l;
    }

    static void Layout()
    {
        Check(Made(50, 3).Columns == 1 && Made(224, 3).Columns == 1 && Made(225, 3).Columns == 2 && Made(1000, 3).Columns == 9, "columns for several widths");
        GridLayout l = Made(330, 1, 7, 2); // 3 columns
        Check(l.TitleAt(0) == new Rectangle(10, 10, 310, 30) && l.TileAt(0) == new Rectangle(10, 40, 100, 80), "the first group");
        Check(l.TileAt(1) == new Rectangle(10, 170, 100, 80) && l.TileAt(7) == new Rectangle(10, 340, 100, 80) && l.TileAt(9).Location == new Point(115, 470), "the next groups");
        Check(l.Count == 10 && l.Height == 560, "height " + l.Height);
        foreach (int width in new[] { 60, 225, 330, 777, 1920 })
        {
            GridLayout m = Made(width, 1, 0, 40, 13, 5, 0);
            bool found = true, apart = true, rows = true;
            var boxes = Enumerable.Range(0, m.Count).Select(m.TileAt).ToList();
            for (int i = 0; i < m.Count; i++)
            {
                Rectangle r = boxes[i];
                found &= m.HitTest(r.Location) == i && m.HitTest(new Point(r.Right - 1, r.Bottom - 1)) == i && m.HitTest(new Point(r.Right, r.Top)) == -1 && m.HitTest(new Point(r.Left, r.Bottom)) == -1;
                apart &= boxes.Count(b => b.IntersectsWith(r)) == 1 && r.Bottom + 10 <= m.Height;
            }
            for (int top = 0; top < m.Height; top += 37)
            {
                int first, last;
                m.Visible(top, top + 200, out first, out last);
                var seen = Enumerable.Range(0, m.Count).Where(i => boxes[i].Top < top + 200 && boxes[i].Bottom > top).ToList();
                rows &= seen.Count == 0 ? true : seen.First() == first && seen.Last() == last;
            }
            Check(found && apart && rows, "every tile is found where it is, width " + width);
        }
        GridLayout none = Made(330);
        int a, b2;
        none.Visible(0, 100, out a, out b2);
        Check(none.Count == 0 && b2 < a && none.HitTest(new Point(20, 20)) == -1 && none.Move(0, Keys.Down, 3) == -1, "an empty grid");
    }

    static void Scrolling()
    {
        GridLayout l = Made(330, 1, 60);
        Check(l.MaxScroll(300) == l.Height - 300 && l.MaxScroll(99999) == 0, "how far it scrolls");
        Check(l.ScrollTo(0, 500, 300) == 0, "the first tile comes with its title");
        Check(l.ScrollTo(l.Count - 1, 0, 300) == l.MaxScroll(300), "the last one is at the bottom");
        bool inView = true, still = true;
        for (int i = 0; i < l.Count; i++)
        {
            int top = l.ScrollTo(i, 700, 300);
            inView &= l.TileAt(i).Top >= top && l.TileAt(i).Bottom <= top + 300;
            still &= l.ScrollTo(i, top, 300) == top;
        }
        Check(inView && still, "a tile is scrolled wholly into view, and only when it isn't");
    }

    static void KeysOnTiles()
    {
        GridLayout l = Made(330, 1, 7, 2); // 0 | 1 2 3, 4 5 6, 7 | 8 9
        Check(l.Move(0, Keys.Down, 1) == 1 && l.Move(3, Keys.Down, 1) == 6 && l.Move(6, Keys.Down, 1) == 7 && l.Move(7, Keys.Down, 1) == 8 && l.Move(9, Keys.Down, 1) == 9, "down");
        Check(l.Move(9, Keys.Up, 1) == 7 && l.Move(7, Keys.Up, 1) == 4 && l.Move(3, Keys.Up, 1) == 0 && l.Move(0, Keys.Up, 1) == 0, "up");
        Check(l.Move(0, Keys.Left, 1) == 0 && l.Move(9, Keys.Right, 1) == 9 && l.Move(3, Keys.Right, 1) == 4 && l.Move(5, Keys.Home, 1) == 0 && l.Move(5, Keys.End, 1) == 9, "sideways and to the ends");
        Check(l.Move(2, Keys.PageDown, 2) == 7 && l.Move(9, Keys.PageUp, 3) == 1, "pages");
    }

    static void OnlyVisibleDecoded()
    {
        var asked = new List<string>();
        int now = 0, most = 0;
        ThumbLoader.Decode = (path, box) =>
        {
            int n = Interlocked.Increment(ref now);
            lock (asked) { asked.Add(path); most = Math.Max(most, n); }
            Thread.Sleep(1);
            Interlocked.Decrement(ref now);
            return new Bitmap(20, 20);
        };
        using (var form = new Form())
        {
            ThumbGrid grid = GridOf(form, Names(2000), new SemaphoreSlim(2));
            int first, last;
            grid.Tiles.Visible(0, grid.ClientSize.Height, out first, out last);
            int wanted = last + 1 + grid.Tiles.Columns;
            Check(WaitFor(() => grid.Loader.Cached >= wanted), "the visible ones are decoded");
            WaitFor(() => now == 0);
            Check(last > 5 && last < 60 && asked.Count == wanted && asked.Distinct().Count() == wanted, "of 2000 only what is visible and a row more: " + asked.Count);
            Check(most <= 2, "at most two at a time: " + most);
            Key(grid, Keys.End);
            Check(grid.Current == 1999 && grid.ScrollY == grid.Tiles.MaxScroll(grid.ClientSize.Height), "End goes to the last tile and shows it");
            Check(WaitFor(() => { lock (asked) return asked.Contains("1999.png") && now == 0; }) && asked.Count < 4 * wanted, "then those there: " + asked.Count);
            var clock = Stopwatch.StartNew();
            for (int i = 0; i < 100; i++) Call(grid, "OnSizeChanged", EventArgs.Empty);
            Check(clock.ElapsedMilliseconds < 2000, "laid out again 100 times in " + clock.ElapsedMilliseconds + " ms");
        }
    }

    static void ScrolledAway()
    {
        var asked = new List<string>();
        ThumbLoader.Decode = (path, box) => { lock (asked) asked.Add(path); return new Bitmap(20, 20); };
        using (var slots = new SemaphoreSlim(0))
        using (var form = new Form())
        {
            ThumbGrid grid = GridOf(form, Names(1000), slots); // the app's own decodes have every slot
            form.Update();
            Key(grid, Keys.End);
            form.Update();
            slots.Release(2);
            bool there = WaitFor(() => { lock (asked) return asked.Contains("0999.png"); });
            List<string> so; // the workers may still be adding
            lock (asked) so = asked.ToList();
            Check(there && so.All(p => string.CompareOrdinal(p, "0900") > 0), "what was scrolled away before its turn is never decoded: " + so.FirstOrDefault());
        }
    }

    static bool IsDisposed(Bitmap b)
    {
        try { return b.Width == 0; }
        catch (Exception) { return true; }
    }

    static void AfterDispose()
    {
        var made = new List<Bitmap>();
        int inside = 0;
        using (var go = new ManualResetEvent(false))
        using (var slots = new SemaphoreSlim(2))
        {
            ThumbLoader.Decode = (path, box) =>
            {
                Interlocked.Increment(ref inside);
                go.WaitOne(10000);
                var b = new Bitmap(20, 20);
                lock (made) made.Add(b);
                return b;
            };
            using (var form = new Form())
            {
                GridOf(form, Names(100), slots);
                Check(WaitFor(() => inside == 2), "two decodes run");
            }
            go.Set();
            Check(WaitFor(() => slots.CurrentCount == 2 && made.Count == 2 && made.All(IsDisposed)), "decodes that end after the window closed are thrown away");
            Check(inside == 2, "and no more are started");
        }
    }

    static void LeastUsedGoes()
    {
        var made = new Dictionary<string, Bitmap>();
        ThumbLoader.Decode = (path, box) => { var b = new Bitmap(4, 4); lock (made) made[path] = b; return b; };
        using (var loader = new ThumbLoader(new Size(10, 10), null))
        {
            for (int i = 0; i < 500; i += 100)
            {
                int to = i + 100;
                loader.Want(Names(to).Skip(i));
                WaitFor(() => { Bitmap b; return Names(to).Skip(i).All(p => loader.TryGet(p, out b)); });
                Bitmap keep;
                loader.TryGet("0000.png", out keep);
            }
            Bitmap image;
            Check(loader.Cached == ThumbLoader.Kept && loader.TryGet("0000.png", out image) && !loader.TryGet("0001.png", out image) && IsDisposed(made["0001.png"]) && !IsDisposed(made["0499.png"]),
                "the copies used last are kept: " + loader.Cached);
        }
        Check(made.Values.All(IsDisposed), "all are freed at the end");
    }

    static void OneLarge()
    {
        int now = 0, most = 0;
        var asked = new List<string>();
        ThumbLoader.Decode = (path, box) =>
        {
            int n = Interlocked.Increment(ref now);
            lock (asked) { most = Math.Max(most, n); asked.Add(path); }
            Thread.Sleep(5);
            Interlocked.Decrement(ref now);
            return new Bitmap(4, 4);
        };
        using (var loader = new ThumbLoader(new Size(10, 10), new SemaphoreSlim(2)))
        {
            string got = null;
            loader.LargeLoaded += (path, image) => { got = path; image.Dispose(); };
            foreach (string p in Names(30)) loader.WantLarge(p, new Size(500, 500));
            Check(WaitFor(() => got == "0029.png") && most == 1 && asked.Count <= 3, "large ones are decoded one at a time, and only the last one asked for: " + asked.Count);
        }
    }

    // With the decoder of the machine it runs on: LoadedImage on Windows.
    static void Decoding()
    {
        using (Bitmap b = ThumbLoader.Decode(Picture("wide.png", 3000, 1000), new Size(150, 120)))
            Check(b.Width == 150 && b.Height == 50 && Math.Abs(b.GetPixel(0, 0).G - 120) < 3 && b.GetPixel(0, 0).A == 255 && b.GetPixel(149, 49).A == 255, "scaled down to fit, with whole edges");
        using (Bitmap b = ThumbLoader.Decode(Picture("small.png", 30, 20), new Size(150, 120)))
            Check(b.Width == 30 && b.Height == 20, "never enlarged");
        string bad = Path.Combine(_temp, "bad.png");
        File.WriteAllText(bad, "not a picture");
        bool failed;
        try { failed = ThumbLoader.Decode(bad, new Size(150, 120)) == null; }
        catch (Exception) { failed = true; }
        Check(failed, "a damaged file has no picture");
        using (var form = new Form())
        {
            ThumbGrid grid = GridOf(form, new[] { bad, Path.Combine(_temp, "missing.png"), Picture("good.png", 30, 20), null }, null);
            Bitmap image = null;
            Check(WaitFor(() => grid.Loader.Cached == 3) && grid.Loader.TryGet(bad, out image) && image == null, "one that can't be shown doesn't stop the others");
            Paint(form);
        }
    }

    static void Paint(Form form)
    {
        using (var b = new Bitmap(form.Width, form.Height)) form.DrawToBitmap(b, new Rectangle(Point.Empty, b.Size));
    }

    // ---------- the cull ----------

    static void Marks()
    {
        var m = new CullMarks(10);
        int first, last;
        Check(!m.CanRemove && m.Out == 0 && m.Stay == 10, "nothing marked");
        m.Click(2, false, out first, out last);
        Check(m[2] && first == 2 && last == 2 && m.CanRemove, "a click marks");
        m.Click(6, true, out first, out last);
        Check(m.Out == 5 && first == 2 && last == 6 && Enumerable.Range(2, 5).All(i => m[i]), "Shift marks the range");
        m.Click(4, true, out first, out last);
        Check(m.Out == 2 && m[2] && m[3] && !m[4] && !m[5] && !m[6], "Shift on a marked one clears the range from the last one");
        m.Click(3, false, out first, out last);
        Check(m.Out == 1 && !m[3], "a second click takes the mark away");
        m.Clear();
        m.Click(5, true, out first, out last);
        Check(m.Out == 1 && first == 5, "Shift with no click before it is a click");
        m.Clear();
        m.Click(0, false, out first, out last);
        m.Click(7, true, out first, out last);
        Check(m.Stay == 2 && m.CanRemove, "two may stay");
        m.Click(8, false, out first, out last);
        Check(m.Stay == 1 && !m.CanRemove, "one is too few");
    }

    static void CullByHand()
    {
        using (var w = new CullWindow(null, false, Pictures(5), false, null))
        {
            w.Show();
            WaitFor(() => Settled(w.Grid));
            Check(w.Counter.Text == "0 out, 5 stay" && !w.RemoveButton.Enabled && !w.ClearButton.Enabled && w.Rejected() == null, "nothing to remove at first");
            Click(w.Grid, 1);
            Check(w.Counter.Text == "1 out, 4 stay" && w.RemoveButton.Text == "Remove 1 image" && w.RemoveButton.Enabled && w.Grid.Items[1].Marked, "a click on a tile");
            Check(w.Grid.AccessibilityObject.GetChild(1).Name == "pic-2.png, out" && (w.Grid.AccessibilityObject.GetChild(1).State & AccessibleStates.Checked) != 0
                && w.Grid.AccessibilityObject.GetChildCount() == 5, "screen readers are told: " + w.Grid.AccessibilityObject.GetChild(1).Name);
            Key(w.Grid, Keys.Enter);
            Check(w.AcceptButton == null && w.Visible && w.DialogResult == DialogResult.None && w.Rejected().Count == 1, "Enter in the grid removes nothing");
            Key(w.Grid, Keys.Right);
            Key(w.Grid, Keys.Space);
            Check(w.Grid.Current == 2 && w.Rejected().Select(Path.GetFileName).SequenceEqual(new[] { "pic-2.png", "pic-3.png" }) && w.RemoveButton.Text == "Remove 2 images", "a key and Space");
            Call(w, "Toggle", 4, true);
            Check(w.Counter.Text == "4 out, 1 stays" && !w.RemoveButton.Enabled && w.Warning.Text == "At least two images must stay.", "too few would stay");
            Paint(w);
            w.ClearButton.PerformClick();
            Check(w.Counter.Text == "0 out, 5 stay" && w.Warning.Text == "" && w.Grid.Items.All(i => !i.Marked), "marks cleared");

            Call(w.Grid, "OnMouseMove", new MouseEventArgs(MouseButtons.None, 0, w.Grid.Tiles.TileAt(3).X + 5, w.Grid.Tiles.TileAt(3).Y + 5, 0));
            bool wide = w.Preview.Visible;
            Check(!wide || WaitFor(() => w.Preview.Item == w.Grid.Items[3] && w.Preview.Image != null), "the image under the mouse is previewed");
            Bitmap large = w.Preview.Image;
            w.Width = w.Kit.Px(700);
            Check(WaitFor(() => !w.Preview.Visible) && w.Preview.Image == null && (large == null || IsDisposed(large)) && w.Grid.Right == w.ClientSize.Width, "a narrow window has no preview");
        }
    }

    static void CullAnswers()
    {
        List<string> images = Pictures(6), got = null;
        Check(Drive(() => got = CullWindow.Show(null, true, images, false, null), delegate
        {
            var w = Find<CullWindow>();
            if (w == null || !Settled(w.Grid)) return false;
            Click(w.Grid, 4);
            Click(w.Grid, 0);
            w.RemoveButton.PerformClick();
            return true;
        }) && got != null && got.SequenceEqual(new[] { images[0], images[4] }), "the marked images are returned in their order");

        Check(Drive(() => got = CullWindow.Show(null, false, images, false, null), delegate
        {
            var w = Find<CullWindow>();
            if (w == null) return false;
            Click(w.Grid, 0);
            w.CancelCull.PerformClick();
            return true;
        }) && got == null, "Cancel returns nothing");
        got = images;
        Check(Drive(() => got = CullWindow.Show(null, false, images, false, null), () => Find<CullWindow>() != null) && got == null, "so does closing it");
    }

    static void NamesHidden()
    {
        using (var w = new CullWindow(null, true, Pictures(4), true, null))
        {
            w.Show();
            WaitFor(() => Settled(w.Grid) && (!w.Preview.Visible || w.Preview.Item != null));
            Click(w.Grid, 2);
            var said = new List<string>();
            foreach (Control c in w.Controls) { said.Add(c.Text); said.Add(c.AccessibleName); said.Add(c.AccessibleDescription); said.Add(c.AccessibilityObject.Name); }
            foreach (ThumbItem i in w.Grid.Items) { said.Add(i.Caption); said.Add(i.Second); said.Add(i.Tip); said.Add(i.Spoken); }
            for (int i = 0; i < 4; i++)
            {
                AccessibleObject o = w.Grid.AccessibilityObject.GetChild(i);
                said.Add(o.Name); said.Add(o.Description); said.Add(o.Value); said.Add(o.Help);
            }
            Check(!said.Any(s => s != null && s.IndexOf("pic", StringComparison.OrdinalIgnoreCase) >= 0), "hidden names aren't shown or told");
            Check(w.Grid.Items[1].Caption == "Image 2" && w.Grid.AccessibilityObject.GetChild(2).Name == "Image 3, out", "numbers instead");
        }
    }

    // ---------- copies ----------

    static void CopyDown()
    {
        Standings s = Eight();
        string first = s.Groups[0].Entries[0].File;
        s.Groups[3].Entries.Add(Entry(Picture(@"other/pic-5.png", 10, 10), 5, LoserFate.Kept)); // a second pic-5.png in Last 8
        File.Delete(s.Groups[2].Entries[0].File);
        string folder = Path.Combine(_temp, "copies");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "01 champion - pic-1.png"), "mine");
        var steps = new List<string>();
        var r = StandingsWindow.CopyDownTo(s, 3, folder, (n, of) => steps.Add(n + "/" + of), CancellationToken.None);
        Check(string.Join(" ", steps) == "1/7 2/7 3/7 4/7 5/7 6/7 7/7", "progress: " + string.Join(" ", steps));
        Check(r.Copied == 6 && r.Total == 7 && !r.Cancelled, "one failure doesn't stop the rest: " + r.Copied);
        Check(r.Failures.Count == 3 && r.Failures[0] == "pic-3.png: Its file isn't there any more" && r.Failures[1] == "pic-4.png: In the Recycle Bin" && r.Failures[2].StartsWith("pic-6.png: Its place isn't known"),
            "why the others couldn't be: " + string.Join(" | ", r.Failures));
        var names = Directory.GetFiles(folder).Select(Path.GetFileName).ToList();
        Check(names.Count == 7 && names.Contains("01 champion - pic-1 (2).png") && names.Contains("05 last 8 - pic-5.png") && names.Contains("05 last 8 - pic-5 (2).png"), "names that are taken get a number: " + string.Join(", ", names));
        Check(File.ReadAllText(Path.Combine(folder, "01 champion - pic-1.png")) == "mine" && File.ReadAllBytes(Path.Combine(folder, "01 champion - pic-1 (2).png")).SequenceEqual(File.ReadAllBytes(first)), "nothing is overwritten");
        r = StandingsWindow.CopyDownTo(s, 1, Path.Combine(_temp, "gone"), null, CancellationToken.None);
        Check(r.Copied == 0 && r.Failures.Count == 2 && r.Failures[0] == "pic-1.png: The folder to copy to isn't there any more", "a folder that is gone: " + string.Join(" | ", r.Failures));
    }

    static void CopyCancelled()
    {
        string folder = Path.Combine(_temp, "cancelled");
        Directory.CreateDirectory(folder);
        using (var cancel = new CancellationTokenSource())
        {
            var r = StandingsWindow.CopyDownTo(Eight(), 3, folder, (n, of) => { if (n == 2) cancel.Cancel(); }, cancel.Token);
            Check(r.Cancelled && r.Copied == 2 && Directory.GetFiles(folder).Length == 2, "the file being copied is finished, then it stops: " + r.Copied);
        }
    }

    static void CopyNotices()
    {
        var r = new StandingsWindow.CopyResult { Copied = 1, Total = 1 };
        Check(StandingsWindow.CopyNotice(r).Title == "Copied 1 image" && StandingsWindow.CopyNotice(r).Icon == MessageBoxIcon.Information, "a notice for one");
        for (int i = 1; i <= 25; i++) r.Failures.Add("f" + i + ": gone");
        string[] lines = StandingsWindow.CopyNotice(r).Body.Split('\n');
        Check(lines.Length == 22 && lines[0] == "25 images couldn't be copied:" && lines[20] == "f20: gone" && lines[21] == "and 5 more", "a long list is cut: " + lines.Last());
    }

    // ---------- the windows ----------

    static void WindowsOpen()
    {
        List<string> images = Pictures(12);
        foreach (bool newLook in new[] { false, true })
            foreach (bool light in new[] { false, true })
            {
                Theme.Current = newLook ? (light ? NewPalettes.Light : NewPalettes.Dark) : light ? Palette.Light : Palette.Dark;
                string look = (newLook ? "new" : "old") + (light ? ", light" : ", dark");
                Check(Drive(() => StandingsWindow.Show(null, newLook, Eight(), null, null), delegate
                {
                    var w = Find<StandingsWindow>();
                    if (w == null || !Settled(w.Grid)) return false;
                    Paint(w);
                    Check(w.Line.Text.Contains("\n37 removed in the cull.\n"), "the cull is told");
                    AllInside(w, "standings, " + look);
                    w.Size = w.MinimumSize;
                    Paint(w);
                    AllInside(w, "small standings, " + look);
                    w.Size = new Size(1000, 700);
                    Click(w.Tabs.Parts[1]);
                    foreach (ButtonBase by in w.By.Parts)
                    {
                        Click(by);
                        Paint(w);
                        AllInside(w, "wins by " + by.Text + ", " + look);
                    }
                    w.Size = w.MinimumSize;
                    foreach (ButtonBase by in w.By.Parts)
                    {
                        Click(by);
                        Paint(w);
                        AllInside(w, "small wins by " + by.Text + ", " + look);
                        Check(w.Wins.Height >= 2 * w.Wins.RowHeight, "with room for some rows, " + look + ": " + w.Wins.Height + " of " + w.Wins.RowHeight);
                    }
                    Rectangle row = w.Wins.RowAt(0);
                    Check(w.Wins.ClientSize.Width >= row.Right && w.Wins.AutoScrollMinSize.Width == 0, "rows never scroll sideways, " + look);
                    return true;
                }), "the standings open and close, " + look);
                Check(Drive(() => CullWindow.Show(null, newLook, images, false, null), delegate
                {
                    var w = Find<CullWindow>();
                    if (w == null || !Settled(w.Grid)) return false;
                    Click(w.Grid, 1);
                    Paint(w);
                    AllInside(w, "cull, " + look);
                    w.Size = w.MinimumSize;
                    Paint(w);
                    AllInside(w, "small cull, " + look);
                    return true;
                }), "the cull opens and closes, " + look);
            }
        Check(Drive(() => StandingsWindow.Show(null, false, new Standings(), null, null), delegate
        {
            var w = Find<StandingsWindow>();
            if (w == null) return false;
            Paint(w);
            Check(!w.CopyButton.Enabled && !w.CsvButton.Enabled, "standings of nothing");
            return true;
        }), "empty standings open and close");
    }

    // Nothing sticks out of the window or lies over something else.
    static void AllInside(Form w, string what)
    {
        var shown = w.Controls.Cast<Control>().Where(c => c.Visible && c.Width > 0 && c.Height > 0).ToList();
        var bad = shown.Where(c => !w.ClientRectangle.Contains(c.Bounds) || shown.Any(o => o != c && o.Bounds.IntersectsWith(c.Bounds))).ToList();
        Check(bad.Count == 0, "everything has its own place, " + what + string.Concat(bad.Select(c => " [" + c.GetType().Name + " " + c.Text + " " + c.Bounds + "]")));
    }

    static void CopyFromWindow()
    {
        string folder = Path.Combine(_temp, "from window");
        Directory.CreateDirectory(folder);
        Notice told = null;
        string opened = null;
        Standings s = Eight();
        using (var w = new StandingsWindow(null, false, s, null, (n, owner) => { told = n; return DialogResult.OK; }))
        {
            w.PickFolder = () => folder;
            string gone = null;
            var ask = w.Ask;
            w.Ask = (n, o) => { gone = n.Title; return DialogResult.OK; };
            w.ShowFile(Path.Combine(_temp, "gone.png"));
            w.Ask = ask;
            Check(gone == "The image could not be found", "a file that went away is told");
            w.ShowFile = f => opened = f;
            bool started = false, cancelShown = false;
            w.CopyButton.TextChanged += delegate { cancelShown |= w.CopyButton.Text == "Cancel"; };
            Check(Drive(() => w.ShowDialog(), delegate
            {
                if (started) return told != null;
                Check(w.CountText.Text == "6 images will be copied, 2 can't be." && w.Chooser.Text.StartsWith("Last 8 (8)"), "what will be copied: " + w.CountText.Text);
                w.SelectGroup(2);
                Check(w.CountText.Text == "3 images will be copied, 1 can't be.", "another group: " + w.CountText.Text);
                Key(w.Grid, Keys.Enter);
                Check(opened == s.Groups[0].Entries[0].File, "Enter shows the file");
                opened = null;
                for (int i = 0; i < 3; i++) Key(w.Grid, Keys.Right);
                Key(w.Grid, Keys.Enter);
                Check(w.Grid.Current == 3 && opened == null, "but not one that is gone");
                started = true;
                w.CopyButton.PerformClick();
                return false;
            }), "copied from the window");
            Check(told != null && told.Title == "Copied 3 images" && told.Body.Contains("pic-4.png: In the Recycle Bin") && Directory.GetFiles(folder).Length == 3, "and told: " + (told == null ? "nothing" : told.Text));
            Check(cancelShown, "the button was Cancel meanwhile");
        }
    }

    // The app itself closes while files are copied: it isn't held up.
    static void OwnerClosesWhileCopying()
    {
        string folder = Path.Combine(_temp, "owner closed");
        Directory.CreateDirectory(folder);
        string big = Path.Combine(_temp, "owner big.png");
        File.WriteAllBytes(big, new byte[2000000]);
        var s = new Standings();
        s.Groups.Add(Group("Champion", 300, Enumerable.Range(0, 300).Select(i => Entry(big, 1, LoserFate.Kept)).ToArray()));
        using (var w = new StandingsWindow(null, true, s, null, (n, owner) => DialogResult.OK))
        {
            w.PickFolder = () => folder;
            w.Show();
            w.CopyButton.PerformClick();
            var e = new FormClosingEventArgs(CloseReason.FormOwnerClosing, false);
            Call(w, "OnFormClosing", e);
            int copied = Directory.GetFiles(folder).Length;
            Check(!e.Cancel && copied < 300 && Directory.GetFiles(folder).All(f => new FileInfo(f).Length == 2000000), "the app can close, and no half file is left, of " + copied);
            Check(WaitFor(() => w.IsDisposed) && Directory.GetFiles(folder).Length == copied, "the window closes by itself then");
        }
    }

    static void CloseWhileCopying()
    {
        string folder = Path.Combine(_temp, "closed");
        Directory.CreateDirectory(folder);
        string big = Path.Combine(_temp, "big.png");
        File.WriteAllBytes(big, new byte[2000000]);
        var s = new Standings();
        s.Groups.Add(Group("Champion", 300, Enumerable.Range(0, 300).Select(i => Entry(big, 1, LoserFate.Kept)).ToArray()));
        int asked = 0, closings = 0;
        using (var w = new StandingsWindow(null, true, s, null, (n, owner) => { asked++; return DialogResult.OK; }))
        {
            w.PickFolder = () => folder;
            bool started = false, closing = false;
            w.FormClosing += (o, e) => closings++;
            w.CountText.TextChanged += delegate
            {
                if (closing || !w.CountText.Text.StartsWith("Copying ")) return;
                closing = true;
                w.CloseButton.PerformClick();
            };
            Check(Drive(() => w.ShowDialog(), delegate
            {
                if (!started) { started = true; w.CopyButton.PerformClick(); }
                return false; // it closes by itself
            }), "the window closes while it copies");
            var files = Directory.GetFiles(folder);
            Check(closing && closings == 2 && asked == 0, "after the current file, without a question: " + closings + ", " + asked);
            Check(files.Length > 0 && files.Length < 300 && files.All(f => new FileInfo(f).Length == 2000000), "no half file is left, of " + files.Length);
        }
    }

    static void Key(TallyList list, Keys key) { Call(list, "OnKeyDown", new KeyEventArgs(key)); }

    static void WinsShown()
    {
        foreach (bool newLook in new[] { false, true })
            using (var w = new StandingsWindow(null, newLook, Eight(), null, null))
            {
                w.Show();
                string images = w.Line.Text;
                Check(w.Grid.Visible && !w.Wins.Visible && !w.By.Visible && w.Tabs.Selected == 0, "the images come first");
                Click(w.Tabs.Parts[1]);
                Check(!w.Grid.Visible && w.Wins.Visible && w.By.Visible && !w.CopyButton.Visible && !w.Chooser.Visible && !w.CountText.Visible && w.CsvButton.Visible, "the other tab has its own controls");
                Check(w.By.Selected == 0 && w.Wins.Count == 2 && w.Line.Text.Contains("hint, not a test") && w.Line.Text.Contains("\n100 matches between images from the same folder aren't counted.\nEarlier matches"), "wins by folder, and what isn't counted: " + w.Line.Text);
                Check(w.Wins.AccessibilityObject.GetChild(0).Name == @"C:\one\out, Won 200 of 300 matches, 67%" && w.Wins.TipOf(1).StartsWith("C:\\two\\out\n"), "the whole path is told: " + w.Wins.AccessibilityObject.GetChild(0).Name);
                Click(w.By.Parts[2]);
                Check(w.By.Selected == 2 && w.Wins.Count > 30 && w.Wins.AccessibleName == "Wins by model" && w.Line.Text.Contains("because a file doesn't tell its model") && w.Line.Text.Contains("because the settings weren't recorded"), "by model: " + w.Line.Text);
                int last = w.Wins.Count - 1;
                Check(w.Wins.AccessibilityObject.GetChildCount() == last + 1 && w.Wins.AccessibilityObject.Role == AccessibleRole.List && w.Wins.AccessibilityObject.GetChild(last).Name.EndsWith(", Too few to tell"), "too few is told: " + w.Wins.AccessibilityObject.GetChild(last).Name);
                Check(w.By.Parts.All(b => (newLook ? b.AccessibilityObject.Role : b.AccessibleRole) == AccessibleRole.RadioButton) && w.By.Parts.Select(b => newLook ? (b.AccessibilityObject.State & AccessibleStates.Checked) != 0 : ((CheckBox)b).Checked).SequenceEqual(new[] { false, false, true, false }), "screen readers are told which one is picked");
                Click(w.Tabs.Parts[0]);
                Check(w.Grid.Visible && !w.Wins.Visible && !w.By.Visible && w.CopyButton.Visible && w.CsvButton.Enabled && w.Line.Text == images, "and back");
                Click(w.Tabs.Parts[1]);
                Check(w.By.Selected == 2 && w.Wins.Count > 30, "the choice stays");
            }
    }

    static void WinsByKeys()
    {
        using (var w = new StandingsWindow(null, true, Eight(), null, null))
        {
            w.Show();
            Click(w.Tabs.Parts[1]);
            Click(w.By.Parts[2]);
            TallyList list = w.Wins;
            Func<bool> inView = () => list.RowAt(list.Current).Top >= 0 && list.RowAt(list.Current).Bottom <= list.ClientSize.Height;
            Key(list, Keys.Up);
            Check(list.Current == 0 && list.ScrollY == 0, "up at the first stays");
            bool seen = true;
            for (int i = 1; i < list.Count; i++) { Key(list, Keys.Down); seen &= list.Current == i && inView(); }
            Check(seen && list.ScrollY > 0, "down goes through all of them, each in view");
            Key(list, Keys.Down);
            Check(list.Current == list.Count - 1, "and stops at the last");
            Key(list, Keys.PageUp);
            Check(list.Current < list.Count - 2 && inView(), "a page up");
            Key(list, Keys.Home);
            Check(list.Current == 0 && list.ScrollY == 0, "Home");
            Key(list, Keys.End);
            Check(list.Current == list.Count - 1 && inView(), "End");
            Rectangle r = list.RowAt(list.Current - 1);
            Call(list, "OnMouseDown", new MouseEventArgs(MouseButtons.Left, 1, r.X + 5, r.Y + 5, 0));
            Check(list.Current == list.Count - 2, "a click");
            Click(w.By.Parts[3]);
            Check(list.Current == 0 && list.ScrollY == 0 && list.Count == 2, "another choice starts at the top");
        }
    }

    static void WinsCsv()
    {
        string file = Path.Combine(_temp, "wins.csv");
        Notice told = null;
        Standings s = Eight();
        using (var w = new StandingsWindow(null, false, s, null, (n, owner) => { told = n; return DialogResult.OK; }))
        {
            w.PickCsv = () => file;
            w.Show();
            Click(w.Tabs.Parts[1]);
            Click(w.By.Parts[1]);
            w.CsvButton.PerformClick();
            Check(told == null && File.ReadAllBytes(file)[0] == 0xEF && File.ReadAllText(file) == Tally.Of(s.Results, TallyBy.Lora).ToCsv() && File.ReadAllText(file).StartsWith("LoRA,"), "the CSV has the wins that are shown");
            w.PickCsv = () => _temp; // a folder
            w.CsvButton.PerformClick();
            Check(told != null && told.Title == "Couldn't save the wins", "wins that can't be written are told");
            Click(w.Tabs.Parts[0]);
            w.PickCsv = () => file;
            w.CsvButton.PerformClick();
            Check(File.ReadAllText(file) == s.ToCsv(), "on the images' tab it is the standings");
        }
    }

    static void NoWins()
    {
        Standings s = Eight();
        s.Results = Enumerable.Range(0, 12).Select(i => new MatchResult { Left = @"C:\a\" + i + ".png", Right = @"C:\a\b" + i + ".png", Outcome = MatchOutcome.Left, LeftMade = ShortSettings.Of("orchard", "euler", new string[0]), RightMade = ShortSettings.Of("meadow", null, new string[0]) }).ToList();
        using (var w = new StandingsWindow(null, true, s, null, null))
        {
            w.Show();
            Click(w.Tabs.Parts[1]);
            Check(w.By.Selected == 2 && w.Wins.Count == 2 && w.CsvButton.Enabled, "opens on the first choice that has something: " + w.By.Selected);
            Click(w.By.Parts[0]);
            Paint(w);
            Key(w.Wins, Keys.Down);
            Key(w.Wins, Keys.End);
            Check(w.Wins.Count == 0 && !w.CsvButton.Enabled && w.Wins.Current == -1 && w.Wins.AccessibilityObject.Description.Contains("no match was between two different groups"), "nothing to compare is said");
            Click(w.By.Parts[3]);
            Check(w.Wins.AccessibilityObject.Description.Contains("PNG files"), "and where settings come from");
            Click(w.Tabs.Parts[0]);
            Check(w.CsvButton.Enabled, "the standings can still be saved");
        }
    }

    static void TabsWhileCopying()
    {
        string folder = Path.Combine(_temp, "tabs");
        Directory.CreateDirectory(folder);
        bool told = false, off = false;
        using (var w = new StandingsWindow(null, true, Eight(), null, (n, owner) => { told = true; return DialogResult.OK; }))
        {
            w.PickFolder = () => folder;
            w.Show();
            w.CopyButton.TextChanged += delegate { off |= w.CopyButton.Text == "Cancel"; };
            w.CopyButton.PerformClick();
            off &= !w.Tabs.Enabled;
            Check(WaitFor(() => told) && off && w.Tabs.Enabled, "the tabs are off while files are copied, so Cancel stays in view");
        }
    }

    static void Csv()
    {
        string file = Path.Combine(_temp, "standings.csv");
        Notice told = null;
        Standings s = Eight();
        using (var w = new StandingsWindow(null, false, s, null, (n, owner) => { told = n; return DialogResult.OK; }))
        {
            w.PickCsv = () => file;
            w.Show();
            w.CsvButton.PerformClick();
            byte[] b = File.ReadAllBytes(file);
            Check(told == null && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF && File.ReadAllText(file) == s.ToCsv(), "CSV with a mark for UTF-8");
            w.PickCsv = () => _temp; // a folder
            w.CsvButton.PerformClick();
            Check(told != null && told.Title == "Couldn't save the standings", "a CSV that can't be written is told");
        }
    }
}
