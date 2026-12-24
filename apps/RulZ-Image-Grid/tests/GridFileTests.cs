// Tests for 1.9.0 that need no window: the .rulzgrid file, the paths in it, where images are looked for, finding moved
// ones, and what counts as unsaved. Run from ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using RulZImageGrid;

static class GridFileTests
{
    static Action<bool, string> Check;

    public static void Run(string dir, Action<bool, string> check)
    {
        Check = check;
        dir = Path.Combine(dir, "grid files");
        Directory.CreateDirectory(dir);
        dir = Path.GetFullPath(dir); // the temp folder's path can be a short one (RUNNER~1)
        // Whatever drives this PC has: D: can be a network drive here.
        WithDrives(new Dictionary<char, string>(), () => All(dir));
    }

    static void All(string dir)
    {
        PathForms();
        RelativeForms();
        NetworkDrives();
        RoundTrip(dir);
        OtherCultures(dir);
        Damaged();
        ShapeOptions();
        DetailOptions();
        BeforeShapeOptions();
        BeforeDetails();
        NewerFormat();
        Writing(dir);
        WhereImagesAre();
        HostilePaths();
        AllowedShares();
        SizesNow(dir);
        FindingMoved(dir);
        WhatIsUnsaved();
        OwnOptions();
    }

    /// <summary>Saves a plain picture of this size.</summary>
    internal static string Picture(string path, int w, int h)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w, h, 96, 96, PixelFormats.Bgr24, null, new byte[w * h * 3], w * 3)));
        using (var fs = File.Create(path)) enc.Save(fs);
        return path;
    }

    static Cell At(string path, string text = null, int w = 40, int h = 30, int orientation = 1) =>
        Cell.New(new ImageRecord(path, Path.GetFileNameWithoutExtension(path.Substring(path.LastIndexOf('\\') + 1)), w, h, orientation), text);

    static SavedGrid Parse(string json) => GridFile.Parse(Encoding.UTF8.GetBytes(json));

    /// <summary>The message for a file that is refused; null when it opens, and the kind of error when it isn't the expected one.</summary>
    static string Refusal(Action open)
    {
        try { open(); return null; }
        catch (GridFileException ex) { return ex.Message; }
        catch (Exception ex) { return "UNEXPECTED " + ex; }
    }

    static bool Refused(string message) => message != null && !message.StartsWith("UNEXPECTED");

    // Paths are judged by their text: one plain form, and nothing for a device or a name no file can have.
    static void PathForms()
    {
        foreach (var (path, want) in new[]
        {
            (@"C:\a\b.png", @"C:\a\b.png"), ("C:/a/b.png", @"C:\a\b.png"), (@"C:\a\.\x\..\b.png", @"C:\a\b.png"), (@"C:\..\..\b.png", @"C:\b.png"),
            (@"C:\a\\b.png", @"C:\a\b.png"), (@"\\?\C:\a\b.png", @"C:\a\b.png"), (@"\\srv\share\b.png", @"\\srv\share\b.png"),
            ("//srv/share/b.png", @"\\srv\share\b.png"), (@"\/srv\share/b.png", @"\\srv\share\b.png"), (@"\\?\UNC\srv\share\b.png", @"\\srv\share\b.png"),
            (@"//?/unc/srv/share/b.png", @"\\srv\share\b.png"), (@"\\srv\share\..\..\b.png", @"\\srv\share\b.png"),
            (@"C:\a\console.png", @"C:\a\console.png"), (@"C:\a\.png", @"C:\a\.png"), (@"C:\ü\日本 語.png", @"C:\ü\日本 語.png"),
            (null, null), ("", null), ("b.png", null), (@"a\b.png", null), (@"\a\b.png", null), ("C:b.png", null), (@"C:\", null), (@"\\srv\share", null), (@"\\srv\share\", null),
            (@"\\srv", null), (@"\\.\C:\b.png", null), (@"\\.\pipe\b.png", null), ("//./C:/b.png", null), (@"\\?\GLOBALROOT\Device\Mup\srv\share\b.png", null),
            (@"\\?\Volume{0}\b.png", null), (@"\??\C:\b.png", null), (@"\\?\UNC\?\share\b.png", null), (@"\\?\UNC\.\C:\b.png", null), (@"\\..\share\b.png", null), (@"\\srv\..\b.png", null),
            (@"C:\a\con.png", null), (@"C:\aux\b.png", null), (@"C:\a\COM1.png", null), ("C:\\a\\lpt\u00B9.png", null), (@"C:\a\nul .png", null),
            (@"C:\a\b.png:x.png", null), (@"C:\a\b.png.", null), (@"C:\a \b.png", null), (@"C:\.. \b.png", null), (@"C:\a\...\b.png", null), (@"C:\a\*.png", null),
            ("C:\\a\0\\b.png", null), ("C:\\a\n.png", null), ("file:///C:/b.png", null), ("http://srv/b.png", null), ("1:\\b.png", null), ("é:\\b.png", null),
            ("C:\\" + new string('a', 33000) + ".png", null),
        })
            Check(GridPaths.Normalize(path) == want, $"the plain form of {(path?.Length > 99 ? "a very long path" : path)}: {GridPaths.Normalize(path)}");
    }

    static void RelativeForms()
    {
        foreach (var (folder, path, want) in new[]
        {
            (@"C:\g", "b.png", @"C:\g\b.png"), (@"C:\g", @"sub/b.png", @"C:\g\sub\b.png"), (@"C:\g\h", @"..\b.png", @"C:\g\b.png"), (@"C:", "b.png", @"C:\b.png"),
            (@"C:\g", @"..\..\..\b.png", @"C:\b.png"), (@"\\srv\share", @"..\..\other\b.png", @"\\srv\share\other\b.png"),
            (@"C:\g", @"\b.png", null), (@"C:\g", "/b.png", null), (@"C:\g", @"\\srv\share\b.png", null), (@"C:\g", "//srv/share/b.png", null),
            (@"C:\g", @"D:\b.png", null), (@"C:\g", "D:b.png", null), (@"C:\g", @"\\?\UNC\srv\share\b.png", null), (@"C:\g", @"\\.\nul", null),
            (@"C:\g", "nul", null), (@"C:\g", @"x\con.png", null), (@"C:\g", "", null), (@"C:\g", null, null), (@"C:\g", "b.png:x.png", null), (@"C:\g", "..", null + ""),
        })
            Check((GridPaths.Combine(folder, path) ?? "") == (want ?? ""), $"{path} from {folder}: {GridPaths.Combine(folder, path)}");

        foreach (var (folder, path, want) in new[]
        {
            (@"C:\g", @"C:\g\b.png", "b.png"), (@"C:\g", @"C:\g\sub\b.png", @"sub\b.png"), (@"C:\g\h", @"C:\x\b.png", @"..\..\x\b.png"), (@"c:\G", @"C:\g\b.png", "b.png"),
            (@"C:\g", @"C:\gg\b.png", @"..\gg\b.png"), (@"C:", @"C:\b.png", "b.png"), (@"C:\g", @"D:\g\b.png", null), (@"C:\g", @"\\srv\share\b.png", null),
            (@"\\srv\share", @"\\srv\share\b.png", "b.png"), (@"\\srv\share\g", @"\\SRV\share\b.png", @"..\b.png"), (@"\\srv\share\g", @"\\srv\other\b.png", null),
        })
        {
            string got = GridPaths.Relative(folder, path);
            Check(got == want, $"the way from {folder} to {path}: {got}");
            if (got != null) Check(string.Equals(GridPaths.Combine(folder, got), path, StringComparison.OrdinalIgnoreCase), "and it leads there");
        }
    }

    /// <summary>Runs with these drive letters standing for shares.</summary>
    static void WithDrives(Dictionary<char, string> drives, Action act)
    {
        var usual = GridPaths.DriveShare;
        GridPaths.DriveShare = c => drives.TryGetValue(c, out string share) ? share : null;
        try { act(); }
        finally { GridPaths.DriveShare = usual; }
    }

    static void NetworkDrives()
    {
        if (Environment.OSVersion.Platform == PlatformID.Win32NT)
        {
            string own = Path.GetFullPath(Environment.GetFolderPath(Environment.SpecialFolder.Windows));
            Check(GridPaths.FindDriveShare(own[0]) == null, "Windows' own drive is not on the network: " + GridPaths.FindDriveShare(own[0]));
        }
        WithDrives(new Dictionary<char, string> { ['Z'] = @"\\srv\share" }, () =>
        {
            Check(GridPaths.Share(@"z:\b.png") == @"\\srv\share" && GridPaths.Share(@"C:\b.png") == null && GridPaths.Share(@"\\a\b\c.png") == @"\\a\b", "a path's share is known");
        });
    }

    // Everything a grid file keeps comes back.
    static void RoundTrip(string dir)
    {
        string path = Path.Combine(dir, "round.rulzgrid"), at = GridPaths.Normalize(path), folder = at == null ? null : GridPaths.Folder(at);
        const string odd = "\"quoted\" \\ back/slash \t tab \r\n line \u2028 日本語 עברית \u202E \U0001F600 </script> \\/Date(0)\\/ \0 \uD800 end";
        // Every option in turn away from its default, so one that isn't written shows.
        foreach (var f in typeof(GridSettings).GetFields().Where(f => f.Name != "Transparent")) // that one goes with its color: below
        {
            var s = new GridSettings();
            object v = f.GetValue(s);
            f.SetValue(s, v is bool b ? !b : v is int i ? i + 1 : v is double d ? d + 1.5 : v is Color ? Colors.Black : f.FieldType == typeof(Rect?) ? new Rect(1.0 / 3, 0.1, 2.0 / 7, 0.1 + 0.2) : (object)new List<string> { odd, "", " x " });
            var back = Parse(GridFile.Compose(new GridState(new Cell[0], s), path)).Settings;
            Check(back.SameAs(s) && Equals(f.GetValue(back) as List<string> != null ? string.Join("|", (List<string>)f.GetValue(back)) : f.GetValue(back),
                f.GetValue(s) as List<string> != null ? string.Join("|", (List<string>)f.GetValue(s)) : f.GetValue(s)), $"{f.Name} is kept");
        }
        foreach (var b in MainWindow.Backgrounds)
        {
            var back = Parse(GridFile.Compose(new GridState(new Cell[0], new GridSettings { Background = b.Color, Transparent = b.Transparent }), path)).Settings;
            Check(back.Background == b.Color && back.Transparent == b.Transparent, b.Name + " is kept");
        }

        string near = folder == null ? @"C:\pictures" : folder;
        var cells = new[]
        {
            At(near + @"\a.png"), Cell.Gap(), At(near + @"\sub\b.jpg", ""), At(near + @"\it's 日本語 😀 #1.png", odd, 123, 4567, 6), At(@"Q:\else\c.webp", "x"),
            At(@"\\srv\share\d.png"), Cell.Gap(),
        };
        string json = GridFile.Compose(new GridState(cells, new GridSettings()), path);
        var saved = Parse(json).Cells;
        Check(saved.Count == 7 && saved.Select(c => c.IsGap).SequenceEqual(cells.Select(c => c.IsEmpty)), "empty slots stay where they are");
        Check(saved[0].Text == null && saved[2].Text == "" && saved[3].Text == odd && saved[4].Text == "x", "the file name, no text and odd text are told apart");
        Check(saved[3].Width == 123 && saved[3].Height == 4567 && saved[3].Orientation == 6 && saved[3].Full == cells[3].Image.Path, "size, orientation and path are kept");
        if (folder != null) Check(saved[0].Relative == "a.png" && saved[2].Relative == @"sub\b.jpg", "with the way from the grid file");
        Check(saved[4].Relative == null && saved[5].Relative == null && saved[5].Full == @"\\srv\share\d.png", "and only the full path on another drive");
        // Halves of surrogate pairs: .NET's reader would replace them, so it must never see one. Whole pairs it can have.
        const string halves = "\uD800 \uDC00\uD800 \uFDD0 \uFDD0d800 \U0001F600 \\ud800";
        json = GridFile.Compose(new GridState(new[] { At(near + "\\\uD83D.png", halves) }, new GridSettings { ColLabels = new List<string> { halves } }), path);
        var grid = Parse(json);
        Check(grid.Cells[0].Text == halves && grid.Settings.ColLabels[0] == halves && grid.Cells[0].Full == near + "\\\uD83D.png", "halves of characters come back, also in a file name");
        string hidden = GridFile.HideHalves(json);
        Check(!System.Text.RegularExpressions.Regex.IsMatch(hidden, @"(?<!\\)\\u[dD][89a-fA-F]"), "and the reader gets none: " + hidden);
        Check(GridFile.HideHalves(@"""\uD83D\uDE00 \\ud800""") == @"""\uD83D\uDE00 \\ud800""", "whole pairs and written-out numbers are left alone");
        json = GridFile.Compose(new GridState(cells, new GridSettings()), path);
        Check(json.IndexOf('\0') < 0 && json.StartsWith("{\n  \"format\": 3,"), "the format comes first");
    }

    // A comma as the decimal separator, or another calendar, changes nothing in the file.
    static void OtherCultures(string dir)
    {
        var usual = Thread.CurrentThread.CurrentCulture;
        var s = new GridSettings { CaptionFont = 12.5, LabelFont = 1000.25, Padding = 1234 };
        string path = Path.Combine(dir, "c.rulzgrid"), plain = GridFile.Compose(new GridState(new[] { At(@"C:\a.png", null, 12345, 6789) }, s), path);
        try
        {
            foreach (var name in new[] { "de-DE", "ar-SA", "tr-TR", "fa-IR" })
            {
                Thread.CurrentThread.CurrentCulture = new CultureInfo(name);
                string json = GridFile.Compose(new GridState(new[] { At(@"C:\a.png", null, 12345, 6789) }, s), path);
                Check(json == plain, "the file is the same in " + name);
                Check(Parse(json).Settings.SameAs(s), "and reads the same in " + name);
            }
        }
        finally { Thread.CurrentThread.CurrentCulture = usual; }
    }

    const string GoodCell = "{ \"relative\": \"a.png\", \"full\": \"C:\\\\g\\\\a.png\", \"width\": 40, \"height\": 30, \"orientation\": 1 }";

    static string Good(string cells = GoodCell) =>
        GridFile.Compose(new GridState(new Cell[0], new GridSettings()), @"C:\g\x.rulzgrid").Replace("\"cells\": []", "\"cells\": [" + cells + "]");

    static void Damaged()
    {
        Check(Refusal(() => Parse(Good())) == null, "the file the others are made from opens: " + Refusal(() => Parse(Good())));
        Check(Refusal(() => Parse("\uFEFF" + Good())) == null, "a mark at the start, as some editors add, is no problem");
        Check(Refusal(() => Parse(Good().Replace("\"padding\"", "\"later\": { \"x\": [1, null] },\n \"padding\"").Replace("{ \"relative\"", "{ \"crop\": 5, \"relative\"").Replace("\"cells\"", "\"more\": 1, \"cells\""))) == null, "what this version doesn't know is ignored");

        foreach (var text in new[] { "", " ", "null", "1", "\"x\"", "[]", "{}", "{", "not json", "\0\0\0", "{ \"format\": 1 }", "{ \"format\": 2 }", "{ \"format\": 3 }", "{ \"format\": \"1\" }", "{ \"format\": null }", "{ \"format\": 0 }",
                     "{ \"format\": -1 }", "{ \"format\": 1.5 }", "{ \"format\": true }", "{ \"format\": {} }", new string('[', 5000), "{ \"format\": 1, \"x\": " + new string('[', 5000) + new string(']', 5000) + " }" })
        {
            string said = Refusal(() => Parse(text));
            Check(Refused(said), $"refused: {(text.Length > 60 ? text.Substring(0, 60) : text)}: {said}");
        }
        string whole = Good();
        for (int n = 0; n < whole.TrimEnd().Length; n += 7)
        {
            string said = Refusal(() => Parse(whole.Substring(0, n)));
            Check(Refused(said), $"a file cut off after {n} characters is refused: {said}");
        }
        Check(Refused(Refusal(() => GridFile.Parse(new byte[] { 0x7B, 0xFF, 0xFE, 0x7D }))), "text that isn't UTF-8 is refused");
        Check(Refused(Refusal(() => GridFile.Parse(Enumerable.Range(0, 5000).Select(i => (byte)(i * 7)).ToArray()))), "so is any other file");

        // A member of the wrong kind, out of its limits, or missing.
        foreach (var name in new[] { "columns", "keepRowsAndColumns", "padding", "background", "textColor", "enlarge", "rowHeight", "crop", "detailPlace", "detailOutline", "showText", "textSize", "textLines", "showColumnLabels", "showRowLabels",
                     "labelSize", "sizesByHand", "columnLabels", "rowLabels" })
        {
            string line = whole.Split('\n').Single(l => l.TrimStart().StartsWith("\"" + name + "\":"));
            foreach (var v in new[] { "null", "{}", "[1]", "\"5x\"", "-1", "1e999", "99999999999999999999", "NaN", "Infinity" })
            {
                string said = Refusal(() => Parse(whole.Replace(line, "\"" + name + "\": " + v + ",")).Settings.ToString());
                Check(Refused(said), $"{name} = {v} is refused: {said}");
            }
            string without = whole.Replace(line, name == "sizesByHand" ? "\"x\": 1" : "");
            Check(Refused(Refusal(() => Parse(without))) && Refusal(() => Parse(without)).Contains(name), $"without {name} it is refused, by name");
        }
        foreach (var (name, v) in new[] { ("columns", "0"), ("columns", "101"), ("columns", "2.5"), ("padding", "5001"), ("textSize", "3.9"), ("textSize", "2001"), ("textLines", "7"), ("labelSize", "0") })
        {
            string line = whole.Split('\n').Single(l => l.TrimStart().StartsWith("\"" + name + "\":"));
            Check(Refused(Refusal(() => Parse(whole.Replace(line, "\"" + name + "\": " + v + ",")))), $"{name} = {v} is out of its limits");
        }
        foreach (var bad in new[]
        {
            "1", "\"a.png\"", "[]", "{}", "false",
            GoodCell.Replace("40", "0"), GoodCell.Replace("40", "-5"), GoodCell.Replace("40", "1000001"), GoodCell.Replace("40", "1.5"), GoodCell.Replace("40", "\"40\""), GoodCell.Replace("\"width\": 40, ", ""),
            GoodCell.Replace("30", "null"), GoodCell.Replace("\"orientation\": 1", "\"orientation\": 9"), GoodCell.Replace("\"orientation\": 1", "\"text\": 5, \"orientation\": 1"),
            GoodCell.Replace("\"a.png\"", "5"), GoodCell.Replace("\"a.png\"", "\"\""), GoodCell.Replace("\"a.png\"", "null").Replace("\"full\": \"C:\\\\g\\\\a.png\"", "\"full\": null"),
            GoodCell.Replace("\"orientation\": 1", "\"orientation\": 1, \"text\": \"" + new string('x', GridFile.MaxText + 1) + "\""),
        })
            Check(Refused(Refusal(() => Parse(Good(bad)))), "a slot like this is refused: " + (bad.Length > 150 ? "a very long text" : bad));

        Check(Refused(Refusal(() => Parse(Good(string.Join(",", Enumerable.Repeat("null", GridFile.MaxCells + 1)))))), "too many slots are refused");
        Check(Refusal(() => Parse(Good(string.Join(",", Enumerable.Repeat("null", GridFile.MaxCells))))) == null, "the most there can be are not");
        Check(Refused(Refusal(() => Parse(Good(GoodCell.Replace("\"orientation\": 1", "\"later\": \"\\/Date(1)\\/\", \"orientation\": 1"))))), "text the reader makes a date of is refused");
    }

    // Row height and crop, new in format 2: written by name, and any other name is refused.
    static void ShapeOptions()
    {
        var names = new[] { "off", "1:1", "4:5", "3:4", "2:3", "3:2", "4:3", "16:9", "9:16" };
        for (int i = 0; i < names.Length; i++)
            foreach (bool fit in new[] { false, true })
            {
                string json = GridFile.Compose(new GridState(new Cell[0], new GridSettings { FitRows = fit, CropShape = i }), @"C:\g\x.rulzgrid");
                Check(json.Contains("\"rowHeight\": \"" + (fit ? "fit" : "same") + "\"") && json.Contains("\"crop\": \"" + names[i] + "\""), $"{names[i]} is written by its name");
                var back = Parse(json).Settings;
                Check(back.FitRows == fit && back.CropShape == i, $"{names[i]} comes back ({back.CropShape}, {back.FitRows})");
            }
        foreach (var (name, was, words) in new[] { ("rowHeight", "same", "row heights"), ("crop", "off", "shapes") })
            foreach (var bad in new[] { "", "Fit", "OFF", "1:2", "1", " fit", "4:5 " })
            {
                string said = Refusal(() => Parse(Good().Replace($"\"{name}\": \"{was}\"", $"\"{name}\": \"{bad}\"")));
                Check(Refused(said) && said.Contains("damaged") && said.Contains(name) && said.Contains(words), $"{name} \"{bad}\" is damaged: {said}");
            }
    }

    // A file as 1.9.0 to 1.11.0 write it.
    const string Format1 = @"{
  ""format"": 1,
  ""app"": ""RulZ Image Grid 1.11.0"",
  ""settings"": {
    ""columns"": 2,
    ""keepRowsAndColumns"": false,
    ""padding"": 31,
    ""background"": ""#2B2B2B"",
    ""textColor"": ""white"",
    ""enlarge"": false,
    ""showText"": true,
    ""textSize"": 18,
    ""textLines"": 2,
    ""showColumnLabels"": true,
    ""showRowLabels"": false,
    ""labelSize"": 40,
    ""sizesByHand"": true
  },
  ""columnLabels"": [""Left"", ""Right""],
  ""rowLabels"": [],
  ""cells"": [
    { ""relative"": ""a.png"", ""full"": ""C:\\g\\a.png"", ""width"": 40, ""height"": 30, ""orientation"": 1 },
    null,
    { ""relative"": ""b.jpg"", ""full"": ""C:\\g\\b.jpg"", ""width"": 30, ""height"": 40, ""orientation"": 6, ""text"": ""My text"" }
  ]
}
";

    static void BeforeShapeOptions()
    {
        SavedGrid old = null;
        string said = Refusal(() => old = Parse(Format1.Replace("\r", "")));
        Check(said == null, "a grid file from before 1.13.0 opens: " + said);
        if (old == null) return;
        var want = new GridSettings
        {
            Columns = 2, Padding = 31, Background = Color.FromRgb(0x2B, 0x2B, 0x2B), TextColorMode = 2, Upscale = false, CaptionFont = 18, CaptionLines = 2,
            ShowRowLabels = false, LabelFont = 40, ColLabels = new List<string> { "Left", "Right" }, UserSized = true,
        };
        Check(old.Settings.SameAs(want) && !old.Settings.FitRows && old.Settings.CropShape == 0, "with its options, all rows the same and no crop");
        Check(old.Cells.Count == 3 && old.Cells[1].IsGap && old.Cells[2].Text == "My text" && old.Cells[2].Orientation == 6, "and its images");
        // The options are all that is new, so the same grid saved now is that text with them in it.
        string now = GridFile.Compose(new GridState(new[] { At(@"C:\g\a.png"), Cell.Gap(), At(@"C:\g\b.jpg", "My text", 30, 40, 6) }, want), @"C:\g\x.rulzgrid");
        string Plain(string json) => string.Join("\n", json.Replace("\r", "").Split('\n').Where(l => !l.StartsWith("  \"format\"") && !l.StartsWith("  \"app\"") && !l.Contains("\"rowHeight\"") && !l.Contains("\"crop\"") && !l.Contains("\"detail")));
        Check(Plain(now) == Plain(Format1), "saved again it differs only in the options that are new since:\n" + now);
    }

    // The detail, new in format 3: the area with every digit it has, and any area that can't be one is refused.
    static void DetailOptions()
    {
        SavedGrid Read(string json)
        {
            SavedGrid g = null;
            string said = Refusal(() => g = Parse(json));
            Check(said == null, "a grid with a detail opens: " + said);
            return g ?? new SavedGrid { Settings = new GridSettings() };
        }
        string Write(Rect? area, bool instead = false, bool outline = true) =>
            GridFile.Compose(new GridState(new Cell[0], new GridSettings { Detail = area, DetailInstead = instead, DetailOutline = outline }), @"C:\g\x.rulzgrid");
        Check(Good().Contains("\"detail\": null,") && Good().Contains("\"detailPlace\": \"under\",") && Good().Contains("\"detailOutline\": true,"), "a grid without a detail says so");
        Check(Write(new Rect(0.25, 0.5, 0.125, 0.5), true, false).Contains("\"detail\": { \"x\": 0.25, \"y\": 0.5, \"width\": 0.125, \"height\": 0.5 },\n    \"detailPlace\": \"instead\",\n    \"detailOutline\": false,"), "how a detail is written");
        foreach (bool instead in new[] { false, true })
            foreach (bool outline in new[] { false, true })
            {
                var back = Read(Write(new Rect(0, 0, 1, 1), instead, outline)).Settings;
                Check(back.Detail == new Rect(0, 0, 1, 1) && back.DetailInstead == instead && back.DetailOutline == outline, $"instead {instead}, outline {outline} come back");
            }

        // The shares of every kind of box come back to the last digit, so the pixels do too.
        var random = new Random(5);
        string wrong = null;
        for (int n = 0; n < 3000; n++)
        {
            int w = 1 + random.Next(n % 2 == 0 ? 50 : GridFile.MaxSide), h = 1 + random.Next(n % 3 == 0 ? 50 : GridFile.MaxSide);
            int x = random.Next(w), y = random.Next(h);
            var area = new Int32Rect(x, y, 1 + random.Next(w - x), 1 + random.Next(h - y));
            var share = DetailArea.Share(area, w, h);
            var back = Parse(Write(share)).Settings.Detail;
            if (back != share || DetailArea.In(back.Value, w, h) != area) wrong = wrong ?? $"{area} of {w} x {h}: {share} came back as {back}";
        }
        Check(wrong == null, "an area comes back exactly: " + wrong);

        string whole = Good();
        foreach (var bad in new[]
        {
            "0", "true", "\"0 0 1 1\"", "[0, 0, 1, 1]", "{}", "{ \"x\": 0, \"y\": 0, \"width\": 1 }", "{ \"x\": 0, \"y\": 0, \"width\": 1, \"height\": null }",
            Area("-0.1", "0", "0.5", "0.5"), Area("0", "-1e-9", "0.5", "0.5"), Area("1", "0", "0.5", "0.5"), Area("0", "1", "0.5", "0.5"), Area("0", "0", "0", "0.5"), Area("0", "0", "0.5", "0"), Area("0", "0", "-0.5", "0.5"),
            Area("0", "0", "1.1", "0.5"), Area("0.6", "0", "0.5", "0.5"), Area("0", "0.6", "0.5", "0.5"), Area("NaN", "0", "0.5", "0.5"), Area("0", "0", "Infinity", "0.5"), Area("0", "0", "1e999", "0.5"), Area("\"0\"", "0", "0.5", "0.5"),
        })
        {
            string said = Refusal(() => Parse(whole.Replace("\"detail\": null", "\"detail\": " + bad)));
            Check(Refused(said) && said.Contains("damaged"), $"detail {bad} is refused: {said}");
        }
        Check(Refusal(() => Parse(whole.Replace("\"detail\": null", "\"detail\": " + Area("0.5", "0.5", "0.5", "0.5")))) == null, "the last corner is an area");
        Check(Refusal(() => Parse(whole.Replace("    \"detail\": null,\n", ""))) is string gone && gone.Contains("\"detail\" is missing"), "a file of now that says nothing about it is damaged");
        foreach (var bad in new[] { "", "Under", "over", " instead" })
        {
            string said = Refusal(() => Parse(whole.Replace("\"detailPlace\": \"under\"", $"\"detailPlace\": \"{bad}\"")));
            Check(Refused(said) && said.Contains("damaged") && said.Contains("detailPlace"), $"the place \"{bad}\" is damaged: {said}");
        }
        string Area(string x, string y, string width, string height) => $"{{ \"x\": {x}, \"y\": {y}, \"width\": {width}, \"height\": {height} }}";
    }

    // A file as 1.13.0 writes it.
    const string Format2 = @"{
  ""format"": 2,
  ""app"": ""RulZ Image Grid 1.13.0"",
  ""settings"": {
    ""columns"": 2,
    ""keepRowsAndColumns"": true,
    ""padding"": 12,
    ""background"": ""transparent"",
    ""textColor"": ""auto"",
    ""enlarge"": true,
    ""rowHeight"": ""fit"",
    ""crop"": ""16:9"",
    ""showText"": false,
    ""textSize"": 24.5,
    ""textLines"": 1,
    ""showColumnLabels"": false,
    ""showRowLabels"": true,
    ""labelSize"": 30,
    ""sizesByHand"": false
  },
  ""columnLabels"": [],
  ""rowLabels"": [""One"", """"],
  ""cells"": [
    { ""relative"": ""a.png"", ""full"": ""C:\\g\\a.png"", ""width"": 40, ""height"": 30, ""orientation"": 1 },
    null
  ]
}
";

    static void BeforeDetails()
    {
        SavedGrid old = null;
        string said = Refusal(() => old = Parse(Format2.Replace("\r", "")));
        Check(said == null, "a grid file from 1.13.0 opens: " + said);
        if (old == null) return;
        var want = new GridSettings
        {
            Columns = 2, KeepPlaces = true, Padding = 12, Background = Colors.Transparent, Transparent = true, FitRows = true, CropShape = 7, ShowCaptions = false, CaptionFont = 24.5,
            ShowColLabels = false, RowLabels = new List<string> { "One", "" },
        };
        Check(old.Settings.SameAs(want) && old.Settings.Detail == null && !old.Settings.DetailInstead && old.Settings.DetailOutline, "with its options and no detail");
        Check(old.Cells.Count == 2 && old.Cells[1].IsGap, "and its images");
        string now = GridFile.Compose(new GridState(new[] { At(@"C:\g\a.png"), Cell.Gap() }, want), @"C:\g\x.rulzgrid");
        string Plain(string json) => string.Join("\n", json.Replace("\r", "").Split('\n').Where(l => !l.StartsWith("  \"format\"") && !l.StartsWith("  \"app\"") && !l.Contains("\"detail")));
        Check(Plain(now) == Plain(Format2), "saved again it differs only in the detail's three:\n" + now);
        Check(Refused(Refusal(() => Parse(Format2.Replace("\r", "").Replace("    \"crop\": \"16:9\",\n", "")))), "what a file of then has to have is still asked for");
    }

    // A newer file is refused by its number alone, whatever else is in it.
    static void NewerFormat()
    {
        foreach (var text in new[] { "{ \"format\": 4 }", "{ \"format\": 4, \"cells\": \"another kind\" }", Good().Replace("\"format\": 3", "\"format\": 99"), "{ \"cells\": 5, \"format\": 3000000000 }", "{ \"format\": 1.5e300 }" })
        {
            string said = Refusal(() => Parse(text));
            Check(Refused(said) && said.Contains("Update RulZ Image Grid to open this"), "a newer format asks for an update: " + said);
        }
    }

    static void Writing(string dir)
    {
        string folder = Path.Combine(dir, "writing"), path = Path.Combine(folder, "a.rulzgrid");
        Directory.CreateDirectory(folder);
        GridState Grid(int columns) => new GridState(new[] { At(@"C:\p\a.png") }, new GridSettings { Columns = columns });
        string Files() => string.Join(", ", Directory.GetFileSystemEntries(folder).Select(Path.GetFileName));

        GridFile.Write(Grid(2), path);
        Check(GridFile.Read(path).Settings.Columns == 2 && Files() == "a.rulzgrid", "a grid is written, and nothing else: " + Files());
        GridFile.Write(Grid(3), path);
        Check(GridFile.Read(path).Settings.Columns == 3 && Files() == "a.rulzgrid", "and written again: " + Files());

        // What can't be opened again isn't written, and the file of before stays.
        string Fails(GridState grid, string to)
        {
            try { GridFile.Write(grid, to); return null; }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is GridFileException) { return ex.Message; }
        }
        Check(Fails(new GridState(new[] { At(@"C:\p\a.png", new string('x', GridFile.MaxText + 1)) }, new GridSettings()), path) != null, "too long a text is not saved");
        Check(Fails(new GridState(Enumerable.Range(0, GridFile.MaxCells + 1).Select(i => Cell.Gap()), new GridSettings()), path) != null, "nor too many slots");
        Check(Fails(new GridState(new[] { At(@"\\.\x\a.png") }, new GridSettings()), path) != null, "nor a path that can't be opened again");
        Check(GridFile.Read(path).Settings.Columns == 3 && Files() == "a.rulzgrid", "the file is as it was: " + Files());

        using (new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None))
            Check(Fails(Grid(4), path) != null, "a file another program holds is not replaced");
        Check(GridFile.Read(path).Settings.Columns == 3 && Files() == "a.rulzgrid", "and nothing is left behind: " + Files());
        if (Environment.OSVersion.Platform == PlatformID.Win32NT)
        {
            File.SetAttributes(path, FileAttributes.ReadOnly);
            string said = Fails(Grid(4), path);
            File.SetAttributes(path, FileAttributes.Normal);
            Check(said != null && GridFile.Read(path).Settings.Columns == 3 && Files() == "a.rulzgrid", $"a read-only file is not replaced either: {said}, {Files()}");
        }
        Check(Fails(Grid(4), Path.Combine(folder, "none", "b.rulzgrid")) != null && Files() == "a.rulzgrid", "a folder that isn't there is an error");

        Check(Refused(Refusal(() => GridFile.Read(Path.Combine(folder, "gone.rulzgrid")))), "a file that isn't there says so");
        string big = Path.Combine(folder, "big.rulzgrid");
        using (var fs = File.Create(big)) fs.SetLength(GridFile.MaxBytes + 1);
        Check(Refused(Refusal(() => GridFile.Read(big))), "too big a file is not read");
        Directory.Delete(folder, true);
    }

    /// <summary>Notes every file that is looked at while something runs; only <paramref name="there"/> exist.</summary>
    static List<string> Touched(Action act, params string[] there)
    {
        var exists = Disk.Exists;
        var open = Disk.OpenRead;
        var seen = new List<string>();
        Disk.Exists = p => { lock (seen) seen.Add(p); return there.Contains(p, StringComparer.OrdinalIgnoreCase); };
        Disk.OpenRead = p => { lock (seen) seen.Add(p); throw new IOException("not in this test"); };
        try { act(); }
        finally { Disk.Exists = exists; Disk.OpenRead = open; }
        return seen;
    }

    static SavedGrid Saved(params (string relative, string full)[] images)
    {
        string Json(string s) => s == null ? "null" : "\"" + s.Replace("\\", "\\\\") + "\"";
        return Parse(Good(string.Join(",", images.Select(i => $"{{ \"relative\": {Json(i.relative)}, \"full\": {Json(i.full)}, \"width\": 40, \"height\": 30, \"orientation\": 1 }}"))));
    }

    static void WhereImagesAre()
    {
        SavedImages images = null;
        var grid = Saved(("a.png", @"C:\old\a.png"), ("b.png", @"C:\old\b.png"), ("c.png", @"C:\old\c.png"), (null, @"D:\d.png"));
        var seen = Touched(() => { images = new SavedImages(grid, @"C:\new\x.rulzgrid"); images.Look(() => false); }, @"C:\new\a.png", @"C:\old\a.png", @"C:\old\b.png", @"D:\d.png");
        var (cells, notFound) = images.Cells();
        Check(cells.Select(c => c.Image.Path).SequenceEqual(new[] { @"C:\new\a.png", @"C:\old\b.png", @"C:\old\c.png", @"D:\d.png" }), "the relative path comes first, then the full one: " + string.Join(", ", cells.Select(c => c.Image.Path)));
        Check(notFound.SequenceEqual(new[] { cells[2].Id }) && images.Shares.Count == 0, "one is not found, and nothing is asked");
        Check(seen.Count == 6, "each place is looked at once: " + string.Join(", ", seen));

        // Saved again with one still missing: neither of its places is forgotten.
        var again = Parse(GridFile.Compose(new GridState(cells, new GridSettings()), @"C:\new\y.rulzgrid")).Cells;
        Check(again[2].Relative == "c.png" && again[2].Full == @"C:\old\c.png", $"a missing image keeps both its places ({again[2].Relative}, {again[2].Full})");
        Check(again[0].Relative == "a.png" && again[0].Full == @"C:\new\a.png" && again[1].Relative == @"..\old\b.png", "a found one has its place of now");

        Check(Touched(() => images.Look(() => true)).Count == 0, "a search that is stopped looks no further");
    }

    // Nothing on the network is touched before the user has allowed it, however its path is written.
    static void HostilePaths()
    {
        foreach (var path in new[] { @"\\evil\share\a.png", "//evil/share/a.png", @"\/evil/share\a.png", @"\\?\UNC\evil\share\a.png", "//?/unc/evil/share/a.png", @"\\evil@SSL\share\a.png",
                     @"\\evil\share\x\..\a.png", @"Z:\a.png", @"z:/x/../a.png", @"\\?\Z:\a.png" })
            WithDrives(new Dictionary<char, string> { ['Z'] = @"\\evil\share" }, () =>
            {
                SavedImages images = null;
                List<string> asked = null;
                (List<Cell> cells, List<int> notFound) got = default;
                var seen = Touched(() =>
                {
                    images = new SavedImages(Saved(("a.png", path), (null, path)), @"C:\g\x.rulzgrid");
                    images.Look(() => false);
                    asked = images.Shares;
                    images.RefuseShares();
                    images.LookOnShares(() => true);
                    images.ReadSizes(() => false).Wait();
                    got = images.Cells();
                    foreach (var c in got.cells)
                    {
                        var item = c.ToItem(null);
                        try { ImageLoader.CurrentOrientation(item); Check(false, "a refused image is not opened"); }
                        catch (IOException) { }
                    }
                });
                Check(seen.SequenceEqual(new[] { @"C:\g\a.png" }), $"{path} is not touched, only the place next to the grid file: {string.Join(", ", seen)}");
                Check(asked.Count == 1 && asked[0].StartsWith(@"\\evil"), "the question names the server: " + string.Join(", ", asked));
                Check(got.cells.Count == 2 && got.cells.All(c => c.Image.Refused) && got.notFound.Count == 0, "the images keep their slots, marked");
                var again = Parse(GridFile.Compose(new GridState(got.cells, new GridSettings()), @"C:\g\y.rulzgrid")).Cells;
                Check(again.All(c => c.Full == GridPaths.Normalize(path)), "and their paths, when the grid is saved again");
            });

        // Not a relative path, a device, or not an image: the file is refused, and nothing is touched.
        foreach (var (relative, full) in new[]
        {
            (@"\\evil\share\a.png", @"C:\a.png"), ("//evil/share/a.png", @"C:\a.png"), (@"\a.png", @"C:\a.png"), (@"C:\a.png", @"C:\a.png"), ("C:a.png", @"C:\a.png"), (@"\\?\C:\a.png", null),
            ("con.png", null), (@"nul\a.png", null), ("a.png:b.png", null), (null, "a.png"), (null, @"\\.\C:\a.png"), (null, @"\\.\UNC\evil\share\a.png"), (null, @"\\?\GLOBALROOT\Device\Mup\evil\share\a.png"),
            (null, "file://evil/share/a.png"), (null, "https://evil/a.png"), ("a.exe", null), (null, @"C:\Windows\win.ini"), (null, @"C:\a"), ("a.lnk", null), (null, @"\\evil\share\a.png\"),
        })
        {
            string said = null;
            var seen = Touched(() => said = Refusal(() => new SavedImages(Saved((relative, full)), @"C:\g\x.rulzgrid")));
            if (full != null && full.EndsWith(@"\")) Check(seen.Count == 0, "a path that ends in a slash touches nothing"); // the same file as without it
            else Check(Refused(said) && seen.Count == 0, $"refused, and nothing touched: {relative} {full}: {said}, {string.Join(", ", seen)}");
        }
    }

    static void AllowedShares()
    {
        // Hundreds of files in two shares are two lines in the question.
        SavedImages images = null;
        var many = Enumerable.Range(0, 300).Select(i => ((string)null, (i % 2 == 0 ? @"\\one\s\" : @"\\TWO\t\") + i + ".png")).Concat(new[] { ((string)null, @"\\ONE\S\more.png") }).ToArray();
        var seen = Touched(() => { images = new SavedImages(Saved(many), @"C:\g\x.rulzgrid"); images.Look(() => false); });
        Check(seen.Count == 0 && images.Shares.Count == 2, "the question lists shares, not files: " + string.Join(", ", images.Shares));
        seen = Touched(() => images.LookOnShares(() => false), @"\\one\s\0.png");
        var (cells, notFound) = images.Cells();
        Check(seen.Count == 301 && notFound.Count == 300 && cells.All(c => !c.Image.Refused), "once allowed, each is looked for");

        // The grid file's own share needs no question; another share of that server does.
        seen = Touched(() => { images = new SavedImages(Saved(("a.png", @"\\srv\share\a.png"), (@"..\..\..\b.png", @"\\SRV\Share\x\b.png"), (null, @"\\srv\other\c.png")), @"\\srv\share\g\x.rulzgrid"); images.Look(() => false); });
        Check(images.Shares.SequenceEqual(new[] { @"\\srv\other" }) && seen.All(p => p.StartsWith(@"\\srv\share\", StringComparison.OrdinalIgnoreCase)) && seen.Count == 4,
            $"a grid file on a share finds the images there: {string.Join(", ", images.Shares)}; {string.Join(", ", seen)}");
        WithDrives(new Dictionary<char, string> { ['Z'] = @"\\srv\share" }, () =>
        {
            seen = Touched(() => { images = new SavedImages(Saved((null, @"\\srv\share\a.png"), (null, @"Z:\b.png")), @"Z:\g\x.rulzgrid"); images.Look(() => false); });
            Check(images.Shares.Count == 0 && seen.Count == 2, "also through a drive letter for it");
        });
    }

    // The size and orientation are the file's of now; one with another shape keeps its saved size.
    static void SizesNow(string dir)
    {
        if (GridPaths.Normalize(dir) == null) return; // a drive is needed
        string folder = Path.Combine(dir, "sizes");
        Picture(Path.Combine(folder, "same.png"), 40, 30);
        Picture(Path.Combine(folder, "bigger.png"), 80, 60);
        Picture(Path.Combine(folder, "square.png"), 50, 50);
        File.WriteAllText(Path.Combine(folder, "broken.png"), "no picture");
        var images = new SavedImages(Saved(("same.png", null), ("bigger.png", null), ("square.png", null), ("broken.png", null), ("gone.png", null)), Path.Combine(folder, "x.rulzgrid"));
        images.Look(() => false);
        images.ReadSizes(() => false).Wait();
        var (cells, notFound) = images.Cells();
        string sizes = string.Join(" ", cells.Select(c => c.Image.PixelW + "x" + c.Image.PixelH));
        Check(sizes == "40x30 80x60 40x30 40x30 40x30" && notFound.SequenceEqual(new[] { cells[4].Id }), "sizes after opening: " + sizes);
        Directory.Delete(folder, true);
    }

    static void FindingMoved(string dir)
    {
        if (GridPaths.Normalize(dir) == null) return;
        string root = Path.Combine(dir, "moved");
        string Real(string p) => p.Substring(root.Length + 1);
        MissingImages Search(params Cell[] cells) => MissingImages.Search(root, cells.Select(c => c.Image), () => false);

        Picture(Path.Combine(root, "one.png"), 40, 30);
        Picture(Path.Combine(root, "x", "step1", "a.png"), 40, 30);
        Picture(Path.Combine(root, "x", "step2", "a.png"), 40, 30);
        Picture(Path.Combine(root, "p", "twin.png"), 40, 30);
        Picture(Path.Combine(root, "q", "twin.png"), 80, 60);
        Picture(Path.Combine(root, "p", "same.png"), 40, 30);
        Picture(Path.Combine(root, "q", "same.png"), 40, 30);
        Picture(Path.Combine(root, "p", "wide.png"), 90, 30);
        File.WriteAllText(Path.Combine(root, "broken.png"), "no picture");

        Cell one = At(@"C:\gone\ONE.png"), a1 = At(@"C:\gone\step1\a.png"), a2 = At(@"C:\gone\step2\a.png"), twin = At(@"C:\gone\twin.png"), same = At(@"C:\gone\same.png"),
            wide = At(@"C:\gone\wide.png"), broken = At(@"C:\gone\broken.png"), never = At(@"C:\gone\never.png");
        var r = Search(one, a1, a2, twin, same, wide, broken, never);
        string Where(Cell c) => r.Found.TryGetValue(c.Image, out var i) ? Real(i.Path) : "-";
        Check(Where(one).Equals("one.png", StringComparison.OrdinalIgnoreCase), "found by name, whatever the case: " + Where(one));
        Check(Where(a1) == @"x\step1\a.png" && Where(a2) == @"x\step2\a.png", $"the same subfolder decides between equal names: {Where(a1)}, {Where(a2)}");
        Check(Where(twin) == @"p\twin.png", "then the size: " + Where(twin));
        Check(Where(same) == "-" && r.InDoubt == 1, "what can't be told apart stays missing");
        Check(Where(wide) == "-" && r.OtherShape == 1 && Where(broken) == "-" && Where(never) == "-" && !r.StoppedEarly, "another shape is another picture");

        // One file is never used for two different ones.
        r = Search(At(@"C:\gone\u\one.png"), At(@"C:\gone\v\one.png"));
        Check(r.Found.Count == 0 && r.InDoubt == 2, "one file for two images is no match");
        var twice = At(@"C:\gone\one.png");
        r = MissingImages.Search(root, new[] { twice.Image, At(@"C:\gone\one.png").Image }, () => false);
        Check(r.Found.Count == 2, "the same image twice on the grid is");

        // Nor one that another image on the grid has already.
        Cell gone = At(Path.Combine(root, "x", "step3", "a.png"));
        var others = new HashSet<string>(new[] { Path.Combine(root, "x", "STEP1", "a.png") }, StringComparer.OrdinalIgnoreCase);
        r = MissingImages.Search(Path.Combine(root, "x", "step1"), new[] { gone.Image }, () => false, others);
        Check(r.Found.Count == 0, "a file that is on the grid already is not a missing image");
        r = MissingImages.Search(Path.Combine(root, "x", "step2"), new[] { gone.Image }, () => false, others);
        Check(r.Found.Count == 1, "another one is");

        int usual = MissingImages.MostFolders;
        try
        {
            MissingImages.MostFolders = 1;
            r = Search(one, a1);
            Check(r.StoppedEarly && r.Found.Count == 1, "a search ends after so many folders, the nearest first");
        }
        finally { MissingImages.MostFolders = usual; }
        Check(MissingImages.Search(root, new[] { one.Image }, () => true).Found.Count == 0, "a stopped search finds nothing");
        Directory.Delete(root, true);
    }

    static void WhatIsUnsaved()
    {
        Cell a = At(@"C:\a.png"), b = At(@"C:\b.png"), gap = Cell.Gap();
        GridState Grid(IEnumerable<Cell> cells, Action<GridSettings> set = null)
        {
            var s = new GridSettings();
            set?.Invoke(s);
            return new GridState(cells, s);
        }
        var fresh = new GridDocument { Start = Grid(new Cell[0]) };
        Check(!fresh.Unsaved(Grid(new Cell[0])) && !fresh.Unsaved(Grid(new[] { a, b }, s => { s.Columns = 5; s.Padding = 9; })), "images that were only dropped close as before");
        Check(fresh.Unsaved(Grid(new[] { a.WithText("x") })) && fresh.Unsaved(Grid(new[] { a.WithText("") })), "a text counts");
        Check(fresh.Unsaved(Grid(new[] { a }, s => s.ColLabels = new List<string> { "x" })) && fresh.Unsaved(Grid(new[] { a }, s => s.RowLabels = new List<string> { "", "x" })), "a label too");
        Check(!fresh.Unsaved(Grid(new[] { a }, s => s.ColLabels = new List<string> { "", " " })), "an emptied box doesn't");
        Check(fresh.Unsaved(Grid(new[] { a, gap, b })) && !fresh.Unsaved(Grid(new[] { a, b, gap })), "a gap counts, but not one that fills the last row");
        Check(fresh.Unsaved(Grid(new[] { a }, s => s.Detail = new Rect(0.1, 0.1, 0.5, 0.5))) && !fresh.Unsaved(Grid(new[] { a }, s => s.DetailInstead = true)), "a marked detail counts, but not where it would be shown");

        var folders = new GridDocument { Start = Grid(new[] { a, gap, b }, s => s.RowLabels = new List<string> { "one" }) };
        Check(!folders.Unsaved(Grid(new[] { b, gap, a }, s => s.RowLabels = new List<string> { "one" })), "labels and gaps from folders weren't made by hand");
        Check(folders.Unsaved(Grid(new[] { a, gap, b }, s => s.RowLabels = new List<string> { "two" })) && folders.Unsaved(Grid(new[] { a, Cell.Gap(), b })), "changing them is");

        var left = new GridDocument { Start = Grid(new Cell[0], s => s.ColLabels = new List<string> { "x" }) }; // cleared, the labels are still there
        Check(!left.Unsaved(left.Start) && left.Unsaved(Grid(new[] { a }, s => s.ColLabels = new List<string> { "x" })), "labels that were left count once there are images again");

        var state = Grid(new[] { a, b });
        var saved = new GridDocument { Path = @"C:\x.rulzgrid", Start = state, Saved = state };
        Check(!saved.Unsaved(Grid(new[] { a, b })) && saved.Unsaved(Grid(new[] { b, a })) && saved.Unsaved(Grid(new[] { a, b }, s => s.Columns = 7)), "in a saved grid every change counts");
        Check(!saved.Unsaved(Grid(new[] { a.WithText("x").WithText(null), b })), "but not one that is taken back by hand");
    }

    // A file's options are not the user's until they are changed.
    static void OwnOptions()
    {
        var file = new GridSettings { Columns = 7, Padding = 99, CaptionFont = 50, LabelFont = 60, UserSized = true, Upscale = !new GridSettings().Upscale, Background = Colors.Black, TextColorMode = 2, FitRows = true, CropShape = 3 };
        var usual = new GridSettings { Columns = 4, CaptionLines = 2 };
        Check(LayoutOptions.Own(file, file, usual).SameAs(usual), "nothing of a file is remembered");
        var now = file.Clone();
        now.Columns = 5;
        now.Transparent = true;
        var own = LayoutOptions.Own(now, file, usual);
        Check(own.Columns == 5 && own.Transparent && !own.UserSized && own.Upscale == usual.Upscale && own.TextColorMode == usual.TextColorMode && own.CaptionLines == 2, "only what was changed after opening it");
        now.FitRows = false;
        now.CropShape = 5;
        own = LayoutOptions.Own(now, file, new GridSettings { FitRows = true, CropShape = 1 });
        Check(!own.FitRows && own.CropShape == 5, "row height and crop as well");
        now.DetailInstead = true;
        now.Detail = new Rect(0, 0, 0.5, 0.5);
        own = LayoutOptions.Own(now, file, new GridSettings { DetailOutline = false });
        Check(own.DetailInstead && !own.DetailOutline, "and where a detail is shown, apart from its outline");
        Check(LayoutOptions.Own(file, file, new GridSettings { DetailInstead = true, DetailOutline = false }).DetailInstead && !LayoutOptions.Own(file, file, new GridSettings { DetailOutline = false }).DetailOutline, "but not the file's");
        now.Padding = 11;
        own = LayoutOptions.Own(now, file, usual);
        Check(own.UserSized && own.Padding == 11 && own.LabelFont == 60, "the sizes go together");
    }
}
