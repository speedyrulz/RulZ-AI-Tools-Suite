// Window tests for 1.11.0: Arrange > By numbers in the names. Run from WindowTests.Run.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static partial class WindowTests
{
    const string ByNumbersItem = "By numbers in the names…";

    static void NumbersTests(string dir)
    {
        string folder = Path.Combine(dir, "numbers");
        // In an order the arrangement has to change.
        var files = new[] { "step001000_face_1", "step000500_body_0", "step000500_face_0", "step001000_face_0", "step000500_face_1" }
            .Select((n, i) => Solid(folder, n + ".png", Color.FromRgb((byte)(40 * i), 90, 120))).ToList();
        NumbersMenu(folder, files);
        NumbersWindowStates(files);
        NumbersApplied(files);
        NumbersTooLate(files);
        NumbersTooWide(folder);
    }

    /// <summary>Picks the menu item, and answers the window that opens by <paramref name="answer"/>. Returns how many opened.</summary>
    static int ByNumbers(MainWindow w, Action<NumbersWindow> answer)
    {
        int opened = 0;
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(50) };
        timer.Tick += (s, e) =>
        {
            foreach (var d in Application.Current.Windows.OfType<NumbersWindow>().Where(x => x.IsLoaded).ToList())
            {
                opened++;
                try { answer(d); }
                finally { if (d.IsVisible) d.Close(); }
            }
        };
        timer.Start();
        try { Click(w.ArrangeMenu(), ByNumbersItem); }
        finally { timer.Stop(); }
        return opened;
    }

    static void Accept(NumbersWindow d)
    {
        Check(d.okButton.IsEnabled, "OK is on: " + d.warning.Text);
        d.okButton.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
    }

    static RadioButton Across(NumbersWindow d, string part) => d.acrossRadios.Single(r => (string)r.Content == part);
    static CheckBox Down(NumbersWindow d, string part) => d.downChecks.Single(c => (string)c.Content == part);

    static void NumbersMenu(string folder, List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Insert(w, Read(files.Take(1)));
            MenuItem Item() => w.ArrangeMenu().Items.OfType<MenuItem>().Single(i => (string)i.Header == ByNumbersItem);
            Check(!Item().IsEnabled && Item().ToolTip != null, "one image has nothing to arrange");
            w.ClearAllNow();
            Insert(w, Read(new[] { Solid(folder, "cat.png", Colors.Red), Solid(folder, "dog.png", Colors.Blue) }));
            Check(Item().IsEnabled, "two can be");
            string before = Shown(w);
            Check(ByNumbers(w, d => { }) == 0 && Status(w).Contains("no numbers that change") && Shown(w) == before, "names without numbers open no window: " + Status(w));
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void NumbersWindowStates(List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Insert(w, Read(files));
            string before = Shown(w), undo = UndoName(w);
            int opened = ByNumbers(w, d =>
            {
                Check(d.acrossRadios.Select(r => (string)r.Content).SequenceEqual(new[] { "Kind", "Step", "Number", "Nothing (one column)" }), "one choice across");
                Check(Across(d, "Step").IsChecked == true && Down(d, "Step").Visibility == Visibility.Collapsed, "steps start across");
                Check(Down(d, "Kind").IsChecked == true && Down(d, "Number").IsChecked == true && Down(d, "Kind").Visibility == Visibility.Visible, "the rest down");
                Check(d.summary.Text == "2 steps × 3 rows, 1 empty slot" && d.okButton.IsEnabled && d.warning.Text == "", $"summed up: {d.summary.Text} {d.warning.Text}");

                Down(d, "Kind").IsChecked = false;
                Check(!d.okButton.IsEnabled && d.warning.Text.StartsWith("Tick Kind as well"), "an unticked part that is needed is named: " + d.warning.Text);
                Down(d, "Kind").IsChecked = true;
                Check(d.okButton.IsEnabled, "and ticking it is enough");

                Across(d, "Kind").IsChecked = true;
                Check(Down(d, "Step").IsChecked == true && Down(d, "Step").Visibility == Visibility.Visible && Down(d, "Kind").Visibility == Visibility.Collapsed,
                    "the part that was across goes down");
                Check(d.summary.Text == "2 kinds × 4 rows, 3 empty slots", "at once: " + d.summary.Text);
                Across(d, "Nothing (one column)").IsChecked = true;
                Check(d.summary.Text == "1 column × 5 rows, 0 empty slots" && d.downChecks.All(c => c.Visibility == Visibility.Visible && c.IsChecked == true), "one column: " + d.summary.Text);
                // Closed without OK.
            });
            Check(opened == 1 && Shown(w) == before && UndoName(w) == undo, "closing it changes nothing");
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void NumbersApplied(List<string> files)
    {
        var w = WithImages(files);
        const string arranged = "step000500_body_0 - step000500_face_0 step001000_face_0 step000500_face_1 step001000_face_1";
        int Id(string name) => Cells(w).Single(c => c.Image?.Name == name).Id;
        Call(w, "SetText", Id("step001000_face_1"), "my words");
        Call(w, "Select", Cells(w).FindIndex(c => c.Image.Name == "step001000_face_1"));
        var thumbs = Get<Dictionary<int, BitmapSource>>(w, "thumbs");
        var kept = Cells(w).ToList();
        var preview = thumbs[kept[0].Id];
        var document = Get<object>(w, "document");
        Step(w, "arranging by numbers", () => ByNumbers(w, Accept), arranged);
        Check(UndoName(w) == "arranging by numbers", "one step of its own: " + UndoName(w));
        Check(Now(w).KeepPlaces && Now(w).Columns == 2 && w.columnsBox.Value == 2, "rows and columns are kept");
        Check(string.Join("|", Now(w).ColLabels) == "Step 500|Step 1000" && string.Join("|", Now(w).RowLabels) == "body, Number 0|face, Number 0|face, Number 1"
            && Now(w).ShowColLabels && Now(w).ShowRowLabels, "with labels: " + string.Join("|", Now(w).RowLabels));
        Check(kept.All(c => Cells(w).Contains(c)) && Cells(w).Single(c => c.Id == kept[0].Id).Text == "my words", "the cells move as they are, text and all");
        Check(thumbs[kept[0].Id] == preview, "with their previews");
        Check(Cells(w)[Get<int>(w, "selected")].Id == kept[0].Id, "the selected image stays selected");
        Check(Get<object>(w, "document") == document, "it is the same grid as before");

        string before = Shown(w), undo = UndoName(w);
        Check(ByNumbers(w, Accept) == 1 && Shown(w) == before && UndoName(w) == undo && Status(w).Contains("already"), "what is there already is no step: " + Status(w));
        w.Undo();
        Check(UndoName(w) != "arranging by numbers", "so one undo still takes it back");
        w.Close();
    }

    static void NumbersTooWide(string folder)
    {
        string one = Solid(folder, "one.png", Colors.Green);
        var w = ShowWindow();
        // The same small file under 101 names: only the names matter here.
        var items = Read(Enumerable.Repeat(one, 101));
        for (int i = 0; i < items.Count; i++) items[i].Name = "shot_" + i;
        Insert(w, items);
        int opened = ByNumbers(w, d =>
        {
            Check(Across(d, "Nothing (one column)").IsChecked == true && d.okButton.IsEnabled && d.downChecks.Single().Visibility == Visibility.Visible,
                "with more values than columns there can be, it starts with one column: " + d.summary.Text);
            Across(d, "shot").IsChecked = true;
            Check(!d.okButton.IsEnabled && d.warning.Text.Contains("101 columns"), "across they don't fit: " + d.warning.Text);
        });
        Check(opened == 1, "the window opened");
        w.Close();
    }

    static void NumbersTooLate(List<string> files)
    {
        var w = WithImages(files);
        string changed = null;
        ByNumbers(w, d =>
        {
            Insert(w, Read(files.Take(1))); // as a load that ends while the window is open
            changed = Shown(w);
            Accept(d);
        });
        Check(Shown(w) == changed && Status(w) == "The grid changed meanwhile. Try again.", "a grid that changed meanwhile is left alone: " + Status(w));
        Check(UndoName(w) != "arranging by numbers", "without a step");
        w.Close();
    }
}
