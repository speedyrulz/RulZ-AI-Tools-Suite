// Fixes from the second UI audit of 2026-12-30: moving tiles with the keyboard, names for screen readers, the status
// line's full text and the new look in the smallest window.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using RulZImageGrid;

static partial class WindowTests
{
    static void UiuxAuditTests2(List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            TilesMoveByKeys(files, newLook);
            TilesMoveByMenu(files, newLook);
            StatusInFull(files, newLook);
            TextBoxName(newLook);
        }
        HelpNamesTheMoveKeys();
        LookCardsAreRadioButtons();
        DialogNamedByItsTitle();
        SmallestNewWindow(files);
    }

    // Alt+arrow, as Windows sends it: a system key, with Alt held.
    static bool AltPress(UIElement el, Key key)
    {
        var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(el), 0, key) { RoutedEvent = Keyboard.KeyDownEvent };
        typeof(KeyEventArgs).GetMethod("MarkSystem", Private).Invoke(e, null);
        var state = new byte[256];
        state[0x12] = state[0xA4] = 0x80;
        SetKeyboardState(state);
        try { el.RaiseEvent(e); }
        finally { SetKeyboardState(new byte[256]); }
        return e.Handled;
    }

    static string Order(MainWindow w) => string.Join(" ", Cells(w).Select(c => c.IsEmpty ? "-" : c.Image.Name));

    static void TilesMoveByKeys(List<string> files, bool newLook)
    {
        string look = newLook ? " (new look)" : " (old look)";
        var w = WithImages(files, newLook); // 3 images in 2 columns: a b / c
        var canvas = Get<Canvas>(w, "canvas");
        int Selected() => Get<int>(w, "selected");
        var n = Cells(w).Select(c => c.Image.Name).ToArray();
        string a = n[0], b = n[1], c3 = n[2];
        string Is(params string[] names) => string.Join(" ", names);
        void Step(Key key, int from, string order, int at, string what)
        {
            if (from >= Cells(w).Count) { Check(false, $"{what}{look}: there is no tile {from}"); return; }
            Call(w, "Select", from);
            bool handled = AltPress(canvas, key);
            Check(handled && Order(w) == order && Selected() == at, $"{what}{look}: {Order(w)}, tile {Selected()}");
        }

        void UndoMove() { if (UndoName(w) == "move") w.Undo(); }

        Step(Key.Right, 0, Is(b, a, c3), 1, "Alt+Right moves the selected tile on");
        Check(w.statusText.Text.StartsWith("Moved \""), "and says where to" + look + ": " + w.statusText.Text);
        UndoMove();
        Check(Order(w) == Is(a, b, c3), "one undo puts it back" + look + ": " + Order(w));
        Step(Key.Left, 1, Is(b, a, c3), 0, "Alt+Left moves it back");
        var up = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(canvas), 0, Key.LeftAlt) { RoutedEvent = Keyboard.KeyUpEvent };
        typeof(KeyEventArgs).GetMethod("MarkSystem", Private).Invoke(up, null);
        canvas.RaiseEvent(up);
        Check(up.Handled, "and letting Alt go after it does not reach the window's menu" + look);
        UndoMove();
        Step(Key.Left, 0, Is(a, b, c3), 0, "Alt+Left does nothing to the first tile");
        Step(Key.Right, 2, Is(a, b, c3), 2, "Alt+Right does nothing to the last");
        Step(Key.Up, 1, Is(a, b, c3), 1, "Alt+Up does nothing in the first row");
        Step(Key.Down, 2, Is(a, b, c3), 2, "Alt+Down does nothing in the last");
        Step(Key.Down, 0, Is(b, c3, a), 2, "Alt+Down moves a row down, as a drag does");
        Step(Key.Up, 2, Is(a, b, c3), 0, "Alt+Up moves a row up");
        Step(Key.Down, 1, Is(a, c3, b), 2, "Alt+Down above a short last row goes to its end");
        UndoMove();

        // A gap: it swaps places with the image moved onto it, and is not moved itself.
        w.keepCheck.IsChecked = true;
        Pump(100);
        if (Cells(w).Count < 2) { w.Close(); return; }
        Call(w, "LeaveGap", Cells(w)[1].Id);
        Check(Order(w) == Is(a, "-", c3, "-"), "a grid with gaps" + look + ": " + Order(w));
        Call(w, "Select", Math.Min(1, Cells(w).Count - 1));
        AltPress(canvas, Key.Left);
        Check(Order(w) == Is(a, "-", c3, "-") && Selected() == 1, "an empty slot is not moved" + look + ": " + Order(w));
        Step(Key.Right, 0, Is("-", a, c3, "-"), 1, "an image moved onto a gap fills it");
        Step(Key.Down, 1, Is("-", "-", c3, a), 3, "with rows and columns kept it moves a whole row down");
        Step(Key.Left, 3, Is("-", "-", a, c3), 2, "and swaps with the image beside it");
        w.SwitchLook(false);
        w.Close();
    }

    static void TilesMoveByMenu(List<string> files, bool newLook)
    {
        string look = newLook ? " (new look)" : " (old look)";
        var w = WithImages(files, newLook);
        var n = Cells(w).Select(c => c.Image.Name).ToArray();
        List<MenuItem> Moves(int i) => MenuOf(w, i).Items.OfType<MenuItem>().Where(m => ((string)m.Header).StartsWith("Move ")).ToList();
        string Names(int i) => string.Join(", ", Moves(i).Select(m => $"{m.Header} [{m.InputGestureText}]"));
        Check(Names(0) == "Move right [Alt+Right], Move down [Alt+Down]", $"the first tile's menu offers the ways it can move{look}: {Names(0)}");
        Check(Names(2) == "Move left [Alt+Left], Move up [Alt+Up]", $"and so does the last's{look}: {Names(2)}");
        var down = Moves(0).FirstOrDefault(m => (string)m.Header == "Move down");
        down?.RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
        Pump(50);
        Check(Order(w) == string.Join(" ", n[1], n[2], n[0]) && Get<int>(w, "selected") == 2, $"Move down moves it{look}: {Order(w)}");
        w.keepCheck.IsChecked = true;
        Pump(100);
        Call(w, "LeaveGap", Cells(w)[0].Id);
        Check(Moves(0).Count == 0, $"an empty slot's menu has no Move{look}: {Names(0)}");
        w.SwitchLook(false);
        w.Close();
    }

    static IEnumerable<DependencyObject> Logical(DependencyObject o)
    {
        yield return o;
        foreach (var child in LogicalTreeHelper.GetChildren(o).OfType<DependencyObject>())
            foreach (var d in Logical(child)) yield return d;
    }

    static void StatusInFull(List<string> files, bool newLook)
    {
        string look = newLook ? " (new look)" : " (old look)";
        var w = ShowWindow();
        w.SwitchLook(newLook);
        Pump(100);
        string hint = w.statusText.Text;
        Check(w.statusText.ToolTip as string == hint, "the start hint can be read in full" + look + ": " + w.statusText.ToolTip);
        if (newLook)
        {
            Check(!hint.Contains("Add Images"), "the new look's hint does not name the old look's button: " + hint);
            var full = new TextBlock { Text = hint, FontSize = w.statusText.FontSize, FontFamily = w.statusText.FontFamily };
            full.Measure(new Size(double.PositiveInfinity, double.PositiveInfinity));
            Check(full.DesiredSize.Width <= w.statusText.ActualWidth + 0.5,
                $"and it fits its bar at the usual window size: {full.DesiredSize.Width:0} in {w.statusText.ActualWidth:0}");
            w.SwitchLook(false);
            Pump(100);
            Check(w.statusText.Text.Contains("Add Images…"), "the old look gets its own hint back: " + w.statusText.Text);
            w.SwitchLook(true);
        }
        w.AddFiles(files.Take(1).ToArray());
        Loaded(w);
        Call(w, "Select", 0);
        Pump(50);
        Check(w.statusText.Text.Contains(files[0]) && w.statusText.ToolTip as string == w.statusText.Text, "and so can the selected file's path" + look);
        w.SwitchLook(false);
        w.Close();
    }

    static void TextBoxName(bool newLook)
    {
        string look = newLook ? " (new look)" : " (old look)";
        var w = ShowWindow();
        w.SwitchLook(newLook);
        var d = (InputDialog)typeof(InputDialog).GetConstructors(Private)[0].Invoke(new object[] { w, "Edit label", "Text of this row label.", "a" });
        var box = Get<TextBox>(d, "box");
        Check(AutomationProperties.GetName(box) == "Text of this row label.", $"the box of a question for text has a name{look}: \"{AutomationProperties.GetName(box)}\"");
        d.Close();
        w.SwitchLook(false);
        w.Close();
    }

    static void HelpNamesTheMoveKeys()
    {
        var help = (FrameworkElement)typeof(NewLayout).GetMethod("BuildHelp", BindingFlags.Static | BindingFlags.NonPublic).Invoke(null, null);
        Check(Logical(help).OfType<TextBlock>().Any(t => t.Text == "Alt+arrow keys"), "Help lists the keys that move a tile");
    }

    static void LookCardsAreRadioButtons()
    {
        var was = Theme.Current;
        var w = ShowWindow();
        var d = (ChooseLookDialog)typeof(ChooseLookDialog).GetConstructor(BindingFlags.Instance | BindingFlags.NonPublic, null, Type.EmptyTypes, null).Invoke(null);
        var cards = Logical(d).OfType<RadioButton>().ToList();
        string title = UIElementAutomationPeer.CreatePeerForElement(d).GetName();
        Check(title == "Choose your look", "the look question is announced by its heading: " + title);
        string Said() => string.Join(", ", cards.Select(c => $"{new RadioButtonAutomationPeer(c).GetName()}={c.IsChecked}"));
        Check(Said() == "Dark (default)=True, Light=False", "the look cards are radio buttons with names and a checked one: " + Said());
        void Arrow(Key key) => d.RaiseEvent(new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(w), 0, key) { RoutedEvent = Keyboard.PreviewKeyDownEvent });
        Arrow(Key.Right);
        Check(Said() == "Dark (default)=False, Light=True" && Theme.IsLight, "Right picks Light: " + Said());
        Arrow(Key.Left);
        Check(Said() == "Dark (default)=True, Light=False" && !Theme.IsLight, "Left picks Dark: " + Said());
        if (cards.Count == 2)
        {
            cards[1].IsChecked = true; // as a click, Space or a screen reader does
            Check(Theme.IsLight, "checking a card shows its look");
        }
        Check(Logical(d).OfType<TextBlock>().Any(t => t.Text.Contains("arrow keys")), "and the dialog says the arrow keys choose");
        d.Close();
        Theme.Apply(was);
        w.Close();
    }

    static void DialogNamedByItsTitle()
    {
        var d = (Window)typeof(NewDialog).GetConstructors(BindingFlags.Instance | BindingFlags.NonPublic)[0].Invoke(new object[]
            { null, "Remove all images?", "text", MessageBoxButton.OKCancel, MessageBoxImage.Question, null, false, null, false });
        string said = UIElementAutomationPeer.CreatePeerForElement(d).GetName();
        Check(said == "Remove all images?", $"a new-look question is announced by its title: \"{said}\"");
        d.Close();
    }

    static void SmallestNewWindow(List<string> files)
    {
        var empty = ShowWindow();
        empty.SwitchLook(true);
        empty.Width = 800;
        empty.Height = 500;
        Pump(400);
        var card = (FrameworkElement)empty.CurrentLayout.EmptyHint;
        var area = (FrameworkElement)card.Parent;
        var add = Logical(card).OfType<Button>().Single();
        var spot = add.TransformToAncestor(area).TransformBounds(new Rect(add.RenderSize));
        Check(spot.Top >= 0 && spot.Bottom <= area.ActualHeight + 0.5, $"the empty grid's Add images button is whole in the smallest window: {spot} in {area.ActualHeight:0}");
        empty.SwitchLook(false);
        empty.Close();

        var w = WithImages(files, true);
        var ui = w.CurrentLayout;
        var title = Get<TextBlock>(ui, "titleText");
        foreach (int width in new[] { 800, 1000, 1320, 800 })
        {
            w.Width = width;
            w.Height = width == 1320 ? 860 : 500;
            Pump(400);
            var full = new TextBlock { Text = title.Text, FontSize = title.FontSize, FontWeight = title.FontWeight, FontFamily = title.FontFamily };
            full.Measure(new Size(double.PositiveInfinity, double.PositiveInfinity));
            Check(title.ActualWidth + 0.5 >= full.DesiredSize.Width, $"the header's title is whole at {width}: {title.ActualWidth:0} of {full.DesiredSize.Width:0}");
            var content = (FrameworkElement)w.Content;
            var actual = Descendants(w).OfType<Button>().Single(b => b.Content as string == "100%");
            var panel = Get<Border>(ui, "layoutPanel");
            var at = In(w, actual);
            Check(at.Right <= In(w, panel).Left + 0.5 && at.Bottom <= content.ActualHeight + 0.5, $"the zoom bar's 100% button is whole at {width}: {at}, panel at {In(w, panel).Left:0}");
            var zoom = In(w, w.zoomSlider);
            Check(zoom.Left >= 72 * Theme.Page - 0.5 && zoom.Width >= 50, $"and so is the zoom slider at {width}: {zoom}");
        }
        w.SwitchLook(false);
        w.Close();
    }
}
