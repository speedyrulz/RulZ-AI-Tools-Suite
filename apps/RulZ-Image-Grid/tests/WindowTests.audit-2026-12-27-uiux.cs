// The keyboard, names and toolbar fixes of the UI audit of 2026-12-27.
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
using System.Windows.Interop;
using System.Windows.Media;
using RulZImageGrid;

static partial class WindowTests
{
    static void UiuxAuditTests(List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            TilesByKeys(files, newLook);
            FieldNames(files, newLook);
        }
        ToolbarFits();
        ComboFocusRing();
        RemoveNeedsASelection(files);
    }

    static MainWindow WithImages(List<string> files, bool newLook)
    {
        var w = ShowWindow();
        w.SwitchLook(newLook);
        w.AddFiles(files.Take(3).ToArray());
        PumpUntil(() => Get<int>(w, "loading") == 0, 20000);
        w.columnsBox.Value = 2; // two in the first row, one in the second
        Pump(100);
        return w;
    }

    // Lets a control take the keyboard focus: the test windows open without it.
    static void GiveFocus(Window w, UIElement el)
    {
        w.Activate();
        el.Focus();
        Keyboard.Focus(el);
        Pump(50);
    }

    static bool Press(UIElement el, Key key, bool shift = false, bool up = false)
    {
        var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(el), 0, key) { RoutedEvent = up ? Keyboard.KeyUpEvent : Keyboard.KeyDownEvent };
        if (key == Key.F10) typeof(KeyEventArgs).GetMethod("MarkSystem", Private).Invoke(e, null); // as Windows sends it
        var state = new byte[256];
        if (shift) state[0x10] = state[0xA0] = 0x80;
        SetKeyboardState(state);
        try { el.RaiseEvent(e); }
        finally { SetKeyboardState(new byte[256]); }
        return e.Handled;
    }

    // The key's preview first, as Windows sends it: the window's own shortcuts are there.
    static void PressAll(UIElement el, Key key)
    {
        var e = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(el), 0, key) { RoutedEvent = Keyboard.PreviewKeyDownEvent };
        el.RaiseEvent(e);
        if (!e.Handled) Press(el, key);
    }

    static List<ContextMenu> OpenMenus() => PresentationSource.CurrentSources.OfType<HwndSource>().Select(s => s.RootVisual).Where(v => v != null)
        .SelectMany(v => Descendants(v)).OfType<ContextMenu>().Where(m => m.IsOpen).ToList();

    static void TilesByKeys(List<string> files, bool newLook)
    {
        string look = newLook ? " (new look)" : " (old look)";
        var w = WithImages(files, newLook);
        var canvas = Get<Canvas>(w, "canvas");
        int Selected() => Get<int>(w, "selected");
        foreach (var (key, to) in new[] { (Key.Right, 0), (Key.Right, 1), (Key.Down, 2), (Key.Down, 2), (Key.Up, 0), (Key.Up, 0), (Key.Left, 0),
            (Key.End, 2), (Key.Right, 2), (Key.Left, 1), (Key.Home, 0) })
        {
            bool handled = Press(canvas, key);
            Check(handled && Selected() == to, $"{key} on the grid selects tile {to}{look}: {Selected()}");
        }
        Check(w.statusText.Text.StartsWith("Selected: "), "and the status names it" + look);
        Press(canvas, Key.Right, shift: true);
        Check(Selected() == 0, "Shift+Right is left alone" + look);

        foreach (var key in new[] { Key.Apps, Key.F10 })
        {
            GiveFocus(w, canvas);
            Press(canvas, key, shift: key == Key.F10);
            Pump(100);
            // The key is let go where the focus is by then: a menu closes itself on that of the Menu key.
            Press(Keyboard.FocusedElement as UIElement ?? canvas, key, shift: key == Key.F10, up: true);
            Pump(300);
            var menus = OpenMenus();
            Check(menus.Count == 1 && menus[0].IsKeyboardFocusWithin && menus[0].Items.OfType<MenuItem>().Any(m => (string)m.Header == "Remove from grid"),
                $"{(key == Key.Apps ? "the Menu key" : "Shift+F10")} opens the tile's menu{look}: {menus.Count}");
            // Keys in the open menu stay in the menu: it acts on the selected tile, so that must not change under it.
            var first = Keyboard.FocusedElement;
            foreach (var k in new[] { Key.Down, Key.Up, Key.Right, Key.Left, Key.End, Key.Home, Key.Delete })
            {
                if (Keyboard.FocusedElement is UIElement at0) PressAll(at0, k);
                Pump(20);
                if (k == Key.Down) Check(Keyboard.FocusedElement is MenuItem && Keyboard.FocusedElement != first, "Down goes through the open menu" + look);
                Check(Selected() == 0 && Cells(w).Count == 3, $"{k} in the open menu leaves the grid alone{look}: tile {Selected()}, {Cells(w).Count} images");
            }
            foreach (var m in menus) m.IsOpen = false;
            Pump(300);
        }

        // The tile that is selected scrolls into view.
        w.ZoomActualSize();
        Get<ScrollViewer>(w, "scroller").Width = 200;
        Get<ScrollViewer>(w, "scroller").Height = 150;
        Pump(100);
        Press(canvas, Key.End);
        Pump(100);
        var layout = Get<GridLayout>(w, "layout");
        var at = canvas.TransformToAncestor(w.scroller).TransformBounds(layout.SlotRect(2));
        at.Intersect(new Rect(0, 0, w.scroller.ActualWidth, w.scroller.ActualHeight));
        Check(w.scroller.ScrollableHeight > 0 && w.scroller.VerticalOffset > 0 && !at.IsEmpty && at.Height > 20, $"the selected tile is scrolled to{look}: {at}");

        // One picture larger than the view: the arrow keys scroll it, as there is no other tile to go to.
        Get<ScrollViewer>(w, "scroller").Width = 60;
        Get<ScrollViewer>(w, "scroller").Height = 60;
        Pump(100);
        Press(canvas, Key.End);
        Pump(100);
        double was = w.scroller.HorizontalOffset;
        Press(canvas, Key.Right);
        Pump(100);
        Check(Selected() == 2 && w.scroller.HorizontalOffset > was, $"an arrow key with no tile that way scrolls a large picture{look}: {was} to {w.scroller.HorizontalOffset}");
        w.scroller.ScrollToVerticalOffset(0);
        Pump(100);
        Press(canvas, Key.End);
        Pump(100);
        Check(w.scroller.VerticalOffset > 0, "End brings back a tile that was scrolled away" + look);

        var peer = UIElementAutomationPeer.CreatePeerForElement(canvas);
        Check(peer != null && peer.GetName() == "Image grid", $"the grid has a name for screen readers{look}: {peer?.GetName() ?? "none"}");

        // With nothing selected, the focus is shown around the whole grid; a click shows none.
        Call(w, "Select", -1);
        string said = w.statusText.Text;
        System.Windows.Shapes.Rectangle Outline() => Get<System.Windows.Shapes.Rectangle>(w, "selRect");
        var shown = typeof(MainWindow).GetField("focusedByKeys", Private);
        Check(shown != null, "the grid knows how the focus came" + look);
        if (shown != null)
        {
            shown.SetValue(w, true);
            Call(w, "ShowSelection");
            Check(Outline()?.Visibility == Visibility.Visible && Outline().Width == layout.Width, "the focus is shown around the grid" + look);
            shown.SetValue(w, false);
            Call(w, "ShowSelection");
            Check(Outline().Visibility == Visibility.Collapsed && w.statusText.Text == said, "and goes with it" + look);
            // A click beside the tiles after Tab brought the focus: it stays where it is, so no focus event says so.
            GiveFocus(w, canvas);
            shown.SetValue(w, true);
            Call(w, "Canvas_MouseLeftButtonDown", canvas, new MouseButtonEventArgs(Mouse.PrimaryDevice, 0, MouseButton.Left) { RoutedEvent = UIElement.MouseLeftButtonDownEvent, Source = canvas });
            Check(!(bool)shown.GetValue(w), "a click ends the keyboard's focus sign" + look);
            if (canvas.IsMouseCaptured) canvas.ReleaseMouseCapture();
        }
        w.SwitchLook(false);
        w.Close();
    }

    static void FieldNames(List<string> files, bool newLook)
    {
        string look = newLook ? " (new look)" : " (old look)";
        var w = WithImages(files, newLook);
        string Name(DependencyObject o) => AutomationProperties.GetName(o);
        foreach (var (what, el) in new (string, DependencyObject)[]
        {
            ("Columns", w.columnsBox.Box), ("Padding", w.paddingBox.Box), ("Background", w.bgCombo), ("Text colo", w.textColorCombo),
            ("File name size", w.captionFontBox.Box), ("Label size", w.labelFontBox.Box), ("Column labels", w.colLabelsBox), ("Row labels", w.rowLabelsBox),
        })
            Check(Name(el).StartsWith(what), $"{what}… has a name{look}: \"{Name(el)}\"");
        var items = (List<ImageItem>)Call(w, "ItemsToDraw");
        var ex = new ExportWindow(w, Now(w).ForExport(items.Count), items) { ShowActivated = false };
        foreach (var (field, name) in new[] { ("scaleBox", "Scale in percent"), ("scaleSlider", "Scale"), ("qualitySlider", "JPG quality") })
            Check(Name(Get<FrameworkElement>(ex, field)) == name, $"the Export window's {field} has a name{look}");
        ex.Close();
        w.SwitchLook(false);
        w.Close();
    }

    static Rect In(Window w, FrameworkElement el) => el.TransformToAncestor((Visual)w.Content).TransformBounds(new Rect(el.RenderSize));

    static ButtonBase Named(Window w, string text) => Descendants(w).OfType<ButtonBase>().Single(b => b.Content as string == text);

    static void ToolbarFits()
    {
        var w = ShowWindow();
        double oneRow = 0;
        foreach (int width in new[] { 1320, 1200, 1000, 800, 1320 })
        {
            // The content, not the window: Windows makes a window no wider than the screen, and a build machine has a small one.
            ((FrameworkElement)w.Content).Width = width - 16;
            Pump(150);
            double room = ((FrameworkElement)w.Content).ActualWidth;
            var add = In(w, Named(w, "Add Images…"));
            var all = new FrameworkElement[] { Named(w, "Add Images…"), Named(w, "Export Image…"), w.zoomSlider, w.zoomText, Named(w, "Fit"), Named(w, "100%"), Named(w, "Light mode") };
            var cut = all.Where(el => In(w, el).Right > room + 0.5 || In(w, el).Left < 0 || el.ActualWidth == 0).ToList();
            Check(cut.Count == 0, $"the whole toolbar is inside a window {width} wide ({cut.Count} controls are cut off)");
            var light = In(w, Named(w, "Light mode"));
            if (width == 1320) Check(light.Top < add.Bottom, "in one row at the default width");
            if (width == 800) Check(light.Top >= add.Bottom, "and in two at the smallest");
            double top = In(w, w.scroller).Top;
            if (oneRow == 0) oneRow = top;
            if (width == 1320) Check(top == oneRow, "the second row goes again");
        }
        w.Close();
    }

    static void ComboFocusRing()
    {
        var w = ShowWindow();
        foreach (bool light in new[] { false, true })
        {
            w.SetLightMode(light);
            Pump(100);
            var accent = light ? Palette.Light.Accent : Palette.Dark.Accent;
            Border Ring() => Descendants(w.bgCombo).OfType<Border>().FirstOrDefault(b =>
                b.BorderThickness.Left == 2 && b.BorderBrush is SolidColorBrush s && s.Color == accent);
            GiveFocus(w, w.columnsBox.Box);
            Check(Ring() == null, "a drop-down without the focus has no ring");
            GiveFocus(w, w.bgCombo);
            Check(w.bgCombo.IsKeyboardFocused && Ring() != null && w.bgCombo.FocusVisualStyle == null,
                $"a drop-down with the focus has the accent ring ({(light ? "light" : "dark")}; focused: {w.bgCombo.IsKeyboardFocused})");
        }
        w.SetLightMode(false);
        w.Close();
    }

    static void RemoveNeedsASelection(List<string> files)
    {
        var w = WithImages(files, false);
        var remove = Named(w, "Remove");
        Check(!remove.IsEnabled && remove.ToolTip is string why && why.Contains("Select an image first") && ToolTipService.GetShowOnDisabled(remove),
            "Remove is off with nothing selected, and says why");
        Call(w, "Select", 2);
        Check(remove.IsEnabled, "and on with a selection");
        GiveFocus(w, remove);
        for (int left = 2; left >= 0; left--)
        {
            remove.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            Pump(100);
            Check(Cells(w).Count == left && remove.IsEnabled == left > 0, $"Remove takes one off, and is off with the last ({Cells(w).Count} left)");
        }
        Check(Named(w, "Add Images…").IsKeyboardFocused, "and Add Images has the focus then: " + Keyboard.FocusedElement);
        w.Close();
    }
}
