// The frame that the windows that ask for choices share since the optimization audit of 2026-12-28.
using System;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using RulZImageGrid;

static partial class WindowTests
{
    static void DialogFrames()
    {
        foreach (bool newLook in new[] { false, true })
            foreach (bool accept in new[] { true, false })
            {
                string which = (accept ? "OK" : "Cancel") + (newLook ? " (new look)" : " (old look)");
                var w = ShowWindow();
                w.SwitchLook(newLook);
                var d = new Window();
                Ui.DialogSetup(d, w, "The title");
                var ok = Ui.DialogFrame(d, new TextBlock { Text = "The content" });

                // OK and Cancel come first, so that Tab goes from them to the content as it always did.
                var root = (DockPanel)d.Content;
                var buttons = ((StackPanel)root.Children[0]).Children.OfType<Button>().ToList();
                Check(buttons.Count == 2 && buttons[0] == ok && ok.IsDefault && (string)ok.Content == "OK" && buttons[1].IsCancel && (string)buttons[1].Content == "Cancel",
                    "a window with choices has OK for Enter and Cancel for Esc: " + which);
                string texts = string.Join(", ", root.Children.OfType<TextBlock>().Select(t => t.Text));
                Check(d.Title == "The title" && texts == (newLook ? "The title, The content" : "The content"), $"only the new look repeats the title in the window: {texts}, {which}");
                Check(d.Owner == w && !d.ShowInTaskbar && !d.ShowActivated && d.ResizeMode == ResizeMode.NoResize, "it belongs to the window that opened it: " + which);

                d.Loaded += (s, e) => d.Dispatcher.BeginInvoke(new Action(() => (accept ? ok : buttons[1]).RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent))));
                Check(d.ShowDialog() == accept, "the button closes it: " + which);
                w.SwitchLook(false);
                w.Close();
            }
    }
}
