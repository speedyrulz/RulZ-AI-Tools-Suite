using System;
using System.Globalization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;

namespace RulZImageGrid
{
    public static class Ui
    {
        /// <summary>The RulZ logo red, for outlines drawn on the grid itself (same in both looks).</summary>
        public static readonly Brush Red = Frozen(Color.FromRgb(237, 0, 13));

        public static SolidColorBrush Frozen(Color c)
        {
            var b = new SolidColorBrush(c);
            b.Freeze();
            return b;
        }

        /// <summary>Points a property at one of the theme brushes (Back, Panel, Text, Dim, Accent, ...).</summary>
        public static T Res<T>(T el, DependencyProperty prop, string key) where T : FrameworkElement
        {
            el.SetResourceReference(prop, key);
            return el;
        }

        public static TextBlock Dim(TextBlock tb) => Res(tb, TextBlock.ForegroundProperty, "Dim");

        /// <summary>
        /// A section heading, written as given (sentence case): in the old look small and dim beside the slanted red bar
        /// used across the RulZ apps; in the new look a setting group's name (comfortable-label, 18px semibold).
        /// </summary>
        public static FrameworkElement Section(string text)
        {
            if (Theme.NewLook)
                return Res(new TextBlock
                {
                    Text = text,
                    FontSize = 18,
                    FontWeight = FontWeights.SemiBold,
                    Margin = new Thickness(0, 22, 0, 10),
                }, TextBlock.ForegroundProperty, "Text");
            var p = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 18, 0, 8) };
            p.Children.Add(Res(new Border
            {
                Width = 4,
                Height = 12,
                Margin = new Thickness(1, 0, 8, 0),
                RenderTransform = new SkewTransform(-20, 0),
                RenderTransformOrigin = new Point(0.5, 0.5),
                VerticalAlignment = VerticalAlignment.Center,
            }, Border.BackgroundProperty, "Accent"));
            p.Children.Add(Dim(new TextBlock
            {
                Text = text,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                VerticalAlignment = VerticalAlignment.Center,
            }));
            return p;
        }

        /// <summary>A thin vertical divider for toolbars.</summary>
        public static FrameworkElement Divider() => Res(new Border
        {
            Width = 1,
            Height = 22,
            Margin = new Thickness(8, 0, 14, 0),
            VerticalAlignment = VerticalAlignment.Center,
        }, Border.BackgroundProperty, "Border");

        public static FrameworkElement Row(string label, UIElement control)
        {
            var g = new Grid { Margin = new Thickness(0, 3, 0, 3) };
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            g.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center });
            Grid.SetColumn(control, 1);
            g.Children.Add(control);
            return g;
        }

        /// <summary>The smallest text: 12px in the old look, 14px in the new one (nothing is smaller there).</summary>
        public static double SmallText => Theme.NewLook ? 14 : 12;

        public static Button Button(string text, RoutedEventHandler click, bool primary = false)
        {
            var b = new Button
            {
                Content = text,
                Padding = Theme.NewLook ? new Thickness(18, 0, 18, 0) : new Thickness(12, 5, 12, 5),
                Margin = new Thickness(0, 0, Theme.NewLook ? 8 : 6, 0),
                MinWidth = Theme.NewLook ? 88 : 70,
            };
            if (primary) b.SetResourceReference(FrameworkElement.StyleProperty, "PrimaryButton");
            b.Click += click;
            return b;
        }

        /// <summary>What the windows that ask for choices have in common: as large as their content, in front of their owner.</summary>
        public static void DialogSetup(Window w, Window owner, string title)
        {
            Theme.Attach(w);
            w.Owner = owner;
            w.Title = title;
            w.SizeToContent = SizeToContent.WidthAndHeight;
            w.ResizeMode = ResizeMode.NoResize;
            w.WindowStartupLocation = WindowStartupLocation.CenterOwner;
            w.ShowInTaskbar = false;
            w.ShowActivated = owner.ShowActivated; // opened without taking the focus when the app was
            w.MaxHeight = Theme.RoomFor(owner).Height;
        }

        /// <summary>
        /// Fills such a window: its title at the top (in the new look), the content, and OK and Cancel at the bottom, which
        /// close it. Returns the OK button.
        /// </summary>
        public static Button DialogFrame(Window w, UIElement content)
        {
            var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
            var ok = Button("OK", (s, e) => w.DialogResult = true, true);
            ok.IsDefault = true;
            var cancel = Button("Cancel", (s, e) => w.DialogResult = false);
            cancel.IsCancel = true;
            cancel.Margin = new Thickness(0);
            buttons.Children.Add(ok);
            buttons.Children.Add(cancel);

            bool newLook = Theme.NewLook;
            var root = new DockPanel { Margin = new Thickness(newLook ? 24 : 16, newLook ? 20 : 4, newLook ? 24 : 16, newLook ? 24 : 16) };
            DockPanel.SetDock(buttons, Dock.Bottom);
            root.Children.Add(buttons);
            if (newLook)
            {
                var title = new TextBlock { Text = w.Title, FontSize = 22, FontWeight = FontWeights.SemiBold };
                DockPanel.SetDock(title, Dock.Top);
                root.Children.Add(title);
            }
            root.Children.Add(content);
            w.Content = root;
            return ok;
        }
    }

    /// <summary>Integer text box with up/down buttons. Updates live as valid numbers are typed.</summary>
    public class IntBox : Grid
    {
        readonly TextBox box;
        readonly int min, max;
        int value;
        public event Action<int> ValueChanged;

        public IntBox(int value, int min, int max, int step = 1)
        {
            this.min = min;
            this.max = max;
            this.value = Clamp(value);
            ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            bool newLook = Theme.NewLook;
            if (newLook) ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            box = new TextBox
            {
                Text = this.value.ToString(),
                Width = newLook ? 76 : 62,
                Height = newLook ? 48 : 32,
                Padding = newLook ? new Thickness(8, 0, 8, 0) : new Thickness(3, 1, 3, 1),
                VerticalContentAlignment = VerticalAlignment.Center,
                HorizontalContentAlignment = newLook ? HorizontalAlignment.Center : HorizontalAlignment.Right,
            };
            box.TextChanged += (s, e) =>
            {
                // Past the limit means the limit: ignoring "250" would leave the 25 typed on the way there. The box
                // itself is put right when it loses the focus.
                if (!double.TryParse(box.Text, NumberStyles.Integer, CultureInfo.CurrentCulture, out var typed) || !(typed >= this.min)) return;
                int v = (int)Math.Min(typed, this.max);
                if (v != this.value)
                {
                    this.value = v;
                    ValueChanged?.Invoke(v);
                }
            };
            box.LostFocus += (s, e) => box.Text = this.value.ToString();
            box.PreviewKeyDown += (s, e) =>
            {
                if (e.Key == Key.Up) { Value += step; e.Handled = true; }
                else if (e.Key == Key.Down) { Value -= step; e.Handled = true; }
                else if (e.Key == Key.Enter) box.Text = this.value.ToString();
            };
            box.PreviewMouseWheel += (s, e) =>
            {
                if (!box.IsKeyboardFocused) return;
                Value += e.Delta > 0 ? step : -step;
                e.Handled = true;
            };
            if (newLook)
            {
                // The new look's stepper: − value +, each button 40 × 48 and named for screen readers.
                var minus = StepButton("minus", "Decrease", () => Value -= step);
                var plus = StepButton("plus", "Increase", () => Value += step);
                minus.Margin = new Thickness(0, 0, 4, 0);
                plus.Margin = new Thickness(4, 0, 0, 0);
                Children.Add(minus);
                SetColumn(box, 1);
                Children.Add(box);
                SetColumn(plus, 2);
                Children.Add(plus);
                return;
            }
            Children.Add(box);

            var spin = new StackPanel { Margin = new Thickness(2, 0, 0, 0) };
            spin.Children.Add(SpinButton("▲", () => Value += step));
            spin.Children.Add(SpinButton("▼", () => Value -= step));
            SetColumn(spin, 1);
            Children.Add(spin);
        }

        static RepeatButton SpinButton(string glyph, Action act)
        {
            var b = new RepeatButton
            {
                Content = glyph,
                FontSize = 6,
                Width = 18,
                Height = 16,
                Padding = new Thickness(0),
                Focusable = false,
                Interval = 60,
            };
            b.Click += (s, e) => act();
            return b;
        }

        static RepeatButton StepButton(string icon, string name, Action act)
        {
            var b = new RepeatButton
            {
                Content = Icons.Make(icon, 18),
                Width = 40,
                Height = 48,
                Focusable = false,
                Interval = 60,
                ToolTip = name,
            };
            b.SetResourceReference(FrameworkElement.StyleProperty, "StepButton");
            System.Windows.Automation.AutomationProperties.SetName(b, name);
            b.Click += (s, e) => act();
            return b;
        }

        /// <summary>The number box itself, so a layout can name it for screen readers.</summary>
        public TextBox Box => box;

        int Clamp(int v) => Math.Max(min, Math.Min(max, v));

        public int Value
        {
            get => value;
            set
            {
                int v = Clamp(value);
                bool changed = v != this.value;
                this.value = v;
                box.Text = v.ToString();
                if (changed) ValueChanged?.Invoke(v);
            }
        }

        /// <summary>Sets the value without raising ValueChanged.</summary>
        public void SetSilently(int v)
        {
            value = Clamp(v);
            box.Text = value.ToString();
        }
    }

    public class InputDialog : Window
    {
        readonly TextBox box;

        InputDialog(Window owner, string title, string prompt, string initial)
        {
            Theme.Attach(this);
            Owner = owner;
            Title = title;
            SizeToContent = SizeToContent.WidthAndHeight;
            ResizeMode = ResizeMode.NoResize;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            ShowInTaskbar = false;

            bool newLook = Theme.NewLook;
            var panel = new StackPanel { Margin = new Thickness(newLook ? 24 : 16), Width = newLook ? 400 : 320 };
            if (newLook)
                panel.Children.Add(new TextBlock { Text = title, FontSize = 22, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 12) });
            panel.Children.Add(new TextBlock { Text = prompt, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, newLook ? 8 : 6) });
            box = new TextBox { Text = initial ?? "", Padding = newLook ? new Thickness(12, 10, 12, 10) : new Thickness(4, 3, 4, 3) };
            AutomationProperties.SetName(box, prompt);
            panel.Children.Add(box);
            var buttons = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                HorizontalAlignment = HorizontalAlignment.Right,
                Margin = new Thickness(0, newLook ? 24 : 14, 0, 0),
            };
            var ok = Ui.Button("OK", (s, e) => DialogResult = true, true);
            ok.IsDefault = true;
            var cancel = Ui.Button("Cancel", (s, e) => DialogResult = false);
            cancel.IsCancel = true;
            cancel.Margin = new Thickness(0);
            buttons.Children.Add(ok);
            buttons.Children.Add(cancel);
            panel.Children.Add(buttons);
            Content = panel;
            Loaded += (s, e) => { box.Focus(); box.SelectAll(); };
        }

        public static string Ask(Window owner, string title, string prompt, string initial)
        {
            var d = new InputDialog(owner, title, prompt, initial);
            return d.ShowDialog() == true ? d.box.Text : null;
        }
    }
}
