using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;

namespace RulZImageGrid
{
    /// <summary>
    /// The new look's message box, in the design guide's Dialog style: an icon on a tinted tile, a 22px title, the
    /// message, and the buttons at the right with the default one first in the Tab order. Same words and defaults as
    /// the Windows message box it replaces; Esc (or closing it) answers Cancel, or OK when there is only OK.
    /// </summary>
    sealed class NewDialog : Window
    {
        MessageBoxResult result;

        NewDialog(Window owner, string title, string text, MessageBoxButton buttons, MessageBoxImage icon, string okText, bool danger, string noText, bool noFirst)
        {
            Theme.Attach(this);
            Title = "RulZ Image Grid";
            AutomationProperties.SetName(this, title); // a screen reader says the question, not the app's name
            if (owner != null && owner.IsVisible) Owner = owner;
            WindowStartupLocation = Owner != null ? WindowStartupLocation.CenterOwner : WindowStartupLocation.CenterScreen;
            SizeToContent = SizeToContent.WidthAndHeight;
            ResizeMode = ResizeMode.NoResize;
            ShowInTaskbar = Owner == null;
            SetResourceReference(BackgroundProperty, "Panel");
            result = buttons == MessageBoxButton.OK ? MessageBoxResult.OK : MessageBoxResult.Cancel;

            var root = new StackPanel { Margin = new Thickness(28, 26, 28, 24), Width = 480 };

            var head = new DockPanel { LastChildFill = true };
            string iconName = icon == MessageBoxImage.Warning ? "triangle-alert"
                : icon == MessageBoxImage.Error ? "circle-x"
                : icon == MessageBoxImage.Question ? "circle-help" : "info";
            var tile = new Border
            {
                Width = 44,
                Height = 44,
                CornerRadius = new CornerRadius(12),
                Margin = new Thickness(0, 0, 16, 0),
                VerticalAlignment = VerticalAlignment.Top,
                Child = Icons.Make(iconName, 24),
            };
            bool alarm = danger || icon == MessageBoxImage.Warning || icon == MessageBoxImage.Error;
            tile.SetResourceReference(Border.BackgroundProperty, alarm ? "DangerBg" : "Control");
            tile.SetResourceReference(TextElement.ForegroundProperty, alarm ? "DangerText" : "Dim");
            DockPanel.SetDock(tile, Dock.Left);
            head.Children.Add(tile);
            var titleText = new TextBlock
            {
                Text = title,
                FontSize = 22,
                FontWeight = FontWeights.SemiBold,
                TextWrapping = TextWrapping.Wrap,
                VerticalAlignment = VerticalAlignment.Center,
            };
            head.Children.Add(titleText);
            root.Children.Add(head);

            var body = Ui.Res(new TextBlock
            {
                Text = text,
                TextWrapping = TextWrapping.Wrap,
                LineHeight = 24,
            }, TextBlock.ForegroundProperty, "Body");
            // A list of long paths can be taller than this: it scrolls rather than being cut off.
            root.Children.Add(new ScrollViewer
            {
                Content = body,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                Margin = new Thickness(60, 10, 0, 0),
                MaxHeight = 420,
            });

            var row = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                HorizontalAlignment = HorizontalAlignment.Right,
                Margin = new Thickness(0, 28, 0, 0),
            };
            Button first = null;
            void Add(string label, MessageBoxResult r, bool main)
            {
                var b = Ui.Button(label, (s, e) => { result = r; Close(); }, main && !danger);
                if (main && danger) b.SetResourceReference(StyleProperty, "DangerButton");
                b.Margin = new Thickness(row.Children.Count == 0 ? 0 : 10, 0, 0, 0);
                if (noFirst ? r == MessageBoxResult.No : main) { b.IsDefault = true; first = b; }
                row.Children.Add(b);
            }
            switch (buttons)
            {
                case MessageBoxButton.OKCancel:
                    Add("Cancel", MessageBoxResult.Cancel, false);
                    Add(okText ?? "OK", MessageBoxResult.OK, true);
                    break;
                case MessageBoxButton.YesNo:
                    Add(noText ?? "No", MessageBoxResult.No, false);
                    Add(okText ?? "Yes", MessageBoxResult.Yes, true);
                    break;
                case MessageBoxButton.YesNoCancel:
                    Add("Cancel", MessageBoxResult.Cancel, false);
                    Add(noText ?? "No", MessageBoxResult.No, false);
                    Add(okText ?? "Yes", MessageBoxResult.Yes, true);
                    break;
                default:
                    Add(okText ?? "OK", MessageBoxResult.OK, true);
                    break;
            }
            root.Children.Add(row);
            Content = root;

            PreviewKeyDown += (s, e) =>
            {
                if (e.Key != Key.Escape) return;
                e.Handled = true;
                Close(); // result stays Cancel (or OK when OK is the only answer)
            };
            Loaded += (s, e) =>
            {
                // The default answer has the focus, as in the message box, so Enter and Space pick it.
                first?.Focus();
                Keyboard.Focus(first);
            };
        }

        public static MessageBoxResult Show(Window owner, string title, string text, MessageBoxButton buttons,
            MessageBoxImage icon, string okText = null, bool danger = false, string noText = null, bool noFirst = false)
        {
            var d = new NewDialog(owner, title, text, buttons, icon, okText, danger, noText, noFirst);
            d.ShowDialog();
            return d.result;
        }
    }
}
