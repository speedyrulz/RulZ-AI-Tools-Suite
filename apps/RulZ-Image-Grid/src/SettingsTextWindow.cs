using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;

namespace RulZImageGrid
{
    /// <summary>Asks which of the settings that were read go under the images, and whether they also make labels.</summary>
    sealed class SettingsTextWindow : Window
    {
        /// <summary>One per setting, in the order they are written; off and disabled for one that no image has.</summary>
        internal readonly List<CheckBox> checks = new List<CheckBox>();
        internal readonly CheckBox labelsCheck;
        internal readonly TextBlock labelsText, example, note;
        internal readonly Button okButton;
        readonly SettingsPlan plan;
        readonly int exampleSlot;

        /// <summary>What the choices made now do.</summary>
        internal SettingsResult Chosen { get; private set; }

        /// <summary>Shows the window; false when it was cancelled.</summary>
        /// <param name="selected">The selected slot, whose text is the example if it has settings; -1 for none.</param>
        public static bool Ask(Window owner, SettingsPlan plan, int selected, out SettingsResult chosen)
        {
            var w = new SettingsTextWindow(owner, plan, selected);
            bool ok = w.ShowDialog() == true;
            chosen = ok ? w.Chosen : null;
            return ok;
        }

        SettingsTextWindow(Window owner, SettingsPlan plan, int selected)
        {
            this.plan = plan;
            exampleSlot = plan.Example(selected);

            Theme.Attach(this);
            Owner = owner;
            Title = "Text from generation settings";
            SizeToContent = SizeToContent.WidthAndHeight;
            ResizeMode = ResizeMode.NoResize;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            ShowInTaskbar = false;
            ShowActivated = owner.ShowActivated; // opened without taking the focus when the app was
            MaxHeight = Theme.RoomFor(owner).Height;
            bool newLook = Theme.NewLook;
            var gap = new Thickness(0, newLook ? 0 : 4, 0, newLook ? 0 : 4);
            double twoLines = newLook ? 57 : 48; // room for a longer text, so the window seldom changes its size

            var body = new StackPanel { Width = 400 };
            body.Children.Add(Ui.Section("Show under each image"));
            var start = plan.Start();
            foreach (var s in GenerationSettings.All)
            {
                int count = plan.Count(s);
                var c = new CheckBox
                {
                    Content = GenerationSettings.NameOf(s) + (count == plan.Images ? "" : $" ({count:N0} of {FolderWindow.Count(plan.Images, "image")})"),
                    Margin = gap,
                    IsEnabled = count > 0,
                    IsChecked = start.Contains(s),
                };
                checks.Add(c);
                body.Children.Add(c);
            }

            body.Children.Add(Ui.Section("Row and column labels"));
            labelsCheck = new CheckBox { Content = "Also use for labels", Margin = gap };
            body.Children.Add(labelsCheck);
            labelsText = Ui.Dim(new TextBlock { TextWrapping = TextWrapping.Wrap, FontSize = Ui.SmallText, Margin = new Thickness(0, 6, 0, 0), MinHeight = twoLines });
            body.Children.Add(labelsText);

            body.Children.Add(Ui.Section("Example"));
            example = new TextBlock { TextWrapping = TextWrapping.Wrap, MinHeight = twoLines };
            body.Children.Add(example);
            int without = plan.Images - plan.WithSettings;
            note = Ui.Dim(new TextBlock
            {
                TextWrapping = TextWrapping.Wrap,
                FontSize = Ui.SmallText,
                Margin = new Thickness(0, 6, 0, 0),
                Visibility = without > 0 ? Visibility.Visible : Visibility.Collapsed,
                Text = without == 0 ? "" : without == 1 ? "1 image has no settings that can be read; its text stays as it is."
                    : $"{without:N0} images have no settings that can be read; their text stays as it is.",
            });
            body.Children.Add(note);

            var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
            okButton = Ui.Button("OK", (s, e) => DialogResult = true, true);
            okButton.IsDefault = true;
            var cancel = Ui.Button("Cancel", (s, e) => DialogResult = false);
            cancel.IsCancel = true;
            cancel.Margin = new Thickness(0);
            buttons.Children.Add(okButton);
            buttons.Children.Add(cancel);

            var root = new DockPanel { Margin = new Thickness(newLook ? 24 : 16, newLook ? 20 : 4, newLook ? 24 : 16, newLook ? 24 : 16) };
            DockPanel.SetDock(buttons, Dock.Bottom);
            root.Children.Add(buttons);
            if (newLook)
            {
                var title = new TextBlock { Text = "Text from generation settings", FontSize = 22, FontWeight = FontWeights.SemiBold };
                DockPanel.SetDock(title, Dock.Top);
                root.Children.Add(title);
            }
            // On a screen too low for all of it, or with a very long example, this scrolls and the buttons stay in view.
            root.Children.Add(new ScrollViewer { Content = body, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Focusable = false });
            Content = root;

            foreach (var c in checks.Concat(new[] { labelsCheck }))
            {
                c.Checked += (s, e) => Refresh();
                c.Unchecked += (s, e) => Refresh();
            }
            Refresh();
            Loaded += (s, e) => checks.FirstOrDefault(c => c.IsChecked == true)?.Focus();
        }

        void Refresh()
        {
            var ticked = GenerationSettings.All.Where((s, i) => checks[i].IsChecked == true).ToList();
            var (columns, rows) = plan.Labels(ticked);
            labelsCheck.IsEnabled = columns.Count + rows.Count > 0;
            // One that can't do anything now does nothing, and is still ticked when another setting makes it possible again.
            bool labels = labelsCheck.IsEnabled && labelsCheck.IsChecked == true;
            string Side(string name, List<Setting> list) => list.Count == 0 ? "" : $"{name}: {string.Join(", ", list.Select(GenerationSettings.NameOf))}";
            labelsText.Text = labelsCheck.IsEnabled ? string.Join("\n", new[] { Side("Columns", columns), Side("Rows", rows) }.Where(t => t.Length > 0))
                : "Not possible now: every image needs the setting, and it has to be the same in a whole column or row and differ between them.";
            Chosen = plan.Apply(ticked, labels);
            okButton.IsEnabled = ticked.Count > 0;
            example.Text = ticked.Count == 0 ? "Tick at least one setting."
                : Chosen.Texts[exampleSlot] ?? (Chosen.Texts.All(t => t == null) ? "The labels show it all, so the texts stay as they are."
                    : "This image has none of the settings for the text, so its text stays as it is.");
        }
    }
}
