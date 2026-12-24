using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;

namespace RulZImageGrid
{
    /// <summary>
    /// The main window's chrome in one look: the toolbar, the panels and the status bar around the grid. The window
    /// keeps the grid, its images, the settings and every action; a layout only arranges them. Two exist during the
    /// new look's preview: <see cref="OldLayout"/> (src/OldUi) and <see cref="NewLayout"/> (src/NewUi).
    /// </summary>
    abstract class UiLayout
    {
        protected readonly MainWindow W;

        protected UiLayout(MainWindow w) { W = w; }

        /// <summary>
        /// Makes the window's whole content. It must place <c>W.scroller</c> (the grid), <c>W.statusText</c>, the zoom
        /// controls and the setting controls, which the window made just before.
        /// </summary>
        public abstract FrameworkElement Build();

        /// <summary>The hint shown over the grid area while there are no images.</summary>
        public abstract FrameworkElement EmptyHint { get; }

        /// <summary>The grid's numbers; null while it is empty.</summary>
        public abstract void ShowInfo(GridInfo info);

        public virtual void OnThemeChanged() { }
        public virtual void OnSelectionChanged(bool any) { }
        public virtual void OnLoadingChanged(bool busy) { }

        /// <summary>A key the layout handles itself (Esc closing a side panel); true when it did.</summary>
        public virtual bool OnKey(KeyEventArgs e) => false;

        /// <summary>Called before the window builds the other look.</summary>
        public virtual void Teardown() { }

        /// <summary>Takes an element out of whatever holds it, so the next layout can place it.</summary>
        public static void Detach(FrameworkElement el)
        {
            switch (el.Parent)
            {
                case Panel p: p.Children.Remove(el); break;
                case Decorator d: d.Child = null; break;
                case ContentControl c: c.Content = null; break;
            }
        }
    }

    /// <summary>The grid's numbers, for the old look's Output section and the new look's page header.</summary>
    sealed class GridInfo
    {
        public int Count, Gaps, Cols, Rows; // Count: the images, without the empty slots (Gaps)
        public double CellW, CellH, LowH, SavedW, SavedH; // LowH: the lowest row's tiles, when the rows differ in height

        /// <summary>The size of the tiles in words, or from which to which height they go.</summary>
        public string Tiles(string number)
        {
            string w = CellW.ToString(number), h = CellH.ToString(number);
            return LowH < CellH ? $"{w} px wide, {LowH.ToString(number)} to {h} px high" : $"{w} × {h} px";
        }
    }

    /// <summary>Questions and messages in the look in use: Windows' message box in the old one, a themed dialog in the new one.</summary>
    static class Dialogs
    {
        /// <param name="title">The new look's dialog title; the old look shows the app's name, as before.</param>
        /// <param name="okText">The new look's name for the OK button (for example "Remove all").</param>
        /// <param name="danger">The new look draws OK in the danger style.</param>
        /// <param name="noText">The new look's name for the No button.</param>
        /// <param name="noFirst">Enter answers No.</param>
        public static MessageBoxResult Show(Window owner, string title, string text, MessageBoxButton buttons,
            MessageBoxImage icon, string okText = null, bool danger = false, string oldTitle = "RulZ Image Grid", string noText = null, bool noFirst = false)
        {
            if (Theme.NewLook) return NewDialog.Show(owner, title, text, buttons, icon, okText, danger, noText, noFirst);
            ComponentDispatcher.PushModal(); // Windows' box doesn't do this itself, and a question that comes by itself waits for it
            try
            {
                return owner != null
                    ? MessageBox.Show(owner, text, oldTitle, buttons, icon, noFirst ? MessageBoxResult.No : MessageBoxResult.None)
                    : MessageBox.Show(text, oldTitle, buttons, icon, noFirst ? MessageBoxResult.No : MessageBoxResult.None);
            }
            finally { ComponentDispatcher.PopModal(); }
        }
    }
}
