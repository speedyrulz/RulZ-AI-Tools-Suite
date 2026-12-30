using System;
using System.Drawing;
using System.Linq;
using System.Windows.Forms;
using RulZ.ImageTournament;

// Open points of the UI audit (2026-12-30): the highlight in a menu reaches as far as the menu does.
static partial class AppTests
{
    // Every item is as wide as the menu, and the chosen one is drawn in the hover colour up to the menu's border.
    static void CheckHighlight(ToolStripDropDown menu, string which)
    {
        var items = menu.Items.OfType<ToolStripMenuItem>().ToList();
        Check(items.Count > 0 && items.All(i => i.Bounds.Left == 0 && i.Bounds.Right >= menu.Width),
            which + ": every item is as wide as the menu (" + menu.Width + "): " + string.Join(" ", items.Select(i => i.Bounds.Width)));
        var chosen = items.First(i => i.Enabled);
        chosen.Select();
        Pump(20);
        using (var picture = new Bitmap(menu.Width, menu.Height))
        {
            menu.DrawToBitmap(picture, new Rectangle(0, 0, menu.Width, menu.Height));
            Color left = picture.GetPixel(2, chosen.Bounds.Top + 2), right = picture.GetPixel(menu.Width - 3, chosen.Bounds.Top + 2);
            Check(left.ToArgb() == Theme.Hover.ToArgb() && right.ToArgb() == Theme.Hover.ToArgb(),
                which + ": the highlight goes from side to side: " + left.Name + " " + right.Name + ", hover " + Theme.Hover.Name);
        }
    }

    static void MenusHighlightToTheirEdge()
    {
        foreach (string look in new[] { "new", "old" })
            foreach (string theme in new[] { "dark", "light" })
            {
                string tag = " (" + look + " look, " + theme + ")";
                var form = Open("ui=" + look, "theme=" + theme, "loserAction=3");
                Add(form, Pictures(Folder("wide" + look + theme), 4));
                form.Activate();
                var view = (CompareView)Get(form, "_view");
                Call(form, "ShowImageMenu", new Point(5, view.Height / 2));
                var menu = (ContextMenuStrip)Get(form, "_menu");
                CheckHighlight(menu, "an image's menu" + tag);
                menu.Close();
                var pair = MenuByKey(form, Keys.Apps, false);
                CheckHighlight(pair, "the pair's menu" + tag);
                var side = (ToolStripMenuItem)pair.Items[0];
                side.ShowDropDown();
                Pump(20);
                CheckHighlight(side.DropDown, "one side's menu" + tag);
                pair.Close();
                if (look == "old")
                {
                    Call(form.CurrentLayout, "ShowMore");
                    var more = (ContextMenuStrip)Get(form.CurrentLayout, "_moreMenu");
                    CheckHighlight(more, "More" + tag);
                    more.Close();
                }
                for (int i = 0; i < 3; i++) Pick(form, true);
                PastTheGuard(form);
                bool seen = false;
                using (var timer = new Timer { Interval = 50 })
                {
                    timer.Tick += delegate
                    {
                        var window = Application.OpenForms.Cast<Form>().FirstOrDefault(f => f is StandingsWindow && f.Visible);
                        if (window == null || seen) return;
                        seen = true;
                        try
                        {
                            Call(window, "ShowGroups");
                            var groups = (ContextMenuStrip)Get(window, "_menu");
                            CheckHighlight(groups, "Copy down to" + tag);
                            groups.Close();
                        }
                        finally { window.Close(); }
                    };
                    timer.Start();
                    form.ShowStandings();
                }
                Check(seen, "the standings were shown" + tag);
                Close(form);
            }
    }
}
