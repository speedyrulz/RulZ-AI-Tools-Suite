using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Windows.Forms;
using RulZ.ImageTournament;

// The keyboard, wording and naming fixes of the second UI audit (2026-12-30).
static partial class AppTests
{
    // A key press on the control as the message loop would hand it over, so the form's shortcuts and Tab handling see it.
    static void Press(Control focused, Keys key, bool shift = false)
    {
        var before = new byte[256];
        GetKeyboardState(before);
        var state = (byte[])before.Clone();
        state[(int)Keys.ShiftKey] = (byte)(shift ? 0x80 : 0);
        SetKeyboardState(state);
        try
        {
            var m = Message.Create(focused.Handle, key == Keys.F10 ? 0x104 : 0x100, (IntPtr)(int)key, (IntPtr)1); // WM_(SYS)KEYDOWN
            focused.PreProcessMessage(ref m);
        }
        finally { SetKeyboardState(before); }
        Pump(10);
    }

    static Control Focus(Form form)
    {
        Control c = form.ActiveControl;
        while (c is ContainerControl && ((ContainerControl)c).ActiveControl != null) c = ((ContainerControl)c).ActiveControl;
        return c;
    }

    static Control OpenPanel(MainForm form, string panel, string opener)
    {
        object layout = form.CurrentLayout;
        var p = (Control)Get(layout, panel);
        Call(layout, "TogglePanel", p, Get(layout, opener));
        Pump(50);
        return p;
    }

    static void TabStaysInPanel()
    {
        foreach (var which in new[] { new[] { "_settingsPanel", "_settingsButton" }, new[] { "_helpPanel", "_help" } })
        {
            var form = Open("loserAction=0"); // the Losers folder box and Browse are tab stops too
            Add(form, Pictures(Folder("tab" + which[1]), 6));
            form.Activate();
            var panel = OpenPanel(form, which[0], which[1]);
            foreach (bool shift in new[] { false, true })
            {
                var seen = new HashSet<Control>();
                Control left = null;
                for (int i = 0; i < 40 && left == null; i++)
                {
                    Press(Focus(form), Keys.Tab, shift);
                    Control at = Focus(form);
                    if (!panel.Contains(at)) left = at; else seen.Add(at);
                }
                Check(left == null && (which[1] == "_help" || seen.Count > 8),
                    (shift ? "Shift+Tab" : "Tab") + " stays in " + which[0] + ": " + (left == null ? seen.Count + " stops" : "left it for " + left.GetType().Name + " " + left.Text));
            }
            // Focus that the mouse put outside comes back with the next Tab.
            ((Control)Get(form, "_view")).Focus();
            Press(Focus(form), Keys.Tab);
            Check(panel.Contains(Focus(form)), "Tab from the image area goes into " + which[0] + ": " + Focus(form).GetType().Name);
            form.CurrentLayout.HandleEscape();
            Press(Focus(form), Keys.Tab);
            Check(!panel.Visible && Focus(form) != null && !panel.Contains(Focus(form)), "with the panel closed Tab moves on as before");
            Close(form);
        }
    }

    static void HelpScrollsByKeys()
    {
        var form = Open("loserAction=3");
        form.Size = form.MinimumSize;
        form.Activate();
        var panel = OpenPanel(form, "_helpPanel", "_help");
        var body = (Panel)Get(panel, "Body");
        Check(body.VerticalScroll.Visible, "the help is longer than the window");
        Func<int> at = () => -body.AutoScrollPosition.Y;
        Press(Focus(form), Keys.Down);
        int one = at();
        Press(Focus(form), Keys.PageDown);
        int page = at();
        Press(Focus(form), Keys.End);
        int end = at();
        Press(Focus(form), Keys.PageUp);
        int back = at();
        Press(Focus(form), Keys.Home);
        Check(one > 0 && page > one && end > page && back < end && at() == 0 && panel.Contains(Focus(form)),
            "Down, Page Down, End, Page Up and Home scroll the help: " + one + " " + page + " " + end + " " + back + " " + at());
        Close(form);
    }

    static string Words(MainForm form, string field) { return ((Control)Get(form.CurrentLayout, field)).Text; }

    static void OneMatch()
    {
        foreach (string look in new[] { "new", "old" })
        {
            var form = Open("ui=" + look, "loserAction=3");
            Add(form, Pictures(Folder("one" + look), 2));
            string during = Words(form, look == "new" ? "_line" : "_lblStatus");
            Check(during.Contains("0 of 1 match decided"), "one match to play (" + look + " look): " + during);
            if (look == "new")
            {
                string ring = ((Control)Get(form.CurrentLayout, "_ring")).AccessibleName;
                Check(ring == "Tournament progress: 0 of 1 match decided", "the ring too: " + ring);
            }
            Pick(form, true);
            string after = Words(form, look == "new" ? "_line" : "_lblStatus");
            Check(after.Contains("Decided in 1 match") && !after.Contains("1 matches"), "one match played (" + look + " look): " + after);
            Close(form);
        }
        var two = Open("loserAction=3");
        Add(two, Pictures(Folder("onetwo"), 3));
        Check(Words(two, "_line").Contains("0 of 2 matches decided"), "two are still matches: " + Words(two, "_line"));
        Close(two);
    }

    static void OneMatchToResume()
    {
        var files = Pictures(Folder("resume one"), 2);
        var form = Open("loserAction=3");
        WriteSaved(files);
        string said = null;
        WithDialog(() => Call(form, "OfferResume"), d =>
        {
            said = string.Join(" ", Inside(d).OfType<TextBox>().Select(b => b.Text));
            d.Close();
        });
        Check(said != null && said.Contains("0 of 1 match decided"), "the Resume question: " + said);
        Close(form);
    }

    static void NewLookFolderBoxName()
    {
        var form = Open("loserAction=0");
        var box = (TextBox)Get(Get(form.CurrentLayout, "_folder"), "Box");
        Check(box.AccessibilityObject.Name == "Losers folder", "the new look's Losers folder box has a name: \"" + box.AccessibilityObject.Name + "\"");
        Close(form);
    }

    static ContextMenuStrip MenuByKey(MainForm form, Keys key, bool shift)
    {
        var view = (CompareView)Get(form, "_view");
        view.Focus();
        Set(form, "_menu", null);
        Press(view, key, shift);
        return (ContextMenuStrip)Get(form, "_menu");
    }

    static string Items(ToolStripItemCollection items) { return string.Join(", ", items.Cast<ToolStripItem>().Select(i => i.Text)); }

    static void ImageMenuByKeys()
    {
        foreach (string look in new[] { "new", "old" })
        {
            var files = Pictures(Folder("keymenu" + look), 2);
            var form = Open("ui=" + look, "loserAction=3");
            Add(form, files);
            form.Activate();
            foreach (bool shift in new[] { false, true })
            {
                var menu = MenuByKey(form, shift ? Keys.F10 : Keys.Apps, shift);
                string how = (shift ? "Shift+F10" : "the Menu key") + " (" + look + " look)";
                Check(menu != null && menu.Visible && Items(menu.Items) == "Left image, Right image", how + " opens a menu for both images: " + (menu == null ? "none" : Items(menu.Items)));
                if (menu == null) continue;
                foreach (ToolStripMenuItem side in menu.Items.OfType<ToolStripMenuItem>())
                    Check(Items(side.DropDownItems) == "Show in Explorer, Copy path, Copy image", side.Text + " has the image's menu: " + Items(side.DropDownItems));
                Check(menu.Items[0].Selected, how + ": the first item is selected");
                menu.Close();
            }
            Pick(form, true);
            var one = MenuByKey(form, Keys.Apps, false);
            Check(one != null && Items(one.Items) == "Show in Explorer, Copy path, Copy image", "the champion's menu (" + look + " look): " + (one == null ? "none" : Items(one.Items)));
            if (one != null) one.Close();
            Close(form);
        }
        var blind = Open("loserAction=3", "blind=true");
        Add(blind, Pictures(Folder("keymenublind"), 2));
        Check(MenuByKey(blind, Keys.Apps, false) == null, "no menu while names are hidden");
        Close(blind);
    }

    static void LongNoticeByKeys()
    {
        var form = Open("loserAction=3");
        foreach (bool isLong in new[] { true, false })
        {
            var notice = new Notice { Title = "Copy finished", Body = string.Join("\n", Enumerable.Range(1, isLong ? 300 : 2).Select(i => "Line " + i)) };
            WithDialog(() => Call(form, "Ask", notice), d =>
            {
                var body = (TextBox)Get(d, "_body");
                Check(body.TabStop == isLong, (isLong ? "a notice that scrolls can be tabbed to" : "a short notice's text is no tab stop") + ": " + body.TabStop);
                if (!isLong) return;
                Check(body.AccessibilityObject.Name == "Copy finished", "and has the dialog's title as its name: " + body.AccessibilityObject.Name);
                for (int i = 0; i < 4 && !body.Focused; i++) Press(Focus(d), Keys.Tab);
                Check(body.Focused && body.SelectionLength == 0, "Tab reaches the text, without selecting all of it: " + body.Focused + " " + body.SelectionLength);
                Press(body, Keys.Tab);
                Check(!body.Focused, "and Tab leaves it");
            });
        }
        Close(form);
    }
}
