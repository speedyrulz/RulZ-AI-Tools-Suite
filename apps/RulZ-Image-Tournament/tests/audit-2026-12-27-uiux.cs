using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;
using RulZ.ImageTournament;
using Timer = System.Windows.Forms.Timer;

// The wording, keyboard and naming fixes of the UI audit of 2026-12-27. The old look asks with Windows' own message boxes.
static partial class AppTests
{
    delegate bool EnumProc(IntPtr hwnd, IntPtr param);

    [DllImport("user32.dll")]
    static extern bool EnumThreadWindows(uint thread, EnumProc each, IntPtr param);

    [DllImport("kernel32.dll")]
    static extern uint GetCurrentThreadId();

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern int GetClassName(IntPtr hwnd, StringBuilder name, int max);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern int GetWindowText(IntPtr hwnd, StringBuilder text, int max);

    [DllImport("user32.dll")]
    static extern IntPtr GetDlgItem(IntPtr dialog, int id);

    // Runs act and answers every message box that comes with No (OK where that is all there is). Returns their texts.
    static List<string> BoxesDuring(Action act)
    {
        var said = new List<string>();
        var seen = new HashSet<IntPtr>();
        using (var timer = new Timer { Interval = 50 })
        {
            timer.Tick += delegate
            {
                EnumThreadWindows(GetCurrentThreadId(), (hwnd, p) =>
                {
                    var name = new StringBuilder(64);
                    GetClassName(hwnd, name, name.Capacity);
                    IntPtr label = GetDlgItem(hwnd, 0xFFFF);
                    if (name.ToString() != "#32770" || label == IntPtr.Zero || !seen.Add(hwnd)) return true;
                    var text = new StringBuilder(2000);
                    GetWindowText(label, text, text.Capacity);
                    said.Add(text.ToString());
                    if (GetDlgItem(hwnd, 7) != IntPtr.Zero) PostMessage(hwnd, 0x111, (IntPtr)7, IntPtr.Zero); // WM_COMMAND, IDNO
                    else PostMessage(hwnd, 0x10, IntPtr.Zero, IntPtr.Zero); // WM_CLOSE
                    return true;
                }, IntPtr.Zero);
            };
            timer.Start();
            act();
            Pump(100);
        }
        return said;
    }

    static IEnumerable<Control> Inside(Control c) { return c.Controls.Cast<Control>().SelectMany(k => new[] { k }.Concat(Inside(k))); }

    static void ResumeSaysWhatNoDoes()
    {
        var files = Pictures(Folder("resumetext"), 4);
        var form = Open("ui=old");
        WriteSaved(files);
        var said = BoxesDuring(() => Call(form, "OfferResume"));
        Check(said.Count == 1 && said[0].Contains("No deletes the saved tournament") && said[0].Contains("Your images are not touched"),
            "the old look's Resume question says what No does: " + string.Join(" / ", said));
        Check(!File.Exists(DataFile("tournament.txt")), "and No does it");
        Close(form);
    }

    static void LoserListByKeys()
    {
        var form = Open("ui=old");
        var list = (ComboBox)Get(form.CurrentLayout, "_cmbAction");
        Action<Keys> press = k => SendMessage(list.Handle, 0x100, (IntPtr)(int)k, (IntPtr)1);
        var said = BoxesDuring(() => { press(Keys.Down); press(Keys.Down); });
        Check(said.Count == 0 && form.LoserActionIndex == MainForm.KeepAction && list.Text == "Leave in place",
            "Down twice chooses Leave in place, without a question: " + list.Text + ", " + said.Count + " question(s)");
        said = BoxesDuring(() => press(Keys.Down));
        Check(said.Count == 1 && said[0].Contains("permanently") && form.LoserActionIndex == MainForm.KeepAction && list.Text == "Leave in place",
            "the last one, Delete permanently, asks, and No goes back: " + list.Text);
        press(Keys.Up);
        Check(form.LoserActionIndex == MainForm.RecycleAction, "Up goes back to the Recycle Bin");
        Close(form);
        // The number in settings.ini keeps its meaning.
        foreach (int saved in Enumerable.Range(0, MainForm.LoserActionNames.Length))
        {
            form = Open("ui=old", "loserAction=" + saved);
            list = (ComboBox)Get(form.CurrentLayout, "_cmbAction");
            Check(form.LoserActionIndex == saved && list.Text == MainForm.LoserActionNames[saved], "loserAction=" + saved + " still shows " + MainForm.LoserActionNames[saved] + ": " + list.Text);
            Close(form);
        }
    }

    static void OldLookNames()
    {
        var form = Open("ui=old");
        var losers = (TextBox)Get(form.CurrentLayout, "_txtLosers");
        Check(losers.AccessibilityObject.Name == "Losers folder", "the Losers folder box has a name: " + losers.AccessibilityObject.Name);
        var logo = Inside(form).OfType<LogoBox>().Single();
        Check(!logo.TabStop && logo.AccessibilityObject.Name == "RulZ Image Tournament" && logo.AccessibilityObject.Role == AccessibleRole.Graphic,
            "the logo is no tab stop, and has a name: " + logo.AccessibilityObject.Name);
        Close(form);
    }

    static void SubfoldersHint()
    {
        foreach (bool sub in new[] { true, false })
        {
            var form = Open("ui=old", "subfolders=" + sub);
            var said = BoxesDuring(() =>
            {
                form.AddFromAnotherLaunch(new[] { Folder("empty") }, true);
                WaitFor(() => !(bool)Get(form, "_collecting"));
            });
            Check(said.Count == 1 && said[0].StartsWith("No images were found there.") && said[0].Contains("turn on Subfolders in the toolbar") == !sub,
                "Subfolders " + (sub ? "on" : "off") + ": " + string.Join(" / ", said));
            Close(form);
        }
    }

    static void ChooseLookByKeys()
    {
        using (var d = (Form)Activator.CreateInstance(typeof(MainForm).Assembly.GetType("RulZ.ImageTournament.ChooseLookDialog"), true))
        {
            d.Show();
            Pump(50);
            Control dark = (Control)Get(d, "_dark"), light = (Control)Get(d, "_light"), go = (Control)Get(d, "_continue"), hint = (Control)Get(d, "_hint");
            var stops = new List<Control>();
            for (Control c = d.GetNextControl(null, true); c != null; c = d.GetNextControl(c, true)) if (c.CanSelect && c.TabStop) stops.Add(c);
            Check(stops.Count == 1 && stops[0] == go, "only Continue takes the focus: " + stops.Count + " tab stop(s)");
            Check(dark.AccessibilityObject.Name == "Dark" && light.AccessibilityObject.Name == "Light" && light.AccessibilityObject.Role == AccessibleRole.RadioButton,
                "the cards have names: " + dark.AccessibilityObject.Name + ", " + light.AccessibilityObject.Name);
            Check(hint.Text.Contains("left and right arrow keys") && hint.Bottom <= go.Top && go.Bottom < d.ClientSize.Height && hint.Right < d.ClientSize.Width,
                "the arrow keys are named, above Continue: " + hint.Bounds + " " + go.Bounds);
            Call(light, "OnClick", EventArgs.Empty); // sent mouse messages only click when no other program's window is over this one
            Check(Get(d, "_selected") == Palette.Light, "a click still chooses");
            var msg = new Message();
            Call(d, "ProcessCmdKey", msg, Keys.Left);
            Check(Get(d, "_selected") == Palette.Dark, "and so do the arrow keys");
            Check((dark.AccessibilityObject.State & AccessibleStates.Checked) != 0 && (light.AccessibilityObject.State & AccessibleStates.Checked) == 0,
                "a screen reader can tell which one is chosen: " + dark.AccessibilityObject.State + " / " + light.AccessibilityObject.State);
        }
    }

    // The pixels of the view's edge: the frame that shows the focus is there and nowhere else.
    static Color[] Edge(Control view)
    {
        using (var b = new Bitmap(view.Width, view.Height))
        {
            view.DrawToBitmap(b, view.ClientRectangle);
            return new[] { b.GetPixel(0, b.Height / 3), b.GetPixel(b.Width - 1, b.Height / 3), b.GetPixel(b.Width / 3, 0), b.GetPixel(b.Width / 3, b.Height - 1) };
        }
    }

    static void ImageAreaFocus()
    {
        foreach (string look in new[] { "old", "new" })
        {
            var form = Open("ui=" + look);
            Add(form, Pictures(Folder("focus" + look), 2));
            var view = (CompareView)Get(form, "_view");
            Check(view.AccessibilityObject.Name == "Images to compare", "the image area has a name (" + look + " look): " + view.AccessibilityObject.Name);
            Color line = Color.FromArgb(Theme.BorderStrong.ToArgb());
            form.Activate();
            view.Focus();
            Pump(50);
            SendMessage(form.Handle, 0x127, (IntPtr)(1 | 1 << 16), IntPtr.Zero); // WM_CHANGEUISTATE: hide the focus signs, as before the first Tab
            Pump(50);
            Check(view.Focused && !Edge(view).Contains(line), "no frame before the keyboard is used (" + look + " look)");
            var pick = Message.Create(view.Handle, 0x100, (IntPtr)(int)Keys.Left, (IntPtr)0x40000001); // a held key, which picks nothing
            view.PreProcessMessage(ref pick);
            Pump(50);
            Check(view.Focused && !Edge(view).Contains(line), "nor when an arrow key picks (" + look + " look)");
            SendMessage(form.Handle, 0x127, (IntPtr)(2 | 1 << 16), IntPtr.Zero); // and show them
            Pump(50);
            Check(view.Focused && Edge(view).All(c => c == line), "the focus is shown as a frame (" + look + " look): focused " + view.Focused + ", " + string.Join(" ", Edge(view).Select(c => c.Name)) + ", wanted " + line.Name);
            Inside(form).OfType<ButtonBase>().First(c => c.CanFocus && c.TabStop).Focus();
            Pump(50);
            Check(!view.Focused && !Edge(view).Contains(line), "and the frame goes with the focus (" + look + " look)");
            Close(form);
        }
    }
}
