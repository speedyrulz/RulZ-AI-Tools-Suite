using System.Windows.Forms;

namespace RulZ.ImageTournament
{
    // What the status area shows. MainForm fills it in; the layout decides how it looks.
    sealed class StatusInfo
    {
        public bool HasMatch;
        public string Champion;          // full path, or null
        public int Round, MatchInRound, MatchesInRound, Remaining, MatchesPlayed, TotalMatches;
        public string Bye;               // full path of the image with a bye this round, or null
        public string SendNote;          // feedback after Send to, shown for a few seconds, or null
        public bool CanUndo;
        public bool CanDecideLater, CanKeepBoth;
        public bool CanShowStandings;

        public bool IsEmpty { get { return !HasMatch && Champion == null; } }
    }

    // A question or notice. Text is what the old UI's message box shows, word for word; the new UI shows Title
    // over Body (Text when Body is null) and names its buttons with YesText / NoText.
    sealed class Notice
    {
        public string Title, Text, Body;
        public MessageBoxButtons Buttons = MessageBoxButtons.OK;
        public MessageBoxIcon Icon = MessageBoxIcon.Information;
        public MessageBoxDefaultButton Default = MessageBoxDefaultButton.Button1;
        public string YesText, NoText;
        public bool Dangerous; // Yes removes something for good: the new UI draws it as a danger button
    }

    // The visible part of the main window around the images: the old toolbar (OldUi) or the new look (NewUi).
    // MainForm owns the tournament, the files, the settings and the CompareView; a layout only shows them and
    // reports what the user does through MainForm's methods. Switching UI builds the other layout in place.
    abstract class UiLayout
    {
        protected readonly MainForm Form;

        protected UiLayout(MainForm form) { Form = form; }

        // The noun after a number of matches: "1 match", "2 matches".
        internal static string Matches(int count) { return count == 1 ? "match" : "matches"; }

        // Adds the layout's controls to the form (the CompareView is already there, docked to fill).
        public abstract void Build();

        // Removes and disposes the layout's controls.
        public abstract void Teardown();

        // True when the layout sizes its controls in 96-DPI units and needs the form's DPI scaling applied after
        // a later rebuild (the form scales them itself only once, at startup).
        public virtual bool NeedsDpiScaling { get { return false; } }

        // The form has just applied its one-time DPI scaling, to every control in it. A layout that already sizes its
        // controls in device pixels sets those sizes again.
        public virtual void FormScaled() { }

        // Colors the layout's controls from Theme.Current.
        public abstract void ApplyTheme();

        // Shows the options as they are in MainForm (after a change was refused, or at startup).
        public abstract void ShowOptions();

        public abstract void ShowStatus(StatusInfo status);

        public abstract void ShowSendButton(bool visible);

        // offered: before the first pick. enabled: and nothing else is going on.
        public abstract void ShowCullButton(bool offered, bool enabled);

        public DialogResult Ask(Notice notice) { return Ask(notice, Form); }

        public abstract DialogResult Ask(Notice notice, IWin32Window owner);

        // The message the empty view shows, and the label over the champion.
        public abstract string WelcomeText { get; }
        public abstract string ChampionBanner { get; }

        // True while a control of the layout's own (a side panel) should get the arrow keys and Esc.
        public virtual bool OwnsKeys { get { return false; } }

        // Esc was pressed while OwnsKeys was false; true if the layout used it.
        public virtual bool HandleEscape() { return false; }

        // Tab or Shift+Tab was pressed; true if the layout moved the focus itself.
        public virtual bool HandleTab(bool forward) { return false; }

        // A pick key was pressed (true: left), so the matching button can show it.
        public virtual void PickKeyPressed(bool left) { }
    }
}
