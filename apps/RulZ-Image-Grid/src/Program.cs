using System;
using System.Windows;

[assembly: System.Reflection.AssemblyTitle("RulZ Image Grid")]
[assembly: System.Reflection.AssemblyProduct("RulZ Image Grid")]
[assembly: System.Reflection.AssemblyVersion("1.6.2.0")]
[assembly: System.Reflection.AssemblyFileVersion("1.6.2.0")]
// csc doesn't add this the way MSBuild does. Without it .NET keeps its pre-4.6.2 behaviour: WPF ignores the
// per-monitor DPI setting in app.manifest (the window keeps its first monitor's scale on another monitor) and
// paths longer than 260 characters can't be opened or saved even where Windows allows them.
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8", FrameworkDisplayName = ".NET Framework 4.8")]

namespace RulZImageGrid
{
    // RULZ_BACKGROUND: set by a coding agent that launches the app to test it, so the window opens minimized on the
    // taskbar without taking focus. Off unless it is 1, true, yes or on.
    public static class BackgroundMode
    {
        public static bool IsOn() { return Parse(Environment.GetEnvironmentVariable("RULZ_BACKGROUND")); }

        public static bool Parse(string value)
        {
            string v = (value ?? "").Trim().ToLowerInvariant();
            return v == "1" || v == "true" || v == "yes" || v == "on";
        }
    }

    public static class Program
    {
        // The new look's page size (the design guide's rule): 75% to 110% in 5% steps, 90% until the user picks another.
        public const int PageMin = 75, PageMax = 110, PageStep = 5, PageDefault = 90;

        /// <summary>A page size clamped to the range and rounded to the nearest step.</summary>
        public static int CleanPageSize(int percent)
        {
            percent = Math.Max(PageMin, Math.Min(PageMax, percent));
            return PageMin + (int)Math.Round((percent - PageMin) / (double)PageStep) * PageStep;
        }

        [STAThread]
        public static void Main(string[] args)
        {
            var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
            app.DispatcherUnhandledException += (s, e) =>
            {
                MessageBox.Show(e.Exception.Message, "RulZ Image Grid", MessageBoxButton.OK, MessageBoxImage.Error);
                e.Handled = true;
            };

            // First run asks for Dark or Light; after that the choice is remembered.
            var settings = Settings.Load();
            // RULZ_BACKGROUND: no question and nothing saved, so the user is still asked the first time they start the app.
            bool firstRun = !settings.Has("theme") && !BackgroundMode.IsOn();
            // The new look is a preview: the old one stays the default until it is switched on (ui=new). The first-run
            // question is asked in the old look.
            bool newLook = settings.Get("ui", "old") == "new", light = settings.Get("theme", "dark") == "light";
            if (newLook && !firstRun) Theme.Init(app, light ? NewPalettes.Light : NewPalettes.Dark, true);
            else Theme.Init(app, light ? Palette.Light : Palette.Dark);
            if (firstRun)
            {
                var look = ChooseLookDialog.Ask();
                Theme.Apply(look);
                settings.Set("theme", look.IsLight ? "light" : "dark");
                settings.Save();
            }

            Theme.Page = (int.TryParse(settings.Get("pageSize", ""), out int page) ? CleanPageSize(page) : PageDefault) / 100.0;
            if (newLook) Theme.SetLook(true); // after a first run; otherwise it's in use already

            var win = new MainWindow(settings);
            if (args.Length > 0) win.Loaded += (s, e) => win.AddFiles(args);
            app.MainWindow = win;
            app.ShutdownMode = ShutdownMode.OnMainWindowClose;
            if (BackgroundMode.IsOn())
            {
                win.ShowActivated = false;
                win.WindowState = WindowState.Minimized;
            }
            app.Run(win);
        }
    }
}
