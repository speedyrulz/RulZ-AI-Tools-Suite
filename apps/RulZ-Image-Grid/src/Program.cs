using System;
using System.Runtime;
using System.Runtime.CompilerServices;
using System.Windows;

[assembly: System.Reflection.AssemblyTitle("RulZ Image Grid")]
[assembly: System.Reflection.AssemblyProduct("RulZ Image Grid")]
[assembly: System.Reflection.AssemblyVersion("1.6.3.0")]
[assembly: System.Reflection.AssemblyFileVersion("1.6.3.0")]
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
            // From the second start on, .NET compiles the methods the last start used on another thread. It keeps their
            // list in the settings folder, and does nothing where that folder doesn't exist yet or can't be written.
            if (!BackgroundMode.IsOn())
            {
                ProfileOptimization.SetProfileRoot(Settings.Folder);
                ProfileOptimization.StartProfile("startup.profile");
            }
            Run(args);
        }

        // A method of its own, so that compiling it comes after the profile has started.
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Run(string[] args)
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
            StartLook(app, settings, firstRun ? ChooseLookDialog.Ask : (Func<Palette>)null);
            Theme.Page = (int.TryParse(settings.Get("pageSize", ""), out int page) ? CleanPageSize(page) : PageDefault) / 100.0;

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

        /// <summary>
        /// Loads the look and the colors the settings name. The new look is a preview: the old one stays the default
        /// until it is switched on (ui=new).
        /// </summary>
        /// <param name="ask">On a first run, the question that picks dark or light; it is asked in the old look. Null otherwise.</param>
        internal static void StartLook(Application app, Settings settings, Func<Palette> ask)
        {
            bool newLook = settings.Get("ui", "old") == "new", light = settings.Get("theme", "dark") == "light";
            if (newLook && ask == null)
            {
                Theme.Init(app, light ? NewPalettes.Light : NewPalettes.Dark, true); // not the old look first
                return;
            }
            Theme.Init(app, light ? Palette.Light : Palette.Dark);
            if (ask != null)
            {
                var look = ask();
                Theme.Apply(look);
                settings.Set("theme", look.IsLight ? "light" : "dark");
                settings.Save();
            }
            if (newLook) Theme.SetLook(true);
        }
    }
}
