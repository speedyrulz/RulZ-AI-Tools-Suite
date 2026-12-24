using System;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("RulZ Image Tournament")]
[assembly: System.Reflection.AssemblyProduct("RulZ Image Tournament")]
[assembly: System.Reflection.AssemblyVersion("1.13.0.0")]
[assembly: System.Reflection.AssemblyFileVersion("1.13.0.0")]
// csc doesn't add this on its own (Visual Studio does). Without it .NET runs the app with the defaults of .NET 4.5:
// paths over 260 characters blocked, and WinForms' accessibility improvements (screen readers, high-contrast
// colours) left off. build.ps1 -Test checks it's in the built .exe.
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8", FrameworkDisplayName = ".NET Framework 4.8")]

namespace RulZ.ImageTournament
{
    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            // Paths longer than 260 characters (deep folders, AI images named after their prompt). The manifest
            // opts in on the Windows side, and the target framework attribute above already makes these .NET's
            // defaults; setting them here as well keeps long paths working if the attribute is ever lost. They
            // must be set before anything touches a path, and .NET reads them once. Everything else is in Run:
            // when Main itself mentioned Settings, compiling Main ran Settings' static initializer (which resolves
            // a path) before these lines, and long paths stayed blocked.
            AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
            Run(args);
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static void Run(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.ThreadException += (s, e) =>
                MessageBox.Show(e.Exception.Message, "RulZ Image Tournament", MessageBoxButtons.OK, MessageBoxIcon.Error);

            using (var instance = new SingleInstance(Settings.Folder))
            {
                // Already running: hand it these paths (it comes to the front) instead of opening a second window.
                if (!instance.IsFirst)
                {
                    if (instance.SendToFirst(args)) return;
                    // It may be closing (it turns launches away then): once it has saved and ended, this copy runs.
                    if (!instance.TryBecomeFirst(15000))
                    {
                        // Two windows would both write the saved tournament, so this launch stops instead.
                        MessageBox.Show("RulZ Image Tournament is already open, but its window isn't responding (it may "
                                + "still be moving a large file). Try again in a moment.\n\nIf it stays stuck, end it in "
                                + "Task Manager and start it again: your picks up to the last save are kept.",
                            "RulZ Image Tournament", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        return;
                    }
                }

                // .NET notes which methods a start compiles, and compiles those ahead on another processor at the next start:
                // the first pair is there about 10% sooner. Nothing is noted before the folder exists (the first start).
                System.Runtime.ProfileOptimization.SetProfileRoot(Settings.Folder);
                System.Runtime.ProfileOptimization.StartProfile("startup.profile");

                // Listen before the window is built: the first-run question opens from its constructor, and a
                // launch during it used to wait 10 seconds and then open a second copy. Until the window is shown
                // the paths are queued (see LaunchInbox), and also kept in launches.txt; paths a copy that ended
                // before its window was shown left there join the queue.
                string launches = MainForm.LaunchesPath;
                var inbox = new LaunchInbox(LaunchInbox.HoldMs, launches);
                inbox.Preload(QueuedLaunches.Read(launches));
                instance.Listen((paths, background) => inbox.Receive(paths, background));

                // Paths passed on the command line (or dropped onto the .exe) start a tournament.
                var form = new MainForm(args);
                form.Shown += delegate
                {
                    // Posted, not Invoked: the listening thread never blocks on a busy window. A launch that
                    // arrives while this copy is closing isn't answered and runs itself instead of being lost.
                    inbox.SetReady(
                        run =>
                        {
                            try { form.BeginInvoke(run); return true; }
                            catch (InvalidOperationException) { return false; } // window gone (ObjectDisposedException too)
                        },
                        (paths, background) => form.AddFromAnotherLaunch(paths, background),
                        (paths, background) => form.AddQueuedLaunches(paths, background));
                };
                Application.Run(form);
            }
        }
    }
}
