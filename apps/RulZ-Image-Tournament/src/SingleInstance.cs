using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Pipes;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Threading;

namespace RulZ.ImageTournament
{
    // One running copy per user, Windows session and data folder. A second launch (Send to, a double-click
    // while the app is open, files dropped on the .exe) hands its paths to the running copy over a named pipe
    // and exits, so two copies never read and overwrite the same tournament.txt. Only the same Windows user
    // can open the pipe. The running copy listens from the moment it starts (before its window exists, so a
    // launch during the first-run "Choose your look" question is taken too) and answers only once its window
    // has the paths, or once they are queued for a window that isn't shown yet. If it doesn't answer, the new
    // copy simply runs as before.
    // The pipe serves one launch at a time and the running copy may hold a launch for up to LaunchInbox.HoldMs
    // while its window is busy, so a launch waits longer than that to connect (another launch may be held) and
    // for the answer; otherwise it would give up and open a second copy while the first was still about to
    // take its paths.
    sealed class SingleInstance : IDisposable
    {
        const int ConnectTimeoutMs = 70000;
        const int AnswerTimeoutMs = 60000;
        const int ASFW_ANY = -1;

        readonly Mutex _mutex;
        readonly string _pipeName;

        public bool IsFirst { get; private set; }

        public SingleInstance(string dataFolder)
        {
            string user = WindowsIdentity.GetCurrent().User.Value;
            int session = Process.GetCurrentProcess().SessionId;
            string key;
            using (var sha = SHA256.Create())
            {
                byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(user + "|" + session + "|" + dataFolder.ToUpperInvariant()));
                key = BitConverter.ToString(hash, 0, 12).Replace("-", "");
            }
            _pipeName = "RulZ.ImageTournament." + key;
            try
            {
                bool createdNew;
                _mutex = new Mutex(true, @"Local\" + _pipeName, out createdNew);
                IsFirst = createdNew;
            }
            catch (UnauthorizedAccessException)
            {
                // A copy running as administrator holds it and a normal launch may not open it. Then this copy
                // tries to hand over its paths, and if that's refused too, it simply runs as well.
                _mutex = null;
            }
        }

        // Sends the paths (made absolute here, since the running copy has its own current folder) to the
        // running copy, which also comes to the front. True only once the running copy has confirmed that it
        // took them; false if it didn't (then this copy runs itself, so the paths aren't lost).
        // The message is a 4-byte length and the paths joined by newlines in UTF-8; the answer is one byte.
        public bool SendToFirst(string[] args)
        {
            var paths = args.Select(Absolute).Where(p => p != null).ToArray();
            try
            {
                // Asynchronous, so a write or read that never completes can be given up on (and the pipe closed).
                using (var pipe = new NamedPipeClientStream(".", _pipeName, PipeDirection.InOut, PipeOptions.Asynchronous))
                {
                    // In short steps: if the running copy has ended meanwhile (a crash), there is nobody to wait
                    // for, and this copy takes over at once instead of after the whole timeout.
                    var waited = Stopwatch.StartNew();
                    while (true)
                    {
                        try { pipe.Connect(1000); break; }
                        catch (TimeoutException)
                        {
                            if (TryBecomeFirst(0) || waited.ElapsedMilliseconds >= ConnectTimeoutMs) return false;
                        }
                    }
                    AllowSetForegroundWindow(ASFW_ANY); // let the running copy bring its window forward
                    byte[] data = Encoding.UTF8.GetBytes(string.Join("\n", paths));
                    var message = new byte[4 + data.Length];
                    BitConverter.GetBytes(data.Length).CopyTo(message, 0);
                    data.CopyTo(message, 4);
                    // The pipe has no buffer: the write waits until the running copy reads it, which a frozen copy
                    // never does. Without a time limit this launch hung, invisibly, for good.
                    if (!pipe.WriteAsync(message, 0, message.Length).Wait(AnswerTimeoutMs)) return false;
                    var answer = new byte[1];
                    var read = pipe.ReadAsync(answer, 0, 1);
                    return read.Wait(AnswerTimeoutMs) && read.Result == 1 && answer[0] == Accepted;
                }
            }
            catch (TimeoutException) { return false; }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
            catch (AggregateException) { return false; } // the read failed: the running copy hung up
        }

        const byte Accepted = 1;
        const int MaxMessage = 1 << 24; // 16 MB of paths is far more than any launch passes

        // Starts taking paths from later launches on a background thread. received runs on that thread and
        // returns whether the paths were taken (see LaunchInbox); only then is the launch told so.
        public void Listen(Func<string[], bool> received)
        {
            new Thread(() => Serve(received)) { IsBackground = true, Name = "Later launches" }.Start();
        }

        void Serve(Func<string[], bool> received)
        {
            var security = new PipeSecurity();
            security.AddAccessRule(new PipeAccessRule(WindowsIdentity.GetCurrent().User, PipeAccessRights.FullControl, AccessControlType.Allow));
            while (true)
            {
                try
                {
                    using (var pipe = new NamedPipeServerStream(_pipeName, PipeDirection.InOut, 1, PipeTransmissionMode.Byte,
                        PipeOptions.None, 0, 0, security))
                    {
                        pipe.WaitForConnection();
                        byte[] size = ReadExactly(pipe, 4);
                        int length = size == null ? -1 : BitConverter.ToInt32(size, 0);
                        if (length < 0 || length > MaxMessage) continue;
                        byte[] data = ReadExactly(pipe, length);
                        if (data == null) continue;
                        string[] paths = Encoding.UTF8.GetString(data).Split(new[] { '\n' }, StringSplitOptions.RemoveEmptyEntries);
                        if (!received(paths)) continue; // no answer: the launch runs itself
                        pipe.WriteByte(Accepted);
                        pipe.Flush();
                        pipe.WaitForPipeDrain();
                    }
                }
                catch (IOException) { Thread.Sleep(200); }      // a launch that hung up early; keep listening
                catch (UnauthorizedAccessException) { return; } // the name is taken by something else
            }
        }

        static byte[] ReadExactly(Stream s, int count)
        {
            var buffer = new byte[count];
            for (int done = 0; done < count; )
            {
                int n = s.Read(buffer, done, count - done);
                if (n <= 0) return null;
                done += n;
            }
            return buffer;
        }

        static string Absolute(string path)
        {
            try { return Path.GetFullPath(path); }
            catch (ArgumentException) { return null; }
            catch (NotSupportedException) { return null; }
            catch (IOException) { return null; }
            catch (System.Security.SecurityException) { return null; }
        }

        // Called when the running copy didn't take this launch's paths. If it ends within waitMs (it was closing,
        // or crashed: Windows frees its lock when the process ends), this copy takes the lock and runs. If it is
        // still running (its window busy, or still closing), this copy must not open a second window writing the
        // same tournament.txt: false. A copy that couldn't open the lock (one running as administrator holds it)
        // runs as before.
        public bool TryBecomeFirst(int waitMs)
        {
            if (_mutex == null || IsFirst) return true;
            try { IsFirst = _mutex.WaitOne(waitMs); }
            catch (AbandonedMutexException) { IsFirst = true; } // the running copy ended without releasing it
            return IsFirst;
        }

        public void Dispose()
        {
            if (_mutex == null) return;
            if (IsFirst) _mutex.ReleaseMutex();
            _mutex.Dispose();
        }

        [DllImport("user32.dll")]
        static extern bool AllowSetForegroundWindow(int processId);
    }

    // Hands the paths of later launches to the window. Receive runs on the listening thread, once per launch,
    // and returns whether the launch may be told its paths were taken.
    // Before the window is shown (the first-run question is open, or it is still being built) the paths are
    // queued and taken at once; SetReady passes them all to the window in one go.
    // After that each launch is posted to the UI thread and held until the window has added the paths or
    // HoldMs has passed. A small claim decides which side wins when both happen at about the same time: the UI
    // side claims it before adding, the listening side abandons it when the hold runs out. So either the
    // window adds the paths and the launch is told so, or the launch hears nothing and runs itself while the
    // window never adds them. Both at once (two copies with the same images) can't happen.
    sealed class LaunchInbox
    {
        public const int HoldMs = 50000;

        const int Pending = 0, Claimed = 1, Abandoned = 2;

        sealed class Handoff
        {
            public int State;
            public bool Added;
            public readonly ManualResetEventSlim Done = new ManualResetEventSlim(false);
        }

        readonly int _holdMs;
        readonly object _lock = new object();
        readonly List<string> _queued = new List<string>();
        bool _anyQueued; // a launch with no paths still brings the window forward
        bool _ready;
        Func<Action, bool> _post;
        Func<string[], bool> _add;

        public LaunchInbox(int holdMs)
        {
            _holdMs = holdMs;
        }

        // post runs an action on the UI thread later (false if it can't: the window is gone); add hands paths
        // to the window on that thread and returns false if the window can't take them (it is closing).
        public void SetReady(Func<Action, bool> post, Func<string[], bool> add)
        {
            string[] queued;
            bool any;
            lock (_lock)
            {
                _post = post;
                _add = add;
                _ready = true;
                queued = _queued.ToArray();
                any = _anyQueued;
                _queued.Clear();
                _anyQueued = false;
            }
            // These launches were already told their paths were taken, so nothing waits for the result.
            if (any) post(() => add(queued));
        }

        public bool Receive(string[] paths)
        {
            Func<Action, bool> post;
            Func<string[], bool> add;
            lock (_lock)
            {
                if (!_ready)
                {
                    _queued.AddRange(paths);
                    _anyQueued = true;
                    return true;
                }
                post = _post;
                add = _add;
            }

            // Done isn't disposed: the UI thread may still be inside Set when this thread wakes up and returns.
            var handoff = new Handoff();
            Action run = () =>
            {
                // Lost to the listening thread: the launch already runs itself, so the paths must not be added.
                if (Interlocked.CompareExchange(ref handoff.State, Claimed, Pending) != Pending) return;
                try { handoff.Added = add(paths); }
                finally { handoff.Done.Set(); }
            };
            if (!post(run)) return false;
            if (handoff.Done.Wait(_holdMs)) return handoff.Added;
            // The window didn't get to it in time. Abandon it, unless the window has just started adding the
            // paths: then wait for that, since it only takes a moment.
            if (Interlocked.CompareExchange(ref handoff.State, Abandoned, Pending) == Pending) return false;
            handoff.Done.Wait();
            return handoff.Added;
        }
    }
}
