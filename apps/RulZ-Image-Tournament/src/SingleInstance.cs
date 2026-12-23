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
        const int PollMs = 250;
        // Bit 30 of the message's length: the launch that sent it runs with RULZ_BACKGROUND (an agent testing the app),
        // so the running copy takes the paths without coming to the front. A copy from before this was added turns
        // such a launch away (the length is too big) and hangs up without an answer: the launch then sends once more
        // without the bit (see SendToFirst), so an old copy takes the paths instead of the launch waiting for it to end.
        const int BackgroundBit = 1 << 30;

        enum LockState { Have, Denied, Missing }

        readonly string _mutexName;
        readonly string _pipeName;
        Mutex _mutex;
        // The lock exists but this copy may not even wait on it (a copy started by another account holds it, or
        // one from before 1.4.2 running as administrator, whose lock left this user out). It counts as taken:
        // TryBecomeFirst keeps trying to create or open it instead of running a second window.
        bool _unreachable;

        public bool IsFirst { get; private set; }

        public SingleInstance(string dataFolder) : this(null, PipeNameFor(dataFolder))
        {
        }

        // The tests pass their own names. No mutex name: the pipe's, in this Windows session.
        internal SingleInstance(string mutexName, string pipeName)
        {
            _mutexName = mutexName ?? @"Local\" + pipeName;
            _pipeName = pipeName;
            LockState state = GetLock();
            // Not there and not creatable: the copy holding it may have just ended. Once more; if it is still
            // neither, this copy can't create named objects at all and runs unlocked, as it always did.
            if (state == LockState.Missing) state = GetLock();
            _unreachable = state == LockState.Denied;
        }

        static string PipeNameFor(string dataFolder)
        {
            string user = WindowsIdentity.GetCurrent().User.Value;
            int session = Process.GetCurrentProcess().SessionId;
            using (var sha = SHA256.Create())
            {
                byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(user + "|" + session + "|" + dataFolder.ToUpperInvariant()));
                return "RulZ.ImageTournament." + BitConverter.ToString(hash, 0, 12).Replace("-", "");
            }
        }

        // For the tests: the lock's handle, or null.
        internal Mutex Lock { get { return _mutex; } }

        // Creates the lock (taking it), or opens it if another copy has it. The lock grants this user waiting on
        // it and releasing it by name: a copy running as administrator otherwise creates it with a default
        // security that leaves the normal user out, so a normal launch couldn't wait for it and, when the
        // hand-off over the pipe failed, opened a second window writing the same tournament.txt.
        LockState GetLock()
        {
            try
            {
                var security = new MutexSecurity();
                security.AddAccessRule(new MutexAccessRule(WindowsIdentity.GetCurrent().User,
                    MutexRights.Synchronize | MutexRights.Modify, AccessControlType.Allow));
                bool createdNew;
                _mutex = new Mutex(true, _mutexName, out createdNew, security);
                IsFirst = createdNew;
                return LockState.Have;
            }
            catch (UnauthorizedAccessException) { }
            // It exists and its security doesn't give this user everything: open it with what it does give.
            // Waiting only needs Synchronize; without Modify, Dispose can't release it, which ending the process does.
            foreach (var rights in new[] { MutexRights.Synchronize | MutexRights.Modify, MutexRights.Synchronize })
            {
                try
                {
                    _mutex = Mutex.OpenExisting(_mutexName, rights);
                    IsFirst = false;
                    return LockState.Have;
                }
                catch (WaitHandleCannotBeOpenedException) { return LockState.Missing; }
                catch (UnauthorizedAccessException) { }
            }
            return LockState.Denied;
        }

        // Sends the paths (made absolute here, since the running copy has its own current folder) to the
        // running copy, which also comes to the front. True only once the running copy has confirmed that it
        // took them; false if it didn't (then this copy runs itself, so the paths aren't lost).
        // The message is a 4-byte length and the paths joined by newlines in UTF-8; the answer is one byte.
        public bool SendToFirst(string[] args)
        {
            var paths = args.Select(Absolute).Where(p => p != null).ToArray();
            bool background = BackgroundMode.IsOn();
            Answer answer = Send(paths, background, background);
            // A copy from before the background bit hangs up on a flagged length before it reads any path, so nothing
            // has been taken: once more without the bit. The running copy still gets no right to the foreground, so at
            // most its taskbar button flashes. Silence after the paths were read (a refusal by 1.8.0, an answer that was
            // lost) is never sent again: the paths could be taken twice, or a busy copy could come forward.
            if (background && answer == Answer.RefusedLength) answer = Send(paths, false, true);
            return answer == Answer.Accepted;
        }

        // RefusedLength: the running copy read the length and hung up before reading the paths.
        enum Answer { Accepted, Declined, None, TimedOut, RefusedLength }

        // One try. flagged: the length carries BackgroundBit. quiet: the running copy is not allowed to take the
        // foreground (AllowSetForegroundWindow is not called).
        Answer Send(string[] paths, bool flagged, bool quiet)
        {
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
                            if (TryBecomeFirst(0) || waited.ElapsedMilliseconds >= ConnectTimeoutMs) return Answer.TimedOut;
                        }
                    }
                    if (!quiet) AllowSetForegroundWindow(ASFW_ANY); // let the running copy bring its window forward
                    // A launch without paths sends one newline (read as no paths by every copy): the paths are then
                    // never empty, and their write below tells an old copy's hang-up apart.
                    byte[] data = Encoding.UTF8.GetBytes(paths.Length == 0 ? "\n" : string.Join("\n", paths.Select(PathText.Escape)));
                    byte[] length = BitConverter.GetBytes(flagged ? data.Length | BackgroundBit : data.Length);
                    // The pipe has no buffer: a write waits until the running copy reads it, which a frozen copy
                    // never does. Without a time limit this launch hung, invisibly, for good.
                    var writing = Stopwatch.StartNew(); // both writes share one time limit, as the single write did
                    if (!pipe.WriteAsync(length, 0, 4).Wait(AnswerTimeoutMs)) return Answer.TimedOut;
                    // In a write of its own: a copy that hangs up after the length (one from before the background
                    // bit, refusing a flagged length) makes this write fail, before any path was read.
                    try
                    {
                        int left = (int)Math.Max(0, AnswerTimeoutMs - writing.ElapsedMilliseconds);
                        if (!pipe.WriteAsync(data, 0, data.Length).Wait(left)) return Answer.TimedOut;
                    }
                    catch (AggregateException e)
                    {
                        if (e.InnerException is IOException) return Answer.RefusedLength;
                        throw;
                    }
                    catch (IOException) { return Answer.RefusedLength; }
                    var answer = new byte[1];
                    var read = pipe.ReadAsync(answer, 0, 1);
                    if (!read.Wait(AnswerTimeoutMs)) return Answer.TimedOut;
                    if (read.Result != 1) return Answer.None;
                    return answer[0] == Accepted ? Answer.Accepted : answer[0] == Declined ? Answer.Declined : Answer.None;
                }
            }
            catch (TimeoutException) { return Answer.TimedOut; }
            catch (IOException) { return Answer.None; }  // hung up while this launch was still writing
            catch (UnauthorizedAccessException) { return Answer.None; }
            catch (AggregateException) { return Answer.None; } // the write or read failed: the running copy hung up
        }

        const byte Accepted = 1;
        // Sent since the background bit, when the paths were not taken. Older launches treat it as no answer.
        const byte Declined = 2;
        const int MaxMessage = 1 << 24; // 16 MB of paths is far more than any launch passes

        // Starts taking paths from later launches on a background thread. received runs on that thread and
        // returns whether the paths were taken (see LaunchInbox); only then is the launch told so.
        public void Listen(Func<string[], bool> received)
        {
            Listen((paths, background) => received(paths));
        }

        // The same, and received is also told whether that launch was started in the background (RULZ_BACKGROUND).
        public void Listen(Func<string[], bool, bool> received)
        {
            new Thread(() => Serve(received)) { IsBackground = true, Name = "Later launches" }.Start();
        }

        void Serve(Func<string[], bool, bool> received)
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
                        bool background = length >= 0 && (length & BackgroundBit) != 0;
                        if (background) length &= ~BackgroundBit;
                        if (length < 0 || length > MaxMessage) continue;
                        byte[] data = ReadExactly(pipe, length);
                        if (data == null) continue;
                        string[] paths = Encoding.UTF8.GetString(data).Split(new[] { '\n' }, StringSplitOptions.RemoveEmptyEntries)
                            .Select(PathText.Unescape).ToArray();
                        if (!received(paths, background))
                        {
                            // Said, so a background launch does not take the silence for an old copy and send again.
                            pipe.WriteByte(Declined);
                            pipe.Flush();
                            pipe.WaitForPipeDrain();
                            continue; // the launch runs itself
                        }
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
        // same tournament.txt: false. When the lock can't even be opened (see _unreachable), this copy tries every
        // PollMs to create or open it until waitMs runs out (waitMs 0: once). Only a copy that can't create named
        // objects at all runs unlocked, as before.
        public bool TryBecomeFirst(int waitMs)
        {
            if (IsFirst) return true;
            if (_mutex == null && !_unreachable) return true;
            var clock = Stopwatch.StartNew();
            while (_mutex == null)
            {
                if (GetLock() == LockState.Have) break;
                int left = waitMs - (int)clock.ElapsedMilliseconds;
                if (left <= 0) return false;
                Thread.Sleep(Math.Min(PollMs, left));
            }
            if (IsFirst) return true; // created it: the holder has ended
            int rest = Math.Max(0, waitMs - (int)clock.ElapsedMilliseconds);
            try { IsFirst = _mutex.WaitOne(rest); }
            catch (AbandonedMutexException) { IsFirst = true; } // the running copy ended without releasing it
            return IsFirst;
        }

        public void Dispose()
        {
            if (_mutex == null) return;
            // Opened without the right to release it (Synchronize only): Windows releases it when this process ends.
            if (IsFirst)
                try { _mutex.ReleaseMutex(); }
                catch (ApplicationException) { }
                catch (UnauthorizedAccessException) { }
            _mutex.Dispose();
        }

        [DllImport("user32.dll")]
        static extern bool AllowSetForegroundWindow(int processId);
    }

    // Hands the paths of later launches to the window. Receive runs on the listening thread, once per launch,
    // and returns whether the launch may be told its paths were taken.
    // Before the window is shown (the first-run question is open, or it is still being built) the paths are
    // queued and taken at once (and kept in launches.txt until the window has saved them); SetReady passes them
    // all to the window in one go.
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
        readonly string _journal; // launches.txt (see QueuedLaunches), or null for none
        readonly object _lock = new object();
        readonly List<string> _queued = new List<string>();
        bool _anyQueued; // a launch with no paths still brings the window forward
        bool _queuedNormal; // one of the queued launches was not a background one: the window comes forward
        bool _ready;
        Func<Action, bool> _post;
        Func<string[], bool, bool> _add;

        public LaunchInbox(int holdMs) : this(holdMs, null)
        {
        }

        public LaunchInbox(int holdMs, string journal)
        {
            _holdMs = holdMs;
            _journal = journal;
        }

        // Paths a copy that ended before its window was shown left in launches.txt: queued like the launches of
        // this copy, before Listen. Null (no file) queues nothing; a file with no usable path still reaches the
        // window, so the window deletes it.
        public void Preload(string[] paths)
        {
            if (paths == null) return;
            lock (_lock)
            {
                _queued.AddRange(paths);
                _anyQueued = true;
                _queuedNormal = true; // who started them isn't known: as before, they bring the window forward
            }
        }

        // post runs an action on the UI thread later (false if it can't: the window is gone); add hands paths
        // to the window on that thread and returns false if the window can't take them (it is closing).
        public void SetReady(Func<Action, bool> post, Func<string[], bool> add)
        {
            SetReady(post, add, add);
        }

        // addQueued takes the launches queued before now (they are also in launches.txt), add the later ones.
        public void SetReady(Func<Action, bool> post, Func<string[], bool> add, Func<string[], bool> addQueued)
        {
            SetReady(post, (paths, background) => add(paths), (paths, background) => addQueued(paths));
        }

        // The window is also told whether the launch was a background one (RULZ_BACKGROUND). For addQueued that is
        // true only when every queued launch was: one normal launch among them brings the window forward.
        public void SetReady(Func<Action, bool> post, Func<string[], bool, bool> add, Func<string[], bool, bool> addQueued)
        {
            string[] queued;
            bool any, allBackground;
            lock (_lock)
            {
                _post = post;
                _add = add;
                _ready = true;
                queued = _queued.ToArray();
                any = _anyQueued;
                allBackground = !_queuedNormal;
                _queued.Clear();
                _anyQueued = false;
                _queuedNormal = false;
            }
            // These launches were already told their paths were taken, so nothing waits for the result.
            if (any) post(() => addQueued(queued, allBackground));
        }

        public bool Receive(string[] paths)
        {
            return Receive(paths, false);
        }

        // background: the launch was started with RULZ_BACKGROUND (an agent testing the app).
        public bool Receive(string[] paths, bool background)
        {
            Func<Action, bool> post;
            Func<string[], bool, bool> add;
            lock (_lock)
            {
                if (!_ready)
                {
                    _queued.AddRange(paths);
                    _anyQueued = true;
                    if (!background) _queuedNormal = true;
                    // On disk before the launch is told they were taken (it then ends), so a crash or kill before
                    // the window is shown doesn't lose them. Under the lock, so SetReady (which then waits for
                    // this one small write) can't hand these paths to the window, which may save and delete
                    // the file, before they are written. A failed write is still answered: best effort.
                    if (_journal != null) QueuedLaunches.Append(_journal, paths);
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
                try { handoff.Added = add(paths, background); }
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
