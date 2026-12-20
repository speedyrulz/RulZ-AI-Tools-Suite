using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;

namespace RulZ.ImageTournament
{
    // Why a send did not happen, in plain words for the user.
    sealed class SendError : Exception
    {
        public SendError(string message) : base(message) { }
    }

    // "Send to" for RulZ Image Tournament, the sending half (docs/send-to-contract.md in the suite repository): the
    // champion is handed to RulZ Image Preparer. The app leaves a request file for the RulZ AI Tools Suite launcher and asks
    // Windows to open the launcher's shortcut; the launcher checks the request, asks the user and does the rest. The rules
    // (path rule, file name, the folder) are the contract's; tests/fixtures/send-to.json of the suite repository holds the
    // shared cases, and the tests of this app run them (build.ps1 -Test).
    //
    // Rules this file keeps:
    // - Nothing here creates a shared folder, a shortcut or anything the launcher owns; with no launcher shortcut there is
    //   nothing to ask, and the button stays hidden.
    // - Nothing defaults to a real path inside a function the tests call: the folder, the clock, the random digits and the
    //   start of Explorer are given in. Only DefaultFolder and StartExplorer know the real ones, and only the window uses them.
    // - A path is checked on its text, before the file system is asked, so the check gives the same answer everywhere.
    // - Nothing is moved, copied, changed or deleted in the picture.
    // C# 5 (the compiler in Windows): no string interpolation, no ?. and no expression-bodied members.
    static class SendTo
    {
        public const string AppId = "image-tournament";
        public const string ReceiverId = "image-preparer";
        // The receiver as the buttons and messages name it.
        public const string ReceiverName = "Image Preparer";
        public const int MaxBytes = 8 * 1024 * 1024; // a request file
        public const int MaxPath = 1024;             // characters

        static readonly string[] PictureTypes =
            { ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif", ".avif", ".jxl" };

        // ---------- where ----------

        // The folder shared with the launcher, or null when this process has none. RULZ_SEND_DIR names it, and when it is
        // set and blank there is none (tests, demos). Otherwise it is <appData>\RulZ AI Tools Suite\send. It may not
        // exist: only the launcher makes it. `getEnv` and `appData` are given in.
        public static string Folder(Func<string, string> getEnv, string appData)
        {
            string over = getEnv("RULZ_SEND_DIR");
            if (over != null) return over.Trim().Length > 0 ? over : null;
            if (string.IsNullOrWhiteSpace(appData)) return null;
            return Path.Combine(appData, "RulZ AI Tools Suite", "send");
        }

        // The real one, for the window.
        public static string DefaultFolder()
        {
            return Folder(Environment.GetEnvironmentVariable, Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData));
        }

        public static string LinkPath(string folder)
        {
            return string.IsNullOrWhiteSpace(folder) ? null : Path.Combine(folder, "launcher.lnk");
        }

        // True when there is a launcher to ask: its shortcut exists. Looked at again on every call.
        public static bool Available(string folder)
        {
            try
            {
                string link = LinkPath(folder);
                return link != null && File.Exists(link);
            }
            catch (ArgumentException) { return false; }
            catch (NotSupportedException) { return false; }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
        }

        // ---------- the rules ----------

        static bool IsAsciiLetter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

        // Lower case for ASCII letters only: .tif must not match a dotless i or a Turkish culture.
        static string AsciiLower(string s)
        {
            var b = new StringBuilder(s.Length);
            foreach (char c in s) b.Append(c >= 'A' && c <= 'Z' ? (char)(c + 32) : c);
            return b.ToString();
        }

        // Whole characters, as the Python readers count them (an emoji is one, not two).
        static int CodePoints(string s)
        {
            int n = 0;
            for (int i = 0; i < s.Length; i++)
            {
                if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) i++;
                n++;
            }
            return n;
        }

        // Half a character, which no UTF-8 file can hold.
        static bool HasLoneSurrogate(string s)
        {
            for (int i = 0; i < s.Length; i++)
            {
                if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) { i++; continue; }
                if (char.IsSurrogate(s[i])) return true;
            }
            return false;
        }

        static bool HasControl(string s)
        {
            foreach (char c in s) if (c < 0x20 || (c >= 0x7F && c <= 0x9F)) return true;
            return false;
        }

        static bool IsDeviceName(string part)
        {
            int dot = part.IndexOf('.');
            string name = AsciiLower((dot < 0 ? part : part.Substring(0, dot)).TrimEnd(' '));
            if (name == "con" || name == "prn" || name == "aux" || name == "nul") return true;
            return name.Length == 4 && (name.StartsWith("com", StringComparison.Ordinal) || name.StartsWith("lpt", StringComparison.Ordinal))
                && name[3] >= '0' && name[3] <= '9';
        }

        // Null when `text` is a path the contract accepts for `kind` ("folder", "pictures" or "lora"), else why not, in plain
        // words. Looks at the text only. Mirrors path_problem of rulz_sendto.py.
        public static string PathProblem(string kind, string text)
        {
            if (string.IsNullOrEmpty(text)) return "the path is empty";
            if (CodePoints(text) > MaxPath) return "the path is longer than " + MaxPath + " characters";
            if (HasLoneSurrogate(text)) return "the path has a character that cannot be saved";
            if (HasControl(text)) return "the path has a control character";
            if (text.StartsWith("\\\\", StringComparison.Ordinal))
                return text.Length > 2 && (text[2] == '?' || text[2] == '.') ? "it is a device path" : "it is on the network, not on a drive of this PC";
            if (text.IndexOf('/') >= 0) return "the path uses / instead of \\";
            if (text.Length < 3 || !IsAsciiLetter(text[0]) || text[1] != ':' || text[2] != '\\')
                return "it is not a full path that starts with a drive letter";
            string rest = text.Substring(3);
            if (rest.Length == 0) return "it is a whole drive";
            if (rest.IndexOfAny(new[] { '<', '>', ':', '"', '|', '?', '*' }) >= 0) return "the path has a character that is not allowed in a name";
            foreach (string part in rest.Split('\\'))
            {
                if (part.Length == 0) return "the path has an empty part or ends in a backslash";
                if (part == "." || part == "..") return "the path has a . or .. part";
                char last = part[part.Length - 1];
                if (last == '.' || last == ' ') return "a name in the path ends with a dot or a space";
                if (IsDeviceName(part)) return "a name in the path is a Windows device name";
            }
            string lower = AsciiLower(text);
            if (kind == "pictures")
            {
                bool picture = false;
                foreach (string ext in PictureTypes) if (lower.EndsWith(ext, StringComparison.Ordinal)) { picture = true; break; }
                if (!picture) return "it is not a picture file";
            }
            if (kind == "lora" && !lower.EndsWith(".safetensors", StringComparison.Ordinal)) return "it is not a .safetensors file";
            return null;
        }

        // The pair this app may send: the champion (one picture) to Image Preparer. Null when the request is one the contract
        // allows this app to make, else why not.
        public static string RequestProblem(string to, string kind, IList<string> paths)
        {
            if (to != ReceiverId) return "these two apps do not hand things over";
            if (kind != "pictures") return "that kind of thing is not handed over between these two apps";
            if (paths == null || paths.Count == 0) return "it names nothing";
            if (paths.Count != 1) return "only the champion is handed over: one picture";
            foreach (string p in paths)
            {
                string why = PathProblem(kind, p);
                if (why != null) return why;
            }
            return null;
        }

        // Null when the champion's file is one the contract takes (as the click would send it: spelled in full), else why not,
        // in plain words. Looks at the text only, so the window can ask it whenever it decides whether to show the button.
        public static string ChampionProblem(string champion)
        {
            if (string.IsNullOrEmpty(champion)) return "there is no champion";
            return RequestProblem(ReceiverId, "pictures", new[] { Normalize(champion) });
        }

        // A path as Windows spells it in full ("C:/a/b.jpg" becomes "C:\a\b.jpg"). What cannot be made one stays as it is, and the
        // rules then refuse it.
        public static string Normalize(string path)
        {
            try { return Path.GetFullPath(path); }
            catch (ArgumentException) { return path; }
            catch (NotSupportedException) { return path; }
            catch (PathTooLongException) { return path; }
            catch (System.Security.SecurityException) { return path; }
        }

        // ---------- sending ----------

        // A JSON string: quotes, backslashes and control characters escaped; the rest as it is (UTF-8 follows).
        static string Quote(string s)
        {
            var b = new StringBuilder(s.Length + 2);
            b.Append('"');
            foreach (char c in s)
            {
                if (c == '"') b.Append("\\\"");
                else if (c == '\\') b.Append("\\\\");
                else if (c < 0x20 || c == 0x2028 || c == 0x2029 || (c >= 0x7F && c <= 0x9F)) b.Append("\\u").Append(((int)c).ToString("x4"));
                else b.Append(c);
            }
            return b.Append('"').ToString();
        }

        // The request's text (the contract's file format). `background`: this app runs with RULZ_BACKGROUND (a coding agent
        // is testing it), so the app that gets the pictures starts minimized and does not come in front of the user's work.
        public static string RequestJson(string appId, string to, string kind, IList<string> paths, long at, bool background = false)
        {
            var b = new StringBuilder();
            b.Append("{\"version\":1,\"from\":").Append(Quote(appId));
            b.Append(",\"to\":").Append(Quote(to));
            b.Append(",\"kind\":").Append(Quote(kind));
            b.Append(",\"paths\":[");
            for (int i = 0; i < paths.Count; i++) b.Append(i > 0 ? "," : "").Append(Quote(paths[i]));
            b.Append("],\"at\":").Append(at.ToString(System.Globalization.CultureInfo.InvariantCulture));
            if (background) b.Append(",\"background\":true");
            return b.Append('}').ToString();
        }

        // Epoch milliseconds, now.
        public static long NowMs()
        {
            return (long)(DateTime.UtcNow - new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc)).TotalMilliseconds;
        }

        // 8 random hex digits.
        public static string RandomHex()
        {
            var bytes = new byte[4];
            using (var rng = RandomNumberGenerator.Create()) rng.GetBytes(bytes);
            var b = new StringBuilder(8);
            foreach (byte x in bytes) b.Append(x.ToString("x2"));
            return b.ToString();
        }

        // The arguments for explorer.exe: the shortcut's path, quoted (the real folder has spaces in it).
        public static string ExplorerArguments(string link)
        {
            return "\"" + link + "\"";
        }

        // %SystemRoot%\explorer.exe, or null when there is no such variable. `getEnv` is given in.
        public static string ExplorerPath(Func<string, string> getEnv)
        {
            string root = getEnv("SystemRoot");
            if (string.IsNullOrWhiteSpace(root)) root = getEnv("windir");
            return string.IsNullOrWhiteSpace(root) ? null : Path.Combine(root, "explorer.exe");
        }

        // Opens the launcher's shortcut through Explorer, never the launcher itself: a launcher started by this app would be its
        // child, and quitting the app could end the launcher and everything the launcher started. The real one: tests give
        // their own start to Send.
        public static void StartExplorer(string link)
        {
            string explorer = ExplorerPath(Environment.GetEnvironmentVariable);
            if (explorer == null || !File.Exists(explorer)) throw new IOException("explorer.exe not found");
            var info = new ProcessStartInfo(explorer, ExplorerArguments(link)) { UseShellExecute = false, CreateNoWindow = true };
            using (Process.Start(info)) { }
        }

        // Leaves a request for the launcher in <folder>\requests and then calls `start` with the shortcut's path (Explorer by
        // default in the window; tests give their own and never start anything). Returns the request file's name. When `start`
        // fails the request is removed again. Throws SendError with a sentence for the user.
        public static string Send(string folder, string to, string kind, IList<string> paths,
            Func<long> nowMs, Func<string> randomHex, Action<string> start)
        {
            string link = LinkPath(folder);
            if (link == null || !Available(folder))
                throw new SendError("The RulZ AI Tools Suite launcher is not set up on this PC, so there is nothing to send to. "
                    + "Open the launcher once, then try again.");
            long at = nowMs();
            string problem = RequestProblem(to, kind, paths);
            if (problem != null) throw new SendError("This cannot be sent: " + problem + ".");
            // UTF-8 without a byte order mark: Encoding.UTF8 would write one.
            byte[] body = new UTF8Encoding(false).GetBytes(RequestJson(AppId, to, kind, paths, at, BackgroundMode.IsOn()));
            if (body.Length > MaxBytes) throw new SendError("The request is too long to send.");
            string requests = Path.Combine(folder, "requests");
            if (!Directory.Exists(requests))
                throw new SendError("The launcher has not set up its folders yet. Open the launcher once, then try again.");
            string name = at.ToString("D13", System.Globalization.CultureInfo.InvariantCulture) + "-" + AppId + "-" + randomHex() + ".json";
            string target = Path.Combine(requests, name), tmp = target + ".tmp";
            bool made = false; // only a file made here is removed again, never one that was in the way
            try
            {
                using (var f = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    made = true;
                    f.Write(body, 0, body.Length);
                }
                File.Move(tmp, target);
            }
            catch (Exception ex)
            {
                if (!(ex is IOException || ex is UnauthorizedAccessException || ex is NotSupportedException)) throw;
                if (made) TryDelete(tmp);
                throw new SendError("Could not leave the request for the launcher. Try again.");
            }
            try { start(link); }
            catch (Exception) // whatever went wrong, the request must not stay behind
            {
                TryDelete(target);
                throw new SendError("Could not open the launcher. Open it yourself, then try again.");
            }
            return name;
        }

        static void TryDelete(string path)
        {
            try { File.Delete(path); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}
