using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using RulZ.ImageTournament;

// Tests of the sending half of Send to (src/SendTo.cs): the shared cases of the suite repository
// (tests/fixtures/send-to.json: the path rule for every kind, and the requests this app may make) and the sending itself in a
// temporary folder, with the start of Explorer given in. Run by build.ps1 -Test, which sets RULZ_SEND_DIR blank first.
// Nothing here starts Explorer, the launcher or an app, and nothing reads the real send folder.
static class SendToTests
{
    // Walks up from the folder of the .exe (and from the current folder) to the suite repository's shared cases.
    static string FindFixture()
    {
        foreach (string start in new[] { AppDomain.CurrentDomain.BaseDirectory, Directory.GetCurrentDirectory() })
        {
            string dir = Path.GetFullPath(start);
            for (int i = 0; i < 8 && dir != null; i++)
            {
                string candidate = Path.Combine(dir, "tests", "fixtures", "send-to.json");
                if (File.Exists(candidate)) return candidate;
                dir = Path.GetDirectoryName(dir);
            }
        }
        return null;
    }

    static object Get(IDictionary d, string key)
    {
        return d.Contains(key) ? d[key] : null;
    }

    static string Temp()
    {
        string dir = Path.Combine(Path.GetTempPath(), "tournament-sendto-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    public static void Run(Action<bool, string> check)
    {
        // The whole run must be isolated: build.ps1 sets RULZ_SEND_DIR blank, so the real folder resolver gives none.
        string real = Environment.GetEnvironmentVariable("RULZ_SEND_DIR");
        check(real != null && real.Trim().Length == 0,
            "RULZ_SEND_DIR is set and blank for this run (build.ps1 -Test does that); without it the tests could look at the real send folder");
        check(SendTo.DefaultFolder() == null, "the real folder resolver gives no folder while RULZ_SEND_DIR is blank");

        // ---- where ----
        Func<Dictionary<string, string>, Func<string, string>> env = d => (k => d.ContainsKey(k) ? d[k] : null);
        string appData = @"C:\Users\x\AppData\Roaming";
        check(SendTo.Folder(env(new Dictionary<string, string> { { "RULZ_SEND_DIR", @"D:\t\send" } }), appData) == @"D:\t\send", "RULZ_SEND_DIR names the folder");
        check(SendTo.Folder(env(new Dictionary<string, string> { { "RULZ_SEND_DIR", "" } }), appData) == null, "set and empty: none");
        check(SendTo.Folder(env(new Dictionary<string, string> { { "RULZ_SEND_DIR", " " } }), appData) == null, "set and blank: none");
        check(SendTo.Folder(env(new Dictionary<string, string>()), appData) == Path.Combine(appData, "RulZ AI Tools Suite", "send"), "unset: the folder in AppData");
        check(SendTo.Folder(env(new Dictionary<string, string>()), "") == null, "unset and no AppData: none");
        check(SendTo.LinkPath(@"D:\t\send") == @"D:\t\send\launcher.lnk" && SendTo.LinkPath(null) == null && SendTo.LinkPath(" ") == null, "the shortcut's path");
        check(!SendTo.Available(null) && !SendTo.Available("") && !SendTo.Available(@"Z:\no\such\folder\for\sure"), "no folder, no launcher: not available");

        // ---- the shared cases ----
        string fixturePath = FindFixture();
        check(fixturePath != null, "the shared cases tests/fixtures/send-to.json are found (a missing fixture fails, it is not skipped)");
        if (fixturePath != null)
        {
            var json = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
            var root = (IDictionary)json.DeserializeObject(File.ReadAllText(fixturePath, new UTF8Encoding(false)));
            var paths = ((IEnumerable)root["paths"]).Cast<IDictionary>().ToList();
            check(paths.Count > 40, "the fixture has the path cases (" + paths.Count + ")");
            foreach (var c in paths)
            {
                string kind = (string)c["kind"], path = (string)c["path"], why = (string)c["why"];
                bool ok = (bool)c["ok"];
                string problem = SendTo.PathProblem(kind, path);
                check((problem == null) == ok, "path rule, " + kind + ": " + why + " (expected " + (ok ? "ok" : "refused") + ", got " + (problem ?? "ok") + ")");
                if (kind == "pictures")
                    check((SendTo.RequestProblem(SendTo.ReceiverId, "pictures", new[] { path }) == null) == ok,
                        "the app's request check agrees with the path rule for pictures: " + why);
            }
            // The requests this app may make: the ones from image-tournament in the shared cases.
            var requests = ((IEnumerable)root["requests"]).Cast<IDictionary>().Where(c => c["data"] is IDictionary).ToList();
            int mine = 0;
            foreach (var c in requests)
            {
                var data = (IDictionary)c["data"];
                if ((string)Get(data, "from") != SendTo.AppId) continue;
                mine++;
                var list = ((IEnumerable)data["paths"]).Cast<string>().ToList();
                bool ok = SendTo.RequestProblem((string)data["to"], (string)data["kind"], list) == null;
                check(ok == (bool)c["ok"], "request from image-tournament: " + (string)c["why"]);
            }
            check(mine == 2, "the fixture has the two requests of this app (found " + mine + ")");
            // The other cases are for the receivers and the launcher, and for apps that send other things: this app
            // implements the path rule and its own request only (not the LoRA name rule, version and time checks, other pairs).
        }

        // ---- the path rule on a few more cases ----
        check(SendTo.PathProblem("pictures", @"F:\cats\a.TIF") == null && SendTo.PathProblem("pictures", @"F:\cats\a.tif") == null, "TIF in any case");
        check(SendTo.PathProblem("pictures", "F:\\cats\\a.t\u0131f") != null, "a dotless i is not an i (no culture games in the extension)");
        check(SendTo.PathProblem("pictures", "F:\\cats\\a.T\u0130F") != null, "a dotted capital I is not an i either");
        check(SendTo.PathProblem("pictures", "F:\\\u00e9\\a.jpg") == null, "a letter with an accent in a folder name is fine");
        check(SendTo.PathProblem("pictures", "\u00e9:\\a.jpg") != null && SendTo.PathProblem("pictures", "\u0430:\\a.jpg") != null, "the drive letter is ASCII only");
        check(SendTo.PathProblem("pictures", @"F:\x\com1.jpg") != null && SendTo.PathProblem("pictures", @"F:\x\com0.png") != null && SendTo.PathProblem("pictures", @"F:\x\COM9") != null, "COM0 to COM9");
        check(SendTo.PathProblem("pictures", @"F:\x\com10.jpg") == null && SendTo.PathProblem("pictures", @"F:\x\comx.jpg") == null && SendTo.PathProblem("pictures", @"F:\x\lpt.jpg") == null, "names that only start like a device name");
        check(SendTo.PathProblem("pictures", @"F:\x\com\1.jpg") == null, "com as a folder, 1.jpg inside");
        check(SendTo.PathProblem("pictures", @"F:\x\a.jpg.") != null, "a trailing dot");
        // a character outside the first plane counts once, as in the other languages; half of one is refused
        string emoji = "\U0001F600";
        string fits = @"F:\" + string.Concat(Enumerable.Repeat(emoji, 500)) + @"\" + string.Concat(Enumerable.Repeat("a", 516)) + ".jpg";
        check(SendTo.PathProblem("pictures", fits) == null, "a path of 1024 characters that is longer than 1024 UTF-16 units");
        check(SendTo.PathProblem("pictures", fits + "a") != null, "1025 characters");
        check(SendTo.PathProblem("pictures", "F:\\a\ud83d.jpg") != null && SendTo.PathProblem("pictures", "F:\\a\ude00.jpg") != null, "half of a character");
        check(SendTo.PathProblem("pictures", null) != null && SendTo.PathProblem("pictures", "") != null, "no path");
        check(SendTo.RequestProblem("image-preparer", "pictures", new[] { @"F:\a.jpg", @"F:\b.jpg" }) != null, "the app sends one picture, not two");
        check(SendTo.RequestProblem("image-preparer", "folder", new[] { @"F:\a" }) != null, "the app does not send a folder");
        check(SendTo.RequestProblem("rulz-trainer", "pictures", new[] { @"F:\a.jpg" }) != null, "the app sends to Image Preparer only");
        check(SendTo.RequestProblem("image-preparer", "pictures", new string[0]) != null, "nothing to send");
        check(SendTo.Normalize("C:/a/b.jpg") == @"C:\a\b.jpg", "a forward slash path is made a Windows path before it is checked");
        check(SendTo.Normalize("a\0b") == "a\0b", "a path that cannot be made one stays as it is");
        // the window shows the button only for a champion the contract takes (text only, as the click would send it)
        check(SendTo.ChampionProblem(@"F:\cats\a.jpg") == null && SendTo.ChampionProblem(@"F:\cats\a.WEBP") == null && SendTo.ChampionProblem("F:/cats/a.png") == null,
            "a champion the contract takes can be sent (a forward slash path too: the click spells it in full)");
        check(SendTo.ChampionProblem(@"F:\cats\a.jpe") != null && SendTo.ChampionProblem(@"F:\cats\a.jfif") != null && SendTo.ChampionProblem(@"F:\cats\a.dib") != null,
            ".jpe, .jfif and .dib are refused, so no button");
        check(SendTo.ChampionProblem(@"\\server\share\a.jpg") != null, "a network path is refused, so no button");
        check(SendTo.ChampionProblem(@"F:\" + new string('a', 1030) + ".jpg") != null, "a path that is too long is refused, so no button");
        check(SendTo.ChampionProblem(null) != null && SendTo.ChampionProblem("") != null, "no champion, nothing to send");

        // ---- explorer ----
        check(SendTo.ExplorerArguments(@"C:\Users\a b\AppData\Roaming\RulZ AI Tools Suite\send\launcher.lnk") == "\"C:\\Users\\a b\\AppData\\Roaming\\RulZ AI Tools Suite\\send\\launcher.lnk\"", "the shortcut's path is quoted");
        check(SendTo.ExplorerPath(env(new Dictionary<string, string> { { "SystemRoot", @"C:\Windows" } })) == @"C:\Windows\explorer.exe", "explorer.exe in SystemRoot");
        check(SendTo.ExplorerPath(env(new Dictionary<string, string> { { "windir", @"D:\Win" } })) == @"D:\Win\explorer.exe", "or windir");
        check(SendTo.ExplorerPath(env(new Dictionary<string, string>())) == null, "or none");
        check(Regex.IsMatch(SendTo.RandomHex(), "^[0-9a-f]{8}$") && SendTo.RandomHex() != SendTo.RandomHex(), "8 random hex digits");
        long now = SendTo.NowMs();
        check(now > 1700000000000L && now < 4102444800000L, "milliseconds since 1970");

        // ---- sending, in a folder of its own ----
        string tmp = Temp();
        string oldBackground = Environment.GetEnvironmentVariable("RULZ_BACKGROUND");
        Environment.SetEnvironmentVariable("RULZ_BACKGROUND", null);  // an agent's shell sets it; these check a normal send
        try
        {
            string folder = Path.Combine(tmp, "send");
            Func<long> clock = () => 1765780000123L;
            int digits = 0;
            Func<string> hex = () => (0xabcdef00 + digits++).ToString("x8");
            var started = new List<string>();
            Action<string> fakeStart = link => started.Add(link);
            string picture = @"F:\cats\a b & c.jpg";

            // no launcher folder at all: nothing is made
            SendError error = null;
            try { SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { picture }, clock, hex, fakeStart); }
            catch (SendError e) { error = e; }
            check(error != null && error.Message.Contains("launcher is not set up"), "no launcher: a plain message");
            check(!Directory.Exists(folder) && started.Count == 0, "no launcher: the shared folder is not made and nothing is started");

            // the shortcut is there but the launcher has not made the requests folder: not made here either
            Directory.CreateDirectory(folder);
            File.WriteAllBytes(Path.Combine(folder, "launcher.lnk"), new byte[0]);
            check(SendTo.Available(folder), "the shortcut makes it available");
            error = null;
            try { SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { picture }, clock, hex, fakeStart); }
            catch (SendError e) { error = e; }
            check(error != null && error.Message.Contains("not set up its folders"), "no requests folder: a plain message");
            check(!Directory.Exists(Path.Combine(folder, "requests")) && started.Count == 0, "the requests folder is made by the launcher only");

            string requests = Path.Combine(folder, "requests");
            Directory.CreateDirectory(requests);
            string name = SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { picture }, clock, hex, fakeStart);
            check(name == "1765780000123-image-tournament-abcdef00.json", "the request's name (" + name + ")");
            check(Directory.GetFiles(requests).Select(Path.GetFileName).SequenceEqual(new[] { name }), "only the finished file is left (no .tmp)");
            byte[] bytes = File.ReadAllBytes(Path.Combine(requests, name));
            check(bytes.Length > 3 && bytes[0] == (byte)'{', "no byte order mark");
            check(started.Count == 1 && started[0] == Path.Combine(folder, "launcher.lnk"), "the shortcut was asked for, once");
            var body = (IDictionary)new JavaScriptSerializer().DeserializeObject(new UTF8Encoding(false, true).GetString(bytes));
            check(body.Count == 6 && (int)body["version"] == 1 && (string)body["from"] == "image-tournament" && (string)body["to"] == "image-preparer"
                && (string)body["kind"] == "pictures" && Convert.ToInt64(body["at"]) == 1765780000123L, "the request says what the contract says");
            var sent = ((IEnumerable)body["paths"]).Cast<string>().ToList();
            check(sent.Count == 1 && sent[0] == picture, "the path as it was");
            check(Regex.IsMatch(name, @"^\d{13}-[a-z0-9][a-z0-9-]{0,63}-[0-9a-f]{8}\.json$"), "the name has the contract's shape");

            // odd but legal characters, and text outside ASCII, survive the file
            string odd = "c:\\a b\\100% & (x) ^!\\\u00e9\u65e5\u672c \U0001F600.png";
            string second = SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { odd }, clock, hex, fakeStart);
            var body2 = (IDictionary)new JavaScriptSerializer().DeserializeObject(new UTF8Encoding(false, true).GetString(File.ReadAllBytes(Path.Combine(requests, second))));
            check(((IEnumerable)body2["paths"]).Cast<string>().Single() == odd, "odd characters and non-ASCII text come back as they went");
            check(second != name, "a second request has a name of its own");

            // sent while a coding agent tests this app (RULZ_BACKGROUND): the request says so, so the Preparer stays behind
            Environment.SetEnvironmentVariable("RULZ_BACKGROUND", "1");
            string third;
            try { third = SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { picture }, clock, hex, fakeStart); }
            finally { Environment.SetEnvironmentVariable("RULZ_BACKGROUND", null); }
            var body3 = (IDictionary)new JavaScriptSerializer().DeserializeObject(new UTF8Encoding(false, true).GetString(File.ReadAllBytes(Path.Combine(requests, third))));
            check(body3.Count == 7 && body3["background"] is bool && (bool)body3["background"], "a background send says background: true");
            check(!body2.Contains("background"), "a normal send does not");

            // a path that breaks the rules: no file, no start
            int before = Directory.GetFiles(requests).Length, startedBefore = started.Count;
            foreach (string bad in new[] { @"\\server\share\a.jpg", "F:/a.jpg", @"F:\a.txt", @"F:\..\a.jpg", @"F:\a.jpg:s", "a.jpg", "" })
            {
                error = null;
                try { SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { bad }, clock, hex, fakeStart); }
                catch (SendError e) { error = e; }
                check(error != null && error.Message.StartsWith("This cannot be sent: ", StringComparison.Ordinal), "refused: '" + bad + "'");
            }
            check(Directory.GetFiles(requests).Length == before && started.Count == startedBefore, "a refused path leaves no file and starts nothing");

            // the start fails: the request does not stay behind
            error = null;
            try { SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { picture }, clock, hex, link => { throw new InvalidOperationException("no explorer"); }); }
            catch (SendError e) { error = e; }
            check(error != null && error.Message.StartsWith("Could not open the launcher", StringComparison.Ordinal), "a failing start: a plain message");
            check(Directory.GetFiles(requests).Length == before, "a failing start removes the request again");

            // the request cannot be written: no half file, a plain message
            string blocked = Path.Combine(requests, "1765780000123-image-tournament-abcdef10.json.tmp");
            File.WriteAllText(blocked, "in the way");
            error = null;
            try { SendTo.Send(folder, SendTo.ReceiverId, "pictures", new[] { picture }, clock, () => "abcdef10", fakeStart); }
            catch (SendError e) { error = e; }
            check(error != null && error.Message.StartsWith("Could not leave the request", StringComparison.Ordinal), "a file in the way: a plain message");
            check(File.Exists(blocked) && File.ReadAllText(blocked) == "in the way", "a file that was in the way is left as it was");
            check(!File.Exists(Path.Combine(requests, "1765780000123-image-tournament-abcdef10.json")), "and no request was made");
        }
        finally
        {
            Environment.SetEnvironmentVariable("RULZ_BACKGROUND", oldBackground);
            try { Directory.Delete(tmp, true); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}
