// Window tests for 1.12.0: Arrange > Text from generation settings. Run from WindowTests.Run.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using RulZImageGrid;

static partial class WindowTests
{
    const string SettingsItem = "Text from generation settings…";
    const string NoneFound = "None of these images has settings that can be read.", Meanwhile = "The grid changed meanwhile. Try again.";

    static void SettingsTextTests(string dir)
    {
        string folder = Path.Combine(dir, "settings text");
        // Two seeds down, two CFGs across; the steps and the model are the same, and there is no scheduler.
        var files = new[] { "1 7", "1 8", "2 7", "2 8" }.Select((v, i) => Made(folder, $"made{i + 1}", v.Split(' ')[0], v.Split(' ')[1])).ToList();
        string plain = Solid(folder, "plain.png", Colors.Gray);
        SettingsTextMenu(plain, files);
        SettingsTextStates(plain, files);
        SettingsTextLabels(files);
        SettingsTextApplied(plain, files);
        SettingsTextAlready(files);
        SettingsTextRunning(files);
        SettingsTextStopped(files);
        SettingsTextTooLate(files);
        SettingsTextRefused(files);
        SettingsTextStudio(folder);
    }

    /// <summary>A small PNG that ComfyUI could have written: 25 steps, euler, no scheduler, sd_test.</summary>
    static string Made(string folder, string name, string seed, string cfg)
    {
        string path = Solid(folder, name + ".png", Color.FromRgb((byte)(30 * seed.Length), (byte)(name.Length * 9), 120));
        string graph = GenerationTests.Graph("1 CheckpointLoaderSimple ckpt_name=sd_test.safetensors", "2 EmptyLatentImage width=64",
            $"3 KSampler seed={seed} steps=25 cfg={cfg} sampler_name=euler scheduler=@2 model=@1 latent_image=@2", "4 VAEDecode samples=@3", "5 SaveImage images=@4");
        var png = File.ReadAllBytes(path);
        const int end = 12; // the IEND chunk
        File.WriteAllBytes(path, png.Take(png.Length - end).Concat(GenerationTests.TextChunk("prompt", graph)).Concat(png.Skip(png.Length - end)).ToArray());
        return path;
    }

    /// <summary>Picks the menu item, waits until it is done, and answers the window that opens by <paramref name="answer"/>. Returns how many opened.</summary>
    static int SettingsText(MainWindow w, Action<SettingsTextWindow> answer)
    {
        int opened = 0;
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(50) };
        timer.Tick += (s, e) =>
        {
            foreach (var d in Application.Current.Windows.OfType<SettingsTextWindow>().Where(x => x.IsLoaded).ToList())
            {
                opened++;
                try { answer(d); }
                finally { if (d.IsVisible) d.Close(); }
            }
        };
        timer.Start();
        try
        {
            Click(w.ArrangeMenu(), SettingsItem);
            Check(PumpUntil(() => !Reading(w), 20000), "the reading ended");
        }
        finally { timer.Stop(); }
        return opened;
    }

    static bool Reading(MainWindow w) => Get<int>(w, "readingSettings") >= 0;
    static void Accept(SettingsTextWindow d)
    {
        Check(d.okButton.IsEnabled, "OK is on");
        d.okButton.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
    }

    static CheckBox Box(SettingsTextWindow d, Setting s) => d.checks[(int)s];
    static string Ticked(SettingsTextWindow d) => string.Join(",", GenerationSettings.All.Where(s => Box(d, s).IsChecked == true));
    static void Tick(SettingsTextWindow d, params Setting[] ticked)
    {
        foreach (var s in GenerationSettings.All) Box(d, s).IsChecked = ticked.Contains(s);
    }

    static string Texts(MainWindow w) => string.Join("|", Cells(w).Select(c => c.IsEmpty ? "-" : c.Text ?? "(name)"));

    static void SettingsTextMenu(string plain, List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            MenuItem Item() => w.ArrangeMenu().Items.OfType<MenuItem>().Single(i => (string)i.Header == SettingsItem);
            Check(!Item().IsEnabled && Item().ToolTip != null, "an empty grid has nothing to read");
            Insert(w, Read(new[] { plain }));
            Check(Item().IsEnabled, "one image is enough");
            string before = Shown(w), undo = UndoName(w);
            Check(SettingsText(w, d => { }) == 0 && Status(w) == NoneFound && Shown(w) == before && UndoName(w) == undo, "no settings, no window: " + Status(w));
            Check(((string)Get<Button>(w.CurrentLayout, "arrangeButton").ToolTip).Contains("generation settings"), "the button's tooltip says it");
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void SettingsTextStates(string plain, List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow();
            w.SwitchLook(newLook);
            Insert(w, Read(new[] { plain }.Concat(files)));
            Call(w, "Select", 0);
            string before = Shown(w), undo = UndoName(w);
            int opened = SettingsText(w, d =>
            {
                Check(d.checks.Select(c => (string)c.Content).SequenceEqual(new[] { "Seed (4 of 5 images)", "Steps (4 of 5 images)", "CFG (4 of 5 images)", "Sampler (4 of 5 images)",
                    "Scheduler (0 of 5 images)", "Model (4 of 5 images)", "LoRA (4 of 5 images)" }), "how many have it: " + string.Join(", ", d.checks.Select(c => c.Content)));
                Check(d.checks.Select(c => c.IsEnabled).SequenceEqual(new[] { true, true, true, true, false, true, true }), "one that no image has is off");
                Check(Ticked(d) == "Seed,Cfg", "what differs is ticked: " + Ticked(d));
                Check(d.example.Text == "seed 1 · CFG 7", "the example is the first image with settings: " + d.example.Text);
                Check(d.note.IsVisible && d.note.Text == "1 image has no settings that can be read; its text stays as it is.", d.note.Text);
                Check(!d.labelsCheck.IsEnabled && d.labelsCheck.IsChecked == false && d.labelsText.Text.StartsWith("Not possible"), "no labels with an image that isn't known");
                Tick(d, GenerationSettings.All.Where(s => s != Setting.Scheduler).ToArray());
                Check(d.example.Text == "seed 1 · 25 steps · CFG 7 · euler · sd_test · no LoRA", "the example follows: " + d.example.Text);
                Tick(d);
                Check(!d.okButton.IsEnabled && d.example.Text == "Tick at least one setting.", "nothing ticked");
                Tick(d, Setting.Seed);
                Check(d.okButton.IsEnabled && d.example.Text == "seed 1", "one is enough");
                // Closed without OK.
            });
            Check(opened == 1 && Shown(w) == before && UndoName(w) == undo, "closing it changes nothing");

            Call(w, "Select", 3);
            SettingsText(w, d => Check(d.example.Text == "seed 2 · CFG 7", "the example is the selected image: " + d.example.Text));
            w.ClearAllNow();
            Insert(w, Read(files.Take(1)));
            SettingsText(w, d => Check((string)d.checks[0].Content == "Seed" && !d.note.IsVisible && Ticked(d) == "Seed,Steps,Cfg,Sampler,Model,Lora", "when all have it there is no count, and with nothing that differs all are ticked: " + Ticked(d)));
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void SettingsTextLabels(List<string> files)
    {
        foreach (bool newLook in new[] { false, true })
        {
            var w = ShowWindow(new Settings());
            w.SwitchLook(newLook);
            Insert(w, Read(files));
            w.columnsBox.Value = 2;
            Pump(50);
            Check(Now(w).Columns == 2, "two columns");
            Call(w, "SetText", Cells(w)[0].Id, "my words");
            string slots = Slots(w), names = Texts(w);
            var ids = Cells(w).Select(c => c.Id).ToList();
            string said = null; // before undo and redo, which say something else
            Check(!Now(w).KeepPlaces, "Keep rows and columns is off");
            Step(w, "the settings as labels", () => { SettingsText(w, d =>
            {
                Check(d.labelsCheck.IsEnabled && d.labelsCheck.IsChecked == false && d.labelsText.Text == "Columns: CFG\nRows: Seed", "it says what it would do: " + d.labelsText.Text);
                Check(d.example.Text == "seed 1 · CFG 7", "and does nothing yet");
                d.labelsCheck.IsChecked = true;
                Check(d.example.Text.StartsWith("The labels show it all") && d.okButton.IsEnabled, "nothing is left for the texts: " + d.example.Text);
                Tick(d, Setting.Steps);
                Check(!d.labelsCheck.IsEnabled && d.example.Text == "25 steps", "the same everywhere is no label: " + d.example.Text);
                Tick(d, Setting.Seed, Setting.Cfg);
                Accept(d);
            }); said = Status(w); }, slots);
            Check(string.Join("|", Now(w).ColLabels) == "CFG 7|CFG 8" && string.Join("|", Now(w).RowLabels) == "Seed 1|Seed 2" && Now(w).ShowColLabels && Now(w).ShowRowLabels, "the labels are there, and on");
            Check(Texts(w) == names && said == "Put the settings in the column and row labels. 4 images kept their text.", $"the texts stayed: {Texts(w)}: {said}");
            Check(Now(w).KeepPlaces && w.keepCheck.IsChecked == true, "Keep rows and columns is on, so the images stay under their labels");
            w.Undo();
            Check(!Now(w).KeepPlaces, "which is part of the step");
            w.Redo();
            SettingsText(w, d =>
            {
                d.labelsCheck.IsChecked = true;
                Tick(d, Setting.Cfg, Setting.Steps);
                Accept(d);
            });
            Check(Texts(w) == "25 steps|25 steps|25 steps|25 steps" && string.Join("|", Now(w).RowLabels) == "Seed 1|Seed 2", "a label's value isn't in the texts, and the other labels stay: " + Texts(w));
            Check(Status(w) == "Put the settings under 4 images and in the column labels.", Status(w));
            Check(Cells(w).Select(c => c.Id).SequenceEqual(ids), "the cells are the same");
            Call(w, "Select", 0);
            w.RemoveSelected();
            Check(Cells(w)[0].IsEmpty && Cells(w).Skip(1).Select(c => c.Id).SequenceEqual(ids.Skip(1)), "removing one leaves the others under their labels");
            w.SwitchLook(false);
            w.Close();
        }
    }

    static void SettingsTextApplied(string plain, List<string> files)
    {
        var w = WithImages(new[] { files[0], plain, files[2] });
        PumpUntil(() => PreviewsLoaded(w), 10000);
        w.captionsCheck.IsChecked = w.colLabelsCheck.IsChecked = w.rowLabelsCheck.IsChecked = false;
        Check(!Now(w).ShowCaptions && !Now(w).ShowColLabels && !Now(w).ShowRowLabels, "the texts and labels are off");
        Call(w, "SetText", Cells(w)[1].Id, "my words");
        Call(w, "Select", 2);
        var ids = Cells(w).Select(c => c.Id).ToList();
        var preview = Get<Dictionary<int, BitmapSource>>(w, "thumbs")[ids[0]];
        var document = Get<object>(w, "document");
        var bytes = files.Select(File.ReadAllBytes).ToList();
        string slots = Slots(w);
        Step(w, "text from settings", () => SettingsText(w, Accept), slots);
        Check(UndoName(w) == "text from settings", "one step of its own: " + UndoName(w));
        Check(Texts(w) == "seed 1|my words|seed 2", "an image without settings keeps its text: " + Texts(w));
        Check(Now(w).ShowCaptions && w.captionsCheck.IsChecked == true, "the texts are switched on");
        Check(!Now(w).ShowColLabels && !Now(w).ShowRowLabels && !Now(w).KeepPlaces, "the labels aren't, nor is Keep rows and columns");
        Check(Cells(w).Select(c => c.Id).SequenceEqual(ids) && Get<Dictionary<int, BitmapSource>>(w, "thumbs")[ids[0]] == preview, "the cells stay, with their previews");
        Check(Get<int>(w, "selected") == 2 && Get<object>(w, "document") == document, "and the selection and the grid");
        Check(files.Select(File.ReadAllBytes).Zip(bytes, (a, b) => a.SequenceEqual(b)).All(same => same), "the images aren't touched");
        w.Undo();
        Check(Texts(w) == "(name)|my words|(name)" && !Now(w).ShowCaptions, "one undo takes all of it back: " + Texts(w));
        w.Close();
    }

    static void SettingsTextAlready(List<string> files)
    {
        var w = WithImages(files.Take(2));
        SettingsText(w, Accept);
        Check(Status(w) == "Put the settings under 2 images.", Status(w));
        string before = Shown(w), undo = UndoName(w);
        int steps = Steps(w).Count();
        Check(SettingsText(w, Accept) == 1 && Shown(w) == before && UndoName(w) == undo && Steps(w).Count() == steps && Status(w).Contains("already"), "what is there already is no step: " + Status(w));
        w.Close();
    }

    /// <summary>Holds the reading of the settings until <paramref name="act"/> lets go, or ends.</summary>
    static void HoldSettings(Action<ManualResetEvent> act)
    {
        var open = Disk.OpenShared;
        using (var go = new ManualResetEvent(false))
        {
            Disk.OpenShared = p => { go.WaitOne(20000); return open(p); };
            try { act(go); }
            finally
            {
                go.Set();
                Pump(50); // the workers are done with it
                Disk.OpenShared = open;
            }
        }
    }

    static void SettingsTextRunning(List<string> files)
    {
        var w = WithImages(files);
        HoldSettings(go =>
        {
            int opened = 0;
            opened = SettingsTextWhile(w, () =>
            {
                Check(Status(w) == "Reading the settings…" && Get<int>(w, "loading") == 1 && w.IsEnabled, "it says it is reading: " + Status(w));
                Click(w.ArrangeMenu(), SettingsItem);
                Check(Get<int>(w, "loading") == 1, "a second click starts no other");
                Call(w, "Select", 1); // the window can be used
                go.Set();
            }, d => { });
            Check(opened == 1, $"one window opened, not {opened}");
        });
        // Something else was done with the images before they were read.
        HoldSettings(go =>
        {
            string changed = null;
            int opened = SettingsTextWhile(w, () =>
            {
                w.RemoveSelected();
                changed = Shown(w);
                go.Set();
            }, d => { });
            Check(opened == 0 && Status(w) == Meanwhile && Shown(w) == changed, "a grid that changed while it was read opens no window: " + Status(w));
        });
        w.Close();
    }

    /// <summary>As <see cref="SettingsText"/>, with something done as soon as the reading has started.</summary>
    static int SettingsTextWhile(MainWindow w, Action act, Action<SettingsTextWindow> answer)
    {
        bool done = false;
        w.Dispatcher.BeginInvoke(DispatcherPriority.Background, new Action(() =>
        {
            done = true;
            act();
        }));
        int opened = SettingsText(w, answer);
        Check(done, "it was done while the settings were read");
        return opened;
    }

    static void SettingsTextStopped(List<string> files)
    {
        var w = WithImages(files);
        HoldSettings(go =>
        {
            Click(w.ArrangeMenu(), SettingsItem);
            w.ClearAllNow();
            string cleared = Status(w);
            // The next grid doesn't have to wait for the reading that was stopped.
            Insert(w, Read(files.Take(2)));
            int opened = SettingsTextWhile(w, () => go.Set(), d => Check((string)d.checks[0].Content == "Seed" && d.example.Text == "CFG 7", "it is about the new grid: " + d.example.Text));
            Check(opened == 1 && cleared == "Cleared.", $"Clear all stops it ({opened}, {cleared})");
            Check(PumpUntil(() => Get<int>(w, "loading") == 0, 20000), "both have ended");
        });
        HoldSettings(go =>
        {
            Click(w.ArrangeMenu(), SettingsItem);
            w.Close();
            go.Set();
            Check(PumpUntil(() => !Reading(w), 20000) && !Application.Current.Windows.OfType<SettingsTextWindow>().Any(), "closing the app stops it too");
        });
    }

    static void SettingsTextTooLate(List<string> files)
    {
        foreach (bool columns in new[] { false, true })
        {
            var w = WithImages(files);
            string changed = null;
            SettingsText(w, d =>
            {
                if (columns) Now(w).Columns = Now(w).Columns + 1; // the labels were for the old rows
                else Insert(w, Read(files.Take(1))); // as a load that ends while the window is open
                changed = Shown(w);
                Accept(d);
            });
            Check(changed != null && Shown(w) == changed && Status(w) == Meanwhile && UndoName(w) != "text from settings", "a grid that changed under the window is left alone: " + Status(w));
            w.Close();
        }
    }

    static void SettingsTextRefused(List<string> files)
    {
        const string Share = @"\\nowhere.invalid\pictures\x.png";
        var w = WithImages(files.Take(2));
        Cells(w).Add(Cell.New(new ImageRecord(Share, "x", 40, 30, 1, refused: true)));
        var looked = new List<string>();
        var exists = Disk.Exists;
        var open = Disk.OpenShared;
        Disk.Exists = p => { lock (looked) looked.Add(p); return !p.StartsWith(@"\\") && exists(p); };
        Disk.OpenShared = p => { lock (looked) looked.Add(p); return p.StartsWith(@"\\") ? throw new IOException("looked at") : open(p); };
        try
        {
            Check(SettingsText(w, d => Check(d.note.Text.StartsWith("1 image has no settings"), "it counts as one without settings: " + d.note.Text)) == 1, "the others are read");
            Check(looked.Contains(files[0]) && looked.Contains(Path.ChangeExtension(files[0], ".json")), "the files that are looked at are seen here");
            Check(!looked.Any(p => p.StartsWith(@"\\")), "nothing on a share that was refused is: " + string.Join(", ", looked));
        }
        finally
        {
            Disk.Exists = exists;
            Disk.OpenShared = open;
        }
        w.Close();
    }

    static void SettingsTextStudio(string folder)
    {
        string studio = Solid(folder, GenerationTests.StudioName, Colors.Red);
        File.WriteAllText(Path.ChangeExtension(studio, ".json"), GenerationTests.StudioJson());
        var w = WithImages(new[] { studio });
        SettingsText(w, Accept);
        Check(Texts(w) == "seed 42 · 8 steps · CFG 1.5 · euler · simple · k · a 0.8", "RulZ Studio's file: " + Texts(w));
        w.Close();
    }
}
