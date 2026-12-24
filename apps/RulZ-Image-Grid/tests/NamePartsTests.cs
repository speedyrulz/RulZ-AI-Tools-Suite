// Tests for 1.11.0 that need no window: reading the parts of file names and lining images up by them. Run from
// ImageGridTests.Main.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using RulZImageGrid;

static class NamePartsTests
{
    static Action<bool, string> Check;

    public static void Run(Action<bool, string> check)
    {
        Check = check;
        TrainerForms();
        NearMisses();
        MixedRun();
        Collisions();
        Misfits();
        General();
        TextPart();
        Folders();
        TooBig();
    }

    static string Folder(string name) => Path.Combine(Path.GetTempPath(), name);

    static NameParts Read(params string[] names) =>
        NameParts.Read(names, names.Select(n => Path.Combine(Folder("run"), n + ".png")).ToList());

    static string Parts(NameParts p) => string.Join(" ", p.Parts.Select(x => $"{x.Name}={string.Join("|", x.Values)}"));

    static int Index(NameParts p, string name) => Enumerable.Range(0, p.Parts.Count).First(i => p.Parts[i].Name == name);

    /// <summary>Arranged with the named part across and, unless named, every other part down.</summary>
    static NameArrangement Arrange(NameParts p, string across, params string[] down)
    {
        int a = across == null ? -1 : Index(p, across);
        var rows = down.Length == 0 ? Enumerable.Range(0, p.Parts.Count).Where(i => i != a).ToList()
            : down.Where(d => d != "-").Select(d => Index(p, d)).ToList();
        return p.Arrange(a, rows);
    }

    /// <summary>The slots as text: the names, - for an empty one, / between rows.</summary>
    static string Slots(NameArrangement a, params string[] names) => a.Slots == null ? "too big" : string.Join(" / ",
        Enumerable.Range(0, a.Rows).Select(r => string.Join(" ", a.Slots.Skip(r * a.Columns).Take(a.Columns).Select(i => i < 0 ? "-" : names[i]))));

    static string Labels(List<string> l) => string.Join(" | ", l);

    static void TrainerForms()
    {
        var p = Read("step000500_1", "step001000_1", "step000500_2");
        Check(Parts(p) == "Step=500|1000 Number=1|2", "plain samples: " + Parts(p));

        p = Read("ann_step000500_1", "bo_b_step000500_1", "step000500_1");
        Check(Parts(p) == "Racer=|ann|bo_b", "a racer's samples, with no racer as a value of its own: " + Parts(p));

        p = Read("step000500_face_0", "step000500_body_0", "step000500_check-red hat_0", "x_step000500_face_0");
        Check(Parts(p) == "Racer=|x Kind=body|check-red hat|face", "probes: " + Parts(p));

        p = Read("step000500_Ann2_face_0", "r_step000500_bob_face_0", "step000500_face_0");
        Check(Parts(p) == "Racer=|r Person=|Ann2|bob", "probes of people: " + Parts(p));

        // RulzTrainer's own checks have names such as full_walking.
        p = Read("step000500_check-full_walking_0", "r_step000500_ann_check-full_walking_0", "step000500_check-my_face_0", "step000500_face_0", "lr_check-1_step000500_check-a_step000100_0");
        Check(Parts(p) == "Racer=|lr_check-1|r Person=|ann Kind=check-a_step000100|check-full_walking|check-my_face|face", "checks with underscores in their names: " + Parts(p));

        p = Read("edit_my-dog_step000500_3", "r_edit_cat_step001000_3", "step000500_3");
        Check(Parts(p) == "Racer=|r Kind=edit|sample Edit name=|cat|my-dog Step=500|1000", "edit samples: " + Parts(p));

        // The last step in the name is the one that counts, so a racer may look like anything.
        p = Read("a_step000100_b_step000200_face_1", "a_step000100_b_step000300_face_1", "step000100_step000400_face_1");
        Check(Parts(p) == "Racer=a_step000100_b|step000100 Step=200|300|400", "a racer that looks like part of the format: " + Parts(p));

        var a = Arrange(Read("step000000_007", "step000000_7", "step000000_10"), "Number");
        Check(a.Columns == 2 && a.Same == 1 && Labels(a.ColLabels) == "Number 7 | Number 10", "numbers go by value: " + Labels(a.ColLabels));
    }

    static void NearMisses()
    {
        var names = new[] { "step00500_1", "step0000500_1", "step000500_a", "step000500_face", "step000500_an-n_face_1",
            "step000500_check-_1", "step000500_hair_1", "Xstep000500_1", "step000500_1x", "_step000500_1", "step000500_1 copy", "step000500" };
        foreach (var name in names)
        {
            // Two good names beside it: they are at least half, so the trainer's parts are used and this one doesn't fit.
            var p = Read("step000100_1", "step000200_1", name);
            var a = p.Arrange(0, new int[0]);
            Check(a.Misfits == 1 && p.Parts.Count == 1 && p.Parts[0].Values.SequenceEqual(new[] { "100", "200" }), $"{name} is not a trainer's name: {Parts(p)}");
        }
        Check(Read("step000100_1", "step000200_1", "a", "b").Parts[0].Name == "Step", "half trainer names are enough");
        var few = Read("step000100_1", "a 1", "b 2");
        Check(!few.Parts.Any(x => x.Name == "Step"), "fewer than half are read as any names: " + Parts(few));
    }

    static void MixedRun()
    {
        string[] n =
        {
            "step000500_ann_face_0", "step000500_ann_body_0", "step000500_ann_check-hat_0", "step001000_ann_face_0", "step001000_ann_body_0",
            "step000500_bob_face_0", "step001000_bob_face_0", "step001000_bob_body_0", "step000500_bob_body_0",
            "step000500_0", "step001000_0", "step000500_1", "edit_dog_step001000_2", "edit_dog_step000500_2",
        };
        var p = Read(n);
        Check(Parts(p) == "Person=|ann|bob Kind=body|check-hat|edit|face|sample Edit name=|dog Step=500|1000 Number=0|1|2", "a whole run: " + Parts(p));
        Check(p.Parts[p.StartAcross].Name == "Step", "steps start across");
        var a = Arrange(p, "Step");
        Check(a.CanApply && a.Same == 0 && a.Misfits == 0 && a.Empty == 2 && a.Columns == 2 && a.Rows == 8, $"nothing shares a slot ({a.Rows} rows, {a.Empty} empty)");
        string expected = string.Join(" / ",
            "edit_dog_step000500_2 edit_dog_step001000_2", "step000500_0 step001000_0", "step000500_1 -",
            "step000500_ann_body_0 step001000_ann_body_0", "step000500_ann_check-hat_0 -", "step000500_ann_face_0 step001000_ann_face_0",
            "step000500_bob_body_0 step001000_bob_body_0", "step000500_bob_face_0 step001000_bob_face_0");
        Check(Slots(a, n) == expected, "every image is in its slot: " + Slots(a, n));
        Check(Labels(a.ColLabels) == "Step 500 | Step 1000", "column labels: " + Labels(a.ColLabels));
        Check(Labels(a.RowLabels) == "edit, dog, Number 2 | sample, Number 0 | sample, Number 1 | ann, body, Number 0 | ann, check-hat, Number 0 | ann, face, Number 0 | bob, body, Number 0 | bob, face, Number 0",
            "row labels: " + Labels(a.RowLabels));

        // The same from another order of the images.
        var shuffled = n.Reverse().ToArray();
        Check(Slots(Arrange(Read(shuffled), "Step"), shuffled) == expected, "where the images are now doesn't matter");

        p = Read("x_step000100_face_1", "step000100_x_face_1");
        a = p.Arrange(-1, new[] { 0, 1 });
        Check(Labels(a.RowLabels) == "Person x | Racer x", "two rows never read the same: " + Labels(a.RowLabels));
    }

    static void Collisions()
    {
        string[] n = { "step000100_ann_face_1", "step000100_bob_face_1", "step000100_ann_body_1", "step000200_ann_face_1" };
        var p = Read(n);
        var a = Arrange(p, "Step", "-");
        Check(a.Tick?.Name == "Person" && !a.CanApply, "the part that tells them apart is named: " + a.Tick?.Name);
        a = Arrange(p, "Step", "Person");
        Check(a.Tick?.Name == "Kind" && !a.CanApply, "then the next: " + a.Tick?.Name);
        a = Arrange(p, "Step", "Person", "Kind");
        Check(a.Tick == null && a.CanApply && a.Same == 0, "with both ticked each has a slot");

        // A part that isn't needed to tell them apart may stay unticked.
        p = Read("step000100_face_1", "step000200_body_1");
        a = p.Arrange(Index(p, "Step"), new int[0]);
        Check(a.CanApply && Slots(a, "f", "b") == "f b" && a.RowLabels.Count == 0, "one row without labels: " + Slots(a, "f", "b"));

        // The same parts twice: nothing to tick, so the second goes at the end.
        n = new[] { "step000100_1", "step000200_1", "step000100_1", "step000100_01" };
        p = Read(n);
        a = Arrange(p, "Step", "-");
        Check(a.CanApply && a.Same == 2 && a.Rows == 2 && a.Empty == 0, $"duplicates go in rows at the end ({a.Same}, {a.Rows})");
        Check(a.Slots.OrderBy(i => i).SequenceEqual(new[] { 0, 1, 2, 3 }) && a.RowLabels.Count == 0, "none is dropped");

        p = Read("step000100_1", "step000200_1");
        a = p.Arrange(-1, new[] { 0 });
        Check(a.Columns == 1 && a.Rows == 2 && a.ColLabels.Count == 0 && Labels(a.RowLabels) == "Step 100 | Step 200", "one column: " + Labels(a.RowLabels));
    }

    static void Misfits()
    {
        string[] n = { "step000100_1", "zebra10", "step000200_1", "zebra2", "step000300_1", "step000400_1" };
        var p = Read(n);
        var a = Arrange(p, "Step");
        Check(a.Misfits == 2 && a.Rows == 2 && a.Empty == 2 && a.CanApply, $"other names go at the end ({a.Misfits}, {a.Rows}, {a.Empty})");
        Check(Slots(a, n) == "step000100_1 step000200_1 step000300_1 step000400_1 / zebra2 zebra10 - -", "in natural order: " + Slots(a, n));
        Check(a.RowLabels.Count == 0, "without labels");
    }

    static void General()
    {
        var p = Read("img_cfg7_seed_123", "img_cfg7.5_seed_123", "img_cfg10_seed_456");
        Check(Parts(p) == "cfg=7|7.5|10 seed=123|456", "numbers are named by the word before them, and decimals are one: " + Parts(p));
        var a = Arrange(p, "cfg");
        Check(Labels(a.ColLabels) == "Cfg 7 | Cfg 7.5 | Cfg 10" && Labels(a.RowLabels) == "Seed 123 | Seed 456" && a.Empty == 3, "their labels: " + Labels(a.ColLabels) + " / " + Labels(a.RowLabels));
        Check(p.Parts[p.StartAcross].Name == "seed", "without steps the last part starts across");

        p = Read("run_step500_2", "run_step1000_2", "run_step500_3");
        Check(Parts(p) == "step=500|1000 Number=2|3" && p.Parts[p.StartAcross].Name == "step", "steps go across in any names: " + Parts(p));
        Check(Labels(Arrange(p, "step").ColLabels) == "Step 500 | Step 1000", "with their label");

        p = Read("v007_1.50", "v7_1.5", "v8_2");
        Check(Parts(p) == "Number 1=7|8 Number 2=1.5|2", "007 is 7 and 1.50 is 1.5: " + Parts(p));
        Check(p.Parts[0].Label(0) == "Number 1: 7" && p.Parts[1].Label(1) == "Number 2: 2", "a label with two numbers keeps them apart: " + p.Parts[0].Label(0));

        p = Read("a 1.2.3", "a 1.2.4");
        Check(Parts(p) == "Number=3|4", "two dots make three numbers, and only those that change are offered: " + Parts(p));

        p = Read("seed1_seed1", "seed2_seed3");
        Check(Parts(p) == "seed=1|2 seed 2=1|3", "names stay unique: " + Parts(p));

        p = Read("img_number1_5", "img_number2_6", "img_number1_6");
        Check(Parts(p) == "number=1|2 Number 2=5|6", "also beside a word that is \"number\": " + Parts(p));

        // Below zero, but a dash is no minus.
        p = Read("lora_1", "lora_-0.5", "lora_0", "lora_-1", "lora_0.5", "lora_-0");
        Check(Parts(p) == "lora=-1|-0.5|0|0.5|1", "strengths below zero come first: " + Parts(p));
        p = Read("photo-1", "photo-2", "photo-10");
        Check(Parts(p) == "photo=1|2|10", "a dash is no minus: " + Parts(p));

        string big = new string('9', 60), bigger = "1" + new string('0', 60);
        p = Read("n" + bigger, "n" + big, "n000" + big);
        Check(p.Parts.Count == 1 && p.Parts[0].Values.SequenceEqual(new[] { big, bigger }), "numbers of any length: " + Parts(p));

        Check(Read("cat", "dog").Parts.Count == 0 && Read("a1", "a1").Parts.Count == 0 && Read("a01", "a1").Parts.Count == 0, "nothing that changes, no parts");

        // Most names have one shape; the rest don't fit it.
        p = Read("shot_1", "shot_2", "shot_3", "other_1_2", "cover");
        a = p.Arrange(0, new int[0]);
        Check(p.Parts.Count == 1 && a.Columns == 3 && a.Misfits == 2, "the shape most images have: " + Parts(p) + " " + a.Misfits);

        var many = Enumerable.Range(0, 10000).Select(i => $"gen_step{i / 100}_{i % 100}").ToArray();
        a = Arrange(Read(many), "Number");
        Check(a.CanApply && a.Columns == 100 && a.Rows == 100 && a.Empty == 0, $"ten thousand images fill the biggest grid ({a.Columns} × {a.Rows})");
    }

    static void TextPart()
    {
        string[] n = { "dog_1", "cat_2", "cat_1" };
        var p = Read(n);
        Check(Parts(p) == "Text=cat|dog Number=1|2", "the text that differs is a part: " + Parts(p));
        var a = Arrange(p, "Number");
        Check(Slots(a, n) == "cat_1 cat_2 / dog_1 -" && Labels(a.RowLabels) == "cat | dog", "and lines them up: " + Slots(a, n));

        p = Read("dog_1", "dog_2", "cat_1", "cat_2", "reference");
        Check(Parts(p) == "Text=cat|dog Number=1|2" && Arrange(p, "Number", "Text").Misfits == 1, "one odd name doesn't stop that: " + Parts(p));

        p = Read("cat_step500_1", "cat_step1000_2", "dog_step500_2", "dog_step1000_1");
        Check(Parts(p) == "Text=cat|dog step=500|1000 Number=1|2" && p.Parts[p.StartAcross].Name == "step", "a word they share still names its number: " + Parts(p));

        p = Read("x-1", "x_1");
        // (Which of the two comes first is up to Windows.)
        Check(p.Parts.Count == 1 && p.Parts[0].Values.OrderBy(v => v, StringComparer.Ordinal).SequenceEqual(new[] { "x-", "x_" }),
            "texts that differ only in a separator keep it: " + Parts(p));
    }

    static void Folders()
    {
        string[] names = { "step000100_1", "step000200_1", "step000100_1", "step000200_1" };
        NameParts At(params string[] folders) => NameParts.Read(names, names.Select((n, i) => Path.Combine(Folder(folders[i]), n + ".png")).ToList());

        var p = At("run2", "run2", "run10", "run10");
        Check(Parts(p) == "Folder=run2|run10 Step=100|200", "the folder tells the same names apart: " + Parts(p));
        var a = Arrange(p, "Step");
        Check(a.CanApply && a.Same == 0 && Labels(a.RowLabels) == "run2 | run10", "as rows: " + Labels(a.RowLabels));
        Check(Arrange(p, "Step", "-").Tick?.Name == "Folder", "and it is asked for");

        p = At(Path.Combine("a", "samples"), Path.Combine("a", "samples"), Path.Combine("b", "samples"), Path.Combine("b", "samples"));
        Check(p.Parts[0].Values.SequenceEqual(new[] { Path.Combine("a", "samples"), Path.Combine("b", "samples") }.Select(f => f.Replace('/', '\\'))),
            "folders of one name get their parent: " + Parts(p));

        p = At("one", "one", "one", "two");
        Check(p.Parts.Any(x => x.Name == "Folder"), "one pair in two folders is enough: " + Parts(p));
        var alike = NameParts.Read(new[] { "step000100_1", "step000200_1" }, new[] { Path.Combine(Folder("one"), "a"), Path.Combine(Folder("two"), "b") });
        Check(Parts(alike) == "Step=100|200", "not when the names tell them apart already: " + Parts(alike));
    }

    static void TooBig()
    {
        Check(Read(Enumerable.Range(0, 150).Select(i => $"shot_{i:00000}").ToArray()).StartAcross == -1, "a part that is too wide doesn't start across");
        var steps = Read(Enumerable.Range(0, 600).Select(i => $"step{i / 4:000000}_{i % 4}").ToArray());
        Check(steps.Parts[steps.StartAcross].Name == "Number" && Arrange(steps, "Number", "Step").CanApply, "nor do steps when there are too many");
        var wide = Read(Enumerable.Range(0, 101).Select(i => "s_" + i).ToArray());
        var a = wide.Arrange(0, new int[0]);
        Check(a.TooWide && !a.CanApply && a.Columns == 101, "more than 100 columns can't be made");
        Check(wide.Arrange(-1, new[] { 0 }).CanApply, "down they fit");

        // 100 columns and 10,000 rows with one image each: refused without making the slots.
        var sparse = Read(Enumerable.Range(0, 10000).Select(i => $"s{i % 100}_{i}").ToArray());
        a = Arrange(sparse, "Number 1");
        Check(a.TooBig && !a.TooWide && !a.CanApply && a.Slots == null && a.SlotCount == 1000000, $"too many slots: {a.SlotCount}");
    }
}
