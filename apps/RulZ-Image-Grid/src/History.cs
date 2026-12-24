using System;
using System.Collections.Generic;
using System.Linq;

namespace RulZImageGrid
{
    /// <summary>
    /// Undo and redo: whole grids, one per step, each with the name of what was done. The window records the grid after
    /// every change; a change that made no difference adds no step.
    /// </summary>
    sealed class History
    {
        public const int MaxSteps = 50;
        /// <summary>Changes of the same kind no further apart than this are one step. Not constant so a test needn't wait.</summary>
        internal static int BurstMs = 1200; // Windows' longest wait before a held button repeats is a second

        struct Step
        {
            public GridState State; // the grid to go back (or forward) to
            public string What;
        }

        readonly List<Step> undo = new List<Step>(), redo = new List<Step>(); // the next one is the last
        string burst;   // the kind of change the last step can still grow by
        int burstAt;

        public History(GridState start) { Current = start; }

        /// <summary>The grid as last recorded, undone or redone.</summary>
        public GridState Current { get; private set; }

        /// <summary>Every grid there is a way back to, and the one now.</summary>
        public IEnumerable<GridState> States => undo.Concat(redo).Select(s => s.State).Concat(new[] { Current });

        /// <summary>
        /// Puts another grid in the place of each one, for what is no change to the user: it makes no step, and the steps
        /// there are stay as they are.
        /// </summary>
        public void Replace(Func<GridState, GridState> other)
        {
            foreach (var steps in new[] { undo, redo })
                for (int i = 0; i < steps.Count; i++) steps[i] = new Step { State = other(steps[i].State), What = steps[i].What };
            Current = other(Current);
        }

        /// <summary>What the next undo takes back; null when there is nothing to undo.</summary>
        public string UndoName => undo.Count == 0 ? null : undo[undo.Count - 1].What;
        public string RedoName => redo.Count == 0 ? null : redo[redo.Count - 1].What;

        /// <param name="what">The change as a few words, for "Undid: …".</param>
        /// <param name="kind">Changes of one kind that follow each other quickly (typing in a box, holding a number button) make one step; null always makes a step of its own.</param>
        /// <param name="stillTyping">The box the change comes from still has the focus: it is the same step after a pause too.</param>
        public void Record(GridState now, string what, string kind = null, bool stillTyping = false)
        {
            if (now.SameAs(Current) && now.Document == Current.Document) return;
            int time = Environment.TickCount;
            bool grows = kind != null && kind == burst && undo.Count > 0 && (stillTyping || unchecked(time - burstAt) <= BurstMs);
            if (!grows)
            {
                undo.Add(new Step { State = Current, What = what });
                if (undo.Count > MaxSteps) undo.RemoveAt(0);
            }
            Current = now;
            redo.Clear();
            burst = kind;
            burstAt = time;
            // Typed and deleted again: nothing is left to undo.
            if (grows && undo[undo.Count - 1].State.SameAs(now) && undo[undo.Count - 1].State.Document == now.Document)
            {
                undo.RemoveAt(undo.Count - 1);
                burst = null;
            }
        }

        /// <summary>Counts the pause between changes from now.</summary>
        public void KeepBurst() => burstAt = Environment.TickCount;

        /// <summary>The next change starts a step of its own, whatever kind it is.</summary>
        public void EndBurst() => burst = null;

        /// <summary>Goes one step back; returns what was undone, or null if there was nothing.</summary>
        public string Undo() => Go(undo, redo);

        /// <summary>Goes one step forward again; returns what was redone, or null if there was nothing.</summary>
        public string Redo() => Go(redo, undo);

        string Go(List<Step> from, List<Step> to)
        {
            burst = null;
            if (from.Count == 0) return null;
            var step = from[from.Count - 1];
            from.RemoveAt(from.Count - 1);
            to.Add(new Step { State = Current, What = step.What });
            Current = step.State;
            return step.What;
        }
    }
}
