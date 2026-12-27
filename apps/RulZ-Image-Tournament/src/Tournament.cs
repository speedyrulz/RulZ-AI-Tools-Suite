using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace RulZ.ImageTournament
{
    // Single-elimination bracket over image paths.
    // Images are paired in order (1v2, 3v4, ...). When a round has an odd image out it
    // advances automatically and is placed first in the next round, so it faces the winner
    // of the first match and the bye passes to a different image.
    //
    // Undo snapshots (TakeSnapshot) keep references to the round and winner lists and how long
    // they were, instead of copying them. That only works because those lists are never changed
    // except by appending (Choose, Add): anything that removes or reorders builds new lists.
    public sealed class Tournament
    {
        const string Header = "RulZImageTournament/1";

        // A cheap record of the bracket for undo: O(1) to take, however many images there are.
        public sealed class Snapshot
        {
            internal List<string> Round, Winners;
            internal int RoundCount, WinnersCount, Pos, RoundNumber, Played, Kept, Results, Culled;
        }

        List<string> _round = new List<string>();
        List<string> _winners = new List<string>();
        List<MatchResult> _results = new List<MatchResult>(); // every match played, oldest first
        int _pos; // index of the left image of the current match
        int _kept; // 1 + the place in _winners of a kept pair that stands together (see KeepBoth), 0 for none
        // How many times each path is still in the running (_round from _pos, plus _winners),
        // so Contains stays O(1) for large sets. Paths compare case-insensitively.
        Dictionary<string, int> _alive = NewAliveMap();

        public int Round { get; private set; }
        public int MatchesPlayed { get; private set; }
        public int Culled { get; private set; } // how many images Cull took out, for the standings

        // Tells this tournament apart from any other, so picks.txt lines (see PickJournal) written for another one
        // are never applied to it. New for each tournament started; saved as "id=" (older versions skip that line,
        // and a file saved without it gets a new one when loaded). Settable for tests.
        internal int Id { get; set; }
        static readonly Random IdSource = new Random();

        public IList<MatchResult> Results { get { return _results; } }

        // The results file the saved tournament names (see ResultsFile); 0 for none.
        internal int ResultsNumber { get; set; }

        // The matches read from it.
        internal void SetResults(List<MatchResult> results) { _results = results; }

        public Tournament()
        {
            Id = NewId();
        }

        static int NewId()
        {
            lock (IdSource) return IdSource.Next(1, int.MaxValue);
        }

        public bool HasMatch { get { return _round.Count - _pos >= 2; } }
        public string Left { get { return HasMatch ? _round[_pos] : null; } }
        public string Right { get { return HasMatch ? _round[_pos + 1] : null; } }
        public int Remaining { get { return _round.Count - _pos + _winners.Count; } }
        public bool IsEmpty { get { return Remaining == 0; } }
        public string Champion { get { return !HasMatch && _round.Count == 1 ? _round[0] : null; } }
        public int MatchInRound { get { return _pos / 2 + 1; } }
        public int MatchesInRound { get { return _round.Count / 2; } }
        public int TotalMatches { get { return MatchesPlayed + Math.Max(0, Remaining - 1); } }
        public string ByeThisRound { get { return _round.Count % 2 == 1 ? _round[_round.Count - 1] : null; } }

        public void Start(IEnumerable<string> images)
        {
            Id = NewId();
            _round = images.ToList();
            _winners = new List<string>();
            _results = new List<MatchResult>();
            _pos = _kept = 0;
            Round = 1;
            MatchesPlayed = Culled = 0;
            RebuildAlive();
            Advance();
        }

        // New images join the end of the current round (or face the champion if one was decided).
        public void Add(IEnumerable<string> images)
        {
            if (IsEmpty) { Start(images); return; }
            foreach (var p in images)
            {
                _round.Add(p);
                MarkAlive(p);
            }
            Advance();
        }

        public bool Contains(string path)
        {
            return path != null && _alive.ContainsKey(path);
        }

        // Records the current match and returns the losing image's path.
        public string Choose(bool keepLeft) { return Choose(keepLeft, LoserFate.Unknown, null); }

        // fate, movedTo: what became of the loser's file, for the standings. leftMade, rightMade: the settings of the two images,
        // for the tally; null when they aren't known.
        public string Choose(bool keepLeft, LoserFate fate, string movedTo, ShortSettings leftMade = null, ShortSettings rightMade = null)
        {
            if (!HasMatch) throw new InvalidOperationException("No match in progress.");
            string winner = keepLeft ? Left : Right;
            string loser = keepLeft ? Right : Left;
            _results.Add(new MatchResult { Round = Round, Left = Left, Right = Right, Outcome = keepLeft ? MatchOutcome.Left : MatchOutcome.Right, Fate = fate, MovedTo = movedTo, LeftMade = leftMade, RightMade = rightMade });
            _winners.Add(winner);
            _pos += 2;
            MatchesPlayed++;
            MarkGone(loser);
            Advance();
            return loser;
        }

        // True while another match of this round is still to come.
        public bool CanDecideLater { get { return _round.Count - _pos >= 4; } }

        // Puts the current pair at the end of the round's matches, before an image with a bye: nobody else's pairing or bye
        // changes. False if this is the round's last match. A new list, for the undo snapshots.
        public bool DecideLater()
        {
            if (!CanDecideLater) return false;
            int end = _round.Count - _round.Count % 2; // _pos is always even, so what is after it is an image with a bye
            var round = new List<string>(_round.Count); // its exact size: a growing list ends up twice as big, and undo keeps it
            round.AddRange(_round.GetRange(0, _pos));
            round.AddRange(_round.GetRange(_pos + 2, end - _pos - 2));
            round.Add(Left);
            round.Add(Right);
            round.AddRange(_round.GetRange(end, _round.Count - end));
            _round = round;
            return true;
        }

        // False in the final: keeping both there could never end.
        public bool CanKeepBoth { get { return HasMatch && Remaining > 2; } }

        // Sends both images of the current match to the next round. Nobody is knocked out, so it isn't counted as a decided
        // match. One goes before and one after the winners so far, so they don't meet again right away. In the round's first match
        // nobody is in between: _kept marks the pair, and Advance parts it if it would be a match.
        public bool KeepBoth(ShortSettings leftMade = null, ShortSettings rightMade = null)
        {
            if (!CanKeepBoth) return false;
            var winners = new List<string>(_winners.Count + 2);
            _results.Add(new MatchResult { Round = Round, Left = Left, Right = Right, Outcome = MatchOutcome.Both, LeftMade = leftMade, RightMade = rightMade });
            winners.Add(Right);
            winners.AddRange(_winners);
            winners.Add(Left);
            if (_winners.Count == 0) _kept = 1;
            else if (_kept > 0) _kept++; // moved up by the one put first
            _winners = winners;
            _pos += 2;
            Advance();
            return true;
        }

        // Drops an image that is still in the running (e.g. its file disappeared).
        public bool Remove(string path)
        {
            if (!Contains(path)) return false;
            // Removing builds a new list: an undo snapshot may still refer to the old one.
            int i = IndexOf(_round, path, _pos);
            if (i >= 0)
            {
                _round = new List<string>(_round);
                _round.RemoveAt(i);
            }
            else
            {
                i = IndexOf(_winners, path, 0);
                if (i < 0) return false;
                _winners = new List<string>(_winners);
                _winners.RemoveAt(i);
                if (i == _kept - 1 || i == _kept) _kept = 0;
                else if (i < _kept - 1) _kept--;
            }
            MarkGone(path);
            Advance();
            return true;
        }

        // Drops every listed image still in the running in one pass (Remove is O(n) per image, so removing
        // thousands of missing files one by one took quadratic time). Returns how many were dropped.
        public int RemoveAll(IEnumerable<string> paths)
        {
            var drop = new HashSet<string>(paths.Where(Contains), StringComparer.OrdinalIgnoreCase);
            if (drop.Count == 0) return 0;
            int before = Remaining;
            var round = new List<string>(_round.Count);
            for (int i = 0; i < _round.Count; i++)
                if (i < _pos || !drop.Contains(_round[i])) round.Add(_round[i]);
            _round = round;
            if (_kept > 0)
                _kept = drop.Contains(_winners[_kept - 1]) || drop.Contains(_winners[_kept]) ? 0 : _kept - _winners.Take(_kept - 1).Count(drop.Contains);
            _winners = _winners.Where(p => !drop.Contains(p)).ToList();
            RebuildAlive();
            Advance();
            return before - Remaining;
        }

        // Before anything was decided, with an image to spare: two must stay.
        public bool CanCull
        {
            get { return MatchesPlayed == 0 && Round == 1 && _pos == 0 && _winners.Count == 0 && _results.Count == 0 && _round.Count >= 3; }
        }

        // Takes images out before the first pick (Quick cull). False, with nothing changed, if fewer than two would stay or none
        // of them is in the tournament. RemoveAll builds new lists, for the undo snapshots.
        public bool Cull(IList<string> rejects)
        {
            if (!CanCull) return false;
            int drop = rejects.Where(Contains).Distinct(StringComparer.OrdinalIgnoreCase).Count();
            if (drop == 0 || Remaining - drop < 2) return false;
            Culled += RemoveAll(rejects);
            return true;
        }

        public IEnumerable<string> AliveImages()
        {
            return _round.Skip(_pos).Concat(_winners);
        }

        // Images of the next matches after the current one, for preloading. Past the end of this round it
        // looks into the next one, which starts with this round's bye (if any) and then the winners so far,
        // so the first match of a new round is ready as soon as the last one of the old round is decided.
        public IEnumerable<string> Upcoming(int count)
        {
            int n = 0;
            for (int i = _pos + 2; i < _round.Count && n < count; i++, n++) yield return _round[i];
            for (int i = 0; i < _winners.Count && n < count; i++, n++) yield return _winners[i];
        }

        public Snapshot TakeSnapshot()
        {
            return new Snapshot
            {
                Round = _round, RoundCount = _round.Count,
                Winners = _winners, WinnersCount = _winners.Count,
                Pos = _pos, RoundNumber = Round, Played = MatchesPlayed, Kept = _kept, Results = _results.Count, Culled = Culled,
            };
        }

        // Goes back to a snapshot taken earlier from this tournament (undo). Images that joined after it
        // was taken and are still in the running stay in, at the end of the restored round, so undoing a
        // pick never drops images that were added after the pick.
        public void Restore(Snapshot s)
        {
            List<string> now = AliveImages().ToList();
            _round = s.Round.GetRange(0, s.RoundCount);
            _winners = s.Winners.GetRange(0, s.WinnersCount);
            _pos = s.Pos;
            Round = s.RoundNumber;
            MatchesPlayed = s.Played;
            _kept = s.Kept;
            Culled = s.Culled;
            _results = _results.GetRange(0, Math.Min(s.Results, _results.Count));
            RebuildAlive();
            foreach (var p in now)
                if (!Contains(p))
                {
                    _round.Add(p);
                    MarkAlive(p);
                }
            Advance();
        }

        public Tournament Clone()
        {
            return new Tournament
            {
                _round = new List<string>(_round),
                _winners = new List<string>(_winners),
                _pos = _pos,
                _alive = new Dictionary<string, int>(_alive, _alive.Comparer),
                _kept = _kept,
                _results = new List<MatchResult>(_results),
                ResultsNumber = ResultsNumber,
                Round = Round,
                MatchesPlayed = MatchesPlayed,
                Culled = Culled,
                Id = Id,
            };
        }

        // A copy to make one change on that builds new lists (all but Choose and Add do) and that then takes this one's place, or
        // is dropped. It shares the round and winner lists, as the undo snapshots do: with a round of its own, every kept pair left
        // another copy of the whole round behind in the undo history.
        internal Tournament CloneForChange()
        {
            Tournament t = Clone();
            t._round = _round;
            t._winners = _winners;
            return t;
        }

        // Puts the images still to come in this round in a random order. Only before the first pick, when no match depends on it.
        // False if there is nothing to shuffle. Builds a new list, for the undo snapshots.
        public bool ShuffleBeforeFirstPick(Random random)
        {
            if (MatchesPlayed > 0 || !HasMatch) return false;
            var round = new List<string>(_round);
            for (int i = round.Count - 1; i > _pos; i--)
            {
                int j = random.Next(_pos, i + 1);
                string tmp = round[i]; round[i] = round[j]; round[j] = tmp;
            }
            _round = round;
            return true;
        }

        // What Save writes, as it is now: saving it on another thread isn't disturbed by the picks made meanwhile.
        public Tournament CopyToSave()
        {
            return new Tournament
            {
                _round = new List<string>(_round),
                _winners = new List<string>(_winners),
                _kept = _kept,
                _results = new List<MatchResult>(_results),
                ResultsNumber = ResultsNumber,
                _pos = _pos,
                Round = Round,
                MatchesPlayed = MatchesPlayed,
                Culled = Culled,
                Id = Id,
            };
        }

        static Dictionary<string, int> NewAliveMap()
        {
            return new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        }

        void RebuildAlive()
        {
            _alive = NewAliveMap();
            foreach (var p in AliveImages()) MarkAlive(p);
        }

        void MarkAlive(string path)
        {
            if (path == null) return;
            int n;
            _alive.TryGetValue(path, out n);
            _alive[path] = n + 1;
        }

        void MarkGone(string path)
        {
            int n;
            if (path == null || !_alive.TryGetValue(path, out n)) return;
            if (n <= 1) _alive.Remove(path);
            else _alive[path] = n - 1;
        }

        void Advance()
        {
            while (_round.Count - _pos < 2)
            {
                if (_pos == 0 && _winners.Count == 0) return; // zero or one image left
                var next = new List<string>();
                if (_pos < _round.Count) next.Add(_round[_pos]); // the bye goes first
                next.AddRange(_winners);
                if (_kept > 0)
                {
                    int at = _kept - 1 + next.Count - _winners.Count;
                    if (at % 2 == 0 && next.Count > 2) // the kept pair would be a match: the second one changes places with a neighbour
                    {
                        int other = at + 2 < next.Count ? at + 2 : at - 1;
                        int mine = at + 2 < next.Count ? at + 1 : at;
                        string tmp = next[mine]; next[mine] = next[other]; next[other] = tmp;
                    }
                    _kept = 0;
                }
                _round = next;
                _winners = new List<string>();
                _pos = 0;
                Round++;
            }
        }

        static int IndexOf(List<string> list, string path, int start)
        {
            for (int i = start; i < list.Count; i++)
                if (string.Equals(list[i], path, StringComparison.OrdinalIgnoreCase)) return i;
            return -1;
        }

        public void Save(TextWriter w)
        {
            w.WriteLine(Header);
            w.WriteLine("round=" + Round);
            w.WriteLine("played=" + MatchesPlayed);
            w.WriteLine("pos=" + _pos);
            w.WriteLine("id=" + Id);
            if (_kept > 0) w.WriteLine("kept=" + _kept); // older versions skip it
            if (ResultsNumber > 0) w.WriteLine("results=" + ResultsNumber); // older versions skip it
            if (Culled > 0) w.WriteLine("culled=" + Culled); // older versions skip it
            w.WriteLine("[round]");
            foreach (var p in _round) w.WriteLine(PathText.Escape(p));
            w.WriteLine("[winners]");
            foreach (var p in _winners) w.WriteLine(PathText.Escape(p));
        }

        public static Tournament Load(TextReader r)
        {
            if (r.ReadLine() != Header) return null;
            var t = new Tournament();
            List<string> section = null;
            string line;
            bool hasId = false;
            uint hash = 2166136261; // FNV-1a over the file's lines, for a file saved without an id (see below)
            while ((line = r.ReadLine()) != null)
            {
                if (!hasId) // the images come after it, so their lines aren't gone through for nothing
                {
                    foreach (char c in line) hash = unchecked((hash ^ c) * 16777619);
                    hash = unchecked((hash ^ '\n') * 16777619);
                }
                if (line.Length == 0) continue;
                if (line == "[round]") { section = t._round; continue; }
                if (line == "[winners]") { section = t._winners; continue; }
                if (section != null) { section.Add(PathText.Unescape(line)); continue; }
                int eq = line.IndexOf('=');
                if (eq < 0) return null;
                int value;
                if (!int.TryParse(line.Substring(eq + 1), out value)) return null;
                switch (line.Substring(0, eq))
                {
                    case "round": t.Round = value; break;
                    case "played": t.MatchesPlayed = value; break;
                    case "pos": t._pos = value; break;
                    case "kept": t._kept = value; break;
                    case "culled": t.Culled = Math.Max(0, value); break;
                    case "results": t.ResultsNumber = value; break;
                    case "id": if (value > 0) { t.Id = value; hasId = true; } break;
                }
            }
            // Saved by an older version, without an id: one taken from the file itself, so loading the same file
            // again gives the same id (a pick journaled after resuming it still matches if the app ends before
            // the file is saved with its id).
            if (!hasId) t.Id = (int)(hash & 0x7FFFFFFF) | 1;
            // The app only ever writes an even position (it steps two images per match), a round of at
            // least 1, and each image once; anything else is a damaged or hand-edited file.
            if (t._pos < 0 || t._pos > t._round.Count || t._pos % 2 != 0 || t.Round < 1 || t.MatchesPlayed < 0) return null;
            if (t._kept < 0 || t._kept >= t._winners.Count) t._kept = 0;
            t.RebuildAlive();
            if (t._alive.Values.Any(n => n > 1)) return null;
            t.Advance();
            return t;
        }
    }
}
