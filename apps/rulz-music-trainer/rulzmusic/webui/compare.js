// Two <audio> elements driven as one: a single play / pause and seek bar, and a switch that decides which one is
// heard (the other is muted). `labels` are "A"/"B", or "X"/"Y" when blind. `gains` are 0..1 volumes that make both
// renders equally loud. Keys: Space plays and pauses, F flips, 1 / 2 / 3 vote (only when `voting`). Tab is not bound.
export default {
  template: `
    <div class="rz-player rz-compare">
      <q-btn dense round unelevated :icon="playing ? 'pause' : 'play_arrow'" :aria-label="playing ? 'Pause' : 'Play'" @click="toggle" />
      <input class="rz-seek" type="range" min="0" :max="total || 1" step="0.05" :value="current" @input="seek" aria-label="Seek" style="flex: 1 1 auto" />
      <span class="rz-time">{{ clock(current) }} / {{ clock(total) }}</span>
      <q-btn v-for="(label, i) in labels" :key="i" dense unelevated no-caps :label="label" :aria-pressed="heard === i"
             :color="heard === i ? 'primary' : undefined" :aria-label="'Listen to ' + label" @click="hear(i)" />
      <audio v-for="(url, i) in urls" :key="'a' + i" :ref="'audio' + i" :src="url" preload="auto"
             @loadedmetadata="onMeta" @ended="onEnded(i)"></audio>
    </div>`,
  props: { urls: Array, labels: Array, gains: Array, voting: Boolean },
  data() {
    return { playing: false, current: 0, total: 0, heard: 0 };
  },
  mounted() {
    this.apply();
    this.keys = (e) => this.onKey(e);
    window.addEventListener('keydown', this.keys);
  },
  beforeUnmount() {
    window.removeEventListener('keydown', this.keys);
    clearInterval(this.tick);
    this.players().forEach((a) => a && a.pause());
  },
  methods: {
    players() {
      return [0, 1].map((i) => {
        const r = this.$refs['audio' + i];
        return Array.isArray(r) ? r[0] : r;
      });
    },
    clock(s) {
      s = Math.max(0, Math.round(s || 0));
      return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
    },
    apply() {
      this.players().forEach((a, i) => {
        if (!a) return;
        a.muted = i !== this.heard;
        a.volume = Math.min(1, Math.max(0, (this.gains && this.gains[i]) || 1));
      });
    },
    hear(i) {
      this.heard = i;
      this.apply();
      // a shorter clip that is over already: the same as reaching its end while it is heard
      const a = this.players()[i];
      if (this.playing && a && a.ended) this.onEnded(i);
    },
    onMeta() {
      const lengths = this.players().map((a) => (a && isFinite(a.duration) ? a.duration : 0));
      this.total = Math.max(...lengths);
    },
    toggle() {
      if (this.playing) this.pause();
      else this.play();
    },
    play() {
      const [a, b] = this.players();
      if (!a || !b) return;
      b.currentTime = a.currentTime;
      this.playing = true;
      clearInterval(this.tick);
      // the heard one is the clock; the other follows it
      this.tick = setInterval(() => {
        const [master, other] = this.heard === 0 ? [a, b] : [b, a];
        this.current = master.currentTime;
        if (!other.ended && Math.abs(other.currentTime - master.currentTime) > 0.12) other.currentTime = master.currentTime;
      }, 100);
      Promise.all([a.play(), b.play()]).catch(() => this.pause());
    },
    pause() {
      clearInterval(this.tick);
      this.players().forEach((a) => a && a.pause());
      this.playing = false;
    },
    onEnded(i) {
      // a shorter clip ending must not cut off the one being heard: stop when the heard one ends
      if (i !== this.heard) return;
      this.pause();
      this.seekTo(0);
    },
    seek(e) {
      this.seekTo(parseFloat(e.target.value));
    },
    seekTo(t) {
      this.players().forEach((a) => {
        if (a) a.currentTime = t;
      });
      this.current = t;
    },
    onKey(e) {
      const t = e.target;
      // a question over the player has the keys: no vote, flip or play behind it
      if (typeof document !== 'undefined' && document.querySelector('.q-dialog')) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const typing = t && (t.isContentEditable || (['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName) && t.type !== 'range'));
      if (typing) return;
      // Space (and Enter) belong to a focused button, link, switch or checkbox: let the browser activate it
      const control = t && t.closest && t.closest('button, a[href], [role="button"], [role="switch"], [role="checkbox"], .q-btn, .q-toggle, .q-checkbox');
      if (control && e.key === ' ') return;
      if (e.key === ' ') {
        e.preventDefault();
        this.toggle();
      } else if (e.key === 'f' || e.key === 'F') {
        this.hear(1 - this.heard);
      } else if (this.voting && !e.repeat && ['1', '2', '3'].includes(e.key)) {  // a held key votes once
        this.$emit('vote', { 1: 'first', 2: 'second', 3: 'tie' }[e.key]);
      }
    },
  },
};
