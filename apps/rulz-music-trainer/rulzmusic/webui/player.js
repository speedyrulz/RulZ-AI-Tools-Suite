// The RulZ Music Trainer audio player: a waveform drawn in `muted` on `panel`, the played part in `accent`,
// play / pause and download as secondary icon buttons, the time in `faint` with tabular numbers. Clicking the
// waveform seeks. Peaks are computed on the server; the sound plays through an <audio> element.
export default {
  template: `
    <div class="rz-player">
      <q-btn dense round unelevated :icon="playing ? 'pause' : 'play_arrow'" :aria-label="playing ? 'Pause' : 'Play'" @click="toggle" />
      <div class="rz-wave" ref="wrap">
        <canvas ref="canvas" @click="seek" @keydown="onKey" tabindex="0" role="slider" aria-label="Seek" aria-valuemin="0"
                :aria-valuenow="Math.round(current)" :aria-valuemax="Math.round(total)" :aria-valuetext="clock(current) + ' of ' + clock(total)"></canvas>
      </div>
      <span class="rz-time">{{ clock(current) }} / {{ clock(total) }}</span>
      <q-btn dense round unelevated icon="download" aria-label="Download" tag="a" :href="url" :download="filename" />
      <audio ref="audio" :src="url" preload="metadata" @timeupdate="onTime" @loadedmetadata="onMeta" @ended="onEnded"
             @play="onPlay" @pause="playing = false"></audio>
    </div>`,
  props: { url: String, peaks: Array, duration: Number, filename: String },
  data() {
    return { playing: false, current: 0, meta: 0 };
  },
  computed: {
    total() {
      return this.meta || this.duration || 0;
    },
  },
  watch: {
    peaks() {
      this.draw();
    },
  },
  mounted() {
    this.resizer = new ResizeObserver(() => this.draw());
    this.resizer.observe(this.$refs.wrap);
    // the look switches by a class on <body>: draw again with the other look's colors
    this.looks = new MutationObserver(() => this.draw());
    this.looks.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    this.draw();
  },
  beforeUnmount() {
    this.resizer && this.resizer.disconnect();
    this.looks && this.looks.disconnect();
    const audio = this.$refs.audio;
    if (audio) {
      audio.pause();
      if (window.__rzPlaying === audio) window.__rzPlaying = null;
    }
  },
  methods: {
    clock(s) {
      s = Math.max(0, Math.round(s || 0));
      return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
    },
    toggle() {
      const audio = this.$refs.audio;
      if (audio.paused) audio.play().catch(() => {});
      else audio.pause();
    },
    onPlay() {
      const audio = this.$refs.audio;
      if (window.__rzPlaying && window.__rzPlaying !== audio) window.__rzPlaying.pause();
      window.__rzPlaying = audio;
      this.playing = true;
    },
    onMeta() {
      const d = this.$refs.audio.duration;
      this.meta = isFinite(d) ? d : 0;
      this.draw();
    },
    onTime() {
      this.current = this.$refs.audio.currentTime;
      this.draw();
    },
    onEnded() {
      this.playing = false;
      this.current = 0;
      this.draw();
    },
    seek(e) {
      const rect = this.$refs.canvas.getBoundingClientRect();
      if (!rect.width || !this.total) return;
      const fraction = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      this.$refs.audio.currentTime = fraction * this.total;
      this.current = this.$refs.audio.currentTime;
      this.draw();
    },
    onKey(e) {
      // keyboard seeking on the waveform: Left / Right 5 s, Home / End the ends
      if (e.ctrlKey || e.metaKey || e.altKey || !this.total) return;
      const audio = this.$refs.audio;
      let t = null;
      if (e.key === 'ArrowLeft') t = audio.currentTime - 5;
      else if (e.key === 'ArrowRight') t = audio.currentTime + 5;
      else if (e.key === 'Home') t = 0;
      else if (e.key === 'End') t = this.total;
      if (t === null) return;
      e.preventDefault();
      audio.currentTime = Math.min(this.total, Math.max(0, t));
      this.current = audio.currentTime;
      this.draw();
    },
    draw() {
      const canvas = this.$refs.canvas;
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, w, h);
      const css = getComputedStyle(this.$el);
      const muted = css.getPropertyValue('--rz-muted').trim() || '#a3a3ab';
      const accent = css.getPropertyValue('--rz-red').trim() || '#ED000D';
      const peaks = this.peaks || [];
      const n = peaks.length;
      const mid = h / 2;
      if (!n) {
        ctx.fillStyle = muted;
        ctx.fillRect(0, mid - dpr / 2, w, Math.max(1, dpr));
        return;
      }
      const played = this.total ? Math.min(1, this.current / this.total) : 0;
      const slot = w / n;
      const bar = Math.max(1, Math.floor(slot - dpr));
      for (let i = 0; i < n; i++) {
        const lo = Math.max(-1, Math.min(1, peaks[i][0]));
        const hi = Math.max(-1, Math.min(1, peaks[i][1]));
        const top = mid - hi * mid * 0.95;
        const bottom = mid - lo * mid * 0.95;
        ctx.fillStyle = (i + 0.5) / n <= played ? accent : muted;
        ctx.fillRect(Math.floor(i * slot), top, bar, Math.max(1, bottom - top));
      }
    },
  },
};
