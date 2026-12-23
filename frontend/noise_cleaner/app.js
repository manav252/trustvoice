"use strict";
{
  const { NoiseFilter, Fft, HOP, DELAY, decodeWeights } = Gtcrn, RATE = 16000, BINS = 257, MAX_S = 600, VIEW_S = 8;
  const $ = id => document.getElementById(id);
  const weights = decodeWeights(GTCRN_WEIGHTS);
  const panels = [0, 1].map(i => ({ box: $("s" + i), canvas: $("c" + i), line: $("s" + i).querySelector("i"), time: $("s" + i).querySelectorAll(".time span"), button: $("p" + i) }));
  let sound = null;   // {before, after, name}: Float32Arrays at 16 kHz, on the same time axis
  let levels = null;  // two arrays of spectrogram columns, one column per 16 ms
  let job = 0;        // a newer job stops an older one
  let ctx = null, play = null, mic = null;

  const status = t => { $("status").textContent = t; };
  const clock = s => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
  const audio = () => { ctx ||= new (window.AudioContext || window.webkitAudioContext)(); ctx.resume(); return ctx; };

  // --- Spectrogram: same fixed scale for both, -95 dB (black) to -25 dB (bright) ---
  class Spectrum {
    constructor() {
      this.fft = new Fft(512); this.last = new Float32Array(HOP); this.re = new Float32Array(512); this.im = new Float32Array(512);
      this.w = Float32Array.from({ length: 512 }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / 512));
    }
    column(hop) {
      const { re, im, w, last } = this, out = new Uint8ClampedArray(BINS);
      for (let i = 0; i < HOP; i++) { re[i] = last[i] * w[i]; re[HOP + i] = hop[i] * w[HOP + i]; }
      im.fill(0); last.set(hop); this.fft.run(re, im);
      for (let k = 0; k < BINS; k++) out[k] = (20 * Math.log10(Math.max(Math.hypot(re[k], im[k]) / 128, 1e-9)) + 95) / 70 * 255;
      return out;
    }
  }
  const colors = (() => { // samples of matplotlib's magma: evenly rising lightness
    const s = [0x000004, 0x1D1147, 0x51127C, 0x832681, 0xB73779, 0xE75263, 0xFC8961, 0xFEC488, 0xFCFDBF];
    return Uint32Array.from({ length: 256 }, (_, n) => {
      const f = n / 255 * 8, i = Math.min(7, Math.floor(f)), t = f - i;
      const mix = sh => { const a = s[i] >> sh & 255, b = s[i + 1] >> sh & 255; return Math.round(a + (b - a) * t); };
      return (255 << 24 | mix(0) << 16 | mix(8) << 8 | mix(16)) >>> 0;
    });
  })();
  // Draws columns first..first+span; several columns on one pixel show their average.
  function draw(first, span) {
    panels.forEach((p, v) => {
      const cols = levels?.[v] ?? [], W = Math.max(1, Math.min(1600, Math.round(p.canvas.clientWidth * devicePixelRatio)));
      p.canvas.width = W; p.canvas.height = BINS;
      const g = p.canvas.getContext("2d"), img = g.createImageData(W, BINS), px = new Uint32Array(img.data.buffer);
      px.fill(colors[0]);
      for (let x = 0; x < W; x++) {
        const a = Math.floor(first + x * span / W), b = Math.max(a + 1, Math.floor(first + (x + 1) * span / W));
        const some = cols.slice(Math.max(0, a), Math.max(0, b));
        if (!some.length) continue;
        for (let k = 0; k < BINS; k++) { let s = 0; for (const c of some) s += c[k]; px[(BINS - 1 - k) * W + x] = colors[Math.round(s / some.length)]; }
      }
      g.putImageData(img, 0, 0);
      p.time[0].textContent = clock(Math.max(0, first) * HOP / RATE); p.time[1].textContent = clock((first + span) * HOP / RATE);
    });
  }
  const drawAll = () => { if (sound && !mic) draw(0, sound.before.length / HOP); };

  // --- The filter: audio goes in piece by piece, as it would in a call ---
  class Cleaner {
    constructor() { this.filter = new NoiseFilter(weights); this.spectra = [new Spectrum(), new Spectrum()]; this.held = new Float32Array(HOP); this.columns = [[], []]; }
    hop(x) { // 256 new samples in; {before, after} out, both 256 samples late
      const after = this.filter.push(x), before = this.held;
      this.held = x.slice();
      this.columns[0].push(this.spectra[0].column(before)); this.columns[1].push(this.spectra[1].column(after));
      return { before, after };
    }
  }
  const pauseLevel = x => { // dB of the quietest tenth
    const e = []; for (let i = 0; i + HOP <= x.length; i += HOP) { let s = 0; for (let k = i; k < i + HOP; k++) s += x[k] * x[k]; e.push(10 * Math.log10(s / HOP + 1e-9)); }
    e.sort((a, b) => a - b); return { quiet: e[Math.floor(e.length / 10)] ?? -90, loud: e[Math.floor(e.length * .9)] ?? -90 };
  };
  function finish(before, after, name, took) {
    sound = { before, after, name };
    const a = pauseLevel(before), b = pauseLevel(after), drop = Math.round(a.quiet - b.quiet), s = before.length / RATE;
    $("result").textContent = a.loud < -70 ? "This recording is almost silent."
      : a.quiet < -58 || a.loud - a.quiet > 40 ? "This recording has almost no background noise, so the two pictures look alike. Try a noisier one."
      : drop >= 6 ? `Between the words, the noise is now ${drop} dB quieter.` : "Little noise was removed. Other people talking in the background is hard for this filter.";
    status(name + (took ? `: ${s.toFixed(0)} seconds cleaned in ${took.toFixed(1)} seconds, ${Math.round(s / took)} times faster than real time.` : `: ${s.toFixed(0)} seconds, cleaned live.`));
    for (const p of panels) p.button.disabled = false;
    $("save").hidden = !saver;
    drawAll();
  }

  async function clean(before, name) {
    stopPlaying(); const mine = ++job;
    sound = null; for (const p of panels) p.button.disabled = true;
    $("save").hidden = true; $("result").textContent = "";
    const n = Math.ceil(before.length / HOP) * HOP, x = new Float32Array(n + HOP), out = new Float32Array(n + HOP), c = new Cleaner();
    x.set(before); levels = c.columns;
    let took = 0;
    for (let i = 0; i < x.length;) {
      const t = performance.now();
      while (i < x.length && performance.now() - t < 60) { out.set(c.hop(x.subarray(i, i + HOP)).after, i); i += HOP; }
      took += performance.now() - t;
      draw(1, n / HOP); status(`Cleaning ${name}: ${Math.round(100 * i / x.length)}%`);
      await new Promise(r => setTimeout(r));
      if (mine !== job) return;
    }
    for (const l of levels) l.shift(); // the first column is the filter's delay
    finish(x.slice(0, before.length), out.slice(DELAY, DELAY + before.length), name, took / 1000);
  }

  async function open(blob, name) {
    endMic(); stopPlaying(); const mine = ++job; status(`Reading ${name}.`);
    try {
      const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
      const data = await new Offline(1, 1, 44100).decodeAudioData(await blob.arrayBuffer());
      if (mine !== job) return;
      if (data.duration > MAX_S) throw new Error("it is longer than 10 minutes");
      const off = new Offline(1, Math.max(1, Math.ceil(data.duration * RATE)), RATE), s = off.createBufferSource();
      s.buffer = data; s.connect(off.destination); s.start();
      const mono = (await off.startRendering()).getChannelData(0);
      if (mine === job) await clean(mono, name);
    } catch (e) {
      if (mine === job) status(`Could not open ${name}: ${e?.message?.startsWith("it is") ? e.message : "this browser cannot read the file. Try WAV, MP3 or M4A"}.`);
    }
  }
  async function sample() {
    try {
      const r = await fetch("windy_voice.wav"); if (!r.ok) throw 0;
      await open(await r.blob(), "Windy voice sample");
    } catch { $("sample").hidden = true; $("credit").hidden = true; status("Upload a recording, or use the microphone."); }
  }

  // --- Playing: both versions run together, only one is heard, so switching keeps the place ---
  function stopPlaying() {
    if (!play) return;
    for (const s of play.sources) { s.onended = null; s.stop(); }
    play = null; showPlaying();
  }
  const position = () => play ? Math.min(play.length, play.from + ctx.currentTime - play.at) : 0;
  function start(which, from = 0) {
    stopPlaying(); const c = audio(), at = c.currentTime + .05, gains = [], sources = [];
    [sound.before, sound.after].forEach((x, i) => {
      const b = c.createBuffer(1, x.length, RATE); b.copyToChannel(x, 0);
      const s = c.createBufferSource(), g = c.createGain(); g.gain.value = i === which ? 1 : 0;
      s.buffer = b; s.connect(g).connect(c.destination); s.start(at, from); gains.push(g); sources.push(s);
    });
    play = { which, at, from, gains, sources, length: sound.before.length / RATE };
    sources[0].onended = () => stopPlaying();
    showPlaying(); requestAnimationFrame(move);
  }
  function choose(which) {
    if (!play) return start(which);
    if (play.which === which) return stopPlaying();
    play.which = which; play.gains.forEach((g, i) => g.gain.setTargetAtTime(i === which ? 1 : 0, ctx.currentTime, .01)); showPlaying();
  }
  function showPlaying() {
    panels.forEach((p, i) => {
      const on = play?.which === i; p.box.classList.toggle("playing", on);
      p.button.textContent = on ? "Stop" : `Play ${i ? "clean" : "noisy"} voice`; p.line.style.display = play ? "block" : "none";
    });
  }
  function move() { if (!play) return; for (const p of panels) p.line.style.left = 100 * Math.max(0, position()) / play.length + "%"; requestAnimationFrame(move); }

  // --- Microphone: cleaned while you speak ---
  async function startMic() {
    stopPlaying(); const mine = ++job; status("Asking for the microphone.");
    let stream, c;
    try {
      // the browser's own clean-up is off, so the noise really reaches the filter
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      if (mine !== job) { stream.getTracks().forEach(t => t.stop()); return; }
      c = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: RATE });
      const source = c.createMediaStreamSource(stream), node = c.createScriptProcessor(512, 1, 1), cleaner = new Cleaner(), got = [[], []];
      node.onaudioprocess = e => {
        const x = e.inputBuffer.getChannelData(0), y = e.outputBuffer.getChannelData(0), hear = $("hear").checked;
        for (let i = 0; i < x.length; i += HOP) {
          const { before, after } = cleaner.hop(x.subarray(i, i + HOP));
          got[0].push(before); got[1].push(after); if (hear) y.set(after, i);
        }
        if (got[0].length * HOP > MAX_S * RATE) endMic();
      };
      source.connect(node); node.connect(c.destination); await c.resume();
      sound = null; levels = cleaner.columns; for (const p of panels) p.button.disabled = true;
      $("save").hidden = true; $("result").textContent = "";
      mic = { stream, c, node, got }; $("mic").textContent = "Stop microphone"; $("mic").classList.add("main");
      status("Microphone on. Speak with some noise around you, then stop to hear the noisy and the clean voice.");
      requestAnimationFrame(follow);
    } catch (e) {
      stream?.getTracks().forEach(t => t.stop()); c?.close();
      status(e?.name === "NotFoundError" ? "No microphone was found."
        : e?.name === "NotAllowedError" ? "The microphone was not allowed. If you just allowed it, press Use microphone again. You can also upload a recording."
        : "The microphone does not work in this browser. Try Chrome or Safari, or upload a recording.");
      drawAll();
    }
  }
  function follow() { if (!mic) return; const n = levels[0].length, span = VIEW_S * RATE / HOP; draw(Math.max(0, n - span), span); requestAnimationFrame(follow); }
  function endMic(show = false) {
    if (!mic) return;
    const { stream, c, node, got } = mic; mic = null; node.onaudioprocess = null;
    stream.getTracks().forEach(t => t.stop()); c.close(); $("mic").textContent = "Use microphone"; $("mic").classList.remove("main");
    if (!show || got[0].length < 20) { status("Nothing was recorded."); return; }
    const [a, b] = got.map(h => { const x = new Float32Array(h.length * HOP); h.forEach((v, i) => x.set(v, i * HOP)); return x; });
    finish(a, b, "Microphone");
  }

  // --- Download ---
  function wav(x) {
    const d = new DataView(new ArrayBuffer(44 + 2 * x.length)), put = (o, s) => [...s].forEach((c, i) => d.setUint8(o + i, c.charCodeAt(0)));
    put(0, "RIFF"); d.setUint32(4, 36 + 2 * x.length, true); put(8, "WAVEfmt "); d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true);
    d.setUint32(24, RATE, true); d.setUint32(28, 2 * RATE, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true); put(36, "data"); d.setUint32(40, 2 * x.length, true);
    x.forEach((v, i) => d.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(v * 32768))), true));
    return new Blob([d], { type: "audio/wav" });
  }
  let saver = async (filename, data) => { const a = document.createElement("a"); a.href = URL.createObjectURL(data); a.download = filename; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 9999); };
  // A host page that saves files its own way passes a function here, or null for no download button.
  globalThis.setSaver = f => { saver = f; $("save").hidden = !f || !sound; };

  $("file").addEventListener("change", e => { const f = e.target.files[0]; e.target.value = ""; if (f) open(f, f.name); });
  $("sample").addEventListener("click", sample);
  $("mic").addEventListener("click", () => mic ? endMic(true) : startMic());
  $("save").addEventListener("click", async () => { try { await saver(sound.name.replace(/\.[^.]*$/, "").replace(/[^\w-]+/g, "_") + "_clean.wav", wav(sound.after)); } catch { status("The file was not saved."); } });
  panels.forEach((p, i) => {
    p.button.addEventListener("click", () => choose(i));
    p.canvas.addEventListener("click", e => { if (sound) start(i, e.offsetX / p.canvas.clientWidth * sound.before.length / RATE * .999); });
  });
  for (const t of ["dragover", "dragleave", "drop"]) addEventListener(t, e => { e.preventDefault(); $("in").classList.toggle("over", t === "dragover"); if (t === "drop" && e.dataTransfer.files[0]) open(e.dataTransfer.files[0], e.dataTransfer.files[0].name); });
  let resize; addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(drawAll, 150); });
  draw(0, 500); sample();
}
