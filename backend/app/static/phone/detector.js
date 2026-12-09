// AI-voice check on the device. Model: aasist5 exported to ONNX (scripts/export_aasist5_onnx.py),
// scored in a worker. Live calls use the research code's live rule (mean of the last 5 window
// scores, research/inference/streaming.py); recordings use the file rule (median of all windows).
import { analysisWindows, median, voiceVote } from "./logic.js";

let metaPromise = null;
let worker = null, ready = null, nextId = 1;
const pending = new Map();

export function loadMeta() {
  metaPromise ??= fetch("/phone/model/meta.json").then((r) => {
    if (!r.ok) throw new Error("AI-voice model not installed on the server (run scripts/export_aasist5_onnx.py)");
    return r.json();
  });
  return metaPromise;
}

async function getWorker() {
  if (ready) return ready;
  ready = (async () => {
    const meta = await loadMeta();
    worker = new Worker("/phone/detector-worker.js");
    worker.onmessage = (e) => {
      const m = e.data;
      if (m.type === "score" || m.type === "error") {
        const p = pending.get(m.id);
        pending.delete(m.id);
        if (p) m.type === "score" ? p.resolve(m) : p.reject(new Error(m.error));
      }
    };
    await new Promise((resolve, reject) => {
      const h = (e) => {
        if (e.data.type === "ready") { worker.removeEventListener("message", h); resolve(); }
        if (e.data.type === "error") { worker.removeEventListener("message", h); reject(new Error(e.data.error)); }
      };
      worker.addEventListener("message", h);
      worker.postMessage({ type: "init", modelUrl: "/phone/model/aasist5.onnx", window: meta.window });
    });
    return meta;
  })();
  ready.catch(() => { ready = null; });
  return ready;
}

function score(samples) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ type: "score", id, samples }, [samples.buffer]);
  });
}

// Share of 20 ms frames above -45 dBFS: a simple speech gate so that silence before the other
// person speaks is not scored. Product heuristic, not tuned.
export function activeShare(x, sr = 16000) {
  const f = Math.round(sr * 0.02);
  let active = 0, frames = 0;
  for (let i = 0; i + f <= x.length; i += f) {
    let e = 0;
    for (let j = i; j < i + f; j++) e += x[j] * x[j];
    frames++;
    if (10 * Math.log10(e / f + 1e-12) > -45) active++;
  }
  return frames ? active / frames : 0;
}

// Windowed-sinc resampler for browsers that will not run an AudioContext at 16 kHz on a live stream.
class Resampler {
  constructor(from, to) {
    this.r = from / to; this.pos = 0; this.hist = new Float32Array(0);
    this.half = 16; this.cut = Math.min(1, to / from) * 0.95;
  }
  push(x) {
    const buf = new Float32Array(this.hist.length + x.length);
    buf.set(this.hist); buf.set(x, this.hist.length);
    const out = [];
    const h = this.half;
    while (this.pos + h < buf.length) {
      const c = this.pos, i0 = Math.floor(c);
      let acc = 0, wsum = 0;
      for (let k = i0 - h + 1; k <= i0 + h; k++) {
        if (k < 0) continue;
        const t = (c - k) * this.cut;
        const sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
        const w = 0.5 + 0.5 * Math.cos(Math.PI * (c - k) / (h + 1));
        acc += buf[k] * sinc * w; wsum += sinc * w;
      }
      out.push(wsum ? acc / wsum : 0);
      this.pos += this.r;
    }
    const drop = Math.max(0, Math.floor(this.pos) - h);
    this.hist = buf.slice(drop);
    this.pos -= drop;
    return Float32Array.from(out);
  }
}

export const RECENT = 5;
export const MIN_ACTIVE = 0.25;

// 16 kHz mono capture of a MediaStream (the other person's call audio), shared by the AI-voice
// check and the scam-phrase check. Chunks go to subscribers in memory only.
export class Capture16k {
  constructor() { this.subs = new Set(); }

  async start(stream) {
    let ctx;
    try {
      ctx = new AudioContext({ sampleRate: 16000 });
      await ctx.audioWorklet.addModule("/phone/capture-worklet.js");
      this.src = ctx.createMediaStreamSource(stream);
    } catch (e) {
      // Some browsers refuse to mix sample rates: capture at the native rate and resample here.
      if (ctx) ctx.close();
      ctx = new AudioContext();
      await ctx.audioWorklet.addModule("/phone/capture-worklet.js");
      this.src = ctx.createMediaStreamSource(stream);
    }
    this.ctx = ctx;
    this.resampler = ctx.sampleRate === 16000 ? null : new Resampler(ctx.sampleRate, 16000);
    this.node = new AudioWorkletNode(ctx, "capture");
    const sink = ctx.createGain(); sink.gain.value = 0;  // keep the graph running, play nothing
    this.src.connect(this.node); this.node.connect(sink); sink.connect(ctx.destination);
    this.node.port.onmessage = (e) => {
      const x = this.resampler ? this.resampler.push(e.data) : e.data;
      for (const f of this.subs) f(x);
    };
  }

  subscribe(f) { this.subs.add(f); return () => this.subs.delete(f); }

  stop() {
    this.subs.clear();
    try { this.src && this.src.disconnect(); this.node && this.node.disconnect(); this.ctx && this.ctx.close(); } catch {}
  }
}

// Live AI-voice check on a Capture16k. onUpdate receives
// {state, seconds, windows, vote, chanceReal, llr, ms, error}.
export class LiveVoiceCheck {
  constructor(onUpdate) { this.onUpdate = onUpdate; this.stopped = false; }

  async start(capture) {
    let meta;
    try { meta = await getWorker(); } catch (e) { this.onUpdate({ state: "error", error: e.message }); return; }
    if (this.stopped) return;
    this.meta = meta;
    this.cal = meta.calibration.wideband;  // WebRTC calls carry wideband (Opus) audio
    this.win = meta.window; this.hop = meta.hop;
    this.buf = new Float32Array(16000 * 60); this.n = 0; this.next = this.win;
    this.scores = []; this.busy = false; this.heard = 0;
    this.unsub = capture.subscribe((x) => this.feed(x));
    this.onUpdate({ state: "listening", seconds: 0, windows: 0 });
  }

  feed(x) {
    if (this.stopped) return;
    if (this.n + x.length > this.buf.length) {  // keep the last 30 s only
      const keep = 16000 * 30, shift = this.n - keep;
      this.buf.copyWithin(0, shift, this.n); this.n = keep; this.next -= shift;
    }
    this.buf.set(x, this.n); this.n += x.length; this.heard += x.length;
    this.pump();
  }

  async pump() {
    if (this.busy || this.n < this.next) return;
    this.busy = true;
    while (!this.stopped && this.n >= this.next) {
      const w = this.buf.slice(this.next - this.win, this.next);
      this.next += this.hop;
      if (activeShare(w) < MIN_ACTIVE) {
        this.onUpdate({ state: this.scores.length ? "result" : "waiting", seconds: this.heard / 16000, ...this.summary() });
        continue;
      }
      try {
        const r = await score(w);
        this.scores.push(r.score); this.lastMs = r.ms;
      } catch (e) { this.onUpdate({ state: "error", error: e.message }); break; }
      this.onUpdate({ state: "result", seconds: this.heard / 16000, ...this.summary() });
    }
    this.busy = false;
  }

  summary() {
    if (!this.scores.length) return { windows: 0 };
    const recent = this.scores.slice(-RECENT);
    const s = recent.reduce((a, b) => a + b, 0) / recent.length;
    return { windows: this.scores.length, score: s, ms: this.lastMs, ...voiceVote(this.cal, s) };
  }

  stop() { this.stopped = true; this.unsub && this.unsub(); }
}

// Whole-recording check: decode at 16 kHz in the browser, windows as in the research analyser.
export async function checkRecording(arrayBuffer, onProgress = () => {}) {
  const meta = await getWorker();
  // Decode straight to 16 kHz (no resampling for 16 kHz files), then average the channels.
  const decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(arrayBuffer.slice(0));
  const x = new Float32Array(decoded.length);
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const ch = decoded.getChannelData(c);
    for (let i = 0; i < x.length; i++) x[i] += ch[i] / decoded.numberOfChannels;
  }
  const bounds = analysisWindows(x.length, meta.window, meta.hop);
  const scores = [];
  for (let i = 0; i < bounds.length; i++) {
    const [a, b] = bounds[i];
    scores.push((await score(x.slice(a, b))).score);
    onProgress((i + 1) / bounds.length);
  }
  const s = median(scores);
  return { seconds: x.length / 16000, windows: scores, score: s, ...voiceVote(meta.calibration.wideband, s), meta };
}
