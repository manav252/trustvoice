// Scam-phrase check on the other person's speech, on this device.
//
// Small speech recognisers (Vosk: vosk-model-small-hi-0.22 for Hindi and Hinglish,
// vosk-model-small-en-in-0.4 for Indian English, both Apache-2.0) run in workers in this browser. Its text is matched against the fixed scam phrase lists in logic.js and then
// dropped: only the last few seconds are held in memory to match phrases that span two results,
// nothing is stored, shown or sent. The user sees which scam categories matched.
import { matchScam } from "./logic.js";

// Two small recognisers on the same audio: Hindi (also writes Hinglish, as Devanagari) and Indian
// English. Each keeps its own short text window; their matches are merged.
export const LANGS = [
  { id: "hi", label: "Hindi", url: "/phone/model/vosk-model-small-hi-0.22.tar.gz" },
  { id: "en", label: "English", url: "/phone/model/vosk-model-small-en-in-0.4.tar.gz" },
];
const models = new Map();

async function loadScript(src) {
  if (window.Vosk) return;
  await new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(s);
  });
}

// Resolves to the model, or null if this model is not installed on the server.
export function loadSpeechModel(lang) {
  if (!models.has(lang.id)) {
    const p = (async () => {
      const head = await fetch(lang.url, { method: "HEAD" });
      if (!head.ok) return null;
      await loadScript("/phone/vendor/vosk.js");
      return window.Vosk.createModel(lang.url, -1);
    })();
    p.catch(() => models.delete(lang.id));
    models.set(lang.id, p);
  }
  return models.get(lang.id);
}

// onUpdate receives {state: "loading"|"listening"|"match"|"error", level, categories, reasons, error}.
// context: {callerIsContact, callerSeries} for the call-context rule in matchScam.
// onHeard(lang, text), if set, gets the current text window: only for the "show what it hears"
// testing switch; the text is shown live and never stored.
export class ScamSpeechCheck {
  constructor(onUpdate, context) {
    this.onUpdate = onUpdate;
    this.context = { isCall: true, ...context };
    this.stopped = false;
    this.recs = [];
    this.windows = new Map(); // lang -> {recent: [last final results], partial}
    this.best = null;         // strongest match so far in this call, across languages
  }

  async start(capture) {
    this.onUpdate({ state: "loading" });
    const loaded = await Promise.all(LANGS.map((l) => loadSpeechModel(l).then((m) => [l, m], (e) => [l, null, e])));
    if (this.stopped) return;
    const ready = loaded.filter(([, m]) => m);
    if (!ready.length) {
      this.onUpdate({ state: "error", error: "Speech models not installed on the server (run scripts/fetch_vosk_model.sh)" });
      return;
    }
    for (const [lang, model] of ready) {
      const rec = new model.KaldiRecognizer(16000);
      this.windows.set(lang.id, { recent: [], partial: "" });
      rec.on("result", (m) => this.onText(lang.id, m.result && m.result.text, true));
      rec.on("partialresult", (m) => this.onText(lang.id, m.result && m.result.partial, false));
      this.recs.push(rec);
    }
    this.unsub = capture.subscribe((x) => {
      if (this.stopped) return;
      for (const rec of this.recs) rec.acceptWaveformFloat(x, 16000);
    });
    this.onUpdate({ state: "listening", languages: ready.map(([l]) => l.label) });
  }

  onText(lang, text, final) {
    if (this.stopped) return;
    const w = this.windows.get(lang);
    if (final) {
      if (text) w.recent.push(text);
      if (w.recent.length > 2) w.recent.shift();
      w.partial = "";
    } else {
      w.partial = text || "";
    }
    const heard = [...w.recent, w.partial].join(" ");
    if (this.onHeard) this.onHeard(lang, heard);
    const r = matchScam(heard, this.context);
    if (r.level === "none") return;
    const rank = { low: 1, high: 2 };
    const merged = new Set([...(this.best ? this.best.categories : []), ...r.categories]);
    const level = !this.best || rank[r.level] > rank[this.best.level] ? r.level : this.best.level;
    const reasons = [...new Set([...(this.best ? this.best.reasons : []), ...r.reasons])];
    const changed = !this.best || level !== this.best.level || merged.size !== this.best.categories.length;
    this.best = { level, categories: [...merged], reasons };
    if (changed) this.onUpdate({ state: "match", ...this.best });
  }

  stop() {
    this.stopped = true;
    this.unsub && this.unsub();
    for (const rec of this.recs) { try { rec.remove(); } catch {} }
    this.recs = []; this.windows.clear();
  }
}
