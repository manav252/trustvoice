// Scam-phrase check on the other person's speech, on this device.
//
// A small Hindi speech recogniser (Vosk, vosk-model-small-hi-0.22, Apache-2.0) runs in a worker in
// this browser. Its text is matched against the fixed scam phrase lists in logic.js and then
// dropped: only the last few seconds are held in memory to match phrases that span two results,
// nothing is stored, shown or sent. The user sees which scam categories matched.
import { matchScam } from "./logic.js";

let modelPromise = null;
const MODEL_URL = "/phone/model/vosk-model-small-hi-0.22.tar.gz";

async function loadScript(src) {
  if (window.Vosk) return;
  await new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(s);
  });
}

export function loadSpeechModel() {
  modelPromise ??= (async () => {
    const head = await fetch(MODEL_URL, { method: "HEAD" });
    if (!head.ok) throw new Error("Hindi speech model not installed on the server (run scripts/fetch_vosk_model.sh)");
    await loadScript("/phone/vendor/vosk.js");
    return window.Vosk.createModel(MODEL_URL, -1);
  })();
  modelPromise.catch(() => { modelPromise = null; });
  return modelPromise;
}

// onUpdate receives {state: "loading"|"listening"|"match"|"error", level, categories, reasons, error}.
// context: {callerIsContact, callerSeries} for the call-context rule in matchScam.
export class ScamSpeechCheck {
  constructor(onUpdate, context) {
    this.onUpdate = onUpdate;
    this.context = { isCall: true, ...context };
    this.stopped = false;
    this.recent = [];       // last final results (text), at most RECENT_RESULTS
    this.partial = "";
    this.best = null;       // strongest match so far in this call
  }

  async start(capture) {
    this.onUpdate({ state: "loading" });
    let model;
    try { model = await loadSpeechModel(); } catch (e) { this.onUpdate({ state: "error", error: e.message }); return; }
    if (this.stopped) return;
    this.rec = new model.KaldiRecognizer(16000);
    this.rec.on("result", (m) => this.onText(m.result && m.result.text, true));
    this.rec.on("partialresult", (m) => this.onText(m.result && m.result.partial, false));
    this.unsub = capture.subscribe((x) => { if (!this.stopped) this.rec.acceptWaveformFloat(x, 16000); });
    this.onUpdate({ state: "listening" });
  }

  onText(text, final) {
    if (this.stopped) return;
    if (final) {
      if (text) this.recent.push(text);
      if (this.recent.length > 2) this.recent.shift();
      this.partial = "";
    } else {
      this.partial = text || "";
    }
    const window = [...this.recent, this.partial].join(" ");
    const r = matchScam(window, this.context);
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
    try { this.rec && this.rec.remove(); } catch {}
    this.recent = []; this.partial = "";
  }
}
