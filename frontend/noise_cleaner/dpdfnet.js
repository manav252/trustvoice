// The strong noise filter: DPDFNet (Ceva, Apache-2.0; arXiv 2512.16420), variant dpdfnet4, 2.8M
// parameters, 16 kHz, made for live sound. It runs in ONNX Runtime Web (MIT) inside the browser.
// scripts/noise_cleaner_web.py downloads the model and the runtime into vendor/.
// Audio comes out DELAY samples (40 ms) later, plus one 20 ms window.
"use strict";
(() => {
  const WIN = 320, HOP = 160, BINS = 161, DELAY = 640, STATE = 52592;
  const ERB = [-60, -60.96774, -61.93548, -62.90322, -63.87097, -64.83871, -65.80645, -66.77419, -67.74194, -68.70968, -69.67742, -70.64516, -71.6129, -72.58064, -73.54839, -74.51613, -75.48387, -76.45161, -77.41936, -78.3871, -79.35484, -80.32258, -81.29032, -82.25806, -83.22581, -84.19355, -85.16129, -86.12903, -87.09677, -88.06451, -89.03226, -90];
  const SPEC = [0.001, 0.0009905264, 0.0009810526, 0.000971579, 0.0009621053, 0.0009526316, 0.0009431579, 0.0009336842, 0.0009242106, 0.0009147369, 0.0009052632, 0.0008957895, 0.0008863158, 0.0008768422, 0.0008673685, 0.0008578948, 0.0008484211, 0.0008389474, 0.0008294737, 0.0008200001, 0.0008105264, 0.0008010527, 0.000791579, 0.0007821053, 0.0007726316, 0.000763158, 0.0007536843, 0.0007442106, 0.0007347369, 0.0007252632, 0.0007157895, 0.0007063159, 0.0006968422, 0.0006873684, 0.0006778948, 0.0006684211, 0.0006589474, 0.0006494737, 0.00064, 0.0006305263, 0.0006210527, 0.000611579, 0.0006021053, 0.0005926316, 0.0005831579, 0.0005736842, 0.0005642106, 0.0005547369, 0.0005452632, 0.0005357895, 0.0005263158, 0.0005168421, 0.0005073685, 0.0004978948, 0.0004884211, 0.0004789474, 0.0004694737, 0.0004600001, 0.0004505264, 0.0004410527, 0.000431579, 0.0004221053, 0.0004126316, 0.000403158, 0.0003936843, 0.0003842106, 0.0003747369, 0.0003652632, 0.0003557895, 0.0003463158, 0.0003368421, 0.0003273684, 0.0003178948, 0.0003084211, 0.0002989474, 0.0002894737, 0.00028, 0.0002705263, 0.0002610527, 0.000251579, 0.0002421053, 0.0002326316, 0.0002231579, 0.0002136843, 0.0002042106, 0.0001947369, 0.0001852632, 0.0001757895, 0.0001663158, 0.0001568422, 0.0001473685, 0.0001378948, 0.0001284211, 0.0001189474, 0.0001094737, 0.0001000001];
  const FILES = { runtime: ["vendor/ort-wasm-simd-threaded.wasm", 11210254], model: ["vendor/dpdfnet4.onnx", 11633337] };
  // Direct transform tables: 320 is not a power of two, and 161 x 320 products are cheap here.
  const cos = new Float32Array(WIN), sin = new Float32Array(WIN), win = new Float32Array(WIN);
  for (let i = 0; i < WIN; i++) {
    cos[i] = Math.cos(2 * Math.PI * i / WIN); sin[i] = Math.sin(2 * Math.PI * i / WIN);
    win[i] = Math.sin(.5 * Math.PI * Math.sin(.5 * Math.PI * (i + .5) / HOP) ** 2);
  }
  async function bytes([url, size], report) {
    const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status);
    const parts = [], reader = r.body.getReader(); let n = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; report(value.length); }
    if (n !== size) throw new Error(url + " is incomplete");
    const all = new Uint8Array(n); let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
    return all;
  }
  let session = null;
  // Loads once; progress(0..1) is called while downloading.
  async function load(progress) {
    const total = FILES.runtime[1] + FILES.model[1]; let got = 0;
    const report = n => { got += n; progress(got / total); };
    const [wasm, model] = await Promise.all([bytes(FILES.runtime, report), bytes(FILES.model, report)]);
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm.buffer; ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
    session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  }
  class StrongFilter {
    constructor() {
      this.state = new Float32Array(STATE); this.state.set(ERB); this.state.set(SPEC, ERB.length);
      this.buf = new Float32Array(WIN); this.filled = 0; this.tail = new Float32Array(HOP);
    }
    // One call at a time. Gives back whole hops as soon as they are ready.
    async push(x) {
      const done = [];
      for (let i = 0; i < x.length;) {
        const n = Math.min(WIN - this.filled, x.length - i);
        this.buf.set(x.subarray(i, i + n), this.filled); this.filled += n; i += n;
        if (this.filled === WIN) { done.push(await this.frame()); this.buf.copyWithin(0, HOP); this.filled = HOP; }
      }
      const out = new Float32Array(done.length * HOP); done.forEach((d, i) => out.set(d, i * HOP)); return out;
    }
    async frame() {
      const spec = new Float32Array(2 * BINS), w = this.buf.map((v, i) => v * win[i]);
      for (let k = 0; k < BINS; k++) {
        let r = 0, m = 0; for (let i = 0, a = 0; i < WIN; i++) { r += w[i] * cos[a]; m -= w[i] * sin[a]; a += k; if (a >= WIN) a -= WIN; }
        spec[2 * k] = r; spec[2 * k + 1] = m;
      }
      const res = await session.run({ spec: new ort.Tensor("float32", spec, [1, 1, BINS, 2]), state_in: new ort.Tensor("float32", this.state, [STATE]) });
      this.state = res.state_out.data; const e = res.spec_e.data, out = new Float32Array(HOP);
      for (let i = 0; i < WIN; i++) {
        let s = e[0] + (i & 1 ? -1 : 1) * e[2 * (BINS - 1)];
        for (let k = 1, a = i; k < BINS - 1; k++) { s += 2 * (e[2 * k] * cos[a] - e[2 * k + 1] * sin[a]); a += i; if (a >= WIN) a -= WIN; }
        s = s / WIN * win[i];
        if (i < HOP) out[i] = this.tail[i] + s; else this.tail[i - HOP] = s;
      }
      return out;
    }
  }
  globalThis.Strong = { load, StrongFilter, DELAY };
})();
