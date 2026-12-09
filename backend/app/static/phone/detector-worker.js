// Runs the aasist5 ONNX model in the browser (ONNX Runtime Web, WebAssembly). Audio never leaves
// this worker: it receives 16 kHz windows and returns one score per window.
importScripts("/phone/vendor/ort.wasm.min.js");
ort.env.wasm.wasmPaths = "/phone/vendor/";
// Several threads when the page is cross-origin isolated (the server sends the headers), else one.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let session = null;
let win = 64600;

function pad(x, len) {
  if (x.length >= len) return x.subarray(0, len);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = x[i % x.length];
  return out;
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "init") {
      win = m.window;
      session = await ort.InferenceSession.create(m.modelUrl, { executionProviders: ["wasm"] });
      postMessage({ type: "ready", threads: ort.env.wasm.numThreads });
    } else if (m.type === "score") {
      const x = pad(m.samples, win);
      const t0 = performance.now();
      const out = await session.run({ audio: new ort.Tensor("float32", x, [1, win]) });
      postMessage({ type: "score", id: m.id, score: out.score.data[0], ms: performance.now() - t0 });
    }
  } catch (err) {
    postMessage({ type: "error", id: m.id, error: String(err && err.message || err) });
  }
};
