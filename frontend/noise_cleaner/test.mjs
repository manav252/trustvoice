// node frontend/noise_cleaner/test.mjs : the output must match the official streaming model's.
import { readFileSync } from "node:fs";
await import("./gtcrn.js"); await import("./weights.js");
const { NoiseFilter, decodeWeights } = globalThis.Gtcrn;
const b = readFileSync(new URL("../../android/sound/src/test/resources/gtcrn_reference.bin", import.meta.url));
const all = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), n = all.length / 2;
const x = all.subarray(0, n), want = all.subarray(n), f = new NoiseFilter(decodeWeights(globalThis.GTCRN_WEIGHTS));
const got = new Float32Array(n); let o = 0; const t = performance.now();
for (let i = 0; i < n; i += 700) { const y = f.push(x.subarray(i, i + 700)); got.set(y, o); o += y.length; }
const ms = (performance.now() - t) / (n / 256); let worst = 0, peak = 0;
for (let i = 0; i < o; i++) { worst = Math.max(worst, Math.abs(got[i] - want[i])); peak = Math.max(peak, Math.abs(want[i])); }
console.log(`largest difference ${worst.toExponential(1)} (peak ${peak.toFixed(2)}), ${ms.toFixed(2)} ms per 16 ms of audio`);
if (!(worst < 1e-5) || o < n - 256) process.exit(1);
