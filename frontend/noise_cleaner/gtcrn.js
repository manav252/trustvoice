// Real-time noise reduction for 16 kHz speech, in plain JavaScript.
// GTCRN (Rong et al., ICASSP 2024; code and weights MIT, trained on DNS3). A port of
// android/sound/.../NoiseFilter.kt, with the same weight file; test.mjs holds it to the official model.
// Audio goes in blocks of any length and comes out DELAY samples later.
"use strict";
(() => {
  const HOP = 256, DELAY = 256, N = 512, BINS = 257, F = 33;
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const sum = (a, b) => { const y = new Float32Array(a.length); for (let i = 0; i < y.length; i++) y[i] = a[i] + b[i]; return y; };

  // Each band together with its two neighbours: c channels become 3 x c.
  function neighbours(x, c, f) {
    const y = new Float32Array(3 * c * f);
    for (let i = 0; i < c; i++) {
      const row = x.subarray(i * f, (i + 1) * f);
      y.set(row.subarray(0, f - 1), 3 * i * f + 1);
      y.set(row, (3 * i + 1) * f);
      y.set(row.subarray(1), (3 * i + 2) * f);
    }
    return y;
  }

  class Fft {
    constructor(n) {
      this.n = n; this.c = new Float64Array(n / 2); this.s = new Float64Array(n / 2); this.rev = new Int32Array(n);
      for (let i = 0; i < n / 2; i++) { this.c[i] = Math.cos(2 * Math.PI * i / n); this.s[i] = Math.sin(2 * Math.PI * i / n); }
      for (let i = 1; i < n; i++) this.rev[i] = (this.rev[i >> 1] >> 1) | (i & 1 ? n >> 1 : 0);
    }
    run(re, im) {
      const { n, c, s, rev } = this;
      for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
      }
      for (let len = 2; len <= n; len *= 2) {
        const half = len / 2, step = n / len;
        for (let start = 0; start < n; start += len) for (let k = 0; k < half; k++) {
          const p = start + k, q = p + half, wr = c[k * step], wi = -s[k * step];
          const xr = re[q] * wr - im[q] * wi, xi = re[q] * wi + im[q] * wr;
          re[q] = re[p] - xr; im[q] = im[p] - xi; re[p] += xr; im[p] += xi;
        }
      }
    }
  }

  // Kernel 5, stride 2 along frequency, then PReLU.
  class FreqConv {
    constructor(take, inC, outC, groups) {
      Object.assign(this, { inC, outC, groups }); this.k = take(outC * inC / groups * 5); this.b = take(outC); this.a = take(1)[0];
    }
    run(x, f) {
      const { inC, outC, groups, k, b, a } = this, fo = (f + 1) / 2, y = new Float32Array(outC * fo), gi = inC / groups;
      for (let o = 0; o < outC; o++) {
        const first = Math.floor(o / (outC / groups)) * gi;
        for (let j = 0; j < fo; j++) {
          let s = b[o];
          for (let i = 0; i < gi; i++) for (let q = 0; q < 5; q++) {
            const p = 2 * j + q - 2;
            if (p >= 0 && p < f) s += k[(o * gi + i) * 5 + q] * x[(first + i) * f + p];
          }
          y[o * fo + j] = s < 0 ? a * s : s;
        }
      }
      return y;
    }
  }

  // Transposed kernel 5, stride 2 along frequency, then PReLU, or tanh in the last layer.
  class FreqDeconv {
    constructor(take, inC, outC, groups, last) {
      Object.assign(this, { inC, outC, groups, last }); this.k = take(inC * outC / groups * 5); this.b = take(outC); this.a = last ? 0 : take(1)[0];
    }
    run(x, f) {
      const { inC, outC, groups, last, k, b, a } = this, fo = 2 * f - 1, go = outC / groups, y = new Float32Array(outC * fo);
      for (let o = 0; o < outC; o++) y.fill(b[o], o * fo, (o + 1) * fo);
      for (let i = 0; i < inC; i++) {
        const first = Math.floor(i / (inC / groups)) * go;
        for (let o = 0; o < go; o++) for (let j = 0; j < f; j++) {
          const v = x[i * f + j];
          for (let q = 0; q < 5; q++) {
            const p = 2 * j + q - 2;
            if (p >= 0 && p < fo) y[(first + o) * fo + p] += k[(i * go + o) * 5 + q] * v;
          }
        }
      }
      for (let i = 0; i < y.length; i++) y[i] = last ? Math.tanh(y[i]) : y[i] < 0 ? a * y[i] : y[i];
      return y;
    }
  }

  class Gru {
    constructor(take, nx, nh) {
      this.nx = nx; this.nh = nh;
      this.wx = take(3 * nh * nx); this.wh = take(3 * nh * nh); this.bx = take(3 * nh); this.bh = take(3 * nh);
      this.a = new Float32Array(3 * nh); this.b = new Float32Array(3 * nh);
    }
    // Reads nx inputs at xAt, updates the nh states at hAt.
    step(x, xAt, h, hAt) {
      const { nx, nh, wx, wh, bx, bh, a, b } = this;
      for (let i = 0; i < 3 * nh; i++) {
        let s = bx[i];
        for (let j = 0; j < nx; j++) s += wx[i * nx + j] * x[xAt + j];
        a[i] = s; s = bh[i];
        for (let j = 0; j < nh; j++) s += wh[i * nh + j] * h[hAt + j];
        b[i] = s;
      }
      for (let i = 0; i < nh; i++) {
        const reset = sigmoid(a[i] + b[i]), keep = sigmoid(a[nh + i] + b[nh + i]);
        h[hAt + i] = (1 - keep) * Math.tanh(a[2 * nh + i] + reset * b[2 * nh + i]) + keep * h[hAt + i];
      }
    }
  }

  function pointwise(x, inC, k, b, y, outC) {
    for (let o = 0; o < outC; o++) {
      y.fill(b[o], o * F, (o + 1) * F);
      for (let i = 0; i < inC; i++) { const v = k[o * inC + i]; for (let f = 0; f < F; f++) y[o * F + f] += v * x[i * F + f]; }
    }
  }

  // Grouped temporal convolution block on 16 channels x 33 bands, with its own history.
  class Block {
    constructor(take, dilation) {
      this.dilation = dilation;
      this.p1 = take(16 * 24); this.b1 = take(16); this.a1 = take(1)[0];
      this.d = take(16 * 9); this.bd = take(16); this.ad = take(1)[0];
      this.p2 = take(8 * 16); this.b2 = take(8);
      this.gru = new Gru(take, 8, 16); this.fc = take(8 * 16); this.bf = take(8);
      this.past = Array.from({ length: 2 * dilation + 1 }, () => new Float32Array(16 * F)); this.now = 0; this.h = new Float32Array(16);
    }
    run(x) {
      const { past, d, bd, ad, a1, fc, bf, h, dilation } = this, cur = past[this.now];
      pointwise(neighbours(x, 8, F), 24, this.p1, this.b1, cur, 16);
      for (let i = 0; i < cur.length; i++) if (cur[i] < 0) cur[i] *= a1;
      const rows = [2, 1, 0].map(t => past[(this.now + past.length - t * dilation) % past.length]), y = new Float32Array(16 * F);
      for (let c = 0; c < 16; c++) for (let f = 0; f < F; f++) {
        let s = bd[c];
        for (let t = 0; t < 3; t++) for (let q = 0; q < 3; q++) { const p = f + q - 1; if (p >= 0 && p < F) s += d[c * 9 + t * 3 + q] * rows[t][c * F + p]; }
        y[c * F + f] = s < 0 ? ad * s : s;
      }
      this.now = (this.now + 1) % past.length;
      const z = new Float32Array(8 * F); pointwise(y, 16, this.p2, this.b2, z, 8);
      const energy = new Float32Array(8);
      for (let c = 0; c < 8; c++) { let s = 0; for (let f = 0; f < F; f++) s += z[c * F + f] ** 2; energy[c] = s / F; }
      this.gru.step(energy, 0, h, 0);
      const out = new Float32Array(16 * F);
      for (let c = 0; c < 8; c++) {
        let s = bf[c]; for (let i = 0; i < 16; i++) s += fc[c * 16 + i] * h[i];
        const g = sigmoid(s);
        for (let f = 0; f < F; f++) { out[2 * c * F + f] = z[c * F + f] * g; out[(2 * c + 1) * F + f] = x[(8 + c) * F + f]; }
      }
      return out;
    }
  }

  // Recurrent layers across the bands (both directions), then along time for each band.
  class DualPath {
    constructor(take) {
      const add = () => [take(256), take(16), take(F * 16), take(F * 16)];
      this.intra = [0, 1, 2, 3].map(() => new Gru(take, 8, 4)); this.add1 = add();
      this.inter = [0, 1].map(() => new Gru(take, 8, 8)); this.add2 = add();
      this.h = new Float32Array(F * 16);
    }
    run(x) {
      const v = new Float32Array(F * 16), r = new Float32Array(F * 16), { intra, inter, h } = this;
      for (let f = 0; f < F; f++) for (let c = 0; c < 16; c++) v[f * 16 + c] = x[c * F + f];
      for (let g = 0; g < 2; g++) {
        const s = new Float32Array(4);
        for (let f = 0; f < F; f++) { intra[2 * g].step(v, f * 16 + 8 * g, s, 0); r.set(s, f * 16 + 8 * g); }
        s.fill(0);
        for (let f = F - 1; f >= 0; f--) { intra[2 * g + 1].step(v, f * 16 + 8 * g, s, 0); r.set(s, f * 16 + 8 * g + 4); }
      }
      DualPath.add(v, r, this.add1);
      for (let f = 0; f < F; f++) for (let g = 0; g < 2; g++) inter[g].step(v, f * 16 + 8 * g, h, f * 16 + 8 * g);
      DualPath.add(v, h, this.add2);
      const out = new Float32Array(16 * F);
      for (let f = 0; f < F; f++) for (let c = 0; c < 16; c++) out[c * F + f] = v[f * 16 + c];
      return out;
    }
    // v += layerNorm(fc(r))
    static add(v, r, [fc, b, gain, offset]) {
      const y = new Float32Array(F * 16); let mean = 0, variance = 0;
      for (let f = 0; f < F; f++) for (let o = 0; o < 16; o++) {
        let s = b[o]; for (let i = 0; i < 16; i++) s += fc[o * 16 + i] * r[f * 16 + i];
        y[f * 16 + o] = s; mean += s;
      }
      mean /= y.length;
      for (const s of y) variance += (s - mean) ** 2;
      const scale = 1 / Math.sqrt(variance / y.length + 1e-8);
      for (let i = 0; i < y.length; i++) v[i] += (y[i] - mean) * scale * gain[i] + offset[i];
    }
  }

  class NoiseFilter {
    constructor(weights) { // Float32Array
      let at = 0; const take = n => weights.subarray(at, at += n);
      this.erb = take(64 * 192);
      this.en0 = new FreqConv(take, 9, 16, 1); this.en1 = new FreqConv(take, 16, 16, 2);
      this.en = [1, 2, 5].map(d => new Block(take, d));
      this.dp = [0, 1].map(() => new DualPath(take));
      this.de = [5, 2, 1].map(d => new Block(take, d));
      this.de3 = new FreqDeconv(take, 16, 16, 2, false); this.de4 = new FreqDeconv(take, 16, 2, 1, true);
      if (at !== weights.length) throw new Error("unexpected weight file");
      this.window = Float32Array.from({ length: N }, (_, i) => Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * i / N)));
      this.fft = new Fft(N); this.waiting = new Float32Array(HOP); this.filled = 0;
      this.last = new Float32Array(HOP); this.tail = new Float32Array(HOP);
      this.re = new Float32Array(N); this.im = new Float32Array(N);
    }
    push(x) {
      const out = new Float32Array(Math.floor((this.filled + x.length) / HOP) * HOP); let o = 0;
      for (let i = 0; i < x.length; i++) {
        this.waiting[this.filled++] = x[i];
        if (this.filled === HOP) { this.frame(out, o); o += HOP; this.filled = 0; }
      }
      return out;
    }
    frame(out, at) {
      const { re, im, last, waiting, tail, window, fft } = this;
      for (let i = 0; i < HOP; i++) { re[i] = last[i] * window[i]; re[HOP + i] = waiting[i] * window[HOP + i]; }
      im.fill(0); fft.run(re, im);
      const m = this.mask();
      for (let k = 0; k <= HOP; k++) {
        const r = re[k] * m[k] - im[k] * m[BINS + k], j = im[k] * m[k] + re[k] * m[BINS + k];
        re[k] = r; im[k] = j;
      }
      im[0] = 0; im[HOP] = 0;
      for (let k = 1; k < HOP; k++) { re[N - k] = re[k]; im[N - k] = -im[k]; }
      fft.run(im, re); // inverse by swapping the real and imaginary parts
      for (let i = 0; i < HOP; i++) { out[at + i] = tail[i] + re[i] / N * window[i]; tail[i] = re[HOP + i] / N * window[HOP + i]; }
      last.set(waiting);
    }
    // A complex mask for each of the 257 bins (real part first, then imaginary).
    mask() {
      const { re, im, erb } = this, spec = [0, 1, 2].map(() => new Float32Array(BINS)), feat = new Float32Array(3 * 129);
      for (let k = 0; k < BINS; k++) { spec[0][k] = Math.sqrt(re[k] * re[k] + im[k] * im[k] + 1e-12); spec[1][k] = re[k]; spec[2][k] = im[k]; }
      for (let c = 0; c < 3; c++) {
        feat.set(spec[c].subarray(0, 65), c * 129);
        for (let b = 0; b < 64; b++) { let a = 0; for (let k = 0; k < 192; k++) a += erb[b * 192 + k] * spec[c][65 + k]; feat[c * 129 + 65 + b] = a; }
      }
      const skips = []; const keep = x => { skips.push(x); return x; };
      let x = keep(this.en0.run(neighbours(feat, 3, 129), 129));
      x = keep(this.en1.run(x, 65));
      for (const b of this.en) x = keep(b.run(x));
      for (const d of this.dp) x = d.run(x);
      this.de.forEach((b, i) => { x = b.run(sum(x, skips[4 - i])); });
      x = this.de3.run(sum(x, skips[1]), 33);
      x = this.de4.run(sum(x, skips[0]), 65);
      const m = new Float32Array(2 * BINS);
      for (let c = 0; c < 2; c++) {
        m.set(x.subarray(c * 129, c * 129 + 65), c * BINS);
        for (let b = 0; b < 64; b++) { const v = x[c * 129 + 65 + b]; for (let k = 0; k < 192; k++) m[c * BINS + 65 + k] += erb[b * 192 + k] * v; }
      }
      return m;
    }
  }

  function decodeWeights(base64) {
    const s = atob(base64), bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }
  globalThis.Gtcrn = { NoiseFilter, Fft, HOP, DELAY, decodeWeights };
})();
