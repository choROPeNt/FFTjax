// Radix-2 FFT on n x n fields stored row by row (n a power of two).

/** In-place FFT of one line: `n` values from `off` with stride `step`. */
function fftLine(re, im, off, step, n, sign) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const a = off + i * step, b = off + j * step;
      let t = re[a]; re[a] = re[b]; re[b] = t;
      t = im[a]; im[a] = im[b]; im[b] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = off + (i + k) * step, b = off + (i + k + len / 2) * step;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
}

/** In-place 2D FFT. `inverse` includes the 1/n^2. */
export function fft2(re, im, n, inverse = false) {
  const sign = inverse ? 1 : -1;
  for (let r = 0; r < n; r++) fftLine(re, im, r * n, 1, n, sign);
  for (let c = 0; c < n; c++) fftLine(re, im, c, n, n, sign);
  if (inverse) {
    const s = 1 / (n * n);
    for (let i = 0; i < n * n; i++) { re[i] *= s; im[i] *= s; }
  }
}

/** Signed wave number of FFT bin `i`: 0, 1, ..., n/2-1, -n/2, ..., -1. */
export const waveNumber = (i, n) => (i < n / 2 ? i : i - n);
