import React, {useEffect, useMemo, useRef, useState} from 'react';
import {fft2, waveNumber} from './fft';
import styles from './styles.module.css';

/**
 * A single inclusion in a periodic cell, its Fourier coefficients, and the field rebuilt from
 * the longest waves only. Drag the inclusion, change its shape and size, and cut the spectrum.
 */
const N = 128;                       // voxels per edge
const K_ALL = Math.ceil(Math.SQRT2 * N / 2);   // cutoff that keeps every wave
const LOG_FLOOR = -4;                // spectrum shown down to 1e-4 of the mean
const V_MIN = -0.3, V_MAX = 1.3;     // color range of the fields: room for the overshoot

const PLASMA = ['#0d0887', '#4c02a1', '#7e03a8', '#a92395', '#cc4778', '#e66c5c', '#f89540', '#fdc527', '#f0f921']
  .map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));

function plasma(t, out, o, dim = 1) {
  const x = Math.min(1, Math.max(0, t)) * (PLASMA.length - 1);
  const i = Math.min(PLASMA.length - 2, Math.floor(x)), f = x - i;
  for (let c = 0; c < 3; c++) out[o + c] = dim * (PLASMA[i][c] + f * (PLASMA[i + 1][c] - PLASMA[i][c]));
  out[o + 3] = 255;
}

const SHAPES = {
  circle: {label: 'Circle', inside: (dx, dy, r) => r - Math.hypot(dx, dy)},
  square: {label: 'Square', inside: (dx, dy, r) => r - Math.max(Math.abs(dx), Math.abs(dy))},
  ellipse: {label: 'Ellipse', inside: (dx, dy, r) => (1 - Math.hypot(dx / (1.5 * r), dy / (0.6 * r))) * 0.6 * r},
};

/** Indicator of the inclusion, 1 inside and 0 outside, with a one-voxel smooth edge. */
function indicator(shape, radius, cx, cy) {
  const chi = new Float64Array(N * N);
  const inside = SHAPES[shape].inside, r = radius * N;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let dx = x + 0.5 - cx * N, dy = y + 0.5 - cy * N;
      dx -= N * Math.round(dx / N);            // nearest periodic image
      dy -= N * Math.round(dy / N);
      chi[y * N + x] = Math.min(1, Math.max(0, inside(dx, dy, r) + 0.5));
    }
  }
  return chi;
}

function paintField(canvas, f) {
  const ctx = canvas.getContext('2d'), img = ctx.createImageData(N, N);
  for (let i = 0; i < N * N; i++) plasma((f[i] - V_MIN) / (V_MAX - V_MIN), img.data, 4 * i);
  ctx.putImageData(img, 0, 0);
}

export default function FourierExplorer() {
  const [shape, setShape] = useState('circle');
  const [radius, setRadius] = useState(0.2);
  const [center, setCenter] = useState([0.5, 0.5]);
  const [cut, setCut] = useState(8);
  const [probe, setProbe] = useState(null);
  const realRef = useRef(null), specRef = useRef(null), sumRef = useRef(null);
  const dragging = useRef(false);

  const {chi, re, im} = useMemo(() => {
    const field = indicator(shape, radius, center[0], center[1]);
    const a = Float64Array.from(field), b = new Float64Array(N * N);
    fft2(a, b, N);
    for (let i = 0; i < N * N; i++) { a[i] /= N * N; b[i] /= N * N; }   // coefficients of the waves
    return {chi: field, re: a, im: b};
  }, [shape, radius, center]);

  const {sum, kept, error} = useMemo(() => {
    const a = new Float64Array(N * N), b = new Float64Array(N * N);
    let count = 0;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        if (Math.hypot(waveNumber(x, N), waveNumber(y, N)) <= cut) {
          a[y * N + x] = re[y * N + x] * N * N;
          b[y * N + x] = im[y * N + x] * N * N;
          count++;
        }
      }
    }
    fft2(a, b, N, true);
    let err = 0;
    for (let i = 0; i < N * N; i++) err += (a[i] - chi[i]) ** 2;
    return {sum: a, kept: count, error: Math.sqrt(err / (N * N))};
  }, [chi, re, im, cut]);

  useEffect(() => { paintField(realRef.current, chi); }, [chi]);
  useEffect(() => { paintField(sumRef.current, sum); }, [sum]);
  useEffect(() => {
    // zero frequency in the middle; waves beyond the cutoff dimmed
    const ctx = specRef.current.getContext('2d'), img = ctx.createImageData(N, N);
    const mean = Math.hypot(re[0], im[0]) || 1;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const kx = x - N / 2, ky = N / 2 - 1 - y;
        const i = ((ky + N) % N) * N + ((kx + N) % N);
        const level = Math.log10(Math.hypot(re[i], im[i]) / mean + 1e-12);
        plasma(1 - level / LOG_FLOOR, img.data, 4 * (y * N + x), Math.hypot(kx, ky) <= cut ? 1 : 0.6);
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [re, im, cut]);

  const cell = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    return [(e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height];
  };
  const drag = (e) => {
    if (!dragging.current) return;
    const [x, y] = cell(e);
    setCenter([Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))]);
  };
  const inspect = (e) => {
    const [x, y] = cell(e);
    const kx = Math.min(N - 1, Math.floor(x * N)) - N / 2, ky = N / 2 - 1 - Math.min(N - 1, Math.floor(y * N));
    const i = ((ky + N) % N) * N + ((kx + N) % N);
    setProbe({kx, ky, amp: Math.hypot(re[i], im[i])});
  };

  const wavelength = probe && (probe.kx || probe.ky) ? 1 / Math.hypot(probe.kx, probe.ky) : null;
  return (
    <div className={styles.block}>
      <div className={styles.controls}>
        <label>
          Inclusion{' '}
          <select value={shape} onChange={(e) => setShape(e.target.value)}>
            {Object.entries(SHAPES).map(([key, s]) => <option key={key} value={key}>{s.label}</option>)}
          </select>
        </label>
        <label className={styles.slider}>
          Size
          <input type="range" min="0.04" max="0.4" step="0.005" value={radius}
                 onChange={(e) => setRadius(Number(e.target.value))} />
        </label>
        <label className={styles.slider}>
          Waves kept: |k| ≤ {cut >= K_ALL ? 'all' : cut}
          <input type="range" min="0" max={K_ALL} step="1" value={cut}
                 onChange={(e) => setCut(Number(e.target.value))} />
        </label>
      </div>
      <div className={styles.panels}>
        <figure className={styles.panel}>
          <figcaption>Real space: indicator function <b>I</b>(<b>x</b>)</figcaption>
          <canvas ref={realRef} width={N} height={N} className={`${styles.canvas} ${styles.grab}`}
                  onPointerDown={(e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); drag(e); }}
                  onPointerMove={drag} onPointerUp={() => { dragging.current = false; }}
                  onPointerCancel={() => { dragging.current = false; }} />
          <div className={styles.note}>drag the inclusion</div>
        </figure>
        <figure className={styles.panel}>
          <figcaption>Fourier space: magnitude, log scale</figcaption>
          <canvas ref={specRef} width={N} height={N} className={styles.canvas}
                  onPointerMove={inspect} onPointerLeave={() => setProbe(null)} />
          <div className={styles.note}>
            {probe
              ? `k = (${probe.kx}, ${probe.ky}), magnitude ${probe.amp.toExponential(2)}`
                + (wavelength ? `, wavelength L/${(1 / wavelength).toFixed(1)}` : ' (the mean)')
              : 'k = 0 in the middle; point at a wave'}
          </div>
        </figure>
        <figure className={styles.panel}>
          <figcaption>Sum of the kept waves</figcaption>
          <canvas ref={sumRef} width={N} height={N} className={styles.canvas} />
          <div className={styles.note}>{kept.toLocaleString()} of {(N * N).toLocaleString()} waves, RMS error {error.toFixed(3)}</div>
        </figure>
      </div>
      <div className={styles.meta}>
        Grid {N} × {N}. Mean of <b>I</b>, the coefficient at k = 0: {re[0].toFixed(3)}, the volume fraction of the inclusion.
      </div>
    </div>
  );
}
