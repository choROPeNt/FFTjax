import React, {useState, useEffect, useMemo} from 'react';
import {Line} from 'react-chartjs-2';
import 'chart.js/auto';
import {useColorMode} from '@docusaurus/theme-common';
import useBaseUrl from '@docusaurus/useBaseUrl';
import styles from './styles.module.css';

/**
 * Interactive benchmark chart. Fetches JSON results files (produced by the
 * benchmark scripts under benchmark/) and renders a toggleable line chart /
 * table, matching the current color scheme.
 *
 * @param {string} src - path to the JSON data file, relative to the site's static dir
 * @param {string} xKey - field name in each result row used for the x-axis
 * @param {string} xLabel - axis label for xKey
 * @param {string} [baseline] - field name to compute "speedup" against (enables the metric selector)
 * @param {string} [baselineLabel] - how the baseline is named in the metric selector and axis
 * @param {{key: string, label: string, color: string}[]} series - candidate series, each togglable
 * @param {{key: string, label: string}[]} [extraColumns] - extra raw columns shown only in table view
 * @param {{name: string, label: string, options: {value: string, label: string}[]}[]} [selectors] -
 *   extra dropdowns; ``{name}`` in any key or label above is replaced by the selected value. A
 *   ``{d}`` anywhere adds a "Devices" selector over the data files' ``n_devices_tested``.
 * @param {string} [machinesSrc] - machine list for ``{machine}`` in ``src``: one checkbox per
 *   machine; several checked machines are overlaid (color = series, line style = machine) and
 *   each machine's speedup is against its own baseline
 */
function formatCell(v) {
  if (typeof v !== 'number') return v;
  if (Number.isInteger(v)) return v.toLocaleString();
  return Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1) : v.toFixed(3);
}

// line style and marker per checked machine (color stays the series')
const MACHINE_STYLES = [
  {dash: [], point: 'circle'},
  {dash: [7, 4], point: 'rect'},
  {dash: [2, 3], point: 'triangle'},
  {dash: [10, 3, 2, 3], point: 'crossRot'},
];
const STYLE_NAMES = ['solid', 'dashed', 'dotted', 'dash-dot'];

const shortName = (label) => (label || '').split(' · ')[0];

export default function BenchmarkChart({
  src, xKey, xLabel, baseline, baselineLabel, series, extraColumns = [], selectors = [],
  machinesSrc = '/data/machines.json',
}) {
  const {colorMode} = useColorMode();
  const usesMachine = src.includes('{machine}');
  const machinesUrl = useBaseUrl(machinesSrc);
  const srcUrl = useBaseUrl(src);
  const [machines, setMachines] = useState(usesMachine ? null : [{slug: '', label: ''}]);
  const [checked, setChecked] = useState(null);       // checked machine slugs, in list order
  const [loaded, setLoaded] = useState({});           // slug -> data | 'error'
  const [activeSeries, setActiveSeries] = useState(() => new Set(series.map((s) => s.key)));
  const [metric, setMetric] = useState('time');
  const [showTable, setShowTable] = useState(false);
  const [choice, setChoice] = useState({});

  useEffect(() => {
    if (!usesMachine) {
      setChecked(['']);
      return;
    }
    fetch(machinesUrl)
      .then((r) => r.json())
      .then((list) => {
        setMachines(list);
        setChecked((c) => c || list.map((m) => m.slug));
      })
      .catch(() => setMachines([]));
  }, [machinesUrl, usesMachine]);

  useEffect(() => {
    if (!checked) return;
    let stale = false;               // a newer selection replaces these fetches
    checked.filter((slug) => !(slug in loaded)).forEach((slug) => {
      fetch(srcUrl.replace('{machine}', slug))
        .then((r) => {
          if (!r.ok) throw new Error(r.status);
          return r.json();
        })
        .then((d) => !stale && setLoaded((l) => ({...l, [slug]: d})))
        .catch(() => !stale && setLoaded((l) => ({...l, [slug]: 'error'})));
    });
    return () => {
      stale = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [checked, srcUrl]);

  function toggleSeries(key) {
    setActiveSeries((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  function toggleMachine(slug) {
    setChecked((prev) => {
      const next = prev.includes(slug) ? prev.filter((s) => s !== slug) : [...prev, slug];
      return machines.map((m) => m.slug).filter((s) => next.includes(s));
    });
  }

  // checked machines whose data arrived, with their line style
  const runs = (checked || [])
    .filter((slug) => loaded[slug] && loaded[slug] !== 'error')
    .map((slug, i) => ({
      slug,
      data: loaded[slug],
      name: usesMachine ? shortName((machines.find((m) => m.slug === slug) || {}).label) : '',
      style: MACHINE_STYLES[i % MACHINE_STYLES.length],
      styleName: STYLE_NAMES[i % STYLE_NAMES.length],
    }));
  const missing = (checked || []).filter((slug) => loaded[slug] === 'error');
  const pending = (checked || []).some((slug) => !(slug in loaded));
  const multi = runs.length > 1;

  // Dropdowns: the explicit ones plus "Devices" when any template uses {d}, over the
  // device counts of all checked machines (a machine without a count shows no line).
  const usesDevices = JSON.stringify([series, extraColumns, baseline]).includes('{d}');
  const deviceCounts = [...new Set(runs.flatMap((r) => r.data.n_devices_tested || [1]))]
    .sort((a, b) => a - b);
  const allSelectors = [
    ...(usesDevices ? [{
      name: 'd', label: 'Devices',
      options: (deviceCounts.length ? deviceCounts : [1])
        .map((d) => ({value: String(d), label: d === 1 ? '1 device' : `${d} devices`})),
    }] : []),
    ...selectors,
  ];
  const pick = (sel) => {
    const v = choice[sel.name];
    return sel.options.some((o) => o.value === v) ? v : sel.options[0].value;
  };
  const fill = (text) => (text || '').replace(/\{(\w+)\}/g, (m, name) => {
    const sel = allSelectors.find((x) => x.name === name);
    return sel ? pick(sel) : m;
  });

  function metricValue(row, key) {
    const v = row[fill(key)];
    if (v === undefined || v === null) return null;
    if (metric === 'speedup' && baseline) {
      const b = row[fill(baseline)];
      return b === undefined || b === null ? null : b / v;
    }
    return v;
  }

  const activeSeriesList = series.filter((s) => activeSeries.has(s.key));
  const baselineName = fill(baselineLabel || baseline);
  const seriesLabel = (s, run) => (multi ? `${fill(s.label)} · ${run.name}` : fill(s.label));

  const chartData = useMemo(() => ({
    datasets: runs.flatMap((run) => activeSeriesList.map((s) => ({
      label: seriesLabel(s, run),
      borderColor: s.color,
      backgroundColor: s.color,
      borderDash: run.style.dash,
      pointStyle: run.style.point,
      data: run.data.results
        .map((row) => ({x: row[xKey], y: metricValue(row, s.key)}))
        .filter((p) => p.y !== null && Number.isFinite(p.y)),
      tension: 0.25,
      pointRadius: 3,
    }))).filter((ds) => ds.data.length),
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [loaded, checked, activeSeries, metric, choice, machines]);

  const machineBoxes = usesMachine && machines && machines.length > 0 && (
    <div className={styles.machines}>
      <span>Machines</span>
      {machines.map((m) => {
        const run = runs.find((r) => r.slug === m.slug);
        return (
          <label key={m.slug} className={styles.series} title={m.label}>
            <input
              type="checkbox"
              checked={(checked || []).includes(m.slug)}
              onChange={() => toggleMachine(m.slug)}
            />{' '}
            {shortName(m.label)}
            {multi && run ? <span className={styles.styleTag}>{run.styleName}</span> : null}
          </label>
        );
      })}
    </div>
  );

  if (!runs.length) {
    let msg = 'Loading benchmark…';
    if (checked && !checked.length) msg = 'Select at least one machine.';
    else if (!pending) msg = 'No benchmark data for the selected machine(s) yet.';
    return (
      <div className={styles.block}>
        {machineBoxes && <div className={styles.controls}>{machineBoxes}</div>}
        <div className={styles.meta}>{msg}</div>
      </div>
    );
  }

  const dark = colorMode === 'dark';
  const gridColor = dark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
  const textColor = dark ? '#c9c9c9' : '#333';

  const options = {
    responsive: true,
    animation: false,
    interaction: {mode: 'nearest', intersect: false},
    scales: {
      x: {
        type: 'logarithmic',
        title: {display: true, text: xLabel, color: textColor},
        grid: {color: gridColor},
        ticks: {color: textColor},
      },
      y: {
        type: 'logarithmic',
        title: {
          display: true,
          text: metric === 'speedup' ? `speedup vs ${baselineName}` : 'time [ms]',
          color: textColor,
        },
        grid: {color: gridColor},
        ticks: {color: textColor},
      },
    },
    plugins: {legend: {labels: {color: textColor, usePointStyle: multi}}},
  };

  // table: one row per x over all checked machines, one column per (series, machine)
  const xs = [...new Set(runs.flatMap((r) => r.data.results.map((row) => row[xKey])))]
    .sort((a, b) => a - b);
  const rowAt = (run, x) => run.data.results.find((row) => row[xKey] === x);
  const anyRow = (x) => runs.map((r) => rowAt(r, x)).find(Boolean);
  const suffix = metric === 'speedup' ? '×' : ' ms';

  return (
    <div className={styles.block}>
      <div className={styles.controls}>
        {machineBoxes}
        {baseline && (
          <label>
            Metric{' '}
            <select value={metric} onChange={(e) => setMetric(e.target.value)}>
              <option value="time">Time [ms]</option>
              <option value="speedup">Speedup vs {baselineName}</option>
            </select>
          </label>
        )}

        {allSelectors.map((sel) => (
          <label key={sel.name}>
            {sel.label || sel.name}{' '}
            <select
              value={pick(sel)}
              onChange={(e) => setChoice((c) => ({...c, [sel.name]: e.target.value}))}
            >
              {sel.options.map((o) => (
                <option key={o.value} value={o.value}>{o.label}</option>
              ))}
            </select>
          </label>
        ))}

        {series.map((s) => (
          <label key={s.key} className={styles.series}>
            <input
              type="checkbox"
              checked={activeSeries.has(s.key)}
              onChange={() => toggleSeries(s.key)}
            />{' '}
            {fill(s.label)}
          </label>
        ))}

        <button
          className={styles.viewToggle}
          onClick={() => setShowTable((v) => !v)}
          title="Toggle chart/table view"
        >
          {showTable ? '📈' : '▤'}
        </button>
      </div>

      {showTable ? (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>grid</th>
                <th>{xLabel}</th>
                {runs.flatMap((run) => activeSeriesList.map((s) => (
                  <th key={`${run.slug}-${s.key}`}>{seriesLabel(s, run)}</th>
                )))}
                {runs.flatMap((run) => extraColumns.map((c) => (
                  <th key={`${run.slug}-x-${c.key}`}>
                    {multi ? `${fill(c.label)} · ${run.name}` : fill(c.label)}
                  </th>
                )))}
              </tr>
            </thead>
            <tbody>
              {xs.map((x) => {
                const any = anyRow(x);
                return (
                  <tr key={x}>
                    <td>{Array.isArray(any.n) ? any.n.join('×') : x}</td>
                    <td>{x.toLocaleString()}</td>
                    {runs.flatMap((run) => activeSeriesList.map((s) => {
                      const row = rowAt(run, x);
                      const v = row ? metricValue(row, s.key) : null;
                      return (
                        <td key={`${run.slug}-${s.key}`}>
                          {v === null || !Number.isFinite(v) ? '–' : `${v.toFixed(v < 1 ? 4 : 2)}${suffix}`}
                        </td>
                      );
                    }))}
                    {runs.flatMap((run) => extraColumns.map((c) => {
                      const row = rowAt(run, x);
                      const v = row ? row[fill(c.key)] : undefined;
                      return <td key={`${run.slug}-x-${c.key}`}>{v === undefined ? '–' : formatCell(v)}</td>;
                    }))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <Line data={chartData} options={options} />
      )}

      <div className={styles.meta}>
        {runs.map((run) => (
          <div key={run.slug}>
            {multi ? `${run.styleName}: ` : ''}
            {run.data.machine ? `${run.data.machine} · ` : ''}backend: {run.data.backend}
            {run.data.local_devices > 1 ? ` (${run.data.local_devices} devices)` : ''} · generated{' '}
            {run.data.generated}
          </div>
        ))}
        {missing.length > 0 && (
          <div>No data yet for: {missing.map((slug) => shortName(
            (machines.find((m) => m.slug === slug) || {}).label) || slug).join(', ')}</div>
        )}
      </div>
    </div>
  );
}
