import React, {useState, useEffect, useMemo} from 'react';
import {Line} from 'react-chartjs-2';
import 'chart.js/auto';
import {useColorMode} from '@docusaurus/theme-common';
import useBaseUrl from '@docusaurus/useBaseUrl';
import styles from './styles.module.css';

/**
 * Interactive benchmark chart. Fetches a JSON results file (produced by the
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
 *   ``{d}`` anywhere adds a "Devices" selector over the data file's ``n_devices_tested``.
 * @param {string} [machinesSrc] - machine list for ``{machine}`` in ``src`` (a "Machine" selector)
 */
function formatCell(v) {
  if (typeof v !== 'number') return v;
  if (Number.isInteger(v)) return v.toLocaleString();
  return Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1) : v.toFixed(3);
}

export default function BenchmarkChart({
  src, xKey, xLabel, baseline, baselineLabel, series, extraColumns = [], selectors = [],
  machinesSrc = '/data/machines.json',
}) {
  const {colorMode} = useColorMode();
  const usesMachine = src.includes('{machine}');
  const machinesUrl = useBaseUrl(machinesSrc);
  const [machines, setMachines] = useState(null);
  const [machine, setMachine] = useState(null);
  const dataUrl = useBaseUrl(usesMachine ? src.replace('{machine}', machine || '') : src);

  const [data, setData] = useState(null);
  const [error, setError] = useState(false);
  const [activeSeries, setActiveSeries] = useState(() => new Set(series.map((s) => s.key)));
  const [metric, setMetric] = useState('time');
  const [showTable, setShowTable] = useState(false);
  const [choice, setChoice] = useState({});

  useEffect(() => {
    if (!usesMachine) return;
    fetch(machinesUrl)
      .then((r) => r.json())
      .then((list) => {
        setMachines(list);
        setMachine((m) => m || (list[0] && list[0].slug));
      })
      .catch(() => setError(true));
  }, [machinesUrl, usesMachine]);

  useEffect(() => {
    if (usesMachine && !machine) return;
    let stale = false;               // a newer machine choice replaces this fetch
    setError(false);
    setData(null);
    fetch(dataUrl)
      .then((r) => {
        if (!r.ok) throw new Error(r.status);
        return r.json();
      })
      .then((d) => !stale && setData(d))
      .catch(() => !stale && setError(true));
    return () => {
      stale = true;
    };
  }, [dataUrl, usesMachine, machine]);

  function toggleSeries(key) {
    setActiveSeries((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  // Dropdowns: the explicit ones plus "Devices" when any template uses {d}.
  const usesDevices = JSON.stringify([series, extraColumns, baseline]).includes('{d}');
  const deviceCounts = (data && data.n_devices_tested) || [1];
  const allSelectors = [
    ...(usesDevices ? [{
      name: 'd', label: 'Devices',
      options: deviceCounts.map((d) => ({value: String(d), label: d === 1 ? '1 device' : `${d} devices`})),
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
    if (metric === 'speedup' && baseline) return row[fill(baseline)] / row[fill(key)];
    return row[fill(key)];
  }

  const activeSeriesList = series.filter((s) => activeSeries.has(s.key));
  const baselineName = fill(baselineLabel || baseline);

  const chartData = useMemo(() => {
    if (!data) return null;
    return {
      datasets: activeSeriesList.map((s) => ({
        label: fill(s.label),
        borderColor: s.color,
        backgroundColor: s.color,
        data: data.results.map((row) => ({x: row[xKey], y: metricValue(row, s.key)})),
        tension: 0.25,
        pointRadius: 3,
      })),
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, activeSeries, metric, choice]);

  const machineSelect = usesMachine && machines && (
    <label>
      Machine{' '}
      <select value={machine || ''} onChange={(e) => setMachine(e.target.value)}>
        {machines.map((m) => (
          <option key={m.slug} value={m.slug}>{m.label}</option>
        ))}
      </select>
    </label>
  );

  if (error || !data) {
    return (
      <div className={styles.block}>
        {machineSelect && <div className={styles.controls}>{machineSelect}</div>}
        <div className={styles.meta}>
          {error ? 'No benchmark data for this machine yet.' : 'Loading benchmark…'}
        </div>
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
    plugins: {legend: {labels: {color: textColor}}},
  };

  return (
    <div className={styles.block}>
      <div className={styles.controls}>
        {machineSelect}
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
        <table className={styles.table}>
          <thead>
            <tr>
              <th>grid</th>
              <th>{xLabel}</th>
              {activeSeriesList.map((s) => (
                <th key={s.key}>{fill(s.label)}</th>
              ))}
              {extraColumns.map((c) => (
                <th key={c.key}>{fill(c.label)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.results.map((row, i) => (
              <tr key={i}>
                <td>{Array.isArray(row.n) ? row.n.join('×') : row[xKey]}</td>
                <td>{row[xKey].toLocaleString()}</td>
                {activeSeriesList.map((s) => {
                  const v = metricValue(row, s.key);
                  const suffix = metric === 'speedup' ? '×' : ' ms';
                  return (
                    <td key={s.key}>
                      {v.toFixed(v < 1 ? 4 : 2)}
                      {suffix}
                    </td>
                  );
                })}
                {extraColumns.map((c) => (
                  <td key={c.key}>{formatCell(row[fill(c.key)])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <Line data={chartData} options={options} />
      )}

      <div className={styles.meta}>
        {data.machine ? `${data.machine} · ` : ''}backend: {data.backend}
        {data.local_devices > 1 ? ` (${data.local_devices} devices)` : ''} · generated {data.generated}
      </div>
    </div>
  );
}
