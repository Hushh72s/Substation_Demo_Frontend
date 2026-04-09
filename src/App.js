/**
 * App.js — Substation Condition Monitoring System
 * Team: Byte Hogs
 *
 * Architecture:
 *   1. In-browser sensor simulator generates realistic IEEE substation readings
 *   2. Each reading is sent to the FastAPI /predict endpoint (IsolationForest ML)
 *   3. The dashboard visualises live values, trends, and anomaly alerts
 */

import React, { useEffect, useState, useRef, useCallback } from "react";
import axios from "axios";
import {
  Chart as ChartJS, CategoryScale, LinearScale,
  PointElement, LineElement, Filler, Tooltip, Legend,
} from "chart.js";
import { Line } from "react-chartjs-2";
import "./App.css";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Filler, Tooltip, Legend);

// ─── Config ──────────────────────────────────────────────────────────────────
const API_URL      = process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";
const MAX_POINTS   = 30;    // rolling window on charts
const ANOMALY_EVERY = 20;   // inject a synthetic anomaly every N readings

// ─── Simulator (ported from simulator.py) ────────────────────────────────────
function gauss(mean, std) {
  // Box-Muller transform for normal distribution in JS
  const u1 = Math.random(), u2 = Math.random();
  return mean + Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
}
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function generateNormal(tick) {
  const tempDrift = 5  * Math.sin(tick * 0.1);   // slow oscillation ±5°C
  const voltDrift = 3  * Math.cos(tick * 0.07);  // slow oscillation ±3V
  return {
    temperature: +clamp(gauss(55  + tempDrift, 10),  20,  85).toFixed(2),
    vibration:   +clamp(Math.abs(gauss(1.2, 0.4)),   0.1, 3.0).toFixed(3),
    voltage:     +clamp(gauss(225 + voltDrift, 7),   210, 240).toFixed(2),
    humidity:    +clamp(gauss(50, 10),               25,   75).toFixed(2),
  };
}

function generateAnomaly(cycle, tick) {
  const base = generateNormal(tick);
  const kind = cycle % 5;
  if      (kind === 0) { base.temperature = +(Math.random() * 34 + 96).toFixed(2);  }  // overheat
  else if (kind === 1) { base.voltage     = +(Math.random() * 18 + 247).toFixed(2); }  // volt surge
  else if (kind === 2) { base.vibration   = +(Math.random() * 4.5 + 4.0).toFixed(3);}  // vib fault
  else if (kind === 3) { base.humidity    = +(Math.random() * 10 + 88).toFixed(2);  }  // moisture
  else {                 base.temperature = +(Math.random() * 22 + 98).toFixed(2);
                         base.voltage     = +(Math.random() * 24 + 180).toFixed(2); }  // combined
  return base;
}

// ─── Formatting helpers ───────────────────────────────────────────────────────
const fmt  = (v, d = 1) => v != null ? Number(v).toFixed(d) : "—";
const fmtT = (iso) => {
  if (!iso) return "—";
  return new Date(iso).toLocaleTimeString("en-IN", { hour12: false });
};

// ─── Chart helpers ────────────────────────────────────────────────────────────
function makeChartData(label, values, color, labels) {
  return {
    labels,
    datasets: [{
      label,
      data: values,
      borderColor: color,
      backgroundColor: color.replace(")", ", 0.07)").replace("rgb", "rgba"),
      borderWidth: 2,
      pointRadius: 2,
      pointHoverRadius: 5,
      fill: true,
      tension: 0.4,
    }],
  };
}

const chartOpts = (yLabel) => ({
  responsive: true,
  maintainAspectRatio: true,
  animation: { duration: 250 },
  plugins: {
    legend: { display: false },
    tooltip: {
      backgroundColor: "#131d30",
      borderColor: "rgba(59,130,246,0.2)",
      borderWidth: 1,
      titleColor: "#94a3b8",
      bodyColor: "#e2e8f0",
      padding: 10,
    },
  },
  scales: {
    x: {
      ticks: { color: "#475569", font: { family: "JetBrains Mono", size: 9 }, maxTicksLimit: 6 },
      grid:  { color: "rgba(59,130,246,0.04)" },
    },
    y: {
      ticks: { color: "#475569", font: { family: "JetBrains Mono", size: 9 } },
      grid:  { color: "rgba(59,130,246,0.04)" },
      title: { display: true, text: yLabel, color: "#64748b", font: { size: 9 } },
    },
  },
});

// ─── Sub-components ───────────────────────────────────────────────────────────

function SeverityPill({ sev }) {
  return <span className={`severity-pill ${sev}`}>{sev}</span>;
}

function SensorCard({ icon, name, value, unit, severity, normalRange, accentColor }) {
  return (
    <div className={`sensor-card ${severity}`} style={{ "--sensor-accent": accentColor }}>
      <div className="sensor-header">
        <div className="sensor-name">
          <span className="sensor-icon">{icon}</span>
          {name}
        </div>
        <SeverityPill sev={severity} />
      </div>
      <div>
        <span className="sensor-value">{value}</span>
        <span className="sensor-unit">{unit}</span>
      </div>
      <div className="sensor-range">Normal: {normalRange}</div>
    </div>
  );
}

function SeverityBreakdown({ counts, total }) {
  const rows = [
    { key: "CRITICAL", label: "Critical" },
    { key: "WARNING",  label: "Warning"  },
    { key: "NORMAL",   label: "Normal"   },
  ];
  const anomalyRate = total > 0
    ? (((counts.CRITICAL + counts.WARNING) / total) * 100).toFixed(1)
    : "0.0";

  return (
    <div className="sev-card">
      <h3>📊 Severity Breakdown</h3>
      {rows.map(({ key, label }) => {
        const count = counts[key] || 0;
        const pct   = total > 0 ? Math.round((count / total) * 100) : 0;
        return (
          <div className="sev-row" key={key}>
            <div className="sev-meta">
              <span className={`sev-name ${key}`}>{label}</span>
              <span className="sev-count">{count} ({pct}%)</span>
            </div>
            <div className="sev-track">
              <div className={`sev-fill ${key}`} style={{ width: `${pct}%` }} />
            </div>
          </div>
        );
      })}
      <div className="anomaly-rate">
        <span className="rate-label">Overall Anomaly Rate</span>
        <span className={`rate-value ${parseFloat(anomalyRate) > 15 ? "high" : "low"}`}>
          {anomalyRate}%
        </span>
      </div>
    </div>
  );
}

function AlertTable({ alerts }) {
  if (!alerts.length) {
    return (
      <div className="empty-state">
        <span className="empty-icon">✅</span>
        <p>No anomalies detected yet.<br />Start the simulator to begin monitoring.</p>
      </div>
    );
  }
  return (
    <div className="alert-scroll">
      <table className="alert-table">
        <thead>
          <tr>
            <th>Time</th>
            <th>Severity</th>
            <th>Temp (°C)</th>
            <th>Vibration (mm/s)</th>
            <th>Voltage (V)</th>
            <th>Humidity (%)</th>
          </tr>
        </thead>
        <tbody>
          {alerts.map((a, i) => (
            <tr key={i}>
              <td>{fmtT(a.ts)}</td>
              <td><SeverityPill sev={a.severity} /></td>
              <td>{fmt(a.temperature)}</td>
              <td>{fmt(a.vibration, 2)}</td>
              <td>{fmt(a.voltage)}</td>
              <td>{fmt(a.humidity)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Pipeline() {
  const steps = [
    { icon: "🖥️", label: "Sensor Simulator", sub: "Browser-side JS" },
    { icon: "📡", label: "HTTP POST /predict", sub: "Axios request" },
    { icon: "🧠", label: "IsolationForest ML", sub: "FastAPI on Render" },
    { icon: "📊", label: "Live Dashboard", sub: "React + Chart.js" },
  ];
  return (
    <div className="pipeline">
      {steps.map((s, i) => (
        <React.Fragment key={i}>
          <div className="pipe-step">
            <div className="pipe-icon">{s.icon}</div>
            <div className="pipe-label">{s.label}</div>
            <div className="pipe-sublabel">{s.sub}</div>
          </div>
          {i < steps.length - 1 && <div className="pipe-arrow">→</div>}
        </React.Fragment>
      ))}
    </div>
  );
}

// ─── Main App ─────────────────────────────────────────────────────────────────
export default function App() {
  const [running,    setRunning]    = useState(false);
  const [interval,   setIntervalMs] = useState(2000);   // ms between readings
  const [latest,     setLatest]     = useState(null);
  const [history,    setHistory]    = useState([]);     // last MAX_POINTS readings
  const [alerts,     setAlerts]     = useState([]);     // anomalous rows
  const [sevCounts,  setSevCounts]  = useState({ CRITICAL: 0, WARNING: 0, NORMAL: 0 });
  const [totalCount, setTotalCount] = useState(0);
  const [apiOnline,  setApiOnline]  = useState(null);   // null = unknown
  const [uptime,     setUptime]     = useState(0);

  const tickRef       = useRef(0);
  const anomalyCycle  = useRef(0);
  const simTimerRef   = useRef(null);
  const uptimeRef     = useRef(null);

  // Uptime counter
  useEffect(() => {
    uptimeRef.current = setInterval(() => setUptime(s => s + 1), 1000);
    return () => clearInterval(uptimeRef.current);
  }, []);
  const fmtUptime = () => {
    const m = Math.floor(uptime / 60), s = uptime % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  // Health check once on mount
  useEffect(() => {
    axios.get(`${API_URL}/health`)
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));
  }, []);

  // One simulation tick: generate reading → call API → update state
  const tick = useCallback(async () => {
    const t = ++tickRef.current;
    const isAnomaly = t % ANOMALY_EVERY === 0;

    const reading = isAnomaly
      ? generateAnomaly(anomalyCycle.current++, t)
      : generateNormal(t);

    let severity = "NORMAL";
    let anomaly  = false;
    try {
      const res = await axios.post(`${API_URL}/predict`, reading, { timeout: 6000 });
      severity = res.data.severity;
      anomaly  = res.data.anomaly;
      setApiOnline(true);
    } catch {
      setApiOnline(false);
      // Fallback: use rule-based classification if API is unreachable
      if (reading.temperature >= 95 || reading.vibration >= 4.5 ||
          reading.voltage <= 205 || reading.voltage >= 246 || reading.humidity >= 88)
        severity = "CRITICAL";
      else if (reading.temperature >= 85 || reading.vibration >= 3.5 ||
               reading.voltage <= 208 || reading.voltage >= 242 || reading.humidity >= 80)
        severity = "WARNING";
      anomaly = severity !== "NORMAL";
    }

    const record = { ...reading, severity, anomaly, ts: new Date().toISOString() };

    setLatest(record);
    setHistory(prev => [...prev, record].slice(-MAX_POINTS));
    setTotalCount(c => c + 1);
    setSevCounts(prev => ({ ...prev, [severity]: (prev[severity] || 0) + 1 }));
    if (anomaly) setAlerts(prev => [record, ...prev].slice(0, 15));
  }, []);

  // Start/stop simulation loop
  useEffect(() => {
    if (running) {
      tick(); // immediate first tick
      simTimerRef.current = setInterval(tick, interval);
    } else {
      clearInterval(simTimerRef.current);
    }
    return () => clearInterval(simTimerRef.current);
  }, [running, interval, tick]);

  // ── Derived display values ───────────────────────────────────────────────
  const severity = latest?.severity || "NORMAL";
  const labels   = history.map((_, i) => i + 1);

  const bannerConfig = {
    NORMAL:   { icon: "✅", title: "All systems normal",           sub: "Sensor readings are within safe operating limits." },
    WARNING:  { icon: "⚠️", title: "Warning — Anomaly detected",   sub: "One or more sensors are outside normal range. Monitor closely." },
    CRITICAL: { icon: "🚨", title: "Critical Alert! Immediate attention required", sub: "Sensor reading has breached a critical safety threshold." },
  };
  const banner = bannerConfig[running ? severity : "NORMAL"] || bannerConfig.NORMAL;

  const sensorCards = [
    { icon: "🌡️", name: "Temperature", value: fmt(latest?.temperature), unit: "°C",   normalRange: "20 – 85°C",   accentColor: "#f97316", key: "temperature", warnAt: 85, critAt: 95 },
    { icon: "📳", name: "Vibration",   value: fmt(latest?.vibration, 2), unit: "mm/s", normalRange: "0.1 – 3.0 mm/s", accentColor: "#a855f7", key: "vibration",   warnAt: 3.5, critAt: 4.5 },
    { icon: "⚡", name: "Voltage",     value: fmt(latest?.voltage),     unit: "V",    normalRange: "210 – 240V",  accentColor: "#eab308", key: "voltage",     special: true },
    { icon: "💧", name: "Humidity",    value: fmt(latest?.humidity),    unit: "%RH",  normalRange: "25 – 75%",    accentColor: "#22d3ee", key: "humidity",    warnAt: 80, critAt: 88 },
  ];

  function sensorSeverity(card) {
    if (!latest) return "NORMAL";
    const v = latest[card.key];
    if (card.special) { // voltage — both-sided
      if (v <= 205 || v >= 246) return "CRITICAL";
      if (v <= 208 || v >= 242) return "WARNING";
      return "NORMAL";
    }
    if (v >= card.critAt) return "CRITICAL";
    if (v >= card.warnAt) return "WARNING";
    return "NORMAL";
  }

  return (
    <div className="app">

      {/* ── Navbar ─────────────────────────────────────────────── */}
      <nav className="navbar">
        <div className="navbar-inner">
          <div className="navbar-brand">
            <span className="navbar-logo">⚡</span>
            <div>
              <div className="navbar-title">Substation Condition Monitor</div>
              <div className="navbar-subtitle">Team: Byte Hogs · Predictive Maintenance in Power Grids</div>
            </div>
          </div>

          <div className="navbar-stats">
            <div className="nav-stat">
              <span className="nav-stat-label">Uptime</span>
              <span className="nav-stat-value">{fmtUptime()}</span>
            </div>
            <div className="nav-stat">
              <span className="nav-stat-label">Readings</span>
              <span className="nav-stat-value">{totalCount}</span>
            </div>
            <div className="nav-stat">
              <span className="nav-stat-label">Anomalies</span>
              <span className="nav-stat-value" style={{ color: alerts.length ? "var(--red)" : "var(--green)" }}>{alerts.length}</span>
            </div>
            <div className={`live-badge ${apiOnline === false ? "offline" : ""}`}>
              <div className="live-dot" />
              {apiOnline === false ? "API OFFLINE" : apiOnline === true ? "API ONLINE" : "CONNECTING…"}
            </div>
          </div>
        </div>
      </nav>

      <div className="page-content">

        {/* ── About ──────────────────────────────────────────────── */}
        <div className="section">
          <div className="section-head">
            <span className="section-icon">📖</span>
            <div>
              <div className="section-title">About This Project</div>
              <div className="section-desc">What this system does and how it works</div>
            </div>
          </div>
          <div className="about-card">
            <div className="about-text">
              <h2>Real-time Anomaly Detection for Power Substations</h2>
              <p>
                Electrical substations house critical transformers and switchgear that operate
                under extreme conditions. Undetected faults — like overheating, voltage surges,
                or vibration anomalies — can cause costly outages and safety hazards.
              </p>
              <p>
                This system continuously monitors four key parameters (temperature, vibration,
                voltage, humidity) and uses a pre-trained <strong>Isolation Forest</strong> ML
                model to classify each reading as <em>Normal</em>, <em>Warning</em>, or
                <em> Critical</em> in real time.
              </p>
              <div className="tech-stack">
                <span className="tech-badge">React</span>
                <span className="tech-badge">Chart.js</span>
                <span className="tech-badge">FastAPI</span>
                <span className="tech-badge">scikit-learn</span>
                <span className="tech-badge">IsolationForest</span>
                <span className="tech-badge">Render (Free)</span>
                <span className="tech-badge">Vercel (Free)</span>
              </div>
            </div>
            <div>
              <div style={{ marginBottom: 14, fontSize: 13, color: "var(--text-muted)", fontWeight: 600 }}>
                SYSTEM PIPELINE
              </div>
              <Pipeline />
              <div style={{ marginTop: 16, fontSize: 12, color: "var(--text-muted)", lineHeight: 1.7 }}>
                The browser generates realistic IEEE substation readings with sinusoidal drift.
                Every 20th reading is a synthetic anomaly to demonstrate detection. Each reading
                is sent to the cloud ML API, which responds with the anomaly score and severity level.
              </div>
            </div>
          </div>
        </div>

        {/* ── Simulation Controls ────────────────────────────────── */}
        <div className="section">
          <div className="section-head">
            <span className="section-icon">🎛️</span>
            <div>
              <div className="section-title">Simulation Controls</div>
              <div className="section-desc">Start the sensor simulator and adjust speed</div>
            </div>
          </div>
          <div className="controls-card">
            <div className="ctrl-group">
              <div className="ctrl-label">Simulator</div>
              <div className="ctrl-buttons">
                {!running
                  ? <button className="btn btn-start" onClick={() => setRunning(true)}>▶ Start</button>
                  : <button className="btn btn-stop"  onClick={() => setRunning(false)}>⏸ Pause</button>
                }
              </div>
            </div>

            <div className="ctrl-divider" />

            <div className="ctrl-group">
              <div className="ctrl-label">Interval (speed)</div>
              <div className="ctrl-buttons">
                {[1000, 2000, 5000].map(ms => (
                  <button
                    key={ms}
                    className={`btn btn-speed ${interval === ms ? "active" : ""}`}
                    onClick={() => setIntervalMs(ms)}
                  >
                    {ms / 1000}s
                  </button>
                ))}
              </div>
            </div>

            <div className="ctrl-divider" />

            <div className="ctrl-readout">
              <div className="readout-item">
                <div className="readout-val">{totalCount}</div>
                <div className="readout-key">Total Sent</div>
              </div>
              <div className="readout-item">
                <div className="readout-val" style={{ color: "var(--red)" }}>{alerts.length}</div>
                <div className="readout-key">Anomalies</div>
              </div>
              <div className="readout-item">
                <div className="readout-val" style={{ color: "var(--text-muted)", fontSize: 13, marginTop: 6 }}>
                  {running ? `Every ${interval / 1000}s` : "Paused"}
                </div>
                <div className="readout-key">Status</div>
              </div>
            </div>
          </div>
        </div>

        {/* ── Alert Banner ───────────────────────────────────────── */}
        {running && (
          <div className={`alert-banner ${severity}`}>
            <span className="banner-icon">{banner.icon}</span>
            <div className="banner-body">
              <div className="banner-title">{banner.title}</div>
              <div className="banner-sub">{banner.sub}</div>
            </div>
            <SeverityPill sev={severity} />
          </div>
        )}

        {/* ── Live Sensor Cards ──────────────────────────────────── */}
        <div className="section">
          <div className="section-head">
            <span className="section-icon">📡</span>
            <div>
              <div className="section-title">Live Sensor Readings</div>
              <div className="section-desc">Real-time values from the simulated substation — updated every {interval / 1000}s</div>
            </div>
          </div>
          {!latest ? (
            <div className="idle-card">
              <span className="idle-icon">⏸</span>
              Press <strong style={{ margin: "0 6px" }}>▶ Start</strong> above to begin the simulation.
              Sensor readings will appear here.
            </div>
          ) : (
            <div className="sensor-grid">
              {sensorCards.map(card => (
                <SensorCard key={card.key} {...card} severity={sensorSeverity(card)} />
              ))}
            </div>
          )}
        </div>

        {/* ── Real-time Charts ───────────────────────────────────── */}
        {history.length > 0 && (
          <div className="section">
            <div className="section-head">
              <span className="section-icon">📈</span>
              <div>
                <div className="section-title">Real-time Trend Charts</div>
                <div className="section-desc">Rolling window of last {MAX_POINTS} readings</div>
              </div>
            </div>
            <div className="charts-grid">
              {[
                { label: "Temperature", key: "temperature", unit: "°C",   color: "#f97316" },
                { label: "Vibration",   key: "vibration",   unit: "mm/s", color: "#a855f7" },
                { label: "Voltage",     key: "voltage",     unit: "V",    color: "#eab308" },
                { label: "Humidity",    key: "humidity",    unit: "%RH",  color: "#22d3ee" },
              ].map(({ label, key, unit, color }) => (
                <div className="chart-card" key={key}>
                  <div className="chart-head">
                    <div className="chart-name">
                      <span className="chart-dot" style={{ background: color }} />
                      {label}
                    </div>
                    <div className="chart-current" style={{ color }}>
                      {fmt(latest?.[key], key === "vibration" ? 2 : 1)} {unit}
                    </div>
                  </div>
                  <Line
                    data={makeChartData(label, history.map(r => r[key]), color, labels)}
                    options={chartOpts(unit)}
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ── Analytics ─────────────────────────────────────────── */}
        {totalCount > 0 && (
          <div className="section">
            <div className="section-head">
              <span className="section-icon">🔍</span>
              <div>
                <div className="section-title">Alert Analysis</div>
                <div className="section-desc">Anomaly breakdown and recent alert history</div>
              </div>
            </div>
            <div className="analytics-grid">
              <SeverityBreakdown counts={sevCounts} total={totalCount} />
              <div className="alert-card">
                <h3>🚨 Recent Anomaly Events (last 15)</h3>
                <AlertTable alerts={alerts} />
              </div>
            </div>
          </div>
        )}

      </div>

      {/* ── Footer ─────────────────────────────────────────────── */}
      <footer className="footer">
        <span>⚡ Real-time Substation Condition Monitoring System</span>
        <span>·</span>
        <span>Team: Byte Hogs</span>
        <span>·</span>
        <span>ML: IsolationForest (scikit-learn) · API: FastAPI · UI: React + Chart.js</span>
      </footer>

    </div>
  );
}
