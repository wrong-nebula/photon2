"""Zero-dependency single-page live telemetry dashboard served at `GET /` on `photon2 serve`."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>photon2 — Implicit PHOTON Cache Telemetry</title>
<style>
  :root {
    --bg: #0b0e14;
    --surface: #131823;
    --surface-2: #1a2130;
    --border: #263044;
    --text: #e6edf7;
    --muted: #8b9ab5;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: var(--sans); line-height: 1.45;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 20px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.01em; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 12px; font-family: var(--mono);
    background: var(--surface-2); border: 1px solid var(--border); color: var(--muted);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); }
  .controls { display: flex; gap: 8px; align-items: center; }
  button {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 500;
  }
  button:hover { border-color: var(--accent); }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px;
  }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .value { font-size: 24px; font-weight: 700; font-family: var(--mono); margin-top: 6px; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; font-family: var(--mono); }
  .ok { color: var(--ok); }
  .accent { color: var(--accent); }
  .warn { color: var(--warn); }
  .two-col { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; margin-bottom: 18px; }
  @media (max-width: 860px) { .two-col { grid-template-columns: 1fr; } }
  h2 { margin: 0 0 12px 0; font-size: 14px; font-weight: 600; color: var(--text); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono); }
  th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; font-size: 11px; text-transform: uppercase; }
  .badge {
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px;
    background: var(--surface-2); border: 1px solid var(--border);
  }
  .badge.hit { border-color: var(--ok); color: var(--ok); }
  .badge.miss { border-color: var(--muted); color: var(--muted); }
  textarea, input {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px; font-family: var(--mono); font-size: 12px; margin-bottom: 8px;
  }
  pre {
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    font-family: var(--mono); font-size: 11px; overflow: auto; max-height: 220px; margin: 8px 0 0 0;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>photon2 <span style="color:var(--muted);font-weight:400">/ IPC-PHOTON v1 Live Gateway</span></h1>
      <div style="margin-top:6px;display:flex;gap:8px;flex-wrap:wrap;">
        <span class="pill"><span class="dot" id="status-dot"></span><span id="backend-label">loading...</span></span>
        <span class="pill">uptime: <span id="uptime">0s</span></span>
        <span class="pill">endpoints: /v1beta/interactions · /v1/chat/completions · /v1/fanout · /metrics</span>
      </div>
    </div>
    <div class="controls">
      <button id="toggle-poll">Pause</button>
      <button id="refresh-now">Refresh</button>
    </div>
  </header>

  <section class="grid">
    <div class="card">
      <div class="label">Local Cache Hit Rate</div>
      <div class="value ok" id="local-hit">0.0%</div>
      <div class="sub" id="local-toks">0 / 0 tok</div>
    </div>
    <div class="card">
      <div class="label">Cloud Implicit Hit Rate</div>
      <div class="value accent" id="cloud-hit">0.0%</div>
      <div class="sub" id="cloud-toks">0 / 0 tok</div>
    </div>
    <div class="card">
      <div class="label">Cloud TPM Saved</div>
      <div class="value ok" id="tpm-saved">0</div>
      <div class="sub" id="deflections">0 snap-back deflections</div>
    </div>
    <div class="card">
      <div class="label">Estimated Savings</div>
      <div class="value ok" id="usd-saved">$0.0000</div>
      <div class="sub" id="usd-spent">spent: $0.0000</div>
    </div>
    <div class="card">
      <div class="label">Routed Calls</div>
      <div class="value" id="total-calls">0</div>
      <div class="sub" id="call-split">0 local · 0 cloud</div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>3-Tier Implicit Radix Cache Storage</h2>
      <table>
        <thead><tr><th>Tier</th><th>Used Bytes</th><th>Hits</th><th>Evictions</th></tr></thead>
        <tbody>
          <tr><td>Tier 0 · VRAM (Semigroup)</td><td id="vram-bytes">0 B</td><td id="vram-hits">0</td><td id="vram-evict">0</td></tr>
          <tr><td>Tier 1 · RAM (Warm + Milestones)</td><td id="ram-bytes">0 B</td><td id="ram-hits">0</td><td id="ram-evict">0</td></tr>
          <tr><td>Tier 2 · NVMe SSD (k8v4)</td><td id="ssd-bytes">0 B</td><td id="ssd-hits">0</td><td id="misses">misses: 0</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Live 4-Zone Prefix Cache-Bust Auditor</h2>
      <input id="audit-sys" value="You are a concise assistant. Timestamp: 2026-12-07T23:00:00Z" placeholder="system_instruction" />
      <textarea id="audit-query" rows="2" placeholder="user_query">Summarize policy 36.</textarea>
      <button id="run-audit">Run POST /v1/audit</button>
      <pre id="audit-out">Click "Run POST /v1/audit" to inspect zone counts and cache-bust warnings.</pre>
    </div>
  </section>

  <section class="card">
    <h2>Recent Requests &amp; Telemetry Feed</h2>
    <table>
      <thead>
        <tr>
          <th>Endpoint</th>
          <th>Backend</th>
          <th>Tier</th>
          <th>Cached / In</th>
          <th>Hit %</th>
          <th>TTFT</th>
          <th>Route</th>
          <th>Warnings</th>
        </tr>
      </thead>
      <tbody id="recent-body">
        <tr><td colspan="8" style="color:var(--muted)">No requests yet.</td></tr>
      </tbody>
    </table>
  </section>
</div>

<script>
let polling = true;
const fmtBytes = (b) => {
  if (b < 1024) return b + " B";
  if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
  return (b / 1048576).toFixed(2) + " MB";
};
const fmtNum = (n) => Number(n || 0).toLocaleString();

async function refresh() {
  try {
    const res = await fetch("/v1/cache/stats");
    const d = await res.json();
    document.getElementById("backend-label").textContent = d.backend;
    document.getElementById("uptime").textContent = Math.round(d.uptime_seconds) + "s";
    document.getElementById("local-hit").textContent = (d.local_cache_hit_rate * 100).toFixed(1) + "%";
    document.getElementById("local-toks").textContent = fmtNum(d.total_local_cached_tokens) + " / " + fmtNum(d.total_local_input_tokens) + " tok";
    document.getElementById("cloud-hit").textContent = (d.cloud_cache_hit_rate * 100).toFixed(1) + "%";
    document.getElementById("cloud-toks").textContent = fmtNum(d.total_cloud_cached_tokens) + " / " + fmtNum(d.total_cloud_input_tokens) + " tok";
    document.getElementById("tpm-saved").textContent = fmtNum(d.tpm_tokens_saved_locally);
    document.getElementById("deflections").textContent = d.snapback_deflections + " snap-back deflections";
    document.getElementById("usd-saved").textContent = "$" + Number(d.total_savings_usd).toFixed(4);
    document.getElementById("usd-spent").textContent = "spent: $" + Number(d.total_cost_usd).toFixed(4);
    document.getElementById("total-calls").textContent = fmtNum(d.local_calls + d.cloud_calls);
    document.getElementById("call-split").textContent = d.local_calls + " local · " + d.cloud_calls + " cloud · " + d.escalated_calls + " escalated";

    const ct = d.cache_tiers || {};
    document.getElementById("vram-bytes").textContent = fmtBytes(ct.vram_used_bytes || 0);
    document.getElementById("vram-hits").textContent = fmtNum(ct.vram_hits || 0);
    document.getElementById("vram-evict").textContent = fmtNum(ct.vram_evictions || 0);
    document.getElementById("ram-bytes").textContent = fmtBytes(ct.ram_used_bytes || 0);
    document.getElementById("ram-hits").textContent = fmtNum(ct.ram_hits || 0);
    document.getElementById("ram-evict").textContent = fmtNum(ct.ram_evictions || 0);
    document.getElementById("ssd-bytes").textContent = fmtBytes(ct.ssd_used_bytes || 0);
    document.getElementById("ssd-hits").textContent = fmtNum(ct.ssd_hits || 0);
    document.getElementById("misses").textContent = "misses: " + fmtNum(ct.misses || 0);

    const tbody = document.getElementById("recent-body");
    const recent = d.recent_requests || [];
    if (!recent.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted)">No requests yet.</td></tr>';
    } else {
      tbody.innerHTML = recent.slice().reverse().map((r) => {
        const hitCls = r.cache_tier === "miss" ? "miss" : "hit";
        const warnText = (r.audit_warnings && r.audit_warnings.length) ? r.audit_warnings.length + " warn" : "0";
        return `<tr>
          <td>${r.endpoint}</td>
          <td>${r.backend}</td>
          <td><span class="badge ${hitCls}">${r.cache_tier}</span></td>
          <td>${fmtNum(r.cached_tokens)} / ${fmtNum(r.input_tokens)}</td>
          <td>${(r.cache_hit_rate * 100).toFixed(1)}%</td>
          <td>${Number(r.ttft_ms).toFixed(1)} ms</td>
          <td>${r.route_reason || "-"}</td>
          <td class="${r.audit_warnings && r.audit_warnings.length ? 'warn' : ''}">${warnText}</td>
        </tr>`;
      }).join("");
    }
  } catch (e) {
    document.getElementById("status-dot").style.background = "var(--danger)";
  }
}

document.getElementById("toggle-poll").onclick = () => {
  polling = !polling;
  document.getElementById("toggle-poll").textContent = polling ? "Pause" : "Resume";
};
document.getElementById("refresh-now").onclick = refresh;
document.getElementById("run-audit").onclick = async () => {
  const res = await fetch("/v1/audit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      system_instruction: document.getElementById("audit-sys").value,
      user_query: document.getElementById("audit-query").value
    })
  });
  document.getElementById("audit-out").textContent = JSON.stringify(await res.json(), null, 2);
};

refresh();
setInterval(() => { if (polling) refresh(); }, 2000);
</script>
</body>
</html>
"""
