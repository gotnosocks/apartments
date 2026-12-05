const DEFAULT_SERVER = "http://thelio.tail3983e0.ts.net:8600";

const serverInput = document.getElementById("server");
const contentEl = document.getElementById("content");
const subEl = document.getElementById("sub");
const refreshBtn = document.getElementById("refresh");

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeServerBase(raw) {
  try {
    const u = new URL((raw || DEFAULT_SERVER).trim());
    if (u.protocol === "http:" || u.protocol === "https:") {
      return u.origin + u.pathname.replace(/\/+$/, "");
    }
  } catch (_) {}
  return DEFAULT_SERVER;
}

function usd(v) {
  if (v == null || !Number.isFinite(Number(v))) return "—";
  return "$" + Math.round(Number(v)).toLocaleString("en-US");
}

function bedsLabel(b) {
  if (b == null) return "";
  const n = Number(b);
  if (n === 0) return "Studio";
  return `${n} BR`;
}

function parseStreetEasyUrl(rawUrl) {
  try {
    const u = new URL(rawUrl);
    if (u.hostname !== "streeteasy.com" && !u.hostname.endsWith(".streeteasy.com")) return null;
    const parts = u.pathname.split("/").filter(Boolean);
    if (parts[0] === "rental" && /^\d+$/.test(parts[1] || "")) {
      return { url: rawUrl, kind: "rental", id: parts[1] };
    }
    if (parts[0] === "building" && parts[1]) {
      return { url: rawUrl, kind: "building", slug: parts[1], unit: parts[2] || "" };
    }
  } catch (_) {}
  return null;
}

async function readPagePrice(tabId) {
  try {
    const res = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => {
        const priceEl = document.querySelector('[data-testid="price"], .price, [class*="Price"]');
        const src = priceEl?.textContent || "";
        const m = src.match(/\$\s*([1-9][0-9,]{2,5})\b/);
        if (!m) return null;
        const val = Number(m[1].replace(/,/g, ""));
        return val >= 500 && val <= 100000 ? val : null;
      },
    });
    return res?.[0]?.result ?? null;
  } catch (_) {
    return null;
  }
}

function renderRangeSvg(quantiles, price) {
  const keys = ["lo95", "lo80", "lo50", "median", "hi50", "hi80", "hi95"];
  if (!keys.every((k) => quantiles[k] != null && Number.isFinite(Number(quantiles[k])))) {
    return "";
  }
  const vals = [quantiles.lo95, quantiles.hi95, price].filter((v) => v != null && Number.isFinite(Number(v)));
  if (vals.length < 2) return "";
  const minV = Math.min(...vals) * 0.96;
  const maxV = Math.max(...vals) * 1.04;
  const x = (v) => 10 + ((v - minV) / Math.max(maxV - minV, 1)) * 280;
  const xLo95 = x(quantiles.lo95), xHi95 = x(quantiles.hi95);
  const xLo80 = x(quantiles.lo80), xHi80 = x(quantiles.hi80);
  const xLo50 = x(quantiles.lo50), xHi50 = x(quantiles.hi50);
  const xMed = x(quantiles.median);
  const dot = price != null
    ? `<circle cx="${x(price).toFixed(1)}" cy="22" r="5" fill="#cf222e" stroke="#fff" stroke-width="1.5"/>`
    : "";
  return `
    <svg class="range-svg" viewBox="0 0 300 46" role="img" aria-label="Fair rent range">
      <line x1="${xLo95.toFixed(1)}" y1="22" x2="${xHi95.toFixed(1)}" y2="22" stroke="#8b949e" stroke-width="2" opacity="0.6"/>
      <rect x="${xLo80.toFixed(1)}" y="16" width="${Math.max(2, xHi80 - xLo80).toFixed(1)}" height="12" rx="3" fill="#0969da" opacity="0.28"/>
      <rect x="${xLo50.toFixed(1)}" y="13" width="${Math.max(2, xHi50 - xLo50).toFixed(1)}" height="18" rx="3" fill="#0969da" opacity="0.55"/>
      <line x1="${xMed.toFixed(1)}" y1="9" x2="${xMed.toFixed(1)}" y2="35" stroke="#0969da" stroke-width="2"/>
      ${dot}
      <text x="${xLo80.toFixed(1)}" y="44" font-size="9" fill="#59636e" text-anchor="middle">${esc(usd(quantiles.lo80))}</text>
      <text x="${xMed.toFixed(1)}" y="9" font-size="9" fill="#0969da" text-anchor="middle">${esc(usd(quantiles.median))}</text>
      <text x="${xHi80.toFixed(1)}" y="44" font-size="9" fill="#59636e" text-anchor="middle">${esc(usd(quantiles.hi80))}</text>
    </svg>`;
}

function renderResult(data, serverBase) {
  if (!data || data.status === "unavailable") {
    contentEl.innerHTML = `<div class="card"><h2>Model unavailable</h2><p class="muted">${esc(data?.error || "Published price-now data is currently unavailable.")}</p></div>`;
    return;
  }
  if (data.status === "not_found") {
    contentEl.innerHTML = `<div class="card"><h2>Not in model yet</h2><p class="muted">This listing or building isn't in the current snapshot (${esc(data.scoring_day || "latest")}).</p></div>`;
    return;
  }
  if (data.status === "ambiguous") {
    const rows = (data.candidates || [])
      .slice(0, 12)
      .map(
        (c) => `<tr><td>${esc(c.unit || "—")}</td><td>${esc(bedsLabel(c.bedrooms))}</td><td class="num">${esc(usd(c.median))}</td></tr>`
      )
      .join("");
    contentEl.innerHTML = `<div class="card"><h2>Pick a unit on StreetEasy</h2><p class="muted">Multiple units in this building — click into a specific unit page for its exact estimate.</p><table><thead><tr><th>Unit</th><th>Beds</th><th class="num">Middle</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    return;
  }
  if (data.status !== "ok" || !data.apartment) {
    contentEl.innerHTML = `<div class="card"><h2>Unexpected response</h2><p class="muted">Could not read apartment data from the server.</p></div>`;
    return;
  }

  const apt = data.apartment;
  const q = apt.quantiles || {};
  const ev = data.evaluation;
  const sp = data.speed;
  const deal = data.deal;
  const trend = data.building_trend;

  const cautionsHtml = (deal?.cautions || []).length
    ? `<div class="card"><h2>Cautions</h2>${deal.cautions
        .map((c) => `<span class="pill pill-warn" title="${esc(c.detail)}">${esc(c.label)}</span>`)
        .join("")}</div>`
    : "";

  const speedHtml = sp
    ? `<div class="speed-box ${esc(sp.urgency_tone || "steady")}">
         <div><span class="pill pill-${esc(sp.urgency_tone || "steady")}">${esc(sp.urgency)}</span></div>
         <div><strong>Est. time to lease:</strong> ~${esc(sp.expected_median_days)} days median
           ${sp.share_gone_14d_pct != null ? `(${esc(sp.share_gone_14d_pct)}% gone in 14d)` : ""}</div>
         <div class="muted">Price-cut chance: ${esc(sp.share_cut_pct ?? "—")}%
           ${sp.days_on_market != null ? `· Listed ${esc(sp.days_on_market)}d so far` : ""}
           ${sp.stale_warning ? " · Sitting unusually long for a low ask!" : ""}</div>
       </div>`
    : "";

  const histRows = (data.unit_history || [])
    .slice(0, 5)
    .map((r) => `<tr><td>${esc(r.day || "—")}</td><td class="num">${esc(usd(r.ask))}</td></tr>`)
    .join("");
  const histHtml = histRows
    ? `<div class="card"><h2>Unit's past asks</h2><table><thead><tr><th>Date</th><th class="num">Ask</th></tr></thead><tbody>${histRows}</tbody></table></div>`
    : "";

  const compRows = (data.building_comps || [])
    .slice(0, 6)
    .map((r) => `<tr><td>${esc(r.unit || "—")}</td><td>${esc(r.day || "—")}</td><td class="num">${esc(usd(r.ask))}</td></tr>`)
    .join("");
  const yoyText = trend?.yoy_pct != null ? `, ${trend.yoy_pct >= 0 ? "+" : ""}${esc(trend.yoy_pct)}% YoY` : "";
  const trendLine = trend
    ? `<div class="muted" style="margin-bottom:4px;">Last 12 mo median: ${esc(usd(trend.recent_median))} (${esc(trend.recent_count)} ads${yoyText})</div>`
    : "";
  const compsHtml = compRows
    ? `<div class="card"><h2>Same-bedroom building comps</h2>${trendLine}<table><thead><tr><th>Unit</th><th>Date</th><th class="num">Ask</th></tr></thead><tbody>${compRows}</tbody></table></div>`
    : "";

  const base = safeServerBase(serverBase);
  const renewalUrl = `${base}/renewal?q=${encodeURIComponent(apt.listing_id)}${ev ? `&offer=${encodeURIComponent(ev.price)}` : ""}`;
  const aptUrl = `${base}/price-now/${encodeURIComponent(apt.listing_id)}`;

  contentEl.innerHTML = `
    <div class="card">
      <div class="apt-title">${esc(apt.address)}${apt.unit ? " · #" + esc(apt.unit) : ""}</div>
      <div class="muted">${esc(bedsLabel(apt.bedrooms))}${apt.neighbourhood ? " · " + esc(apt.neighbourhood) : ""} · ${apt.unit_ads ? esc(apt.unit_ads) + " prior unit ads" : "new to model (building comps)"}</div>
      ${ev ? `<div style="margin-top:6px;"><span class="pill pill-${esc(ev.tone)}">${esc(ev.verdict)}</span><span class="muted">${esc(ev.percentile)}th pct · ${ev.diff_dollars >= 0 ? "+" : ""}${esc(usd(ev.diff_dollars))} (${ev.diff_pct >= 0 ? "+" : ""}${esc(ev.diff_pct)}%) vs middle</span></div>` : ""}
      <div class="kpi-row">
        <div class="kpi"><div class="k">Model middle</div><div class="v">${esc(usd(q.median))}</div></div>
        <div class="kpi"><div class="k">Likely (80%) range</div><div class="v">${esc(usd(q.lo80))}–${esc(usd(q.hi80))}</div></div>
      </div>
      ${renderRangeSvg(q, ev ? ev.price : apt.last_ask)}
      ${ev && ev.cautious_saving_dollars > 0 ? `<div class="muted"><strong>Cautious saving:</strong> ${esc(usd(ev.cautious_saving_dollars))}/mo below 10th percentile</div>` : ""}
      ${speedHtml}
      <div class="links">
        <a href="${esc(aptUrl)}" target="_blank" rel="noopener noreferrer">Full breakdown ↗</a>
        <a href="${esc(renewalUrl)}" target="_blank" rel="noopener noreferrer">Renewal calculator ↗</a>
      </div>
    </div>
    ${cautionsHtml}
    ${histHtml}
    ${compsHtml}
  `;
}

let requestSeq = 0;

async function loadActiveTab() {
  const seq = ++requestSeq;
  const serverBase = safeServerBase(serverInput.value);
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (seq !== requestSeq || !tab?.url) return;
  const parsed = parseStreetEasyUrl(tab.url);
  if (!parsed) {
    subEl.textContent = "Navigate to a StreetEasy rental or unit page";
    return;
  }
  subEl.textContent = parsed.kind === "rental" ? `Rental #${parsed.id}` : `${parsed.slug}${parsed.unit ? " / " + parsed.unit : ""}`;
  contentEl.innerHTML = `<div class="card muted">Looking up estimate…</div>`;
  const pagePrice = parsed.kind === "rental" ? await readPagePrice(tab.id) : null;
  if (seq !== requestSeq) return;
  const qs = new URLSearchParams({ url: parsed.url });
  if (pagePrice) qs.set("ask", String(pagePrice));
  try {
    const resp = await fetch(`${serverBase}/api/lookup?${qs.toString()}`);
    if (seq !== requestSeq) return;
    let data = null;
    try {
      data = await resp.json();
    } catch (_) {}
    if (!resp.ok && (!data || data.status !== "unavailable")) {
      contentEl.innerHTML = `<div class="card"><h2>Server error (HTTP ${esc(resp.status)})</h2><p class="muted">${esc(data?.error || resp.statusText || "Request failed.")}</p></div>`;
      return;
    }
    renderResult(data, serverBase);
  } catch (err) {
    if (seq !== requestSeq) return;
    contentEl.innerHTML = `<div class="card"><h2>Could not reach server</h2><p class="muted">${esc(err.message || err)}<br>Check that NYC Rents is running at <code>${esc(serverBase)}</code>.</p></div>`;
  }
}

async function init() {
  const saved = await chrome.storage.local.get(["server"]);
  serverInput.value = safeServerBase(saved.server || DEFAULT_SERVER);
  serverInput.addEventListener("change", async () => {
    const clean = safeServerBase(serverInput.value);
    serverInput.value = clean;
    await chrome.storage.local.set({ server: clean });
    loadActiveTab();
  });
  refreshBtn.addEventListener("click", () => loadActiveTab());
  chrome.tabs.onActivated.addListener(() => loadActiveTab());
  chrome.tabs.onUpdated.addListener((_id, info, tab) => {
    if (tab.active && info.status === "complete") loadActiveTab();
  });
  loadActiveTab();
}

init();
