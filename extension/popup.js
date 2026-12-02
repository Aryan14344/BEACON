// PhishBP Chrome Extension — Popup Controller

const API_ENDPOINT = "http://127.0.0.1:8000/predict";

document.addEventListener("DOMContentLoaded", async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.url) {
    showError("No active browser tab found.");
    return;
  }

  const url = tab.url;
  if (!url.startsWith("http://") && !url.startsWith("https://")) {
    showSystemPage(url);
    return;
  }

  // Set domain name
  try {
    const domain = new URL(url).hostname;
    document.getElementById("domain-val").textContent = domain;
  } catch (e) {
    document.getElementById("domain-val").textContent = url;
  }

  // 1. Check cached prediction from background worker
  const key = `tab_${tab.id}`;
  chrome.storage.local.get([key], async (result) => {
    const cachedData = result[key];
    if (cachedData && cachedData.url === url) {
      renderData(cachedData);
    } else {
      // 2. Cache miss — trigger live scan immediately
      await scanLiveUrl(url, tab.id);
    }
  });

  // Re-scan button handler
  document.getElementById("rescan-btn").addEventListener("click", () => {
    scanLiveUrl(url, tab.id);
  });
});

async function scanLiveUrl(url, tabId) {
  setLoading(true);
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 6000);

    const resp = await fetch(API_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: url }),
      signal: controller.signal
    });
    clearTimeout(timeout);

    if (!resp.ok) {
      throw new Error(`Server returned status ${resp.status}`);
    }

    const data = await resp.json();
    
    // Save to storage
    const key = `tab_${tabId}`;
    chrome.storage.local.set({ [key]: data });

    renderData(data);
  } catch (err) {
    showOffline(err.message);
  } finally {
    setLoading(false);
  }
}

function renderData(data) {
  document.getElementById("status-card").style.display = "block";
  document.getElementById("offline-card").style.display = "none";

  document.getElementById("domain-val").textContent = data.domain || "--";

  const pct = Math.round((data.phishing_score || 0) * 100);
  const scoreVal = document.getElementById("score-val");
  scoreVal.textContent = `${pct}%`;

  const fill = document.getElementById("score-fill");
  fill.style.width = `${pct}%`;

  const badge = document.getElementById("verdict-badge");
  badge.textContent = data.verdict;
  badge.className = `badge badge-${data.badge_color}`;

  const verdictSub = document.getElementById("verdict-sub");

  if (data.badge_color === "red") {
    fill.style.background = "#D32F2F";
    scoreVal.style.color = "#F87171";
    if (verdictSub) verdictSub.textContent = "High Phishing Threat";
  } else if (data.badge_color === "yellow") {
    fill.style.background = "#F57C00";
    scoreVal.style.color = "#FBBF24";
    if (verdictSub) verdictSub.textContent = "Potential Risk / Caution";
  } else {
    fill.style.background = "#2E7D32";
    scoreVal.style.color = "#4ADE80";
    if (verdictSub) verdictSub.textContent = "Verified Safe / Clean";
  }

  // DNS Telemetry
  document.getElementById("dns-status").textContent = data.dns_resolved ? "Live (A/NS records verified)" : "Unresolved / Inactive";
  document.getElementById("ip-val").textContent = (data.ips && data.ips.length > 0) ? data.ips.slice(0, 3).join(", ") : "None";
  document.getElementById("ns-val").textContent = (data.nameservers && data.nameservers.length > 0) ? data.nameservers.slice(0, 2).join(", ") : "None";

  // Risk Factors
  const riskCard = document.getElementById("risk-card");
  const riskList = document.getElementById("risk-list");
  riskList.innerHTML = "";
  if (data.top_risk_factors && data.top_risk_factors.length > 0) {
    data.top_risk_factors.forEach(r => {
      const li = document.createElement("li");
      li.textContent = r;
      riskList.appendChild(li);
    });
    riskCard.style.display = "block";
  } else {
    riskCard.style.display = "none";
  }
}

function setLoading(isLoading) {
  const btn = document.getElementById("rescan-btn");
  btn.textContent = isLoading ? "Analyzing..." : "Re-Scan URL";
  btn.disabled = isLoading;
}

function showOffline(msg) {
  document.getElementById("status-card").style.display = "none";
  document.getElementById("risk-card").style.display = "none";
  document.getElementById("offline-card").style.display = "block";
  document.getElementById("offline-msg").textContent = `Could not reach PhishBP Server (http://127.0.0.1:8000). Ensure 'python src/server/app.py' is running.`;
}

function showSystemPage(url) {
  document.getElementById("domain-val").textContent = "Browser System Page";
  document.getElementById("verdict-badge").textContent = "INTERNAL";
  document.getElementById("verdict-badge").className = "badge badge-green";
  document.getElementById("score-val").textContent = "0%";
  document.getElementById("dns-status").textContent = "Internal Chrome Tab";
}

function showError(msg) {
  document.getElementById("domain-val").textContent = msg;
}
