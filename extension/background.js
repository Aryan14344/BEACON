// PhishBP Chrome Extension — Background Service Worker (Manifest V3)

const API_ENDPOINT = "http://127.0.0.1:8000/predict";

// 1. Listen for top-level navigation commits (captures newly loaded URLs)
chrome.webNavigation.onCommitted.addListener((details) => {
  if (details.frameId === 0 && details.url && details.url.startsWith("http")) {
    inspectUrl(details.url, details.tabId);
  }
});

// 2. Listen for tab updates as backup
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "complete" && tab.url && tab.url.startsWith("http")) {
    inspectUrl(tab.url, tabId);
  }
});

async function inspectUrl(url, tabId) {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 4000);

    const response = await fetch(API_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: url }),
      signal: controller.signal
    });
    clearTimeout(timeoutId);

    if (!response.ok) return;

    const data = await response.json();

    // Cache latest status for popup keyed by tabId
    const key = `tab_${tabId}`;
    await chrome.storage.local.set({ [key]: data });

    // Compute threat score percentage (e.g. 0%, 15%, 98%)
    const pct = Math.round((data.phishing_score || 0) * 100);
    const badgeText = `${pct}%`;

    // Update Toolbar Badge with exact percentage
    chrome.action.setBadgeText({ text: badgeText, tabId: tabId });

    if (chrome.action.setBadgeTextColor) {
      chrome.action.setBadgeTextColor({ color: "#FFFFFF", tabId: tabId });
    }

    if (data.verdict === "PHISHING" || pct >= 65) {
      chrome.action.setBadgeBackgroundColor({ color: "#D32F2F", tabId: tabId }); // Red
    } else if (data.verdict === "SUSPICIOUS" || pct >= 25) {
      chrome.action.setBadgeBackgroundColor({ color: "#E65100", tabId: tabId }); // Orange
    } else {
      chrome.action.setBadgeBackgroundColor({ color: "#2E7D32", tabId: tabId }); // Green
    }
  } catch (err) {
    console.debug("PhishBP Server offline or query skipped:", err.message);
  }
}
