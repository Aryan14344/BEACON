// PhishBP Chrome Extension — Production Background Service Worker (Manifest V3)

const API_ENDPOINT = "http://127.0.0.1:8000/predict";

// 1. Listen for top-level navigation commits (reliable URL capture)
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

    if (!response.ok) {
      console.warn("PhishBP API error:", response.status);
      return;
    }

    const data = await response.json();

    // Cache latest status for popup keyed by tabId string
    const key = `tab_${tabId}`;
    await chrome.storage.local.set({ [key]: data });

    // Update Extension Toolbar Badge
    if (data.verdict === "PHISHING") {
      chrome.action.setBadgeText({ text: "DANGER", tabId: tabId });
      chrome.action.setBadgeBackgroundColor({ color: "#D32F2F", tabId: tabId });
    } else if (data.verdict === "SUSPICIOUS") {
      chrome.action.setBadgeText({ text: "WARN", tabId: tabId });
      chrome.action.setBadgeBackgroundColor({ color: "#F57C00", tabId: tabId });
    } else {
      chrome.action.setBadgeText({ text: "SAFE", tabId: tabId });
      chrome.action.setBadgeBackgroundColor({ color: "#388E3C", tabId: tabId });
    }
  } catch (err) {
    console.debug("PhishBP Server offline or query skipped:", err.message);
  }
}
