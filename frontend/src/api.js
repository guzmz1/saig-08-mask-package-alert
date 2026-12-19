const API_BASE = "";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => request("/api/health"),
  getConfig: (simulateTime = "") =>
    request(`/api/config${simulateTime ? `?simulate_time=${encodeURIComponent(simulateTime)}` : ""}`),
  updateConfig: (payload) =>
    request("/api/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }),
  getAuditLogs: (limit = 30) => request(`/api/audit-logs?limit=${limit}`),
  getStats: () => request("/api/stats"),
  getAlerts: (status = "all", alertType = "all") =>
    request(`/api/alerts?status=${encodeURIComponent(status)}&alert_type=${encodeURIComponent(alertType)}`),
  reviewAlert: (alertId, payload) =>
    request(`/api/alerts/${alertId}/review`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }),
  getRecords: (limit = 30) => request(`/api/records?limit=${limit}`),
  getStaySessions: () => request("/api/stay-sessions"),
  clearStaySessions: () => request("/api/stay-sessions", { method: "DELETE" }),
  getSamples: () => request("/api/samples"),
  detectSingle: (formData) =>
    request("/api/detect/single", {
      method: "POST",
      body: formData
    }),
  detectSequence: (formData) =>
    request("/api/detect/sequence", {
      method: "POST",
      body: formData
    })
};
