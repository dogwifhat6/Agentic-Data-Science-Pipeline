// src/api.js
// Thin client for api_server.py. The run endpoint streams newline-delimited JSON
// (NDJSON) — one line per graph node update, ending with one {"type":"final"} line.
// Verified against the real backend during development (see conversation), not
// just written against the spec.

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export async function uploadFile(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: form });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `upload failed (${res.status})`);
  }
  return res.json(); // { path, file_type, sheets }
}

/**
 * Streams a graph run. Calls onEvent(parsedJsonLine) for every NDJSON line as it
 * arrives (type: "node" | "final" | "error"). Returns once the stream ends.
 */
export async function runRequest(payload, onEvent) {
  const res = await fetch(`${API_BASE}/api/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `run failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let newlineIdx;
    while ((newlineIdx = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newlineIdx).trim();
      buffer = buffer.slice(newlineIdx + 1);
      if (!line) continue;
      try {
        onEvent(JSON.parse(line));
      } catch {
        // a malformed line shouldn't kill the whole stream — skip it
      }
    }
  }
  // flush any trailing line without a final newline
  const rest = buffer.trim();
  if (rest) {
    try {
      onEvent(JSON.parse(rest));
    } catch {
      /* ignore */
    }
  }
}

export function downloadUrl(path) {
  return `${API_BASE}${path}`;
}
