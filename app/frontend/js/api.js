// Thin fetch wrapper for the FastAPI backend (same origin).
export async function api(path, body, method) {
  const opts = { method: method || (body === undefined ? "GET" : "POST"), headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let res;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      res = await fetch(path, opts);
      break;
    } catch (e) {                       // network blip: retry (endpoints are idempotent at boundaries)
      if (attempt === 2) throw new Error("Network error. Check your connection and try again.");
      await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
    }
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

// crypto.randomUUID needs HTTPS; getRandomValues works on plain HTTP too.
export function uid() {
  const b = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

export const tzOffsetMin = () => -new Date().getTimezoneOffset();
export const localHour = () => { const d = new Date(); return d.getHours() + d.getMinutes() / 60; };
