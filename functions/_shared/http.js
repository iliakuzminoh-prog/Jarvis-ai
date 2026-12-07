export const json = (data, status = 200, extraHeaders = {}) =>
  Response.json(data, { status, headers: { "Cache-Control": "no-store", ...extraHeaders } });

export async function readJson(request, maxBytes = 1_000_000) {
  const declared = Number(request.headers.get("Content-Length") || 0);
  if (declared > maxBytes) throw new RangeError("Размер запроса превышает допустимый лимит.");
  const text = await request.text();
  if (new TextEncoder().encode(text).byteLength > maxBytes) throw new RangeError("Размер запроса превышает допустимый лимит.");
  try { return JSON.parse(text); } catch { throw new TypeError("Некорректный JSON."); }
}

export function requireDatabase(env) {
  if (!env.DB) throw new Error("Не настроена база данных D1 (binding DB).");
  return env.DB;
}

export function safeId(value) {
  return typeof value === "string" && /^[a-zA-Z0-9_-]{1,80}$/.test(value);
}

export function nowIso() { return new Date().toISOString(); }
