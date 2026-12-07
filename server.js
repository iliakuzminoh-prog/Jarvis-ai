import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { timingSafeEqual } from "node:crypto";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.join(ROOT, "web");
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/manifest+json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".ico": "image/x-icon"
};
const MAX_BODY = 300_000;
const WINDOW_MS = 60_000;
const MAX_REQUESTS_PER_WINDOW = 20;
const rateBuckets = new Map();

function json(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff"
  });
  res.end(body);
}

function securityHeaders(res) {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Permissions-Policy", "microphone=(self)");
  res.setHeader("Content-Security-Policy", "default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'self'");
}

function equalSecret(actual, expected) {
  if (typeof actual !== "string" || typeof expected !== "string") return false;
  const left = Buffer.from(actual);
  const right = Buffer.from(expected);
  return left.length === right.length && timingSafeEqual(left, right);
}

function authorized(req, env) {
  const expected = String(env.JARVIS_WEB_ACCESS_KEY || "");
  if (expected.length < 32) return false;
  const supplied = req.headers.authorization || "";
  if (!supplied.startsWith("Bearer ")) return false;
  return equalSecret(supplied.slice(7), expected);
}

function clientIp(req) {
  // Render terminates TLS and supplies this header. It is used only for coarse rate limiting.
  return String(req.headers["x-forwarded-for"] || req.socket.remoteAddress || "unknown").split(",")[0].trim();
}

function checkRateLimit(req) {
  const now = Date.now();
  const key = clientIp(req);
  let bucket = rateBuckets.get(key);
  if (!bucket || now - bucket.startedAt >= WINDOW_MS) {
    bucket = { startedAt: now, count: 0 };
    rateBuckets.set(key, bucket);
  }
  bucket.count += 1;
  if (rateBuckets.size > 2_000) {
    for (const [ip, item] of rateBuckets) {
      if (now - item.startedAt >= WINDOW_MS) rateBuckets.delete(ip);
    }
  }
  return bucket.count <= MAX_REQUESTS_PER_WINDOW;
}

async function readJson(req) {
  const declared = Number(req.headers["content-length"] || 0);
  if (declared > MAX_BODY) throw Object.assign(new Error("Запрос слишком большой."), { status: 413 });
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY) throw Object.assign(new Error("Запрос слишком большой."), { status: 413 });
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    throw Object.assign(new Error("Некорректный JSON."), { status: 400 });
  }
}

function validateMessages(messages) {
  if (!Array.isArray(messages) || messages.length < 1 || messages.length > 24) {
    return "Ожидается от 1 до 24 сообщений.";
  }
  const allowed = new Set(["system", "user", "assistant"]);
  let total = 0;
  let hasUserMessage = false;
  for (const message of messages) {
    if (!message || !allowed.has(message.role) || typeof message.content !== "string") {
      return "Сообщение имеет неверный формат.";
    }
    if (message.content.length > 16_000) return "Одно сообщение превышает лимит 16 000 символов.";
    total += message.content.length;
    if (message.role === "user" && message.content.trim()) hasUserMessage = true;
  }
  if (!hasUserMessage) return "Добавь хотя бы одно непустое сообщение пользователя.";
  if (total > 90_000) return "Слишком большой контекст диалога.";
  return null;
}

function safeStaticPath(urlPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPath);
  } catch {
    return null;
  }
  if (decoded.includes("\\0") || decoded.includes("\\")) return null;
  const relative = decoded === "/" ? "index.html" : decoded.replace(/^\/+/, "");
  const resolved = path.resolve(WEB_ROOT, relative);
  return resolved === WEB_ROOT || resolved.startsWith(WEB_ROOT + path.sep) ? resolved : null;
}

async function handleHealth(res, env) {
  const endpoint = String(env.JARVIS_INFERENCE_URL || "").trim();
  if (!endpoint) {
    return json(res, 200, {
      ok: true,
      site: "online",
      configured: false,
      inference: "not_configured",
      model: env.JARVIS_MODEL_NAME || null
    });
  }
  try {
    const target = new URL(endpoint);
    if (target.protocol !== "https:" && !["localhost", "127.0.0.1"].includes(target.hostname)) {
      return json(res, 200, { ok: true, site: "online", configured: true, inference: "invalid_endpoint" });
    }
    target.pathname = target.pathname.endsWith("/v1/chat/completions")
      ? target.pathname.slice(0, -"/v1/chat/completions".length) + "/health"
      : target.pathname.replace(/\/$/, "") + "/health";
    target.search = "";
    const headers = {};
    if (env.JARVIS_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_API_KEY;
    const upstream = await fetch(target, { headers, signal: AbortSignal.timeout(8_000) });
    const data = await upstream.json().catch(() => ({}));
    return json(res, 200, {
      ok: true,
      site: "online",
      configured: upstream.ok,
      inference: upstream.ok ? "reachable" : "unavailable",
      model: data.model || env.JARVIS_MODEL_NAME || null,
      device: data.device || null
    });
  } catch {
    return json(res, 200, { ok: true, site: "online", configured: false, inference: "unavailable" });
  }
}

async function handleChat(req, res, env) {
  if (!env.JARVIS_WEB_ACCESS_KEY || String(env.JARVIS_WEB_ACCESS_KEY).length < 32) {
    return json(res, 503, { error: "Сервер ещё не настроен: администратору нужно задать JARVIS_WEB_ACCESS_KEY (не менее 32 символов)." });
  }
  if (!authorized(req, env)) return json(res, 401, { error: "Неверный или отсутствующий ключ доступа Jarvis." });
  if (!checkRateLimit(req)) return json(res, 429, { error: "Слишком много запросов. Подожди минуту." });
  const endpoint = String(env.JARVIS_INFERENCE_URL || "").trim();
  if (!endpoint) return json(res, 503, { error: "ИИ-модель ещё не подключена. Серверный endpoint JARVIS_INFERENCE_URL не настроен." });

  let body;
  try {
    body = await readJson(req);
  } catch (error) {
    return json(res, error.status || 400, { error: error.message });
  }
  const invalid = validateMessages(body.messages);
  if (invalid) return json(res, 400, { error: invalid });

  let target;
  try {
    target = new URL(endpoint);
  } catch {
    return json(res, 500, { error: "Адрес inference-сервера задан неверно." });
  }
  if (target.protocol !== "https:" && !["localhost", "127.0.0.1"].includes(target.hostname)) {
    return json(res, 500, { error: "Для удалённого inference-сервера требуется HTTPS." });
  }

  const headers = { "Content-Type": "application/json" };
  if (env.JARVIS_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_API_KEY;
  try {
    const upstream = await fetch(target, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: env.JARVIS_MODEL_NAME || "jarvis",
        messages: body.messages,
        max_tokens: Math.min(Math.max(Number(body.max_tokens) || 768, 1), 2048),
        temperature: Math.min(Math.max(Number(body.temperature) || 0.7, 0.05), 1.5),
        stream: false
      }),
      signal: AbortSignal.timeout(120_000)
    });
    const raw = await upstream.text();
    if (!upstream.ok) {
      return json(res, 502, { error: "Inference-сервер вернул HTTP " + upstream.status + ": " + raw.slice(0, 400) });
    }
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      return json(res, 502, { error: "Inference-сервер вернул ответ не в формате JSON." });
    }
    return json(res, 200, payload);
  } catch (error) {
    return json(res, error?.name === "TimeoutError" ? 504 : 502, {
      error: error?.name === "TimeoutError"
        ? "Модель не ответила за 120 секунд."
        : "Не удалось подключиться к inference-серверу."
    });
  }
}

export function createJarvisServer(env = process.env) {
  return http.createServer(async (req, res) => {
    securityHeaders(res);
    const origin = req.headers.origin;
    if (origin) {
      const host = req.headers.host;
      let originHost = "";
      try { originHost = new URL(origin).host; } catch {}
      if (originHost !== host) return json(res, 403, { error: "Cross-origin запрос отклонён." });
    }

    const url = new URL(req.url || "/", "http://localhost");
    if (req.method === "GET" && url.pathname === "/api/health") {
      return handleHealth(res, env);
    }
    if (req.method === "POST" && url.pathname === "/api/chat") {
      return handleChat(req, res, env);
    }
    if (url.pathname.startsWith("/api/")) {
      return json(res, 404, { error: "API endpoint не найден." });
    }
    if (req.method !== "GET" && req.method !== "HEAD") {
      return json(res, 405, { error: "Метод не поддерживается." });
    }

    const filePath = safeStaticPath(url.pathname);
    if (!filePath) return json(res, 400, { error: "Некорректный путь." });
    let stat;
    try {
      stat = await fs.promises.stat(filePath);
      if (!stat.isFile()) throw new Error("Not a file");
    } catch {
      return json(res, 404, { error: "Файл не найден." });
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME[ext] || "application/octet-stream",
      "Content-Length": stat.size,
      "Cache-Control": ext === ".html" ? "no-cache" : "public, max-age=3600"
    });
    if (req.method === "HEAD") return res.end();
    const stream = fs.createReadStream(filePath);
    stream.on("error", () => {
      if (!res.headersSent) json(res, 500, { error: "Ошибка чтения файла." });
      else res.destroy();
    });
    stream.pipe(res);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT) || 10000;
  const server = createJarvisServer();
  server.listen(port, "0.0.0.0", () => {
    console.log("Jarvis web listening on 0.0.0.0:" + port);
  });
  for (const signal of ["SIGINT", "SIGTERM"]) {
    process.on(signal, () => server.close(() => process.exit(0)));
  }
}
