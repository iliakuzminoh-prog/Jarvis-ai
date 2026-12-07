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
const RATE_WINDOW_MS = 60_000;
const RATE_LIMIT = 18;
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
  res.setHeader(
    "Content-Security-Policy",
    "default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; manifest-src 'self'; worker-src 'self'"
  );
}

function constantTimeEqual(actual, expected) {
  if (typeof actual !== "string" || typeof expected !== "string") return false;
  const left = Buffer.from(actual);
  const right = Buffer.from(expected);
  return left.length === right.length && timingSafeEqual(left, right);
}

function authorized(req, env) {
  const expected = String(env.JARVIS_WEB_ACCESS_KEY || "");
  const header = String(req.headers.authorization || "");
  return expected.length >= 32 && header.startsWith("Bearer ") &&
    constantTimeEqual(header.slice(7), expected);
}

function clientKey(req) {
  const forwarded = String(req.headers["x-forwarded-for"] || "");
  const values = forwarded.split(",").map(value => value.trim()).filter(Boolean);
  return values.at(-1) || String(req.socket.remoteAddress || "unknown");
}

function allowRequest(req) {
  const now = Date.now();
  const key = clientKey(req);
  let bucket = rateBuckets.get(key);
  if (!bucket || now - bucket.start >= RATE_WINDOW_MS) {
    bucket = { start: now, count: 0 };
    rateBuckets.set(key, bucket);
  }
  bucket.count += 1;
  if (rateBuckets.size > 2_000) {
    for (const [ip, item] of rateBuckets) {
      if (now - item.start >= RATE_WINDOW_MS) rateBuckets.delete(ip);
    }
  }
  return bucket.count <= RATE_LIMIT;
}

function requireAccess(req, res, env) {
  if (String(env.JARVIS_WEB_ACCESS_KEY || "").length < 32) {
    json(res, 503, { error: "Сервер доступа не настроен. Администратору нужно задать код доступа Jarvis в Render." });
    return false;
  }
  if (!authorized(req, env)) {
    json(res, 401, { error: "Нужен личный код доступа Jarvis. Открой настройки и введи код, который выдан для этого сайта." });
    return false;
  }
  if (!allowRequest(req)) {
    json(res, 429, { error: "Слишком много запросов с этого подключения. Подожди минуту." });
    return false;
  }
  return true;
}

async function readJson(req, maxBytes = 300_000) {
  const declared = Number(req.headers["content-length"] || 0);
  if (declared > maxBytes) throw Object.assign(new Error("Запрос слишком большой."), { status: 413 });
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > maxBytes) throw Object.assign(new Error("Запрос слишком большой."), { status: 413 });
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
  let hasUser = false;
  for (const message of messages) {
    if (!message || !allowed.has(message.role) || typeof message.content !== "string") {
      return "Сообщение имеет неверный формат.";
    }
    if (message.content.length > 16_000) return "Одно сообщение превышает лимит 16 000 символов.";
    total += message.content.length;
    if (message.role === "user" && message.content.trim()) hasUser = true;
  }
  if (!hasUser) return "Добавь хотя бы одно непустое сообщение.";
  if (total > 90_000) return "Слишком большой контекст диалога.";
  return null;
}

function secureEndpoint(value, name) {
  let target;
  try {
    target = new URL(String(value || ""));
  } catch {
    throw new Error(name + ": адрес не задан или имеет неверный формат.");
  }
  if (target.protocol !== "https:" && !["localhost", "127.0.0.1", "::1"].includes(target.hostname)) {
    throw new Error(name + ": для удалённого сервера обязателен HTTPS.");
  }
  return target;
}

async function parseUpstream(response, name) {
  const raw = await response.text();
  if (!response.ok) throw new Error(name + " вернул HTTP " + response.status + ".");
  try {
    return JSON.parse(raw);
  } catch {
    throw new Error(name + " вернул некорректный JSON.");
  }
}

function featureFlags(env) {
  return {
    chat: Boolean(env.JARVIS_INFERENCE_URL),
    search: Boolean(env.JARVIS_SEARCH_URL),
    vision: Boolean(env.JARVIS_VISION_URL),
    documents: Boolean(env.JARVIS_DOCUMENT_URL),
    imageGeneration: Boolean(env.JARVIS_IMAGE_URL),
    ownBrainCheckpoint: Boolean(env.JARVIS_CHECKPOINT_PATH && env.JARVIS_TOKENIZER_PATH)
  };
}

async function health(res, env) {
  const features = featureFlags(env);
  if (!env.JARVIS_INFERENCE_URL) {
    return json(res, 200, {
      ok: true, site: "online", inference: "not_configured",
      configured: false, model: env.JARVIS_MODEL_NAME || null,
      features
    });
  }
  try {
    const target = secureEndpoint(env.JARVIS_INFERENCE_URL, "Inference endpoint");
    if (target.pathname.endsWith("/v1/chat/completions")) {
      target.pathname = target.pathname.slice(0, -"/v1/chat/completions".length) + "/health";
    } else {
      target.pathname = target.pathname.replace(/\/$/, "") + "/health";
    }
    target.search = "";
    const headers = {};
    if (env.JARVIS_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_API_KEY;
    const upstream = await fetch(target, { headers, signal: AbortSignal.timeout(8_000) });
    const data = await upstream.json().catch(() => ({}));
    return json(res, 200, {
      ok: true, site: "online", configured: upstream.ok,
      inference: upstream.ok ? "ready" : "unavailable",
      model: data.model || env.JARVIS_MODEL_NAME || null,
      device: data.device || null,
      parameters: data.parameters || null,
      features
    });
  } catch {
    return json(res, 200, {
      ok: true, site: "online", configured: false,
      inference: "unavailable", features
    });
  }
}

async function chat(req, res, env) {
  if (!requireAccess(req, res, env)) return;
  if (!env.JARVIS_INFERENCE_URL) {
    return json(res, 503, {
      error: "Модель Jarvis пока не подключена. В репозитории есть архитектура собственного Transformer, но готовых обученных весов пока нет."
    });
  }
  let body;
  try { body = await readJson(req, 350_000); }
  catch (error) { return json(res, error.status || 400, { error: error.message }); }
  const invalid = validateMessages(body.messages);
  if (invalid) return json(res, 400, { error: invalid });

  let target;
  try { target = secureEndpoint(env.JARVIS_INFERENCE_URL, "Inference endpoint"); }
  catch (error) { return json(res, 500, { error: error.message }); }

  const headers = { "Content-Type": "application/json", Accept: "application/json" };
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
      return json(res, 502, { error: "Inference-сервер вернул HTTP " + upstream.status + ": " + raw.slice(0, 360) });
    }
    let payload;
    try { payload = JSON.parse(raw); }
    catch { return json(res, 502, { error: "Inference-сервер вернул ответ не в формате JSON." }); }
    return json(res, 200, payload);
  } catch (error) {
    return json(res, error?.name === "TimeoutError" ? 504 : 502, {
      error: error?.name === "TimeoutError" ? "Модель не ответила за 120 секунд." : "Не удалось связаться с inference-сервером."
    });
  }
}

async function search(req, res, env) {
  if (!requireAccess(req, res, env)) return;
  if (!env.JARVIS_SEARCH_URL) return json(res, 503, { error: "Поиск ещё не подключён к серверному поисковому провайдеру." });
  let body;
  try { body = await readJson(req, 8_000); }
  catch (error) { return json(res, error.status || 400, { error: error.message }); }
  const query = typeof body.query === "string" ? body.query.trim().slice(0, 240) : "";
  if (query.length < 2) return json(res, 400, { error: "Поисковый запрос слишком короткий." });

  try {
    const target = secureEndpoint(env.JARVIS_SEARCH_URL, "Search endpoint");
    target.searchParams.set("q", query);
    target.searchParams.set("format", "json");
    const headers = { Accept: "application/json" };
    if (env.JARVIS_SEARCH_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_SEARCH_API_KEY;
    const upstream = await fetch(target, { headers, signal: AbortSignal.timeout(18_000) });
    const data = await parseUpstream(upstream, "Поисковый сервис");
    const results = (Array.isArray(data.results) ? data.results : []).slice(0, 8).map(item => {
      let url = "";
      try {
        const parsed = new URL(String(item.url || ""));
        if (parsed.protocol === "https:" || parsed.protocol === "http:") url = parsed.href;
      } catch {}
      return {
        title: String(item.title || "Без заголовка").slice(0, 220),
        url,
        snippet: String(item.content || item.snippet || "").slice(0, 800),
        source: String(item.engine || item.source || "").slice(0, 80)
      };
    }).filter(item => item.url);
    return json(res, 200, { query, results });
  } catch (error) {
    return json(res, 502, { error: error.message || "Ошибка поискового сервиса." });
  }
}

async function documentExtract(req, res, env) {
  if (!requireAccess(req, res, env)) return;
  if (!env.JARVIS_DOCUMENT_URL) return json(res, 503, { error: "Извлечение PDF/DOCX не подключено." });
  let body;
  try { body = await readJson(req, 8_000_000); }
  catch (error) { return json(res, error.status || 400, { error: error.message }); }
  if (typeof body.fileBase64 !== "string" || body.fileBase64.length > 7_000_000) {
    return json(res, 400, { error: "Файл слишком большой или повреждён." });
  }
  const mimeType = String(body.mimeType || "");
  if (!["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"].includes(mimeType)) {
    return json(res, 400, { error: "Поддерживаются только PDF и DOCX." });
  }
  try {
    const target = secureEndpoint(env.JARVIS_DOCUMENT_URL, "Document endpoint");
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_DOCUMENT_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_DOCUMENT_API_KEY;
    const upstream = await fetch(target, {
      method: "POST", headers,
      body: JSON.stringify({
        filename: String(body.filename || "document").slice(0, 180),
        mime_type: mimeType,
        file_base64: body.fileBase64
      }),
      signal: AbortSignal.timeout(90_000)
    });
    const data = await parseUpstream(upstream, "Document service");
    if (typeof data.text !== "string" || !data.text.trim()) return json(res, 502, { error: "Сервис не извлёк текст документа." });
    return json(res, 200, { text: data.text.slice(0, 180_000), pages: Number(data.pages) || null });
  } catch (error) {
    return json(res, 502, { error: error.message || "Не удалось обработать документ." });
  }
}

async function vision(req, res, env) {
  if (!requireAccess(req, res, env)) return;
  if (!env.JARVIS_VISION_URL) return json(res, 503, { error: "Анализ изображений не подключён." });
  let body;
  try { body = await readJson(req, 4_800_000); }
  catch (error) { return json(res, error.status || 400, { error: error.message }); }
  if (typeof body.image !== "string" ||
      !/^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/.test(body.image) ||
      body.image.length > 4_500_000) {
    return json(res, 400, { error: "Ожидается PNG, JPEG или WebP размером не более 3 МБ." });
  }
  try {
    const target = secureEndpoint(env.JARVIS_VISION_URL, "Vision endpoint");
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_VISION_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_VISION_API_KEY;
    const upstream = await fetch(target, {
      method: "POST", headers,
      body: JSON.stringify({
        model: env.JARVIS_VISION_MODEL || "vision",
        prompt: String(body.prompt || "Опиши изображение.").slice(0, 1_500),
        image: body.image
      }),
      signal: AbortSignal.timeout(90_000)
    });
    const data = await parseUpstream(upstream, "Vision service");
    const description = data.description || data.text || data.choices?.[0]?.message?.content;
    if (typeof description !== "string" || !description.trim()) return json(res, 502, { error: "Vision не вернул описание." });
    return json(res, 200, { description });
  } catch (error) {
    return json(res, 502, { error: error.message || "Не удалось связаться с Vision." });
  }
}

async function imageGenerate(req, res, env) {
  if (!requireAccess(req, res, env)) return;
  if (!env.JARVIS_IMAGE_URL) return json(res, 503, { error: "Генератор изображений не подключён." });
  let body;
  try { body = await readJson(req, 12_000); }
  catch (error) { return json(res, error.status || 400, { error: error.message }); }
  const prompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
  if (prompt.length < 3 || prompt.length > 1_500) return json(res, 400, { error: "Опиши изображение в пределах 1 500 символов." });
  try {
    const target = secureEndpoint(env.JARVIS_IMAGE_URL, "Image endpoint");
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_IMAGE_API_KEY) headers.Authorization = "Bearer " + env.JARVIS_IMAGE_API_KEY;
    const upstream = await fetch(target, {
      method: "POST", headers,
      body: JSON.stringify({
        model: env.JARVIS_IMAGE_MODEL || "default",
        prompt, n: 1, size: "1024x1024", response_format: "b64_json"
      }),
      signal: AbortSignal.timeout(120_000)
    });
    const data = await parseUpstream(upstream, "Image service");
    const item = data.data?.[0];
    if (!item || (!item.b64_json && !item.url)) return json(res, 502, { error: "Сервис не вернул изображение." });
    let safeUrl = null;
    if (item.url) {
      try {
        const parsed = new URL(item.url);
        if (parsed.protocol === "https:") safeUrl = parsed.href;
      } catch {}
    }
    if (!item.b64_json && !safeUrl) return json(res, 502, { error: "Сервис вернул небезопасную ссылку." });
    return json(res, 200, {
      created: true,
      image: item.b64_json ? "data:image/png;base64," + item.b64_json : null,
      url: safeUrl
    });
  } catch (error) {
    return json(res, 502, { error: error.message || "Не удалось связаться с генератором." });
  }
}

function safeStaticPath(urlPath) {
  let decoded;
  try { decoded = decodeURIComponent(urlPath); }
  catch { return null; }
  if (decoded.includes("\0") || decoded.includes("\\")) return null;
  const relative = decoded === "/" ? "index.html" : decoded.replace(/^\/+/, "");
  const resolved = path.resolve(WEB_ROOT, relative);
  return resolved === WEB_ROOT || resolved.startsWith(WEB_ROOT + path.sep) ? resolved : null;
}

export function createJarvisServer(env = process.env) {
  return http.createServer(async (req, res) => {
    securityHeaders(res);
    const origin = req.headers.origin;
    if (origin) {
      let originHost = "";
      try { originHost = new URL(origin).host; } catch {}
      if (originHost !== req.headers.host) return json(res, 403, { error: "Cross-origin запрос отклонён." });
    }
    const url = new URL(req.url || "/", "http://localhost");
    if (req.method === "GET" && ["/api/health", "/health"].includes(url.pathname)) {
      return health(res, env);
    }
    if (req.method === "GET" && url.pathname === "/api/status") {
      return json(res, 200, { site: "online", model: env.JARVIS_MODEL_NAME || null, features: featureFlags(env) });
    }
    if (req.method === "POST" && url.pathname === "/api/chat") return chat(req, res, env);
    if (req.method === "POST" && url.pathname === "/api/search") return search(req, res, env);
    if (req.method === "POST" && url.pathname === "/api/document") return documentExtract(req, res, env);
    if (req.method === "POST" && url.pathname === "/api/vision") return vision(req, res, env);
    if (req.method === "POST" && url.pathname === "/api/image") return imageGenerate(req, res, env);
    if (url.pathname.startsWith("/api/")) return json(res, 404, { error: "API endpoint не найден." });
    if (req.method !== "GET" && req.method !== "HEAD") return json(res, 405, { error: "Метод не поддерживается." });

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
  server.listen(port, "0.0.0.0", () => console.log("Jarvis web listening on 0.0.0.0:" + port));
  for (const signal of ["SIGINT", "SIGTERM"]) {
    process.on(signal, () => server.close(() => process.exit(0)));
  }
}
