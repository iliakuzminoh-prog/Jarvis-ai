import { requireIdentity } from "../_shared/auth.js";
import { json, readJson, requireDatabase } from "../_shared/http.js";

export async function onRequestPost({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ error: "Нужен вход через защищённый Cloudflare Access." }, 401);
  if (!env.JARVIS_INFERENCE_URL) return json({ error: "Inference-сервер не настроен: добавь JARVIS_INFERENCE_URL." }, 503);
  let body;
  try { body = await readJson(request, 300_000); }
  catch (error) { return json({ error: error.message }, error instanceof RangeError ? 413 : 400); }
  if (!Array.isArray(body.messages) || body.messages.length < 1 || body.messages.length > 24) {
    return json({ error: "Ожидается от 1 до 24 сообщений." }, 400);
  }
  const allowedRoles = new Set(["system", "user", "assistant"]);
  const messages = [];
  for (const message of body.messages) {
    if (!message || !allowedRoles.has(message.role) || typeof message.content !== "string") {
      return json({ error: "Сообщение имеет неверный формат." }, 400);
    }
    messages.push({ role: message.role, content: message.content.slice(0, 16_000) });
  }
  if (!messages.some(message => message.role === "user" && message.content.trim())) {
    return json({ error: "Добавь хотя бы одно непустое сообщение пользователя." }, 400);
  }
  if (messages.reduce((sum, item) => sum + item.content.length, 0) > 90_000) {
    return json({ error: "Слишком большой контекст диалога." }, 413);
  }
  try {
    if (env.DB) {
      const row = await requireDatabase(env).prepare(
        "SELECT COUNT(*) AS n FROM usage_events WHERE user_id = ? AND event_type = 'chat' AND created_at >= datetime('now','-1 minute')"
      ).bind(identity.email).first();
      if ((row?.n || 0) >= 20) return json({ error: "Слишком много запросов. Подожди минуту." }, 429);
      await env.DB.prepare("INSERT INTO usage_events(user_id,event_type,created_at) VALUES(?,?,datetime('now'))")
        .bind(identity.email, "chat").run();
    }
    const target = new URL(env.JARVIS_INFERENCE_URL);
    if (target.protocol !== "https:" && !["localhost", "127.0.0.1"].includes(target.hostname)) {
      return json({ error: "Для удалённого inference-сервера требуется HTTPS." }, 500);
    }
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_API_KEY}`;
    const upstream = await fetch(target, {
      method: "POST", headers,
      body: JSON.stringify({
        model: env.JARVIS_MODEL_NAME || "jarvis",
        messages,
        max_tokens: Math.min(Number(body.max_tokens) || 512, 2048),
        temperature: Math.min(Math.max(Number(body.temperature) || 0.7, 0.05), 1.5),
        stream: false
      }),
      signal: AbortSignal.timeout(120_000)
    });
    const raw = await upstream.text();
    if (!upstream.ok) return json({ error: `Модель ответила HTTP ${upstream.status}: ${raw.slice(0, 500)}` }, 502);
    let response;
    try { response = JSON.parse(raw); } catch { return json({ error: "Inference-сервер вернул не JSON." }, 502); }
    return json(response);
  } catch (error) {
    if (error?.name === "TimeoutError") return json({ error: "Модель не ответила за 120 секунд." }, 504);
    return json({ error: "Ошибка соединения с inference-сервером." }, 502);
  }
}