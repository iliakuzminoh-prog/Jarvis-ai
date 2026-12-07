import { requireIdentity } from "../_shared/auth.js";
import { json, readJson } from "../_shared/http.js";

export async function onRequestPost({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ error: "Требуется авторизация." }, 401);
  if (!env.JARVIS_IMAGE_URL) return json({ error: "Генератор изображений не подключён. Настрой JARVIS_IMAGE_URL и JARVIS_IMAGE_API_KEY." }, 503);
  let body;
  try { body = await readJson(request, 12_000); } catch (error) { return json({ error: error.message }, 400); }
  if (typeof body.prompt !== "string" || body.prompt.trim().length < 3 || body.prompt.length > 1500) {
    return json({ error: "Промпт должен содержать от 3 до 1500 символов." }, 400);
  }
  try {
    const target = new URL(env.JARVIS_IMAGE_URL);
    if (target.protocol !== "https:") return json({ error: "Генератор должен использовать HTTPS." }, 500);
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_IMAGE_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_IMAGE_API_KEY}`;
    const upstream = await fetch(target, {
      method: "POST", headers,
      body: JSON.stringify({ model: env.JARVIS_IMAGE_MODEL || "default", prompt: body.prompt.trim(), n: 1, size: "1024x1024", response_format: "b64_json" }),
      signal: AbortSignal.timeout(120_000)
    });
    const text = await upstream.text();
    if (!upstream.ok) return json({ error: `Сервис генерации ответил HTTP ${upstream.status}: ${text.slice(0, 300)}` }, 502);
    let data;
    try { data = JSON.parse(text); } catch { return json({ error: "Сервис генерации вернул некорректный JSON." }, 502); }
    const item = data.data?.[0];
    if (!item || (!item.b64_json && !item.url)) return json({ error: "Сервис не вернул изображение." }, 502);
    return json({ created: true, image: item.b64_json ? `data:image/png;base64,${item.b64_json}` : null, url: item.url || null });
  } catch (error) {
    return json({ error: error.name === "TimeoutError" ? "Генерация превысила лимит времени." : "Не удалось связаться с генератором." }, 502);
  }
}
