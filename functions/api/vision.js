import { requireIdentity } from "../_shared/auth.js";
import { json, readJson } from "../_shared/http.js";

export async function onRequestPost({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ error: "Требуется авторизация." }, 401);
  if (!env.JARVIS_VISION_URL) return json({ error: "Модель анализа изображений не подключена. Настрой JARVIS_VISION_URL." }, 503);
  let body;
  try { body = await readJson(request, 5_000_000); } catch (error) { return json({ error: error.message }, 413); }
  if (typeof body.image !== "string" || !/^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/.test(body.image) || body.image.length > 4_500_000) {
    return json({ error: "Ожидается изображение PNG, JPEG или WebP размером не более 3 МБ." }, 400);
  }
  const prompt = typeof body.prompt === "string" ? body.prompt.slice(0, 1500) : "Опиши содержимое изображения.";
  try {
    const target = new URL(env.JARVIS_VISION_URL);
    if (target.protocol !== "https:") return json({ error: "Vision endpoint должен использовать HTTPS." }, 500);
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_VISION_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_VISION_API_KEY}`;
    const upstream = await fetch(target, {
      method: "POST", headers,
      body: JSON.stringify({ model: env.JARVIS_VISION_MODEL || "vision", prompt, image: body.image }),
      signal: AbortSignal.timeout(90_000)
    });
    const text = await upstream.text();
    if (!upstream.ok) return json({ error: `Vision-сервис ответил HTTP ${upstream.status}: ${text.slice(0, 300)}` }, 502);
    let data;
    try { data = JSON.parse(text); } catch { return json({ error: "Vision-сервис вернул некорректный JSON." }, 502); }
    const description = data.description || data.text || data.choices?.[0]?.message?.content;
    if (typeof description !== "string" || !description.trim()) return json({ error: "Vision-сервис не вернул текстовое описание." }, 502);
    return json({ description });
  } catch (error) { return json({ error: error.name === "TimeoutError" ? "Анализ изображения превысил лимит времени." : "Не удалось связаться с vision-сервисом." }, 502); }
}
