import { requireIdentity } from "../_shared/auth.js";
import { json, readJson } from "../_shared/http.js";

export async function onRequestPost({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ error: "Требуется авторизация." }, 401);
  if (!env.JARVIS_DOCUMENT_URL) return json({ error: "Извлечение PDF/DOCX не настроено. Добавь серверный JARVIS_DOCUMENT_URL." }, 503);
  let body;
  try { body = await readJson(request, 8_000_000); } catch (error) { return json({ error: error.message }, 413); }
  if (typeof body.fileBase64 !== "string" || body.fileBase64.length > 7_000_000) return json({ error: "Файл слишком большой или повреждён." }, 400);
  const mimeType = String(body.mimeType || "");
  if (!["application/pdf","application/vnd.openxmlformats-officedocument.wordprocessingml.document"].includes(mimeType)) {
    return json({ error: "Поддерживаются только PDF и DOCX." }, 400);
  }
  try {
    const target = new URL(env.JARVIS_DOCUMENT_URL);
    if (target.protocol !== "https:") return json({ error: "Document endpoint должен использовать HTTPS." }, 500);
    const headers = { "Content-Type": "application/json" };
    if (env.JARVIS_DOCUMENT_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_DOCUMENT_API_KEY}`;
    const upstream = await fetch(target, { method: "POST", headers, body: JSON.stringify({
      filename: String(body.filename || "document").slice(0, 180), mime_type: mimeType, file_base64: body.fileBase64
    }), signal: AbortSignal.timeout(90_000) });
    const text = await upstream.text();
    if (!upstream.ok) return json({ error: `Сервис документов ответил HTTP ${upstream.status}.` }, 502);
    let data;
    try { data = JSON.parse(text); } catch { return json({ error: "Сервис документов вернул некорректный JSON." }, 502); }
    if (typeof data.text !== "string" || !data.text.trim()) return json({ error: "Сервис не извлёк текст." }, 502);
    return json({ text: data.text.slice(0, 180_000), pages: Number(data.pages) || null });
  } catch (error) { return json({ error: error.name === "TimeoutError" ? "Извлечение документа превысило лимит времени." : "Не удалось связаться с сервисом документов." }, 502); }
}
