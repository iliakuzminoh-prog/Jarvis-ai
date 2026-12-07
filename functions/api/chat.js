const json = (data, status = 200) => Response.json(data, { status, headers: { "Cache-Control": "no-store" } });

export async function onRequestPost({ request, env }) {
  if (!env.JARVIS_INFERENCE_URL) return json({ error: "Сервер Jarvis не настроен: отсутствует JARVIS_INFERENCE_URL." }, 503);
  if (env.JARVIS_WEB_ACCESS_KEY) {
    const supplied = request.headers.get("Authorization") || "";
    if (supplied !== `Bearer ${env.JARVIS_WEB_ACCESS_KEY}`) return json({ error: "Доступ запрещён." }, 401);
  }
  let body;
  try { body = await request.json(); } catch { return json({ error: "Некорректный JSON." }, 400); }
  if (!Array.isArray(body.messages) || body.messages.length < 1 || body.messages.length > 22) return json({ error: "Ожидается массив из 1–22 сообщений." }, 400);
  const messages = [];
  for (const message of body.messages) {
    if (!message || !["user", "assistant"].includes(message.role) || typeof message.content !== "string") {
      return json({ error: "Некорректный формат сообщения." }, 400);
    }
    messages.push({ role: message.role, content: message.content.slice(0, 12000) });
  }
  const totalChars = messages.reduce((sum, item) => sum + item.content.length, 0);
  if (totalChars > 60000) return json({ error: "Слишком большой запрос (лимит 60 000 символов)." }, 413);
  let target;
  try { target = new URL(env.JARVIS_INFERENCE_URL); } catch { return json({ error: "JARVIS_INFERENCE_URL имеет неверный формат." }, 500); }
  if (target.protocol !== "https:" && target.hostname !== "localhost" && target.hostname !== "127.0.0.1") return json({ error: "Для удалённого inference-сервера требуется HTTPS." }, 500);
  const headers = { "Content-Type": "application/json" };
  if (env.JARVIS_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_API_KEY}`;
  try {
    const upstream = await fetch(target, { method: "POST", headers, body: JSON.stringify({ model: "jarvis", messages, stream: false }), signal: AbortSignal.timeout(90000) });
    const text = await upstream.text();
    if (!upstream.ok) return json({ error: `Inference-сервер ответил HTTP ${upstream.status}: ${text.slice(0, 400)}` }, 502);
    let data;
    try { data = JSON.parse(text); } catch { return json({ error: "Inference-сервер вернул не JSON." }, 502); }
    return json(data);
  } catch (error) {
    return json({ error: error.name === "TimeoutError" ? "Истекло время ожидания модели." : "Не удалось связаться с inference-сервером." }, 502);
  }
}