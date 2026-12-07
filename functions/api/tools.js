import { requireIdentity } from "../_shared/auth.js";
import { calculate } from "../_shared/calculator.js";
import { json, readJson } from "../_shared/http.js";

export async function onRequestPost({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ error: "Требуется авторизация." }, 401);
  let body;
  try { body = await readJson(request, 5_000); } catch (error) { return json({ error: error.message }, 400); }
  if (body.tool === "calculator") {
    try { return json({ tool: "calculator", expression: body.expression, result: calculate(body.expression) }); }
    catch (error) { return json({ error: error.message }, 400); }
  }
  if (body.tool === "time") {
    const timezone = typeof body.timezone === "string" && body.timezone.length < 80 ? body.timezone : "UTC";
    try {
      return json({ tool: "time", iso: new Date().toISOString(), local: new Intl.DateTimeFormat("ru-RU", {
        dateStyle: "full", timeStyle: "long", timeZone: timezone
      }).format(new Date()), timezone });
    } catch { return json({ error: "Неизвестный часовой пояс." }, 400); }
  }
  return json({ error: "Неизвестный инструмент. Доступны calculator и time." }, 400);
}
