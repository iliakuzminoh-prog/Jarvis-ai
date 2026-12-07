import { requireIdentity } from "../_shared/auth.js";
import { json } from "../_shared/http.js";

export async function onRequestGet({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ error: "Требуется авторизация." }, 401);
  return json({
    active: env.JARVIS_MODEL_NAME || (env.JARVIS_INFERENCE_URL ? "Connected inference endpoint" : null),
    providers: [
      { id: "jarvis", label: "Jarvis inference", configured: Boolean(env.JARVIS_INFERENCE_URL), description: "Основной endpoint инференса, совместимый с OpenAI Chat Completions." },
      { id: "search", label: "SearXNG web search", configured: Boolean(env.JARVIS_SEARCH_URL), description: "Поиск с выдачей заголовков, ссылок и сниппетов." },
      { id: "vision", label: "Image understanding", configured: Boolean(env.JARVIS_VISION_URL), description: "Отдельный endpoint для анализа изображений." },
      { id: "images", label: "Image generation", configured: Boolean(env.JARVIS_IMAGE_URL), description: "OpenAI-compatible images/generations endpoint." },
      { id: "documents", label: "Document extraction", configured: Boolean(env.JARVIS_DOCUMENT_URL), description: "Серверный endpoint извлечения текста из PDF/DOCX." }
    ]
  });
}
