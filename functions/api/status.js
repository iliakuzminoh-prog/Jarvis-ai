import { requireIdentity } from "../_shared/auth.js";
import { json } from "../_shared/http.js";

export async function onRequestGet({ request, env }) {
  const identity = await requireIdentity(request, env);
  if (!identity) return json({ authenticated: false }, 401);
  return json({
    authenticated: true,
    user: identity.email,
    capabilities: {
      chat: Boolean(env.JARVIS_INFERENCE_URL),
      cloudMemory: Boolean(env.DB),
      knowledgeBase: Boolean(env.DB),
      webSearch: Boolean(env.JARVIS_SEARCH_URL),
      imageGeneration: Boolean(env.JARVIS_IMAGE_URL),
      imageUnderstanding: Boolean(env.JARVIS_VISION_URL),
      documentExtraction: Boolean(env.JARVIS_DOCUMENT_URL)
    },
    model: env.JARVIS_MODEL_NAME || "Jarvis connected model"
  });
}
