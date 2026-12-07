export async function onRequestGet({ env }) {
  const configured = Boolean(env.JARVIS_INFERENCE_URL);
  if (!configured) {
    return Response.json({ ok: true, site: "online", inference: "not_configured", database: Boolean(env.DB) }, {
      headers: { "Cache-Control": "no-store" }
    });
  }
  try {
    const target = new URL(env.JARVIS_INFERENCE_URL);
    if (target.pathname.endsWith("/v1/chat/completions")) {
      target.pathname = target.pathname.slice(0, -"/v1/chat/completions".length) + "/health";
    } else {
      target.pathname = target.pathname.replace(/\/$/, "") + "/health";
    }
    target.search = "";
    const headers = {};
    if (env.JARVIS_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_API_KEY}`;
    const upstream = await fetch(target, { headers, signal: AbortSignal.timeout(8000) });
    const data = await upstream.json().catch(() => ({}));
    return Response.json({
      ok: upstream.ok, site: "online", inference: upstream.ok ? "reachable" : "unavailable",
      model: data.model || null, device: data.device || null, database: Boolean(env.DB)
    }, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ ok: false, site: "online", inference: "unavailable", database: Boolean(env.DB) }, {
      headers: { "Cache-Control": "no-store" }
    });
  }
}