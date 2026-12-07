export async function onRequestGet({ env }) {
  if (!env.JARVIS_INFERENCE_URL) {
    return Response.json({ ok: true, configured: false, reachable: false }, { headers: { "Cache-Control": "no-store" } });
  }
  try {
    const target = new URL(env.JARVIS_INFERENCE_URL);
    target.pathname = target.pathname.replace(/\\/v1\\/chat\\/completions\\/?$/, "") + "/health";
    target.search = "";
    const headers = {};
    if (env.JARVIS_API_KEY) headers.Authorization = `Bearer ${env.JARVIS_API_KEY}`;
    const upstream = await fetch(target, { headers, signal: AbortSignal.timeout(8000) });
    const data = await upstream.json().catch(() => ({}));
    return Response.json({ ok: upstream.ok, configured: true, reachable: upstream.ok, model: data.model || null, device: data.device || null }, { status: 200, headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ ok: false, configured: true, reachable: false }, { headers: { "Cache-Control": "no-store" } });
  }
}