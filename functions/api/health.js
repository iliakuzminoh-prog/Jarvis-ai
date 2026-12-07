export async function onRequestGet({ env }) {
  const configured = Boolean(env.JARVIS_INFERENCE_URL);
  return Response.json({ ok: true, service: "jarvis-web-gateway", configured, timestamp: new Date().toISOString() }, {
    headers: { "Cache-Control": "no-store" }
  });
}