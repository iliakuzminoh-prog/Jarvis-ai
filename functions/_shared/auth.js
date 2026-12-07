const enc = new TextEncoder();
let cachedKeys = null;
let cachedAt = 0;

function decodeBase64Url(value) {
  const normalized = value.replace(/-/g, "+").replace(/_/g, "/");
  const binary = atob(normalized + "=".repeat((4 - normalized.length % 4) % 4));
  return Uint8Array.from(binary, char => char.charCodeAt(0));
}
function decodePart(value) {
  return JSON.parse(new TextDecoder().decode(decodeBase64Url(value)));
}
async function getAccessKeys(teamDomain) {
  if (cachedKeys && Date.now() - cachedAt < 5 * 60_000) return cachedKeys;
  const response = await fetch(`https://${teamDomain}/cdn-cgi/access/certs`, { headers: { Accept: "application/json" } });
  if (!response.ok) throw new Error("Не удалось получить сертификаты Cloudflare Access.");
  const data = await response.json();
  if (!Array.isArray(data.keys)) throw new Error("Некорректный набор сертификатов Cloudflare Access.");
  cachedKeys = data.keys; cachedAt = Date.now();
  return cachedKeys;
}

export async function getIdentity(request, env) {
  const teamDomain = String(env.CF_ACCESS_TEAM_DOMAIN || "").trim().replace(/^https:\/\//, "").replace(/\/$/, "");
  const audience = String(env.CF_ACCESS_AUD || "").trim();
  const token = request.headers.get("Cf-Access-Jwt-Assertion");
  const headerEmail = request.headers.get("Cf-Access-Authenticated-User-Email");
  if (!teamDomain || !audience || !token || !headerEmail || !/^[a-z0-9.-]+$/.test(teamDomain)) return null;
  try {
    const parts = token.split(".");
    if (parts.length !== 3) return null;
    const header = decodePart(parts[0]);
    const claims = decodePart(parts[1]);
    if (header.alg !== "RS256" || typeof header.kid !== "string") return null;
    const key = (await getAccessKeys(teamDomain)).find(item => item.kid === header.kid);
    if (!key) return null;
    const cryptoKey = await crypto.subtle.importKey(
      "jwk", key, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, ["verify"]
    );
    const valid = await crypto.subtle.verify(
      "RSASSA-PKCS1-v1_5", cryptoKey, decodeBase64Url(parts[2]), enc.encode(parts[0] + "." + parts[1])
    );
    if (!valid) return null;
    const now = Math.floor(Date.now() / 1000);
    const aud = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
    if (claims.iss !== `https://${teamDomain}` || !aud.includes(audience)) return null;
    if (!Number.isFinite(claims.exp) || claims.exp <= now || (claims.nbf && claims.nbf > now + 30)) return null;
    if (typeof claims.email !== "string" || claims.email.toLowerCase() !== headerEmail.toLowerCase()) return null;
    return claims.email.trim().toLowerCase();
  } catch {
    return null;
  }
}

export async function requireIdentity(request, env) {
  const email = await getIdentity(request, env);
  return email ? { email } : null;
}
