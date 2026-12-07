import test from "node:test";
import assert from "node:assert/strict";
import { createJarvisServer } from "./server.js";

async function withServer(env, run) {
  const server = createJarvisServer(env);
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  try { await run("http://127.0.0.1:" + address.port); }
  finally { await new Promise(resolve => server.close(resolve)); }
}

test("health distinguishes the web service from model readiness", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/api/health");
    const data = await response.json();
    assert.equal(response.status, 200);
    assert.equal(data.site, "online");
    assert.equal(data.configured, false);
    assert.equal(data.inference, "not_configured");
    assert.equal(data.features.search, false);
  });
});

test("chat endpoint reports missing access configuration", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
    });
    assert.equal(response.status, 503);
  });
});

test("chat endpoint rejects an invalid access token", async () => {
  const key = "a".repeat(48);
  await withServer({ JARVIS_WEB_ACCESS_KEY: key }, async base => {
    const response = await fetch(base + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + "b".repeat(48) },
      body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
    });
    assert.equal(response.status, 401);
  });
});

test("chat endpoint explicitly reports a missing inference model", async () => {
  const key = "a".repeat(48);
  await withServer({ JARVIS_WEB_ACCESS_KEY: key }, async base => {
    const response = await fetch(base + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
      body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
    });
    assert.equal(response.status, 503);
    assert.match((await response.json()).error, /готовых обученных весов/);
  });
});

test("static assets are served with strict security headers", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/");
    const html = await response.text();
    assert.equal(response.status, 200);
    assert.match(html, /JARVIS/);
    assert.match(response.headers.get("content-security-policy"), /frame-ancestors 'none'/);
    assert.match(response.headers.get("x-content-type-options"), /nosniff/);
  });
});

test("unknown API routes return JSON 404", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/api/missing");
    assert.equal(response.status, 404);
    assert.equal((await response.json()).error, "API endpoint не найден.");
  });
});

test("authenticated document extraction reports an unconfigured provider", async () => {
  const key = "access-token-" + "x".repeat(40);
  await withServer({ JARVIS_WEB_ACCESS_KEY: key }, async base => {
    const response = await fetch(base + "/api/document", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
      body: JSON.stringify({ filename: "file.pdf", mimeType: "application/pdf", fileBase64: "YWJj" })
    });
    assert.equal(response.status, 503);
  });
});

test("unauthenticated search is rejected", async () => {
  const key = "access-token-" + "x".repeat(40);
  await withServer({ JARVIS_WEB_ACCESS_KEY: key, JARVIS_SEARCH_URL: "https://search.invalid/search" }, async base => {
    const response = await fetch(base + "/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "Jarvis" })
    });
    assert.equal(response.status, 401);
  });
});
