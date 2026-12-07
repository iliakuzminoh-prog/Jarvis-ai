import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { createJarvisServer } from "./server.js";

async function withServer(env, run) {
  const server = createJarvisServer(env);
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  try {
    await run("http://127.0.0.1:" + address.port);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
}

test("health reports the website online without exposing configuration secrets", async () => {
  await withServer({ JARVIS_WEB_ACCESS_KEY: "x".repeat(40) }, async base => {
    const response = await fetch(base + "/api/health");
    const data = await response.json();
    assert.equal(response.status, 200);
    assert.equal(data.site, "online");
    assert.equal(data.configured, false);
    assert.equal(JSON.stringify(data).includes("x".repeat(40)), false);
  });
});

test("chat endpoint refuses missing access key", async () => {
  await withServer({ JARVIS_INFERENCE_URL: "https://example.com/v1/chat/completions" }, async base => {
    const response = await fetch(base + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
    });
    assert.equal(response.status, 503);
  });
});

test("chat endpoint rejects invalid access key", async () => {
  await withServer({
    JARVIS_WEB_ACCESS_KEY: "a".repeat(40),
    JARVIS_INFERENCE_URL: "https://example.com/v1/chat/completions"
  }, async base => {
    const response = await fetch(base + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + "b".repeat(40) },
      body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
    });
    assert.equal(response.status, 401);
  });
});

test("static site serves the Jarvis home page", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/");
    const html = await response.text();
    assert.equal(response.status, 200);
    assert.match(html, /JARVIS/);
    assert.match(response.headers.get("content-security-policy"), /frame-ancestors 'none'/);
  });
});

test("unknown API routes return JSON 404", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/api/missing");
    assert.equal(response.status, 404);
    assert.equal((await response.json()).error, "API endpoint не найден.");
  });
});
