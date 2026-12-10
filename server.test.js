import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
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


test("legacy generic inference URL is not accepted as Jarvis's own brain", async () => {
  const key = "access-token-" + "x".repeat(40);
  await withServer({
    JARVIS_WEB_ACCESS_KEY: key,
    JARVIS_INFERENCE_URL: "https://example.invalid/v1/chat/completions"
  }, async base => {
    const health = await fetch(base + "/api/health");
    const healthData = await health.json();
    assert.equal(healthData.configured, false);
    assert.equal(healthData.inference, "not_configured");

    const response = await fetch(base + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
      body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
    });
    assert.equal(response.status, 503);
    assert.match((await response.json()).error, /собственный checkpoint/i);
  });
});

test("chat endpoint refuses an endpoint that does not identify as Jarvis Transformer", async () => {
  const key = "access-token-" + "y".repeat(40);
  const impostor = http.createServer((req, res) => {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ model: "external-chat-model", choices: [] }));
  });
  await new Promise(resolve => impostor.listen(0, "127.0.0.1", resolve));
  const port = impostor.address().port;
  try {
    await withServer({
      JARVIS_WEB_ACCESS_KEY: key,
      JARVIS_OWN_BRAIN_URL: "http://127.0.0.1:" + port + "/v1/chat/completions"
    }, async base => {
      const response = await fetch(base + "/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
        body: JSON.stringify({ messages: [{ role: "user", content: "test" }] })
      });
      assert.equal(response.status, 502);
      assert.match((await response.json()).error, /не является собственным ядром Jarvis/i);
    });
  } finally {
    await new Promise(resolve => impostor.close(resolve));
  }
});

test("the gateway forwards chat only to a server identifying as Jarvis own Transformer", async () => {
  const key = "access-token-" + "z".repeat(40);
  const ownBrain = http.createServer(async (req, res) => {
    res.writeHead(200, { "Content-Type": "application/json" });
    if (req.method === "GET" && req.url === "/health") {
      res.end(JSON.stringify({
        status: "ok", engine: "jarvis-transformer",
        model: "jarvis-own-checkpoint", device: "cpu", parameters: 27_700_000,
        architecture: {
          parameters_total: 27_700_000,
          parameters_active_estimate: 27_700_000,
          context_length: 4096,
          layers: 24,
          width: 1024,
          experts: 8,
          experts_per_token: 2,
          sparse_layers: 12
        }
      }));
      return;
    }
    if (req.method === "POST" && req.url === "/v1/chat/completions") {
      let raw = "";
      for await (const chunk of req) raw += chunk;
      const body = JSON.parse(raw);
      assert.equal(body.model, "jarvis-own-checkpoint");
      res.end(JSON.stringify({
        id: "jarvis-test", object: "chat.completion",
        engine: "jarvis-transformer", model: "jarvis-own-checkpoint",
        architecture: { parameters_total: 27_700_000, parameters_active_estimate: 19_200_000 },
        choices: [{ index: 0, message: { role: "assistant", content: "Ответ собственного ядра." }, finish_reason: "stop" }]
      }));
      return;
    }
    res.end(JSON.stringify({ error: "not found" }));
  });
  await new Promise(resolve => ownBrain.listen(0, "127.0.0.1", resolve));
  const port = ownBrain.address().port;
  try {
    await withServer({
      JARVIS_WEB_ACCESS_KEY: key,
      JARVIS_OWN_BRAIN_URL: "http://127.0.0.1:" + port + "/v1/chat/completions"
    }, async base => {
      const health = await fetch(base + "/api/health");
      const healthData = await health.json();
      assert.equal(healthData.configured, true);
      assert.equal(healthData.engine, "jarvis-transformer");
      assert.equal(healthData.architecture.parameters_total, 27_700_000);
      assert.equal(healthData.architecture.experts, 8);
      assert.equal(healthData.architecture.experts_per_token, 2);

      const response = await fetch(base + "/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: "Bearer " + key },
        body: JSON.stringify({ messages: [{ role: "user", content: "Привет" }] })
      });
      assert.equal(response.status, 200);
      const result = await response.json();
      assert.equal(result.choices[0].message.content, "Ответ собственного ядра.");
    });
  } finally {
    await new Promise(resolve => ownBrain.close(resolve));
  }
});

test("the gateway preserves retryable inference overload statuses", async () => {
  const key = "access-token-" + "busy".repeat(12);
  const ownBrain = http.createServer((req, res) => {
    res.writeHead(429, {
      "Content-Type": "application/json",
      "Retry-After": "3"
    });
    res.end(JSON.stringify({
      error: { message: "Inference is busy", type: "server_busy" }
    }));
  });
  await new Promise(resolve => ownBrain.listen(0, "127.0.0.1", resolve));
  const port = ownBrain.address().port;
  try {
    await withServer({
      JARVIS_WEB_ACCESS_KEY: key,
      JARVIS_OWN_BRAIN_URL: "http://127.0.0.1:" + port + "/v1/chat/completions"
    }, async base => {
      const response = await fetch(base + "/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer " + key
        },
        body: JSON.stringify({ messages: [{ role: "user", content: "Проверь нагрузку" }] })
      });
      assert.equal(response.status, 429);
      assert.match((await response.json()).error, /HTTP 429/);
    });
  } finally {
    await new Promise(resolve => ownBrain.close(resolve));
  }
});


test("Windows and Android downloads stream from a fixed release host through Jarvis", async () => {
  const assets = http.createServer((req, res) => {
    const files = {
      "/release/Jarvis-Setup-x64.exe": "WIN_SETUP_BINARY",
      "/release/Jarvis-Portable-x64.zip": "WIN_PORTABLE_ARCHIVE",
      "/release/Jarvis-Android-preview.apk": "ANDROID_APK_BINARY",
      "/release/SHA256SUMS.txt": "deadbeef  Jarvis.apk"
    };
    if (!(req.url in files)) {
      res.writeHead(404);
      return res.end("missing");
    }
    const body = Buffer.from(files[req.url]);
    if (req.headers.range === "bytes=0-3") {
      res.writeHead(206, {
        "Content-Length": "4",
        "Content-Range": "bytes 0-3/" + body.length,
        "Accept-Ranges": "bytes"
      });
      return res.end(body.subarray(0, 4));
    }
    res.writeHead(200, {
      "Content-Length": String(body.length),
      "Accept-Ranges": "bytes"
    });
    res.end(body);
  });
  await new Promise(resolve => assets.listen(0, "127.0.0.1", resolve));
  const releaseBase = "http://127.0.0.1:" + assets.address().port + "/release/";
  try {
    await withServer({ JARVIS_RELEASE_BASE_URL: releaseBase }, async base => {
      const windows = await fetch(base + "/downloads/windows/setup");
      assert.equal(windows.status, 200);
      assert.ok(windows.headers.get("content-disposition").includes("Jarvis-Setup-x64.exe"));
      assert.equal(await windows.text(), "WIN_SETUP_BINARY");

      const portable = await fetch(base + "/downloads/windows/portable");
      assert.equal(portable.status, 200);
      assert.equal(await portable.text(), "WIN_PORTABLE_ARCHIVE");

      const android = await fetch(base + "/downloads/android");
      assert.equal(android.status, 200);
      assert.ok(android.headers.get("content-type").includes("application/vnd.android.package-archive"));
      assert.ok(android.headers.get("content-disposition").includes("Jarvis-Android-preview.apk"));
      assert.equal(await android.text(), "ANDROID_APK_BINARY");

      const ranged = await fetch(base + "/downloads/android", { headers: { Range: "bytes=0-3" } });
      assert.equal(ranged.status, 206);
      assert.ok(ranged.headers.get("content-range").startsWith("bytes 0-3/"));
      assert.equal(await ranged.text(), "ANDR");
    });
  } finally {
    await new Promise(resolve => assets.close(resolve));
  }
});

test("unknown download routes cannot be used as an arbitrary URL proxy", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/downloads/not-allowed");
    assert.equal(response.status, 404);
    assert.equal((await response.json()).error, "Такая сборка не найдена.");
  });
});

test("public version manifest reports separate Windows and Android clients and truthful brain state", async () => {
  await withServer({}, async base => {
    const response = await fetch(base + "/api/version");
    const data = await response.json();
    assert.equal(response.status, 200);
    assert.equal(data.version, "65.2.0");
    assert.equal(data.clients.windows.version, "65.2.0");
    assert.equal(data.clients.android.versionName, "65.2.0");
    assert.equal(data.clients.android.versionCode, 67);
    assert.equal(data.clients.android.apk, "/downloads/android");
    assert.equal(data.brain.engine, "jarvis-transformer");
    assert.equal(data.brain.configured, false);
    assert.equal(data.brain.checkpointConnected, false);
  });
});
