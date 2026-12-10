import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const html = await readFile(new URL("../web/index.html", import.meta.url), "utf8");
const app = await readFile(new URL("../web/app.js", import.meta.url), "utf8");
const worker = await readFile(new URL("../web/service-worker.js", import.meta.url), "utf8");
const android = await readFile(new URL("../app/src/main/java/com/pruffyfy/jarvis/MainActivity.kt", import.meta.url), "utf8");
const desktop = await readFile(new URL("../desktop/MainWindow.xaml.cs", import.meta.url), "utf8");
const gateway = await readFile(new URL("../server.js", import.meta.url), "utf8");
const styles = await readFile(new URL("../web/styles.css", import.meta.url), "utf8");
const serverTests = await readFile(new URL("../server.test.js", import.meta.url), "utf8");

test("every JavaScript element lookup exists in the website HTML", () => {
  const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map(match => match[1]));
  const references = new Set([...app.matchAll(/\$\("([^"]+)"\)/g)].map(match => match[1]));
  const missing = [...references].filter(id => !ids.has(id)).sort();
  assert.deepEqual(missing, [], "Missing HTML ids: " + missing.join(", "));
});

test("every navigation item has a matching view", () => {
  const panels = [...html.matchAll(/data-panel="([^"]+)"/g)].map(match => match[1]);
  const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map(match => match[1]));
  const missing = panels.filter(panel => !ids.has(panel + "View"));
  assert.deepEqual(missing, [], "Missing view sections: " + missing.join(", "));
});

test("the browser client exposes real API modules instead of fake fallback replies", () => {
  for (const endpoint of ["/api/chat", "/api/search", "/api/document", "/api/vision", "/api/image"]) {
    assert.ok(app.includes(endpoint), "Missing endpoint integration: " + endpoint);
  }
  assert.match(app, /не подменяет отсутствие модели выдуманным ответом/i);
});

test("service worker cache is versioned beyond the original shell", () => {
  assert.match(worker, /jarvis-shell-v14/);
});

test("Jarvis.pro v65 model laboratory has working controls and its matching view", () => {
  const panels = [...html.matchAll(/data-panel="([^"]+)"/g)].map(match => match[1]);
  const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map(match => match[1]));
  assert.ok(panels.includes("model"));
  assert.ok(ids.has("modelView"));
  for (const id of ["labRefresh", "labRunBenchmark", "labPromptForm", "labHistory", "labStatusTitle"]) {
    assert.ok(ids.has(id), "Missing model lab control: " + id);
  }
  assert.match(app, /async function runLabBenchmark/);
  assert.match(app, /async function sendLabPrompt/);
  assert.match(app, /runLabRequest\(/);
});
test("model lab displays only live architecture values and stores local summaries", () => {
  assert.match(app, /renderLabStatus\(data\)/);
  assert.match(app, /parameters_total/);
  assert.match(app, /saveLabHistory/);
  assert.match(html, /Количество параметров само по себе не измеряет интеллект/);
});
test("download center exposes native Windows and Android packages without an in-app web installer", () => {
  for (const id of ["downloadWindowsSetup", "downloadWindowsPortable", "downloadAndroid"]) {
    assert.match(html, new RegExp('id="' + id + '"'));
  }
  assert.doesNotMatch(html, /id="downloadPwa"/);
  assert.match(html, /id="downloadCenter"/);
  assert.match(app, /downloadCenter.*hidden = true/);
});
test("browser voice settings use locally available voices and a configurable speech rate", () => {
  assert.match(html, /id="voiceChoice"/);
  assert.match(html, /id="voiceRate"/);
  assert.match(app, /renderAvailableVoices/);
  assert.match(app, /state\.preferences\.voiceRate/);
});

test("chat client selects distinct behavior profiles for programming, research and idea generation", () => {
  assert.match(app, /function chooseResponseProfile/);
  assert.match(app, /РЕЖИМ ПРОГРАММИРОВАНИЯ/);
  assert.match(app, /РЕЖИМ ИССЛЕДОВАНИЯ/);
  assert.match(app, /РЕЖИМ ГЕНЕРАЦИИ ИДЕЙ/);
  assert.match(app, /responseProfile\.maxTokens/);
});

test("response profile is initialized before composing the model request", () => {
  const sendStart = app.indexOf("async function sendMessage");
  const profileIndex = app.indexOf("const responseProfile = chooseResponseProfile", sendStart);
  const messagesIndex = app.indexOf("const messages = [", sendStart);
  assert.ok(sendStart >= 0);
  assert.ok(profileIndex > sendStart);
  assert.ok(messagesIndex > profileIndex, "Response profile must be selected before messages are constructed");
});

test("model laboratory includes an idea-generation smoke test", () => {
  assert.match(html, /labBenchmarkScore.*5/);
  assert.match(app, /name:"Генерация идей"/);
  assert.match(app, /Предложи три разные концепции/);
  assert.match(app, /эксперимент/);
});

test("automatic memory is a real separate module, wired to the web client and visible dashboard", async () => {
  const memory = await readFile(new URL("../web/memory-core.js", import.meta.url), "utf8");
  assert.match(html, /id="memoryFacts"/);
  assert.match(html, /id="historySearch"/);
  assert.match(html, /id="clearAutoMemory"/);
  assert.match(app, /from "\.\/memory-core\.js"/);
  assert.match(app, /function rememberUserMessage/);
  assert.match(app, /buildAutoMemoryContext\(text, chat\?\.id\)/);
  assert.match(worker, /"\/memory-core\.js"/);
  assert.match(memory, /export function extractMemoryCandidates/);
  assert.match(memory, /export function findRelatedChats/);
});

test("manual memory editor is no longer required for conversation recall", () => {
  assert.doesNotMatch(html, /<textarea[^>]+id="memoryText"/);
  assert.match(app, /loadAutoMemory\(\)/);
  assert.match(app, /rememberUserMessage\(item\.content, chat\.id\)/);
});

test("knowledge search retrieves ranked fragments throughout local documents and respects the storage budget", () => {
  assert.match(app, /rankKnowledgeChunks\(query, state\.knowledge/);
  assert.match(app, /MAX_KNOWLEDGE_TOTAL_CHARS = 1_100_000/);
  assert.match(app, /лимит базы 1,1 млн символов/);
});

test("backup exports automatic memory and local workspace data without exporting access credentials", () => {
  const exportStart = app.indexOf("function exportChats()");
  const exportEnd = app.indexOf("function mergeImportedChats", exportStart);
  const exportFunction = app.slice(exportStart, exportEnd);
  assert.match(exportFunction, /autoMemory: state\.autoMemory/);
  assert.match(exportFunction, /knowledge: state\.knowledge/);
  assert.match(exportFunction, /commands: state\.commands/);
  assert.match(exportFunction, /preferences: state\.preferences/);
  assert.doesNotMatch(exportFunction, /accessKey|JARVIS_WEB_ACCESS_KEY/);
  assert.match(app, /async function importBackup/);
  assert.match(html, /id="importDataFile"/);
  assert.match(html, /id="importData"/);
});

test("browser chat storage stays bounded and export uses the bounded history snapshot", () => {
  assert.match(app, /MAX_CHAT_STORAGE_CHARS = 900_000/);
  assert.match(app, /function serializeChats\(\)/);
  assert.match(app, /chats: JSON\.parse\(serializeChats\(\)\)/);
  assert.match(app, /Создай резервную копию/);
});

test("public release workflow builds and publishes named Windows and Android files", async () => {
  const workflow = await readFile(new URL("../.github/workflows/public-release.yml", import.meta.url), "utf8");
  assert.match(workflow, /Jarvis-Setup-x64\.exe/);
  assert.match(workflow, /Jarvis-Portable-x64\.zip/);
  assert.match(workflow, /Jarvis-Android-preview\.apk/);
  assert.match(workflow, /softprops\/action-gh-release/);
  assert.match(workflow, /jarvis-v65-preview/);
});

test("downloads page separates Windows and Android and exposes same-origin download routes", () => {
  assert.match(html, /id="windowsDownloadCard"/);
  assert.match(html, /id="androidDownloadCard"/);
  assert.match(html, /ДВЕ ВЕРСИИ JARVIS/);
  const links = [
    ["downloadWindowsSetup", "/downloads/windows/setup"],
    ["downloadWindowsPortable", "/downloads/windows/portable"],
    ["downloadAndroid", "/downloads/android"],
    ["downloadChecksums", "/downloads/checksums"]
  ];
  for (const [id, expectedPath] of links) {
    const match = html.match(new RegExp('id="' + id + '"[^>]*href="([^"]+)"'));
    assert.ok(match, "Missing " + id);
    assert.equal(match[1], expectedPath);
  }
  assert.match(worker, /jarvis-shell-v14/);
  assert.ok(worker.includes('"/app.js"'));
});



test("web client exposes RU/EN/FR/TR language settings and multilingual speech locales", () => {
  for (const language of ["auto", "ru", "en", "fr", "tr"]) {
    assert.ok(html.includes('option value="' + language + '"'));
  }
  assert.ok(app.includes("responseLanguageInstruction()"));
  assert.ok(app.includes('recognition.lang = speechLocaleForText("")'));
  assert.ok(app.includes("utterance.lang = selectedVoice?.lang || desiredLocale"));
  assert.ok(worker.includes('const CACHE_NAME = "jarvis-shell-v14"'));
});

test("server version regression test stays aligned with all v65.2 client versions", () => {
  assert.match(serverTests, /assert\.equal\(data\.version, "65\.2\.0"\)/);
  assert.match(serverTests, /assert\.equal\(data\.clients\.windows\.version, "65\.2\.0"\)/);
  assert.match(serverTests, /assert\.equal\(data\.clients\.android\.versionName, "65\.2\.0"\)/);
  assert.match(serverTests, /assert\.equal\(data\.clients\.android\.versionCode, 67\)/);
});

test("rotating network hub exposes real modules and safe Windows app actions", () => {
  for (const id of ["networkIndicator", "networkMenu", "networkMenuStatus", "networkMenuCoreState", "orbitCommands"]) {
    assert.match(html, new RegExp('id="' + id + '"'));
  }
  assert.match(html, /data-orbit-view="model"/);
  assert.match(html, /data-orbit-desktop="calculator"/);
  assert.match(styles, /jarvisGlobeSpin/);
  assert.match(app, /function handleNetworkMenuAction/);
  assert.match(app, /function renderOrbitCommands/);
  assert.match(app, /aria-expanded/);
});

test("website, Windows and Android clients share one Jarvis gateway and a unified instruction layer", () => {
  assert.match(app, /api\("\/api\/chat"/);
  assert.match(android, /DEFAULT_JARVIS_ENDPOINT = "https:\/\/jarvis-web-uc99\.onrender\.com\/api\/chat"/);
  assert.match(desktop, /HomeUrl = "https:\/\/jarvis-web-uc99\.onrender\.com\//);
  assert.match(gateway, /sharedCoreInstruction/);
  assert.match(gateway, /messages: unifiedMessages/);
  assert.match(gateway, /Собственный checkpoint Jarvis не подключён/);
  assert.match(gateway, /version: "65\.2\.0"/);
  assert.match(desktop, /HomeUrl = "https:\/\/jarvis-web-uc99\.onrender\.com\//);
});

test("Android has a rotating module hub and reports actual own-model health", () => {
  assert.match(android, /startNetworkOrbRotation/);
  assert.match(android, /showNetworkHub/);
  assert.match(android, /checkBrainHealth/);
  assert.match(android, /обученные веса собственного ядра не подключены/);
  assert.match(android, /V65\.2/);
  assert.match(android, /setDuration\(180L\)/);
  assert.match(android, /this\.text = text/);
  assert.match(android, /text = "PERSONAL AI  ·  V65\.2"/);
});

test("Windows WebView update check uses native executable version and public server manifest", () => {
  assert.ok(app.includes("checkDesktopUpdate(desktop)"));
  assert.ok(app.includes('fetch("/api/version"'));
  assert.ok(app.includes("match(/Jarvis"));
  assert.ok(html.includes('id="downloadWindowsSetup"'));
});
