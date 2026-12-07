(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = { files: [], history: [], busy: false };
  const KEYS = { endpoint: "jarvis.web.endpoint", apiKey: "jarvis.web.apiKey", memory: "jarvis.web.memory" };
  const escapeText = (value) => String(value).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
  function showView(name) {
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    $(name + "View").classList.add("active");
    document.querySelectorAll(".nav").forEach(b => b.classList.toggle("active", b.dataset.panel === name));
    $("pageTitle").textContent = ({chat:"Ассистент",memory:"Память",tools:"Инструменты",settings:"Настройки"})[name];
    $("sidebar").classList.remove("open");
  }
  function addMessage(role, content) {
    $("welcome").hidden = true;
    const row = document.createElement("div"); row.className = "message " + role;
    const avatar = document.createElement("div"); avatar.className = "avatar"; avatar.textContent = role === "user" ? "ВЫ" : "J";
    const bubble = document.createElement("div"); bubble.className = "bubble"; bubble.textContent = content;
    row.append(avatar,bubble); $("messages").append(row); $("messages").scrollTop = $("messages").scrollHeight;
    return bubble;
  }
  function loadSettings() {
    $("endpoint").value = localStorage.getItem(KEYS.endpoint) || "";
    $("apiKey").value = localStorage.getItem(KEYS.apiKey) || "";
    $("memoryText").value = localStorage.getItem(KEYS.memory) || "";
  }
  function saveSettings() {
    localStorage.setItem(KEYS.endpoint, $("endpoint").value.trim());
    localStorage.setItem(KEYS.apiKey, $("apiKey").value);
    $("settingsStatus").textContent = "Сохранено в этом браузере. Для публичного сайта используй серверные секреты Cloudflare.";
  }
  async function checkHealth() {
    const label = $("connectionLabel"); label.textContent = "Проверка…";
    try {
      const r = await fetch("/api/health", {cache:"no-store"});
      const data = await r.json();
      label.textContent = data.configured ? "ИИ-сервер подключён" : "Нужна настройка сервера";
      $("modelState").textContent = data.configured ? "Сервер готов" : "Модель не подключена";
      document.querySelector(".status-dot").style.background = data.configured ? "var(--green)" : "#d7a65a";
    } catch { label.textContent = "Сайт работает · сервер не отвечает"; $("modelState").textContent = "Нет соединения"; }
  }
  async function readFiles(files) {
    state.files = [];
    for (const file of files) {
      if (file.size > 500000) { addMessage("assistant", "Файл " + file.name + " пропущен: ограничение 500 КБ на файл."); continue; }
      if (/\.pdf$/i.test(file.name)) { addMessage("assistant", "PDF пока не извлекается в этой версии. Поддерживаются текстовые файлы."); continue; }
      const text = await file.text();
      state.files.push({name:file.name,text});
    }
    $("attachmentList").innerHTML = state.files.map(f => '<span class="file-chip">' + escapeText(f.name) + '</span>').join("");
  }
  async function sendMessage(text) {
    if (state.busy || !text.trim()) return;
    state.busy = true; $("sendButton").disabled = true;
    const memory = localStorage.getItem(KEYS.memory) || "";
    const fileContext = state.files.map(f => "\n\n[Файл: " + f.name + "]\n" + f.text).join("");
    addMessage("user", text + (state.files.length ? "\n📎 " + state.files.map(f=>f.name).join(", ") : ""));
    const answer = addMessage("assistant", "Подключаюсь к модели…");
    const messages = [...state.history, {role:"user",content:(memory ? "Контекст пользователя (локальная память):\n"+memory+"\n\n" : "")+text+fileContext}];
    try {
      const headers = {"Content-Type":"application/json"};
      const key = localStorage.getItem(KEYS.apiKey); if (key) headers.Authorization = "Bearer " + key;
      const r = await fetch("/api/chat", {method:"POST",headers,body:JSON.stringify({messages})});
      const data = await r.json().catch(()=>({error:"Сервер вернул некорректный ответ"}));
      if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
      const content = data.choices?.[0]?.message?.content || data.reply;
      if (!content) throw new Error("Модель вернула пустой ответ.");
      answer.textContent = content;
      state.history.push({role:"user",content:text},{role:"assistant",content});
      state.history = state.history.slice(-20);
      if ("speechSynthesis" in window && $("voiceButton").dataset.speak === "true") { speechSynthesis.speak(new SpeechSynthesisUtterance(content)); }
    } catch (e) { answer.textContent = "Не удалось получить ответ: " + e.message + "\n\nПроверь сервер Jarvis и его настройки. Я не буду подменять ответ модели выдуманным текстом."; }
    finally { state.files=[]; $("attachmentList").innerHTML=""; $("prompt").value=""; $("sendButton").disabled=false; state.busy=false; $("prompt").focus(); }
  }
  $("chatForm").addEventListener("submit", e=>{e.preventDefault();sendMessage($("prompt").value);});
  $("prompt").addEventListener("keydown", e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("chatForm").requestSubmit();}});
  $("prompt").addEventListener("input",()=>{const el=$("prompt");el.style.height="auto";el.style.height=Math.min(el.scrollHeight,180)+"px";});
  $("newChat").addEventListener("click",()=>{state.history=[];$("messages").replaceChildren();$("welcome").hidden=false;showView("chat");});
  document.querySelectorAll(".nav").forEach(b=>b.addEventListener("click",()=>showView(b.dataset.panel)));
  $("settingsShortcut").addEventListener("click",()=>showView("settings"));
  $("menuToggle").addEventListener("click",()=>$("sidebar").classList.toggle("open"));
  document.querySelectorAll("[data-prompt]").forEach(b=>b.addEventListener("click",()=>{$("prompt").value=b.dataset.prompt;showView("chat");$("prompt").focus();}));
  $("attachButton").addEventListener("click",()=>$("fileInput").click());
  $("fileInput").addEventListener("change",e=>readFiles(e.target.files));
  $("saveSettings").addEventListener("click",saveSettings);
  $("testConnection").addEventListener("click",async()=>{saveSettings();await checkHealth();$("settingsStatus").textContent=$("connectionLabel").textContent;});
  $("checkHealth").addEventListener("click",checkHealth);
  $("saveMemory").addEventListener("click",()=>{localStorage.setItem(KEYS.memory,$("memoryText").value);$("memoryStatus").textContent="Память сохранена локально.";});
  $("clearMemory").addEventListener("click",()=>{$("memoryText").value="";localStorage.removeItem(KEYS.memory);$("memoryStatus").textContent="Локальная память очищена.";});
  $("voiceButton").addEventListener("click",()=>{
    const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
    if(!SR){addMessage("assistant","Распознавание речи не поддерживается этим браузером.");return;}
    const rec=new SR();rec.lang="ru-RU";rec.interimResults=false;rec.onresult=e=>{$("prompt").value=e.results[0][0].transcript;};rec.onerror=()=>addMessage("assistant","Не удалось распознать речь.");rec.start();
  });
  $("voiceButton").addEventListener("contextmenu",e=>{e.preventDefault();$("voiceButton").dataset.speak=$("voiceButton").dataset.speak==="true"?"false":"true";addMessage("assistant","Озвучивание ответов: "+($("voiceButton").dataset.speak==="true"?"включено":"выключено"));});
  loadSettings();checkHealth();
})();