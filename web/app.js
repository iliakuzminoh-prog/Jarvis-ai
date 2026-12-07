(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = { files: [], history: [], busy: false, installPrompt: null };
  const KEYS = { accessKey: "jarvis.web.accessKey", memory: "jarvis.web.memory" };
  const escapeText = (value) => String(value).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

  function showView(name) {
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    $(name + "View").classList.add("active");
    document.querySelectorAll(".nav").forEach(b => b.classList.toggle("active", b.dataset.panel === name));
    $("pageTitle").textContent = ({chat:"Ассистент",memory:"Память",tools:"Инструменты",settings:"Настройки"})[name];
    $("sidebar").classList.remove("open");
  }

  function toast(message) {
    const element = $("installToast");
    element.textContent = message;
    element.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { element.hidden = true; }, 6500);
  }

  function addMessage(role, content) {
    $("welcome").hidden = true;
    const row = document.createElement("div");
    row.className = "message " + role;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "ВЫ" : "J";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = content;
    row.append(avatar, bubble);
    $("messages").append(row);
    $("messages").scrollTop = $("messages").scrollHeight;
    return bubble;
  }

  function loadSettings() {
    $("apiKey").value = sessionStorage.getItem(KEYS.accessKey) || "";
    $("memoryText").value = localStorage.getItem(KEYS.memory) || "";
  }

  function saveSettings() {
    sessionStorage.setItem(KEYS.accessKey, $("apiKey").value.trim());
    $("settingsStatus").textContent = "Ключ доступа сохранён только до закрытия этой вкладки.";
  }

  async function checkHealth() {
    const label = $("connectionLabel");
    label.textContent = "Проверка…";
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      const data = await response.json();
      const ready = Boolean(data.configured);
      label.textContent = ready ? "ИИ-сервер подключён" : "Сайт работает · модель не подключена";
      $("modelState").textContent = ready ? (data.model || "Сервер готов") : "Модель не подключена";
      document.querySelector(".status-dot").style.background = ready ? "var(--green)" : "#d7a65a";
    } catch {
      label.textContent = "Сайт работает · сервер не отвечает";
      $("modelState").textContent = "Нет соединения";
    }
  }

  async function readFiles(files) {
    state.files = [];
    for (const file of files) {
      if (file.size > 500000) {
        addMessage("assistant", "Файл " + file.name + " пропущен: ограничение 500 КБ на файл.");
        continue;
      }
      if (/\.pdf$/i.test(file.name)) {
        addMessage("assistant", "PDF пока не извлекается в этой версии. Поддерживаются текстовые файлы.");
        continue;
      }
      const text = await file.text();
      state.files.push({ name: file.name, text });
    }
    $("attachmentList").innerHTML = state.files.map(f => '<span class="file-chip">' + escapeText(f.name) + "</span>").join("");
  }

  async function sendMessage(text) {
    if (state.busy || !text.trim()) return;
    state.busy = true;
    $("sendButton").disabled = true;
    const memory = localStorage.getItem(KEYS.memory) || "";
    const fileContext = state.files.map(f => "\n\n[Файл: " + f.name + "]\n" + f.text).join("");
    addMessage("user", text + (state.files.length ? "\nФайлы: " + state.files.map(f => f.name).join(", ") : ""));
    const answer = addMessage("assistant", "Подключаюсь к модели…");
    const messages = [...state.history, {
      role: "user",
      content: (memory ? "Контекст пользователя (локальная память):\n" + memory + "\n\n" : "") + text + fileContext
    }];
    try {
      const headers = { "Content-Type": "application/json" };
      const key = sessionStorage.getItem(KEYS.accessKey) || "";
      if (key) headers.Authorization = "Bearer " + key;
      const response = await fetch("/api/chat", { method: "POST", headers, body: JSON.stringify({ messages }) });
      const data = await response.json().catch(() => ({ error: "Сервер вернул некорректный ответ." }));
      if (!response.ok) throw new Error(data.error || ("HTTP " + response.status));
      const content = data.choices?.[0]?.message?.content || data.reply;
      if (!content) throw new Error("Модель вернула пустой ответ.");
      answer.textContent = content;
      state.history.push({ role: "user", content: text }, { role: "assistant", content });
      state.history = state.history.slice(-20);
      if ("speechSynthesis" in window && $("voiceButton").dataset.speak === "true") speechSynthesis.speak(new SpeechSynthesisUtterance(content));
    } catch (error) {
      answer.textContent = "Не удалось получить ответ: " + error.message + "\n\nПроверь ключ доступа и подключение ИИ-сервера. Jarvis не будет подменять ответ модели выдуманным текстом.";
    } finally {
      state.files = [];
      $("attachmentList").innerHTML = "";
      $("fileInput").value = "";
      $("prompt").value = "";
      $("sendButton").disabled = false;
      state.busy = false;
      $("prompt").focus();
    }
  }

  function installInstructions() {
    const ua = navigator.userAgent;
    if (/iPhone|iPad|iPod/i.test(ua)) return "На iPhone: открой меню «Поделиться» в Safari и выбери «На экран Домой».";
    if (/Android/i.test(ua)) return "На Android: открой меню браузера ⋮ и выбери «Установить приложение» или «Добавить на главный экран».";
    return "На компьютере открой меню Chrome или Edge и выбери «Установить Jarvis» / «Установить это приложение». После установки Jarvis появится среди приложений.";
  }

  window.addEventListener("beforeinstallprompt", event => {
    event.preventDefault();
    state.installPrompt = event;
    $("installButton").classList.add("install-ready");
    $("installButton").setAttribute("aria-label", "Установить Jarvis как приложение");
  });

  window.addEventListener("appinstalled", () => {
    state.installPrompt = null;
    $("installButton").textContent = "✓ Установлено";
    $("installButton").disabled = true;
    toast("Jarvis установлен как приложение.");
  });

  $("installButton").addEventListener("click", async () => {
    if (state.installPrompt) {
      state.installPrompt.prompt();
      const result = await state.installPrompt.userChoice;
      if (result?.outcome === "accepted") toast("Установка Jarvis запущена.");
      state.installPrompt = null;
      return;
    }
    toast(installInstructions());
  });

  $("chatForm").addEventListener("submit", event => { event.preventDefault(); sendMessage($("prompt").value); });
  $("prompt").addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("chatForm").requestSubmit(); }
  });
  $("prompt").addEventListener("input", () => {
    const element = $("prompt");
    element.style.height = "auto";
    element.style.height = Math.min(element.scrollHeight, 180) + "px";
  });
  $("newChat").addEventListener("click", () => {
    state.history = [];
    $("messages").replaceChildren();
    $("welcome").hidden = false;
    showView("chat");
  });
  document.querySelectorAll(".nav").forEach(button => button.addEventListener("click", () => showView(button.dataset.panel)));
  $("settingsShortcut").addEventListener("click", () => showView("settings"));
  $("menuToggle").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  document.querySelectorAll("[data-prompt]").forEach(button => button.addEventListener("click", () => {
    $("prompt").value = button.dataset.prompt; showView("chat"); $("prompt").focus();
  }));
  $("attachButton").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", event => readFiles(event.target.files));
  $("saveSettings").addEventListener("click", saveSettings);
  $("testConnection").addEventListener("click", async () => { saveSettings(); await checkHealth(); $("settingsStatus").textContent = $("connectionLabel").textContent; });
  $("checkHealth").addEventListener("click", checkHealth);
  $("saveMemory").addEventListener("click", () => { localStorage.setItem(KEYS.memory, $("memoryText").value); $("memoryStatus").textContent = "Память сохранена локально."; });
  $("clearMemory").addEventListener("click", () => { $("memoryText").value = ""; localStorage.removeItem(KEYS.memory); $("memoryStatus").textContent = "Локальная память очищена."; });
  $("voiceButton").addEventListener("click", () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) { addMessage("assistant", "Распознавание речи не поддерживается этим браузером."); return; }
    const recognition = new SpeechRecognition();
    recognition.lang = "ru-RU"; recognition.interimResults = false;
    recognition.onresult = event => { $("prompt").value = event.results[0][0].transcript; };
    recognition.onerror = () => addMessage("assistant", "Не удалось распознать речь.");
    recognition.start();
  });
  $("voiceButton").addEventListener("contextmenu", event => {
    event.preventDefault();
    $("voiceButton").dataset.speak = $("voiceButton").dataset.speak === "true" ? "false" : "true";
    addMessage("assistant", "Озвучивание ответов: " + ($("voiceButton").dataset.speak === "true" ? "включено" : "выключено"));
  });

  if ("serviceWorker" in navigator && location.protocol === "https:") {
    window.addEventListener("load", () => navigator.serviceWorker.register("/service-worker.js").catch(() => {
      toast("Офлайн-режим пока недоступен в этом браузере.");
    }));
  }
  loadSettings();
  checkHealth();
})();
