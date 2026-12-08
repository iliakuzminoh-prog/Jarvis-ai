(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const KEYS = {
    accessKey: "jarvis.web.accessKey",
    memory: "jarvis.web.memory.v2",
    chats: "jarvis.web.chats.v2",
    activeChat: "jarvis.web.activeChat.v2",
    knowledge: "jarvis.web.knowledge.v1",
    commands: "jarvis.web.commands.v1",
    preferences: "jarvis.web.preferences.v1"
  };
  const MAX_CHATS = 40;
  const MAX_MESSAGES = 50;
  const MAX_MESSAGE_CHARS = 16000;
  const MAX_FILE_BYTES = 5 * 1024 * 1024;

  const state = {
    chats: [],
    activeChatId: null,
    pendingFiles: [],
    busy: false,
    installPrompt: null,
    features: {},
    health: null,
    voiceRecognition: null,
    voiceSessionActive: false,
    voiceProcessing: false,
    voiceSingleShot: false,
    lastAssistantText: "",
    commands: [],
    knowledge: [],
    preferences: { speakReplies: false, reducedMotion: false, compactUI: false, theme: "cyan" }
  };

  const storage = {
    get(key, fallback = "") {
      try {
        const value = localStorage.getItem(key);
        return value === null ? fallback : value;
      } catch {
        return fallback;
      }
    },
    set(key, value) {
      try {
        localStorage.setItem(key, value);
        return true;
      } catch {
        toast("Хранилище браузера заполнено. Экспортируй важные данные и освободи место.");
        return false;
      }
    }
  };

  function toast(message) {
    const element = $("toast");
    if (!element) return;
    element.textContent = String(message);
    element.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { element.hidden = true; }, 6500);
  }

  function setTask(title, detail = "", visible = true) {
    const panel = $("taskTracker");
    if (!panel) return;
    panel.hidden = !visible;
    if ($("taskTitle")) $("taskTitle").textContent = title;
    if ($("taskDetail")) $("taskDetail").textContent = detail;
    panel.classList.toggle("task-active", visible);
  }

  function finishTask(title = "Готово", detail = "") {
    if (!title) {
      setTask("", "", false);
      return;
    }
    setTask(title, detail, true);
    clearTimeout(finishTask.timer);
    finishTask.timer = setTimeout(() => setTask("", "", false), 2600);
  }

  function newId() {
    return window.crypto && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : "chat-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
  }

  function currentChat() {
    return state.chats.find(chat => chat.id === state.activeChatId) || null;
  }

  function chatTitle(messages) {
    const first = messages.find(message => message.role === "user");
    if (!first) return "Новый диалог";
    const text = String(first.content || "").replace(/\s+/g, " ").trim();
    return text.length > 38 ? text.slice(0, 37) + "…" : (text || "Новый диалог");
  }

  function persistChats() {
    const compact = state.chats.slice(0, MAX_CHATS).map(chat => ({
      id: chat.id,
      title: chat.title,
      updatedAt: chat.updatedAt,
      messages: (chat.messages || []).slice(-MAX_MESSAGES).map(message => ({
        role: message.role,
        content: String(message.content || "").slice(0, MAX_MESSAGE_CHARS),
        createdAt: message.createdAt || Date.now()
      }))
    }));
    storage.set(KEYS.chats, JSON.stringify(compact));
    storage.set(KEYS.activeChat, state.activeChatId || "");
  }

  function loadChats() {
    try {
      const parsed = JSON.parse(storage.get(KEYS.chats, "[]"));
      state.chats = Array.isArray(parsed)
        ? parsed.filter(chat => chat && typeof chat.id === "string")
          .map(chat => ({
            id: chat.id,
            title: String(chat.title || "Новый диалог"),
            updatedAt: Number(chat.updatedAt) || Date.now(),
            messages: Array.isArray(chat.messages)
              ? chat.messages.filter(message =>
                  message && ["user", "assistant"].includes(message.role) &&
                  typeof message.content === "string"
                ).slice(-MAX_MESSAGES)
              : []
          }))
        : [];
    } catch {
      state.chats = [];
      toast("Список диалогов не удалось прочитать. Старые данные не удалялись.");
    }

    state.chats.sort((a, b) => b.updatedAt - a.updatedAt);
    const savedId = storage.get(KEYS.activeChat);
    state.activeChatId = state.chats.some(chat => chat.id === savedId)
      ? savedId
      : (state.chats[0]?.id || null);
    if (!state.activeChatId) createChat(false);
    persistChats();
  }

  function createChat(render = true) {
    const chat = {
      id: newId(),
      title: "Новый диалог",
      updatedAt: Date.now(),
      messages: []
    };
    state.chats.unshift(chat);
    state.chats = state.chats.slice(0, MAX_CHATS);
    state.activeChatId = chat.id;
    persistChats();
    if (render) {
      renderChatList();
      renderMessages();
      showView("chat");
      $("prompt")?.focus();
    }
    return chat;
  }

  function selectChat(id) {
    if (!state.chats.some(chat => chat.id === id)) return;
    state.activeChatId = id;
    persistChats();
    renderChatList();
    renderMessages();
    showView("chat");
  }

  function deleteChat(id) {
    const chat = state.chats.find(item => item.id === id);
    if (!chat) return;
    if (!window.confirm("Удалить диалог «" + chat.title + "» с этого устройства?")) return;
    state.chats = state.chats.filter(item => item.id !== id);
    if (state.activeChatId === id) {
      state.activeChatId = state.chats[0]?.id || null;
      if (!state.activeChatId) createChat(false);
    }
    persistChats();
    renderChatList();
    renderMessages();
  }

  function renderChatList() {
    const host = $("chatList");
    if (!host) return;
    host.replaceChildren();
    if (!state.chats.length) {
      const empty = document.createElement("div");
      empty.className = "chat-list-empty";
      empty.textContent = "Здесь появятся твои диалоги.";
      host.append(empty);
      return;
    }
    state.chats.forEach(chat => {
      const row = document.createElement("div");
      row.className = "chat-list-entry" + (chat.id === state.activeChatId ? " active" : "");
      const open = document.createElement("button");
      open.type = "button";
      open.className = "chat-list-item" + (chat.id === state.activeChatId ? " active" : "");
      open.title = chat.title;
      const icon = document.createElement("span");
      icon.className = "chat-list-glyph";
      icon.textContent = "◌";
      const label = document.createElement("span");
      label.textContent = chat.title;
      open.append(icon, label);
      open.addEventListener("click", () => selectChat(chat.id));

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "chat-delete";
      remove.title = "Удалить диалог";
      remove.setAttribute("aria-label", "Удалить диалог " + chat.title);
      remove.textContent = "×";
      remove.addEventListener("click", event => {
        event.stopPropagation();
        deleteChat(chat.id);
      });
      row.append(open, remove);
      host.append(row);
    });
  }

  function showView(name) {
    const target = $(name + "View");
    if (!target) return;
    document.querySelectorAll(".view").forEach(view => view.classList.toggle("active", view === target));
    document.querySelectorAll("[data-panel]").forEach(button => {
      button.classList.toggle("active", button.dataset.panel === name);
    });
    const titles = {
      chat: "Ассистент",
      knowledge: "База знаний",
      memory: "Память",
      tools: "Инструменты",
      apps: "Приложения",
      settings: "Настройки"
    };
    if ($("pageTitle")) $("pageTitle").textContent = titles[name] || "Jarvis";
    $("sidebar")?.classList.remove("open");
  }

  function addMessage(role, content, options = {}) {
    const welcome = $("welcome");
    if (welcome) welcome.hidden = true;
    const host = $("messages");
    if (!host) return null;

    const row = document.createElement("div");
    row.className = "message-row " + role;
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = role === "user" ? "ВЫ" : "J";
    const contentColumn = document.createElement("div");
    contentColumn.className = "message-content";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = String(content || "");
    contentColumn.append(bubble);

    if (Array.isArray(options.sources) && options.sources.length) {
      const sources = document.createElement("div");
      sources.className = "message-sources";
      const heading = document.createElement("b");
      heading.textContent = "Источники поиска";
      sources.append(heading);
      options.sources.forEach(source => {
        const link = document.createElement("a");
        link.href = source.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = source.title || source.url;
        sources.append(link);
      });
      contentColumn.append(sources);
    }

    if (options.imageUrl) {
      const image = document.createElement("img");
      image.className = "generated-image";
      image.alt = options.imageAlt || "Изображение, созданное Jarvis";
      image.src = options.imageUrl;
      image.loading = "lazy";
      contentColumn.append(image);
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    contentColumn.append(meta);
    row.append(avatar, contentColumn);
    host.append(row);
    host.scrollTop = host.scrollHeight;
    return { row, bubble };
  }

  function renderMessages() {
    const host = $("messages");
    const welcome = $("welcome");
    if (!host) return;
    host.replaceChildren();
    const chat = currentChat();
    const messages = chat?.messages || [];
    if (welcome) welcome.hidden = messages.length > 0;
    messages.forEach(message => addMessage(message.role, message.content));
  }

  function pushMessage(role, content) {
    const chat = currentChat() || createChat(false);
    const item = { role, content: String(content || "").slice(0, MAX_MESSAGE_CHARS), createdAt: Date.now() };
    chat.messages.push(item);
    chat.messages = chat.messages.slice(-MAX_MESSAGES);
    chat.title = chatTitle(chat.messages);
    chat.updatedAt = Date.now();
    state.chats.sort((a, b) => b.updatedAt - a.updatedAt);
    persistChats();
    renderChatList();
    return item;
  }

  function getAccessKey() {
    try { return sessionStorage.getItem(KEYS.accessKey) || ""; }
    catch { return ""; }
  }

  function authHeaders(json = true) {
    const headers = {};
    if (json) headers["Content-Type"] = "application/json";
    const key = getAccessKey();
    if (key) headers.Authorization = "Bearer " + key;
    return headers;
  }

  async function api(path, payload, options = {}) {
    const response = await fetch(path, {
      method: options.method || "POST",
      headers: options.headers || authHeaders(options.json !== false),
      body: options.body !== undefined ? options.body : JSON.stringify(payload || {}),
      cache: "no-store",
      signal: options.signal
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || ("Сервер ответил HTTP " + response.status + "."));
    return data;
  }

  function renderFeatureState(id, enabled, readyText = "Подключено", disabledText = "Не подключено") {
    const element = $(id);
    if (!element) return;
    element.textContent = enabled ? readyText : disabledText;
    element.classList.toggle("pending", !enabled);
    element.classList.toggle("ready", enabled);
  }

  async function checkHealth() {
    const label = $("connectionLabel");
    const sub = $("connectionSub");
    if (label) label.textContent = "Проверка соединения…";
    try {
      const response = await fetch("/api/health", { cache: "no-store", signal: AbortSignal.timeout(9000) });
      const data = await response.json();
      state.health = data;
      state.features = data.features || {};
      const modelReady = Boolean(data.configured);
      const siteReady = response.ok && data.site === "online";
      if ($("statusDot")) $("statusDot").classList.toggle("ready", modelReady);
      if (label) label.textContent = modelReady ? "ИИ-сервер подключён" : "Jarvis онлайн · модель не подключена";
      const architecture = data.architecture || {};
      const formatParameters = value => Number.isFinite(Number(value))
        ? new Intl.NumberFormat("ru-RU", { notation: "compact", maximumFractionDigits: 1 }).format(Number(value))
        : null;
      const totalParameters = formatParameters(architecture.parameters_total || data.parameters);
      const activeParameters = formatParameters(architecture.parameters_active_estimate);
      const architectureLabel = modelReady
        ? [
            totalParameters ? totalParameters + " параметров" : null,
            activeParameters ? activeParameters + " активно на токен" : null,
            architecture.context_length ? "контекст " + architecture.context_length : null,
            architecture.experts > 1 ? architecture.experts + " экспертов · top-" + architecture.experts_per_token : null,
            data.dtype || null,
            data.device || null
          ].filter(Boolean).join(" · ")
        : "";
      if (sub) sub.textContent = modelReady
        ? [data.model || "Собственный Transformer", architectureLabel].filter(Boolean).join(" · ")
        : "Веб-сайт доступен, но обученный checkpoint собственного ядра ещё не подключён";
      if ($("modelState")) $("modelState").textContent = modelReady
        ? "Jarvis · " + (activeParameters || totalParameters || "модель готова")
        : "Собственное ядро не подключено";
      document.querySelector(".model-indicator-dot")?.classList.toggle("ready", modelReady);
      renderFeatureState("voiceFeature", Boolean(window.SpeechRecognition || window.webkitSpeechRecognition), "Доступно в браузере", "Нет поддержки браузера");
      renderFeatureState("searchFeature", Boolean(state.features.search), "Поиск подключён", "Поиск не подключён");
      renderFeatureState("documentFeature", Boolean(state.features.documents), "PDF/DOCX подключены", "Обработка не подключена");
      renderFeatureState("visionFeature", Boolean(state.features.vision), "Анализ изображений подключён", "Vision не подключён");
      renderFeatureState("imageFeature", Boolean(state.features.imageGeneration), "Генератор подключён", "Генератор не подключён");
      const ownBrainConfigured = Boolean(state.features.ownBrainCheckpoint || state.features.ownBrainRemote);
      const expertLabel = architecture.experts > 1
        ? "MoE · " + architecture.experts + " экспертов, top-" + architecture.experts_per_token
        : "Плотный Transformer";
      renderFeatureState("brainFeature", modelReady, modelReady ? expertLabel : "Собственный checkpoint не загружен");
      updateNetworkStatus(navigator.onLine && siteReady);
      return data;
    } catch (error) {
      updateNetworkStatus(false);
      if (label) label.textContent = "Нет соединения с сервером";
      if (sub) sub.textContent = "Проверь интернет-подключение";
      if ($("modelState")) $("modelState").textContent = "Сервер недоступен";
      return null;
    }
  }

  function updateNetworkStatus(online) {
    const indicator = $("networkIndicator");
    const label = $("networkLabel");
    if (!indicator) return;
    indicator.classList.toggle("offline", !online);
    indicator.classList.toggle("online", Boolean(online));
    if (label) label.textContent = online ? "Сеть активна" : "Нет сети";
    indicator.setAttribute("aria-label", online ? "Соединение с сервером доступно" : "Нет соединения с сервером");
  }

  function applyPreferences() {
    const allowedThemes = ["cyan", "violet", "mint"];
    const theme = allowedThemes.includes(state.preferences.theme)
      ? state.preferences.theme
      : "cyan";

    document.documentElement.dataset.theme = theme;
    document.body.classList.toggle("reduce-motion", Boolean(state.preferences.reducedMotion));
    document.body.classList.toggle("compact-ui", Boolean(state.preferences.compactUI));

    if ($("accentTheme")) $("accentTheme").value = theme;
    if ($("prefCompactUI")) $("prefCompactUI").checked = Boolean(state.preferences.compactUI);
    if ($("prefReducedMotion")) $("prefReducedMotion").checked = Boolean(state.preferences.reducedMotion);
    if ($("prefSpeakReplies")) $("prefSpeakReplies").checked = Boolean(state.preferences.speakReplies);
  }

  function savePreferences() {
    storage.set(KEYS.preferences, JSON.stringify(state.preferences));
    applyPreferences();
    if ($("preferencesStatus")) {
      $("preferencesStatus").textContent = "Настройки сохранены на этом устройстве.";
    }
  }

  function loadSettings() {
    if ($("accessKey")) $("accessKey").value = getAccessKey();
    if ($("memoryText")) $("memoryText").value = storage.get(KEYS.memory);
    try {
      const saved = JSON.parse(storage.get(KEYS.preferences, "{}"));
      if (saved && typeof saved === "object" && !Array.isArray(saved)) {
        state.preferences = {
          speakReplies: Boolean(saved.speakReplies),
          reducedMotion: Boolean(saved.reducedMotion),
          compactUI: Boolean(saved.compactUI),
          theme: ["cyan", "violet", "mint"].includes(saved.theme) ? saved.theme : "cyan"
        };
      }
    } catch {
      state.preferences = { speakReplies: false, reducedMotion: false, compactUI: false, theme: "cyan" };
    }
    applyPreferences();
    renderKnowledge();
    renderCommands();
  }

  function saveAccessKey() {
    const key = ($("accessKey")?.value || "").trim();
    if (key && key.length < 32) {
      $("accessKey").setCustomValidity("Код доступа должен быть длиннее 31 символа.");
      $("accessKey").reportValidity();
      return false;
    }
    $("accessKey")?.setCustomValidity("");
    try {
      if (key) sessionStorage.setItem(KEYS.accessKey, key);
      else sessionStorage.removeItem(KEYS.accessKey);
    } catch {
      toast("Браузер не разрешил сохранить код доступа в сессии.");
      return false;
    }
    if ($("settingsStatus")) $("settingsStatus").textContent = key
      ? "Личный код доступа сохранён до закрытия вкладки."
      : "Код доступа удалён из этой вкладки.";
    return true;
  }

  function fileChip(file, index) {
    const chip = document.createElement("span");
    chip.className = "attachment-chip";
    const name = document.createElement("span");
    name.textContent = file.name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.title = "Убрать файл";
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      state.pendingFiles.splice(index, 1);
      renderAttachments();
    });
    chip.append(name, remove);
    return chip;
  }

  function renderAttachments() {
    const host = $("attachmentList");
    if (!host) return;
    host.replaceChildren();
    state.pendingFiles.forEach((file, index) => host.append(fileChip(file, index)));
  }

  function fileToBase64(file) {
    return file.arrayBuffer().then(buffer => {
      const bytes = new Uint8Array(buffer);
      let binary = "";
      const chunk = 0x8000;
      for (let offset = 0; offset < bytes.length; offset += chunk) {
        binary += String.fromCharCode(...bytes.subarray(offset, Math.min(offset + chunk, bytes.length)));
      }
      return btoa(binary);
    });
  }

  async function processAttachments() {
    const context = [];
    for (const item of state.pendingFiles) {
      if (item.file.size > MAX_FILE_BYTES) {
        throw new Error("Файл " + item.name + " больше 5 МБ. Уменьши его размер.");
      }
      if (item.kind === "text") {
        context.push("[Содержимое файла " + item.name + "]\n" + item.text.slice(0, 90000));
      } else if (item.kind === "document") {
        setTask("Чтение документа", item.name + " · передача в модуль извлечения");
        if (!state.features.documents) throw new Error("PDF/DOCX-модуль не подключён к серверу. Текстовые файлы можно прикреплять без него.");
        const encoded = await fileToBase64(item.file);
        const result = await api("/api/document", {
          filename: item.name,
          mimeType: item.file.type || (item.name.toLowerCase().endsWith(".pdf")
            ? "application/pdf"
            : "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
          fileBase64: encoded
        });
        context.push("[Текст документа " + item.name + "]\n" + String(result.text || "").slice(0, 90000));
      } else if (item.kind === "image") {
        setTask("Анализ изображения", item.name + " · передача в Vision");
        if (!state.features.vision) throw new Error("Анализ изображений пока не подключён. Изображение не будет выдано за прочитанное.");
        const dataUrl = "data:" + (item.file.type || "image/png") + ";base64," + await fileToBase64(item.file);
        const result = await api("/api/vision", { image: dataUrl, prompt: "Опиши содержимое изображения и важные детали. Не придумывай то, чего не видно." });
        context.push("[Анализ изображения " + item.name + "]\n" + String(result.description || "").slice(0, 12000));
      }
    }
    return context.join("\n\n");
  }

  async function performSearch(query) {
    if (!state.features.search) throw new Error("Поиск не подключён к серверу. Я не стану изображать, будто уже нашёл свежие сведения.");
    setTask("Поиск в интернете", "Отправляю запрос поисковому сервису");
    const result = await api("/api/search", { query });
    return Array.isArray(result.results) ? result.results : [];
  }

  function localKnowledgeContext(query) {
    const terms = String(query || "").toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(term => term.length > 2);
    if (!terms.length) return "";
    const matches = [];
    for (const doc of state.knowledge) {
      const content = (doc.name + " " + doc.text).toLowerCase();
      const score = terms.reduce((sum, term) => sum + (content.includes(term) ? 1 : 0), 0);
      if (score > 0) matches.push({ doc, score });
    }
    return matches.sort((a, b) => b.score - a.score).slice(0, 3)
      .map(item => "[Фрагмент локальной базы знаний: " + item.doc.name + "]\n" +
        item.doc.text.slice(0, 5000))
      .join("\n\n");
  }

  function detectDesktopAction(text) {
    const value = String(text || "").trim().replace(/[.!?]+$/, "");
    const patterns = [
      { app: "notepad", re: /^(открой|откройте|запусти|запустите|открыть|запустить)\s+(мне\s+)?(блокнот|notepad)$/i },
      { app: "calculator", re: /^(открой|откройте|запусти|запустите|открыть|запустить)\s+(мне\s+)?(калькулятор|calculator)$/i },
      { app: "explorer", re: /^(открой|откройте|запусти|запустите|открыть|запустить)\s+(мне\s+)?(проводник|explorer)$/i },
      { app: "paint", re: /^(открой|откройте|запусти|запустите|открыть|запустить)\s+(мне\s+)?(paint|паинт)$/i },
      { app: "settings", re: /^(открой|откройте|запусти|запустите|открыть|запустить)\s+(мне\s+)?(параметры|настройки windows)$/i }
    ];
    return patterns.find(item => item.re.test(value))?.app || null;
  }

  async function runDesktopAction(rawText, app) {
    const text = String(rawText || "").trim();
    if (state.busy) return null;
    state.busy = true;
    if ($("sendButton")) $("sendButton").disabled = true;
    if ($("prompt")) $("prompt").disabled = true;
    pushMessage("user", text);
    addMessage("user", text);
    const response = addMessage("assistant", "Передаю команду настольному модулю Windows…");
    setTask("Открытие приложения Windows", "Запрос отправлен через защищённый список разрешённых действий");
    try {
      const result = await window.jarvisDesktop.request("open_app", { app });
      if (!result?.ok) throw new Error(result?.error || "Windows отклонил действие.");
      const message = result.message || "Приложение Windows запущено.";
      response.bubble.textContent = message;
      pushMessage("assistant", message);
      finishTask("Действие выполнено", message);
      return { text: message, error: false };
    } catch (error) {
      const message = "Не удалось выполнить команду Windows: " + (error.message || "ошибка модуля");
      response.bubble.textContent = message;
      pushMessage("assistant", message);
      finishTask("Действие не выполнено", "Настольный модуль не подтвердил запуск");
      return { text: message, error: true };
    } finally {
      state.busy = false;
      if ($("sendButton")) $("sendButton").disabled = false;
      if ($("prompt")) {
        $("prompt").disabled = false;
        $("prompt").value = "";
        $("prompt").focus();
      }
    }
  }

  async function sendMessage(rawText, options = {}) {
    const text = String(rawText || "").trim();
    if (state.busy || (!text && state.pendingFiles.length === 0)) return null;
    const desktopAction = text ? detectDesktopAction(text) : null;
    if (desktopAction && window.jarvisDesktop?.available) {
      return runDesktopAction(text, desktopAction);
    }
    state.busy = true;
    if ($("sendButton")) $("sendButton").disabled = true;
    if ($("prompt")) $("prompt").disabled = true;

    const fileNames = state.pendingFiles.map(file => file.name);
    pushMessage("user", text + (fileNames.length ? "\nПрикреплено: " + fileNames.join(", ") : ""));
    addMessage("user", text + (fileNames.length ? "\nФайлы: " + fileNames.join(", ") : ""));
    const assistant = addMessage("assistant", "Запрос отправляется в Jarvis…");
    setTask("Подготовка запроса", "Собираю контекст диалога и прикреплённые материалы");

    let responseText = "";
    let sources = [];
    try {
      const fileContext = await processAttachments();
      const knowledgeContext = localKnowledgeContext(text);
      if ($("webSearchToggle")?.checked) {
        sources = await performSearch(text);
      }
      const searchContext = sources.length
        ? "[Результаты веб-поиска. Проверяй содержание и даты источников, не выдавай фрагменты за полный текст страниц]\n" +
          sources.map((source, index) => (index + 1) + ". " + source.title + "\n" + source.url + "\n" + source.snippet).join("\n\n")
        : "";
      const memory = $("memoryText")?.value || storage.get(KEYS.memory);
      const promptContent = [
        memory ? "[Личная память пользователя]\n" + memory : "",
        knowledgeContext,
        fileContext,
        searchContext,
        text
      ].filter(Boolean).join("\n\n");

      const chat = currentChat();
      const history = (chat?.messages || []).slice(-20).filter(message =>
        ["user", "assistant"].includes(message.role)
      );
      const messages = [
        {
          role: "system",
          content: "Ты Jarvis, персональный ИИ-помощник. Отвечай на языке пользователя. Будь точным, отличай факты от предположений, учитывай переданную историю, память и материалы. Не утверждай, что выполнил действие, если соответствующий инструмент не подтвердил результат. Если свежесть важна, указывай дату источника и дату события. Не выдумывай источники, файлы и результаты инструментов."
        },
        ...history.slice(0, -1),
        { role: "user", content: promptContent }
      ];
      setTask("Ожидание ответа ИИ", "Запрос передан серверу модели");
      const data = await api("/api/chat", { messages, max_tokens: 1200, temperature: 0.65 });
      responseText = data.choices?.[0]?.message?.content || data.reply || "";
      if (typeof responseText !== "string" || !responseText.trim()) {
        throw new Error("Модель вернула пустой ответ.");
      }
      responseText = responseText.trim();
      assistant.bubble.textContent = responseText;
      if (sources.length) {
        const sourceHost = document.createElement("div");
        sourceHost.className = "message-sources";
        const heading = document.createElement("b");
        heading.textContent = "Источники поиска";
        sourceHost.append(heading);
        sources.forEach(source => {
          if (!source.url) return;
          const link = document.createElement("a");
          link.href = source.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = source.title || source.url;
          sourceHost.append(link);
        });
        assistant.row.querySelector(".message-content")?.append(sourceHost);
      }
      pushMessage("assistant", responseText);
      state.lastAssistantText = responseText;
      finishTask("Ответ получен", "Диалог сохранён на этом устройстве");
      if (options.voice || state.preferences.speakReplies) await speakText(responseText);
      return { text: responseText, error: false };
    } catch (error) {
      const message = error.message || "Неизвестная ошибка.";
      responseText = "Не удалось получить ответ от модели: " + message +
        "\n\nПроверь код доступа и настройки сервера. Jarvis не подменяет отсутствие модели выдуманным ответом.";
      if (assistant?.bubble) assistant.bubble.textContent = responseText;
      pushMessage("assistant", responseText);
      finishTask("Запрос не выполнен", "Сервер вернул ошибку");
      return { text: responseText, error: true };
    } finally {
      state.pendingFiles = [];
      renderAttachments();
      if ($("fileInput")) $("fileInput").value = "";
      if ($("prompt")) {
        $("prompt").value = "";
        $("prompt").disabled = false;
        $("prompt").style.height = "auto";
      }
      if ($("sendButton")) $("sendButton").disabled = false;
      state.busy = false;
      if (!options.voice) $("prompt")?.focus();
    }
  }

  async function generateImage(rawPrompt) {
    const prompt = String(rawPrompt || "").trim();
    if (prompt.length < 3) {
      toast("Сначала опиши, какое изображение нужно создать.");
      $("prompt")?.focus();
      return;
    }
    if (state.busy) return;
    state.busy = true;
    if ($("sendButton")) $("sendButton").disabled = true;
    addMessage("user", "Создать изображение: " + prompt);
    pushMessage("user", "Создать изображение: " + prompt);
    const resultMessage = addMessage("assistant", "Подготавливаю запрос к генератору…");
    setTask("Генерация изображения", "Отправляю запрос подключённому графическому сервису");
    try {
      if (!state.features.imageGeneration) throw new Error("Генератор изображений не подключён на сервере.");
      const result = await api("/api/image", { prompt });
      const imageUrl = result.image || result.url;
      if (!imageUrl) throw new Error("Сервис не вернул изображение.");
      resultMessage.bubble.textContent = "Изображение создано подключённым сервисом.";
      const image = document.createElement("img");
      image.className = "generated-image";
      image.alt = prompt;
      image.src = imageUrl;
      image.loading = "lazy";
      resultMessage.row.querySelector(".message-content")?.append(image);
      pushMessage("assistant", "Изображение создано: " + prompt);
      finishTask("Изображение готово", "Результат показан в диалоге");
    } catch (error) {
      const text = "Не удалось создать изображение: " + (error.message || "ошибка генератора");
      resultMessage.bubble.textContent = text;
      pushMessage("assistant", text);
      finishTask("Генерация не выполнена", "Проверь подключение генератора");
    } finally {
      state.busy = false;
      if ($("sendButton")) $("sendButton").disabled = false;
      if ($("prompt")) $("prompt").focus();
    }
  }

  function loadKnowledge() {
    try {
      const docs = JSON.parse(storage.get(KEYS.knowledge, "[]"));
      state.knowledge = Array.isArray(docs)
        ? docs.filter(doc => doc && typeof doc.name === "string" && typeof doc.text === "string")
          .slice(0, 100)
        : [];
    } catch {
      state.knowledge = [];
      toast("Локальная база знаний повреждена. Исходные данные не удалялись.");
    }
  }

  function persistKnowledge() {
    storage.set(KEYS.knowledge, JSON.stringify(state.knowledge));
    renderKnowledge();
  }

  function renderKnowledge() {
    const host = $("knowledgeDocuments");
    if (!host) return;
    host.replaceChildren();
    if ($("knowledgeCount")) $("knowledgeCount").textContent = String(state.knowledge.length);
    if ($("knowledgeStatus")) $("knowledgeStatus").textContent =
      state.knowledge.length ? "Документы сохранены локально и доступны для поиска в диалоге." : "Пока нет документов. Добавь текстовые файлы.";
    state.knowledge.forEach(doc => {
      const row = document.createElement("article");
      row.className = "knowledge-document";
      const copy = document.createElement("div");
      const title = document.createElement("b");
      title.textContent = doc.name;
      const sub = document.createElement("small");
      sub.textContent = (doc.text.length.toLocaleString("ru-RU") + " символов · " +
        new Date(doc.addedAt || Date.now()).toLocaleDateString());
      copy.append(title, sub);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "quiet-button";
      remove.textContent = "Удалить";
      remove.addEventListener("click", () => {
        state.knowledge = state.knowledge.filter(item => item.id !== doc.id);
        persistKnowledge();
      });
      row.append(copy, remove);
      host.append(row);
    });
  }

  async function importKnowledge(files) {
    for (const file of files) {
      if (file.size > 2 * 1024 * 1024) {
        toast(file.name + ": для локальной базы предел 2 МБ на файл.");
        continue;
      }
      if (!/\.(txt|md|csv|json|log|py|js|ts|html|css|xml|yaml|yml|toml|ini|sql|kt|cs|java)$/i.test(file.name)) {
        toast(file.name + ": этот формат пока не добавляется в локальную базу.");
        continue;
      }
      const text = await file.text();
      state.knowledge.unshift({
        id: newId(),
        name: file.name,
        text: text.slice(0, 200000),
        addedAt: Date.now()
      });
    }
    state.knowledge = state.knowledge.slice(0, 100);
    persistKnowledge();
  }

  function searchKnowledge(query) {
    const terms = String(query || "").toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(term => term.length > 2);
    const host = $("knowledgeResults");
    if (!host) return;
    host.replaceChildren();
    if (!terms.length) return;
    const matches = [];
    state.knowledge.forEach(doc => {
      const lower = doc.text.toLowerCase();
      const score = terms.reduce((total, term) => total + (lower.includes(term) ? 1 : 0), 0);
      if (score) {
        const firstTerm = terms.find(term => lower.includes(term)) || "";
        const position = lower.indexOf(firstTerm);
        const excerpt = doc.text.slice(Math.max(0, position - 180), Math.min(doc.text.length, position + 900));
        matches.push({ doc, score, excerpt });
      }
    });
    matches.sort((a, b) => b.score - a.score).slice(0, 12).forEach(match => {
      const row = document.createElement("article");
      row.className = "knowledge-result";
      const title = document.createElement("b");
      title.textContent = match.doc.name + " · совпадений: " + match.score;
      const excerpt = document.createElement("p");
      excerpt.textContent = match.excerpt;
      row.append(title, excerpt);
      host.append(row);
    });
    if (!host.childElementCount) {
      const empty = document.createElement("small");
      empty.textContent = "Подходящих фрагментов не найдено.";
      host.append(empty);
    }
  }

  function loadCommands() {
    try {
      const parsed = JSON.parse(storage.get(KEYS.commands, "[]"));
      state.commands = Array.isArray(parsed) ? parsed.filter(command =>
        command && typeof command.id === "string" &&
        typeof command.name === "string" &&
        typeof command.prompt === "string"
      ).slice(0, 40) : [];
    } catch { state.commands = []; }
  }

  function persistCommands() {
    storage.set(KEYS.commands, JSON.stringify(state.commands));
    renderCommands();
  }

  function renderCommands() {
    const host = $("customCommands");
    if (!host) return;
    host.replaceChildren();
    if (!state.commands.length) {
      const empty = document.createElement("p");
      empty.className = "inline-status";
      empty.textContent = "Пока нет пользовательских команд. Создай команду, которая запускает сохранённый сценарий запроса к Jarvis.";
      host.append(empty);
      return;
    }
    state.commands.forEach(command => {
      const row = document.createElement("article");
      row.className = "custom-command";
      const detail = document.createElement("div");
      const title = document.createElement("b");
      title.textContent = command.name;
      const prompt = document.createElement("small");
      prompt.textContent = command.prompt;
      detail.append(title, prompt);
      const actions = document.createElement("div");
      const run = document.createElement("button");
      run.type = "button";
      run.className = "primary-button";
      run.textContent = "Запустить";
      run.addEventListener("click", () => {
        showView("chat");
        sendMessage(command.prompt);
      });
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "quiet-button";
      remove.textContent = "Удалить";
      remove.addEventListener("click", () => {
        state.commands = state.commands.filter(item => item.id !== command.id);
        persistCommands();
      });
      actions.append(run, remove);
      row.append(detail, actions);
      host.append(row);
    });
  }

  function addCustomCommand() {
    const name = ($("commandName")?.value || "").trim();
    const prompt = ($("commandPrompt")?.value || "").trim();
    if (!name || !prompt) {
      toast("Заполни название и действие команды.");
      return;
    }
    state.commands.unshift({ id: newId(), name: name.slice(0, 48), prompt: prompt.slice(0, 600) });
    state.commands = state.commands.slice(0, 40);
    persistCommands();
    $("commandName").value = "";
    $("commandPrompt").value = "";
    toast("Команда сохранена. Она отправляет подготовленный запрос Jarvis и не запускает произвольный код на компьютере.");
  }

  function setPlusMenu(open) {
    const menu = $("plusMenu");
    if (!menu) return;
    menu.hidden = !open;
    $("plusButton")?.setAttribute("aria-expanded", String(open));
  }

  function togglePlusMenu() {
    setPlusMenu($("plusMenu")?.hidden !== false);
  }

  function startSingleMic() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      toast("Этот браузер не поддерживает распознавание речи. Открой Jarvis в Chrome или Edge.");
      return;
    }
    try {
      state.voiceSingleShot = true;
      const recognition = new SpeechRecognition();
      state.voiceRecognition = recognition;
      recognition.lang = "ru-RU";
      recognition.interimResults = true;
      recognition.continuous = false;
      recognition.onresult = event => {
        const transcript = Array.from(event.results).map(result => result[0]?.transcript || "").join(" ").trim();
        if (transcript && $("prompt")) $("prompt").value = transcript;
      };
      recognition.onerror = () => toast("Не удалось распознать речь. Проверь разрешение микрофона.");
      recognition.onend = () => {
        state.voiceRecognition = null;
        state.voiceSingleShot = false;
        $("micButton")?.classList.remove("recording");
      };
      $("micButton")?.classList.add("recording");
      recognition.start();
    } catch (error) {
      state.voiceRecognition = null;
      state.voiceSingleShot = false;
      $("micButton")?.classList.remove("recording");
      toast("Не удалось включить микрофон: " + (error.message || "доступ запрещён"));
    }
  }

  function openVoiceCall() {
    if (!$("voiceOverlay")) return;
    $("voiceOverlay").hidden = false;
    if ($("voiceStatus")) $("voiceStatus").textContent = "Голосовой сеанс готов. Нажми «Начать разговор».";
    $("startVoice")?.focus();
  }

  function closeVoiceCall() {
    stopVoiceSession();
    if ($("voiceOverlay")) $("voiceOverlay").hidden = true;
  }

  function startVoiceSession() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      if ($("voiceStatus")) $("voiceStatus").textContent = "В этом браузере нет поддержки распознавания речи. Попробуй Chrome или Edge.";
      return;
    }
    state.voiceSessionActive = true;
    state.voiceProcessing = false;
    $("voiceOrb")?.classList.add("active");
    if ($("voiceStatus")) $("voiceStatus").textContent = "Слушаю. Говори, когда будешь готов.";
    startContinuousRecognition();
  }

  function startContinuousRecognition() {
    if (!state.voiceSessionActive || state.voiceProcessing || state.voiceRecognition) return;
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) return;
    try {
      const recognition = new SpeechRecognition();
      state.voiceRecognition = recognition;
      recognition.lang = "ru-RU";
      recognition.continuous = false;
      recognition.interimResults = true;
      let finalText = "";
      recognition.onresult = event => {
        let interim = "";
        for (let index = event.resultIndex; index < event.results.length; index += 1) {
          const part = event.results[index][0]?.transcript || "";
          if (event.results[index].isFinal) finalText += part;
          else interim += part;
        }
        const shown = (finalText + " " + interim).trim();
        if ($("voiceTranscript") && shown) $("voiceTranscript").textContent = shown;
      };
      recognition.onerror = event => {
        if (event.error !== "no-speech" && $("voiceStatus")) {
          $("voiceStatus").textContent = "Ошибка микрофона: " + event.error;
        }
      };
      recognition.onend = async () => {
        state.voiceRecognition = null;
        const transcript = finalText.trim();
        if (transcript && state.voiceSessionActive) {
          state.voiceProcessing = true;
          if ($("voiceStatus")) $("voiceStatus").textContent = "Отправляю сказанное Jarvis…";
          await sendMessage(transcript, { voice: true });
          state.voiceProcessing = false;
          if ($("voiceTranscript")) $("voiceTranscript").textContent = "Можешь продолжать разговор.";
          if ($("voiceStatus")) $("voiceStatus").textContent = "Слушаю следующий запрос.";
        }
        if (state.voiceSessionActive && !state.voiceProcessing) {
          setTimeout(startContinuousRecognition, 500);
        }
      };
      recognition.start();
    } catch (error) {
      state.voiceRecognition = null;
      if ($("voiceStatus")) $("voiceStatus").textContent = "Не удалось запустить микрофон: " + (error.message || "ошибка");
    }
  }

  async function speakText(text) {
    if (!("speechSynthesis" in window) || !text) return;
    return new Promise(resolve => {
      try {
        speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(String(text).slice(0, 12000));
        utterance.lang = "ru-RU";
        utterance.rate = 1;
        utterance.onend = resolve;
        utterance.onerror = resolve;
        speechSynthesis.speak(utterance);
      } catch { resolve(); }
    });
  }

  function stopVoiceSession() {
    state.voiceSessionActive = false;
    state.voiceProcessing = false;
    if (state.voiceRecognition) {
      try { state.voiceRecognition.stop(); } catch {}
      state.voiceRecognition = null;
    }
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    $("voiceOrb")?.classList.remove("active");
    if ($("voiceStatus")) $("voiceStatus").textContent = "Голосовой сеанс завершён.";
  }

  function installInstructions() {
    const ua = navigator.userAgent;
    if (/Android/i.test(ua)) return "На Android открой меню браузера ⋮ и выбери «Установить приложение» или «Добавить на главный экран».";
    if (/Windows/i.test(ua)) return "Для отдельной программы Windows используй установщик из раздела загрузок сайта, когда он опубликован. PWA можно установить из меню Edge или Chrome.";
    return "Открой меню браузера и выбери «Установить Jarvis» или «Добавить на главный экран».";
  }

  function exportChats() {
    const payload = {
      exportedAt: new Date().toISOString(),
      chats: state.chats,
      memory: storage.get(KEYS.memory),
      knowledge: state.knowledge,
      commands: state.commands
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "jarvis-export-" + new Date().toISOString().slice(0, 10) + ".json";
    anchor.click();
    URL.revokeObjectURL(url);
    toast("Экспорт создан на этом устройстве.");
  }

  function setUpInstallPrompt() {
    window.addEventListener("beforeinstallprompt", event => {
      event.preventDefault();
      state.installPrompt = event;
      $("installButton")?.classList.add("install-ready");
    });
    window.addEventListener("appinstalled", () => {
      state.installPrompt = null;
      if ($("installButton")) {
        $("installButton").textContent = "✓ Установлено";
        $("installButton").disabled = true;
      }
      toast("Jarvis установлен как веб-приложение.");
    });
    $("installButton")?.addEventListener("click", async () => {
      if (!state.installPrompt) {
        toast(installInstructions());
        return;
      }
      state.installPrompt.prompt();
      const choice = await state.installPrompt.userChoice;
      if (choice?.outcome === "accepted") toast("Установка Jarvis запущена.");
      state.installPrompt = null;
    });
  }

  function bindEvents() {
    $("newChat")?.addEventListener("click", () => createChat());
    $("refreshChats")?.addEventListener("click", renderChatList);
    $("openSettings")?.addEventListener("click", () => showView("settings"));
    $("settingsShortcut")?.addEventListener("click", () => showView("settings"));
    $("openSidebar")?.addEventListener("click", () => $("sidebar")?.classList.toggle("open"));
    $("closeSidebar")?.addEventListener("click", () => $("sidebar")?.classList.remove("open"));
    document.querySelectorAll("[data-panel]").forEach(button => {
      button.addEventListener("click", () => showView(button.dataset.panel));
    });

    $("chatForm")?.addEventListener("submit", event => {
      event.preventDefault();
      sendMessage($("prompt")?.value || "");
    });
    $("prompt")?.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        $("chatForm")?.requestSubmit();
      }
    });
    $("prompt")?.addEventListener("input", () => {
      const field = $("prompt");
      field.style.height = "auto";
      field.style.height = Math.min(field.scrollHeight, 180) + "px";
    });

    $("plusButton")?.addEventListener("click", togglePlusMenu);
    $("plusAttach")?.addEventListener("click", () => { setPlusMenu(false); $("fileInput")?.click(); });
    $("plusImage")?.addEventListener("click", () => {
      setPlusMenu(false);
      const text = $("prompt")?.value || "";
      if (text.trim()) generateImage(text);
      else toast("Введи описание изображения в поле сообщения, затем нажми «Создать изображение».");
    });
    $("plusKnowledge")?.addEventListener("click", () => {
      setPlusMenu(false);
      $("knowledgeFiles")?.click();
    });
    document.addEventListener("click", event => {
      if (!event.target.closest(".plus-control")) setPlusMenu(false);
    });

    $("attachButton")?.addEventListener("click", () => $("fileInput")?.click());
    $("fileInput")?.addEventListener("change", event => {
      const selected = Array.from(event.target.files || []);
      selected.forEach(file => {
        const isImage = file.type.startsWith("image/");
        const isDocument = /\.(pdf|docx)$/i.test(file.name);
        state.pendingFiles.push({
          file,
          name: file.name,
          kind: isImage ? "image" : (isDocument ? "document" : "text"),
          text: ""
        });
      });
      const pendingText = state.pendingFiles.filter(item => item.kind === "text" && !item.text);
      pendingText.reduce((promise, item) => promise.then(async () => { item.text = await item.file.text(); }), Promise.resolve())
        .then(renderAttachments)
        .catch(error => toast("Не удалось прочитать файл: " + error.message));
      renderAttachments();
    });
    $("micButton")?.addEventListener("click", startSingleMic);
    $("voiceCallButton")?.addEventListener("click", openVoiceCall);
    $("closeVoice")?.addEventListener("click", closeVoiceCall);
    $("startVoice")?.addEventListener("click", startVoiceSession);
    $("stopVoice")?.addEventListener("click", stopVoiceSession);
    $("voiceOverlay")?.addEventListener("click", event => {
      if (event.target === $("voiceOverlay")) closeVoiceCall();
    });
    $("saveAccessKey")?.addEventListener("click", async () => {
      if (saveAccessKey()) await checkHealth();
    });
    $("toggleAccessKey")?.addEventListener("click", () => {
      const field = $("accessKey");
      if (!field) return;
      field.type = field.type === "password" ? "text" : "password";
      $("toggleAccessKey").textContent = field.type === "password" ? "Показать" : "Скрыть";
    });
    $("removeAccessKey")?.addEventListener("click", () => {
      if ($("accessKey")) $("accessKey").value = "";
      saveAccessKey();
      toast("Личный код доступа удалён из текущей сессии.");
    });
    $("testConnection")?.addEventListener("click", async () => {
      if (saveAccessKey()) {
        const data = await checkHealth();
        if ($("settingsStatus")) $("settingsStatus").textContent = data
          ? "Соединение с сайтом проверено. Статус модели показан вверху."
          : "Сайт не ответил на запрос проверки.";
      }
    });
    $("clearMemory")?.addEventListener("click", () => {
      if (!window.confirm("Очистить локальную память Jarvis?")) return;
      if ($("memoryText")) $("memoryText").value = "";
      storage.set(KEYS.memory, "");
      if ($("memorySaveState")) $("memorySaveState").textContent = "Память очищена";
    });
    $("memoryText")?.addEventListener("input", () => {
      storage.set(KEYS.memory, $("memoryText").value);
      if ($("memorySaveState")) $("memorySaveState").textContent = "Сохранено автоматически";
    });
    $("importKnowledge")?.addEventListener("click", () => $("knowledgeFiles")?.click());
    $("knowledgeFiles")?.addEventListener("change", async event => {
      await importKnowledge(Array.from(event.target.files || []));
      event.target.value = "";
    });
    $("knowledgeSearch")?.addEventListener("input", event => searchKnowledge(event.target.value));
    $("createCommand")?.addEventListener("click", addCustomCommand);
    $("exportData")?.addEventListener("click", exportChats);
    $("accentTheme")?.addEventListener("change", event => {
      state.preferences.theme = event.target.value;
      savePreferences();
    });
    $("prefCompactUI")?.addEventListener("change", event => {
      state.preferences.compactUI = event.target.checked;
      savePreferences();
    });
    $("prefReducedMotion")?.addEventListener("change", event => {
      state.preferences.reducedMotion = event.target.checked;
      savePreferences();
    });
    $("prefSpeakReplies")?.addEventListener("change", event => {
      state.preferences.speakReplies = event.target.checked;
      savePreferences();
    });
    $("webSearchToggle")?.addEventListener("change", event => {
      if (event.target.checked && !state.features.search) {
        toast("Поисковый провайдер не настроен. Переключатель не подключает его автоматически.");
      }
    });
    window.addEventListener("online", () => { updateNetworkStatus(true); checkHealth(); });
    window.addEventListener("offline", () => updateNetworkStatus(false));
  }

  function bridgeDesktop() {
    const desktop = window.jarvisDesktop;
    document.querySelectorAll("[data-desktop-app]").forEach(button => {
      button.addEventListener("click", async () => {
        if (!desktop || typeof desktop.request !== "function") {
          toast("Запуск приложений Windows доступен только в настольной версии Jarvis.");
          return;
        }
        try {
          const result = await desktop.request("open_app", { app: button.dataset.desktopApp });
          if (!result?.ok) throw new Error(result?.error || "Windows не подтвердил запуск.");
          toast(result.message || "Приложение Windows запущено.");
        } catch (error) {
          toast("Не удалось открыть приложение: " + (error.message || "ошибка"));
        }
      });
    });
    $("openVoiceFromApps")?.addEventListener("click", openVoiceCall);
  }

  function init() {
    loadChats();
    loadKnowledge();
    loadCommands();
    loadSettings();
    bindEvents();
    setUpInstallPrompt();
    renderChatList();
    renderMessages();
    bridgeDesktop();

    if (navigator.serviceWorker && location.protocol === "https:") {
      window.addEventListener("load", () => {
        navigator.serviceWorker.register("/service-worker.js").catch(() => {
          toast("Офлайн-кэш пока недоступен. Сайт продолжит работать онлайн.");
        });
      });
    }
    checkHealth();
    if (new URLSearchParams(location.search).get("new-chat") === "1") createChat();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();