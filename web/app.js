import { extractMemoryCandidates, mergeMemoryFacts, findRelatedChats, buildMemoryContext, rankKnowledgeChunks } from "./memory-core.js";

(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const KEYS = {
    accessKey: "jarvis.web.accessKey",
    memory: "jarvis.web.memory.v2",
    autoMemory: "jarvis.web.autoMemory.v1",
    autoMemoryIndexed: "jarvis.web.autoMemoryIndexed.v1",
    legacyMemoryImported: "jarvis.web.legacyMemoryImported.v1",
    chats: "jarvis.web.chats.v2",
    activeChat: "jarvis.web.activeChat.v2",
    knowledge: "jarvis.web.knowledge.v1",
    commands: "jarvis.web.commands.v1",
    preferences: "jarvis.web.preferences.v1",
    labHistory: "jarvis.web.labHistory.v1"
  };
  const MAX_CHATS = 40;
  const MAX_MESSAGES = 50;
  const MAX_MESSAGE_CHARS = 16000;
  const MAX_FILE_BYTES = 5 * 1024 * 1024;
  const MAX_KNOWLEDGE_TOTAL_CHARS = 1_100_000;
  const MAX_CHAT_STORAGE_CHARS = 900_000;

  const state = {
    chats: [],
    activeChatId: null,
    pendingFiles: [],
    busy: false,
    features: {},
    health: null,
    voiceRecognition: null,
    voiceSessionActive: false,
    voiceProcessing: false,
    voiceSingleShot: false,
    lastAssistantText: "",
    commands: [],
    knowledge: [],
    preferences: { speakReplies: false, reducedMotion: false, compactUI: false, theme: "cyan", responseLanguage: "auto", voiceURI: "", voiceRate: 0.95 },
    labBusy: false,
    labHistory: [],
    autoMemory: [],
    chatStorageTrimmed: false,
    chatStorageWarningShown: false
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

  function serializeChats() {
    let remainingChars = MAX_CHAT_STORAGE_CHARS;
    let trimmed = false;
    const compact = state.chats.slice(0, MAX_CHATS).map(chat => {
      const sourceMessages = (chat.messages || []).slice(-MAX_MESSAGES);
      const selected = [];
      for (const message of [...sourceMessages].reverse()) {
        if (remainingChars <= 0) {
          trimmed = true;
          break;
        }
        const original = String(message.content || "").slice(0, MAX_MESSAGE_CHARS);
        const content = original.slice(0, remainingChars);
        if (content.length < original.length) trimmed = true;
        remainingChars -= content.length;
        selected.push({
          role: message.role,
          content,
          createdAt: message.createdAt || Date.now()
        });
      }
      if (selected.length < sourceMessages.length) trimmed = true;
      return {
        id: chat.id,
        title: chat.title,
        updatedAt: chat.updatedAt,
        messages: selected.reverse()
      };
    });
    state.chatStorageTrimmed = trimmed;
    return JSON.stringify(compact);
  }

  function persistChats() {
    const chatsSaved = storage.set(KEYS.chats, serializeChats());
    const activeSaved = storage.set(KEYS.activeChat, state.activeChatId || "");
    if (state.chatStorageTrimmed && !state.chatStorageWarningShown) {
      state.chatStorageWarningShown = true;
      toast("Локальная история достигла безопасного лимита. Создай резервную копию, чтобы сохранить старые диалоги целиком.");
    }
    return chatsSaved && activeSaved;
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
    state.autoMemory = state.autoMemory.filter(item => item.sourceChatId !== id);
    persistAutoMemory();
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
      settings: "Настройки",
      model: "Jarvis.pro v65"
    };
    if ($("pageTitle")) $("pageTitle").textContent = titles[name] || "Jarvis";
    $("sidebar")?.classList.remove("open");
    if (name === "model") refreshLabStatus();
    if (name === "memory") { renderAutoMemory(); renderHistorySearchResults($("historySearch")?.value || ""); }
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
    if (role === "user") rememberUserMessage(item.content, chat.id);
    return item;
  }

  function persistAutoMemory() {
    state.autoMemory = state.autoMemory
      .filter(item => item && typeof item.id === "string" && typeof item.text === "string")
      .slice(0, 80);
    const saved = storage.set(KEYS.autoMemory, JSON.stringify(state.autoMemory));
    renderAutoMemory();
    return saved;
  }

  function loadAutoMemory() {
    try {
      const parsed = JSON.parse(storage.get(KEYS.autoMemory, "[]"));
      state.autoMemory = Array.isArray(parsed)
        ? mergeMemoryFacts([], parsed, 80)
        : [];
    } catch {
      state.autoMemory = [];
      toast("Автоматическую память не удалось прочитать. История диалогов не удалялась.");
    }

    if (storage.get(KEYS.autoMemoryIndexed) !== "1") {
      for (const chat of state.chats) {
        for (const message of chat.messages || []) {
          if (message.role !== "user") continue;
          state.autoMemory = mergeMemoryFacts(
            state.autoMemory,
            extractMemoryCandidates(message.content, chat.id),
            80
          );
        }
      }
      storage.set(KEYS.autoMemoryIndexed, "1");
    }

    const legacy = storage.get(KEYS.memory, "").trim();
    if (legacy && storage.get(KEYS.legacyMemoryImported) !== "1") {
      state.autoMemory = mergeMemoryFacts(
        state.autoMemory,
        extractMemoryCandidates(legacy, "legacy-memory"),
        80
      );
      storage.set(KEYS.legacyMemoryImported, "1");
    }
    persistAutoMemory();
  }

  function rememberUserMessage(content, chatId) {
    const candidates = extractMemoryCandidates(content, chatId);
    if (!candidates.length) return;
    state.autoMemory = mergeMemoryFacts(state.autoMemory, candidates, 80);
    persistAutoMemory();
  }

  function removeMemoryFact(id) {
    const next = state.autoMemory.filter(item => item.id !== id);
    if (next.length === state.autoMemory.length) return;
    state.autoMemory = next;
    persistAutoMemory();
  }

  function clearAutoMemory() {
    if (!state.autoMemory.length) {
      toast("Автоматическая память уже пуста.");
      return;
    }
    if (!window.confirm("Очистить сохранённые факты Jarvis? История диалогов останется нетронутой.")) return;
    state.autoMemory = [];
    persistAutoMemory();
    toast("Автоматическая память очищена. Новые факты будут собираться из следующих диалогов.");
  }

  function renderAutoMemory() {
    const factsHost = $("memoryFacts");
    const facts = [...state.autoMemory].sort((a, b) =>
      (Number(b.updatedAt) || 0) - (Number(a.updatedAt) || 0)
    );
    if ($("memoryCount")) $("memoryCount").textContent =
      facts.length + (facts.length === 1 ? " факт" : facts.length > 1 && facts.length < 5 ? " факта" : " фактов");
    if ($("memoryChatCount")) $("memoryChatCount").textContent =
      state.chats.length + (state.chats.length === 1 ? " диалог" : state.chats.length > 1 && state.chats.length < 5 ? " диалога" : " диалогов");
    if ($("memoryStatus")) $("memoryStatus").textContent = facts.length
      ? "Активна · обновлена " + new Date(Math.max(...facts.map(item => Number(item.updatedAt) || 0))).toLocaleDateString("ru-RU")
      : "Активна · ждет важных деталей из диалогов";
    if (!factsHost) return;
    factsHost.replaceChildren();
    if (!facts.length) {
      const empty = document.createElement("div");
      empty.className = "memory-empty-state";
      const icon = document.createElement("span");
      icon.textContent = "✧";
      const title = document.createElement("b");
      title.textContent = "Память пока формируется";
      const note = document.createElement("small");
      note.textContent = "Jarvis будет автоматически выделять устойчивые предпочтения, решения и детали проектов из следующих разговоров.";
      empty.append(icon, title, note);
      factsHost.append(empty);
      return;
    }
    facts.forEach(fact => {
      const row = document.createElement("article");
      row.className = "memory-fact-row";
      const content = document.createElement("div");
      content.className = "memory-fact-copy";
      const top = document.createElement("div");
      top.className = "memory-fact-meta";
      const category = document.createElement("span");
      category.className = "memory-category " + (fact.category || "project");
      category.textContent = fact.category === "preference" ? "Предпочтение" :
        fact.category === "workflow" ? "Решение / процесс" : "Проект";
      const date = document.createElement("small");
      date.textContent = new Date(Number(fact.updatedAt) || Date.now()).toLocaleDateString("ru-RU") +
        ((Number(fact.occurrences) || 1) > 1 ? " · повторялось " + fact.occurrences + " раз" : "");
      top.append(category, date);
      const paragraph = document.createElement("p");
      paragraph.textContent = fact.text;
      content.append(top, paragraph);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "memory-fact-remove";
      remove.textContent = "×";
      remove.title = "Удалить этот факт из памяти";
      remove.setAttribute("aria-label", "Удалить факт из памяти");
      remove.addEventListener("click", () => removeMemoryFact(fact.id));
      row.append(content, remove);
      factsHost.append(row);
    });
  }

  function renderHistorySearchResults(query) {
    const host = $("historySearchResults");
    if (!host) return;
    host.replaceChildren();
    const search = String(query || "").trim();
    if (!search) {
      const empty = document.createElement("div");
      empty.className = "memory-empty-state compact";
      const title = document.createElement("b");
      title.textContent = "История готова к поиску";
      const note = document.createElement("small");
      note.textContent = "Найденные диалоги можно открыть одним нажатием.";
      empty.append(title, note);
      host.append(empty);
      if ($("memoryRecallCount")) $("memoryRecallCount").textContent = "Автопоиск";
      return;
    }
    const matches = findRelatedChats(search, state.chats, "", 8);
    if ($("memoryRecallCount")) $("memoryRecallCount").textContent =
      matches.length + (matches.length === 1 ? " совпадение" : " совпадений");
    if (!matches.length) {
      const empty = document.createElement("div");
      empty.className = "memory-empty-state compact";
      const title = document.createElement("b");
      title.textContent = "Совпадений пока нет";
      const note = document.createElement("small");
      note.textContent = "Попробуй другое слово, название проекта или более короткую фразу.";
      empty.append(title, note);
      host.append(empty);
      return;
    }
    matches.forEach(match => {
      const row = document.createElement("article");
      row.className = "memory-history-row";
      const copy = document.createElement("div");
      copy.className = "memory-history-copy";
      const title = document.createElement("b");
      title.textContent = match.chat.title || "Без названия";
      const meta = document.createElement("small");
      meta.textContent = new Date(Number(match.chat.updatedAt) || Date.now()).toLocaleString("ru-RU") +
        " · релевантность " + match.score;
      const excerpt = document.createElement("p");
      const excerptText = match.excerpt.map(item =>
        (item.role === "user" ? "Ты: " : "Jarvis: ") + item.content
      ).join("  ·  ");
      excerpt.textContent = excerptText.slice(0, 320);
      copy.append(title, meta, excerpt);
      const open = document.createElement("button");
      open.type = "button";
      open.className = "memory-open-chat";
      open.textContent = "Открыть";
      open.addEventListener("click", () => selectChat(match.chat.id));
      row.append(copy, open);
      host.append(row);
    });
  }

  function buildAutoMemoryContext(query, activeChatId) {
    const automatic = buildMemoryContext(query, state.autoMemory, state.chats, activeChatId);
    const legacy = storage.get(KEYS.memory, "").trim();
    const legacyContext = legacy
      ? "[Старая заметка пользователя, перенесённая из прежней версии]\n" + legacy.slice(0, 2000)
      : "";
    return [automatic, legacyContext].filter(Boolean).join("\n\n").slice(0, 8500);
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

  function formatLabNumber(value) {
    const number = Number(value);
    if (!Number.isFinite(number) || number <= 0) return "—";
    return new Intl.NumberFormat("ru-RU", { notation: "compact", maximumFractionDigits: 2 }).format(number);
  }

  function renderLabStatus(data) {
    const configured = Boolean(data?.configured);
    const architecture = data?.architecture || {};
    const dot = $("labStatusDot");
    dot?.classList.toggle("ready", configured);
    dot?.classList.toggle("error", Boolean(data && !configured));
    if ($("labStatusTitle")) $("labStatusTitle").textContent = configured
      ? "Собственное ядро Jarvis отвечает"
      : (data?.site === "online" ? "Сайт доступен, checkpoint не подключён" : "Сервер ядра недоступен");
    if ($("labStatusDescription")) $("labStatusDescription").textContent = configured
      ? [data.model || "Собственный checkpoint", data.device || "устройство не указано", data.dtype || "точность не указана"].join(" · ")
      : "Веб-сайт и лаборатория загружены, но ответы модели нельзя проверить без обученных jarvis-best.pt и tokenizer.model.";
    if ($("labStatusTag")) $("labStatusTag").textContent = configured ? "ЯДРО АКТИВНО" : "НЕТ ВЕСОВ";
    if ($("labTotalParams")) $("labTotalParams").textContent = formatLabNumber(architecture.parameters_total || data?.parameters);
    if ($("labActiveParams")) $("labActiveParams").textContent = formatLabNumber(architecture.parameters_active_estimate);
    if ($("labExperts")) $("labExperts").textContent = architecture.experts > 1 ? String(architecture.experts) : (configured ? "1" : "—");
    if ($("labExpertDetail")) $("labExpertDetail").textContent = architecture.experts > 1
      ? "Активно top-" + architecture.experts_per_token + " на токен"
      : (configured ? "Плотный Transformer" : "MoE не подтверждён сервером");
    if ($("labContext")) $("labContext").textContent = architecture.context_length ? Number(architecture.context_length).toLocaleString("ru-RU") : "—";
    if ($("labRuntime")) $("labRuntime").textContent = configured
      ? [data.device || "устройство", data.dtype || "точность"].join(" · ")
      : "Устройство и точность не получены";
    const architectureFields = [
      ["labLayers", architecture.layers],
      ["labWidth", architecture.width],
      ["labHeads", architecture.attention_heads && architecture.kv_heads ? architecture.attention_heads + " / " + architecture.kv_heads : null],
      ["labSparseLayers", architecture.sparse_layers],
      ["labVocabulary", architecture.vocab_size],
      ["labDtype", data?.dtype]
    ];
    architectureFields.forEach(([id, value]) => {
      if ($(id)) $(id).textContent = value === undefined || value === null || value === "" ? "—" : String(value);
    });
    if ($("labArchitectureState")) {
      $("labArchitectureState").textContent = configured ? "Получено с сервера" : "Нет checkpoint";
      $("labArchitectureState").classList.toggle("pending", !configured);
      $("labArchitectureState").classList.toggle("ready", configured);
    }
    const available = Boolean(configured && getAccessKey());
    if ($("labTestAvailability")) {
      $("labTestAvailability").textContent = !configured ? "Нет checkpoint" : (available ? "Модель доступна для тестов" : "Нужен код доступа");
      $("labTestAvailability").classList.toggle("pending", !available);
      $("labTestAvailability").classList.toggle("ready", available);
    }
    if ($("labKeyNotice")) {
      $("labKeyNotice").hidden = available;
      if (!configured) {
        $("labKeyNoticeText").textContent = "Сервер пока не загрузил обученную модель. Проверка ответов станет доступна после подключения checkpoint.";
      } else {
        $("labKeyNoticeText").textContent = "Для отправки тестового запроса нужен личный код доступа с сервера. Он хранится только в сессии браузера.";
      }
    }
    ["labRunBenchmark", "labSendPrompt"].forEach(id => {
      if ($(id)) $(id).disabled = !configured || !getAccessKey() || state.labBusy;
    });
  }

  async function refreshLabStatus(showToast = false) {
    try {
      const data = await checkHealth();
      if (!data) throw new Error("Сайт не ответил на проверку.");
      renderLabStatus(data);
      if (showToast) toast(data.configured
        ? "Ядро Jarvis отвечает. Можно запускать тесты."
        : "Сайт доступен, но обученные веса модели пока не подключены.");
      return data;
    } catch (error) {
      renderLabStatus({ site: "offline", configured: false });
      if (showToast) toast(error.message || "Не удалось проверить ядро.");
      return null;
    }
  }

  function saveLabHistory() {
    state.labHistory = state.labHistory.slice(0, 20);
    const saved = storage.set(KEYS.labHistory, JSON.stringify(state.labHistory));
    renderLabHistory();
    return saved;
  }

  function loadLabHistory() {
    try {
      const saved = JSON.parse(storage.get(KEYS.labHistory, "[]"));
      state.labHistory = Array.isArray(saved) ? saved.filter(item =>
        item && typeof item.id === "string" &&
        typeof item.label === "string" &&
        typeof item.timestamp === "number" &&
        typeof item.durationMs === "number"
      ).slice(0, 20) : [];
    } catch {
      state.labHistory = [];
    }
    renderLabHistory();
  }

  function renderLabHistory() {
    const host = $("labHistory");
    if (!host) return;
    host.replaceChildren();
    if (!state.labHistory.length) {
      const empty = document.createElement("p");
      empty.className = "inline-status";
      empty.textContent = "История пока пуста.";
      host.append(empty);
      return;
    }
    state.labHistory.forEach(item => {
      const row = document.createElement("article");
      row.className = "lab-history-row";
      const title = document.createElement("b");
      title.textContent = item.label;
      const meta = document.createElement("small");
      meta.textContent = new Date(item.timestamp).toLocaleString("ru-RU") +
        " · " + Math.round(item.durationMs).toLocaleString("ru-RU") + " мс · " +
        (item.passed ? "пройдено" : "есть ошибки");
      const badge = document.createElement("span");
      badge.className = "lab-result-badge " + (item.passed ? "pass" : "fail");
      badge.textContent = item.passed ? "PASS" : "FAIL";
      row.append(title, meta, badge);
      host.append(row);
    });
  }

  function addLabHistory(label, durationMs, passed) {
    state.labHistory.unshift({
      id: newId(),
      label: String(label).slice(0, 80),
      timestamp: Date.now(),
      durationMs: Math.max(0, Number(durationMs) || 0),
      passed: Boolean(passed)
    });
    saveLabHistory();
  }

  function renderLabAnswer(text, meta) {
    const answer = $("labAnswer");
    if (answer) answer.textContent = String(text || "");
    if ($("labAnswerMeta")) $("labAnswerMeta").textContent = String(meta || "");
  }

  function renderBenchmarkResults(results) {
    const host = $("labBenchmarkResults");
    if (!host) return;
    host.replaceChildren();
    results.forEach(result => {
      const row = document.createElement("article");
      row.className = "lab-benchmark-row";
      const status = document.createElement("span");
      status.className = "lab-result-badge " + (result.passed ? "pass" : "fail");
      status.textContent = result.passed ? "PASS" : "FAIL";
      const content = document.createElement("div");
      const title = document.createElement("b");
      title.textContent = result.name;
      const detail = document.createElement("small");
      detail.textContent = result.detail + " · " + Math.round(result.durationMs).toLocaleString("ru-RU") + " мс";
      content.append(title, detail);
      row.append(status, content);
      host.append(row);
    });
  }

  async function runLabRequest(messages, maxTokens = 160, temperature = 0.2) {
    if (!getAccessKey()) throw new Error("Сначала введи личный код доступа в настройках Jarvis.");
    const started = performance.now();
    const timeout = AbortSignal.timeout(120_000);
    const data = await api("/api/chat", {
      messages,
      max_tokens: Math.min(512, Math.max(16, Number(maxTokens) || 160)),
      temperature
    }, { signal: timeout });
    const answer = String(data.choices?.[0]?.message?.content || data.reply || "").trim();
    if (!answer) throw new Error("Модель вернула пустой ответ.");
    if (data.engine !== "jarvis-transformer" || data.model !== "jarvis-own-checkpoint") {
      throw new Error("Сервер не подтвердил идентификатор собственного ядра Jarvis.");
    }
    return {
      answer,
      durationMs: performance.now() - started,
      architecture: data.architecture || null
    };
  }

  async function sendLabPrompt(event) {
    event?.preventDefault();
    if (state.labBusy) return;
    const prompt = ($("labPrompt")?.value || "").trim();
    if (!prompt) {
      toast("Сначала напиши тестовый запрос.");
      $("labPrompt")?.focus();
      return;
    }
    const health = state.health || await refreshLabStatus();
    if (!health?.configured) {
      renderLabAnswer("Тест невозможен: обученный checkpoint собственного ядра не подключён.", "Модель не загружена");
      return;
    }
    const budget = Number($("labTokenBudget")?.value || 192);
    state.labBusy = true;
    renderLabStatus(health);
    const sendButton = $("labSendPrompt");
    if (sendButton) sendButton.disabled = true;
    renderLabAnswer("Запрос передан Jarvis.pro v65. Ожидаю фактический ответ…", "Выполняется запрос");
    try {
      const result = await runLabRequest([
        { role: "system", content: "Ты Jarvis.pro v65, собственная модель проекта Jarvis. Отвечай точно и на русском языке, если пользователь не просит другой язык. Не выдумывай источники, тесты или выполненные действия." },
        { role: "user", content: prompt }
      ], budget, 0.25);
      renderLabAnswer(result.answer, "Ответ получен за " + Math.round(result.durationMs).toLocaleString("ru-RU") + " мс");
      addLabHistory("Свой запрос: " + prompt.slice(0, 54), result.durationMs, true);
    } catch (error) {
      renderLabAnswer("Ошибка тестового запроса: " + (error.message || "неизвестная ошибка"), "Запрос не выполнен");
      addLabHistory("Ошибка пользовательского теста", 0, false);
    } finally {
      state.labBusy = false;
      if ($("labSendPrompt")) $("labSendPrompt").disabled = !state.health?.configured || !getAccessKey();
      if ($("labRunBenchmark")) $("labRunBenchmark").disabled = !state.health?.configured || !getAccessKey();
    }
  }

  async function runLabBenchmark() {
    if (state.labBusy) return;
    const health = state.health || await refreshLabStatus();
    if (!health?.configured) {
      renderLabAnswer("Базовый тест не запущен: на сервере нет обученного checkpoint. Проверка сайта и интерфейса доступна, оценка ответов — нет.", "Нет обученных весов");
      return;
    }
    if (!getAccessKey()) {
      toast("Сначала введи личный код доступа в настройках Jarvis.");
      showView("settings");
      return;
    }
    const testCases = [
      { name:"Следование инструкции", prompt:"Ответь ровно одной строкой, без кавычек и пояснений: JARVIS_PRO_V65_OK", maxTokens:24, temperature:0.05, validate:answer=>answer.includes("JARVIS_PRO_V65_OK"), success:"Маркер инструкции найден", failure:"Нужный маркер не найден" },
      { name:"Арифметика", prompt:"Вычисли 17 × 23. Ответь только числом.", maxTokens:24, temperature:0.05, validate:answer=>/\b391\b/.test(answer.replace(/\s/g,"")), success:"Получено 391", failure:"Ожидался результат 391" },
      { name:"Русский язык", prompt:"Одним предложением на русском языке объясни, зачем программному проекту автоматические тесты.", maxTokens:64, temperature:0.2, validate:answer=>/[А-Яа-яЁё]/.test(answer)&&answer.length>=20, success:"Получен содержательный ответ на русском", failure:"Нет достаточного русского текста" },
      { name:"Генерация кода", prompt:"Напиши только Python-функцию add(a, b), которая возвращает сумму a и b. Код должен содержать определение функции и выражение return a + b.", maxTokens:96, temperature:0.1, validate:answer=>/def\s+add\s*\(/.test(answer)&&/return\s+a\s*\+\s*b/.test(answer), success:"Обнаружена функция add с ожидаемым return", failure:"Ожидаемая структура функции не найдена" },
      { name:"Генерация идей", prompt:"Предложи три разные концепции небольшого полезного приложения. Для каждой укажи проблему, механизм решения и первый эксперимент, которым можно проверить полезность. Не утверждай, что идеи уникальны во всём мире.", maxTokens:160, temperature:0.65, validate:answer=>(answer.match(/(?:^|\n)\s*(?:[1-3][.)]|[-*])\s/g)||[]).length>=3 && /проблем/i.test(answer) && /(механизм|решени)/i.test(answer) && /(эксперимент|провер)/i.test(answer), success:"Есть три предложения с проблемой и способом проверки", failure:"Не хватило трёх структурированных предложений" }
    ];
    state.labBusy = true;
    if ($("labRunBenchmark")) $("labRunBenchmark").disabled = true;
    if ($("labSendPrompt")) $("labSendPrompt").disabled = true;
    if ($("labBenchmarkScore")) $("labBenchmarkScore").textContent = "0 / " + testCases.length;
    const results = [];
    renderBenchmarkResults(results);
    const benchmarkStarted = performance.now();
    renderLabAnswer("Выполняю четыре короткие проверки по очереди. Результаты будут показаны по мере завершения.", "Тестирование модели");
    try {
      for (let index=0; index<testCases.length; index+=1) {
        const testCase=testCases[index];
        renderLabAnswer("Тест "+(index+1)+"/"+testCases.length+": "+testCase.name, "Тестирование");
        try {
          const result=await runLabRequest([
            { role:"system", content:"Ты тестируемая языковая модель Jarvis.pro v65. Выполняй пользовательскую инструкцию буквально. Не добавляй лишние пояснения, если просят ответить только результатом." },
            { role:"user", content:testCase.prompt }
          ], testCase.maxTokens, testCase.temperature);
          const passed=Boolean(testCase.validate(result.answer));
          results.push({name:testCase.name,passed,durationMs:result.durationMs,detail:passed?testCase.success:testCase.failure});
        } catch(error) {
          results.push({name:testCase.name,passed:false,durationMs:0,detail:error.message||"Ошибка сервера"});
        }
        renderBenchmarkResults(results);
        if ($("labBenchmarkScore")) $("labBenchmarkScore").textContent=results.filter(item=>item.passed).length+" / "+testCases.length;
      }
      const passedCount=results.filter(item=>item.passed).length;
      const elapsed=performance.now()-benchmarkStarted;
      renderLabAnswer("Базовая проверка завершена. Успешно: "+passedCount+" из "+testCases.length+".\n"+
        results.map(item=>(item.passed?"PASS":"FAIL")+" · "+item.name+" · "+item.detail).join("\n"),
        "Общее время: "+Math.round(elapsed).toLocaleString("ru-RU")+" мс");
      addLabHistory("Базовый тест: "+passedCount+"/"+testCases.length,elapsed,passedCount===testCases.length);
    } finally {
      state.labBusy=false;
      if ($("labSendPrompt")) $("labSendPrompt").disabled=!state.health?.configured||!getAccessKey();
      if ($("labRunBenchmark")) $("labRunBenchmark").disabled=!state.health?.configured||!getAccessKey();
    }
  }

  function renderAvailableVoices() {
    const select = $("voiceChoice");
    if (!select || !("speechSynthesis" in window)) {
      if ($("voiceAvailability")) $("voiceAvailability").textContent = "Озвучивание не поддерживается этим браузером.";
      return;
    }
    const voices = speechSynthesis.getVoices().filter(voice =>
      /^(ru|en|fr|tr)(-|$)/i.test(String(voice.lang || ""))
    );
    select.replaceChildren();
    const automatic = document.createElement("option");
    automatic.value = "";
    automatic.textContent = "Автоматический голос выбранного языка";
    select.append(automatic);
    voices.forEach(voice => {
      const option = document.createElement("option");
      option.value = voice.voiceURI;
      const language = String(voice.lang || "").slice(0, 2).toLowerCase();
      option.textContent = (SUPPORTED_LANGUAGES[language]?.label || voice.lang) + " · " + voice.name;
      select.append(option);
    });
    select.value = state.preferences.voiceURI || "";
    if ($("voiceAvailability")) {
      $("voiceAvailability").textContent = voices.length
        ? voices.length + " голосов RU / EN / FR / TR доступны на этом устройстве."
        : "Подходящие голоса не найдены. Установи языковые голоса в Windows или браузере.";
    }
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
      renderLabStatus(data);
      const modelReady = Boolean(data.configured);
      const siteReady = response.ok && data.site === "online";
      if ($("networkMenuStatus")) {
        $("networkMenuStatus").textContent = !siteReady
          ? "Сайт пока не подтвердил доступность."
          : modelReady
            ? "Сайт доступен · собственное ядро подтверждено сервером."
            : "Сайт доступен · обученный checkpoint собственного ядра не подключён.";
      }
      if ($("networkMenuCoreState")) {
        $("networkMenuCoreState").textContent = modelReady ? "Ядро: отвечает" : "Ядро: веса не подключены";
      }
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
      updateNetworkStatus(navigator.onLine && siteReady, modelReady);
      return data;
    } catch (error) {
      updateNetworkStatus(false, false);
      if ($("networkMenuStatus")) $("networkMenuStatus").textContent = "Сервер Jarvis не ответил на проверку.";
      if ($("networkMenuCoreState")) $("networkMenuCoreState").textContent = "Ядро: состояние неизвестно";
      if (label) label.textContent = "Нет соединения с сервером";
      if (sub) sub.textContent = "Проверь интернет-подключение";
      if ($("modelState")) $("modelState").textContent = "Сервер недоступен";
      return null;
    }
  }

  function updateNetworkStatus(online, modelReady = Boolean(state.health?.configured)) {
    const indicator = $("networkIndicator");
    const label = $("networkLabel");
    if (!indicator) return;
    indicator.classList.toggle("offline", !online);
    indicator.classList.toggle("online", Boolean(online));
    indicator.classList.toggle("core-ready", Boolean(online && modelReady));
    indicator.classList.toggle("core-missing", Boolean(online && !modelReady));
    if (label) label.textContent = online ? "Сеть активна" : "Нет сети";
    indicator.setAttribute(
      "aria-label",
      !online ? "Нет соединения с сервером" :
        modelReady ? "Сайт и собственное ядро Jarvis доступны" :
          "Сайт доступен, но обученные веса собственного ядра не подключены"
    );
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
    if ($("responseLanguage")) $("responseLanguage").value = state.preferences.responseLanguage || "auto";
    if ($("prefCompactUI")) $("prefCompactUI").checked = Boolean(state.preferences.compactUI);
    if ($("prefReducedMotion")) $("prefReducedMotion").checked = Boolean(state.preferences.reducedMotion);
    if ($("prefSpeakReplies")) $("prefSpeakReplies").checked = Boolean(state.preferences.speakReplies);
    if ($("voiceRate")) $("voiceRate").value = String(state.preferences.voiceRate || 0.95);
    if ($("voiceRateValue")) $("voiceRateValue").textContent = (Number(state.preferences.voiceRate || 0.95)).toFixed(2).replace(".", ",") + "×";
    renderAvailableVoices();
  }

  function savePreferences() {
    const saved = storage.set(KEYS.preferences, JSON.stringify(state.preferences));
    applyPreferences();
    if ($("preferencesStatus")) {
      $("preferencesStatus").textContent = saved ? "Настройки сохранены на этом устройстве." : "Не удалось сохранить настройки.";
    }
    return saved;
  }

  function loadSettings() {
    if ($("accessKey")) $("accessKey").value = getAccessKey();
    try {
      const saved = JSON.parse(storage.get(KEYS.preferences, "{}"));
      if (saved && typeof saved === "object" && !Array.isArray(saved)) {
        state.preferences = {
          speakReplies: Boolean(saved.speakReplies),
          reducedMotion: Boolean(saved.reducedMotion),
          compactUI: Boolean(saved.compactUI),
          theme: ["cyan", "violet", "mint"].includes(saved.theme) ? saved.theme : "cyan",
          responseLanguage: ["auto", "ru", "en", "fr", "tr"].includes(saved.responseLanguage) ? saved.responseLanguage : "auto",
          voiceURI: typeof saved.voiceURI === "string" ? saved.voiceURI.slice(0, 240) : "",
          voiceRate: Number.isFinite(Number(saved.voiceRate)) ? Math.min(1.15, Math.max(0.8, Number(saved.voiceRate))) : 0.95
        };
      }
    } catch {
      state.preferences = { speakReplies: false, reducedMotion: false, compactUI: false, theme: "cyan", responseLanguage: "auto", voiceURI: "", voiceRate: 0.95 };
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

  function contentTokensForSearch(query) {
    return String(query || "").toLocaleLowerCase("ru-RU")
      .replace(/ё/g, "е")
      .match(/[\p{L}\p{N}]{3,}/gu) || [];
  }

  function localKnowledgeContext(query) {
    const matches = rankKnowledgeChunks(query, state.knowledge, 5);
    return matches.map(item =>
      "[Релевантный фрагмент локального документа: " + item.name +
      " · оценка " + item.score + "]\n" + item.excerpt
    ).join("\n\n").slice(0, 9_000);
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

  function chooseResponseProfile(prompt, hasAttachments = false) {
    const text = String(prompt || "");
    const coding = /(код|программ|скрипт|функци|класс|рефактор|ошибк|debug|python|javascript|typescript|c#|java|kotlin|sql|api|архитектур|проект|реализуй|создай приложение)/i.test(text);
    const ideation = /(иде[яи]|придумай|изобрет|концепц|стартап|мозговой штурм|варианты|инновац|вдохнов)/i.test(text);
    const research = /(исслед|сравни|подробно|объясни|разбер|источник|научн|план|анализ|документ|статья|публикац)/i.test(text);
    if (coding) {
      return {
        mode: "coding",
        maxTokens: 512,
        temperature: 0.2,
        label: "программирование",
        instruction: "РЕЖИМ ПРОГРАММИРОВАНИЯ. Сначала определи требования и ограничения. Предлагай конкретную реализацию, а не псевдокод, когда данных достаточно. Учитывай крайние случаи, валидацию входов, типы, обработку ошибок, безопасность и производительность. Для нетривиального кода добавляй тесты и краткий способ запуска. Не выдумывай имена API или результаты запуска. Если проектные файлы или среда не переданы, не утверждай, что код собран или протестирован."
      };
    }
    if (ideation) {
      return {
        mode: "ideation",
        maxTokens: 384,
        temperature: 0.7,
        label: "генерация идей",
        instruction: "РЕЖИМ ГЕНЕРАЦИИ ИДЕЙ. Ищи полезные комбинации известных подходов, формулируй несколько различающихся концепций. Для каждой укажи проблему, механизм решения, что в ней действительно новое относительно известных подходов, необходимые компоненты, риски и первый эксперимент для проверки. Не обещай мировую новизну без обзора существующих решений и патентов."
      };
    }
    if (research || hasAttachments) {
      return {
        mode: "research",
        maxTokens: 384,
        temperature: 0.35,
        label: "исследование и анализ",
        instruction: "РЕЖИМ ИССЛЕДОВАНИЯ. Разделяй подтверждённые факты, интерпретации и предположения. Используй только реально переданные источники и материалы; указывай автора, заголовок, URL, DOI и даты, когда эти сведения доступны. Различай дату публикации и дату события. Не выдумывай цитаты, ссылки или лицензии. Если источников недостаточно, скажи об этом и укажи, что нужно проверить."
      };
    }
    return {
      mode: "conversation",
      maxTokens: 160,
      temperature: 0.65,
      label: "короткий разговор",
      instruction: "РЕЖИМ РАЗГОВОРА. Отвечай естественно, дружелюбно и по существу. Не перегружай ответ подробностями без необходимости. Если вопрос требует исследования или кода, переключайся на соответствующий подход."
    };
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
      const chat = currentChat();
      const memoryContext = buildAutoMemoryContext(text, chat?.id);
      const promptContent = [
        memoryContext,
        knowledgeContext,
        fileContext,
        searchContext,
        text
      ].filter(Boolean).join("\n\n");

      const history = (chat?.messages || []).slice(-20).filter(message =>
        ["user", "assistant"].includes(message.role)
      );
      const responseProfile = chooseResponseProfile(text, state.pendingFiles.length > 0);
      const messages = [
        {
          role: "system",
          content: [
            "Ты Jarvis.pro v65. Будь точным, отличай факты от предположений, учитывай переданную историю, память и материалы. Не утверждай, что выполнил действие, если соответствующий инструмент не подтвердил результат. Если свежесть важна, указывай дату источника и дату события. Не выдумывай источники, файлы и результаты инструментов.",
            responseLanguageInstruction(),
            responseProfile.instruction
          ].join("\n\n")
        },
        ...history.slice(0, -1),
        { role: "user", content: promptContent }
      ];
      setTask("Ожидание ответа ИИ", "Режим: " + responseProfile.label + " · лимит " + responseProfile.maxTokens + " токенов");
      const data = await api("/api/chat", {
        messages,
        max_tokens: responseProfile.maxTokens,
        temperature: responseProfile.temperature
      });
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
    const saved = storage.set(KEYS.knowledge, JSON.stringify(state.knowledge));
    if (!saved) {
      if ($("knowledgeStatus")) $("knowledgeStatus").textContent =
        "Не удалось записать базу в хранилище браузера. Удали крупные документы или экспортируй их отдельно.";
      return false;
    }
    renderKnowledge();
    return true;
  }

  function renderKnowledge() {
    const host = $("knowledgeDocuments");
    if (!host) return;
    host.replaceChildren();
    if ($("knowledgeCount")) $("knowledgeCount").textContent = String(state.knowledge.length);
    const storedChars = state.knowledge.reduce((sum, doc) => sum + String(doc.text || "").length, 0);
    const usedMb = (storedChars * 2 / (1024 * 1024)).toFixed(2).replace(".", ",");
    if ($("knowledgeStatus")) $("knowledgeStatus").textContent =
      state.knowledge.length
        ? "Локально сохранено · около " + usedMb + " МБ текста · до 1,1 млн символов в базе."
        : "Пока нет документов. Добавь текстовые файлы.";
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
      const clipped = text.slice(0, 200000);
      const currentChars = state.knowledge.reduce((sum, doc) => sum + String(doc.text || "").length, 0);
      if (currentChars + clipped.length > MAX_KNOWLEDGE_TOTAL_CHARS) {
        toast(file.name + ": достигнут лимит базы 1,1 млн символов. Удали ненужный документ и повтори импорт.");
        continue;
      }
      state.knowledge.unshift({
        id: newId(),
        name: file.name,
        text: clipped,
        addedAt: Date.now()
      });
    }
    state.knowledge = state.knowledge.slice(0, 100);
    persistKnowledge();
  }

  function searchKnowledge(query) {
    const host = $("knowledgeResults");
    if (!host) return;
    host.replaceChildren();
    if (contentTokensForSearch(query).length === 0) return;
    const matches = rankKnowledgeChunks(query, state.knowledge, 12);
    matches.forEach(match => {
      const row = document.createElement("article");
      row.className = "knowledge-result";
      const title = document.createElement("b");
      title.textContent = match.name + " · релевантность: " + match.score;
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
    const saved = storage.set(KEYS.commands, JSON.stringify(state.commands));
    renderCommands();
    return saved;
  }

  function renderCommands() {
    const host = $("customCommands");
    renderOrbitCommands();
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
      recognition.lang = speechLocaleForText("");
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
      recognition.lang = speechLocaleForText("");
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


  const SUPPORTED_LANGUAGES = Object.freeze({
    ru: { label: "Русский", locale: "ru-RU" },
    en: { label: "English", locale: "en-US" },
    fr: { label: "Français", locale: "fr-FR" },
    tr: { label: "Türkçe", locale: "tr-TR" }
  });

  function preferredResponseLanguage() {
    const value = String(state.preferences.responseLanguage || "auto").toLowerCase();
    return Object.hasOwn(SUPPORTED_LANGUAGES, value) ? value : "auto";
  }

  function detectTextLanguage(text) {
    const value = String(text || "");
    if (/[А-Яа-яЁё]/u.test(value)) return "ru";
    if (/[çğıöşü]/iu.test(value) || /\b(merhaba|evet|hayır|için|değil|lütfen|teşekkürler)\b/iu.test(value)) return "tr";
    if (/[àâçéèêëîïôùûüÿœæ]/iu.test(value) || /\b(bonjour|merci|avec|pour|est-ce|vous|nous)\b/iu.test(value)) return "fr";
    return "en";
  }

  function speechLocaleForText(text = "") {
    const preferred = preferredResponseLanguage();
    if (preferred !== "auto") return SUPPORTED_LANGUAGES[preferred].locale;
    const browserLanguage = String(navigator.language || "").toLowerCase().slice(0, 2);
    if (Object.hasOwn(SUPPORTED_LANGUAGES, browserLanguage)) return SUPPORTED_LANGUAGES[browserLanguage].locale;
    return SUPPORTED_LANGUAGES[detectTextLanguage(text)].locale;
  }

  function responseLanguageInstruction() {
    const language = preferredResponseLanguage();
    if (language === "auto") {
      return "ЯЗЫК ОТВЕТА: автоматически определяй язык последнего сообщения пользователя и отвечай на нём. Поддерживай русский, английский, французский и турецкий. Не смешивай языки без просьбы пользователя.";
    }
    const selected = SUPPORTED_LANGUAGES[language];
    return "ЯЗЫК ОТВЕТА: отвечай на " + selected.label + " (" + selected.locale + "). Сохраняй естественную грамматику, орфографию и идиоматичные формулировки. Не переключайся на другой язык, если пользователь явно не попросил перевод или другой язык.";
  }

  async function speakText(text) {
    if (!("speechSynthesis" in window) || !text) return;
    return new Promise(resolve => {
      try {
        speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(String(text).slice(0, 12000));
        const availableVoices = speechSynthesis.getVoices();
        const selectedVoice = availableVoices.find(voice => voice.voiceURI === state.preferences.voiceURI);
        const desiredLocale = speechLocaleForText(text);
        const desiredPrefix = desiredLocale.slice(0, 2).toLowerCase();
        const preferredVoice = availableVoices.find(voice => String(voice.lang || "").toLowerCase().startsWith(desiredPrefix));
        utterance.voice = selectedVoice || preferredVoice || null;
        utterance.lang = selectedVoice?.lang || desiredLocale;
        utterance.rate = Math.min(1.15, Math.max(0.8, Number(state.preferences.voiceRate) || 0.95));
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
      schema: "jarvis-backup-v1",
      app: "Jarvis.pro v65",
      exportedAt: new Date().toISOString(),
      chats: JSON.parse(serializeChats()),
      activeChatId: state.activeChatId,
      autoMemory: state.autoMemory,
      legacyMemory: storage.get(KEYS.memory),
      knowledge: state.knowledge,
      commands: state.commands,
      preferences: state.preferences,
      labHistory: state.labHistory
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "jarvis-backup-" + new Date().toISOString().slice(0, 10) + ".json";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
    toast("Резервная копия создана. Личный код доступа в файл не попал.");
  }

  function mergeImportedChats(imported) {
    const byId = new Map(state.chats.map(chat => [chat.id, { ...chat, messages: [...chat.messages] }]));
    for (const raw of imported.slice(0, 100)) {
      if (!raw || typeof raw.id !== "string" || !raw.id || !Array.isArray(raw.messages)) continue;
      const incomingMessages = raw.messages
        .filter(message => message && ["user", "assistant"].includes(message.role) && typeof message.content === "string")
        .slice(-MAX_MESSAGES)
        .map(message => ({
          role: message.role,
          content: String(message.content).slice(0, MAX_MESSAGE_CHARS),
          createdAt: Number(message.createdAt) || Date.now()
        }));
      const existing = byId.get(raw.id);
      if (!existing) {
        byId.set(raw.id, {
          id: raw.id.slice(0, 120),
          title: String(raw.title || "Импортированный диалог").slice(0, 120),
          updatedAt: Number(raw.updatedAt) || Date.now(),
          messages: incomingMessages
        });
        continue;
      }
      const merged = [...existing.messages, ...incomingMessages];
      const unique = new Map();
      for (const message of merged) {
        const key = message.role + "|" + message.createdAt + "|" + message.content;
        unique.set(key, message);
      }
      existing.messages = [...unique.values()]
        .sort((a, b) => a.createdAt - b.createdAt)
        .slice(-MAX_MESSAGES);
      existing.updatedAt = Math.max(Number(existing.updatedAt) || 0, Number(raw.updatedAt) || 0);
      if (existing.title === "Новый диалог" && raw.title) existing.title = String(raw.title).slice(0, 120);
    }
    return [...byId.values()]
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .slice(0, MAX_CHATS);
  }

  function canPersistWorkspaceBackup() {
    try {
      const replacements = new Map([
        [KEYS.chats, serializeChats()],
        [KEYS.activeChat, state.activeChatId || ""],
        [KEYS.autoMemory, JSON.stringify(state.autoMemory)],
        [KEYS.knowledge, JSON.stringify(state.knowledge)],
        [KEYS.commands, JSON.stringify(state.commands)],
        [KEYS.preferences, JSON.stringify(state.preferences)],
        [KEYS.labHistory, JSON.stringify(state.labHistory)]
      ]);
      let characters = 0;
      for (let index = 0; index < localStorage.length; index += 1) {
        const key = localStorage.key(index);
        if (!key || replacements.has(key)) continue;
        characters += key.length + (localStorage.getItem(key) || "").length;
      }
      for (const [key, value] of replacements) characters += key.length + value.length;
      return characters * 2 <= 4_300_000;
    } catch {
      return false;
    }
  }

  async function importBackup(file) {
    if (!file) return;
    if (file.size > 25 * 1024 * 1024) {
      toast("Резервная копия больше 25 МБ. Выбери файл поменьше.");
      return;
    }
    let payload;
    try {
      payload = JSON.parse(await file.text());
    } catch {
      toast("Файл не является корректной резервной копией JSON.");
      return;
    }
    if (!payload || !Array.isArray(payload.chats)) {
      toast("В резервной копии не найден список диалогов.");
      return;
    }
    if (!window.confirm("Импортировать резервную копию? Данные будут объединены с текущими, а не удалены.")) return;

    const before = {
      chats: state.chats,
      autoMemory: state.autoMemory,
      knowledge: state.knowledge,
      commands: state.commands,
      preferences: state.preferences,
      labHistory: state.labHistory
    };
    state.knowledge = [...state.knowledge];
    state.commands = [...state.commands];
    state.labHistory = [...state.labHistory];
    try {
      state.chats = mergeImportedChats(payload.chats);
      state.autoMemory = mergeMemoryFacts(
        state.autoMemory,
        Array.isArray(payload.autoMemory) ? payload.autoMemory : [],
        80
      );
      const legacy = typeof payload.legacyMemory === "string" ? payload.legacyMemory : 
        (typeof payload.memory === "string" ? payload.memory : "");
      if (legacy) {
        state.autoMemory = mergeMemoryFacts(
          state.autoMemory,
          extractMemoryCandidates(legacy, "imported-legacy-memory"),
          80
        );
      }

      let knowledgeChars = state.knowledge.reduce((sum, doc) => sum + String(doc.text || "").length, 0);
      const knownDocs = new Set(state.knowledge.map(doc => String(doc.id || "")).filter(Boolean));
      for (const doc of (Array.isArray(payload.knowledge) ? payload.knowledge : [])) {
        if (!doc || typeof doc.name !== "string" || typeof doc.text !== "string") continue;
        if (doc.id && knownDocs.has(String(doc.id))) continue;
        const text = doc.text.slice(0, 200_000);
        if (knowledgeChars + text.length > MAX_KNOWLEDGE_TOTAL_CHARS) continue;
        state.knowledge.push({
          id: String(doc.id || newId()).slice(0, 120),
          name: doc.name.slice(0, 240),
          text,
          addedAt: Number(doc.addedAt) || Date.now()
        });
        if (doc.id) knownDocs.add(String(doc.id));
        knowledgeChars += text.length;
      }
      state.knowledge = state.knowledge.slice(0, 100);

      const existingCommands = new Map(state.commands.map(command => [command.id, command]));
      for (const command of (Array.isArray(payload.commands) ? payload.commands : [])) {
        if (!command || typeof command.name !== "string" || typeof command.prompt !== "string") continue;
        const id = String(command.id || newId()).slice(0, 120);
        existingCommands.set(id, {
          id,
          name: command.name.slice(0, 80),
          prompt: command.prompt.slice(0, 2_000)
        });
      }
      state.commands = [...existingCommands.values()].slice(0, 40);

      if (payload.preferences && typeof payload.preferences === "object" && !Array.isArray(payload.preferences)) {
        const prefs = payload.preferences;
        state.preferences = {
          ...state.preferences,
          speakReplies: Boolean(prefs.speakReplies),
          reducedMotion: Boolean(prefs.reducedMotion),
          compactUI: Boolean(prefs.compactUI),
          theme: ["cyan", "violet", "mint"].includes(prefs.theme) ? prefs.theme : state.preferences.theme,
          voiceURI: typeof prefs.voiceURI === "string" ? prefs.voiceURI.slice(0, 240) : state.preferences.voiceURI,
          voiceRate: Number.isFinite(Number(prefs.voiceRate))
            ? Math.min(1.15, Math.max(0.8, Number(prefs.voiceRate)))
            : state.preferences.voiceRate
        };
      }
      if (Array.isArray(payload.labHistory)) {
        state.labHistory = [...payload.labHistory, ...state.labHistory]
          .filter(item => item && typeof item.label === "string" && typeof item.timestamp === "number")
          .sort((a, b) => b.timestamp - a.timestamp)
          .slice(0, 20);
      }

      state.activeChatId = state.chats.some(chat => chat.id === payload.activeChatId)
        ? payload.activeChatId
        : (state.chats[0]?.id || null);
      if (!state.activeChatId) createChat(false);
      if (!canPersistWorkspaceBackup()) {
        throw new Error("Для этой копии недостаточно свободного места в локальном хранилище. Удали крупные документы или освободи место и повтори импорт.");
      }
      const saved = [
        persistChats(),
        persistAutoMemory(),
        persistKnowledge(),
        persistCommands(),
        savePreferences(),
        saveLabHistory()
      ];
      if (saved.some(value => value === false)) {
        throw new Error("Браузер отклонил одну из операций сохранения. Повторный импорт не запускай, пока не проверишь свободное место.");
      }
      renderChatList();
      renderMessages();
      toast("Резервная копия объединена с текущими данными. Код доступа нужно настроить отдельно.");
    } catch (error) {
      state.chats = before.chats;
      state.autoMemory = before.autoMemory;
      state.knowledge = before.knowledge;
      state.commands = before.commands;
      state.preferences = before.preferences;
      state.labHistory = before.labHistory;
      const rollback = [
        persistChats(),
        persistAutoMemory(),
        persistKnowledge(),
        persistCommands(),
        savePreferences(),
        saveLabHistory()
      ];
      renderChatList();
      renderMessages();
      const restored = rollback.every(value => value !== false);
      toast(restored
        ? "Импорт не завершён: " + (error.message || "ошибка данных") + ". Исходная копия восстановлена."
        : "Импорт прерван, но браузер не смог подтвердить полное восстановление данных. Не очищай данные сайта.");

    }
  }


  function setNetworkMenu(open) {
    const menu = $("networkMenu");
    const trigger = $("networkIndicator");
    if (!menu || !trigger) return;
    menu.hidden = !open;
    trigger.setAttribute("aria-expanded", open ? "true" : "false");
    trigger.classList.toggle("expanded", open);
    if (open) renderOrbitCommands();
  }

  function renderOrbitCommands() {
    const host = $("orbitCommands");
    if (!host) return;
    host.replaceChildren();
    const commands = state.commands.slice(0, 4);
    host.hidden = commands.length === 0;
    if (!commands.length) return;
    const heading = document.createElement("div");
    heading.className = "network-menu-custom-heading";
    heading.textContent = "ТВОИ БЫСТРЫЕ КОМАНДЫ";
    host.append(heading);
    const list = document.createElement("div");
    list.className = "network-command-list";
    commands.forEach(command => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "network-command";
      const title = document.createElement("b");
      title.textContent = command.name;
      const detail = document.createElement("small");
      detail.textContent = command.prompt;
      button.append(title, detail);
      button.addEventListener("click", () => {
        setNetworkMenu(false);
        showView("chat");
        sendMessage(command.prompt);
      });
      list.append(button);
    });
    host.append(list);
  }

  async function handleNetworkMenuAction(event) {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;
    const viewButton = target.closest("[data-orbit-view]");
    if (viewButton) {
      const view = viewButton.dataset.orbitView;
      setNetworkMenu(false);
      if (view === "chat") createChat();
      else showView(view);
      return;
    }
    const desktopButton = target.closest("[data-orbit-desktop]");
    if (desktopButton) {
      setNetworkMenu(false);
      const desktop = window.jarvisDesktop;
      if (!desktop || typeof desktop.request !== "function") {
        toast("Запуск приложений Windows доступен только в настольной версии Jarvis.");
        return;
      }
      try {
        const result = await desktop.request("open_app", { app: desktopButton.dataset.orbitDesktop });
        if (!result?.ok) throw new Error(result?.error || "Windows не подтвердил запуск.");
        toast(result.message || "Приложение Windows запущено.");
      } catch (error) {
        toast("Не удалось открыть приложение: " + (error.message || "ошибка Windows"));
      }
      return;
    }
    if (target.closest("#networkMenuRefresh")) {
      const button = $("networkMenuRefresh");
      if (button) button.disabled = true;
      try {
        const data = await checkHealth();
        if (data) toast(data.configured
          ? "Сайт и собственное ядро Jarvis отвечают."
          : "Сайт отвечает. Обученные веса собственного ядра пока не подключены.");
        else toast("Не удалось получить состояние сервера Jarvis.");
      } finally {
        if (button) button.disabled = false;
      }
    }
  }

  function setUpInstallPrompt() {
    // Native EXE / APK downloads are offered only by the public website.
    // The installed Windows client hides this entry point in bridgeDesktop().
    $("installButton")?.addEventListener("click", () => {
      showView("apps");
      const targetId = /Android/i.test(navigator.userAgent)
        ? "downloadAndroid"
        : "downloadWindowsSetup";
      requestAnimationFrame(() => $(targetId)?.focus());
    });
  }
  function bindEvents() {
    $("newChat")?.addEventListener("click", () => createChat());
    $("refreshChats")?.addEventListener("click", renderChatList);
    $("openSettings")?.addEventListener("click", () => showView("settings"));
    $("settingsShortcut")?.addEventListener("click", () => showView("settings"));
    $("networkIndicator")?.addEventListener("click", event => {
      event.stopPropagation();
      setNetworkMenu(Boolean($("networkMenu")?.hidden));
    });
    $("networkMenu")?.addEventListener("click", handleNetworkMenuAction);
    document.addEventListener("click", event => {
      if (!event.target.closest(".network-launcher")) setNetworkMenu(false);
    });
    document.addEventListener("keydown", event => {
      if (event.key === "Escape") setNetworkMenu(false);
    });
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
    $("labRefresh")?.addEventListener("click", () => refreshLabStatus(true));
    $("labRunBenchmark")?.addEventListener("click", runLabBenchmark);
    $("labPromptForm")?.addEventListener("submit", sendLabPrompt);
    $("labOpenSettings")?.addEventListener("click", () => showView("settings"));
    $("labOpenKnowledge")?.addEventListener("click", () => showView("knowledge"));
    $("historySearch")?.addEventListener("input", event => renderHistorySearchResults(event.target.value));
    $("clearAutoMemory")?.addEventListener("click", clearAutoMemory);
    $("labClearHistory")?.addEventListener("click", () => {
      if (!state.labHistory.length) return;
      if (!window.confirm("Очистить локальную историю тестов Jarvis?")) return;
      state.labHistory = [];
      saveLabHistory();
    });
    $("responseLanguage")?.addEventListener("change", event => {
      state.preferences.responseLanguage = event.target.value;
      state.preferences.voiceURI = "";
      savePreferences();
      toast("Язык ответов и голосовой ввод обновлены.");
    });
    $("voiceChoice")?.addEventListener("change", event => {
      state.preferences.voiceURI = event.target.value;
      savePreferences();
    });
    $("voiceRate")?.addEventListener("input", event => {
      state.preferences.voiceRate = Math.min(1.15, Math.max(0.8, Number(event.target.value) || 0.95));
      if ($("voiceRateValue")) $("voiceRateValue").textContent = state.preferences.voiceRate.toFixed(2).replace(".", ",") + "×";
      savePreferences();
    });
    $("previewVoice")?.addEventListener("click", () => {
      speakText("Здравствуйте. Я Jarvis. Голос и скорость речи можно настроить в параметрах.");
    });
    if ("speechSynthesis" in window) {
      window.speechSynthesis.addEventListener?.("voiceschanged", renderAvailableVoices);
      renderAvailableVoices();
    }
    $("testConnection")?.addEventListener("click", async () => {
      if (saveAccessKey()) {
        const data = await checkHealth();
        if ($("settingsStatus")) $("settingsStatus").textContent = data
          ? "Соединение с сайтом проверено. Статус модели показан вверху."
          : "Сайт не ответил на запрос проверки.";
      }
    });
    $("importKnowledge")?.addEventListener("click", () => $("knowledgeFiles")?.click());
    $("knowledgeFiles")?.addEventListener("change", async event => {
      await importKnowledge(Array.from(event.target.files || []));
      event.target.value = "";
    });
    $("knowledgeSearch")?.addEventListener("input", event => searchKnowledge(event.target.value));
    $("createCommand")?.addEventListener("click", addCustomCommand);
    $("exportData")?.addEventListener("click", exportChats);
    $("importData")?.addEventListener("click", () => $("importDataFile")?.click());
    $("importDataFile")?.addEventListener("change", async event => {
      const file = event.target.files?.[0];
      try { await importBackup(file); }
      finally { event.target.value = ""; }
    });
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
    if (desktop && typeof desktop.request === "function") {
      if ($("downloadCenter")) $("downloadCenter").hidden = true;
      if ($("installButton")) $("installButton").hidden = true;
    }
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
    checkDesktopUpdate(desktop);
  }

  function compareVersionStrings(left, right) {
    const a = String(left || "0").split(".").map(value => Number.parseInt(value, 10) || 0);
    const b = String(right || "0").split(".").map(value => Number.parseInt(value, 10) || 0);
    for (let index = 0; index < Math.max(a.length, b.length); index += 1) {
      const difference = (a[index] || 0) - (b[index] || 0);
      if (difference) return difference;
    }
    return 0;
  }

  async function checkDesktopUpdate(desktop) {
    if (!desktop || typeof desktop.request !== "function") return;
    try {
      const [environment, response] = await Promise.all([
        desktop.request("get_environment"),
        fetch("/api/version", { cache: "no-store" })
      ]);
      if (!environment?.ok || !response.ok) return;
      const match = String(environment.message || "").match(/Jarvis\\s+(\\d+(?:\\.\\d+){1,2})/i);
      if (!match) return;
      const manifest = await response.json();
      const latest = manifest.clients?.windows?.version;
      if (latest && compareVersionStrings(match[1], latest) < 0) {
        toast("Доступно обновление Jarvis для Windows " + latest + ". Открой раздел «Приложения» и скачай новый EXE.");
      }
    } catch {
      // Informational update check; never block app startup.
    }
  }

  function init() {
    loadChats();
    loadAutoMemory();
    loadKnowledge();
    loadCommands();
    loadSettings();
    loadLabHistory();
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