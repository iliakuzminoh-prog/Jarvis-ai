import test from "node:test";
import assert from "node:assert/strict";
import {
  extractMemoryCandidates,
  mergeMemoryFacts,
  findRelatedChats,
  buildMemoryContext,
  rankKnowledgeChunks
} from "../web/memory-core.js";

test("automatic memory keeps stable project decisions without a manual note", () => {
  const facts = extractMemoryCandidates(
    "Для проекта Jarvis важно автоматически сохранять историю диалогов и находить прошлые решения.",
    "chat-1"
  );
  assert.equal(facts.length, 1);
  assert.match(facts[0].text, /проект[ае] Jarvis/i);
  assert.equal(facts[0].category, "project");
  assert.equal(facts[0].sourceChatId, "chat-1");
});

test("automatic memory captures explicit preferences", () => {
  const facts = extractMemoryCandidates(
    "Я предпочитаю, чтобы Jarvis проверял сборку перед публикацией каждого обновления.",
    "chat-2"
  );
  assert.equal(facts.length, 1);
  assert.equal(facts[0].category, "preference");
});

test("automatic memory refuses sensitive details and credentials", () => {
  assert.deepEqual(
    extractMemoryCandidates("Мой пароль от проекта Jarvis должен храниться только у меня и нигде не публиковаться."),
    []
  );
  assert.deepEqual(
    extractMemoryCandidates("Мой номер телефона +358 40 123 4567 нужен для входа в аккаунт."),
    []
  );
  assert.deepEqual(
    extractMemoryCandidates("У меня диагностировано хроническое заболевание, и я принимаю лекарство каждый день."),
    []
  );
});

test("repeated facts merge instead of filling memory with duplicates", () => {
  const first = extractMemoryCandidates(
    "Для проекта Jarvis важно автоматически сохранять историю диалогов.",
    "chat-a"
  );
  const repeated = extractMemoryCandidates(
    "Для проекта Jarvis важно автоматически сохранять историю диалогов.",
    "chat-b"
  );
  const merged = mergeMemoryFacts(first, repeated);
  assert.equal(merged.length, 1);
  assert.equal(merged[0].occurrences, 2);
  assert.equal(merged[0].sourceChatId, "chat-b");
});

test("chat recall finds matching content in earlier conversations", () => {
  const chats = [
    {
      id: "old-1",
      title: "Настройка NovaCraft",
      updatedAt: 200,
      messages: [
        { role: "user", content: "Мы обсуждали кэш версий Minecraft и установку на диск D." },
        { role: "assistant", content: "Нужно проверить путь установки и список файлов." }
      ]
    },
    {
      id: "old-2",
      title: "Голос Jarvis",
      updatedAt: 300,
      messages: [
        { role: "user", content: "Как настроить русский голос и скорость речи?" }
      ]
    }
  ];
  const results = findRelatedChats("путь установки Minecraft на диск D", chats, "", 3);
  assert.equal(results[0].chat.id, "old-1");
  assert.ok(results[0].excerpt.some(item => item.content.includes("диск D")));
});

test("recalled facts and past chat excerpts are composed into assistant context", () => {
  const facts = extractMemoryCandidates(
    "Для проекта Jarvis важно автоматически сохранять историю диалогов.",
    "memory-1"
  );
  const chats = [{
    id: "previous",
    title: "Память Jarvis",
    updatedAt: 100,
    messages: [
      { role: "user", content: "Мы решили искать прошлые разговоры по ключевым словам." },
      { role: "assistant", content: "Поиск должен показывать подходящий фрагмент и открывать исходный чат." }
    ]
  }];
  const context = buildMemoryContext("вспомни историю диалогов Jarvis", facts, chats, "current");
  assert.match(context, /Автоматическая память Jarvis/);
  assert.match(context, /Связанные прошлые диалоги/);
  assert.match(context, /Память Jarvis/);
});

test("knowledge retrieval ranks matching chunks from later sections instead of returning only the file beginning", () => {
  const beginning = "General introduction to the software project. ".repeat(110);
  const target = "The specialized memory retrieval pipeline keeps chat history encrypted and ranks matching fragments by relevance. ";
  const docs = [{
    id: "doc-1",
    name: "Technical notes",
    text: beginning + "\\n\\n" + target.repeat(12)
  }];
  const matches = rankKnowledgeChunks("memory retrieval pipeline encrypted chat history", docs, 4);
  assert.ok(matches.length > 0);
  assert.ok(matches[0].start > 0, "The best match should come from the later section");
  assert.match(matches[0].excerpt, /memory retrieval pipeline/i);
});

test("knowledge retrieval returns bounded ranked excerpts from multiple documents", () => {
  const docs = [
    { id: "a", name: "First", text: "Build notes. ".repeat(100) },
    { id: "b", name: "Memory design", text: "Encrypted memory index and cross-chat recall. ".repeat(30) }
  ];
  const matches = rankKnowledgeChunks("encrypted memory index recall", docs, 3);
  assert.ok(matches.length > 0 && matches.length <= 3);
  assert.equal(matches[0].name, "Memory design");
  assert.ok(matches.every(item => item.excerpt.length <= 1600));
});

test("automatic memory rejects age and residential location disclosures", () => {
  assert.deepEqual(
    extractMemoryCandidates("Для проекта Jarvis я хочу сохранить все решения, и мне 15 лет."),
    []
  );
  assert.deepEqual(
    extractMemoryCandidates("Я разрабатываю приложение Jarvis, но живу в небольшом городе рядом с центром."),
    []
  );
});

test("adjacent knowledge chunks overlap so boundary-spanning context is not lost", () => {
  const marker = "boundarymemorymarker crosssectionrecall";
  const docs = [{
    id: "boundary-doc",
    name: "Boundary notes",
    text: "a".repeat(1_430) + marker + "b".repeat(1_700)
  }];
  const matches = rankKnowledgeChunks(marker, docs, 4);
  const matchingStarts = matches
    .filter(item => item.excerpt.includes("boundarymemorymarker"))
    .map(item => item.start)
    .sort((a, b) => a - b);
  assert.ok(matchingStarts.length >= 2, "Both adjacent excerpts should retain the boundary phrase");
  assert.ok(matchingStarts[1] > matchingStarts[0]);
  assert.ok(matchingStarts[1] - matchingStarts[0] < 1_600, "Neighboring chunks should overlap");
});
