"""Grounded registry of implemented Jarvis capabilities.

This registry describes code paths that exist today. It deliberately does not
list roadmap ideas, unavailable providers, or decorative UI controls as working
features. Availability is evaluated against the actual runtime instance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CapabilitySpec:
    capability_id: str
    name: str
    category: str
    description: str
    endpoint: str
    service: str
    operation: str
    confirmation: str
    network: bool = False
    executes_project_code: bool = False


_SPECS: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(
        "conversation.chat", "Диалог с локальной моделью", "ИИ и диалог",
        "Генерация ответа по ограниченному контексту разговора.",
        "POST /api/v1/chat", "model", "read", "Не требуется",
    ),
    CapabilitySpec(
        "conversation.ask", "Маршрутизация вопросов", "ИИ и диалог",
        "Направляет запрос через локальные инструменты, базу знаний, документы, "
        "опциональный поиск и локальную модель.",
        "POST /api/v1/ask", "model", "read", "Не требуется",
    ),
    CapabilitySpec(
        "conversation.generate", "Генерация текста", "ИИ и диалог",
        "Выполняет одноразовую генерацию из пользовательского запроса.",
        "POST /api/v1/generate", "model", "read", "Не требуется",
    ),
    CapabilitySpec(
        "tools.calculator", "Локальный калькулятор", "Локальные инструменты",
        "Решает поддерживаемые арифметические выражения детерминированным инструментом.",
        "POST /api/v1/ask", "tool:local_calculator", "read", "Не требуется",
    ),
    CapabilitySpec(
        "tools.geometry", "Геометрические расчёты", "Локальные инструменты",
        "Выполняет поддерживаемые расчёты прямоугольников и связанных величин.",
        "POST /api/v1/ask", "tool:local_geometry", "read", "Не требуется",
    ),
    CapabilitySpec(
        "tools.sequence", "Арифметические последовательности", "Локальные инструменты",
        "Решает однозначно распознаваемые арифметические последовательности.",
        "POST /api/v1/ask", "tool:local_sequence_solver", "read", "Не требуется",
    ),
    CapabilitySpec(
        "tools.units", "Преобразование единиц", "Локальные инструменты",
        "Переводит поддерживаемые единицы измерения и времени.",
        "POST /api/v1/ask", "tool:local_unit_converter", "read", "Не требуется",
    ),
    CapabilitySpec(
        "knowledge.search", "Поиск по локальной базе знаний", "Знания и источники",
        "Ищет ранжированные фрагменты с происхождением и лицензией источника.",
        "POST /api/v1/knowledge/search", "knowledge_index", "read", "Не требуется",
    ),
    CapabilitySpec(
        "knowledge.answer", "Ответ по доказательствам", "Знания и источники",
        "Возвращает извлечённый ответ только при достаточном совпадении с локальными источниками.",
        "POST /api/v1/knowledge/answer", "knowledge_index", "read", "Не требуется",
    ),
    CapabilitySpec(
        "research.web", "Поиск в открытом интернете", "Знания и источники",
        "Ищет по настроенным Wikimedia и SearXNG-провайдерам; включается отдельно для запроса.",
        "POST /api/v1/ask", "research_service", "network_read",
        "Не требуется; поиск должен быть включён пользователем", network=True,
    ),
    CapabilitySpec(
        "browser.search", "Поиск в интернете из браузера", "Знания и источники",
        "Ищет по настроенным независимым публичным поисковым провайдерам и сохраняет даты и URL результатов.",
        "POST /api/v1/browser/search", "research_service", "network_read",
        "Поиск выполняется только по явной команде пользователя", network=True,
    ),
    CapabilitySpec(
        "browser.open", "Чтение публичной веб-страницы", "Знания и источники",
        "Открывает публичную HTTPS-страницу в безопасном текстовом режиме без выполнения скриптов и загрузки файлов.",
        "POST /api/v1/browser/open", "browser_service", "network_read",
        "Только публичные HTTPS-адреса; локальные сети и небезопасные перенаправления блокируются",
        network=True,
    ),
    CapabilitySpec(
        "memory.remember", "Сохранение в долговременную память", "Память и контекст",
        "Сохраняет подтверждённые пользователем факты и предпочтения в локальную SQLite.",
        "POST /api/v1/memory/remember", "memory_store", "write",
        "Обязательное подтверждение в запросе",
    ),
    CapabilitySpec(
        "memory.list", "Просмотр долговременной памяти", "Память и контекст",
        "Выводит сохранённые записи с фильтром по категории.",
        "POST /api/v1/memory/list", "memory_store", "read", "Не требуется",
    ),
    CapabilitySpec(
        "memory.recall", "Поиск по долговременной памяти", "Память и контекст",
        "Находит релевантные записи и обновляет время последнего обращения.",
        "POST /api/v1/memory/recall", "memory_store", "read", "Не требуется",
    ),
    CapabilitySpec(
        "memory.forget", "Удаление записи памяти", "Память и контекст",
        "Удаляет выбранную запись и её поисковый индекс.",
        "POST /api/v1/memory/forget", "memory_store", "delete",
        "Подтверждение выполняет интерфейс; прямой API-маршрут не требует отдельного флага",
    ),
    CapabilitySpec(
        "memory.export", "Экспорт долговременной памяти", "Память и контекст",
        "Создаёт структурированный JSON-экспорт локальных записей.",
        "POST /api/v1/memory/export", "memory_store", "read", "Не требуется",
    ),
    CapabilitySpec(
        "library.add", "Добавление документа в библиотеку", "Файлы и проекты",
        "Добавляет текст с источником, правовой основой, атрибуцией и тегами.",
        "POST /api/v1/library/add", "document_library", "write",
        "Обязательное одобрение для поиска",
    ),
    CapabilitySpec(
        "library.import", "Импорт локального документа", "Файлы и проекты",
        "Импортирует разрешённые UTF-8 текстовые форматы из выделенной папки.",
        "POST /api/v1/library/import", "document_library", "write",
        "Обязательное одобрение для поиска",
    ),
    CapabilitySpec(
        "library.list", "Список документов", "Файлы и проекты",
        "Показывает документы личной библиотеки и их происхождение.",
        "POST /api/v1/library/list", "document_library", "read", "Не требуется",
    ),
    CapabilitySpec(
        "library.search", "Поиск по документам", "Файлы и проекты",
        "Ищет по локальной FTS-библиотеке с извлечением релевантного фрагмента.",
        "POST /api/v1/library/search", "document_library", "read", "Не требуется",
    ),
    CapabilitySpec(
        "library.get", "Открытие документа", "Файлы и проекты",
        "Возвращает содержимое выбранного документа из личной библиотеки.",
        "POST /api/v1/library/get", "document_library", "read", "Не требуется",
    ),
    CapabilitySpec(
        "library.delete", "Удаление документа", "Файлы и проекты",
        "Удаляет документ из локальной библиотеки и поискового индекса.",
        "POST /api/v1/library/delete", "document_library", "delete",
        "Подтверждение выполняет интерфейс; прямой API-маршрут не требует отдельного флага",
    ),
    CapabilitySpec(
        "workspace.list", "Обзор рабочей папки", "Разработка",
        "Перечисляет файлы внутри выделенной рабочей папки, скрывая чувствительные файлы.",
        "POST /api/v1/workspace/list", "workspace_agent", "read", "Не требуется",
    ),
    CapabilitySpec(
        "workspace.read", "Чтение файла проекта", "Разработка",
        "Читает UTF-8-файл в рабочей папке и рассчитывает SHA-256.",
        "POST /api/v1/workspace/read", "workspace_agent", "read", "Не требуется",
    ),
    CapabilitySpec(
        "workspace.preview", "Предпросмотр изменения файла", "Разработка",
        "Строит diff без записи изменений на диск.",
        "POST /api/v1/workspace/preview-write", "workspace_agent", "read", "Не требуется",
    ),
    CapabilitySpec(
        "workspace.write", "Запись файла проекта", "Разработка",
        "Записывает файл атомарно после подтверждения и проверки SHA-256.",
        "POST /api/v1/workspace/write", "workspace_agent", "write",
        "Обязательное подтверждение и проверка текущего SHA-256",
    ),
    CapabilitySpec(
        "workspace.check", "Проверка проекта", "Разработка",
        "Запускает один из фиксированных профилей Python compileall или pytest.",
        "POST /api/v1/workspace/check", "workspace_agent", "execute",
        "Обязательное подтверждение; pytest выполняет код проекта",
        executes_project_code=True,
    ),
    CapabilitySpec(
        "workspace.inspect", "Анализ структуры проекта", "Разработка",
        "Распознаёт тип проекта и манифесты, проверяет версии необходимых инструментов. "
        "Не запускает файлы исследуемого проекта.",
        "POST /api/v1/workspace/inspect", "project_inspector", "read",
        "Не требуется для анализа; выполняются только фиксированные version-команды",
    ),
    CapabilitySpec(
        "coding.plan", "Планирование изменения кода", "Разработка",
        "Создаёт ограниченный план по файлам выделенной рабочей папки.",
        "POST /api/v1/coding/plan", "coding_agent", "read", "Не требуется",
    ),
    CapabilitySpec(
        "coding.propose", "Предложение патча", "Разработка",
        "Готовит полный текст ограниченного патча и diff; файлы ещё не меняются.",
        "POST /api/v1/coding/propose", "coding_agent", "read", "Не требуется",
    ),
    CapabilitySpec(
        "coding.review", "Статическое ревью патча", "Разработка",
        "Проверяет изменение и блокирует применение при обнаруженных проблемах.",
        "POST /api/v1/coding/review", "coding_agent", "read", "Не требуется",
    ),
    CapabilitySpec(
        "coding.apply", "Применение проверенного патча", "Разработка",
        "Применяет только прошедший ревью патч с контролем целостности и откатом.",
        "POST /api/v1/coding/apply", "coding_agent", "write",
        "Обязательное отдельное подтверждение",
    ),
    CapabilitySpec(
        "commands.list", "Список пользовательских команд", "Команды",
        "Показывает сохранённые пользователем сценарии и их состояние.",
        "POST /api/v1/commands/list", "command_store", "read", "Не требуется",
    ),
    CapabilitySpec(
        "commands.save", "Создание и редактирование команды", "Команды",
        "Сохраняет сценарий с примерами фраз и пользовательской инструкцией.",
        "POST /api/v1/commands/save", "command_store", "write",
        "Обязательное подтверждение",
    ),
    CapabilitySpec(
        "commands.delete", "Удаление пользовательской команды", "Команды",
        "Удаляет выбранный сценарий из локального хранилища.",
        "POST /api/v1/commands/delete", "command_store", "delete",
        "Обязательное подтверждение",
    ),
    CapabilitySpec(
        "commands.match", "Распознавание команды по смыслу", "Команды",
        "Находит кандидатов по фразе и при необходимости просит локальную модель выбрать подходящий.",
        "POST /api/v1/commands/match", "command_resolver", "read", "Не требуется",
    ),
)


def _service_available(runtime: Any, service: str) -> tuple[bool, str | None]:
    if service == "model":
        ready = callable(getattr(runtime, "complete", None))
        return ready, None if ready else "Локальный runtime генерации не загружен."
    if service.startswith("tool:"):
        name = service.split(":", 1)[1]
        tools = getattr(runtime, "local_tool_names", ())
        ready = name in tools
        return ready, None if ready else "Этот детерминированный инструмент не зарегистрирован в runtime."
    ready = getattr(runtime, service, None) is not None
    if ready:
        return True, None
    explanations = {
        "knowledge_index": "Локальный индекс знаний не подключён.",
        "research_service": "Провайдеры веб-исследования не настроены или выключены.",
        "memory_store": "Локальная долговременная память не подключена.",
        "document_library": "Личная библиотека документов не подключена.",
        "workspace_agent": "Выделенная рабочая папка не подключена.",
        "project_inspector": "Анализатор проектов не подключён.",
        "coding_agent": "Агент кодирования не подключён.",
        "command_store": "Хранилище пользовательских команд не подключено.",
        "command_resolver": "Распознаватель пользовательских команд не подключён.",
    }
    return False, explanations.get(service, "Необходимый компонент не подключён.")


def build_capability_catalog(runtime: Any) -> dict[str, Any]:
    """Return the implemented capability inventory with live runtime availability."""
    capabilities: list[dict[str, Any]] = []
    for spec in _SPECS:
        available, reason = _service_available(runtime, spec.service)
        item = asdict(spec)
        item["available"] = available
        item["status"] = "available" if available else "unavailable"
        item["availability_reason"] = reason
        capabilities.append(item)

    capabilities.sort(key=lambda item: (
        item["category"].casefold(),
        item["name"].casefold(),
        item["capability_id"],
    ))
    available_count = sum(1 for item in capabilities if item["available"])
    return {
        "object": "jarvis.capability_catalog",
        "schema_version": 1,
        "catalog_policy": (
            "Only implemented code paths are listed. Roadmap ideas, missing providers, "
            "and decorative controls are not counted as available capabilities."
        ),
        "total": len(capabilities),
        "available_count": available_count,
        "unavailable_count": len(capabilities) - available_count,
        "capabilities": capabilities,
    }
