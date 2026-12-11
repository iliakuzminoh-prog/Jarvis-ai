using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

namespace Jarvis.Desktop;

internal enum AutonomyProfile { Observe, Assisted }
internal enum AgentActionDisposition { Allow, RequireConfirmation, Deny }

internal sealed record AgentPolicyDecision(
    AgentActionDisposition Disposition,
    string SafeSummary,
    string Reason,
    string ConfirmationPrompt = "");

/// <summary>
/// Native enforcement point for desktop actions. Model output is only a proposal;
/// this typed allow-list is the authority that decides what Windows may execute.
/// </summary>
internal sealed class AgentSecurityPolicy
{
    private const long MaximumAuditBytes = 2_000_000;
    private static readonly TimeSpan RateWindow = TimeSpan.FromMinutes(1);
    private static readonly HashSet<string> AllowedApps = new(StringComparer.OrdinalIgnoreCase)
    {
        "notepad", "calculator", "explorer", "paint", "settings"
    };

    private readonly object _rateLock = new();
    private readonly object _auditLock = new();
    private readonly Queue<DateTimeOffset> _recentActions = new();
    private readonly string _auditDirectory;
    private readonly int _maxActionsPerMinute;
    private readonly AutonomyProfile _profile;

    internal AgentSecurityPolicy(
        string? auditDirectory = null,
        AutonomyProfile profile = AutonomyProfile.Assisted,
        int maxActionsPerMinute = 20)
    {
        _auditDirectory = auditDirectory ??
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Jarvis", "Security");
        _profile = profile;
        _maxActionsPerMinute = Math.Clamp(maxActionsPerMinute, 1, 120);
    }

    internal AgentPolicyDecision Evaluate(string? actionKind, JsonElement payload)
    {
        var kind = NormalizeIdentifier(actionKind);
        if (kind.Length == 0) return Deny("Тип действия имеет неверный формат.");
        if (!TakeRateLimitSlot())
        {
            return Deny("Достигнут лимит действий Jarvis: не более " +
                _maxActionsPerMinute + " запросов в минуту.");
        }

        if (_profile == AutonomyProfile.Observe && kind != "get_environment")
        {
            return Deny("В режиме наблюдения разрешено только чтение базовой информации.");
        }

        switch (kind)
        {
            case "get_environment":
                return Allow("Прочитать базовую информацию о Windows.");

            case "open_app":
            {
                var app = ReadString(payload, "app");
                return AllowedApps.Contains(app)
                    ? Allow("Открыть приложение: " + app.ToLowerInvariant() + ".")
                    : Deny("Приложение отсутствует в разрешённом списке Windows.");
            }

            case "open_url":
            {
                var rawUrl = ReadString(payload, "url");
                if (rawUrl.Length is 0 or > 2048 ||
                    !Uri.TryCreate(rawUrl, UriKind.Absolute, out var uri))
                {
                    return Deny("Ссылка имеет неверный формат.");
                }

                if ((uri.Scheme != Uri.UriSchemeHttps && uri.Scheme != Uri.UriSchemeHttp) ||
                    uri.UserInfo.Length != 0 ||
                    IsPrivateOrLocalHost(uri))
                {
                    return Deny("Эта ссылка заблокирована политикой безопасности.");
                }

                var host = uri.IdnHost.ToLowerInvariant();
                if (!uri.IsDefaultPort) host += ":" + uri.Port;
                return Confirm(
                    "Открыть внешний сайт: " + host,
                    "Jarvis собирается открыть внешний сайт:\n\n" + host +
                    "\n\nПуть и параметры ссылки не сохраняются в журнал. Продолжить?");
            }

            case "window_action":
            {
                var action = ReadString(payload, "action").ToLowerInvariant();
                return action switch
                {
                    "minimize" => Allow("Свернуть окно Jarvis."),
                    "maximize" => Allow("Развернуть окно Jarvis."),
                    "restore" => Allow("Восстановить размер окна Jarvis."),
                    "close" => Confirm(
                        "Закрыть окно Jarvis.",
                        "Jarvis собирается закрыть своё окно. Работа в других приложениях не затрагивается. Закрыть?"),
                    _ => Deny("Неизвестная команда управления окном.")
                };
            }

            // No shell, scripting, arbitrary process, credential or destructive
            // operation is exposed. Unknown action types are denied by default.
            default:
                return Deny("Такой тип действия не реализован и не разрешён настольному модулю.");
        }
    }

    /// <summary>
    /// Writes a minimal JSONL audit event. URL paths, query strings, message text,
    /// credentials and file contents are deliberately excluded.
    /// </summary>
    internal bool TryWriteAudit(string? actionKind, AgentPolicyDecision decision, string outcome)
    {
        try
        {
            var kind = NormalizeIdentifier(actionKind);
            var safeOutcome = outcome is "requested" or "approved" or "rejected" or
                "denied" or "completed" or "failed" ? outcome : "other";

            var entry = JsonSerializer.Serialize(new
            {
                timestamp = DateTimeOffset.UtcNow,
                action = kind.Length == 0 ? "invalid" : kind,
                disposition = decision.Disposition.ToString(),
                outcome = safeOutcome,
                summary = Limit(decision.SafeSummary, 160),
                reason = Limit(decision.Reason, 220)
            });

            lock (_auditLock)
            {
                Directory.CreateDirectory(_auditDirectory);
                var auditPath = Path.Combine(_auditDirectory, "action-audit.jsonl");
                if (File.Exists(auditPath) && new FileInfo(auditPath).Length > MaximumAuditBytes)
                {
                    File.Move(auditPath, auditPath + ".1", overwrite: true);
                }

                File.AppendAllText(auditPath, entry + Environment.NewLine, new UTF8Encoding(false));
            }

            return true;
        }
        catch
        {
            // Callers fail closed: do not run a desktop action without an audit entry.
            return false;
        }
    }

    private bool TakeRateLimitSlot()
    {
        lock (_rateLock)
        {
            var now = DateTimeOffset.UtcNow;
            while (_recentActions.Count > 0 && now - _recentActions.Peek() >= RateWindow)
                _recentActions.Dequeue();

            if (_recentActions.Count >= _maxActionsPerMinute) return false;
            _recentActions.Enqueue(now);
            return true;
        }
    }

    private static AgentPolicyDecision Allow(string summary) =>
        new(AgentActionDisposition.Allow, summary, "Действие разрешено политикой.");

    private static AgentPolicyDecision Confirm(string summary, string prompt) =>
        new(AgentActionDisposition.RequireConfirmation, summary,
            "Требуется явное подтверждение пользователя.", prompt);

    private static AgentPolicyDecision Deny(string reason) =>
        new(AgentActionDisposition.Deny, "Запрос отклонён", reason);

    private static string ReadString(JsonElement payload, string property)
    {
        if (payload.ValueKind != JsonValueKind.Object ||
            !payload.TryGetProperty(property, out var value) ||
            value.ValueKind != JsonValueKind.String) return "";
        return (value.GetString() ?? "").Trim();
    }

    private static string NormalizeIdentifier(string? value)
    {
        var result = (value ?? "").Trim().ToLowerInvariant();
        if (result.Length is 0 or > 48 ||
            result.Any(character =>
                !(character is >= 'a' and <= 'z') &&
                !(character is >= '0' and <= '9') &&
                character != '_' && character != '-')) return "";
        return result;
    }

    private static string Limit(string value, int maximum) =>
        value.Length <= maximum ? value : value[..maximum];

    private static bool IsPrivateOrLocalHost(Uri uri)
    {
        var host = uri.IdnHost.Trim('[', ']').ToLowerInvariant();
        if (host == "localhost" ||
            host.EndsWith(".localhost", StringComparison.Ordinal) ||
            host.EndsWith(".local", StringComparison.Ordinal)) return true;

        if (!IPAddress.TryParse(host, out var address)) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();

        if (IPAddress.IsLoopback(address) || address.IsIPv6LinkLocal ||
            address.IsIPv6SiteLocal || address.IsIPv6Multicast) return true;

        var bytes = address.GetAddressBytes();
        if (address.AddressFamily == AddressFamily.InterNetwork)
        {
            return bytes[0] == 0 || bytes[0] == 10 || bytes[0] == 127 ||
                (bytes[0] == 169 && bytes[1] == 254) ||
                (bytes[0] == 172 && bytes[1] is >= 16 and <= 31) ||
                (bytes[0] == 192 && bytes[1] == 168) || bytes[0] >= 224;
        }

        return address.AddressFamily == AddressFamily.InterNetworkV6 &&
            (bytes[0] & 0xFE) == 0xFC;
    }
}
