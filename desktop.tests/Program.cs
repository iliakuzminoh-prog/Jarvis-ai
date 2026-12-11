using System.Text.Json;

namespace Jarvis.Desktop;

internal static class Program
{
    private static int _passed;

    private static int Main()
    {
        var root = Path.Combine(Path.GetTempPath(), "JarvisPolicyTests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);

        try
        {
            var policy = new AgentSecurityPolicy(Path.Combine(root, "assisted"));
            using var empty = JsonDocument.Parse("{}");
            using var notepad = JsonDocument.Parse("""{"app":"notepad"}""");
            using var blockedApp = JsonDocument.Parse("""{"app":"cmd"}""");
            using var externalUrl = JsonDocument.Parse("""{"url":"https://example.com/private/path?token=do-not-log"}""");
            using var javascriptUrl = JsonDocument.Parse("""{"url":"javascript:alert(1)"}""");
            using var localUrl = JsonDocument.Parse("""{"url":"http://127.0.0.1:8080/admin"}""");
            using var credentialUrl = JsonDocument.Parse("""{"url":"https://user:pass@example.com/"}""");
            using var closeWindow = JsonDocument.Parse("""{"action":"close"}""");
            using var minimizeWindow = JsonDocument.Parse("""{"action":"minimize"}""");

            Check(policy.Evaluate("get_environment", empty.RootElement).Disposition == AgentActionDisposition.Allow,
                "read-only environment query is allowed");
            Check(policy.Evaluate("open_app", notepad.RootElement).Disposition == AgentActionDisposition.Allow,
                "allow-listed application is allowed");
            Check(policy.Evaluate("open_app", blockedApp.RootElement).Disposition == AgentActionDisposition.Deny,
                "shell application is denied");
            Check(policy.Evaluate("open_url", externalUrl.RootElement).Disposition == AgentActionDisposition.RequireConfirmation,
                "external HTTPS navigation requires confirmation");
            Check(policy.Evaluate("open_url", javascriptUrl.RootElement).Disposition == AgentActionDisposition.Deny,
                "script URL is denied");
            Check(policy.Evaluate("open_url", localUrl.RootElement).Disposition == AgentActionDisposition.Deny,
                "loopback address is denied");
            Check(policy.Evaluate("open_url", credentialUrl.RootElement).Disposition == AgentActionDisposition.Deny,
                "URLs containing embedded credentials are denied");
            Check(policy.Evaluate("window_action", closeWindow.RootElement).Disposition == AgentActionDisposition.RequireConfirmation,
                "closing Jarvis requires confirmation");
            Check(policy.Evaluate("window_action", minimizeWindow.RootElement).Disposition == AgentActionDisposition.Allow,
                "minimizing Jarvis is allowed");
            Check(policy.Evaluate("run_command", empty.RootElement).Disposition == AgentActionDisposition.Deny,
                "unknown and arbitrary command actions are denied");

            var auditPolicy = new AgentSecurityPolicy(Path.Combine(root, "audit"));
            var auditDecision = auditPolicy.Evaluate("open_url", externalUrl.RootElement);
            Check(auditPolicy.TryWriteAudit("open_url", auditDecision, "requested"),
                "security audit event is written");
            var auditText = File.ReadAllText(Path.Combine(root, "audit", "action-audit.jsonl"));
            Check(auditText.Contains("example.com", StringComparison.Ordinal) &&
                !auditText.Contains("do-not-log", StringComparison.Ordinal) &&
                !auditText.Contains("/private/path", StringComparison.Ordinal),
                "audit log stores only the external host, not URL secrets or paths");

            var observePolicy = new AgentSecurityPolicy(
                Path.Combine(root, "observe"), profile: AutonomyProfile.Observe);
            Check(observePolicy.Evaluate("get_environment", empty.RootElement).Disposition == AgentActionDisposition.Allow,
                "observe profile keeps read-only access");
            Check(observePolicy.Evaluate("open_app", notepad.RootElement).Disposition == AgentActionDisposition.Deny,
                "observe profile blocks desktop actions");

            var limitedPolicy = new AgentSecurityPolicy(
                Path.Combine(root, "rate"), maxActionsPerMinute: 2);
            Check(limitedPolicy.Evaluate("get_environment", empty.RootElement).Disposition == AgentActionDisposition.Allow,
                "rate limit allows first request");
            Check(limitedPolicy.Evaluate("get_environment", empty.RootElement).Disposition == AgentActionDisposition.Allow,
                "rate limit allows request within configured budget");
            Check(limitedPolicy.Evaluate("get_environment", empty.RootElement).Disposition == AgentActionDisposition.Deny,
                "rate limit rejects excess requests");

            Console.WriteLine($"PASS: {_passed} desktop policy checks.");
            return 0;
        }
        finally
        {
            try { Directory.Delete(root, recursive: true); }
            catch { /* Test cleanup must not hide an assertion failure. */ }
        }
    }

    private static void Check(bool condition, string description)
    {
        if (!condition) throw new InvalidOperationException("FAIL: " + description);
        _passed++;
        Console.WriteLine("PASS: " + description);
    }
}
