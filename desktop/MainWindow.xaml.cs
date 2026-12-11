using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Windows;
using Microsoft.Web.WebView2.Core;

namespace Jarvis.Desktop;

public partial class MainWindow : Window
{
    private const string HomeUrl = "https://jarvis-web-uc99.onrender.com/";
    private const string AllowedHost = "jarvis-web-uc99.onrender.com";
    private readonly AgentSecurityPolicy _agentSecurityPolicy = new();

    private const string BridgeScript = """
      (() => {
        if (!window.chrome || !window.chrome.webview) return;
        const pending = new Map();
        const request = (kind, payload = {}) => {
          const requestId = globalThis.crypto?.randomUUID?.() || ("jarvis-" + Date.now() + Math.random());
          return new Promise(resolve => {
            const timer = setTimeout(() => {
              if (pending.has(requestId)) { pending.delete(requestId); resolve({ok:false,error:"Windows не ответил."}); }
            }, 15000);
            pending.set(requestId, result => { clearTimeout(timer); resolve(result); });
            window.chrome.webview.postMessage({channel:"jarvis-desktop",requestId,kind,payload});
          });
        };
        window.chrome.webview.addEventListener("message", event => {
          const message = event.data;
          if (!message || message.channel !== "jarvis-desktop-result") return;
          const finish = pending.get(message.requestId);
          if (finish) { pending.delete(message.requestId); finish(message); }
          window.dispatchEvent(new CustomEvent("jarvis-desktop-result",{detail:message}));
        });
        Object.defineProperty(window,"jarvisDesktop",{value:Object.freeze({available:true,request}),configurable:false});
      })();
      """;

    public MainWindow()
    {
        InitializeComponent();
        Loaded += MainWindow_Loaded;
        RuntimeText.Text = GetWindowsLabel() + " · x64";
    }

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        try
        {
            var profile = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Jarvis","WebView2");
            Directory.CreateDirectory(profile);
            var environment = await CoreWebView2Environment.CreateAsync(null,profile);
            await Browser.EnsureCoreWebView2Async(environment);
            var core = Browser.CoreWebView2;
            core.Settings.AreDevToolsEnabled = false;
            core.Settings.AreDefaultContextMenusEnabled = true;
            core.Settings.IsStatusBarEnabled = false;
            core.Settings.IsPasswordAutosaveEnabled = false;
            core.Settings.IsGeneralAutofillEnabled = false;
            core.WebMessageReceived += Core_WebMessageReceived;
            core.NavigationStarting += Core_NavigationStarting;
            core.NewWindowRequested += Core_NewWindowRequested;
            await core.AddScriptToExecuteOnDocumentCreatedAsync(BridgeScript);
            Browser.NavigationCompleted += (_, args) =>
              StatusText.Text = args.IsSuccess ? "Jarvis подключён" : "Сайт не загрузился · проверь интернет";
            Browser.Source = new Uri(HomeUrl);
        }
        catch (Exception error)
        {
            MessageBox.Show(this,
              "Не удалось запустить встроенный браузер WebView2. Проверь Microsoft Edge WebView2 Runtime и повтори установку.\n\n" + error.Message,
              "Ошибка запуска Jarvis",MessageBoxButton.OK,MessageBoxImage.Error);
            Close();
        }
    }

    private static string GetWindowsLabel() =>
      Environment.OSVersion.Version.Build >= 22000 ? "Windows 11" : "Windows 10";

    private void Core_NavigationStarting(object? sender,CoreWebView2NavigationStartingEventArgs e)
    {
        if (!Uri.TryCreate(e.Uri,UriKind.Absolute,out var uri)) { e.Cancel = true; return; }
        if (uri.Host.Equals(AllowedHost,StringComparison.OrdinalIgnoreCase) && uri.Scheme == Uri.UriSchemeHttps) return;
        e.Cancel = true;
        OpenExternalUrl(uri.AbsoluteUri);
    }

    private void Core_NewWindowRequested(object? sender,CoreWebView2NewWindowRequestedEventArgs e)
    {
        e.Handled = true;
        OpenExternalUrl(e.Uri);
    }

    private static void OpenExternalUrl(string value)
    {
        if (!Uri.TryCreate(value,UriKind.Absolute,out var uri)) return;
        if (uri.Scheme != Uri.UriSchemeHttps && uri.Scheme != Uri.UriSchemeHttp) return;
        Process.Start(new ProcessStartInfo(uri.AbsoluteUri){UseShellExecute=true});
    }

    private async void Core_WebMessageReceived(object? sender,CoreWebView2WebMessageReceivedEventArgs e)
    {
        string requestId = "",message = "",error = "";
        bool ok = false;
        try
        {
            using var json = JsonDocument.Parse(e.WebMessageAsJson);
            var root = json.RootElement;
            if (!root.TryGetProperty("channel",out var channel) || channel.GetString() != "jarvis-desktop") return;
            requestId = root.TryGetProperty("requestId",out var id) ? id.GetString() ?? "" : "";
            var kind = root.TryGetProperty("kind",out var kindValue) ? kindValue.GetString() ?? "" : "";
            var payload = root.TryGetProperty("payload",out var payloadValue) ? payloadValue : default;

            if (requestId.Length is 0 or > 128) return;

            var policyDecision = _agentSecurityPolicy.Evaluate(kind, payload);
            if (policyDecision.Disposition == AgentActionDisposition.Deny)
            {
                error = _agentSecurityPolicy.TryWriteAudit(kind, policyDecision, "denied")
                    ? policyDecision.Reason
                    : "Действие заблокировано: журнал безопасности недоступен.";
            }
            else if (!_agentSecurityPolicy.TryWriteAudit(kind, policyDecision, "requested"))
            {
                error = "Действие не запущено: не удалось записать запрос в журнал безопасности.";
            }
            else
            {
                var approved = true;
                if (policyDecision.Disposition == AgentActionDisposition.RequireConfirmation)
                {
                    approved = MessageBox.Show(
                        this,
                        policyDecision.ConfirmationPrompt,
                        "Подтверждение Jarvis",
                        MessageBoxButton.YesNo,
                        MessageBoxImage.Warning) == MessageBoxResult.Yes;

                    if (!_agentSecurityPolicy.TryWriteAudit(
                        kind, policyDecision, approved ? "approved" : "rejected"))
                    {
                        throw new InvalidOperationException(
                            "Действие остановлено: не удалось записать решение пользователя в журнал безопасности.");
                    }
                }

                if (!approved)
                {
                    error = "Действие отменено пользователем.";
                }
                else
                {
                    switch (kind)
                    {
                        case "open_app":
                            var app = payload.TryGetProperty("app", out var appValue)
                                ? appValue.GetString() ?? ""
                                : "";
                            message = OpenKnownApp(app);
                            break;

                        case "open_url":
                            var url = payload.TryGetProperty("url", out var urlValue)
                                ? urlValue.GetString() ?? ""
                                : "";
                            if (!Uri.TryCreate(url, UriKind.Absolute, out var target) ||
                                (target.Scheme != Uri.UriSchemeHttps && target.Scheme != Uri.UriSchemeHttp))
                            {
                                throw new InvalidOperationException("Разрешены только HTTP- и HTTPS-ссылки.");
                            }
                            OpenExternalUrl(target.AbsoluteUri);
                            message = "Внешний сайт открыт в браузере Windows: " + target.IdnHost + ".";
                            break;

                        case "get_environment":
                            var appVersion = typeof(MainWindow).Assembly.GetName().Version?.ToString(3) ?? "0.0.0";
                            message = GetWindowsLabel() + " · " + RuntimeInformation.OSArchitecture + " · Jarvis " + appVersion;
                            break;

                        case "window_action":
                            var action = payload.TryGetProperty("action", out var actionValue)
                                ? actionValue.GetString() ?? ""
                                : "";
                            message = HandleWindowAction(action);
                            break;

                        default:
                            throw new InvalidOperationException("Это действие не разрешено настольному модулю.");
                    }

                    ok = true;
                    if (!_agentSecurityPolicy.TryWriteAudit(kind, policyDecision, "completed"))
                    {
                        message += " Предупреждение: не удалось записать завершение в журнал.";
                    }
                }
            }
        }
        catch (Exception exception) { error = exception.Message; }

        if (Browser.CoreWebView2 is null || string.IsNullOrWhiteSpace(requestId)) return;
        var response = JsonSerializer.Serialize(new {channel="jarvis-desktop-result",requestId,ok,message,error});
        await Dispatcher.InvokeAsync(() => {
          Browser.CoreWebView2?.PostWebMessageAsJson(response);
          StatusText.Text = ok ? "Готово" : "Действие не выполнено";
        });
    }

    private static string OpenKnownApp(string app)
    {
        ProcessStartInfo info = app.ToLowerInvariant() switch
        {
          "notepad" => new ProcessStartInfo("notepad.exe"){UseShellExecute=true},
          "calculator" => new ProcessStartInfo("calc.exe"){UseShellExecute=true},
          "explorer" => new ProcessStartInfo("explorer.exe"){UseShellExecute=true,Arguments="\"" + Environment.GetFolderPath(Environment.SpecialFolder.UserProfile) + "\""},
          "paint" => new ProcessStartInfo("mspaint.exe"){UseShellExecute=true},
          "settings" => new ProcessStartInfo("explorer.exe"){UseShellExecute=true,Arguments="ms-settings:"},
          _ => throw new InvalidOperationException("Это приложение отсутствует в разрешённом списке.")
        };
        Process.Start(info);
        return app.ToLowerInvariant() switch
        {
          "notepad" => "Блокнот запущен.","calculator" => "Калькулятор запущен.",
          "explorer" => "Проводник открыт в папке пользователя.","paint" => "Paint запущен.",
          "settings" => "Параметры Windows открыты.",_ => "Приложение запущено."
        };
    }

    private string HandleWindowAction(string action)
    {
        switch (action)
        {
          case "minimize": WindowState=WindowState.Minimized; return "Окно свёрнуто.";
          case "maximize": WindowState=WindowState.Maximized; return "Окно развёрнуто.";
          case "restore": WindowState=WindowState.Normal; return "Размер окна восстановлен.";
          case "close":
            _ = Dispatcher.BeginInvoke(
              System.Windows.Threading.DispatcherPriority.ApplicationIdle,
              new Action(Close));
            return "Окно Jarvis закрывается.";
          default: throw new InvalidOperationException("Неизвестная команда управления окном.");
        }
    }

    private void Minimize_Click(object sender,RoutedEventArgs e) => WindowState=WindowState.Minimized;
    private void Maximize_Click(object sender,RoutedEventArgs e) => WindowState=WindowState==WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    private void Close_Click(object sender,RoutedEventArgs e)
    {
        var answer=MessageBox.Show(this,"Закрыть Jarvis?","Подтверждение",MessageBoxButton.YesNo,MessageBoxImage.Question);
        if(answer==MessageBoxResult.Yes) Close();
    }
}