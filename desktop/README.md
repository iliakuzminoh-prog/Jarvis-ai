# Jarvis Desktop

Jarvis Desktop is a Windows 10/11 x64 desktop shell for the Jarvis web client.

## Build

On Windows with the .NET 8 SDK:

    dotnet restore desktop/Jarvis.Desktop.csproj
    dotnet publish desktop/Jarvis.Desktop.csproj -c Release -r win-x64 --self-contained true -o desktop/publish

The Windows CI workflow also creates an Inno Setup installer.

## Runtime

The installer checks for Microsoft Edge WebView2 Runtime and installs Microsoft's Evergreen Bootstrapper when missing. The bootstrapper requires an internet connection. WebView2 is shared by other applications using Evergreen Runtime.

## Current desktop bridge

The native bridge is intentionally allowlisted and enforced on the Windows side, not by model instructions. It can open Notepad, Calculator, Explorer, Paint and Windows Settings, open external HTTP/HTTPS links after confirmation, report basic OS information and control the Jarvis window. Closing Jarvis and opening external websites require explicit confirmation. The bridge applies a per-minute action budget and writes a local JSONL audit trail under %LOCALAPPDATA%\\Jarvis\\Security. The audit stores action names and safe summaries, never message text, URL paths, query strings, credentials or file contents. Requests are denied if the audit log cannot be written.

The current assisted profile does not expose PowerShell, Command Prompt, arbitrary process execution, scripting, registry edits, privilege elevation, credential access, mass deletion, unrestricted file access or silent system changes. Unknown action types are denied by default. A separate observe-only profile and automated policy tests are included. These controls are the foundation for future task planning; they do not yet provide general-purpose PC automation.

The website and the desktop client use the same Jarvis backend. A Windows installer does not create or train an AI model by itself. Model, image-generation, search, document and vision services must be configured on the server before those capabilities can be used.

## Data

WebView2 profile data is stored in the current Windows user's Local AppData folder under Jarvis/WebView2. The access code entered on the website remains in browser session storage. Provider API keys are not embedded into this application.

## Desktop policy tests

Run the dependency-free policy test harness with:

    dotnet run --project desktop.tests/Jarvis.Policy.Tests.csproj --configuration Release

The tests cover the allow-list, confirmation gates, URL restrictions, observe-only mode, rate limiting and audit-log redaction.