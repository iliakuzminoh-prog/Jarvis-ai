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

The native bridge is intentionally allowlisted. It can open Notepad, Calculator, Explorer, Paint and Windows Settings, open HTTP/HTTPS links in the system browser, report basic OS information and control the Jarvis window. It does not expose PowerShell, Command Prompt, arbitrary shell commands, unrestricted file access, or silent system changes.

The website and the desktop client use the same Jarvis backend. A Windows installer does not create or train an AI model by itself. Model, image-generation, search, document and vision services must be configured on the server before those capabilities can be used.

## Data

WebView2 profile data is stored in the current Windows user's Local AppData folder under Jarvis/WebView2. The access code entered on the website remains in browser session storage. Provider API keys are not embedded into this application.