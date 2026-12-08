#define AppName "Jarvis.pro v65.1"
#define AppVersion "65.1.0"
#define AppPublisher "Jarvis.pro"
#define AppExeName "Jarvis.Desktop.exe"

[Setup]
AppId={{8F9D89B9-7D44-4C2B-9871-0B9BC6E2FDD0}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\Jarvis
DefaultGroupName=Jarvis.pro v65.1
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\artifacts
OutputBaseFilename=Jarvis-Setup-x64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExeName}
CloseApplications=yes
RestartIfNeededByRun=no

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные ярлыки:"; Flags: unchecked

[Files]
Source: "..\publish\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "WebView2Bootstrapper.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall; Check: not HasWebView2

[Icons]
Name: "{group}\Jarvis"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\Jarvis"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{tmp}\WebView2Bootstrapper.exe"; Parameters: "/silent /install"; StatusMsg: "Проверка и установка Microsoft WebView2 Runtime…"; Flags: runhidden waituntilterminated; Check: not HasWebView2
Filename: "{app}\{#AppExeName}"; Description: "Запустить Jarvis"; Flags: postinstall nowait skipifsilent

[Code]
function HasWebView2(): Boolean;
var
  Version: string;
  KeyPath: string;
begin
  KeyPath := 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  Result := RegQueryStringValue(HKLM64, KeyPath, 'pv', Version);
  if Result then Result := (Version <> '') and (Version <> '0.0.0.0');
  if not Result then
  begin
    KeyPath := 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
    Result := RegQueryStringValue(HKCU, KeyPath, 'pv', Version);
    if Result then Result := (Version <> '') and (Version <> '0.0.0.0');
  end;
end;