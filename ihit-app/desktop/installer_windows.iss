; iHIT Windows 安装包（Inno Setup 6）
; 构建前先运行 build_windows.ps1 生成 .build\dist-win\iHIT。
#define MyAppName "iHIT 交互三视图"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "iHIT Lab"
#define MyAppExeName "iHIT.exe"

[Setup]
AppId={{8A84D7FB-2479-4622-B5C4-209B3AA94093}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\iHIT
DefaultGroupName=iHIT
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\release\windows
OutputBaseFilename=iHIT-{#MyAppVersion}-windows-x64-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加图标:"; Flags: unchecked

[Files]
Source: ".build\dist-win\iHIT\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "启动 {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; 只删除安装目录内的运行时缓存；用户目录 %LOCALAPPDATA%\iHIT 中的片段库与结果默认保留。
Type: filesandordirs; Name: "{app}\cache"
