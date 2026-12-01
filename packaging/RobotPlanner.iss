#ifndef PayloadDir
  #error PayloadDir must point to a verified offline payload
#endif
[Setup]
AppId={{06FF724A-571C-47FC-A66B-6B3DA384149B}
AppName=Robot Planner
AppVersion=0.6.1
DefaultDirName={autopf}\Robot Planner
DefaultGroupName=Robot Planner
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=RobotPlanner-0.6.1-Windows-x64
Compression=lzma2
SolidCompression=yes
UninstallDisplayIcon={app}\RobotPlanner.exe
CloseApplications=no

[Dirs]
Name: "{commonappdata}\RobotPlanner"; Permissions: users-readexec; Flags: uninsneveruninstall

[InstallDelete]
Type: filesandordirs; Name: "{app}\frontend\dist"
; Voice control was removed in 2026-11 (T-111); clear what older installs left.
Type: filesandordirs; Name: "{app}\voice-runtime"
Type: filesandordirs; Name: "{app}\voice-model"
Type: files; Name: "{app}\voice-runtime.json"
Type: files; Name: "{app}\requirements-voice-lock.txt"
Type: files; Name: "{app}\robot_planner\voice.py"
Type: files; Name: "{app}\robot_planner\voice_worker.py"

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Excludes: "optional\*"; Flags: recursesubdirs createallsubdirs ignoreversion restartreplace
#if FileExists(AddBackslash(PayloadDir) + "optional\FoxgloveInstaller.exe")
Source: "{#PayloadDir}\optional\FoxgloveInstaller.exe"; DestDir: "{app}\optional"; Components: foxglove; Flags: ignoreversion
#endif

[Components]
#if FileExists(AddBackslash(PayloadDir) + "optional\FoxgloveInstaller.exe")
Name: "foxglove"; Description: "Install the separately supplied official Foxglove Desktop package"; Flags: dontinheritcheck
#endif

[Icons]
Name: "{group}\Robot Planner in browser"; Filename: "https://localhost:8443"
Name: "{group}\Robot Planner app window"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m robot_planner.tray --open-window"; WorkingDir: "{app}"

[Registry]
Root: HKLM; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "RobotPlannerTray"; ValueData: """{app}\python\pythonw.exe"" -m robot_planner.tray"; Flags: uninsdeletevalue

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m robot_planner.tray"; WorkingDir: "{app}"; Description: "Start Robot Planner tray icon"; Flags: nowait runasoriginaluser
#if FileExists(AddBackslash(PayloadDir) + "optional\FoxgloveInstaller.exe")
Filename: "{app}\optional\FoxgloveInstaller.exe"; Description: "Open the official Foxglove Desktop installer"; Components: foxglove; Flags: waituntilterminated
#endif

[Tasks]
Name: "lan"; Description: "Allow HTTPS, ESTUN sockets, and Foxglove on the private local subnet"

[UninstallRun]
Filename: "{app}\RobotPlanner.exe"; Parameters: "stop"; Flags: runhidden waituntilterminated; RunOnceId: "StopRobotPlanner"
Filename: "{app}\RobotPlanner.exe"; Parameters: "uninstall"; Flags: runhidden waituntilterminated; RunOnceId: "UninstallRobotPlanner"
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Robot Planner HTTPS LAN"""; Flags: runhidden waituntilterminated; RunOnceId: "RemoveRobotPlannerFirewall"
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Robot Planner ESTUN Commands"""; Flags: runhidden waituntilterminated; RunOnceId: "RemoveRobotPlannerCommandFirewall"
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Robot Planner ESTUN Telemetry"""; Flags: runhidden waituntilterminated; RunOnceId: "RemoveRobotPlannerTelemetryFirewall"
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Robot Planner Foxglove LAN"""; Flags: runhidden waituntilterminated; RunOnceId: "RemoveRobotPlannerFoxgloveFirewall"

[Code]
procedure RunRequired(FileName, Parameters, WorkingDir: String);
var ExitCode: Integer;
begin
  if not Exec(FileName, Parameters, WorkingDir, SW_HIDE, ewWaitUntilTerminated, ExitCode) or (ExitCode <> 0) then
    RaiseException('Robot Planner installation command failed: ' + FileName);
end;

function StopInstalledProcesses(): Boolean;
var ExitCode: Integer;
    PowerShellPath, Command: String;
begin
  PowerShellPath := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
  Command := '$root=[IO.Path]::GetFullPath(''' + AddBackslash(ExpandConstant('{app}')) + '''); ' +
    'Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and ' +
    '[IO.Path]::GetFullPath($_.ExecutablePath).StartsWith($root,[StringComparison]::OrdinalIgnoreCase) } | ' +
    'ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }';
  Result := Exec(PowerShellPath,
    '-NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "' + Command + '"',
    '', SW_HIDE, ewWaitUntilTerminated, ExitCode) and (ExitCode = 0);
  if Result then
    Sleep(3000);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var ExitCode: Integer;
begin
  if CurStep = ssPostInstall then begin
    RunRequired(ExpandConstant('{sys}\icacls.exe'), '"' + ExpandConstant('{commonappdata}\RobotPlanner') + '" /grant *S-1-5-19:(OI)(CI)M', '');
    RunRequired(ExpandConstant('{app}\RobotPlanner.exe'), 'install', ExpandConstant('{app}'));
    Exec(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall delete rule name="Robot Planner HTTPS LAN"', '', SW_HIDE, ewWaitUntilTerminated, ExitCode);
    Exec(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall delete rule name="Robot Planner ESTUN Commands"', '', SW_HIDE, ewWaitUntilTerminated, ExitCode);
    Exec(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall delete rule name="Robot Planner ESTUN Telemetry"', '', SW_HIDE, ewWaitUntilTerminated, ExitCode);
    Exec(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall delete rule name="Robot Planner Foxglove LAN"', '', SW_HIDE, ewWaitUntilTerminated, ExitCode);
    if WizardIsTaskSelected('lan') then
      RunRequired(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall add rule name="Robot Planner HTTPS LAN" dir=in action=allow protocol=TCP localport=8443 profile=private remoteip=localsubnet program="' + ExpandConstant('{app}\python\python.exe') + '"', '');
    if WizardIsTaskSelected('lan') then
      RunRequired(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall add rule name="Robot Planner ESTUN Commands" dir=in action=allow protocol=TCP localport=9100 profile=private remoteip=localsubnet program="' + ExpandConstant('{app}\python\python.exe') + '"', '');
    if WizardIsTaskSelected('lan') then
      RunRequired(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall add rule name="Robot Planner ESTUN Telemetry" dir=in action=allow protocol=TCP localport=9101 profile=private remoteip=localsubnet program="' + ExpandConstant('{app}\python\python.exe') + '"', '');
    if WizardIsTaskSelected('lan') then
      RunRequired(ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall add rule name="Robot Planner Foxglove LAN" dir=in action=allow protocol=TCP localport=8765 profile=private remoteip=localsubnet program="' + ExpandConstant('{app}\python\python.exe') + '"', '');
    RunRequired(ExpandConstant('{app}\python\python.exe'), '-m robot_planner.tls_setup --data "' + ExpandConstant('{commonappdata}\RobotPlanner') + '"', ExpandConstant('{app}'));
    RunRequired(ExpandConstant('{sys}\certutil.exe'), '-addstore -f Root "' + ExpandConstant('{commonappdata}\RobotPlanner\tls\robot-planner-ca.crt') + '"', '');
    RunRequired(ExpandConstant('{app}\python\python.exe'), '-m robot_planner.maintenance --finish --data "' + ExpandConstant('{commonappdata}\RobotPlanner') + '"', ExpandConstant('{app}'));
    RunRequired(ExpandConstant('{app}\RobotPlanner.exe'), 'start', ExpandConstant('{app}'));
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var ExitCode, QueryExitCode: Integer;
begin
  Result := '';
  if FileExists(ExpandConstant('{app}\python\python.exe')) then begin
    if not Exec(ExpandConstant('{app}\python\python.exe'),
      '-m robot_planner.maintenance --data "' + ExpandConstant('{commonappdata}\RobotPlanner') + '"',
      ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, ExitCode) or (ExitCode <> 0) then begin
      Result := 'Finish or reconcile the current task before updating. Database backup must succeed.';
      exit;
    end;
    Exec(ExpandConstant('{sys}\sc.exe'), 'query RobotPlanner', '', SW_HIDE, ewWaitUntilTerminated, QueryExitCode);
    if QueryExitCode = 0 then begin
      if not Exec(ExpandConstant('{app}\RobotPlanner.exe'), 'stop', '', SW_HIDE, ewWaitUntilTerminated, ExitCode) or (ExitCode <> 0) then begin
        Result := 'Could not stop Robot Planner safely.';
        exit;
      end;
      if not Exec(ExpandConstant('{app}\RobotPlanner.exe'), 'uninstall', '', SW_HIDE, ewWaitUntilTerminated, ExitCode) or (ExitCode <> 0) then
        Result := 'Could not update the service registration.';
    end;
    if (Result = '') and not StopInstalledProcesses() then
      Result := 'Could not stop Robot Planner background processes safely.';
  end;
end;
