# Runs Robot Planner from this source tree in place of the installed service,
# so that small changes can be tried on the cell without building an installer.
#
# Run it yourself from an elevated PowerShell in the project root:
#
#   powershell -File tools\run_local_server.ps1
#
# What it does:
#   1. stops the installed service "RobotPlanner", which owns ports 8443, 9100 and 9101;
#   2. starts the server from this folder with the installed private Python
#      and the installed data directory, so the workstation, the commissioning
#      records, the TLS certificate and the command sequence stay the same;
#   3. when the server ends (Ctrl+C), starts the installed service again.
#
# The default engine is in-process: the Dora dataflow of the installed service
# starts its nodes from the installed copy and is not used here.
#
# The installed files under "C:\Program Files\Robot Planner" are not changed.
param(
    [string]$Installed = "C:\Program Files\Robot Planner",
    [string]$Data = "$env:ProgramData\RobotPlanner",
    [ValidateSet("in-process", "dora")][string]$Engine = "in-process",
    [switch]$NoServiceRestart
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $Installed "python\python.exe"
if (-not (Test-Path $python)) { throw "Installed Python runtime not found: $python" }
if (-not (Test-Path (Join-Path $root "frontend\dist\index.html"))) { throw "frontend\dist is missing" }

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this script from an elevated PowerShell: it stops and starts the RobotPlanner service."
}

$service = Get-Service -Name "RobotPlanner" -ErrorAction SilentlyContinue
if ($service -and $service.Status -ne "Stopped") {
    Write-Host "Stopping the installed service..."
    Stop-Service -Name "RobotPlanner"
    $service.WaitForStatus("Stopped", [TimeSpan]::FromSeconds(60))
}

# The camera runtime is looked up beside the package; point the source tree
# at the installed one.
$env:ROBOT_PLANNER_CAMERA_PYTHON = Join-Path $Installed "camera-runtime\python.exe"
# The development camera runtime of the source tree is preferred when it is
# present: it carries packages the installed one may not have yet (onnxruntime
# for AI vision, added 2026-10-15).
$sourceCamera = Join-Path $root ".venv-camera\Scripts\python.exe"
if (Test-Path $sourceCamera) {
    $env:ROBOT_PLANNER_CAMERA_PYTHON = $sourceCamera
}
# The Dora command line is installed beside the private Python.
$env:PATH = "$Installed;$env:PATH"

$version = & $python -c "import sys; sys.path.insert(0, r'$root'); import robot_planner; print(robot_planner.__version__)"
$commit = (git -C $root rev-parse --short HEAD)
$dirty = if (git -C $root status --porcelain) { " + uncommitted changes" } else { "" }
Write-Host "Robot Planner $version from source, commit $commit$dirty"
Write-Host "Data: $Data   Stop with Ctrl+C."

try {
    Push-Location $root
    # The private Python ignores the current directory and PYTHONPATH, so the
    # source tree is put first on sys.path explicitly.
    $bootstrap = "import sys; sys.path.insert(0, r'$root'); from robot_planner.__main__ import main; main()"
    & $python -c $bootstrap --host 0.0.0.0 --port 8443 --https --data $Data --frontend (Join-Path $root "frontend\dist") --engine $Engine
}
finally {
    Pop-Location
    if ($service -and -not $NoServiceRestart) {
        Write-Host "Starting the installed service again..."
        Start-Service -Name "RobotPlanner"
    }
}
