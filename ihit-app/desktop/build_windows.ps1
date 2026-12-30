param(
    [switch]$CpuOnly,
    [switch]$NoInstaller,
    [switch]$InstallDeps
)

# 说明：Windows PowerShell 5.1 会把原生命令写到 stderr 的普通进度/警告当作
# NativeCommandError；这里保持 Continue，并逐条检查 $LASTEXITCODE。
$ErrorActionPreference = "Continue"
$Desktop = $PSScriptRoot
$AppRoot = (Resolve-Path (Join-Path $Desktop "..")).Path
$VenvPy = Join-Path $Desktop ".build\win-venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $VenvPy) { $VenvPy } else { "python" }
$BuildRoot = Join-Path $Desktop ".build"
$DistPath = Join-Path $BuildRoot "dist-win"
$WorkPath = Join-Path $BuildRoot "pyi-win"
$ReleaseDir = Join-Path $AppRoot "release\windows"
$Version = "1.1.0"

if ($InstallDeps) {
    & $Python -m pip install --disable-pip-version-check -r (Join-Path $Desktop "requirements-runtime.txt")
    & $Python -m pip install --disable-pip-version-check -r (Join-Path $Desktop "requirements-build.txt")
    if (-not $CpuOnly) {
        & $Python -m pip install --disable-pip-version-check -r (Join-Path $Desktop "requirements-win-gpu.txt")
    }
}

if ($CpuOnly) {
    Write-Host "== CPU-only build (MediaPipe path) =="
    $env:IHIT_BUNDLE_GPU = "0"
    $Variant = "cpu"
} else {
    Write-Host "== GPU build (MediaPipe + LocoTrack/CUDA) =="
    $env:IHIT_BUNDLE_GPU = "1"
    $Variant = "gpu"
}

New-Item -ItemType Directory -Force -Path $BuildRoot, $ReleaseDir | Out-Null

Write-Host "== Run PyInstaller =="
& $Python -m PyInstaller --noconfirm --clean --log-level=INFO `
    --distpath $DistPath --workpath $WorkPath (Join-Path $Desktop "ihit.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

$AppDir = Join-Path $DistPath "iHIT"
$Exe = Join-Path $AppDir "iHIT.exe"
if (-not (Test-Path -LiteralPath $Exe)) { throw "Missing built executable: $Exe" }

$Files = Get-ChildItem -LiteralPath $AppDir -Recurse -File
$SizeMB = [math]::Round(($Files | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "Built: $Exe ($($Files.Count) files, $SizeMB MB, variant=$Variant)"

if (-not $NoInstaller) {
    $Iscc = $null
    $Cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($Cmd) { $Iscc = $Cmd.Source }
    if (-not $Iscc) {
        foreach ($p in @(
            "$env:LOCALAPPDATA\Programs\Inno Setup 7\ISCC.exe",
            "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
            "$env:ProgramFiles\Inno Setup 7\ISCC.exe",
            "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
            "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
            "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
        )) {
            if (Test-Path -LiteralPath $p) { $Iscc = $p; break }
        }
    }
    if ($Iscc) {
        Write-Host "== Build installer with Inno Setup =="
        & $Iscc (Join-Path $Desktop "installer_windows.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }
        $Setup = Join-Path $ReleaseDir "iHIT-$Version-windows-x64-setup.exe"
        if (Test-Path -LiteralPath $Setup) {
            Write-Host ("Installer: {0} ({1:N0} MB)" -f $Setup, ((Get-Item -LiteralPath $Setup).Length / 1MB))
        }
    } else {
        Write-Warning "Inno Setup (ISCC.exe) not found; skipped installer. Install it and rerun without -NoInstaller."
    }
}

$Info = @"
iHIT 交互三视图 $Version
Build time : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss K')
Variant    : $Variant
App folder : $AppDir
Files      : $($Files.Count)
Size       : $SizeMB MB
"@
Set-Content -LiteralPath (Join-Path $BuildRoot "BUILD_INFO_windows.txt") -Value $Info -Encoding UTF8
Write-Host $Info
