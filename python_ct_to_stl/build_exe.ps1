<#
.SYNOPSIS
    Build a standalone Windows executable for the bone CT -> binary STL converter.

.DESCRIPTION
    Freezes launcher.py (which wraps bone_to_stl.py) into a single self-contained
    BoneToSTL.exe with PyInstaller. The executable keeps the full CLI and opens a
    small window when double-clicked without arguments.

.PARAMETER Clean
    Delete previous build output before freezing.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\build_exe.ps1 -Clean
#>
[CmdletBinding()]
param(
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$dist = Join-Path $root 'dist'
$work = Join-Path $root 'build'
$icon = Join-Path $root 'assets\app.ico'

if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment not found: $python. Create it with 'python -m venv .venv' and install requirements.txt."
}

& $python -m PyInstaller --version *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing PyInstaller into .venv ...'
    & $python -m pip install --upgrade pyinstaller
    if ($LASTEXITCODE -ne 0) { throw 'Could not install PyInstaller.' }
}

if ($Clean) {
    foreach ($path in @($dist, $work)) {
        if (Test-Path -LiteralPath $path) {
            Write-Host "Removing $path"
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
}

$arguments = @(
    '-m', 'PyInstaller',
    '--noconfirm',
    '--clean',
    '--onefile',
    '--console',
    '--name', 'BoneToSTL',
    '--distpath', $dist,
    '--workpath', (Join-Path $work 'work'),
    '--specpath', $work,
    '--collect-submodules', 'skimage',
    '--collect-submodules', 'trimesh',
    '--collect-submodules', 'nibabel',
    '--collect-submodules', 'tifffile',
    '--collect-all', 'imagecodecs',
    '--hidden-import', 'lazy_loader',
    '--exclude-module', 'matplotlib',
    '--exclude-module', 'PyQt5',
    '--exclude-module', 'PySide6',
    (Join-Path $root 'launcher.py')
)

if (Test-Path -LiteralPath $icon) {
    $arguments = $arguments[0..($arguments.Count - 2)] + @('--icon', $icon, $arguments[-1])
}

Write-Host 'Freezing BoneToSTL.exe ...'
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }

$exe = Join-Path $dist 'BoneToSTL.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "Executable not produced: $exe" }

$rootExe = Join-Path $root 'BoneToSTL.exe'
Copy-Item -LiteralPath $exe -Destination $rootExe -Force

$size = [math]::Round((Get-Item -LiteralPath $exe).Length / 1MB, 1)
Write-Host ''
Write-Host "Built: $exe ($size MB)"
Write-Host "Copied to: $rootExe"
Write-Host 'Smoke test:'
& $exe --version
if ($LASTEXITCODE -ne 0) { throw 'The executable failed its version check.' }
Write-Host 'OK'