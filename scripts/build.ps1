# Build the PoC against the prebuilt b9460 DLLs in F:/llamacpp.
# Generates import libraries from the DLL export tables, then builds with
# Visual Studio 2022 BuildTools (not on PATH).
param(
    [string]$LlamaDir = "F:/llamacpp",
    [string]$LlamaSrc = "",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$vs = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$cmake = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found: $vcvars" }
if (-not (Test-Path $cmake)) { throw "cmake not found: $cmake" }
if ([string]::IsNullOrEmpty($LlamaSrc)) { $LlamaSrc = Join-Path $root "vendor/llama.cpp-b9460" }

New-Item -ItemType Directory -Force (Join-Path $root "build/importlibs") | Out-Null

function Make-ImportLib([string]$dllName) {
    $dll = Join-Path $LlamaDir "$dllName.dll"
    if (-not (Test-Path $dll)) { throw "missing DLL: $dll" }
    $exportsTxt = Join-Path $root "build/${dllName}_exports.txt"
    cmd /c "`"$vcvars`" >nul 2>&1 && dumpbin /exports `"$dll`"" > $exportsTxt
    $names = Get-Content $exportsTxt | ForEach-Object {
        if ($_ -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)\s*$') { $matches[1] }
    } | Where-Object { $_ -notmatch '^\?' }
    if (-not $names -or $names.Count -eq 0) { throw "no C exports found in $dll" }
    $def = Join-Path $root "build/importlibs/$dllName.def"
    "LIBRARY $dllName`nEXPORTS" | Set-Content $def -Encoding ascii
    $names | ForEach-Object { "    $_" } | Add-Content $def -Encoding ascii
    $lib = Join-Path $root "build/importlibs/$dllName.lib"
    cmd /c "`"$vcvars`" >nul 2>&1 && lib /nologo /def:`"$def`" /machine:x64 /out:`"$lib`"" | Out-Null
    if (-not (Test-Path $lib)) { throw "failed to create $lib" }
    Write-Host "import lib: $dllName ($($names.Count) exports)"
}

foreach ($d in @("llama", "ggml", "ggml-base")) { Make-ImportLib $d }

$buildDir = Join-Path $root "out/build"
if ($Clean -and (Test-Path $buildDir)) { Remove-Item -Recurse -Force $buildDir }

& $cmake -S $root -B $buildDir -G "Visual Studio 17 2022" -A x64 `
    -DLLAMA_SRC="$LlamaSrc" `
    -DLLAMA_LIB_DIR="$root/build/importlibs"
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

& $cmake --build $buildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }

$bin = Join-Path $buildDir "Release"
foreach ($d in @("llama.dll", "ggml.dll", "ggml-base.dll", "libomp140.x86_64.dll")) {
    $src = Join-Path $LlamaDir $d
    if (Test-Path $src) { Copy-Item -Force $src (Join-Path $bin $d) }
}
Write-Host "built: $(Join-Path $bin 'rtp_cli.exe')"
Write-Host "tests: $(Join-Path $bin 'rtp_tests.exe')"
