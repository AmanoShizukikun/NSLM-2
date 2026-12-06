param(
  [string]$Out = "",
  [string]$Work = "",
  [string]$Tag = "b12986",
  [switch]$NoVulkan,
  [int]$Jobs = 0
)
$ErrorActionPreference = "Stop"
$app = Split-Path $PSScriptRoot -Parent
$patch = Join-Path $app "llama\nslm.patch"
if (-not $Work) { $Work = Join-Path $app "target\llama" }
if (-not $Out) { $Out = Join-Path $Work "dist" }
$src = Join-Path $Work "llama.cpp-$Tag"
$build = Join-Path $Work "build-$Tag"

function Enter-DevShell {
  if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return }
  $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path $vswhere)) { throw "MSVC not found: run from a Developer PowerShell or install Visual Studio (see README: toolchain)" }
  $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if (-not $vs) { throw "Visual Studio has no C++ build tools (workload: Desktop development with C++)" }
  Import-Module (Join-Path $vs "Common7\Tools\Microsoft.VisualStudio.DevShell.dll")
  Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
}

Enter-DevShell
foreach ($tool in "git", "cmake", "ninja") {
  if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not on PATH" }
}
if (-not $NoVulkan -and -not $env:VULKAN_SDK) { throw "VULKAN_SDK is not set: install the Vulkan SDK or pass -NoVulkan (CPU only)" }

New-Item -ItemType Directory -Force $Work | Out-Null
if (-not (Test-Path $src)) {
  Write-Host "== cloning llama.cpp $Tag"
  git clone -c core.longpaths=true --quiet --depth 1 --branch $Tag https://github.com/ggml-org/llama.cpp $src
  if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
}
Push-Location $src
try {
  $applied = & { $ErrorActionPreference = "Continue"; git apply --reverse --check $patch 2>&1 | Out-Null; $LASTEXITCODE -eq 0 }
  if ($applied) {
    Write-Host "== nslm.patch already applied"
  } else {
    git apply --check $patch
    if ($LASTEXITCODE -ne 0) { throw "nslm.patch does not apply to $src (delete the folder to start over)" }
    git apply $patch
    Write-Host "== applied nslm.patch"
  }
} finally { Pop-Location }

$cmakeArgs = @(
  "-S", $src, "-B", $build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
  "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON", "-DGGML_NATIVE=OFF",
  "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_OPENSSL=OFF",
  "-DGGML_VULKAN=$(if ($NoVulkan) { 'OFF' } else { 'ON' })"
)
Write-Host "== cmake configure"
cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
$buildArgs = @("--build", $build, "--target", "nslm-llama")
if ($Jobs -gt 0) { $buildArgs += @("-j", "$Jobs") }
Write-Host "== cmake --build (nslm-llama and the ggml backends)"
cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw "build failed" }

$bin = Join-Path $build "bin"
New-Item -ItemType Directory -Force $Out | Out-Null
$dlls = @("nslm-llama.dll", "llama.dll", "ggml.dll", "ggml-base.dll") + (Get-ChildItem $bin -Filter "ggml-cpu-*.dll" | ForEach-Object Name)
if (-not $NoVulkan) { $dlls += "ggml-vulkan.dll" }
foreach ($d in $dlls) {
  $f = Join-Path $bin $d
  if (-not (Test-Path $f)) { throw "missing $d in $bin" }
  Copy-Item $f $Out -Force
}
Copy-Item (Join-Path $src "LICENSE") (Join-Path $Out "LICENSE-llama.cpp.txt") -Force
$total = ($dlls | ForEach-Object { (Get-Item (Join-Path $Out $_)).Length } | Measure-Object -Sum).Sum
Write-Host ("{0} DLLs ({1:N1} MB) -> {2}" -f $dlls.Count, ($total / 1MB), $Out)
Write-Host "put them next to nslm-app.exe, or point NSLM_LLAMA_DIR at that folder"
