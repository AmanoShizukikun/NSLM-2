# Build the Android APK.  (ASCII-only on purpose: Windows PowerShell 5.1 reads BOM-less scripts as cp950.)
#
#   .\scripts\build-apk.ps1                      # debug APK, arm64 + x86_64 (x86_64 is for the emulator)
#   .\scripts\build-apk.ps1 -Targets aarch64     # phone only
#   .\scripts\build-apk.ps1 -Release             # release build (needs a signing config, see README)
#
# Why not just `npx tauri android build`?  On Windows the Tauri CLI links the compiled library into the Android
# project with a symbolic link, which needs Windows "Developer Mode".  When symlinks are allowed this script simply
# runs the Tauri CLI.  When they are not, it lets the Tauri CLI compile the Rust library (that part works; only the
# link step fails), copies the library into jniLibs itself, and runs Gradle with the Rust tasks skipped.
param(
  [string[]]$Targets = @("aarch64", "x86_64"),
  [switch]$Release
)
$ErrorActionPreference = "Stop"
$app = Split-Path $PSScriptRoot -Parent
Set-Location $app

$map = @{
  "aarch64" = @{ triple = "aarch64-linux-android";   abi = "arm64-v8a";   arch = "arm64"  }
  "armv7"   = @{ triple = "armv7-linux-androideabi"; abi = "armeabi-v7a"; arch = "arm"    }
  "i686"    = @{ triple = "i686-linux-android";      abi = "x86";         arch = "x86"    }
  "x86_64"  = @{ triple = "x86_64-linux-android";    abi = "x86_64";      arch = "x86_64" }
}
foreach ($t in $Targets) { if (-not $map.ContainsKey($t)) { throw "unknown target '$t' (use: $($map.Keys -join ', '))" } }
foreach ($v in "JAVA_HOME", "ANDROID_HOME", "NDK_HOME") {
  if (-not (Test-Path "env:$v")) { throw "$v is not set (see README: toolchain)" }
}
$profile_ = if ($Release) { "release" } else { "debug" }
$tauriArgs = @("tauri", "android", "build", "--apk")
if (-not $Release) { $tauriArgs += "--debug" }

function Test-Symlink {
  $dir = Join-Path ([IO.Path]::GetTempPath()) ("nslm-symlink-test-" + [Guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory $dir | Out-Null
  try {
    Set-Content (Join-Path $dir "a") "x"
    New-Item -ItemType SymbolicLink -Path (Join-Path $dir "b") -Target (Join-Path $dir "a") -ErrorAction Stop | Out-Null
    return $true
  } catch { return $false } finally { Remove-Item $dir -Recurse -Force -ErrorAction SilentlyContinue }
}

$apkDir = Join-Path $app "src-tauri\gen\android\app\build\outputs\apk\universal\$profile_"
if (Test-Symlink) {
  Write-Host "symlinks allowed: running the Tauri CLI directly"
  & npx @tauriArgs --target @Targets
  if ($LASTEXITCODE -ne 0) { throw "tauri android build failed" }
} else {
  Write-Host "symlinks not allowed (Developer Mode is off): compiling with the Tauri CLI, copying the libraries, then Gradle"
  $meta = (& cargo metadata --format-version 1 --no-deps | ConvertFrom-Json)
  $targetDir = $meta.target_directory
  $started = Get-Date
  foreach ($t in $Targets) {
    $m = $map[$t]
    $so = Join-Path $targetDir "$($m.triple)\$profile_\libnslm_app_lib.so"
    $jni = Join-Path $app "src-tauri\gen\android\app\src\main\jniLibs\$($m.abi)"
    # a leftover copy would make the CLI's "remove then symlink" step delete nothing useful; start clean
    Remove-Item (Join-Path $jni "libnslm_app_lib.so") -Force -ErrorAction SilentlyContinue
    Write-Host "== compiling $($m.triple) ($profile_)"
    $log = Join-Path $targetDir "tauri-android-$t.log"
    # cmd /c so that the CLI's stderr does not become PowerShell errors
    cmd /c "npx $($tauriArgs -join ' ') --target $t > `"$log`" 2>&1"
    if ($LASTEXITCODE -eq 0) { Write-Host "   (the CLI finished by itself)"; continue }
    $text = Get-Content $log -Raw
    if (($text -notmatch "symbolic link") -or -not (Test-Path $so) -or ((Get-Item $so).LastWriteTime -lt $started.AddMinutes(-1) -and $text -match "error(\[|:)")) {
      Get-Content $log -Tail 40
      throw "compiling $t failed (full log: $log)"
    }
    New-Item -ItemType Directory -Force $jni | Out-Null
    Copy-Item $so $jni -Force
    Write-Host ("   copied {0} ({1:N1} MB) -> jniLibs\{2}" -f (Split-Path $so -Leaf), ((Get-Item $so).Length / 1MB), $m.abi)
  }
  $abis = ($Targets | ForEach-Object { $map[$_].abi }) -join ","
  $archs = ($Targets | ForEach-Object { $map[$_].arch }) -join ","
  $cap = (Get-Culture).TextInfo
  $gradleArgs = @("assembleUniversal$($cap.ToTitleCase($profile_))", "-PabiList=$abis", "-ParchList=$archs", "-PtargetList=$($Targets -join ',')", "--console=plain")
  foreach ($t in $Targets) {
    $a = $map[$t].arch
    $gradleArgs += @("-x", ("rustBuild" + $a.Substring(0, 1).ToUpper() + $a.Substring(1) + $cap.ToTitleCase($profile_)))
  }
  # Gradle repackages an existing APK in place and leaves the replaced libraries as dead space
  # (a 60 MB APK stayed at 311 MB after the libraries shrank), so always start from no APK.
  Remove-Item (Join-Path $apkDir "*.apk") -Force -ErrorAction SilentlyContinue
  Write-Host "== gradle $($gradleArgs -join ' ')"
  Push-Location (Join-Path $app "src-tauri\gen\android")
  try {
    & .\gradlew.bat @gradleArgs
    if ($LASTEXITCODE -ne 0) { throw "gradle failed" }
  } finally { Pop-Location }
}
Get-ChildItem $apkDir -Filter *.apk | ForEach-Object { Write-Host ("APK: {0} ({1:N1} MB)" -f $_.FullName, ($_.Length / 1MB)) }
