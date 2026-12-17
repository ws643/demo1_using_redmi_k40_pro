$ErrorActionPreference = 'Stop'

$projDir   = 'C:\Users\Charl\Desktop\05_Coursework\Sophomore_Fall\Feichu_Tech\nanotrack_v2_cpp_repro'
$modelSrc  = 'C:\Users\Charl\.gemini\antigravity\brain\b3c4ca22-9e74-4003-99fd-326c7ba24898\scratch\models'
$modelDst  = Join-Path $projDir 'models'
$buildDir  = Join-Path $projDir 'build'

New-Item -ItemType Directory -Force -Path $modelDst | Out-Null
Copy-Item (Join-Path $modelSrc 'nanotrack_backbone_sim.onnx') $modelDst -Force
Copy-Item (Join-Path $modelSrc 'nanotrack_head_sim.onnx') $modelDst -Force
Copy-Item (Join-Path $modelSrc 'object_tracking_vittrack_2023sep.onnx') $modelDst -Force

$rtRoot = 'C:\rtools45\x86_64-w64-mingw32.static.posix'
$env:PATH = "$rtRoot\bin;C:\rtools45\usr\bin;C:\Strawberry\c\bin;$env:PATH"

$cmakeExe = "$rtRoot\bin\cmake.exe"
$gxxExe   = "$rtRoot\bin\g++.exe"
$gccExe   = "$rtRoot\bin\gcc.exe"
$ninjaExe = (Get-Command ninja -ErrorAction SilentlyContinue).Source

& $cmakeExe -S $projDir -B $buildDir -G Ninja `
  "-DCMAKE_BUILD_TYPE=Release" `
  "-DCMAKE_MAKE_PROGRAM=$ninjaExe" `
  "-DCMAKE_C_COMPILER=$gccExe" `
  "-DCMAKE_CXX_COMPILER=$gxxExe" `
  "-DOpenCV_DIR=$rtRoot/lib/cmake/opencv4"

& $cmakeExe --build $buildDir --config Release

$exeOut = Join-Path $projDir 'nanotrack_v2_tracker.exe'
Copy-Item (Join-Path $buildDir 'nanotrack_v2_tracker.exe') $exeOut -Force
Write-Output "BUILT_EXE=$exeOut SIZE=$((Get-Item $exeOut).Length)"
