# Build and run the VectorForge test suite.
#   .\tests\run_tests.ps1             build + run all tests
#   .\tests\run_tests.ps1 storage     run only tests whose name contains "storage"

$ErrorActionPreference = "Continue"   # native tools write warnings to stderr; check $LASTEXITCODE instead
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

New-Item -ItemType Directory -Force build | Out-Null

if (-not (Test-Path sqlite3.o)) {
    Write-Host "Compiling SQLite (one time)..."
    gcc -c third_party/sqlite/sqlite3.c -O2 -o sqlite3.o
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$sources = @(Get-ChildItem tests/*.cpp, src/*.cpp | ForEach-Object { $_.FullName })

Write-Host "Building tests..."
g++ -std=c++17 -O1 -Wall $sources sqlite3.o -Iinclude -Ieval -Ithird_party -Ithird_party/sqlite -Itests -o build/vf_tests.exe -lws2_32
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.\build\vf_tests.exe @args
exit $LASTEXITCODE
