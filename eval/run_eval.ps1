# Build and run the RAG evaluation harness (needs Ollama running with
# nomic-embed-text and llama3.2).
#   .\eval\run_eval.ps1                                   full run, defaults
#   .\eval\run_eval.ps1 --no-generate                     retrieval only (fast)
#   .\eval\run_eval.ps1 --k 5 --out eval/results/k5.json  try a setting, save results
#   .\eval\run_eval.ps1 --help                            all options

$ErrorActionPreference = "Continue"   # native tools write warnings to stderr; check $LASTEXITCODE instead
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

New-Item -ItemType Directory -Force build | Out-Null

if (-not (Test-Path sqlite3.o)) {
    Write-Host "Compiling SQLite (one time)..."
    gcc -c third_party/sqlite/sqlite3.c -O2 -o sqlite3.o
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$sources = @(Get-ChildItem src/*.cpp | ForEach-Object { $_.FullName }) + (Resolve-Path eval/rag_eval.cpp).Path

Write-Host "Building rag_eval..."
g++ -std=c++17 -O2 -Wall $sources sqlite3.o -Iinclude -Ieval -Ithird_party -Ithird_party/sqlite -o build/rag_eval.exe -lws2_32
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.\build\rag_eval.exe @args
exit $LASTEXITCODE
