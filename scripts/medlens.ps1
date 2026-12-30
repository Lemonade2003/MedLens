[CmdletBinding()]
param(
    [ValidateSet('setup','load','view','check','test','lint','chunk','chunk-check','clean','clean-check',
        'vector','vector-check','vector-view','vector-query','tokenize','token-check',
        'bm25','bm25-check','bm25-view','bm25-query','llm-check','query-build','query-search',
        'query-rrf','query-rerank','ask','replay')]
    [string]$Action = 'load',
    [ValidateSet('cpu','directml')]
    [string]$Provider = 'directml',
    [string]$Query,
    [switch]$NoExpand,
    [switch]$Compress,
    [ValidateRange(1,100)][int]$TopK = 5,
    [switch]$Offline,
    [ValidateRange(0.0,1.0)][double]$MmrLambda,
    [ValidateRange(1,100)][int]$RecallK,
    [ValidateRange(1,200)][int]$FusionK,
    [ValidateRange(0,2147483647)][int]$RrfC = 60
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $project '.tmp'
$settings = @{
    UV_CACHE_DIR = Join-Path $cache 'uv'
    UV_PYTHON_INSTALL_DIR = Join-Path $project '.uv-python'
    UV_PROJECT_ENVIRONMENT = Join-Path $project '.venv'
    TEMP = $cache
    TMP = $cache
    NLTK_DATA = Join-Path $cache 'nltk'
    PYTHONUTF8 = '1'
    AUTO_DOWNLOAD_NLTK = 'false'
}
$before = @{}
Push-Location -LiteralPath $project
try {
    New-Item -Path $cache -ItemType Directory -Force | Out-Null
    foreach ($key in $settings.Keys) {
        $before[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key,$settings[$key],'Process')
    }
    if ($Offline -and $Action -eq 'llm-check') { throw 'llm-check needs a network request.' }
    if ($PSBoundParameters.ContainsKey('FusionK') -and $Action -ne 'query-rerank') {
        throw 'Only query-rerank accepts -FusionK. Use -TopK for query-rrf.'
    }
    if (($PSBoundParameters.ContainsKey('RecallK') -or $PSBoundParameters.ContainsKey('RrfC')) -and
        $Action -notin 'query-rrf','query-rerank') { throw 'Use query-rrf or query-rerank.' }
    if ($PSBoundParameters.ContainsKey('MmrLambda') -and $Action -ne 'ask') { throw 'Only ask accepts -MmrLambda.' }
    if ($Compress -and $Action -ne 'ask') { throw 'Only ask accepts -Compress.' }
    switch ($Action) {
        'setup' { uv sync --locked --system-certs }
        'replay' { uv run --locked --offline python -m medlens.replay }
        'load'  { uv run --locked --offline python -m medlens.loading }
        'view'  { uv run --locked --offline python -m medlens.loading --view }
        'check' { uv run --locked --offline python -m medlens.loading --check }
        'clean'       { uv run --locked --offline python -m medlens.cleaning }
        'clean-check' { uv run --locked --offline python -m medlens.cleaning --check }
        'chunk'       { uv run --locked --offline python -m medlens.chunking }
        'chunk-check' { uv run --locked --offline python -m medlens.chunking --check }
        'vector'       { uv run --locked --offline python -u -m medlens.vectorstore build --provider $Provider }
        'vector-check' { uv run --locked --offline python -m medlens.vectorstore check }
        'vector-view'  { uv run --locked --offline python -m medlens.vectorstore view }
        'vector-query' {
            if ([string]::IsNullOrWhiteSpace($Query)) { throw 'Supply -Query with a nonempty question.' }
            uv run --locked --offline python -m medlens.vectorstore query -k $TopK -- $Query
        }
        'tokenize'     {
            if ([string]::IsNullOrWhiteSpace($Query)) { throw 'Supply -Query with a nonempty question.' }
            uv run --locked --offline python -m medlens.retrieval -- $Query
        }
        'token-check'  { uv run --locked --offline python -m medlens.retrieval --check }
        'bm25'       { uv run --locked --offline python -u -m medlens.retrieval.cli build }
        'bm25-check' { uv run --locked --offline python -m medlens.retrieval.cli check }
        'bm25-view'  { uv run --locked --offline python -u -m medlens.retrieval.cli view }
        'bm25-query' {
            if ([string]::IsNullOrWhiteSpace($Query)) { throw 'Supply -Query with a nonempty question.' }
            $n = if ($PSBoundParameters.ContainsKey('TopK')) { $TopK } else { 10 }
            uv run --locked --offline python -m medlens.retrieval.cli query -k $n -- $Query
        }
        'llm-check' { uv run --locked --offline python -m medlens.retrieval.query_cli check }
        { $_ -in 'query-build','query-search','query-rrf','query-rerank' } {
            if ([string]::IsNullOrWhiteSpace($Query)) { throw 'Supply -Query with a nonempty question.' }
            $queryArgs = @($Action.Substring(6))
            if ($Action -ne 'query-build' -and $PSBoundParameters.ContainsKey('TopK')) {
                $queryArgs += @('-k', $TopK)
            }
            if ($Action -in 'query-rrf','query-rerank') {
                $queryArgs += @('--rrf-c', $RrfC)
                if ($PSBoundParameters.ContainsKey('RecallK')) { $queryArgs += @('--recall-k', $RecallK) }
                if ($PSBoundParameters.ContainsKey('FusionK')) { $queryArgs += @('--fusion-k', $FusionK) }
            }
            if ($Offline) { $queryArgs += '--offline' }
            if ($NoExpand) { $queryArgs += '--no-expand' }
            uv run --locked --offline python -m medlens.retrieval.query_cli @queryArgs -- $Query
        }
        'ask' {
            if ([string]::IsNullOrWhiteSpace($Query)) { throw 'Supply a public question with -Query.' }
            if ($Offline) { throw 'Use python -m medlens.qa show P16 for offline examples.' }
            if ($NoExpand -or $PSBoundParameters.ContainsKey('TopK')) { throw 'ask uses fixed retrieval settings.' }
            Write-Warning 'This sends data to the configured endpoint. Public questions only. Never submit personal records.'
            $mmrArgs = @()
            if ($Compress) { $mmrArgs += '--compress' }
            if ($PSBoundParameters.ContainsKey('MmrLambda')) {
                $mmrArgs += @('--mmr-lambda', $MmrLambda.ToString([Globalization.CultureInfo]::InvariantCulture))
            }
            uv run --locked --offline python -u -m medlens.qa ask --online @mmrArgs -- $Query
        }
        'test'  { uv run --locked --offline python -m unittest discover -s tests -v }
        'lint'  { uv run --locked --offline ruff check medlens scripts tests }
    }
    if ($LASTEXITCODE -ne 0) { throw "uv $Action failed ($LASTEXITCODE)" }
} finally {
    foreach ($key in $before.Keys) {
        [Environment]::SetEnvironmentVariable($key,$before[$key],'Process')
    }
    Pop-Location
}
