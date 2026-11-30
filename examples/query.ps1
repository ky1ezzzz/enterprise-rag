param(
    [Parameter(Mandatory = $true)]
    [string]$Question,
    [string]$BaseUrl = 'http://127.0.0.1:8001',
    [ValidateSet('bm25', 'dense', 'hybrid', 'hybrid_rerank')]
    [string]$Strategy = 'hybrid_rerank',
    [ValidateRange(1, 20)]
    [int]$TopK = 3
)

$json = @{
    query = $Question
    strategy = $Strategy
    top_k = $TopK
} | ConvertTo-Json -Compress

$response = Invoke-WebRequest -UseBasicParsing -Method Post `
    -Uri "$($BaseUrl.TrimEnd('/'))/query" `
    -ContentType 'application/json; charset=utf-8' `
    -Body ([System.Text.Encoding]::UTF8.GetBytes($json))

$text = [System.Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray())
$text | ConvertFrom-Json
