param([string]$InputPath, [string]$OutputPath)
# Print a .docx to PDF with Hancom Hanword (installed Hancom Office, same route as the v5 check). Read-only open.
$ErrorActionPreference = 'Stop'
$app = $null; $document = $null
[System.IO.Directory]::CreateDirectory((Split-Path -Parent $OutputPath)) | Out-Null
try {
    $app = New-Object -ComObject Hword.Application
    $app.Visible = $false; $app.DisplayAlerts = 0
    $document = $app.Documents.Open($InputPath, $false, $true, $false)
    if ($null -eq $document) { throw 'open failed' }
    $document.SaveAs([ref]$OutputPath, [ref]17)
    if (-not (Test-Path -LiteralPath $OutputPath)) { throw 'no pdf' }
    (Get-Item -LiteralPath $OutputPath).Length
} finally {
    if ($null -ne $document) { $document.Close(0) }
    if ($null -ne $app) { $app.Quit(0) }
}
