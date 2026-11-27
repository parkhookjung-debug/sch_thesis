param(
    [string]$InputPath = 'C:\Users\parkh\Documents\ChatGPT\주짓수 논문\output\paper_submission_v2\paper_submission_v2.docx',
    [string]$OutputPath = 'C:\Users\parkh\Documents\ChatGPT\주짓수 논문\tmp\submission_v2_docx_qa\paper_submission_v2_docx_render.pdf'
)
$ErrorActionPreference = 'Stop'
$app = $null
$document = $null
$taskOutputDirectory = Split-Path -Parent $OutputPath
[System.IO.Directory]::CreateDirectory($taskOutputDirectory) | Out-Null
try {
    $app = New-Object -ComObject Hword.Application
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $document = $app.Documents.Open($InputPath, $false, $true, $false)
    if ($null -eq $document) { throw 'Native document open failed' }
    $document.SaveAs([ref]$OutputPath, [ref]17)
    if (-not (Test-Path -LiteralPath $OutputPath)) { throw 'Native PDF export did not create output' }
    Get-Item -LiteralPath $OutputPath | Select-Object FullName,Length
} finally {
    if ($null -ne $document) { $document.Close(0) }
    if ($null -ne $app) { $app.Quit(0) }
}
