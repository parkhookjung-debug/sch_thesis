$ErrorActionPreference='Stop'
$taskPython='C:\Users\parkh\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$taskInventory=Join-Path $PSScriptRoot 'output\paper_submission_v2\docx_page_inventory.json'
for($taskPass=1;$taskPass -le 4;$taskPass++){
    & (Join-Path $PSScriptRoot 'render_submission_v2_hwp.ps1')
    $taskPrevious=Get-Content -LiteralPath $taskInventory -Raw
    $taskNew=& $taskPython (Join-Path $PSScriptRoot 'pdf_toc_submission_v2.py') pages (Join-Path $PSScriptRoot 'tmp\submission_v2_docx_qa\paper_submission_v2_docx_render.pdf') (Join-Path $PSScriptRoot 'output\paper_submission_v2\paper_submission_v2.md') 90
    if($LASTEXITCODE -ne 0){throw 'Heading inventory failed'}
    $taskResult=$taskNew | ConvertFrom-Json
    if($taskResult.missing.Count -ne 0){throw 'Missing Word headings'}
    if(($taskNew.Trim()) -eq ($taskPrevious.Trim())){Write-Output "DOCX pagination stable: $($taskResult.count) pages";break}
    if($taskPass -eq 4){throw 'DOCX pagination did not converge'}
    Set-Content -LiteralPath $taskInventory -Value $taskNew -Encoding utf8
    & $taskPython (Join-Path $PSScriptRoot 'revise_submission_v2_20261103.py')
    if($LASTEXITCODE -ne 0){throw 'DOCX build failed'}
}
