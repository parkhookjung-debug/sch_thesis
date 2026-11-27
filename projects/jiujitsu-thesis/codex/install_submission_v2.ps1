$ErrorActionPreference='Stop'
$taskSourceRoot=Join-Path $PSScriptRoot 'output\paper_submission_v2'
$taskDestinationRoot='D:\Assign\JIUJITSU\docs'
$taskFiles=@('paper_submission_v2.md','paper_submission_v2.docx','paper_submission_v2.pdf','paper_submission_v2.html')
$taskExtras=@{
 '수정내역_20261103.md'='paper_submission_v2_changes.md'
 'submission_v2_changes.diff'='paper_submission_v2_changes.diff'
 'revision_manifest.json'='paper_submission_v2_manifest.json'
 'validation_report.json'='paper_submission_v2_validation.json'
}
$taskPairs=@()
foreach($taskName in $taskFiles){$taskPairs+=,@((Join-Path $taskSourceRoot $taskName),(Join-Path $taskDestinationRoot $taskName))}
foreach($taskName in $taskExtras.Keys){$taskPairs+=,@((Join-Path $taskSourceRoot $taskName),(Join-Path $taskDestinationRoot $taskExtras[$taskName]))}
foreach($taskPair in $taskPairs){
 if(-not (Test-Path -LiteralPath $taskPair[0] -PathType Leaf)){throw "Missing source: $($taskPair[0])"}
 if(Test-Path -LiteralPath $taskPair[1]){throw "Destination already exists: $($taskPair[1])"}
}
$taskAssets=Join-Path $taskDestinationRoot 'paper_submission_v2_assets'
if(Test-Path -LiteralPath $taskAssets){throw 'Destination assets already exist'}
$taskOriginalHash=(Get-FileHash -LiteralPath (Join-Path $taskDestinationRoot 'paper_submission_v1.md') -Algorithm SHA256).Hash
foreach($taskPair in $taskPairs){Copy-Item -LiteralPath $taskPair[0] -Destination $taskPair[1]}
Copy-Item -LiteralPath (Join-Path $taskSourceRoot 'paper_submission_v2_assets') -Destination $taskAssets -Recurse
foreach($taskPair in $taskPairs){
 if((Get-FileHash -LiteralPath $taskPair[0] -Algorithm SHA256).Hash -ne (Get-FileHash -LiteralPath $taskPair[1] -Algorithm SHA256).Hash){throw 'Copy hash mismatch'}
}
if($taskOriginalHash -ne (Get-FileHash -LiteralPath (Join-Path $taskDestinationRoot 'paper_submission_v1.md') -Algorithm SHA256).Hash){throw 'Original changed'}
Get-ChildItem -LiteralPath $taskDestinationRoot -Filter 'paper_submission_v2*' | Select-Object FullName,Length
