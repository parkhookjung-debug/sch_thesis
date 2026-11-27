$ErrorActionPreference='Stop'
$taskSource=Join-Path $PSScriptRoot 'output\paper_template_v7_revised_20261114'
$taskDocs='D:\Assign\JIUJITSU\docs'
$taskName='paper_template_v7_revised'
$taskPairs=@()
foreach($taskExt in @('.hwp','.hwpx','.pdf','.md')){
 $taskPairs+=,@((Join-Path $taskSource ($taskName+$taskExt)),(Join-Path $taskDocs ($taskName+$taskExt)))
}
foreach($taskExtra in @(@('검토_수정내역.md','paper_template_v7_review_changes.md'),@('양식_검증.md','paper_template_v7_revised_format_check.md'),@('validation_report.json','paper_template_v7_revised_validation.json'))){
 $taskPairs+=,@((Join-Path $taskSource $taskExtra[0]),(Join-Path $taskDocs $taskExtra[1]))
}
$taskZip='졸업논문_v7_수정본_20261114.zip'
$taskPairs+=,@((Join-Path $taskSource $taskZip),(Join-Path 'D:\Assign\JIUJITSU\dist' $taskZip))
foreach($taskPair in $taskPairs){
 if(-not(Test-Path -LiteralPath $taskPair[0] -PathType Leaf)){throw "Missing source $($taskPair[0])"}
 if(Test-Path -LiteralPath $taskPair[1]){throw "Destination already exists $($taskPair[1])"}
}
$taskAssets=Join-Path $taskDocs ($taskName+'_assets')
if(Test-Path -LiteralPath $taskAssets){throw 'Assets destination exists'}
$taskOriginals=@('paper_template_v7.md','paper_template_v7.docx','paper_template_v7.pdf')
$taskOriginalHashes=@{}
foreach($taskOriginal in $taskOriginals){$taskOriginalHashes[$taskOriginal]=(Get-FileHash -LiteralPath (Join-Path $taskDocs $taskOriginal)).Hash}
foreach($taskPair in $taskPairs){Copy-Item -LiteralPath $taskPair[0] -Destination $taskPair[1]}
Copy-Item -LiteralPath (Join-Path $taskSource ($taskName+'_assets')) -Destination $taskAssets -Recurse
foreach($taskPair in $taskPairs){if((Get-FileHash -LiteralPath $taskPair[0]).Hash -ne (Get-FileHash -LiteralPath $taskPair[1]).Hash){throw 'Copy mismatch'}}
foreach($taskOriginal in $taskOriginals){if($taskOriginalHashes[$taskOriginal] -ne (Get-FileHash -LiteralPath (Join-Path $taskDocs $taskOriginal)).Hash){throw 'Original changed'}}
foreach($taskPair in $taskPairs){Get-Item -LiteralPath $taskPair[1]|Select-Object FullName,Length}
