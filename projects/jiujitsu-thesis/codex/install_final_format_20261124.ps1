$ErrorActionPreference='Stop'
$taskSource='C:\Users\parkh\Documents\ChatGPT\주짓수 논문\output\paper_final_format_20261124'
$taskTarget='D:\Assign\JIUJITSU\docs\paper_final_format_20261124'
$taskZipTarget='D:\Assign\JIUJITSU\dist\졸업논문_최종양식_20261124.zip'
if(Test-Path -LiteralPath $taskTarget){throw 'New destination already exists; original files not overwritten'}
if(Test-Path -LiteralPath $taskZipTarget){throw 'Archive destination already exists'}
$taskOriginals=@('D:\Assign\JIUJITSU\docs\paper_template_v7_revised.hwp','D:\Assign\JIUJITSU\docs\paper_template_v7_revised.hwpx','D:\Assign\JIUJITSU\docs\paper_template_v7_revised.pdf','C:\Users\parkh\Downloads\졸업논문양식_최종.hwp')
$taskOriginalHashes=@{};foreach($p in $taskOriginals){$taskOriginalHashes[$p]=(Get-FileHash -LiteralPath $p).Hash}
[IO.Directory]::CreateDirectory($taskTarget)|Out-Null
foreach($taskName in @('졸업논문_최종양식_수정본.hwp','졸업논문_최종양식_수정본.hwpx','졸업논문_최종양식_수정본.pdf','편집_검수내역.txt','서식_검증.json','파일_SHA256.json')){
 $taskFrom=Join-Path $taskSource $taskName;$taskTo=Join-Path $taskTarget $taskName
 Copy-Item -LiteralPath $taskFrom -Destination $taskTo
 if((Get-FileHash -LiteralPath $taskFrom).Hash -ne (Get-FileHash -LiteralPath $taskTo).Hash){throw "Copy hash mismatch: $taskName"}
}
Copy-Item -LiteralPath (Join-Path $taskSource '졸업논문_최종양식_20261124.zip') -Destination $taskZipTarget
if((Get-FileHash -LiteralPath (Join-Path $taskSource '졸업논문_최종양식_20261124.zip')).Hash -ne (Get-FileHash -LiteralPath $taskZipTarget).Hash){throw 'Archive hash mismatch'}
foreach($p in $taskOriginals){if((Get-FileHash -LiteralPath $p).Hash -ne $taskOriginalHashes[$p]){throw 'Original changed'}}
Write-Output 'Installed new final-format files and verified all copy hashes; originals unchanged'
