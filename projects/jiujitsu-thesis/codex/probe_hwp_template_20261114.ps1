$ErrorActionPreference='Stop'
$taskSource='D:\Assign\JIUJITSU\docs\paper_template_v7.docx'
$taskOut='C:\Users\parkh\Documents\ChatGPT\주짓수 논문\tmp\v7_review_20261114\native'
[IO.Directory]::CreateDirectory($taskOut)|Out-Null
$hwp=$null
try {
 $hwp=New-Object -ComObject HWPFrame.HwpObject
 $hwp.XHwpWindows.Item(0).Visible=$false
 $taskOpened=$hwp.Open($taskSource,'','forceopen:true')
 if(-not $taskOpened){throw 'Open failed'}
 $hwp.SaveAs((Join-Path $taskOut 'original_v7.hwpx'),'HWPX','')
 $hwp.SaveAs((Join-Path $taskOut 'original_v7.pdf'),'PDF','')
 Get-ChildItem -LiteralPath $taskOut | Select-Object Name,Length
} finally {
 if($null -ne $hwp){try{$hwp.Clear(1)}catch{};$hwp.Quit()}
}
