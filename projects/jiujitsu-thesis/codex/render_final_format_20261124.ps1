param([string]$InputFile,[string]$OutputStem)
$ErrorActionPreference='Stop'
$taskRoot='C:\Users\parkh\Documents\ChatGPT\주짓수 논문\'
if(-not([IO.Path]::GetFullPath($OutputStem).StartsWith($taskRoot))){throw 'Output outside workspace'}
[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($OutputStem))|Out-Null
foreach($taskExt in @('.hwpx','.hwp','.pdf')){if(Test-Path -LiteralPath ($OutputStem+$taskExt)){throw 'Use a fresh output stem to avoid overwrite dialogs'}}
$hwp=$null
try {
 $hwp=New-Object -ComObject HWPFrame.HwpObject
 $hwp.XHwpWindows.Item(0).Visible=$false
 if(-not $hwp.Open($InputFile,'','forceopen:true')){throw 'Open failed'}
 foreach($taskFormat in @('HWPX','HWP','PDF')){
  $taskPath=$OutputStem+'.'+$taskFormat.ToLower()
  if(-not $hwp.SaveAs($taskPath,$taskFormat,'')){throw "Export failed: $taskFormat"}
 }
 Write-Output 'Native HWPX HWP PDF exports completed'
}finally{if($null -ne $hwp){try{$hwp.Clear(1)}catch{};$hwp.Quit()}}
