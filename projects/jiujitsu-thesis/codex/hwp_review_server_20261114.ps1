param([string]$TaskDir)
$ErrorActionPreference='Stop'
$taskRoot='C:\Users\parkh\Documents\ChatGPT\주짓수 논문'
$taskDirFull=[IO.Path]::GetFullPath($TaskDir)
if(-not $taskDirFull.StartsWith($taskRoot+'\')){throw 'Server directory outside workspace'}
[IO.Directory]::CreateDirectory($taskDirFull)|Out-Null
$hwp=$null
try {
 $hwp=New-Object -ComObject HWPFrame.HwpObject
 $hwp.XHwpWindows.Item(0).Visible=$false
 Set-Content -LiteralPath (Join-Path $taskDirFull 'ready.txt') -Value 'ready'
 $taskIdle=[datetime]::UtcNow
 while(-not(Test-Path -LiteralPath (Join-Path $taskDirFull 'stop.txt'))){
  $taskJobPath=Join-Path $taskDirFull 'job.json'
  if(-not(Test-Path -LiteralPath $taskJobPath)){
   if(([datetime]::UtcNow-$taskIdle).TotalSeconds -gt 300){break}
   Start-Sleep -Milliseconds 200;continue
  }
  $taskIdle=[datetime]::UtcNow;$taskJob=Get-Content -LiteralPath $taskJobPath -Raw|ConvertFrom-Json
  $taskResult=@{id=$taskJob.id;ok=$false}
  try {
   foreach($taskOutput in $taskJob.outputs){if(-not([IO.Path]::GetFullPath($taskOutput.path).StartsWith($taskRoot+'\'))){throw 'Output outside workspace'}}
   $hwp.Clear(1)
   if($taskJob.command -eq 'font_test'){
    $hwp.HAction.GetDefault('InsertText',$hwp.HParameterSet.HInsertText.HSet)
    $hwp.HParameterSet.HInsertText.Text='신명조 글꼴 테스트. Space test 123. ABC abc, XYZ.'
    $hwp.HAction.Execute('InsertText',$hwp.HParameterSet.HInsertText.HSet)
    $hwp.HAction.Run('SelectAll')
    $hwp.HAction.GetDefault('CharShape',$hwp.HParameterSet.HCharShape.HSet)
    $taskChar=$hwp.HParameterSet.HCharShape
    $taskFace=if($taskJob.face){$taskJob.face}else{'신명조'}
    $taskChar.FaceNameHangul=$taskFace;$taskChar.FontTypeHangul=2
    $taskChar.FaceNameLatin=$taskFace;$taskChar.FontTypeLatin=2
    $taskChar.Height=900
    $hwp.HAction.Execute('CharShape',$taskChar.HSet)
    $hwp.HAction.Run('Cancel')
   } else {
    $taskOpened=$hwp.Open($taskJob.input,'','forceopen:true')
    if(-not $taskOpened){throw 'Native open failed'}
   }
   foreach($taskOutput in $taskJob.outputs){
    if(-not($hwp.SaveAs($taskOutput.path,$taskOutput.format,''))){throw "Native SaveAs failed: $($taskOutput.format)"}
   }
   $taskResult.ok=$true
  }catch{$taskResult.error=$_.Exception.Message}
  $hwp.Clear(1)
  $taskResult|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $taskDirFull 'result.json') -Encoding utf8
  Remove-Item -LiteralPath $taskJobPath
 }
}finally{if($null -ne $hwp){try{$hwp.Clear(1)}catch{};$hwp.Quit()}}

