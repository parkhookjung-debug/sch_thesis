$ErrorActionPreference='Stop'
$taskRoot='C:\Users\parkh\Documents\ChatGPT\주짓수 논문\tmp\template_final_review_20261124'
[IO.Directory]::CreateDirectory($taskRoot)|Out-Null
$hwp=$null
try {
 $hwp=New-Object -ComObject HWPFrame.HwpObject
 $hwp.XHwpWindows.Item(0).Visible=$false
 if(-not $hwp.Open('C:\Users\parkh\Downloads\졸업논문양식_최종.hwp','','forceopen:true')){throw 'Open failed'}
 if(-not $hwp.SaveAs((Join-Path $taskRoot 'reference.hwpx'),'HWPX','')){throw 'HWPX export failed'}
 if(-not $hwp.SaveAs((Join-Path $taskRoot 'reference.pdf'),'PDF','')){throw 'PDF export failed'}
 Write-Output 'Exported template copies; original untouched'
}finally{if($null -ne $hwp){try{$hwp.Clear(1)}catch{}; $hwp.Quit()}}
