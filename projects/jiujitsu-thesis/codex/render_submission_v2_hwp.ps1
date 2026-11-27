$ErrorActionPreference = 'Stop'
$taskSource='C:\Users\parkh\Documents\ChatGPT\주짓수 논문\output\paper_submission_v2\paper_submission_v2.docx'
$taskPdf='C:\Users\parkh\Documents\ChatGPT\주짓수 논문\tmp\submission_v2_docx_qa\paper_submission_v2_docx_render.pdf'
$hwp=$null
try {
    $hwp=New-Object -ComObject HWPFrame.HwpObject
    $hwp.XHwpWindows.Item(0).Visible=$false
    $opened=$false
    for($taskAttempt=1;$taskAttempt -le 3;$taskAttempt++){
        $opened=$hwp.Open($taskSource,'','forceopen:true')
        if($opened){break}
        Start-Sleep -Seconds 2
    }
    if(-not $opened){throw 'DOCX open failed'}
    $saved=$hwp.SaveAs($taskPdf,'PDF','')
    if(-not $saved){throw 'PDF export failed'}
    Get-Item -LiteralPath $taskPdf | Select-Object FullName,Length
} finally {
    if($null -ne $hwp){$hwp.Quit()}
}
