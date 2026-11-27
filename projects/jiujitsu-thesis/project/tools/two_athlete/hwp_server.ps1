param([string]$Dir)
# One 한글 (HWPFrame.HwpObject) for a whole placement run: the user answers 한글's file-access prompt once ("모두 허용") instead of
# once per export. Jobs: <Dir>\job.txt = "input.docx|output.pdf[|S]" (S = reset line spacing); this script deletes job.txt when the PDF is written. stop.txt ends it.
$ErrorActionPreference = 'Stop'
function Set-Spacing {   # template line spacing: 한글 '비율 145%' (Word's 1.45 lines imports as ~245% with 함초롬바탕)
    [void]$hwp.Run('SelectAll'); $act = $hwp.CreateAction('ParagraphShape'); $ps = $act.CreateSet(); [void]$act.GetDefault($ps)
    $ps.SetItem('LineSpacingType', 0); $ps.SetItem('LineSpacing', 145); [void]$act.Execute($ps); [void]$hwp.Run('Cancel'); [void]$hwp.Run('MoveDocBegin')
}
$hwp = New-Object -ComObject HWPFrame.HwpObject
try { $hwp.XHwpWindows.Item(0).Visible = $false } catch {}
try {
    while (-not (Test-Path "$Dir\stop.txt")) {
        if (Test-Path "$Dir\job.txt") {
            $i, $o, $opt = (Get-Content -LiteralPath "$Dir\job.txt" -Encoding UTF8 -Raw).Trim().Split('|')
            try { $a = $hwp.Open($i, '', 'forceopen:true'); if ($opt -eq 'S') { Set-Spacing }; $f = if ($o -like '*.hwp') { 'HWP' } else { 'PDF' }; $b = $hwp.SaveAs($o, $f, ''); $hwp.Clear(1); "$(Get-Date -f T) open=$a save=$b $o" | Out-File "$Dir\server_log.txt" -Append } catch { "error $i : $_" | Out-File "$Dir\server_err.txt" -Append }
            Remove-Item -LiteralPath "$Dir\job.txt"
        }
        Start-Sleep -Milliseconds 300
    }
} finally { try { $hwp.Clear(1) } catch {}; $hwp.Quit(); Remove-Item -LiteralPath "$Dir\stop.txt" -ErrorAction SilentlyContinue }
