param([string]$InputPath, [string]$OutputPath)
# Open a .docx in Hancom 한글 (HWPFrame.HwpObject) and save it as PDF - the program the user submits with. Source file is not modified.
# Retries: a just-closed 한글 instance sometimes refuses the next export.
# Clear(1) = discard the opened document first: a plain Quit can leave a hidden "save changes?" prompt that blocks every later export.
$ErrorActionPreference = 'Stop'
[System.IO.Directory]::CreateDirectory((Split-Path -Parent $OutputPath)) | Out-Null
for ($a = 1; $a -le 4; $a++) {
    $hwp = $null
    try {
        $hwp = New-Object -ComObject HWPFrame.HwpObject
        try { $hwp.XHwpWindows.Item(0).Visible = $false } catch {}
        if ($hwp.Open($InputPath, '', 'forceopen:true') -and $hwp.SaveAs($OutputPath, 'PDF', '') -and (Test-Path -LiteralPath $OutputPath)) {
            try { $hwp.Clear(1) } catch {}; $hwp.Quit(); $hwp = $null; (Get-Item -LiteralPath $OutputPath).Length; exit 0
        }
    } catch {} finally { if ($null -ne $hwp) { try { $hwp.Clear(1); $hwp.Quit() } catch {} } }
    Start-Sleep -Seconds (3 * $a)
}
throw 'pdf export failed'
