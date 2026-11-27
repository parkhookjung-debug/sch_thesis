param([string]$I, [string]$O)
$app = New-Object -ComObject Hword.Application
$d = $app.Documents.Open($I)
$tries = @({ $d.SaveAs($O) }, { $d.SaveAs([ref]$O, [ref]17) }, { $d.SaveAs($O, 'PDF') }, { $d.SaveAs($O, 18) }, { $d.SaveAs($O, 'pdf') })
$n = 0; foreach ($t in $tries) { $n++; try { & $t; if (Test-Path $O) { "ok $n"; break } else { "noerr-nofile $n" } } catch { "ERR $n $($_.Exception.Message)" } }
try { $d.Close(0) } catch {}; $app.Quit()
