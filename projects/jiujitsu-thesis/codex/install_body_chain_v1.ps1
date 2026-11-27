$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath('D:\Assign\JIUJITSU')
if(-not (Test-Path -LiteralPath $target -PathType Container)) {throw 'Missing project'}
$pairs=@()
foreach($n in @('body_chain.py','body_chain_experiment.py','body_chain_diagnostics.py','test_body_chain.py')) {
    $pairs+=@{source=(Join-Path $source $n);dest=(Join-Path $target "tools\two_athlete\$n")}
}
$pairs+=@{source=(Join-Path $source 'body_chain_v1.md');dest=(Join-Path $target 'docs\body_chain_v1.md')}
$pairs+=@{source=(Join-Path $source 'body_chain_visual_review_v1.json');dest=(Join-Path $target 'configs\body_chain_visual_review_v1.json')}
$pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
$artifactCount=0;$artifactBytes=[long]0
foreach($n in @('body_chain_packet_v1','body_chain_fit_v1','body_chain_compare_v1','body_chain_audit_v1','body_chain_diagnostics_v1')) {
    $base=[IO.Path]::GetFullPath((Join-Path $source "output\$n"))
    foreach($f in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        if($f.Name -eq '.running.lock') {throw 'Experiment running'}
        $relative=$f.FullName.Substring($base.Length+1)
        $pairs+=@{source=$f.FullName;dest=(Join-Path $target "data\derived\two_athlete\$n\$relative")}
        $artifactCount++;$artifactBytes+=$f.Length
    }
}
foreach($pair in $pairs) {
    $resolved=[IO.Path]::GetFullPath($pair.dest)
    if(-not $resolved.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Outside project'}
    $pair.hash=(Get-FileHash -LiteralPath $pair.source -Algorithm SHA256).Hash
    if(Test-Path -LiteralPath $pair.dest) {
        $old=(Get-FileHash -LiteralPath $pair.dest -Algorithm SHA256).Hash
        $resume=$resolved -eq (Join-Path $target 'RESUME.md')
        $resumeAllowed=$resume -and $old -in @('B472BCD104D69EE7A0AF16A76F722F6433748F0CCA1700EFF764A35373778460','B80CE00B1E71CB694BD3145168FF8390AABD6DA84930ECC29A39921302EDC667')
        if($old -ne $pair.hash -and -not $resumeAllowed) {throw "Changed destination: $resolved"}
        if($resume -and $old -ne $pair.hash) {
            $before=[IO.File]::ReadAllText($pair.dest).Replace("`r`n","`n")
            $after=[IO.File]::ReadAllText($pair.source).Replace("`r`n","`n")
            $marker=($before.Split("`n") | Where-Object {$_.StartsWith('## ')} | Select-Object -First 1)
            $start=$after.IndexOf($marker,[StringComparison]::Ordinal)
            if($start -lt 0 -or $after.Substring($start) -ne $before.Substring($before.IndexOf($marker,[StringComparison]::Ordinal))) {throw 'Previous resume text changed'}
        }
    }
}
foreach($pair in $pairs) {
    $parent=Split-Path -Parent $pair.dest
    if(-not (Test-Path -LiteralPath $parent)) {New-Item -ItemType Directory -Path $parent -Force | Out-Null}
    if(-not (Test-Path -LiteralPath $pair.dest) -or (Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {Copy-Item -LiteralPath $pair.source -Destination $pair.dest -Force}
    if((Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {throw 'Installed hash mismatch'}
}
Write-Output "Verified manual files=7; folders=5; artifact files=$artifactCount; bytes=$artifactBytes; total=$($pairs.Count)"
