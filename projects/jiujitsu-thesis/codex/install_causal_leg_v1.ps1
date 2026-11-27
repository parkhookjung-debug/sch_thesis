$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath('D:\Assign\JIUJITSU')
if(-not (Test-Path -LiteralPath $target -PathType Container)) {throw 'Missing project'}
$pairs=@()
foreach($n in @('causal_leg_memory.py','causal_leg_experiment.py','test_causal_leg_memory.py')) {
    $pairs+=@{source=(Join-Path $source $n);dest=(Join-Path $target "tools\two_athlete\$n")}
}
$pairs+=@{source=(Join-Path $source 'causal_leg_v1.md');dest=(Join-Path $target 'docs\causal_leg_v1.md')}
$pairs+=@{source=(Join-Path $source 'causal_leg_visual_review_v1.json');dest=(Join-Path $target 'configs\causal_leg_visual_review_v1.json')}
$pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
$artifactCount=0;$artifactBytes=[long]0
foreach($n in @('causal_leg_compare_v1','causal_leg_audit_v1')) {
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
        $resumeAllowed=$resume -and $old -in @('A4453B70F367DD4D30A5AAB298977A5B951C59374EC49D9890B3C12BA3E6B77C','6263F4382C1C95976A395C28CECC45239F4FBFDA3C873E106633949DC716141B')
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
Write-Output "Verified manual files=6; folders=2; artifact files=$artifactCount; bytes=$artifactBytes; total=$($pairs.Count)"
