$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath('D:\Assign\JIUJITSU')
if(-not (Test-Path -LiteralPath $target -PathType Container)) {throw 'Missing project'}
$pairs=@()
foreach($n in @('shank_quality.py','shank_quality_experiment.py','test_shank_quality.py')) {
    $pairs+=@{source=(Join-Path $source $n);dest=(Join-Path $target "tools\two_athlete\$n")}
}
$pairs+=@{source=(Join-Path $source 'shank_quality_v1.md');dest=(Join-Path $target 'docs\shank_quality_v1.md')}
$pairs+=@{source=(Join-Path $source 'shank_quality_visual_review_v1.json');dest=(Join-Path $target 'configs\shank_quality_visual_review_v1.json')}
$pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
$artifactCount=0;$artifactBytes=[long]0
foreach($n in @('shank_quality_packet_v1','shank_quality_fit_v1','shank_quality_compare_v1','shank_quality_audit_v1')) {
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
        $doc=$resolved -eq (Join-Path $target 'docs\shank_quality_v1.md')
        $resumeAllowed=$resume -and $old -in @('36A3F8C2CB0FBF0CD7FF3C1738A665D69A5C04E6FEA441DE7C876382413DC01B','70F141FBA0F54E81A13E8E10C570844C500AC08BF4D9145009295A49DA4230DE')
        $docAllowed=$doc -and $old -eq '7A032CCDAE457F4182AC354358AF934B4CE6604D4C28610FDD8AC6A4ABCCB68F'
        if($old -ne $pair.hash -and -not $resumeAllowed -and -not $docAllowed) {throw "Changed destination: $resolved"}
        if($docAllowed -and $old -ne $pair.hash) {
            $before=[IO.File]::ReadAllText($pair.dest).Replace("`r`n","`n")
            $after=[IO.File]::ReadAllText($pair.source).Replace("`r`n","`n")
            if(-not $after.StartsWith($before,[StringComparison]::Ordinal)) {throw 'Previous experiment notes changed'}
        }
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
Write-Output "Verified manual files=6; artifact folders=4; artifact files=$artifactCount; bytes=$artifactBytes; total=$($pairs.Count)"
