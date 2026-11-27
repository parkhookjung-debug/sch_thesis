param([switch]$IncludeFinal)
$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath((Resolve-Path -LiteralPath 'D:\Assign\JIUJITSU').Path)
$derived=Join-Path $target 'data\derived\two_athlete'
$pairs=@()
foreach($n in @('hard_contact_acquire.py','contact_feature_v1.py','contact_feature_v2.py','contact_feature_labels_v1.json',
    'contact_feature_audit_v1.py','contact_feature_audit_v2.py','test_contact_feature_v1.py','test_contact_feature_v2.py')) {
    $pairs+=@{source=(Join-Path $source $n);dest=(Join-Path $target "tools\two_athlete\$n")}
}
$pairs+=@{source=(Join-Path $source 'contact_feature_failed_v1.json');dest=(Join-Path $target 'configs\contact_feature_failed_v1.json')}
foreach($n in @('hard_contact_intake_v1','contact_feature_v1','contact_feature_v2')) {
    $base=[IO.Path]::GetFullPath((Join-Path $source "output\$n"))
    foreach($f in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        if($f.Name -eq '.running.lock' -or $f.Extension -eq '.tmp') {throw 'Incomplete experiment'}
        $pairs+=@{source=$f.FullName;dest=(Join-Path $derived "$n\$($f.FullName.Substring($base.Length+1))")}
    }
}
if($IncludeFinal) {
    $pairs+=@{source=(Join-Path $source 'contact_feature_v2.md');dest=(Join-Path $target 'docs\contact_feature_v2.md')}
    $pairs+=@{source=(Join-Path $source 'contact_feature_verify_v2.json');dest=(Join-Path $target 'configs\contact_feature_verify_v2.json')}
    $pairs+=@{source=(Join-Path $source 'contact_feature_visual_v2.json');dest=(Join-Path $target 'configs\contact_feature_visual_v2.json')}
    $pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
    $base=[IO.Path]::GetFullPath((Join-Path $source 'output\contact_feature_audit_v2'))
    foreach($f in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        $pairs+=@{source=$f.FullName;dest=(Join-Path $derived "contact_feature_audit_v2\$($f.FullName.Substring($base.Length+1))")}
    }
}
$protected=(Get-Content -LiteralPath (Join-Path $derived 'two_only_refine_v1\packet.json') -Raw | ConvertFrom-Json).protected
function Verify-Protected {
    foreach($property in $protected.PSObject.Properties) {
        $p=[IO.Path]::GetFullPath((Join-Path $target $property.Name))
        if(-not $p.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Protected path outside project'}
        if((Get-FileHash -LiteralPath $p).Hash.ToLowerInvariant() -ne $property.Value) {throw 'Changed protected original'}
    }
}
Verify-Protected
$seen=@{}
foreach($pair in $pairs) {
    $resolved=[IO.Path]::GetFullPath($pair.dest)
    if(-not $resolved.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Install target outside project'}
    if($seen.ContainsKey($resolved)) {throw 'Duplicate destination'}
    $seen[$resolved]=$true;$pair.hash=(Get-FileHash -LiteralPath $pair.source).Hash
    if(Test-Path -LiteralPath $pair.dest) {
        $old=(Get-FileHash -LiteralPath $pair.dest).Hash
        $resume=$resolved -eq (Join-Path $target 'RESUME.md')
        $allowed=$resume -and $old -eq '431F45E4416C4E45AD10EBF12BB52FC3A7C767D97E6EE9B712B5848094D0F9AD'
        if($old -ne $pair.hash -and -not $allowed) {throw "Changed destination: $resolved"}
        if($resume -and $old -ne $pair.hash) {
            $before=[IO.File]::ReadAllText($pair.dest).Replace("`r`n","`n")
            $after=[IO.File]::ReadAllText($pair.source).Replace("`r`n","`n")
            $marker=($before.Split("`n") | Where-Object {$_.StartsWith('## ')} | Select-Object -First 1)
            $start=$after.IndexOf($marker,[StringComparison]::Ordinal)
            if($start -lt 0 -or $after.Substring($start) -ne $before.Substring($before.IndexOf($marker,[StringComparison]::Ordinal))) {throw 'Previous resume content changed'}
        }
    }
}
$bytes=[long]0
foreach($pair in $pairs) {
    $parent=Split-Path -Parent $pair.dest
    if(-not (Test-Path -LiteralPath $parent)) {New-Item -ItemType Directory -Path $parent -Force | Out-Null}
    if(-not (Test-Path -LiteralPath $pair.dest) -or (Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {Copy-Item -LiteralPath $pair.source -Destination $pair.dest -Force}
    if((Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {throw 'Installed checksum mismatch'}
    $bytes+=(Get-Item -LiteralPath $pair.source).Length
}
Verify-Protected
$name=if($IncludeFinal){'install_final.json'}else{'install_initial.json'}
$receipt=Join-Path $source "output\contact_feature_install_v2\$name"
if(-not (Test-Path -LiteralPath (Split-Path -Parent $receipt))) {New-Item -ItemType Directory -Path (Split-Path -Parent $receipt) | Out-Null}
$record=[ordered]@{files=$pairs.Count;bytes=$bytes;all_sha_equal=$true;protected_originals_unchanged=$true;installed=@($pairs | ForEach-Object {
    [ordered]@{path=$_.dest.Substring($target.Length+1);sha256=$_.hash.ToLowerInvariant()}
})}
[IO.File]::WriteAllText($receipt,($record | ConvertTo-Json -Depth 20),[Text.UTF8Encoding]::new($false))
$dest=Join-Path $derived "contact_feature_install_v2\$name"
if(-not (Test-Path -LiteralPath (Split-Path -Parent $dest))) {New-Item -ItemType Directory -Path (Split-Path -Parent $dest) | Out-Null}
Copy-Item -LiteralPath $receipt -Destination $dest -Force
if((Get-FileHash -LiteralPath $receipt).Hash -ne (Get-FileHash -LiteralPath $dest).Hash) {throw 'Receipt mismatch'}
Write-Output "Installed $($pairs.Count) files, $bytes bytes; SHA equal; originals protected"
