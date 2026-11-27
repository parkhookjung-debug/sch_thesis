param([switch]$IncludeFinal)
$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath((Resolve-Path -LiteralPath 'D:\Assign\JIUJITSU').Path)
$derived=Join-Path $target 'data\derived\two_athlete'
$pairs=@()
foreach($name in @('supervision_trust_v1.py','supervision_trust_experiment_v1.py','supervision_trust_audit_v1.py','supervision_trust_verify_v1.py','test_supervision_trust_v1.py')) {
    $pairs+=@{source=(Join-Path $source $name);dest=(Join-Path $target "tools\two_athlete\$name")}
}
foreach($name in @('supervision_trust_v1','supervision_trust_audit_v1')) {
    $base=[IO.Path]::GetFullPath((Join-Path $source "output\$name"))
    foreach($file in (Get-ChildItem -LiteralPath $base -Recurse -File)) {
        if($file.Name -eq '.running.lock' -or $file.Extension -in @('.tmp','.partial')) {throw 'Incomplete trust experiment'}
        $pairs+=@{source=$file.FullName;dest=(Join-Path $derived "$name\$($file.FullName.Substring($base.Length+1))")}
    }
}
if($IncludeFinal) {
    $pairs+=@{source=(Join-Path $source 'supervision_trust_v1.md');dest=(Join-Path $target 'docs\supervision_trust_v1.md')}
    foreach($name in @('supervision_trust_verify_v1.json','supervision_trust_visual_v1.json')) {
        $pairs+=@{source=(Join-Path $source $name);dest=(Join-Path $target "configs\$name")}
    }
    $pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
}
$protected=(Get-Content -Raw -LiteralPath (Join-Path $derived 'two_only_refine_v1\packet.json') | ConvertFrom-Json).protected
function Check-Originals {
    foreach($p in $protected.PSObject.Properties) {
        $path=[IO.Path]::GetFullPath((Join-Path $target $p.Name))
        if(-not $path.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Protected path outside root'}
        if((Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant() -ne $p.Value) {throw 'Protected original changed'}
    }
    if((Get-FileHash -LiteralPath (Join-Path $derived 'models\buctd_v1\COCO-BUCTD-preNet-W48.pth')).Hash -ne '951016C40DE7A7E888D432034285EB511A556D4FDAEDA270F46F9D8AE2BD76AA') {throw 'Official model changed'}
}
Check-Originals
$seen=@{}
foreach($pair in $pairs) {
    $path=[IO.Path]::GetFullPath($pair.dest)
    if(-not $path.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Outside installation root'}
    if($seen.ContainsKey($path)) {throw 'Duplicate destination'}
    $seen[$path]=$true;$pair.hash=(Get-FileHash -LiteralPath $pair.source).Hash
    if(Test-Path -LiteralPath $path) {
        $old=(Get-FileHash -LiteralPath $path).Hash
        $resume=$path -eq (Join-Path $target 'RESUME.md')
        $allowed=$resume -and $old -eq 'FE991F70487DA918366F44165D30A40782D9D3FA386F4507BB0EB8340C9E84E9'
        if($old -ne $pair.hash -and -not $allowed) {throw "Destination changed: $path"}
        if($resume -and $old -ne $pair.hash) {
            $before=[IO.File]::ReadAllText($path).Replace("`r`n","`n")
            $after=[IO.File]::ReadAllText($pair.source).Replace("`r`n","`n")
            $marker=($before.Split("`n") | Where-Object {$_.StartsWith('## ')} | Select-Object -First 1)
            $start=$after.IndexOf($marker,[StringComparison]::Ordinal)
            if($start -lt 0 -or $after.Substring($start) -ne $before.Substring($before.IndexOf($marker,[StringComparison]::Ordinal))) {throw 'Old resume tail changed'}
        }
    }
}
$bytes=[long]0
foreach($pair in $pairs) {
    $parent=Split-Path -Parent $pair.dest
    if(-not (Test-Path -LiteralPath $parent)) {New-Item -ItemType Directory -Path $parent -Force | Out-Null}
    if(-not (Test-Path -LiteralPath $pair.dest) -or (Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {Copy-Item -LiteralPath $pair.source -Destination $pair.dest -Force}
    if((Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {throw 'Installed SHA differs'}
    $bytes+=(Get-Item -LiteralPath $pair.source).Length
}
Check-Originals
$name=if($IncludeFinal){'install_final.json'}else{'install_initial.json'}
$receipt=Join-Path $source "output\supervision_trust_install_v1\$name"
New-Item -ItemType Directory -Path (Split-Path -Parent $receipt) -Force | Out-Null
$record=[ordered]@{files=$pairs.Count;bytes=$bytes;all_sha_equal=$true;protected_originals_unchanged=$true;installed=@($pairs | ForEach-Object {
    [ordered]@{path=$_.dest.Substring($target.Length+1);sha256=$_.hash.ToLowerInvariant()}
})}
[IO.File]::WriteAllText($receipt,($record | ConvertTo-Json -Depth 20),[Text.UTF8Encoding]::new($false))
$dest=Join-Path $derived "supervision_trust_install_v1\$name"
New-Item -ItemType Directory -Path (Split-Path -Parent $dest) -Force | Out-Null
Copy-Item -LiteralPath $receipt -Destination $dest -Force
if((Get-FileHash -LiteralPath $receipt).Hash -ne (Get-FileHash -LiteralPath $dest).Hash) {throw 'Receipt differs'}
Write-Output "Installed $($pairs.Count) files, $bytes bytes; SHA equal; originals protected"
