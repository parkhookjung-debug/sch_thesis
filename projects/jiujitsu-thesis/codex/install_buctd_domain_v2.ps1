$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath((Resolve-Path -LiteralPath 'D:\Assign\JIUJITSU').Path)
$derived=Join-Path $target 'data\derived\two_athlete'
$pairs=@()
foreach($n in @('buctd_domain.py','buctd_domain_data.py','buctd_domain_model.py','buctd_domain_audit.py',
    'buctd_domain_preview.py','buctd_domain_live_probe.py','test_buctd_domain.py')) {
    $pairs+=@{source=(Join-Path $source $n);dest=(Join-Path $target "tools\two_athlete\$n")}
}
$pairs+=@{source=(Join-Path $source 'buctd_domain_v2.md');dest=(Join-Path $target 'docs\buctd_domain_v2.md')}
$pairs+=@{source=(Join-Path $source 'buctd_domain_scope_v1.json');dest=(Join-Path $target 'configs\buctd_domain_scope_v1.json')}
$pairs+=@{source=(Join-Path $source 'buctd_domain_install_verify_v2.json');dest=(Join-Path $target 'configs\buctd_domain_install_verify_v2.json')}
$pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
foreach($n in @('buctd_domain_v2','buctd_domain_scope_v1','buctd_domain_audit_v1','buctd_domain_preview_v1','buctd_domain_live_probe_v1')) {
    $base=[IO.Path]::GetFullPath((Join-Path $source "output\$n"))
    foreach($f in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        if($f.Name -eq '.running.lock' -or $f.Extension -eq '.tmp') {throw 'Incomplete experiment'}
        $relative=$f.FullName.Substring($base.Length+1)
        $pairs+=@{source=$f.FullName;dest=(Join-Path $derived "$n\$relative")}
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
    if($seen.ContainsKey($resolved)) {throw 'Duplicate install target'}
    $seen[$resolved]=$true
    $pair.hash=(Get-FileHash -LiteralPath $pair.source).Hash
    if(Test-Path -LiteralPath $pair.dest) {
        $old=(Get-FileHash -LiteralPath $pair.dest).Hash
        $resume=$resolved -eq (Join-Path $target 'RESUME.md')
        $allowed=$resume -and $old -in @('29625912C802C113F88E6433903E700D5D9A2C38667FDDCF2B8BB43D727505EF',
            'DCB1C06517EB7C2B59290362CBB7DF5CC8EC166F3DEA0E71785C9A569DC5E88C')
        if($resolved -eq (Join-Path $target 'docs\buctd_domain_v2.md') -and
            $old -eq '23BA7DE2495DA829BE52D3B845D8D8EE9EBA28F18B53B84D8E76B9F26AB6DA9F') {$allowed=$true}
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
    if(-not (Test-Path -LiteralPath $pair.dest) -or (Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {
        Copy-Item -LiteralPath $pair.source -Destination $pair.dest -Force
    }
    if((Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {throw 'Installed checksum mismatch'}
    $bytes+=(Get-Item -LiteralPath $pair.source).Length
}
Verify-Protected
$receipt=Join-Path $source 'output\buctd_domain_install_v2'
if(-not (Test-Path -LiteralPath $receipt)) {New-Item -ItemType Directory -Path $receipt | Out-Null}
$record=[ordered]@{files=$pairs.Count;bytes=$bytes;all_sha_equal=$true;protected_originals_unchanged=$true;installed=@($pairs | ForEach-Object {
    [ordered]@{path=$_.dest.Substring($target.Length+1);sha256=$_.hash.ToLowerInvariant()}
})}
$receiptPath=Join-Path $receipt 'install_manifest.json'
[IO.File]::WriteAllText($receiptPath,($record | ConvertTo-Json -Depth 20),[Text.UTF8Encoding]::new($false))
$destReceipt=Join-Path $derived 'buctd_domain_install_v2\install_manifest.json'
if(-not (Test-Path -LiteralPath (Split-Path -Parent $destReceipt))) {New-Item -ItemType Directory -Path (Split-Path -Parent $destReceipt) | Out-Null}
Copy-Item -LiteralPath $receiptPath -Destination $destReceipt -Force
if((Get-FileHash -LiteralPath $receiptPath).Hash -ne (Get-FileHash -LiteralPath $destReceipt).Hash) {throw 'Receipt checksum mismatch'}
Write-Output "Installed $($pairs.Count) files, $bytes bytes; SHA equal; originals protected"
