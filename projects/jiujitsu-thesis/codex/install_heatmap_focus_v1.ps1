param([switch]$IncludeFinal)
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$target = [IO.Path]::GetFullPath((Resolve-Path -LiteralPath 'D:\Assign\JIUJITSU').Path)
$derived = Join-Path $target 'data\derived\two_athlete'
$pairs = @()
foreach ($name in @('demo_acquire_v1.py','demo_upper_probe_v1.py','heatmap_focus_v1.py','heatmap_focus_audit_v1.py','test_heatmap_focus_v1.py','instructional_sources_v2.json')) {
    $pairs += @{source=(Join-Path $source $name); dest=(Join-Path $target "tools\two_athlete\$name")}
}
foreach ($name in @('demo_intake_v1','demo_upper_v1','heatmap_focus_v1','heatmap_focus_audit_v1')) {
    $base = [IO.Path]::GetFullPath((Join-Path $source "output\$name"))
    foreach ($file in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        if ($file.Name -eq '.running.lock' -or $file.Extension -in @('.tmp','.partial')) {throw 'Incomplete output'}
        $pairs += @{source=$file.FullName; dest=(Join-Path $derived "$name\$($file.FullName.Substring($base.Length+1))")}
    }
}
if ($IncludeFinal) {
    $pairs += @{source=(Join-Path $source 'heatmap_focus_v1.md'); dest=(Join-Path $target 'docs\heatmap_focus_v1.md')}
    $pairs += @{source=(Join-Path $source 'heatmap_focus_verify_v1.json'); dest=(Join-Path $target 'configs\heatmap_focus_verify_v1.json')}
    $pairs += @{source=(Join-Path $source 'RESUME.md'); dest=(Join-Path $target 'RESUME.md')}
}
$protected = (Get-Content -Raw -LiteralPath (Join-Path $derived 'two_only_refine_v1\packet.json') | ConvertFrom-Json).protected
function Verify-Protected {
    foreach ($property in $protected.PSObject.Properties) {
        $path = [IO.Path]::GetFullPath((Join-Path $target $property.Name))
        if (-not $path.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Protected path outside project'}
        if ((Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant() -ne $property.Value) {throw 'Changed original annotation/model'}
    }
    $weight = Join-Path $derived 'models\buctd_v1\COCO-BUCTD-preNet-W48.pth'
    if ((Get-FileHash -LiteralPath $weight).Hash -ne '951016C40DE7A7E888D432034285EB511A556D4FDAEDA270F46F9D8AE2BD76AA') {throw 'Official weights changed'}
}
Verify-Protected
$seen = @{}
foreach ($pair in $pairs) {
    $resolved = [IO.Path]::GetFullPath($pair.dest)
    if (-not $resolved.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Destination outside intended project'}
    if ($seen.ContainsKey($resolved)) {throw 'Duplicate destination'}
    $seen[$resolved] = $true
    $pair.hash = (Get-FileHash -LiteralPath $pair.source).Hash
    if (Test-Path -LiteralPath $resolved) {
        $old = (Get-FileHash -LiteralPath $resolved).Hash
        $resume = $resolved -eq (Join-Path $target 'RESUME.md')
        $allowed = $resume -and $old -eq '8B216692B349067F16E6834CAD40E8B4F9037BAF6687F4ABB288AA8C8DE33F50'
        if ($old -ne $pair.hash -and -not $allowed) {throw "Changed destination: $resolved"}
        if ($resume -and $old -ne $pair.hash) {
            $before = [IO.File]::ReadAllText($resolved).Replace("`r`n","`n")
            $after = [IO.File]::ReadAllText($pair.source).Replace("`r`n","`n")
            $marker = ($before.Split("`n") | Where-Object {$_.StartsWith('## ')} | Select-Object -First 1)
            $start = $after.IndexOf($marker,[StringComparison]::Ordinal)
            if ($start -lt 0 -or $after.Substring($start) -ne $before.Substring($before.IndexOf($marker,[StringComparison]::Ordinal))) {throw 'Previous resume content changed'}
        }
    }
}
$bytes = [long]0
foreach ($pair in $pairs) {
    $parent = Split-Path -Parent $pair.dest
    if (-not (Test-Path -LiteralPath $parent)) {New-Item -ItemType Directory -Path $parent -Force | Out-Null}
    if (-not (Test-Path -LiteralPath $pair.dest) -or (Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {
        Copy-Item -LiteralPath $pair.source -Destination $pair.dest -Force
    }
    if ((Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {throw 'Installed SHA mismatch'}
    $bytes += (Get-Item -LiteralPath $pair.source).Length
}
Verify-Protected
$name = if ($IncludeFinal) {'install_final.json'} else {'install_initial.json'}
$receipt = Join-Path $source "output\heatmap_focus_install_v1\$name"
New-Item -ItemType Directory -Path (Split-Path -Parent $receipt) -Force | Out-Null
$record = [ordered]@{files=$pairs.Count; bytes=$bytes; all_sha_equal=$true; protected_originals_unchanged=$true; installed=@($pairs | ForEach-Object {
    [ordered]@{path=$_.dest.Substring($target.Length+1); sha256=$_.hash.ToLowerInvariant()}
})}
[IO.File]::WriteAllText($receipt, ($record | ConvertTo-Json -Depth 20), [Text.UTF8Encoding]::new($false))
$dest = Join-Path $derived "heatmap_focus_install_v1\$name"
New-Item -ItemType Directory -Path (Split-Path -Parent $dest) -Force | Out-Null
Copy-Item -LiteralPath $receipt -Destination $dest -Force
if ((Get-FileHash -LiteralPath $receipt).Hash -ne (Get-FileHash -LiteralPath $dest).Hash) {throw 'Receipt mismatch'}
Write-Output "Installed $($pairs.Count) files, $bytes bytes; SHA equal; originals protected"
