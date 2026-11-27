$ErrorActionPreference='Stop'
$source=$PSScriptRoot
$target=[IO.Path]::GetFullPath((Resolve-Path -LiteralPath 'D:\Assign\JIUJITSU').Path)
$derived=Join-Path $target 'data\derived\two_athlete'
$bundle=Join-Path $source 'output\buctd_install_bundle_v1'
if(-not (Test-Path -LiteralPath $bundle)) {New-Item -ItemType Directory -Path $bundle | Out-Null}
$contract=Get-Content -LiteralPath (Join-Path $source 'output\buctd_compare_v2\source_contract.json') -Raw | ConvertFrom-Json
$vendorManifest=Join-Path $bundle 'vendor_manifest.json'
$utf8=[Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText($vendorManifest,($contract.vendor | ConvertTo-Json -Depth 20),$utf8)
$pairs=@()
foreach($n in @('buctd_core.py','buctd_experiment.py','buctd_orientation.py','buctd_audit.py','buctd_replay.py',
    'test_buctd_core.py','test_buctd_orientation.py','test_buctd_audit.py')) {
    $pairs+=@{source=(Join-Path $source $n);dest=(Join-Path $target "tools\two_athlete\$n")}
}
$pairs+=@{source=(Join-Path $source 'buctd_compare_v1.md');dest=(Join-Path $target 'docs\buctd_compare_v1.md')}
$pairs+=@{source=(Join-Path $source 'buctd_visual_review_v1.json');dest=(Join-Path $target 'configs\buctd_visual_review_v1.json')}
$pairs+=@{source=(Join-Path $source 'buctd_install_verify_v1.json');dest=(Join-Path $target 'configs\buctd_install_verify_v1.json')}
$pairs+=@{source=(Join-Path $source 'RESUME.md');dest=(Join-Path $target 'RESUME.md')}
foreach($property in $contract.vendor.files.PSObject.Properties) {
    $n=$property.Name
    $f=Join-Path $source "output\vendor_buctd_v1\$n"
    if((Get-FileHash -LiteralPath $f).Hash.ToLowerInvariant() -ne $property.Value) {throw 'Changed vendor source'}
    $pairs+=@{source=$f;dest=(Join-Path $derived "vendor\BUCTD\$n")}
}
$pairs+=@{source=$vendorManifest;dest=(Join-Path $derived 'vendor\BUCTD\vendor_manifest.json')}
foreach($f in (Get-ChildItem -LiteralPath (Join-Path $source 'output\runtime_buctd_v1') -File -Recurse)) {
    if($f.FullName.Contains('\__pycache__\')) {continue}
    $relative=$f.FullName.Substring((Join-Path $source 'output\runtime_buctd_v1').Length+1)
    $pairs+=@{source=$f.FullName;dest=(Join-Path $derived "runtime\buctd_v1\$relative")}
}
foreach($n in @('COCO-BUCTD-CoAM-W48.pth','COCO-BUCTD-preNet-W48.pth')) {
    $pairs+=@{source=(Join-Path $source "output\models_buctd_v1\$n");dest=(Join-Path $derived "models\buctd_v1\$n")}
}
foreach($n in @('buctd_compare_v2','buctd_upright_v1','buctd_audit_v1','buctd_replay_v1')) {
    $base=[IO.Path]::GetFullPath((Join-Path $source "output\$n"))
    foreach($f in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        if($f.Name -eq '.running.lock') {throw 'Experiment still running'}
        $relative=$f.FullName.Substring($base.Length+1)
        $pairs+=@{source=$f.FullName;dest=(Join-Path $derived "$n\$relative")}
    }
}
$protected=@{
    'data\derived\two_athlete\models\MaskPose-s-1.1.0.pth'='2ace4a217ca9182d88278c5e5dbd4e66688cac0c6a28030c0e2c9fd1ba804100'
    'data\annotations\landmark_review_v1\reviewer_1\head.json'='d83aa4cbf8c27eeb26bb7f28309a807294c6ea0a7407fa385b76c0a2e958a863'
    'data\annotations\landmark_review_v1\reviewer_2\head.json'='44fa758fbf404d2859585b8a7eca3e0476831d6fba94f480e5a0c1c2d0b4b9cb'
    'data\annotations\identity_feedback_v1\head.json'='87da71ec527c500819a69584e5fd755a5bf5cba58c299dbda74f2eb9fc3400d5'
}
function Verify-Protected {
    foreach($entry in $protected.GetEnumerator()) {
        if((Get-FileHash -LiteralPath (Join-Path $target $entry.Key)).Hash.ToLowerInvariant() -ne $entry.Value) {throw 'Changed protected file'}
    }
}
Verify-Protected
$seen=@{}
foreach($pair in $pairs) {
    $resolved=[IO.Path]::GetFullPath($pair.dest)
    if(-not $resolved.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Outside project target'}
    if($seen.ContainsKey($resolved)) {throw 'Duplicate install target'}
    $seen[$resolved]=$true
    $pair.hash=(Get-FileHash -LiteralPath $pair.source).Hash
    if(Test-Path -LiteralPath $pair.dest) {
        $old=(Get-FileHash -LiteralPath $pair.dest).Hash
        $resume=$resolved -eq (Join-Path $target 'RESUME.md')
        $allowed=$resume -and $old -in @('4760F16A37BA2E39450BCA1A19D5BC686AEC903968C0A5241B00F568CCCF166D',
            '08050B5BC5FE9A810C29BA917362A983CF7B721E9D901BBB754AFB7BC258061C')
        if($resolved -eq (Join-Path $target 'docs\buctd_compare_v1.md') -and
            $old -eq '99149922A6943D5B925C252B6F4698ABC19F549264B4613B9D7F68BC66A47BAC') {$allowed=$true}
        if($old -ne $pair.hash -and -not $allowed) {throw "Changed destination: $resolved"}
        if($resume -and $old -ne $pair.hash) {
            $before=[IO.File]::ReadAllText($pair.dest).Replace("`r`n","`n")
            $after=[IO.File]::ReadAllText($pair.source).Replace("`r`n","`n")
            $marker=($before.Split("`n") | Where-Object {$_.StartsWith('## ')} | Select-Object -First 1)
            $start=$after.IndexOf($marker,[StringComparison]::Ordinal)
            if($start -lt 0 -or $after.Substring($start) -ne $before.Substring($before.IndexOf($marker,[StringComparison]::Ordinal))) {throw 'Previous resume changed'}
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
    if((Get-FileHash -LiteralPath $pair.dest).Hash -ne $pair.hash) {throw 'Installed hash mismatch'}
    $bytes+=(Get-Item -LiteralPath $pair.source).Length
}
Verify-Protected
$receipt=Join-Path $source 'output\buctd_install_v1'
if(-not (Test-Path -LiteralPath $receipt)) {New-Item -ItemType Directory -Path $receipt | Out-Null}
$record=[ordered]@{files=$pairs.Count;bytes=$bytes;protected_unchanged=$true;sha_equal=$true;installed=@($pairs | ForEach-Object {
    [ordered]@{path=$_.dest.Substring($target.Length+1);sha256=$_.hash.ToLowerInvariant()}
})}
$receiptPath=Join-Path $receipt 'install_manifest.json'
[IO.File]::WriteAllText($receiptPath,($record | ConvertTo-Json -Depth 20),$utf8)
$destReceipt=Join-Path $derived 'buctd_install_v1\install_manifest.json'
if(-not (Test-Path -LiteralPath (Split-Path -Parent $destReceipt))) {New-Item -ItemType Directory -Path (Split-Path -Parent $destReceipt) | Out-Null}
Copy-Item -LiteralPath $receiptPath -Destination $destReceipt -Force
if((Get-FileHash -LiteralPath $receiptPath).Hash -ne (Get-FileHash -LiteralPath $destReceipt).Hash) {throw 'Receipt mismatch'}
Write-Output "Installed $($pairs.Count) files, $bytes bytes; all SHA equal; protected originals unchanged"
