$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$target = [IO.Path]::GetFullPath('D:\Assign\JIUJITSU')
if (-not (Test-Path -LiteralPath $target -PathType Container)) { throw 'Missing project' }
$pairs = @()
foreach ($name in @('early_upper_conditioning.py','early_upper_experiment.py','early_upper_video.py','early_upper_audit.py','test_early_upper_conditioning.py','test_early_upper_audit.py','harmony_subset.py')) {
    $pairs += @{ Source=(Join-Path $source $name); Target=(Join-Path $target "tools\two_athlete\$name") }
}
foreach ($name in @('early_sources_v1.json','early_visual_review_v1.json')) {
    $pairs += @{ Source=(Join-Path $source $name); Target=(Join-Path $target "config\$name") }
}
$pairs += @{ Source=(Join-Path $source 'early_upper_v1.md'); Target=(Join-Path $target 'docs\early_upper_v1.md') }
$pairs += @{ Source=(Join-Path $source 'RESUME.md'); Target=(Join-Path $target 'RESUME.md') }
$original = @{
    'RESUME.md'='AC5B53CB10FCAE09234F0F9B111156205F1877DE03FC280A70BC2233EE4013F1'
    'tools\two_athlete\harmony_subset.py'='0DB0C5E199332C7674BFF8FA1345411BD0D28E10EEEDB114CDD01DC6C090746E'
}
$folders = @('early_upper_prefix_v1','early_upper_late_v1','early_upper_zero_v1','early_upper_prompt_v1','early_upper_prompt_direct_v1','early_upper_video_prefix_v1','early_upper_video_compare_v1','early_upper_audit_v2')
$artifactCount=0; $artifactBytes=[long]0
foreach ($name in $folders) {
    $base=[IO.Path]::GetFullPath((Join-Path $source "output\$name"))
    foreach ($file in (Get-ChildItem -LiteralPath $base -File -Recurse)) {
        if ($file.Name -eq '.running.lock') { throw 'Experiment still running' }
        $relative=$file.FullName.Substring($base.Length+1)
        $pairs += @{ Source=$file.FullName; Target=(Join-Path $target "data\derived\two_athlete\$name\$relative") }
        $artifactCount++; $artifactBytes+=$file.Length
    }
}
# Preflight every destination before copying any research output.
foreach ($pair in $pairs) {
    $resolved=[IO.Path]::GetFullPath($pair.Target)
    if (-not $resolved.StartsWith($target+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Destination outside project' }
    $pair.Hash=(Get-FileHash -LiteralPath $pair.Source -Algorithm SHA256).Hash
    if (Test-Path -LiteralPath $pair.Target) {
        $old=(Get-FileHash -LiteralPath $pair.Target -Algorithm SHA256).Hash
        $relative=$resolved.Substring($target.Length+1)
        if ($old -ne $pair.Hash -and (-not $original.ContainsKey($relative) -or $old -ne $original[$relative])) {
            throw "Existing destination changed: $relative"
        }
        if ($relative -eq 'RESUME.md' -and $old -ne $pair.Hash) {
            $next=[IO.File]::ReadAllText($pair.Source).Replace("`r`n","`n")
            $before=[IO.File]::ReadAllText($pair.Target).Replace("`r`n","`n")
            $marker=($before.Split("`n") | Where-Object { $_.StartsWith('## ') } | Select-Object -First 1)
            $start=$next.IndexOf($marker,[StringComparison]::Ordinal)
            if ($start -lt 0 -or $next.Substring($start) -ne $before.Substring($before.IndexOf($marker,[StringComparison]::Ordinal))) { throw 'Previous resume text changed' }
        }
    }
}
foreach ($pair in $pairs) {
    $parent=Split-Path -Parent $pair.Target
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    if (-not (Test-Path -LiteralPath $pair.Target) -or (Get-FileHash -LiteralPath $pair.Target -Algorithm SHA256).Hash -ne $pair.Hash) {
        Copy-Item -LiteralPath $pair.Source -Destination $pair.Target -Force
    }
    if ((Get-FileHash -LiteralPath $pair.Target -Algorithm SHA256).Hash -ne $pair.Hash) { throw 'Installed hash mismatch' }
}
Write-Output "Verified manual files=11; artifact folders=8; artifact files=$artifactCount; artifact bytes=$artifactBytes; total installed files=$($pairs.Count)"
