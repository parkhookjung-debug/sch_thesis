param([switch]$IncludeResume)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath('D:\Assign\JIUJITSU')
$stage = $PSScriptRoot
$names = @('cross_model_temporal_v1.py','cross_model_temporal_experiment_v1.py',
  'cross_model_temporal_audit_v1.py','cross_model_temporal_media_v1.py',
  'cross_model_temporal_repair_v1.py','cross_model_temporal_report_repair_v1.py',
  'test_cross_model_temporal_v1.py','upper_duplicate_v1.py',
  'upper_duplicate_experiment_v1.py','test_upper_duplicate_v1.py',
  'test_raft_flow_prior.py','cross_model_temporal_verify_v1.py')
$items = @()
foreach ($name in $names) {
  $items += @{ Source = $name; Target = "tools\two_athlete\$name" }
}
$items += @{ Source = 'cross_model_temporal_v1.md'; Target = 'docs\cross_model_temporal_v1.md' }
foreach ($name in @('new_source_evidence_sources_v1.json','new_source_evidence_sources_v2.json',
  'cross_model_temporal_raw_review_v1.json')) {
  $items += @{ Source = $name; Target = "configs\$name" }
}
if ($IncludeResume) {
  $expected = '6BD151BF8ADE838A4A5955A8E89E8E1FE9F6A496CBABE9BBDDE2B31FE467D4FD'
  $current = (Get-FileHash -LiteralPath (Join-Path $root 'RESUME.md')).Hash
  $new = (Get-FileHash -LiteralPath (Join-Path $stage 'RESUME.md')).Hash
  if ($current -ne $expected -and $current -ne $new) { throw 'RESUME changed externally; preserve it' }
  $items += @{ Source = 'RESUME.md'; Target = 'RESUME.md' }
}
$receipts = @()
foreach ($item in $items) {
  $source = Join-Path $stage $item.Source
  $target = [IO.Path]::GetFullPath((Join-Path $root $item.Target))
  if (-not $target.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Out-of-root target' }
  $sha = (Get-FileHash -LiteralPath $source).Hash
  if ((Test-Path -LiteralPath $target) -and $item.Target -ne 'RESUME.md' -and
      (Get-FileHash -LiteralPath $target).Hash -ne $sha) { throw "Existing destination differs: $target" }
  New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($target)) -Force | Out-Null
  Copy-Item -LiteralPath $source -Destination $target -Force
  if ((Get-FileHash -LiteralPath $target).Hash -ne $sha) { throw 'Copy verification failed' }
  $receipts += @{ path = $target; sha256 = $sha; bytes = (Get-Item -LiteralPath $target).Length }
}
$folder = Join-Path $root 'data\derived\two_athlete\cross_model_temporal_install_v1'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$name = if ($IncludeResume) { 'final.json' } else { 'initial.json' }
@{ files = $receipts; count = $receipts.Count; resume_included = $IncludeResume.IsPresent;
   operating_weights_changed = $false; prior_artifacts_reverted = $false } |
  ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $folder $name) -Encoding utf8
Write-Output "Installed and SHA-verified $($receipts.Count) files"
