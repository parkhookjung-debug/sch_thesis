$ErrorActionPreference = 'Stop'
$app = $null
try {
    $app = New-Object -ComObject Hword.Application
    $app.Visible = $false
    $app | Get-Member | Where-Object { $_.Name -match 'Documents|Quit|Visible|Version|DisplayAlerts|Export' } | Select-Object Name,MemberType,Definition | Format-Table -Wrap
    $app.Documents | Get-Member | Where-Object { $_.Name -match 'Open|Add|Count' } | Select-Object Name,Definition | Format-Table -Wrap
} finally {
    if ($null -ne $app) { $app.Quit() }
}
