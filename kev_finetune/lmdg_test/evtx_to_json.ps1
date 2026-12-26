# work\<host>.evtx -> work\<host>.jsonl (needed event types only)
$w="$env:LMDG_DIR\work"
Get-ChildItem "$w\*.evtx" | Where-Object { -not (Test-Path ($_.FullName -replace 'evtx$','jsonl')) } | ForEach-Object -ThrottleLimit 6 -Parallel {
  $o=$_.FullName -replace 'evtx$','jsonl'; $sw=[IO.StreamWriter]::new("$o.tmp")
  Get-WinEvent -Path $_.FullName -Oldest -FilterXPath '*[System[(EventID=5156 or EventID=4624 or EventID=4625 or EventID=4648 or EventID=4688 or EventID=4672)]]' -ErrorAction SilentlyContinue | ForEach-Object {
    $x=[xml]$_.ToXml(); $r=[ordered]@{rid=$_.RecordId;id=$_.Id;t=$_.TimeCreated.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.fff')}
    foreach($d in $x.Event.EventData.Data){ if($d.Name -and $d.Name -notmatch 'FilterRTID|Layer|Remote.*ID|TransmittedServices|LmPackage|MandatoryLabel|KeyLength|LogonGuid'){$r[$d.Name]=$d.'#text'} }
    $sw.WriteLine(($r|ConvertTo-Json -Compress)) }
  $sw.Close(); Move-Item "$o.tmp" $o }
Get-ChildItem "$w\*.jsonl" | Select-Object Name,Length
