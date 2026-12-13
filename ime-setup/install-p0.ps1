$ErrorActionPreference='Stop'
$s='E:\AI\local\suixie-ime\python\input_methods\suixie'
$d='C:\Program Files (x86)\PIME\python\input_methods\suixie'
if ((Get-FileHash "$d\ime.py").Hash -ne 'A7E545C28951EC0EF220F14D18A662B48B715A70B4F0063C67CA9A237C9B9D8F' -or (Test-Path "$d\rerank.py")) {exit 2}
$checks=[ordered]@{'rerank.py'='36CC48F3F5700744E7BA353C1213EA172E6FD205B83BF1C2D1BAB10CBBCE87A9';'ime.py'='DE2FDCEE04D251CD0ECB83C14F95D1BAE3369E4B158126EBC0BA2C90B9BEAA0B'}
foreach($f in $checks.Keys){if((Get-FileHash "$s\$f").Hash -ne $checks[$f]){exit 3}}
foreach($f in $checks.Keys){
 Copy-Item -LiteralPath "$s\$f" -Destination "$d\$f"
 if((Get-FileHash "$d\$f").Hash -ne $checks[$f]){exit 4}
}
exit 0
