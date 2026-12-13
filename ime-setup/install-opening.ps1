$ErrorActionPreference='Stop'
$src='E:\AI\local\suixie-ime\python\input_methods\suixie\ime.py'
$dest='C:\Program Files (x86)\PIME\python\input_methods\suixie\ime.py'
$hash='A7E545C28951EC0EF220F14D18A662B48B715A70B4F0063C67CA9A237C9B9D8F'
if ((Get-FileHash -LiteralPath $dest).Hash -ne '02BCB57332325FE51D022A659961BC9E2029466FDFD2B976812CA2FE28636F66'){exit 2}
if ((Get-FileHash -LiteralPath $src).Hash -ne $hash){exit 3}
Copy-Item -LiteralPath $src -Destination $dest
if ((Get-FileHash -LiteralPath $dest).Hash -ne $hash){exit 4}
exit 0
