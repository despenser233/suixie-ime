$ErrorActionPreference='Stop'
$src='E:\AI\local\suixie-ime\python\input_methods\suixie\ime.py'
$dest='C:\Program Files (x86)\PIME\python\input_methods\suixie\ime.py'
$hash='4829F12F5148E6D142CA924EA51F94D8EA19CA653881C888437DA98C41D58DF1'
if ((Get-FileHash -LiteralPath $dest).Hash -ne '6244B7165CDF89901F53FFD5C235088F9834AEB703AC15216C8387F3A28FC5BC'){exit 2}
if ((Get-FileHash -LiteralPath $src).Hash -ne $hash){exit 3}
Copy-Item -LiteralPath $src -Destination $dest
if ((Get-FileHash -LiteralPath $dest).Hash -ne $hash){exit 4}
exit 0
