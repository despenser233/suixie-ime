$ErrorActionPreference='Stop'
$src='E:\AI\local\suixie-ime\python\input_methods\suixie\ime.py'
$dest='C:\Program Files (x86)\PIME\python\input_methods\suixie\ime.py'
$hash='133CB27792A4C9C449402D21255235DEEB4C4550C14FBF4F2BA0D84C44C6EBAB'
if ((Get-FileHash -LiteralPath $dest).Hash -ne '4829F12F5148E6D142CA924EA51F94D8EA19CA653881C888437DA98C41D58DF1'){exit 2}
if ((Get-FileHash -LiteralPath $src).Hash -ne $hash){exit 3}
Copy-Item -LiteralPath $src -Destination $dest
if ((Get-FileHash -LiteralPath $dest).Hash -ne $hash){exit 4}
exit 0
