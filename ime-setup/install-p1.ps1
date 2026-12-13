$ErrorActionPreference='Stop'
$src='E:\AI\local\suixie-ime\python\input_methods\suixie\bridge.py'
$dest='C:\Program Files (x86)\PIME\python\input_methods\suixie\bridge.py'
$hash='CE39E2B48357FDC6218169E8BCECD9CD55986A8BD72496F65EFBFB0156CA790D'
if ((Get-FileHash -LiteralPath $dest).Hash -ne '10735F4D7B1B1856D68B57FD40981AF1765B90FA87E131124245E0BF8C419E59'){exit 2}
if ((Get-FileHash -LiteralPath $src).Hash -ne $hash){exit 3}
Copy-Item -LiteralPath $src -Destination $dest
if ((Get-FileHash -LiteralPath $dest).Hash -ne $hash){exit 4}
exit 0
