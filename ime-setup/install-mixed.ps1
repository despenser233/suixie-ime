$ErrorActionPreference='Stop'
$src='E:\AI\local\ime-setup\mixed-ime.py'
$dest='C:\Program Files (x86)\PIME\python\input_methods\suixie\ime.py'
$hash='D26BDE622D6445599B118BEEA5480A5448FB639661DFF3311CF0F85E17D9840C'
if ((Get-FileHash -LiteralPath $dest).Hash -ne 'D2F5D8A2F234AD9EC145025D9A73268582CA72F164C6B2DA4BC2A69F67D5EE80'){exit 2}
if ((Get-FileHash -LiteralPath $src).Hash -ne $hash){exit 3}
Copy-Item -LiteralPath $src -Destination $dest
if ((Get-FileHash -LiteralPath $dest).Hash -ne $hash){exit 4}
exit 0
