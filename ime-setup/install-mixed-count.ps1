$ErrorActionPreference='Stop'
$src='E:\AI\local\suixie-ime\python\input_methods\suixie'
$d='C:\Program Files (x86)\PIME\python\input_methods\suixie'
if ((Get-FileHash "$d\ime.py").Hash -ne 'D26BDE622D6445599B118BEEA5480A5448FB639661DFF3311CF0F85E17D9840C'){exit 2}
if ((Get-FileHash "$d\rime_engine.py").Hash -ne 'D84444A952927B07C69AD0D4178076C605A93A5F00046C0D23B1B325F7B6CB04'){exit 2}
if ((Get-FileHash "$src\ime.py").Hash -ne '02BCB57332325FE51D022A659961BC9E2029466FDFD2B976812CA2FE28636F66'){exit 3}
if ((Get-FileHash "$src\rime_engine.py").Hash -ne '4EB203FABE43EBA40099E1655E1EF18728AAF7905B7EDCC72258E34ACAFCCE37'){exit 3}
Copy-Item -LiteralPath "$src\rime_engine.py","$src\ime.py" -Destination $d
exit 0
