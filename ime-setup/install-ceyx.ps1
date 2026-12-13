$ErrorActionPreference='Stop'
$src='E:\AI\local\suixie-ime\python\input_methods\suixie\rime_core\data\pinyin_simp.dict.yaml'
$dest='C:\Program Files (x86)\PIME\python\input_methods\suixie\rime_core\data\pinyin_simp.dict.yaml'
$hash='760F056DB636671FAA052C614E286002FC2D6E9EFC692ECE5B1C126ABE4930F7'
if ((Get-FileHash -LiteralPath $dest).Hash -ne '57CE24219DC65F49982591D03BC01DB9FF6DCC94452FE3F664F2DA2B32F4BC33'){exit 2}
if ((Get-FileHash -LiteralPath $src).Hash -ne $hash){exit 3}
Copy-Item -LiteralPath $src -Destination $dest
if ((Get-FileHash -LiteralPath $dest).Hash -ne $hash){exit 4}
exit 0
