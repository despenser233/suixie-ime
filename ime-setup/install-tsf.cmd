@echo off
setlocal
title Suixie - Windows TSF installation
cd /d "%~dp0"
set "dest=%ProgramFiles(x86)%\PIME"
if exist "%dest%" (echo Existing PIME installation found. No files changed. & exit /b 10)
if not exist "%SystemRoot%\SysWOW64\regsvr32.exe" exit /b 11
echo Installing Suixie Pinyin to "%dest%"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "$ErrorActionPreference='Stop'; $dst=$env:dest; $items=Get-Content -Raw manifest.json | ConvertFrom-Json; if((Get-FileHash manifest.json).Hash -ne '8B440F873C0230CCBF26B69F9D219D19EFC85897DD735843715F3CB1A96F29D3'){throw 'Invalid manifest'}; New-Item -ItemType Directory -Path $dst | Out-Null; foreach($i in $items){$out=Join-Path $dst $i.file; [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($out)) | Out-Null; [IO.File]::Copy((Join-Path (Resolve-Path stage).Path $i.file),$out); if((Get-FileHash -LiteralPath $out).Hash -ne $i.sha){throw 'File hash mismatch'}}; foreach($f in 'x64\PIMETextService.dll','x86\PIMETextService.dll','PIMELauncher.exe'){if((Get-AuthenticodeSignature (Join-Path $dst $f)).Status -ne 'Valid'){throw 'Invalid signature'}}"
if errorlevel 1 exit /b 12
"%SystemRoot%\System32\regsvr32.exe" /s "%dest%\x64\PIMETextService.dll"
if errorlevel 1 exit /b 13
"%SystemRoot%\SysWOW64\regsvr32.exe" /s "%dest%\x86\PIMETextService.dll"
if errorlevel 1 (
 "%SystemRoot%\System32\regsvr32.exe" /s /u "%dest%\x64\PIMETextService.dll"
 exit /b 14
)
echo Registered Suixie Pinyin.
exit /b 0

