<#
.SYNOPSIS
    One-click deployment and sync script for Suixie Pinyin IME on Windows.

.DESCRIPTION
    Sets up a new Windows machine from a fresh clone of https://github.com/despenser233/suixie-ime.git:
      1. Registers the install directory in %LOCALAPPDATA%\SuixieIME\root.txt (no hardcoded paths)
      2. Restores suixie-plugin source files into suixie-ime\ if missing
      3. Creates qwen35-env virtualenv and installs requirements.txt (plus optional LoRA training deps)
      4. Installs pinyin2hanzi==0.1.1 into suixie-ime\python\input_methods\suixie\vendor
      5. Downloads llama.cpp b13171 Vulkan x64 binaries and verifies llama.dll SHA-256
      6. Downloads iDvel/rime-ice dictionaries and builds pinyin_simp.dict.yaml
      7. Downloads Qwen3.5-2B-Base-Q4_K_M.gguf (unless -SkipModel or already present)
      8. Installs/syncs the Suixie plugin into C:\Program Files (x86)\PIME and restarts PIME

.EXAMPLE
    .\setup.ps1
    Full setup on a new PC (run in Administrator PowerShell to sync into Program Files).

.EXAMPLE
    .\setup.ps1 -HfMirror
    Use hf-mirror.com for Hugging Face downloads.

.EXAMPLE
    .\setup.ps1 -SyncOnly
    Only update root.txt and sync plugin source files to PIME (Administrator PowerShell).

.EXAMPLE
    .\setup.ps1 -DryRun
    Inspect what setup.ps1 would do without downloading or modifying files.
#>
[CmdletBinding()]
param(
    [switch]$SyncOnly,
    [switch]$WithTrain,
    [switch]$SkipModel,
    [switch]$SkipPime,
    [switch]$HfMirror,
    [switch]$Launch,
    [switch]$DryRun,
    [ValidateSet("0.8b", "2b")]
    [string]$Model = "0.8b",
    [string]$PythonExe = "",
    [string]$ModelUrl = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvDir = Join-Path $Root "qwen35-env"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$PluginSrc = Join-Path $Root "suixie-ime\python\input_methods\suixie"
$PimeDir = "${env:ProgramFiles(x86)}\PIME"
$PimePluginDst = Join-Path $PimeDir "python\input_methods\suixie"
$ConfigDir = Join-Path $env:LOCALAPPDATA "SuixieIME"
$RootPointer = Join-Path $ConfigDir "root.txt"

$LlamaUrl = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-win-vulkan-x64.zip"
$LlamaDllSha = "487bdf111f932819f892907f4b66c0dac21a4bb8380374ed1f42b931cecd10c2"
$PimeInstallerUrl = "https://github.com/EasyIME/PIME/releases/download/v2.0.0-beta6/PIME-2.0.0-beta6-setup.exe"
$RimeIceBase = "https://raw.githubusercontent.com/iDvel/rime-ice/main/cn_dicts"
$HfHost = if ($HfMirror) { "https://hf-mirror.com" } else { "https://huggingface.co" }
if ($Model -eq "2b") {
    $ModelFileName = "Qwen3.5-2B-Base-Q4_K_M.gguf"
    $ModelIndex = 2
    if (-not $ModelUrl) {
        $ModelUrl = "$HfHost/aashish1904/Qwen3.5-2B-Base-GGUF/resolve/main/Qwen3.5-2B-Base.Q4_K_M.gguf"
    }
} else {
    $ModelFileName = "Qwen3.5-0.8B-Base-Q4_K_M.gguf"
    $ModelIndex = 1
    if (-not $ModelUrl) {
        $ModelUrl = "$HfHost/mradermacher/Qwen3.5-0.8B-Base-GGUF/resolve/main/Qwen3.5-0.8B-Base.Q4_K_M.gguf"
    }
}

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Invoke-Download([string]$Url, [string]$OutFile) {
    if ($DryRun) {
        Write-Host "[DryRun] Download $Url -> $OutFile"
        return
    }
    $dir = Split-Path -Parent $OutFile
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    Write-Host "Downloading $Url ..."
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
    }
}

# 1. Register install root pointer
Write-Step "1. Registering project root in $RootPointer"
if ($DryRun) {
    Write-Host "[DryRun] Write '$Root' -> $RootPointer"
} else {
    New-Item -ItemType Directory -Path $ConfigDir -Force | Out-Null
    Set-Content -LiteralPath $RootPointer -Value $Root -Encoding UTF8 -NoNewline
    Write-Host "Registered root: $Root"
}

if (-not $SyncOnly) {
    # 2. Ensure suixie-plugin source files exist
    Write-Step "2. Checking Suixie PIME plugin sources"
    if (-not (Test-Path (Join-Path $PluginSrc "ime.py"))) {
        $subDir = Join-Path $Root "suixie-ime"
        $pluginZipUrl = "https://github.com/despenser233/suixie-ime/archive/refs/heads/suixie-plugin.zip"
        if ($DryRun) {
            Write-Host "[DryRun] Fetch suixie-plugin (git archive or zip download) into $subDir"
        } else {
            New-Item -ItemType Directory -Path $subDir -Force | Out-Null
            $archiveZip = Join-Path $env:TEMP "suixie-plugin.zip"
            $usedGit = $false
            if ((Test-Path (Join-Path $Root ".git")) -and (Get-Command git -ErrorAction SilentlyContinue)) {
                Push-Location $Root
                try {
                    git fetch origin suixie-plugin
                    if ($LASTEXITCODE -eq 0) {
                        git archive --format=zip -o $archiveZip origin/suixie-plugin
                        if ($LASTEXITCODE -eq 0) {
                            Expand-Archive -LiteralPath $archiveZip -DestinationPath $subDir -Force
                            $usedGit = $true
                        }
                    }
                } finally {
                    Pop-Location
                }
            }
            if (-not $usedGit) {
                Invoke-Download $pluginZipUrl $archiveZip
                $tmpExtract = Join-Path $env:TEMP "suixie-plugin-extract"
                if (Test-Path $tmpExtract) { Remove-Item $tmpExtract -Recurse -Force }
                Expand-Archive -LiteralPath $archiveZip -DestinationPath $tmpExtract -Force
                $inner = Get-ChildItem -Path $tmpExtract -Directory | Select-Object -First 1
                if (-not $inner) { throw "Unexpected archive layout for suixie-plugin.zip" }
                Copy-Item -Path (Join-Path $inner.FullName "*") -Destination $subDir -Recurse -Force
                Remove-Item $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
            }
            Remove-Item $archiveZip -Force -ErrorAction SilentlyContinue
            Write-Host "Extracted suixie-plugin into $subDir"
        }
    } else {
        Write-Host "Plugin sources already present at $PluginSrc"
    }

    # 3. Create Python venv and install requirements
    Write-Step "3. Setting up Python virtual environment ($VenvDir)"
    if (-not (Test-Path $VenvPy)) {
        if (-not $PythonExe) {
            foreach ($cand in @("python", "py")) {
                $cmd = Get-Command $cand -ErrorAction SilentlyContinue
                if ($cmd) { $PythonExe = $cand; break }
            }
        }
        if (-not $PythonExe) {
            if ($DryRun) {
                Write-Host "[DryRun] Python not found; would install Python 3.12 via winget"
            } elseif (Get-Command winget -ErrorAction SilentlyContinue) {
                Write-Host "Python not found. Installing Python 3.12 via winget..."
                & winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
                $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
                $PythonExe = "python"
            } else {
                throw "Python 3.10+ not found. Please install Python 3.12 from https://www.python.org/downloads/ (check 'Add python.exe to PATH') and re-run."
            }
        }
        if ($DryRun) {
            Write-Host "[DryRun] $PythonExe -m venv $VenvDir"
        } else {
            if ($PythonExe -eq "py") {
                & py -3 -m venv $VenvDir
            } else {
                & $PythonExe -m venv $VenvDir
            }
            if ($LASTEXITCODE -ne 0) { throw "Failed to create venv with $PythonExe" }
        }
    } else {
        Write-Host "Virtualenv already exists: $VenvPy"
    }
    if ($DryRun) {
        Write-Host "[DryRun] Check runtime imports (numpy, PIL, PySide6, comtypes); install requirements.txt if missing"
        if ($WithTrain) { Write-Host "[DryRun] pip install torch (cu118) + requirements-train.txt" }
    } else {
        $PipMirrorArgs = if ($HfMirror) { @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple") } else { @() }
        $checkCode = "import sys; sys.path[:0]=[r'$Root\ui-runtime', r'$Root\desktop-deps']; import numpy, PIL, PySide6, comtypes"
        & $VenvPy -c $checkCode 2>$null
        $HasDeps = ($LASTEXITCODE -eq 0)
        if ($HasDeps -and -not $WithTrain) {
            Write-Host "Core Python dependencies already available; skipping pip install."
        } else {
            if (-not $HasDeps) {
                & $VenvPy -m pip install @PipMirrorArgs -r (Join-Path $Root "requirements.txt")
                if ($LASTEXITCODE -ne 0) { throw "pip install requirements.txt failed" }
            }
            if ($WithTrain) {
                Write-Host "Installing optional LoRA training dependencies (CUDA PyTorch + transformers + gguf)..."
                & $VenvPy -m pip install torch --index-url https://download.pytorch.org/whl/cu118
                & $VenvPy -m pip install @PipMirrorArgs -r (Join-Path $Root "requirements-train.txt")
                if ($LASTEXITCODE -ne 0) { throw "pip install requirements-train.txt failed" }
            }
        }
    }

    # 4. Install pinyin2hanzi vendor package for PIME plugin
    Write-Step "4. Checking Pinyin2Hanzi vendor dependency"
    $VendorDir = Join-Path $PluginSrc "vendor"
    if (-not (Test-Path (Join-Path $VendorDir "Pinyin2Hanzi\data\dag_phrase.json"))) {
        if ($DryRun) {
            Write-Host "[DryRun] pip install pinyin2hanzi==0.1.1 --target $VendorDir"
        } else {
            New-Item -ItemType Directory -Path $VendorDir -Force | Out-Null
            $PipMirrorArgs = if ($HfMirror) { @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple") } else { @() }
            & $VenvPy -m pip install @PipMirrorArgs "pinyin2hanzi==0.1.1" --target $VendorDir --no-deps
            if ($LASTEXITCODE -ne 0) { throw "Failed to install pinyin2hanzi==0.1.1" }
        }
    } else {
        Write-Host "Pinyin2Hanzi already present."
    }

    # 5. Download llama.cpp b13171 Vulkan x64
    Write-Step "5. Checking llama.cpp b13171 Vulkan x64 runtime"
    $VulkanDir = Join-Path $Root "vulkan"
    $LlamaDll = Join-Path $VulkanDir "llama.dll"
    $NeedLlama = $true
    if (Test-Path $LlamaDll) {
        $hash = (Get-FileHash -LiteralPath $LlamaDll -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -eq $LlamaDllSha) {
            Write-Host "vulkan\llama.dll verified (b13171 Vulkan x64)."
            $NeedLlama = $false
        } else {
            Write-Warning "Existing vulkan\llama.dll SHA-256 mismatch ($hash); re-downloading b13171."
        }
    }
    if ($NeedLlama) {
        $zipPath = Join-Path $env:TEMP "llama-b13171-bin-win-vulkan-x64.zip"
        Invoke-Download $LlamaUrl $zipPath
        if (-not $DryRun) {
            New-Item -ItemType Directory -Path $VulkanDir -Force | Out-Null
            Expand-Archive -LiteralPath $zipPath -DestinationPath $VulkanDir -Force
            Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
            $hash = (Get-FileHash -LiteralPath $LlamaDll -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($hash -ne $LlamaDllSha) {
                throw "Downloaded llama.dll SHA-256 mismatch: $hash (expected $LlamaDllSha)"
            }
            Write-Host "Extracted and verified llama.cpp b13171 in $VulkanDir"
        }
    }

    # 6. Download iDvel/rime-ice dictionaries and build pinyin_simp.dict.yaml
    Write-Step "6. Checking Rime dictionary (iDvel/rime-ice)"
    $DictTarget = Join-Path $PluginSrc "rime_core\data\pinyin_simp.dict.yaml"
    $RimeIceDir = Join-Path $Root "ime-setup\rime-ice"
    if (-not (Test-Path $DictTarget)) {
        foreach ($name in @("8105.dict.yaml", "base.dict.yaml", "ext.dict.yaml")) {
            $dst = Join-Path $RimeIceDir $name
            if (-not (Test-Path $dst)) {
                Invoke-Download "$RimeIceBase/$name" $dst
            }
        }
        if ($DryRun) {
            Write-Host "[DryRun] $VenvPy ime-setup\build_rime_ice_dict.py"
        } else {
            & $VenvPy (Join-Path $Root "ime-setup\build_rime_ice_dict.py")
            if ($LASTEXITCODE -ne 0) { throw "build_rime_ice_dict.py failed" }
        }
    } else {
        Write-Host "Rime dictionary already built: $DictTarget"
    }

    # 7. Download default Qwen3.5 GGUF model (default: 0.8B Base Q4_K_M, ~529 MB)
    Write-Step "7. Checking Qwen3.5 GGUF model ($ModelFileName)"
    $ModelPath = Join-Path $Root $ModelFileName
    $HasAnyModel = (Get-ChildItem -Path $Root -Filter "Qwen3.5-*.gguf" -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0
    if ($SkipModel) {
        Write-Host "Skipped model download (-SkipModel)."
    } elseif ($HasAnyModel) {
        Write-Host "Found existing Qwen3.5 GGUF model(s) in $Root."
    } else {
        Invoke-Download $ModelUrl $ModelPath
        $SettingsFile = Join-Path $Root "settings.json"
        if (-not $DryRun -and -not (Test-Path $SettingsFile)) {
            "{`"model`":$ModelIndex}" | Set-Content -LiteralPath $SettingsFile -Encoding UTF8
            Write-Host "Created default settings.json (model=${ModelIndex}: $ModelFileName)."
        }
    }
}

# 8. Install / sync PIME plugin
if (-not $SkipPime) {
    Write-Step "8. Syncing Suixie plugin to PIME ($PimePluginDst)"
    if (-not (Test-Path $PimeDir)) {
        Write-Warning "PIME is not installed at $PimeDir."
        $installer = Join-Path $Root "ime-setup\PIME-2.0.0-beta6-setup.exe"
        if (-not (Test-Path $installer)) {
            Invoke-Download $PimeInstallerUrl $installer
        }
        if ($DryRun) {
            Write-Host "[DryRun] Launch $installer (please install PIME with Rime enabled, then re-run .\setup.ps1 -SyncOnly)"
        } else {
            Write-Host "Launching PIME installer. Please complete installation (keep Rime checked), then press Enter to continue..."
            Start-Process -FilePath $installer -Wait
        }
    }

    # Embedded PIME is CPython 3.15 x86, separate from the desktop venv.
    $NpTarget = Join-Path $PluginSrc "vendor\np315"
    if (-not (Test-Path (Join-Path $NpTarget "numpy\__init__.py")) -and -not $DryRun) {
        & $VenvPy -m pip install --only-binary=:all: --no-deps --no-compile --platform win32 --implementation cp --python-version 3.15 --abi cp315 --target $NpTarget "numpy==2.5.5"
        if ($LASTEXITCODE -ne 0) { throw "Failed to install 32-bit NumPy for PIME" }
    }

    # Copy rime.dll & essay.txt from PIME's bundled rime plugin if missing locally
    $LocalRimeDll = Join-Path $PluginSrc "rime_core\rime.dll"
    $LocalEssay = Join-Path $PluginSrc "rime_core\data\essay.txt"
    $PimeRimeDir = Join-Path $PimeDir "python\input_methods\rime"
    if (-not (Test-Path $LocalRimeDll) -and (Test-Path (Join-Path $PimeRimeDir "rime.dll"))) {
        if ($DryRun) { Write-Host "[DryRun] Copy rime.dll from PIME" }
        else { Copy-Item (Join-Path $PimeRimeDir "rime.dll") $LocalRimeDll -Force }
    }
    if (-not (Test-Path $LocalEssay) -and (Test-Path (Join-Path $PimeRimeDir "data\essay.txt"))) {
        if ($DryRun) { Write-Host "[DryRun] Copy essay.txt from PIME" }
        else { Copy-Item (Join-Path $PimeRimeDir "data\essay.txt") $LocalEssay -Force }
    }

    if ($DryRun) {
        Write-Host "[DryRun] Sync $PluginSrc -> $PimePluginDst and restart PIME python.exe"
    } elseif (-not (Test-IsAdmin)) {
        Write-Warning "Administrator privileges are required to write to '$PimePluginDst'."
        Write-Host "Re-run in an elevated PowerShell:" -ForegroundColor Yellow
        Write-Host "  powershell -ExecutionPolicy Bypass -File `"$Root\setup.ps1`" -SyncOnly" -ForegroundColor Yellow
    } else {
        New-Item -ItemType Directory -Path $PimePluginDst -Force | Out-Null
        New-Item -ItemType Directory -Path (Join-Path $PimePluginDst "rime_core\data") -Force | Out-Null
        $pyFiles = @("__init__.py","bridge.py","growing_page.py","en_dict.py","en_words.txt","habits.py","ime.json","ime.py","icon.ico","incremental_decode.py","paths.py","personal_vocab.py","pinyin.py","private_store.py","rerank.py","rime_engine.py","sentence_capture.py","shadow_eval.py","idle_ranker.py","user_words.py")
        $missingPy = @()
        foreach ($f in $pyFiles) {
            if (-not (Test-Path (Join-Path $PluginSrc $f))) { $missingPy += $f }
        }
        if ($missingPy.Count -gt 0) {
            throw "Missing required Suixie plugin file(s): $($missingPy -join ', ')"
        }
        foreach ($f in $pyFiles) {
            Copy-Item (Join-Path $PluginSrc $f) $PimePluginDst -Force
        }
        Copy-Item (Join-Path $PluginSrc "rime_core\__init__.py") (Join-Path $PimePluginDst "rime_core\") -Force
        if (Test-Path $LocalRimeDll) {
            Copy-Item $LocalRimeDll (Join-Path $PimePluginDst "rime_core\") -Force
        }
        foreach ($d in @("default.yaml","essay.txt","pinyin_simp.dict.yaml","pinyin_simp.schema.yaml","suixie_full.schema.yaml","symbols.yaml")) {
            $srcData = Join-Path $PluginSrc "rime_core\data\$d"
            if (Test-Path $srcData) { Copy-Item $srcData (Join-Path $PimePluginDst "rime_core\data\") -Force }
        }
        $vendorSrc = Join-Path $PluginSrc "vendor"
        if (Test-Path $vendorSrc) {
            $vendorDst = Join-Path $PimePluginDst "vendor"
            New-Item -ItemType Directory -Force -Path $vendorDst | Out-Null
            foreach ($pkg in Get-ChildItem -LiteralPath $vendorSrc) {
                # Loaded NumPy extension modules are locked by the running backend.
                if ($pkg.Name -eq "np315" -and (Test-Path (Join-Path $vendorDst "np315\numpy-2.5.5.dist-info\METADATA"))) { continue }
                Copy-Item -LiteralPath $pkg.FullName -Destination $vendorDst -Recurse -Force
            }
        }
        Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "*PIME*" } | Stop-Process -Force
        # Prebuild Rime/char-pinyin caches so the first logon after a sync does
        # not have to perform the 15-22s cold build on the user's first key.
        $PimePython = Join-Path $PimeDir "python\python3\python.exe"
        $PrebuildScript = Join-Path $Root "ime-setup\prebuild_pime.py"
        if ((Test-Path -LiteralPath $PimePython) -and (Test-Path -LiteralPath $PrebuildScript)) {
            Write-Host "Prebuilding PIME Rime caches (first run after an update may take 15-20s)..."
            & $PimePython -B $PrebuildScript
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "PIME cache prebuild failed; the logon prewarm will retry it in the background."
            }
        }
        Write-Host "Synced Suixie plugin to $PimePluginDst and restarted PIME." -ForegroundColor Green
    }
}

# 9. Install the per-user logon prewarm shortcut (no elevation needed).
$PrewarmInstaller = Join-Path $Root "ime-setup\install-prewarm.ps1"
if (Test-Path -LiteralPath $PrewarmInstaller) {
    if ($DryRun) {
        Write-Host "[DryRun] Install PIME prewarm startup shortcut via $PrewarmInstaller"
    } elseif (Test-Path -LiteralPath (Join-Path $PimeDir "PIMELauncher.exe")) {
        & $PrewarmInstaller -Root $Root
    }
}

Write-Step "Done!"
Write-Host "Launch settings center: $Root\desktop-predict.bat"
Write-Host "Press Win + Space to switch to Suixie Pinyin."
if ($Launch -and -not $DryRun) {
    $launcher = Join-Path $Root "desktop-predict.bat"
    if (Test-Path $launcher) {
        Start-Process -FilePath $launcher -WorkingDirectory $Root
    }
}
