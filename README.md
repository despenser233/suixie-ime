# 随写拼音输入法（Suixie Pinyin IME）

基于 Windows TSF（PIME + Rime 雾凇词库）与本地 Qwen3.5（`llama.cpp` Vulkan 常驻推理）的本地个性化 AI 拼音输入法。

当前[项目计划](PLAN.md)聚焦首选识别准确率，优先解决多词组合召回、候选池覆盖和错误归因。

## 仓库结构（双仓库管理）

- **远程仓库**：https://github.com/despenser233/suixie-ime.git
  - `main` 分支：根仓库（`E:\AI\local`）
  - `suixie-plugin` 分支：输入法插件子仓库（`E:\AI\local\suixie-ime` 的 `suixie-local` 分支）
- **根仓库（本目录 `E:\AI\local`）**：本地 AI 推理常驻服务、可视化设置中心（PySide6）、个人整句 LoRA 微调脚本、词库构建脚本与测试套件。
  - 核心运行模块：`suixie.pyw`、`ime_worker.py`、`native_predict.py`、`initial_index.py`、`completions.py`、`candidate_filter.py`、`candidate_bar.py`、`preferences.py`、`learning.py`、`private_store.py`、`train_personal.py`、`associations.py`、`context_sample.py`、`popup_position.py`、`desktop_predict.py`、`native_edit.py`
  - 词库构建脚本：`ime-setup/build_rime_ice_dict.py`
  - 测试套件：`tests/`
- **输入法插件子仓库（`suixie-ime/`）**：
  - 上游基点：`EasyIME/PIME` `master` (`cb496f0c7ba3d953000d012e3f9f0240cbdf1fcf`)
  - 本地自研分支：`suixie-local`（基线提交 `c07d51c`，仅跟踪 `SUIXIE.md` 与 `python/input_methods/suixie/` 核心源码及 YAML 方案，不向 PIME 上游推送）

## 新电脑一键部署（Windows）

### 方式一：零命令双击安装（推荐，无需安装 Git）

1. 打开 https://github.com/despenser233/suixie-ime → 点击绿色 **`Code`** → **`Download ZIP`** → 解压到任意文件夹；
2. 双击目录中的 **`install.bat`**，在弹出的管理员权限提示中点「是」；
3. 脚本会自动安装 Python（如缺失）、下载运行时/词库/`Qwen3.5-0.8B-Base` 4-bit 量化模型（约 529 MB）、安装并同步 PIME 输入法，完成后自动打开设置中心，按 `Win + 空格` 即可切换使用。

### 方式二：PowerShell 命令行安装

```powershell
git clone https://github.com/despenser233/suixie-ime.git
cd suixie-ime
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -HfMirror
```

常用参数：
- **国内镜像下载模型**：`.\setup.ps1 -HfMirror`
- **同时安装本地 LoRA 微调依赖（CUDA PyTorch）**：`.\setup.ps1 -WithTrain`
- **已有目录仅同步插件到 PIME（并更新安装路径登记）**：`.\setup.ps1 -SyncOnly`
- **预演检查（不下载不改文件）**：`.\setup.ps1 -DryRun`
- **改用 2B 模型**：`.\setup.ps1 -HfMirror -Model 2b`（默认下载 `0.8b` 约 529 MB，`2b` 约 1.27 GB）
- **跳过模型下载 / 自定义模型地址**：`.\setup.ps1 -SkipModel` 或 `.\setup.ps1 -ModelUrl <URL>`

> 安装目录会自动登记到 `%LOCALAPPDATA%\SuixieIME\root.txt`（`suixie.pyw` 启动时也会自动刷新），不再硬编码盘符或路径；也可通过环境变量 `SUIXIE_ROOT` 显式指定。

## 依赖清单

- [requirements.txt](requirements.txt)：核心运行依赖（`numpy`、`Pillow`、`PySide6-Essentials`、`comtypes`）
- [requirements-train.txt](requirements-train.txt)：可选本地 LoRA 训练依赖（`transformers`、`safetensors`、`accelerate`、`gguf`，另需 CUDA 版 `torch`）

## 未纳入 Git 的本地资产与恢复方式

为防止仓库膨胀和隐私泄露，以下资产均由 `.gitignore` 排除：
- **模型与推理后端**：`Qwen3.5-0.8B-Base` / `Qwen3.5-2B-Base` 及其 `.gguf` 量化权重、`vulkan/`、`llama.cpp-b13171/`、`qwen35-env/`、`ui-runtime/`、`desktop-deps/`
- **词库与二进制**：
  - `suixie-ime/python/input_methods/suixie/rime_core/rime.dll`（32 位 librime 1.2.9）与 `essay.txt`
  - `pinyin_simp.dict.yaml`：从 `iDvel/rime-ice` 下载 `8105.dict.yaml`、`base.dict.yaml`、`ext.dict.yaml` 至 `ime-setup/rime-ice/` 后运行 `python ime-setup/build_rime_ice_dict.py` 生成
  - `suixie-ime/python/input_methods/suixie/vendor/Pinyin2Hanzi/`（`pinyin2hanzi==0.1.1`）
- **用户隐私与学习数据**：`*.dpapi`、`已提交正文/`、`settings.json`、`my_phrases.json`、`phrase_candidates.json`、`personal*.gguf`

## 同步到系统 PIME 输入法（管理员 PowerShell）

推荐直接使用：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -SyncOnly
```

或手动复制：

```powershell
$src = "E:\AI\local\suixie-ime\python\input_methods\suixie"
$dst = "C:\Program Files (x86)\PIME\python\input_methods\suixie"

Copy-Item "$src\ime.py","$src\rerank.py","$src\habits.py","$src\rime_engine.py","$src\bridge.py","$src\private_store.py","$src\paths.py" $dst -Force
Copy-Item "$src\rime_core\data\pinyin_simp.dict.yaml","$src\rime_core\data\pinyin_simp.schema.yaml","$src\rime_core\data\suixie_full.schema.yaml" "$dst\rime_core\data\" -Force
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "*PIME*" } | Stop-Process -Force
```

## 运行核心回归测试

```powershell
Set-Location E:\AI\local
foreach ($t in @("test_rerank.py","test_initial.py","test_rime_engine.py","test_ai_keys.py","test_sentence_learning.py","test_habit_choices.py","test_spelling.py")) {
    .\qwen35-env\Scripts\python.exe "tests\$t"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```
