# 随写拼音 · Rime 版

Windows 中按 Win + 空格切换到「随写拼音」。系统版和试用窗口均使用 PIME 随附的 librime 与简体拼音方案，不需要安装小狼毫。系统版通过原来的 PIME TSF 服务运行。双击上一级目录的「随写拼音设置.lnk」管理设置。

在拼音候选中按 - 和 = 或 Page Up / Page Down 翻页。选择部分候选时，剩余拼音继续组词，整段上屏后才请求 Qwen 联想。

双击上一级目录的 `suixie-ime-trial.bat`。如微软拼音拦截字母，请先切换到英文键盘。若原随写浮窗抢占 Tab，可在原随写中暂停预测。

输入 wjd、wojd、wjued 或 wojuede 可选择“我觉得”。输入 nh、srf 或 rgzn 分别试用“你好”“输入法”“人工智能”，用空格或数字 1–5 选词。拼音组合期间按回车直接输入字母。
上屏后用主键盘 1–5 直接采纳相应的 AI 联想词，也可用上下键和 Tab。采纳后继续联想。按 Esc 取消后可输入数字，数字小键盘始终直接输入。中文标点会结束当前联想，英文直通保留英文标点。

试用窗口使用当前段落光标前的正文预测。随写设置中开启「允许学习」时，试用窗口在段末按回车会收录该段。在「样本与微调」中管理样本。

PIME 模块使用连续上屏的最近一段文字，长度由设置中的上下文参数控制，在间隔 8 秒后从当前选词重新开始。松开确认键时最多等待 145 毫秒。模型未就绪或超时则不显示 AI 推荐。继续打字会取消旧推荐。输入法不读取编辑器已有文稿，无法像桌面版那样在光标移动后自动补全。开启允许学习后，随写对词库内的多字词累计加密词频，不启用 Rime 自身用户词典。保持设置中心运行以触发自动训练。

本机已安装 PIME 2.0.0-beta6 的 x86 和 x64 Windows TSF 组件。用 Win + 空格切到「随写拼音」，无需启动试用窗口。微软拼音仍保留。试用窗口和原随写各自加载模型。

安装目录为 C:\Program Files (x86)\PIME。当前账户的启动文件夹中有「随写拼音 - PIME」快捷方式。系统模块从 E:\AI\local 运行模型，移动该目录会影响预测。安装目录中的插件是源码的独立副本。

## 代码

上游 [PIME](https://github.com/EasyIME/PIME) 版本 cb496f0，保留原项目许可文件。
新增 python/input_methods/suixie/ 使用 PIME TextService 及随附的拼音图标。拼音数据来自 [Pinyin2Hanzi 0.1.1](https://pypi.org/project/Pinyin2Hanzi/)，作者 Letian Sun，PyPI 元数据标注 MIT。

上一级目录中的 ime_trial.py 是试用界面，ime_worker.py 是推理进程。test_ime_trial.py 和 test_pime.py 分别验证界面按键和 PIME 接口。


## 引擎来源与维护

rime_core 的 rime.dll、Python 接口与简体词典来自 EasyIME/PIME v2.0.0-beta6 官方安装包。保留原接口许可头。pinyin_simp 基于 Android 拼音词典，已加入随写常用词。原 Pinyin2Hanzi 数据仅为兼容已有词频统计保留，不参与拼音转换。

安装后测试可在上一级目录运行 test_rime_engine.py、test_pime.py 和 test_habit_choices.py。使用 PIME 自带的 32 位 Python，以安装目录中的 python 文件夹作为首个参数。测试使用临时词频文件。
