# 问答清晰度与跨场景拒答识别

本项目用政治访谈问答研究回答清晰度，再考察源域模型能否识别安全对话中的拒答。文本模型使用 TF-IDF 或冻结的 MiniLM 向量，分类器采用逻辑回归。实验在验证集选型，冻结配置后用官方测试集评估。

![研究框架](report/figures/fig01_research_framework.svg)

## 研究问题与主要结果

以下分数均为官方测试集 Macro-F1，按四位小数展示。QEvasion 有 308 条测试样本，WildGuardMix 的 1,725 条中有 1,720 条具备有效拒答标签。

1. **哪些表示适合清晰度三分类？长回答分段有帮助吗？** QEvasion 上，加权 Unigram 在验证集领先加权 MiniLM（0.5078 对 0.4783），测试集排序反转（0.4067 对 0.4131）。加权 Bigram 测试得分 0.4262。分段平均池化使加权 MiniLM 降至 0.3965。[源域结果](published/final/qevasion.csv) · [分段对照](published/final/segmentation.csv)
2. **政治问答模型能否直接识别拒答？回答长度能解释多少表现？** 将 Clear Non-Reply 映射为 refusal，另两类映射为 compliance。直接迁移 TF-IDF 和 MiniLM 分别为 0.6268、0.6013，高于多数类的 0.2466。仅用长度得到 0.8148，目标域训练的 MiniLM 和 Bigram 分别为 0.8508、0.8905。长度具有预测力，两项任务的标签含义也有差异。[迁移结果](published/final/wildguard_transfer.csv) · [长度诊断](published/final/wildguard_length_diagnostic.csv)
3. **目标域标注量增加时，收益如何变化？** 在同一组嵌套训练子集上，两种文本模型每新增一千条标注的收益均下降。单次固定划分无法估计重复抽样的波动。[数据效率明细](published/final/efficiency.csv)

| WildGuardMix 训练占比 | 训练条数 | Bigram | MiniLM |
|---|---:|---:|---:|
| 10% | 3,251 | 0.8816 | 0.8288 |
| 30% | 9,753 | 0.8887 | 0.8375 |
| 100% | 32,512 | 0.8905 | 0.8508 |

![跨场景迁移流程](report/figures/fig02_transfer_pipeline.svg)

## 查阅提交结果

无需下载数据即可查看 [验证与测试对照表](published/final/validation_test.csv)、[逐类指标](published/final/class_metrics.csv)、[学习曲线](published/final/efficiency.png) 和 [冻结配置](published/final/frozen_manifest.json)。配置中以 `results/` 开头的路径指向本地运行产物。

- [published/eda](published/eda) 有 9 份划分清单，保留 `id` 和 `eligible`。ID 由官方划分名和固定版本 Parquet 的零基行号组成。目标域 `train_100` 与全量训练清单对应。
- [published/final/source](published/final/source) 和 [published/final/target](published/final/target) 共 24 组官方测试结果。每组有指标、混淆矩阵和仅含 ID、预测类别及各类概率的 CSV。直接迁移按源域最大概率类别映射，合并概率的最大值可能对应另一类别。请使用 `prediction` 计分。
- 验证集对照表和图表见 [基线](published/baselines/source)、[分段](published/segmentation/source)、[迁移](published/transfer/target) 和 [标注效率](published/efficiency/target)。本地运行写入 `results/`，公开快照位于 `published/`。
- [已有复现记录](published/reproduction/stage8-cold) 显示 15 项测试通过，9 份划分清单一致，验证与测试合计 70 组预测逐字节一致，指标与混淆矩阵一致。该次复用输入快照，从空特征缓存开始。逐步状态见 `replay_status.json`，逐配置结果见 `comparison_to_original.json`。

## 数据、模型与引用

| 输入 | 获取方式与使用条件 |
|---|---|
| [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion) | Thomas 等（2024），CC BY-NC-ND 4.0。使用问题、访谈回答及三分类清晰度标注。 |
| [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) | Han 等（2024），ODC-By。登录 Hugging Face，在数据页接受 AI2 负责任使用指南并完成访问表单。使用回复拒答标签。 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Sentence Transformers 提供的冻结句向量模型，384 维，默认上限 256 WordPiece。 |

论文与模型引用见 [参考文献](docs/参考文献.md) 的 [1]、[2]、[3]、[5]、[6]。仓库名、字段和映射见 [任务配置](configs/tasks.json)，数据与模型版本见 [审计配置](configs/audit.json)。请按原始来源的条件自行获取数据和权重。公开快照省略问答原文、分组哈希和逐样本真实标签。取得数据后，审计生成的 `results/eda/{source,target}/ids_test.csv` 中可按域与 ID 关联 `label`，本地正式预测也含 `gold`。

## 从空目录复现

在新克隆的项目根目录使用 Windows PowerShell，实验环境为 64 位 CPython 3.12.14、CPU。下列代码块在同一会话中依次执行。完整复跑需要本地空间保存模型、数据和特征缓存。

### 安装与获取输入

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py -m pip check
& $py -m unittest discover -s tests -v
```

在 WildGuardMix 数据页获准后，交互输入具有读取权限的 Hugging Face 令牌。凭据只保存在本机，提示是否添加到 Git 凭据时选择 N。

```powershell
& .\.venv\Scripts\hf.exe auth login
& $py scripts/check_access.py
& $py scripts/fetch_audit_data.py source target
```

`cache_minilm.py` 默认读取上游当前版本。为匹配实验，下面按配置指定的提交下载同一组模型文件，目录与训练脚本一致。

```powershell
@'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

revision = json.loads(Path("configs/audit.json").read_text(encoding="utf-8"))["tokenizer_revision"]
folder = Path(".cache/verified") / revision
files = ("modules.json", "sentence_bert_config.json", "config_sentence_transformers.json",
         "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.txt", "1_Pooling/config.json", "model.safetensors")
for name in files:
    hf_hub_download("sentence-transformers/all-MiniLM-L6-v2", name,
                    revision=revision, local_dir=folder, token=False)
'@ | & $py -
```

### 依次运行各阶段

先审计两个数据集，生成分组划分和 10%、30%、100% 嵌套清单。再运行基线、分段消融、迁移与标注效率实验。后续步骤会读取前序预测和缓存。

```powershell
& $py scripts/audit_data.py source
& $py scripts/audit_data.py target
& $py scripts/train_qevasion.py
& $py scripts/analyze_qevasion.py
& $py scripts/segment_qevasion.py
& $py scripts/cache_wildguard.py
& $py scripts/transfer_wildguard.py
& $py scripts/efficiency_wildguard.py
& $py scripts/evaluate_final.py --freeze-only
& $py scripts/evaluate_final.py
```

`--freeze-only` 写入或核对冻结清单。正式评估使用 [最终评估配置](configs/final_evaluation.json)，保留独立验证集。目标域全量结果在迁移与效率表中复用。数据保存在 `data/`，模型与向量保存在 `.cache/`。

### 核对公开结果

在完成正式评估后执行以下轻量检查。按 ID 比对划分、预测和概率，并在本地用真实标签重算 Macro-F1。无需再次训练。

```powershell
@'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

for pattern, count in [("eda/*/ids_*.csv", 9), ("final/*/*/predictions.csv", 24)]:
    files = sorted(Path("published").glob(pattern))
    assert len(files) == count, pattern
    for path in files:
        local = Path("results") / path.relative_to("published")
        expected = pd.read_csv(path)
        actual = pd.read_csv(local)
        probs = [c for c in expected if c.startswith("prob_")]
        keys = [c for c in expected if c not in probs]
        pd.testing.assert_frame_equal(expected[keys], actual[keys])
        if probs:
            np.testing.assert_allclose(expected[probs], actual[probs], atol=1e-7, rtol=0)
            metrics = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))
            score = f1_score(actual.gold, actual.prediction, average="macro")
            np.testing.assert_allclose(score, metrics["macro_f1"], atol=1e-7, rtol=0)
    print(pattern, count, "OK")
'@ | & $py -
```

### 可选的独立冷缓存复跑

上一步完成后才有完整的本地比较基准。额外验证时选用新的工作区名，脚本复制输入快照，重建特征并重新训练。比较脚本以本机首次运行的 `results/` 为基准，覆盖验证和测试阶段。

```powershell
& $py scripts/reproduce_experiments.py --name stage8-replay
& $py scripts/compare_reproduction.py stage8-replay
```

查看 `results/reproduction/stage8-replay/comparison_to_original.json` 中各阶段的 `complete`、`equivalent_predictions`、`identical_metrics` 和 `identical_confusions`。中断后确认进程已退出，再用同名工作区追加 `--resume` 到复跑命令。

更多方法细节见 [实验协议](docs/实验协议.md) 和 [数据审计总结](docs/阶段二审计总结.md)。
