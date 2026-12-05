# BioLARC-CVD 模型包

本包包含 Stage 1 / Stage 2 的训练与最终校准代码，以及训练好的模型文件。

## 目录

| 路径 | 内容 |
|---|---|
| `code/build_stage2_benchmark.py` | 构建 Stage 2 五标签数据集与固定划分 |
| `code/run_stage1_biolarc_binary.py` | Stage 1 二分类（CVD vs 非 CVD 活性肽） |
| `code/run_two_stage_ml_benchmark.py` | Stage 2 descriptor 基模型（RF / XGBoost，manual 与 ifeature 两套特征） |
| `code/run_esm2_8m_feature_benchmark.py` | ESM2-8M 特征基准与折外分数 |
| `code/finetune_esm2_8m_stage2.py` | ESM2-8M 在 Stage 2 上微调 |
| `code/run_stage2_biolarc_final_decoder.py` | 最终 BioLARC-CVD：label-wise 校准解码器 |
| `model/biolarc_final_decoders.joblib` | 最终 5 个标签的校准解码器 |
| `model/esm2_8m_stage2_best_model.pt` | ESM2-8M 微调最优 checkpoint |
| `model/biolarc_final_config.json` | 正则化强度、阈值、基模型与标签顺序 |

## 加载模型

```python
import joblib, json

bundle = joblib.load("model/biolarc_final_decoders.joblib")
config = json.load(open("model/biolarc_final_config.json", encoding="utf-8"))

print(bundle["labels"])          # 5 个标签顺序
print(bundle["feature_names"])   # 解码器输入列顺序
print(bundle["decoders"].keys()) # 每个标签一个已拟合模型
print(config["thresholds"])      # 二值化阈值
```

解码器输入为 7 列，顺序固定：

```text
logit_RF_manual, logit_XGBoost_manual, logit_RF_manual_ifeature,
logit_XGBoost_manual_ifeature, logit_ESM_finetuned, log_length, is_short
```

即 5 个基模型对某一标签的分数取 logit，加上 `log(序列长度)` 和短肽指示（长度 2–5 aa 为 1）。对 5 个标签各算一次，得到最终概率后按 `config["thresholds"]` 二值化。

## 环境

`requirements.txt` 为依赖清单；`requirements_frozen.txt` 为固定版本，其中 scikit-learn 需为 1.6.1（joblib 由该版本序列化，更高版本会触发 InconsistentVersionWarning）。

## 训练数据

训练数据不在本包内，见同批生成的 `BioLARC-CVD_dataset.zip`。两个包配套使用。
