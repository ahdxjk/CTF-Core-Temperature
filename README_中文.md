# 核心体温估计与预测：代码整理说明

本文件夹整理了论文相关代码，供公开前检查和继续完善。当前版本尚不是可以完整复现论文全部表格的发布版。

## Omius 结果与表 5 更正说明

论文表 5 的 Omius 列有两行 MAE 对应错误。按受试者等权平均，**全历史 GRU 为 0.931 °C**，**采用 5 分钟抽稀训练的全历史 TCN 为 1.071 °C**。标准 TCN 仍为 **1.061 °C**。三个模型都已在 Omius 上评估。

[分条件核验结果](experiments/omius_sparse_tcn/reference_summary.csv) · [更正说明与核验方法](experiments/omius_sparse_tcn/OMIUS_NOTE.md)

## 包含的内容

- [Omius 稀疏 TCN 实验](experiments/omius_sparse_tcn/README.md)包含训练脚本、评估脚本和可供核对的汇总结果。
- `ctf/`：MSCA-Net、HE-TCN 和历史特征、直接预测网络头、四模型等权融合的核心代码。
- `experiments/architecture/`：网络结构消融实验脚本及数据约定。
- `research_reference/`：已找到的预测、活动计划、五阶段、外部验证和解释性实验脚本及相关依赖源码。它们保留原实验结构，只作为研究记录，不能直接在新电脑完整运行。
- `examples/` 和 `tests/`：随机模拟数据演示及基本检查，不代表论文结果。
- `REPRODUCIBILITY.md`：复现缺口与发布前需检查的事项。

## 基本检查

使用 Python 3.12，安装与本机匹配的 PyTorch 及 `requirements.txt` 中依赖后，在本目录执行：

```bash
python -m examples.synthetic_demo
python -m unittest discover -s tests
```

## 发布前仍需完成

1. 核实论文各表与具体实验脚本、数据划分、配置和检查点的对应关系，补齐数据清洗和训练评估入口，并验证能重现数值。
2. 原始数据、模型权重和个人数据没有打包。PROSPIE 数据需按数据发布方许可单独获取；TabPFN 权重和其他第三方组件需遵守各自许可。
3. 由作者选择代码许可证并添加 LICENSE。选择之前，这个目录不应被称为已经授权使用的开源项目。
4. 正式公开前再次检查所有作者信息、第三方源码和许可证；参考脚本中的本机路径已替换成占位符，需要手动配置。
