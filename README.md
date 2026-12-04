# EnzymeTransformer V3 — 多赛道 AI 酶工程与突变设计平台

这是一个基于 PyTorch 和 Transformer 的酶工程计算平台，主要用于蛋白质序列分析、候选突变生成、序列模型评分，以及基于真实实验数据的预测模型训练。

项目最初的出发点是：能否利用预训练蛋白质语言模型和深度学习方法，为不同酶工程任务提供一个相对统一的候选设计与评估流程。

## 1. 主要功能

- **多赛道支持**：固氮酶、紫杉醇生物合成、植物天然产物、工业生物催化等。
- **突变候选生成**：支持单点替换、有限规模双点组合和保护位点设置。
- **长序列处理**：支持最长 20,000 aa 的输入，通过局部窗口和重叠窗口处理序列。
- **预训练模型评分**：可选加载 ESM-2，对候选序列进行兼容性评分。
- **实验数据训练**：导入真实实验标签，训练对应任务的活性预测头。
- **计算验证**：提供独立留出组验证、基线比较、Spearman 相关性和 Top-1 regret 等评价指标。

### 平台界面与运行结果

**1. Platform Dashboard**

项目主界面，展示 EnzymeTransformer V3 的整体功能布局。

<p align="center">
  <img src="assets/screenshots/dashboard-home.png"
       alt="EnzymeTransformer V3 Main Dashboard"
       width="900">
</p>

**2. Functional Interface**

平台功能操作界面，展示蛋白质序列输入及相关分析功能。

<p align="center">
  <img src="assets/screenshots/dashboard-2.png"
       alt="EnzymeTransformer V3 Functional Interface"
       width="900">
</p>

**3. Model Output**

模型运行结果展示，呈现序列分析及候选设计的输出结果。

<p align="center">
  <img src="assets/screenshots/output.png"
       alt="EnzymeTransformer V3 Model Output"
       width="900">
</p>

---

## 2. 技术组成

| 模块 | 主要用途 |
|---|---|
| PyTorch | 深度学习模型实现与训练 |
| Transformer / ESM-2 | 蛋白质序列表征与评分 |
| MLP | 实验目标预测头 |
| Pandas | 实验数据整理 |
| Python | 候选生成、训练和验证流程 |
| Web Dashboard | 项目交互界面 |

## 3. 项目结构

完整项目位于：

`EnzymeTransformer_V3_Standalone_with_BAT/EnzymeTransformer/`

主要包含：

- `enzyme_lab/`：序列处理、候选生成、ESM-2 评分及排序等模块。
- `web_v3.py`：网页端入口。
- `dashboard_v3.html`：交互界面。
- `train_activity.py`：实验标签训练。
- `validate_v3.py`：计算验证。
- `tests/`：测试代码。
- `docs/`：技术架构、训练说明和面试资料。

## 4. 运行方式

项目面向 Windows 11，提供独立 Python 虚拟环境和 BAT 启动脚本。

首次配置环境后，可以通过双击 `run_enzyme.bat` 启动网页端。

具体安装步骤、命令行参数和模型配置见项目目录中的 README.md。

## 5. 当前科研边界

需要区分候选生成、序列模型评分和真实实验活性预测：

- 生成突变候选不代表突变一定有益。
- ESM-2 评分反映序列模型兼容性，不等于酶活性。
- 真实活性预测需要对应的实验数据和训练好的任务预测头。
- 当前发布包不包含 ESM-2 权重、真实酶活性数据或预训练好的赛道专属活性头。
- 当前版本不包含自动结构预测、活性口袋识别和金属配位位点识别。

因此，项目目前主要提供候选生成、序列评分和实验数据驱动的建模流程，而不是已经验证能够提高酶活性的自动设计系统。

## 6. 详细资料

- 完整使用说明：`EnzymeTransformer_V3_Standalone_with_BAT/EnzymeTransformer/README.md`
- 技术架构与训练说明：`EnzymeTransformer_V3_Standalone_with_BAT/EnzymeTransformer/docs/V3_技术架构与训练说明.md`

- 模型与许可证说明：`EnzymeTransformer_V3_Standalone_with_BAT/EnzymeTransformer/docs/REFERENCES_AND_MODEL_LICENSE.md`
