# EnzymeTransformer V3 — 多赛道 AI 酶工程与突变设计平台

**这是一个完全独立的 V3 项目包。** 解压后可在全新目录创建自己的 Python 虚拟环境、安装依赖并启动；不需要任何旧项目文件、旧虚拟环境或历史模型。

平台支持多赛道酶工程候选设计、长序列输入、自动突变生成、可选 ESM-2 预训练评分、真实实验标签训练、候选排序与计算验证。

> **科研边界：** 候选生成不代表突变有益；ESM-2 分数表示序列模型兼容性，不等于酶活性。只有导入真实、可追溯的实验标签并训练对应任务头后，才会输出该实验目标的监督预测。本发布包不包含 ESM-2 权重，也不包含用户的真实酶活性数据或已训练的真实活性头。

## 1. 支持的赛道

- 固氮酶与生物固氮
- 紫杉醇生物合成
- 植物天然产物
- 工业生物催化
- 酶稳定性与耐受性
- 自定义赛道

赛道是任务配置与数据组织入口，不代表每个赛道已经训练好专用模型。不同酶、反应、底物、实验条件和单位必须分别管理；训练一个活性头时，只能使用同一明确实验目标的数据。

## 2. Windows 11 首次配置与日常启动

### 2.1 解压项目

将 ZIP 解压到一个新文件夹，例如：

```text
D:\Projects\EnzymeTransformer
```

确认 `run_enzyme.bat`、`web_v3.py`、`dashboard_v3.html` 和 `requirements.txt` 位于同一个项目根目录。

### 2.2 仅第一次：创建独立环境并安装依赖

在项目根目录打开 PowerShell，依次执行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

这会在当前项目目录创建 `.venv`，并把 PyTorch 等基础依赖安装进去。**不需要激活虚拟环境**，命令直接调用项目自己的 Python。

如果电脑没有 `py -3.13`，请先安装 **Python 3.13 x64**，安装时勾选 Python Launcher。也可以将第一条命令改为：

```powershell
python -m venv .venv
```

如果希望使用 NVIDIA GPU，请先根据显卡、驱动和 CUDA 版本，在 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择适合本机的 PyTorch 安装命令，再安装项目其余依赖。

### 2.3 以后每次启动：双击 BAT 即可

<badge color="success">日常只需双击</badge>

在文件管理器中，直接双击项目根目录里的：

**`run_enzyme.bat`**

它会自动：
1. 切换到 BAT 所在的项目目录，因此文件夹路径中有空格也能正常运行；
2. 调用项目自己的 `.venv\Scripts\python.exe`，不使用系统里其他 Python；
3. 检查 PyTorch 是否可导入；
4. 启动 `web_v3.py`；
5. 自动打开网页 `http://127.0.0.1:8503/`；
6. 如果启动失败，保留命令窗口并显示错误提示。

**日常启动不会重复安装或升级依赖，也不需要打开 PowerShell、不需要手动激活环境。** 只有首次配置环境时才需要执行 2.2 的命令。

停止服务：在 BAT 打开的黑色命令窗口按 `Ctrl+C`，然后按任意键关闭窗口。

### 2.4 备用启动方式

如果你希望在 PowerShell 中启动，也可以执行：

```powershell
.\run_v3.ps1
```

`run_v3.ps1` 同样使用项目自己的 `.venv`。如果尚未创建环境，请先完成 2.2。

## 3. 启用真实 ESM-2 预训练评分（可选）

基础网页可以在不安装 Transformers、不下载 ESM-2 权重的情况下启动；需要 ESM-2 评分时再安装可选依赖：

```powershell
python -m pip install -r requirements-esm.txt
```

默认模型为：

```text
facebook/esm2_t6_8M_UR50D
```

第一次启用时需要从 Hugging Face 下载模型配置、tokenizer 和权重；下载后通常可使用本机缓存。也可以先下载完整模型快照到本地目录，再在网页模型路径框中填写该目录，并选择“仅加载本地缓存/权重”。

模型页面：

https://huggingface.co/facebook/esm2_t6_8M_UR50D

本机检查模型是否真正加载：

```powershell
python -c "from transformers import AutoTokenizer, AutoModelForMaskedLM; m='facebook/esm2_t6_8M_UR50D'; AutoTokenizer.from_pretrained(m); AutoModelForMaskedLM.from_pretrained(m); print('ESM-2 weights loaded')"
```

如果 Transformers 未安装或权重不可用，程序会明确报错；不会用随机初始化权重或合成分数代替 ESM-2。

| 模型 | 规模 | 使用建议 |
|---|---:|---|
| `facebook/esm2_t6_8M_UR50D` | 8M | 首次运行、CPU 试用 |
| `facebook/esm2_t12_35M_UR50D` | 35M | 更强的轻量对照 |
| `facebook/esm2_t30_150M_UR50D` | 150M | 建议 GPU |
| `facebook/esm2_t33_650M_UR50D` | 650M | 权重较大，建议充足显存 |

## 4. 输入序列与自动生成候选

网页支持粘贴氨基酸序列或 FASTA 格式。当前输入校验上限为 **20,000 aa**。

- 单点替换：每个未保护位点最多生成其余 19 种标准氨基酸替换。
- 保护位点：用户可输入 1-based 位点，例如 `45,102,188`，这些位点不会被突变。
- 双点组合：可选；为控制组合爆炸，先选择有限位点集，再在预算范围内生成。
- 长序列：突变评分使用以突变位点为中心的局部窗口；序列嵌入使用重叠窗口覆盖全长。它不是一次性对 20,000 aa 执行全长 self-attention。
- 当前仅支持标准 20 种氨基酸的等长替换，不支持插入、缺失、非天然氨基酸或蛋白复合体共进化设计。

**不要把未知位点当成已确认的非关键位点。** 当前平台不会凭空推断催化残基、金属配位位点或底物结合位点。保护位点应根据文献、数据库注释、结构或已有实验确定后填写。

## 5. 命令行使用

### 5.1 查看帮助

```powershell
python -m enzyme_lab --help
python -m enzyme_lab design --help
```

### 5.2 直接输入序列生成候选

```powershell
python -m enzyme_lab design --track nitrogenase --sequence "MKK..." --protected-positions "45,102" --max-candidates 2000 --out runs/v3/nitrogenase_candidates.csv
```

### 5.3 从 FASTA 读取并启用 ESM-2

```powershell
python -m enzyme_lab design --track paclitaxel --fasta data/my_enzyme.fasta --protected-positions "88,142" --max-candidates 2000 --esm2 --model-name facebook/esm2_t6_8M_UR50D --out runs/v3/paclitaxel_candidates.csv
```

### 5.4 生成有限规模双点组合

```powershell
python -m enzyme_lab design --track industrial_biocatalysis --fasta data/my_enzyme.fasta --include-double --max-candidates 2000 --max-double-candidates 300 --double-site-limit 20 --esm2 --out runs/v3/industrial_design.csv
```

不加 `--esm2` 时，只生成候选和突变注释，不会输出模型评分。候选超过设置上限时，程序使用固定随机种子的抽样控制候选数量；抽样结果不代表最优候选。

## 6. 用真实实验数据训练赛道专属活性头

数据模板：

```text
data/experimental_dataset_template.csv
```

请复制模板并填入真实、可追溯的实验记录。关键字段包括：

- `track`
- `parent_id`
- `wt_sequence`
- `variant_sequence`
- `target_value`
- `target_name`
- `target_unit`
- `target_direction`
- `assay_id`
- `homology_group`

训练示例：

```powershell
python train_activity.py --csv data/nitrogenase_activity.csv --track nitrogenase --target-name specific_activity --target-unit U_per_mg --model-name facebook/esm2_t6_8M_UR50D --epochs 50 --out models/activity_heads/nitrogenase.pt
```

一次训练只对应一个赛道、一个目标名称、一个单位和一致的测定条件。不同反应、单位或不可比的 assay 必须拆开训练。不能把 ESM-2 分数、人工打分或模型输出填入 `target_value` 冒充实验标签。

训练方法：冻结 ESM-2 主干，提取 WT 与 variant 的序列表示，拼接 WT 表示、variant 表示、差向量和绝对差向量，训练轻量 MLP 回归头。使用分组拆分、AdamW、MSE、梯度裁剪和验证集 early stopping。具体网络与参数说明见 `docs/V3_技术架构与训练说明.md`。

## 7. 计算验证

安装绘图依赖：

```powershell
python -m pip install -r requirements-validation.txt
```

训练对应活性头后，在独立留出组上验证：

```powershell
python validate_v3.py --csv data/nitrogenase_activity.csv --checkpoint models/activity_heads/nitrogenase.pt --track nitrogenase --out runs/v3/nitrogenase_validation
```

验证输出包括 `report.json`、`predictions.csv` 和 `validation.png`，比较：

- 真实实验活性头；
- 训练集均值基线；
- 随机基线；
- ESM-2 序列兼容性分数与实验目标的 Spearman 秩相关；
- 每个亲本的 Top-1 regret。

ESM-2 兼容性分数没有酶活性单位，不会与 U/mg、s⁻¹ 或 °C 直接计算 MAE。没有真实实验 CSV 和已训练活性头时，不能生成真实酶活性验证结论。

## 8. 测试

```powershell
python -m unittest discover -s tests -v
python -m compileall -q enzyme_lab web_v3.py train_activity.py validate_v3.py
```

测试通过代表软件逻辑、接口和模拟组件测试通过，不代表真实 ESM-2 权重推理或真实酶活性预测已经验证。

## 9. 目录结构

```text
EnzymeTransformer/
├── enzyme_lab/
│   ├── tracks.py
│   ├── design.py
│   ├── esm2.py
│   ├── activity.py
│   ├── ranking.py
│   ├── metrics.py
│   └── __main__.py
├── web_v3.py
├── dashboard_v3.html
├── train_activity.py
├── validate_v3.py
├── data/
│   └── experimental_dataset_template.csv
├── models/
│   └── activity_heads/
├── docs/
│   ├── V3_技术架构与训练说明.md
│   ├── V3_面试讲解与问答.md
│   └── REFERENCES_AND_MODEL_LICENSE.md
├── tests/
├── requirements.txt
├── requirements-esm.txt
├── requirements-validation.txt
├── setup_v3.ps1
├── run_v3.ps1
└── run_enzyme.bat
```

## 10. 重要限制

1. 本发布包没有包含 ESM-2 权重；真实 ESM-2 推理需要先安装可选依赖并加载真实权重。
2. 本发布包没有包含真实酶实验数据，也没有预训练好的赛道专属实验活性头。
3. 当前突变候选是计算生成结果，不代表提高酶活性或稳定性。
4. 20,000 aa 是输入处理上限，不代表 ESM-2 对整条序列做一次性全局注意力。
5. 当前没有自动结构预测、活性口袋识别、金属配位识别或多亚基界面建模。
6. 计算验证只有在提供真实实验数据并完成训练后，才可支持对应实验目标上的预测性能结论。
