# 中国药大模型 CPLM 1 模块接口调研报告补充：TorchDrug 项目实现情况

## 1. 调研对象与总体定位

本补充报告基于当前仓库 `README.md` 与源码实现，对 **TorchDrug** 与 CPLM v0.1 参考架构中“应用层、任务规划器、任务队列管理器、任务调度器、内部/外部数据层、核心算法执行器、算法评测器”等模块进行接口级对齐调研。与 OpenBioMed 不同，TorchDrug 的定位不是“面向终端用户的大模型平台/Agent 工作流系统”，而是一个 **基于 PyTorch 的药物发现机器学习工具箱**，主要提供图结构数据建模、药物发现数据集、模型组件、训练引擎、任务封装与评测指标。

README 明确说明 TorchDrug 的目标包括以 PyTorch 风格实现图操作、降低药物发现实践门槛、支持机器学习研究快速原型开发；其 Quick Start 展示了 `data.Graph`、`data.Molecule`、`datasets.Tox21`、`models.GIN`、`tasks.PropertyPrediction` 与 `core.Engine` 的典型组合方式。因此，本项目更适合作为 CPLM 的 **算法仓库、数据对象层、模型训练/评测层与部分执行器底座**，不适合作为应用层、自然语言任务规划器或持久化调度平台的直接参考实现。

## 2. CPLM 架构模块与 TorchDrug 实现映射

| CPLM 架构模块 | TorchDrug 对应实现 | 存在程度 | 接口成熟度与结论 |
|---|---|---:|---|
| 应用层 | 无内置 HTTP / Web / Chat 接口；以 Python API、教程脚本和配置化对象组合为主 | 不存在 | 需要 CPLM 自行建设 REST/gRPC/Web UI/API 网关，TorchDrug 只能作为后端算法库被调用。 |
| 任务规划器（智能路由） | 无 Agent、LLM Planner、自然语言到工具路由实现 | 不存在 | 不具备 Prompt 解析、工具选择、计划生成能力，需外接 OpenBioMed 类 Agent 或自研规划器。 |
| 任务队列管理器 | 无任务队列、任务状态表、优先级、重试、持久化任务管理 | 不存在 | 训练循环由 `core.Engine` 同步执行，不能替代工业级队列管理器。 |
| 任务调度器（管线隔离） | `core.Engine` 支持单机/分布式 CPU/GPU 同步训练；支持 DataLoader 批处理 | 部分存在 | 能承担训练/评测执行调度，但不提供 DAG、工作流编排、容器隔离、跨任务依赖管理。 |
| 内部数据层 | `data.Graph`、`data.Molecule`、`data.Protein`、PackedGraph/PackedMolecule；多种数据集类 | 完全存在 | 是 TorchDrug 最成熟模块之一，适合作为 CPLM 分子/蛋白图数据对象和算法输入标准的参考。 |
| 外部数据层 | 数据集类内置下载/缓存；包括 PubChem110m、ChEMBLFiltered、BindingDB、PDBBind、AlphaFoldDB 等 | 部分存在 | 有公开数据集加载能力，但不是统一外部数据库查询服务；缺少 PubChem/UniProt/PDB 实时检索 API 网关。 |
| 靶点发现执行器 | 蛋白性质预测、蛋白-蛋白相互作用、蛋白-配体亲和力、接触图预测等任务/数据集 | 部分存在 | 支持蛋白和相互作用建模底座，但无“靶点发现 Agent/工具接口”和药学业务闭环。 |
| 分子生成执行器 | `tasks.AutoregressiveGeneration`、`tasks.GCPNGeneration`、GraphAF/GCPN 教程 | 部分存在 | 能生成 `PackedMolecule` 并按 QED/logP/SA 等目标优化，但不是文本引导或结构口袋引导的大模型生成服务。 |
| 性能/性质预测执行器 | `tasks.PropertyPrediction`、`tasks.InteractionPrediction`，支持分子/蛋白/图属性预测 | 完全存在 | 可直接作为 CPLM 性质预测、ADMET 类模型训练与推理底座。 |
| 合成规划执行器 | `CenterIdentification`、`SynthonCompletion`、`Retrosynthesis` | 部分存在 | 逆合成算法实现较完整，可输出候选反应物和 top-K 指标，但缺少服务化接口和实验室工艺/库存约束。 |
| 临床优化执行器 | ClinTox、SIDER、Tox21、ToxCast 等毒性/副作用数据集与性质预测任务 | 弱存在 | 可支撑临床前风险预测模型训练；不包含真实世界临床数据、处方风险、患者分层优化接口。 |
| 算法评测器 | `Engine.evaluate`、任务级 `evaluate`、`metrics` 模块；支持 AUROC、AUPRC、R2、QED、SA、validity 等 | 部分存在 | 评测函数丰富，但无统一算法注册、模型发布、横向评测报告与排行榜服务。 |

## 3. 数据层接口实现情况

### 3.1 Graph / Molecule 数据对象

TorchDrug 的基础数据接口以图为核心。`Molecule` 继承自 `Graph`，输入可以是 RDKit Mol 或 SMILES，输出为包含节点、边、原子、键和可选特征张量的图对象。

**输入接口：**

- `Molecule.from_smiles(smiles, atom_feature="default", bond_feature="default", mol_feature=None, with_hydrogen=False, kekulize=False)`
  - 输入：SMILES 字符串；可选原子特征、键特征、分子级特征、是否保留氢、是否 Kekulize。
  - 内部处理：调用 RDKit `Chem.MolFromSmiles`；非法 SMILES 抛出 `ValueError`；随后转入 `from_molecule`。
  - 输出：`Molecule` 对象。
- `Molecule.from_molecule(mol, atom_feature="default", bond_feature="default", mol_feature=None, with_hydrogen=False, kekulize=False)`
  - 输入：RDKit `rdchem.Mol`。
  - 内部处理：抽取 `atom_type`、`formal_charge`、`explicit_hs`、`chiral_tag`、`radical_electrons`、`atom_map`、`edge_list`、`bond_type`、`bond_stereo`、`stereo_atoms`、`node_position` 以及注册表中的原子/键/分子特征。
  - 输出：`Molecule(edge_list, atom_type, bond_type, atom_feature, bond_feature, mol_feature, ...)`。

**输出接口：**

- `Molecule.to_smiles(isomeric=True, atom_map=True, canonical=False)`
  - 输入：布尔参数控制是否保留异构信息、原子映射和是否 canonical 化。
  - 输出：SMILES 字符串。
- `Molecule.to_molecule(ignore_error=False)`
  - 输出：RDKit Mol 对象；非法分子可按参数选择返回 `None` 或抛异常。

**CPLM 接口评估：** 该对象非常适合作为 CPLM 分子属性预测、分子生成、逆合成、相互作用预测等模块的内部标准对象。不过 TorchDrug 的 Molecule 是张量图对象，不是跨服务 JSON Schema；若用于平台级接口，需要补充 `SMILES / SDF / JSON / tensor batch` 之间的序列化规范。

### 3.2 Protein 数据对象

`Protein` 继承自 `Molecule`，同时维护原子视图与残基视图，核心字段包含 `residue_type`、`atom_name`、`atom2residue`、`residue_feature`、`residue_number`、`chain_id` 等。

**输入接口：**

- `Protein.from_sequence(sequence, atom_feature="default", bond_feature="default", residue_feature="default", mol_feature=None, kekulize=False)`
  - 输入：蛋白 FASTA/氨基酸序列字符串。
  - 输出：`Protein` 对象；当仅需要残基层信息时，可设置 `atom_feature=None` 且 `bond_feature=None` 加速构造。
- `Protein.from_pdb(pdb_file, atom_feature="default", bond_feature="default", residue_feature="default", mol_feature=None, kekulize=False)`
  - 输入：PDB 文件路径。
  - 输出：`Protein` 对象；文件不存在抛出 `FileNotFoundError`，RDKit 读取失败抛出 `ValueError`。

**CPLM 接口评估：** 适合作为靶点发现、蛋白性质预测、蛋白结构/序列任务的数据底座；但本仓库没有 `Pocket` 独立对象，也未实现口袋检测、结构对接服务或 UniProt/PDB 实时查询接口。

### 3.3 数据集接口

`torchdrug.datasets` 聚合了分子性质、毒性、量子化学、药物-靶点/蛋白-配体、蛋白性质、PPI、知识图谱等大量数据集，包括 BACE、BBBP、ClinTox、Tox21、ToxCast、MOSES、USPTO50k、ZINC、BindingDB、PDBBind、AlphaFoldDB、HumanPPI、YeastPPI、PPIAffinity、Hetionet 等。

**典型输入/输出模式：**

- 输入：数据集构造参数通常包括 `path`、`verbose`、特征提取选项、是否下载/缓存等。
- 输出：`torch.utils.data.Dataset` 风格样本字典，常见字段为：
  - `graph`: `Molecule`、`Protein`、`PackedMolecule` 或反应中的 `(reactant, product)` 图对象；
  - 标签字段：如 `toxicity`、`affinity`、`target`、`reaction`、具体数据集任务名；
  - 任务元数据：如 `dataset.tasks`、split 信息等。

**CPLM 接口评估：** TorchDrug 可作为 CPLM 内部训练数据集加载层，但不是数据治理平台；缺少统一数据资产目录、权限、版本、血缘、实时外部数据库查询与多租户存储接口。

## 4. 核心算法执行器接口

### 4.1 性质预测执行器

`tasks.PropertyPrediction` 是 TorchDrug 对 CPLM “性能预测/性质预测执行器”最直接的对应实现。它面向图、分子或蛋白性质预测，接收图表示模型、任务列表、损失函数和指标列表。

**构造输入：**

```python
task = tasks.PropertyPrediction(
    model,
    task=dataset.tasks,
    criterion="mse" | "bce" | "ce",
    metric=("mae", "rmse", "auroc", "auprc", "r2", ...),
    normalization=True,
    num_class=None,
)
```

**训练/推理输入：**

- `batch["graph"]`: `Molecule`、`Protein` 或 `PackedGraph`；
- `batch[task_name]`: 每个任务对应的标量/向量标签；
- 可选 `batch["labeled"]`: 半监督场景标签掩码。

**内部数据流：**

1. `preprocess()` 遍历训练集，按任务计算均值、标准差、任务权重与类别数，并构造 MLP 预测头。
2. `predict()` 读取 `batch["graph"]`，可选执行 `graph_construction_model`，调用底层图模型得到 `graph_feature`，再经 MLP 输出预测张量。
3. `target()` 将各任务标签堆叠为形状 `[batch_size, num_task]` 的目标张量。
4. `evaluate()` 根据配置计算 MAE、RMSE、ACC、MCC、AUROC、AUPRC、R2 等指标。

**输出：**

- 训练时 `forward(batch)` 返回 `(loss, metric)`；
- 推理时 `predict(batch)` 返回预测张量；
- 评测时 `evaluate(pred, target)` 返回指标字典。

**CPLM 适配结论：** 可直接复用于 ADMET、毒性、理化性质、蛋白性质、活性预测等模块。需要 CPLM 在外层封装 HTTP 输入输出，例如 `SMILES[] -> Molecule/PackedMolecule -> Tensor prediction -> JSON score table`。

### 4.2 药物-靶点/分子-蛋白相互作用执行器

`tasks.InteractionPrediction` 继承自 `PropertyPrediction`，用于多实体相互作用预测。它在 `preprocess()` 中根据训练样本里出现的实体名建立 `id2entity` 和 `entity2id`，在 `predict()` 中把 batch 中的实体名称映射为图对象，再交给底层模型输出相互作用分数。

**输入：**

- `batch[self.entity]`: 实体名称列表，例如药物名、蛋白名或其他图实体标识；
- `train_set.graphs`: 实体名到图对象的映射；
- 标签字段：相互作用/亲和力/分类标签。

**输出：**

- `predict()` 输出实体组合的预测分数；
- `forward()` 输出训练损失与指标；
- `evaluate()` 继承性质预测评测逻辑。

**CPLM 适配结论：** 可作为靶点-化合物活性预测、DTI、PPI 或蛋白-配体亲和力预测底座；但需要补充标准化实体 ID、外部数据库映射和服务化查询接口。

### 4.3 分子生成执行器

TorchDrug 提供 `tasks.AutoregressiveGeneration` 与 `tasks.GCPNGeneration` 等图生成任务，可用于分子生成和强化学习优化。

**生成输入：**

- `num_sample`: 需要生成的分子数量；
- `max_resample`: 无效动作重采样上限；
- `off_policy`: 是否使用 agent 模型；
- GCPN 还支持 `max_step`、`initial_smiles` 等参数。

**生成输出：**

- `generate(...)` 返回 `PackedMolecule`，其中每个元素可通过 `to_smiles()` 转为 SMILES；
- 生成任务内部可用 QED、SA、logP、penalized logP 等指标作为奖励或评估信号。

**CPLM 适配结论：** 适合补充 CPLM 的图生成算法库，但不支持自然语言引导、蛋白口袋条件生成、多模态提示词输入等大模型平台常见接口。若纳入 CPLM，需要在外层定义 `generation_request = {condition, objective, num_sample, constraints}`，并将输出规范化为候选 SMILES、分数、有效性、可视化结构文件。

### 4.4 合成规划/逆合成执行器

TorchDrug 的逆合成模块由三层组成：

1. `CenterIdentification`: 识别反应中心；
2. `SynthonCompletion`: 根据 synthon 补全反应物；
3. `Retrosynthesis`: 将上述两个子任务组合成完整 pipeline。

**Retrosynthesis 输入：**

- `center_identification`: 预训练反应中心识别子模型；
- `synthon_completion`: 预训练 synthon 补全子模型；
- `center_topk`: 每个产物预测的反应中心数量；
- `num_synthon_beam`: 每个 synthon 的 beam search 宽度；
- `max_prediction`: 每个产物最多输出反应物候选数；
- `metric`: 例如 top-K。

**批处理输入/输出：**

- 输入 `batch["graph"] = (reactant, product)`；推理时以 product 为主要输入；
- `predict()` 输出 `(reactant, num_prediction)`，其中 `reactant` 为候选反应物图，`num_prediction` 表示每个产物对应候选数量；
- `target()` 输出真实反应物图；
- `evaluate()` 计算候选反应物的 top-K 命中类指标。

**CPLM 适配结论：** 这是 TorchDrug 相比 OpenBioMed 报告中“合成规划执行器弱存在”的重要补充：TorchDrug 实际具备逆合成核心算法 pipeline。但它仍停留在 Python 任务类层面，缺少合成路线搜索、多步 retrosynthesis、反应条件预测、库存/成本约束、API 服务、任务队列与可视化报告。

### 4.5 靶点发现与蛋白任务执行器

TorchDrug 没有“靶点发现”业务模块，但具备若干可被 CPLM 靶点模块复用的算法基础：

- `Protein` 数据对象支持序列和 PDB 输入；
- `ContactPrediction` 支持蛋白接触图预测；
- `PropertyPrediction` 可用于蛋白功能、稳定性、亚细胞定位、酶分类等图/序列表示任务；
- `datasets` 包含 AlphaFoldDB、BindingDB、PDBBind、HumanPPI、YeastPPI、PPIAffinity、ProteinNet 等相关数据集。

**CPLM 适配结论：** 适合作为靶点发现算法训练底座，不适合作为完整靶点发现执行器。缺少靶点候选挖掘、疾病-靶点证据聚合、文献/知识图谱检索、蛋白口袋预测和药学解释报告接口。

### 4.6 临床优化执行器

TorchDrug 的临床相关能力主要体现在 ClinTox、SIDER、Tox21、ToxCast 等数据集和性质预测任务，可用于训练毒性、副作用、临床前安全性模型。

**CPLM 适配结论：** 只能覆盖临床优化的“分子风险打分/毒性预测”子环节；不包含真实世界临床数据、电子病历、药物相互作用处方审核、患者分层、临床试验入排标准优化等平台接口。

## 5. 训练、调度与评测接口

### 5.1 训练执行接口：core.Engine

`core.Engine` 是 TorchDrug 的训练/测试执行器，负责同步训练、评测、保存、加载和分布式并行。

**构造输入：**

```python
solver = core.Engine(
    task,
    train_set,
    valid_set,
    test_set,
    optimizer,
    scheduler=None,
    gpus=None,
    batch_size=1,
    gradient_interval=1,
    num_worker=0,
    logger="logging" | "wandb",
    log_interval=100,
)
```

**执行接口：**

- `train(num_epoch=1, batch_per_epoch=None)`
  - 输入：训练轮数、每轮 batch 数；
  - 输出：无直接返回，内部更新模型参数并记录 metric。
- `evaluate(split, log=True)`
  - 输入：`split` 为 `train`、`valid` 或 `test`；
  - 输出：指标字典。
- `save(checkpoint)` / `load(checkpoint)`
  - 输入/输出：PyTorch checkpoint 文件，包含模型和优化器状态。
- `load_config_dict(config)`
  - 输入：配置字典；
  - 输出：重建后的 Engine 实例。

**CPLM 适配结论：** `Engine` 可作为算法训练执行器，但不是 CPLM 的任务调度器或队列管理器。它不维护任务 ID、状态机、数据库记录、失败重试、优先级、资源配额、DAG 依赖或异步回调。

### 5.2 注册表与算法仓库雏形

`core.Registry` 提供按字符串注册和检索对象的机制，支持模型、任务、特征和指标通过层级名称调用。例如注册特征函数后，可在 `Molecule.from_smiles(..., atom_feature="my_feature")` 中按名称引用。

**CPLM 适配结论：** 这可以作为 CPLM “算法包/模型包注册机制”的轻量参考，但距离平台级算法仓库仍缺少模型元数据、版本、依赖环境、输入输出 schema、权限、发布审批和灰度上线能力。

### 5.3 评测指标接口

`torchdrug.metrics` 已实现多类评测函数：

- 分类：AUROC、AUPRC、F1 max、准确率、MCC 等；
- 回归：R2、MAE/RMSE 由任务层调用 PyTorch loss 实现；
- 生成/药化：logP、penalized logP、SA、QED、chemical validity 等；
- 排序/集合：variadic AUROC/AUPRC 等。

**输入/输出格式：**

- AUROC/R2 等：输入预测张量 `pred` 和标签张量 `target`，输出标量 Tensor；
- QED/SA/validity 等：输入 `PackedMolecule`，输出每个分子的评分 Tensor。

**CPLM 适配结论：** 指标函数可直接复用，但需补充统一评测任务定义、测试集版本、指标聚合、报告模板、模型对比和自动发布阻断规则。

## 6. 模块间接口链路示例

### 6.1 性质预测链路

```text
SMILES / 数据集文件
  -> datasets.Tox21 / Molecule.from_smiles
  -> Molecule / PackedMolecule(batch["graph"])
  -> models.GIN / GCN / MPNN / GearNet
  -> tasks.PropertyPrediction.predict()
  -> Tensor[N, num_task]
  -> tasks.PropertyPrediction.evaluate()
  -> {mae, rmse, auroc, auprc, r2, ...}
```

### 6.2 分子生成链路

```text
生成参数(num_sample, max_resample, objective)
  -> tasks.AutoregressiveGeneration 或 tasks.GCPNGeneration
  -> PackedMolecule
  -> Molecule.to_smiles()
  -> metrics.QED / SA / validity / logP
  -> 候选 SMILES + 分数表
```

### 6.3 逆合成链路

```text
产物分子图 product
  -> CenterIdentification.predict_synthon()
  -> synthon_batch
  -> SynthonCompletion.predict_reactant()
  -> Retrosynthesis.predict()
  -> reactant candidates + num_prediction
  -> Retrosynthesis.evaluate()
  -> top-K 命中指标
```

## 7. 与 OpenBioMed 调研结论的互补关系

从 CPLM 工程落地角度，OpenBioMed 与 TorchDrug 的互补性非常明显：

- **OpenBioMed 更接近平台层**：具备 Agent、工具注册、工作流、外部数据库查询、HTTP 接口等平台能力；
- **TorchDrug 更接近算法层**：具备高质量数据对象、数据集、图神经网络模型、训练引擎、逆合成、分子生成、性质预测和评测指标；
- **CPLM 推荐组合方式**：用 OpenBioMed 类架构承载应用层、规划器和工作流；用 TorchDrug 承载算法包、训练评测、数据集加载和部分执行器实现。

## 8. TorchDrug 对 CPLM 的可复用能力与缺口

### 8.1 可复用能力

1. **分子/蛋白图对象标准化能力**：可复用 `Molecule`、`Protein`、PackedMolecule/PackedProtein 作为算法内部张量对象。
2. **性质预测执行器**：`PropertyPrediction` 可作为 ADMET、毒性、活性、蛋白性质预测的训练与推理底座。
3. **合成规划核心算法**：`Retrosynthesis` pipeline 可补齐 OpenBioMed 合成规划接口弱的问题。
4. **分子生成算法库**：GCPN、GraphAF/autoregressive generation 可作为传统图生成算法备选。
5. **评测指标库**：AUROC、AUPRC、R2、QED、SA、validity 等可直接纳入 CPLM 评测器。
6. **训练引擎**：`Engine` 可复用为单任务训练、验证、测试、checkpoint 管理组件。

### 8.2 主要缺口

1. **无应用层 API**：没有 FastAPI/Flask/gRPC/WebSocket 或前端交互接口。
2. **无任务规划器**：没有 LLM Agent、自然语言解析、工具路由和自动计划生成。
3. **无任务队列与平台调度**：缺少任务 ID、状态、优先级、重试、持久化、异步回调、DAG。
4. **无统一服务化输入输出 Schema**：Python API 清晰，但跨模块/跨服务 JSON Schema 需自研。
5. **无 Pocket/对接/结构生成平台接口**：蛋白口袋、分子对接、结构约束生成能力不足。
6. **临床优化覆盖不足**：仅有毒性/副作用数据集与预测任务，不具备临床真实世界数据接口。
7. **算法仓库不完整**：Registry 是代码级注册表，不是平台级模型仓库。

## 9. 建议纳入原报告的补充结论

建议在原报告第 5 章后新增“小节：TorchDrug 算法层补充调研”，结论如下：

> TorchDrug 是 DeepGraphLearning 开源的 PyTorch 药物发现机器学习工具箱，不具备 OpenBioMed 式应用层、Agent 规划器、HTTP 工作流和外部工具调用体系，但在 CPLM 核心算法层、数据对象层和评测层具有较高复用价值。其 `Molecule`、`Protein`、`PropertyPrediction`、`InteractionPrediction`、`AutoregressiveGeneration/GCPNGeneration`、`Retrosynthesis`、`Engine` 与 `metrics` 模块可分别对齐 CPLM 的内部数据层、性质预测执行器、靶点/相互作用预测执行器、分子生成执行器、合成规划执行器、训练调度器和算法评测器。其中，逆合成模块可作为 OpenBioMed 合成规划接口缺失的关键补充；但 TorchDrug 缺少平台化服务接口、任务队列、DAG 编排、自然语言规划、外部数据库实时查询、临床真实世界数据优化和统一模型仓库能力。因此，CPLM 1 工程落地宜采用“OpenBioMed 作为平台编排层 + TorchDrug 作为算法执行与评测层”的组合架构。

## 10. 推荐接口标准化封装方案

为将 TorchDrug 纳入 CPLM，可在外层新增以下统一服务接口：

### 10.1 性质预测服务

**请求 JSON：**

```json
{
  "task": "molecule_property_prediction",
  "model": "gin_tox21",
  "inputs": [{"type": "smiles", "value": "CCOC(=O)N"}],
  "properties": ["tox21_NR-AR", "qed", "sa"],
  "return_format": "json"
}
```

**响应 JSON：**

```json
{
  "task_id": "...",
  "outputs": [
    {
      "input": "CCOC(=O)N",
      "canonical_smiles": "CCOC(N)=O",
      "scores": {"tox21_NR-AR": 0.12, "qed": 0.63, "sa": 2.41}
    }
  ],
  "artifacts": []
}
```

### 10.2 分子生成服务

**请求 JSON：**

```json
{
  "task": "molecule_generation",
  "algorithm": "gcpn",
  "num_sample": 100,
  "initial_smiles": "C",
  "objectives": ["qed", "sa"],
  "constraints": {"max_atom": 50}
}
```

**响应 JSON：**

```json
{
  "outputs": [
    {"smiles": "...", "valid": true, "qed": 0.81, "sa": 2.9}
  ],
  "summary": {"validity": 0.94, "num_returned": 100}
}
```

### 10.3 逆合成服务

**请求 JSON：**

```json
{
  "task": "retrosynthesis",
  "product": {"type": "smiles", "value": "..."},
  "center_topk": 2,
  "num_synthon_beam": 5,
  "max_prediction": 10
}
```

**响应 JSON：**

```json
{
  "product": "...",
  "routes": [
    {
      "rank": 1,
      "reactants": ["...", "..."],
      "score": -1.23,
      "metadata": {"source": "torchdrug.Retrosynthesis"}
    }
  ]
}
```

## 11. 最终评价

TorchDrug 在 CPLM 参考架构中的定位应从“平台实现”调整为“算法与评测底座”。若只看 CPLM v0.1 架构图，TorchDrug 对底部“算法仓库、执行器、评测器、内部数据”支撑较强；对上层“应用、任务规划、任务队列、工作流调度、外部数据服务”支撑较弱。建议 CPLM 报告中将 OpenBioMed 作为平台层主参考，将 TorchDrug 作为算法层关键补充，尤其用于补齐性质预测、分子生成、逆合成和指标评测的可复用实现依据。
