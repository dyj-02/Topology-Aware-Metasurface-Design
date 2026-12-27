# 双通道宽带复反射预测

代码和数据用于复核全频扩展实验。研究对象为具有四条或五条有效金属条带的单元，固定输出 2–18 GHz 的 33 个频点，间隔 0.5 GHz。未使用真实电场作为预测输入。

## 数据重划分对预测性能的影响

我们将 8,808 个设计重新划分一次，用同一组 47 个频谱分支比较两次划分下的预测性能。该组合不含场监督编码器。两次划分均包含 6,163 个训练设计、1,337 个验证设计和 1,308 个测试设计。互为旋转或镜像的图案始终归入同一集合。其中 206 个设计同时出现在两个测试集中。

| 数据划分 | 2–18 GHz 联合复 R² | 2–11.5 GHz R² | 12–18 GHz R² | 复 MAE | 圆周相位 MAE |
|---|---:|---:|---:|---:|---:|
| 原划分 | 0.8188 | 0.7264 | 0.9055 | 0.1129 | 7.965° |
| 新划分 | 0.8184 | 0.7336 | 0.8979 | 0.1127 | 8.061° |

重划分后，全频 R² 变化为 −0.0004。低频段提高 0.0072，高频段下降 0.0076。另一项两折检验固定了发布模型的上游模型和高频预测，仅重训低频分支，全频 R² 从 0.8214 变为 0.8193。

训练范围、划分种子和配对置信区间见 [重划分实验方法](PROTOCOL.md#split-sensitivity-experiments)。

## 目录和安装

解压 Code.zip 或克隆代码仓库，进入 run.py 所在目录。将所需附件直接解压到该目录，使 data、weights 两个文件夹与 run.py 同级。请使用同一发布版本的附件。

| 用途 | 所需附件 |
|---|---|
| 复算归档预测指标、评价场图、分支复训 | Training_Database.zip |
| 预测示例或自定义单元 | Pretrained_Weights.zip |
| 完整校验、重新预测测试集、使用复训后的分支做预测 | 两个附件 |

使用 Python 3.11 及以上版本。Windows 下执行以下命令。

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python run.py score

复算归档指标只需 NumPy。推理和训练请先安装与硬件匹配的 PyTorch，再执行 python -m pip install -r requirements-training.txt。完整训练需要 CUDA。绘图另装 requirements-figures.txt。打包检查使用 Python 3.14.3、NumPy 1.26.4 和 PyTorch 2.11.0+cu128。原训练记录为 NumPy 2.5.1 和 PyTorch 2.14.1+cu130，跨环境复训可能存在数值差异。

## 常用操作

| 任务 | 命令 |
|---|---|
| 检查数据及权重文件的 SHA-256 | python run.py verify |
| 复算全频和分段指标、相位误差及置信区间 | python run.py score |
| 复算 273 个设计的空间分布和动态变化得分 | python run.py field-score |
| 生成原流程诊断图与数据 | python run.py figures |
| 使用冻结权重运行八个示例 | python run.py predict --device cpu |
| 从几何重新预测全部历史测试设计 | python run.py replay |
| 检查新增分支训练数据 | python run.py train --check --work check11 |
| 重新训练 12 个候选并选取组合 | python run.py train |
| 使用新训练权重和冻结上游模型运行示例 | python run.py predict --trained runs/train --work refit |
| 核验高频组件输入 | python run.py high --check --work check10 |
| 单独训练高频读出层 | python run.py high --work high_fit |
| 在 CPU 检查场监督首批前向输出 | python run.py field --check --work field_check |
| 复训动态及多层场监督分支 | python run.py field --work field_fit |

运行 V11 训练后在 runs/train/outputs/fullband_v11 查看 validation.csv、lock.json 和各候选权重。每次训练使用新的 --work 目录。场监督和高频组件复训使用已提供的特征与标签，重训输出不自动替换冻结的上游组件。原始仿真工程、原始全分辨率场库和更早各代模型的从零预训练不在复跑范围内。

## 自定义预测

将 N 个设计保存为包含 gene 数组的 NPZ，形状 N × 20，单位 mm。每条带由两个平面参考点定义，每四列依次为 x1、y1、x2、y2。重合的参考点表示未激活条带。请遵循原项目 9 mm 图案窗口和固定层结构。

    python run.py topology --input genes.npz --output geometry.npz
    python run.py predict --input geometry.npz --output spectra.npz

第一步由几何生成 11 个拓扑量。第二步保存 prediction 和 frequency_GHz。预测维度为 N × 2 × 33，通道顺序为数据库 x、y 两个对角反射系数。示例输入可从 weights/outputs/performance_v8/example.npz 取得。

未指定 --device 时默认使用 CUDA。模型只读取几何基因与拓扑描述量。程序在临时目录中恢复推理所需的共享权重文件，结束后自动清理。

## 核查要点

data/cohort.csv 逐行列出 15,226 个候选的去留及最终划分，row0 从零计数。冻结库中 6,163 个设计用于训练，678 个用于选择，659 个用于确认，1,308 个用于历史测试。训练数据中的 2,192 个几何具有关联场记录，实际进入空间分支监督的是 1,103 个，其中 905 个还具有多层监督。测试时有 273 个设计用于评估场图，完整反射谱评价始终覆盖 1,308 个设计。

复 R² 的分母使用评价范围内一个整体复均值。圆周相位误差先求角度差，再按 360° 包裹至 ±180°，最后取绝对值。全频 R² 为 0.821399，复 MAE 为 0.112285，圆周相位 MAE 为 7.9230°。该测试集过去已多次评价。

完整数据准入规则、历史分支的质量筛选与降权、训练参数和场图指标见 PROTOCOL.md。
