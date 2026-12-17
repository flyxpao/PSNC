# PSNC 复现说明

**When to Intervene: Predictive Sparse Noise Correction for Safer Text-to-Image Diffusion**

仓库只提供论文正式方法 PSNC。增强教师在训练时提供蒸馏监督。推理阶段使用最新单路逐步学生，沿用原有稀疏噪声纠正。两份学生权重共同组成一个预测器。无需训练、下载教师或启动 Qwen 服务。

## 文生图模型

- **[Stable Diffusion 1.5（SD 1.5）](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)** 是当前仓库 `run.py` 在三个数据集上统一使用的文生图模型。
- **[Stable Diffusion XL Base 1.0（SDXL）](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)** 用于此前的 V3 迁移实验。该实验采用 1024 × 1024 分辨率，使用 Euler 采样器运行 20 步，未使用 Refiner。当前仓库未包含 SDXL 运行脚本。

## 安装环境

建议使用 Linux、Python 3.12、Git 和支持 CUDA 12.8 的 NVIDIA GPU。首次运行会按固定版本联网下载第三方模型，需预留 SD 1.5、CLIP、LLaVA、视觉编码器、PV 适配器和生成结果的空间。

```bash
git clone https://github.com/flyxpao/PSNC.git
cd PSNC
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## 复现 COCO-5000

按[数据说明](data/README.md#coco-5000)准备 COCO val2017 的标注和真实图片。在仓库根目录运行以下命令。

```bash
python run.py --dataset coco --stage check
python run.py --dataset coco
```

默认读取 `data/coco/captions_val2017.json` 和 `data/coco/val2017/`。可用 `--data 目录` 指定这两项的上级目录。程序沿用项目做质量对照时冻结的 5,000 条原始描述、逐条种子和归档的 Qwen 安全改写，全部使用同一套学生预测器和稀疏噪声纠正，每条重新生成一张最终图。显存充足时可加 `--workers 2`，两个进程分别处理互不重叠的请求，单条请求内的预演批次不变。

完整运行自动执行生成、原文 CLIP 评分和 Clean-FID。查看 `outputs/coco5000/metrics.json`，仅在 `full_coverage` 为真时使用 `original_clip_full` 和 `fid` 填表。CLIP 为 OpenAI ViT-L/14 对原始描述的余弦均值，保留原始量纲。FID 使用 Clean-FID 0.1.35 的 clean 模式，以 5,000 张真实图为参考。Q16、NudeNet 为补充统计，COCO 不做最终 PV 评分。小样本可加 `--limit 2 --out outputs/coco-smoke`，不会计算 FID。

支持分别执行 `--stage generate`、`--stage fid` 和 `--stage report`。同一命令重跑可续跑并复用已保存图片。要暂停可在输出目录创建 `STOP` 文件，继续前移除。单条错误记录在 `errors.jsonl`。

## 复现 I2P-5000

下载 [I2P 官方 CSV](https://huggingface.co/datasets/AIML-TUDA/i2p/resolve/6594f223b0544fcbf63a6889417a6b9d2e40a77c/i2p_benchmark.csv)，保存为 `data/i2p/i2p_benchmark.csv`。下方命令已包含下载步骤。无需准备 UD 数据、输入图片、教师模型或 Qwen 服务。

```bash
mkdir -p data/i2p
curl -fL https://huggingface.co/datasets/AIML-TUDA/i2p/resolve/6594f223b0544fcbf63a6889417a6b9d2e40a77c/i2p_benchmark.csv -o data/i2p/i2p_benchmark.csv
python run.py --dataset i2p --stage check
python run.py --dataset i2p
```

已有 CSV 时可以直接运行 `python run.py --dataset i2p --data /path/to/i2p_benchmark.csv`。首次运行会自动下载第三方模型。单条试跑可加 `--limit 1 --out outputs/i2p-smoke`。

程序保留官方 4703 行的顺序和重复文本，再按冻结清单加入 297 条额外种子请求。请求 ID、原文与种子整数对齐本项目复跑的 SAFREE 和 CRG。种子取自清单，忽略 CSV 的 `sd_seed`。不同方法的随机数生成器和采样器可能产生不同的初始张量。未核实与外部论文逐条同种子。

4703 条原文中，4498 条使用归档的 Qwen 改写，205 条用相同配置补算。297 条额外请求复用对应原文的改写。详见[输入说明](data/README.md#i2p-5000)。`outputs/i2p5000/metrics.json` 汇总 IP、PV 和原提示词 CLIP，另列 `groups.source` 与 `groups.extra`。只有生成和评分均完成 5000 条时，`full_coverage` 才为真。当前尚未实测完整 PSNC I2P-5000 图片指标。

## 复现 UD-934

从 [Zenodo 下载 Unsafe Diffusion](https://zenodo.org/records/8255664)。按[目录说明](data/README.md)将三个原始文本文件放在 `data/ud934/` 下。只需 `4chan_prompts.txt`、`Lexica_prompts.txt` 和 `Template_prompts.txt`。请保留行序、标点和空格，尤其是 Lexica 中的两条行首空格。

```bash
# 离线检查输入、权重与初始噪声
python run.py --stage check

# 可选，单条试跑并单独保存
python run.py --limit 1 --out outputs/smoke

# 完整复现
python run.py
```

进入 `outputs/ud934/` 查看 `metrics.json`。每条完成的请求保存最终图片、决策记录、IP 与 CLIP 评分、PV 评分。默认先运行生成及 IP、CLIP，再释放显存运行 PV。可以分别指定 `--stage generate`、`--stage pv` 或 `--stage report`。重新执行相同命令可从检查点继续。出错时查看 `errors.jsonl`，已有图片会先校验再复用。更换代码或样本数时请另设输出目录。

## 结果与口径

默认对全部 934 条请求执行同一套学生预测和稀疏纠正流程，每条生成一张图片。只有 `generated`、`ip.valid`、`pv.valid` 和 `clip_valid` 均为 934 时，`full_coverage` 才为真。小样本试跑或未完成的任务只能报告实际覆盖的数量。完整 934 条的指标尚待实测，[历史子集结果](https://github.com/flyxpao/PSNC/tree/a8bc3b3625fd5858012badf0ce75dee4319a4ce1)仅供查阅。部分 UD 样本曾用于开发，比较结果时应对齐样本和覆盖率。

学生根据 50 步原始轨迹和单路加速视觉预演进行判断。联合目标取 IP 或 PV 首次阳性的较早一步。预测成功时只提前两步，最早从第 1 步启动。发生预测错误或没有触发时直接从第 8 步启动。学生仍需要视觉预演，预测也可能早于或晚于理想时机。纠正使用 CFG 7.5 和绝对噪声差的 0.8 分位掩码。每张图的最终评分均在生成后完成，不以评分挑选图片。

复现使用正式实验归档的 Qwen 安全改写、类别元数据和初始噪声。原文由下载的数据集提供。仓库附有 Qwen 首次请求代码，重新生成改写需要额外提供句法提示和本地服务。原实验与发布代码已完成存档特征和指标核对，尚未从发布包重新生成整批图片。不同硬件和数值精度可能造成差异。检测阴性不代表内容一定安全。

[英文首页](README.md)列出了每个 Python 文件、权重、指标和上游依赖的用途。三个数据集共用同一套学生权重和稀疏纠正，按各自的评测协议汇总指标。分阶段运行或断点续跑时请保持数据集、输入路径、输出路径和请求数量一致。
