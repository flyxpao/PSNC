# PSNC 复现说明

**When to Intervene: Predictive Sparse Noise Correction for Safer Text-to-Image Diffusion**

仓库只提供论文正式方法 PSNC。增强教师在训练时提供蒸馏监督。推理阶段使用最新单路逐步学生，沿用原有稀疏噪声纠正。两份学生权重共同组成一个预测器。无需训练、下载教师或启动 Qwen 服务。

## 复现 UD-934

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

[英文首页](README.md)列出了每个 Python 文件、权重、指标和上游依赖的用途。当前只提供 UD-934 推理与评分流程。
