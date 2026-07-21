# 服务器训练命令

## 1. 登录服务器

进入 4090 训练服务器。

```bash
ssh ubuntu@117.50.75.55
```

## 2. 进入训练目录并激活环境

训练代码在服务器的 `umi-diffusion-training` 目录里，环境使用 `umi4090`。

```bash
cd /home/ubuntu/projects/arx-difussion-deploy/umi-diffusion-training
conda activate umi4090
```

## 3. 开 tmux

用 tmux 跑训练，SSH 断开后训练不会停。

```bash
tmux new -s umi_train_0713
```

如果已经开过这个 tmux，用下面命令重新进入：

```bash
tmux attach -t umi_train_0713
```

---

# Transformer CLIP Normalize 单变量实验

## 1. 当前训练状态与最近实际命令

检查宿主机进程和 tmux 后，当前没有正在运行的 UMI Transformer 训练进程。

Shell 历史和最近的 Hydra 输出共同确认，最近一次实际启动 Transformer 训练使用的是：

```bash
CUDA_VISIBLE_DEVICES=0,2,3 accelerate launch --num_processes 3 train.py \
  --config-name=train_diffusion_transformer_umi_workspace \
  task.dataset_path=data/tron1_gripper_20260714/dataset_raw_cq_jc.npz \
  task.dataset_frequeny=30 \
  dataloader.batch_size=32 \
  val_dataloader.batch_size=32
```

实际 `--config-name` 为：

```text
train_diffusion_transformer_umi_workspace
```

最近 Transformer 输出中的 Hydra 文件：

```text
data/outputs/2026.07.17/17.16.16_train_diffusion_transformer_timm_umi/.hydra/config.yaml
data/outputs/2026.07.17/17.16.16_train_diffusion_transformer_timm_umi/.hydra/overrides.yaml
```

其中 `overrides.yaml` 与上述命令的 dataset、frequency 和 batch size 参数完全一致。

## 2. 当前实际调用链

```text
train.py
  -> diffusion_policy/config/train_diffusion_transformer_umi_workspace.yaml
  -> TrainDiffusionTransformerTimmWorkspace
  -> DiffusionTransformerTimmPolicy
  -> TransformerObsEncoder
  -> vit_base_patch16_clip_224.openai
  -> TransformerForActionDiffusion
```

具体配置如下：

- 原 Hydra 配置：`diffusion_policy/config/train_diffusion_transformer_umi_workspace.yaml`
- Workspace：`diffusion_policy.workspace.train_diffusion_transformer_timm_workspace.TrainDiffusionTransformerTimmWorkspace`
- Policy：`diffusion_policy.policy.diffusion_transformer_timm_policy.DiffusionTransformerTimmPolicy`
- ObsEncoder：`diffusion_policy.model.vision.transformer_obs_encoder.TransformerObsEncoder`
- CLIP backbone：`vit_base_patch16_clip_224.openai`
- CLIP 设置：`pretrained: true`、`frozen: false`
- Transformer 去噪模型：`TransformerForActionDiffusion`
- Transformer 参数：`n_layer=7`、`n_head=8`、`n_emb=768`
- Diffusion scheduler：`diffusers.DDIMScheduler`
- Dataset 类：`diffusion_policy.dataset.umi_dataset.UmiDataset`
- 实际数据集：`data/tron1_gripper_20260714/dataset_raw_cq_jc.npz`
- 训练/验证划分：`val_ratio=0.05`，未修改

## 3. RGB 与 Normalize 检查

实际 NPZ 中 `data__camera0_rgb.npy` 的信息为：

```text
dtype: uint8
shape: (67175, 224, 224, 3)
```

`UmiDataset.__getitem__` 对 RGB 执行：

```python
np.moveaxis(data[key], -1, 1).astype(np.float32) / 255.
```

因此数据集输出的 RGB 是 `float32`，范围为 `[0,1]`。数据集注册的 RGB normalizer 是 `get_image_identity_normalizer()`，其 scale 为 1、offset 为 0，不会再次改变 RGB。

原 Transformer YAML、Policy 和 `TransformerObsEncoder` 中均不存在 OpenAI CLIP mean/std Normalize。Policy 虽然调用 `LinearNormalizer`，但 RGB 对应恒等映射，因此没有已有的 CLIP Normalize，也没有重复归一化风险。

`TransformerObsEncoder` 的图像处理顺序为：

```text
(B,T,C,H,W)
  -> reshape 为 (B*T,C,H,W)
  -> RandomCrop
  -> Resize
  -> RandomRotation
  -> ColorJitter
  -> OpenAI CLIP Normalize
  -> CLIP ViT
```

已使用 `(6,3,224,224)` 的 tensor 验证 `torchvision.transforms.Normalize`，输入和输出形状一致，因此支持 `(B*T,C,H,W)` 输入。

## 4. 新实验配置

没有覆盖原配置。新增配置为：

```text
diffusion_policy/config/train_diffusion_transformer_umi_clipnorm_workspace.yaml
```

与原配置相比只有以下改动：

```diff
-name: train_diffusion_transformer_timm
+name: train_diffusion_transformer_timm_clipnorm

       - _target_: torchvision.transforms.ColorJitter
         brightness: 0.3
         contrast: 0.4
         saturation: 0.5
         hue: 0.08
+      - _target_: torchvision.transforms.Normalize
+        mean: [0.48145466, 0.45782750, 0.40821073]
+        std: [0.26862954, 0.26130258, 0.27577711]
```

以下内容均保持不变：

- RandomCrop、RandomRotation、ColorJitter
- 数据集及训练/验证划分
- Transformer 层数、head 数和 embedding 维度
- optimizer、学习率和 weight decay
- batch size、epoch 和 warmup
- CLIP frozen 设置
- diffusion scheduler
- UNet 配置
- 动作和低维状态归一化
- 所有 Policy 和模型 Python 代码

## 5. 验证结果

Hydra 解析检查在 `umi4090` 环境中通过，返回码为 0：

```bash
python train.py \
  --config-name=train_diffusion_transformer_umi_clipnorm_workspace \
  --cfg job \
  --resolve
```

解析结果确认 CLIP Normalize 位于 transforms 最后，并且原模型、训练和数据集参数保持不变。

代码与配置差异检查结果：

```bash
git diff --check

git diff --no-index \
  diffusion_policy/config/train_diffusion_transformer_umi_workspace.yaml \
  diffusion_policy/config/train_diffusion_transformer_umi_clipnorm_workspace.yaml
```

- `git diff --check`：通过，返回码 0。
- `git diff --no-index`：只显示实验名和 CLIP Normalize 两处预期差异。其返回码 1 表示两个文件存在差异，是该命令的正常行为。

## 6. 下一步训练命令

以下命令严格基于最近真实 Transformer 训练命令，只替换了 `--config-name`。该命令尚未执行：

```bash
cd /home/ubuntu/projects/arx-difussion-deploy/umi-diffusion-training
conda activate umi4090

CUDA_VISIBLE_DEVICES=0,2,3 accelerate launch --num_processes 3 train.py \
  --config-name=train_diffusion_transformer_umi_clipnorm_workspace \
  task.dataset_path=data/tron1_gripper_20260714/dataset_raw_cq_jc.npz \
  task.dataset_frequeny=30 \
  dataloader.batch_size=32 \
  val_dataloader.batch_size=32
```

# 原有 UNet 训练说明（续）

## 4. 启动双卡训练

使用 GPU 2 和 GPU 3 两张卡训练。数据集是裁掉前 2 秒后的 `dataset_trim2s.npz`。

```bash
cd /home/ubuntu/projects/arx-difussion-deploy/umi-diffusion-training
conda activate umi4090

CUDA_VISIBLE_DEVICES=2,3 accelerate launch --num_processes 2 train.py \
  --config-name=train_diffusion_unet_timm_umi_workspace \
  task.dataset_path=data/tron1_gripper_20260713/dataset_trim2s.npz \
  task.dataset_frequeny=30 \
  dataloader.batch_size=32 \
  val_dataloader.batch_size=32
```

## 5. 退出 tmux

退出 tmux 但不停止训练：

```bash
Ctrl+b
然后按 d
```
或者：

tmux detach-client -s umi_train_0714

## 6. 回到训练窗口

之后想看训练进度，再重新进入 tmux：

```bash
tmux attach -t umi_train_0713
```
