# Nie et al. 2023（PatchTST）：通道独立、切 patch 与官方训练配置规范（基线视角）

- **文献**：Nie Y., Nguyen N. H., Sinthong P., Kalagnanam J. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023（arXiv `2211.14730`）。
- **阅读层级**：本地已有全文 PDF 与既有全文文本缓存原地核对 + 官方 GitHub 模型源码单文件核对。**所有原稿与文本均原地引用，未复制进本工作区**。
- **共享唯一资产（不复制）**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\pv_pvod_day_ahead\literature\papers\Nie Y et al - 2023 - A_Time_Series_is_Worth_64_Words_Long-term_Forecasting_with_Transformers.pdf`。
  - 既有全文文本单份缓存：`D:\Project\renewable-power-forecasting\projects\pv_pvod_day_ahead\literature\text\Nie Y et al - 2023 - A_Time_Series_is_Worth_64_Words_Long-term_Forecasting_with_Transformers.txt`（旁工作区既有文件，本次未重建）。
  - 证据切片单份缓存（本次唯一生成一份）：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\Nie Y et al - 2023 - A_Time_Series_is_Worth_64_Words_Long-term_Forecasting_with_Transformers.deep.txt`。
  - 官方模型文件本地单份保存：`D:\Project\renewable-power-forecasting-main\cache\ref_code\patchtst_official\models\PatchTST.py`（官方仓库 `https://github.com/yuqinie98/PatchTST`，Apache-2.0，HEAD commit `204c21efe0b39603ad6e2ca640ef5896646ab1a9`）。

## 1. 两个核心设计（PDF p.1, p.4 Fig.1）

- **Patching**：把单变量序列切成长度 $P$、步长 $S$ 的 patch 作为 token（p.4）。原文给数值例子：$L=336, P=16, S=8$ 时训练时间在大数据集上最多降低约 **22 倍**（Table 1 与 Sec.2 文字）。
- **Channel-independence（通道独立）**：每个通道只含一条单变量序列，**所有通道共享同一个嵌入层和同一组 Transformer 权重**（p.1 摘要与 p.4 Fig.1(a)）。
- **官方代码印证（`PatchTST.py` 第 80–91 行）**：输入形状为 `[Batch, Input_length, Channel]`，forward 先 `permute(0, 2, 1)` 变成 `[Batch, Channel, Input_length]` 再送入 `PatchTST_backbone`（有 `individual` 配置项控制各通道独立或共享线性头细节）；这与把所有变量 flatten 后塞进一个公共大 Linear 头的写法不同。
- 原文同样采用 **Flatten + Linear Head**（p.4 Fig.1 模块标签）：因此批评/评价 PatchTST 时不能说“有 flatten 头就不是 PatchTST”，关键区别是 **channel-independent 作用在单变量序列上**。

## 2. 常用窗口与训练配置（PDF p.6）

- 论文常用默认回看窗口 $L = 336$，默认 patch $P = 16$、stride $S = 8$（patch 数 42，常称 PatchTST/42；更大模型用 PatchTST/64，p.6）。
- 自监督预训练与微调流程（p.6，注意不要与纯监督设定混写）：先自监督预训练 **100 epochs**；然后两种监督选项：(a) **linear probing**：冻结其余网络，仅训线性头 **20 epochs**；(b) **两步微调**：先做 **10 epochs linear probing** 更新头，再做 **20 epochs end-to-end fine-tuning**。
- 作者指出两步策略（linear probe + fine-tune）优于直接微调，说明输出头先稳定后再全量微调对 Transformer 时序迁移有正面作用。

## 3. 在光伏 NWP→功率任务中的适配说明要点

- 若输入改为**未来多变量 NWP 协变量序列**而非历史单变量功率序列，属于对输入物理含义的实质改造：需要在方法说明中写清通道定义（把各气象变量当 channel 还是把目标功率序列当主 channel），以及各气象通道共享 backbone 的合理性。
- 对比基线表若写 `PatchTST`，同时标注 patch_len、stride、seq_len、head 类型和训练轮数；不要与 iTransformer（inverted variable token）混称。

作者：yinlb；整理日期：2026-12-30