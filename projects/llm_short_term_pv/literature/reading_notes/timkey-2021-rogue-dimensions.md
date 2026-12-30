# Timkey & van Schijndel 2021（Rogue Dimensions）：少数维度主导余弦相似度与标准化修正

- **文献**：Timkey W., van Schijndel M. *All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality.* EMNLP 2021。
- **阅读层级**：官方 ar5iv HTML 全文前 100 KB + 本地官方源码/notebook 快照核对。**覆盖 Sec.1–4.5（含 Table 1、Table 2）**；后续附录未在本次 HTML 截取内。
- **本地唯一资产**：
  - 源 HTML：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\src_rogue_dims.html`。
  - 清洗文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\rogue_dims.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\rogue_dims.zh_llm.txt`。
  - 官方代码本地单份克隆：`D:\Project\renewable-power-forecasting-main\cache\ref_code\rogue_dims`（commit `84f40096f1be5fa9dc40a8c85cd9a916d93c9675`，**Apache-2.0**；主体为 `replication.ipynb` 及 `visualize_contribution_mismatch/`、`word_sim/`）。

## 1. 核心区分：抬高平均余弦 vs 决定余弦的变化（Sec.3.1–3.2）

- 作者把“让平均 cosine 接近 1”与“驱动 cosine 变化量”分开分析：
  - 若某维度均值很大但跨 token **方差接近 0**，它会抬高平均 cosine 到接近 1，却不改变相似度排序；
  - 若某维度均值接近 0 但**方差极大**，它本身甚至不一定拉高平均各向异性，却会主导相似度差异。
- 实验方法（Sec.3.2, 式(5)）：计算原始全空间余弦 `C(S)` 与移除贡献最大的 `k ∈ {1,3,5}` 个维度后余弦 `C'(S)` 的 Pearson 相关平方 $r^2 = \mathrm{Corr}[C, C']^2$（表示移除少数维度后原相似度差异还剩多少方差能被解释）。

## 2. 具体数值证据（Sec.3.2.2 Table 2 缓存核对）

- 高层语言表示中，去掉极少数维度就会大幅改变两两相似度关系：
  - **GPT-2 layer 11**：去掉贡献最大 1/3/5 维后，$r^2$ 分别为 **0.967 / 0.352 / 0.352**；layer 12 更降为 **0.819 / 0.232 / 0.232**；
  - **BERT layer 11**：去掉 1 维后 $r^2$ 仅 **0.046**（去掉 3/5 维也仅 0.048）——说明 BERT 末层余弦差异几乎由单个维度主导；
  - 对比底层 layer 0 的 $r^2$ 多为 0.99 左右（GPT-2/BERT/XLNet 0.999），说明该现象主要是高层上下文化表征的几何属性。

## 3. 表征质量与模型行为不匹配及标准化（摘要与 Sec.4 方向）

- 论文核心结论（摘要及 Sec.3–4）：支配相似度指标的维度与对模型实际预测行为重要的维度存在明显错位。
- 作者明确指出简单后处理如 **standardization（标准化/去均值缩放）** 能校正 rogue dimensions 对几何指标的遮蔽，揭示底层表征质量。本地 `replication.ipynb` 中可检索函数 `get_model_mean_std_pcs`（先取样本均值与逐维标准差等后处理参数）。

## 4. 对句向量评估与白化选择的启示

- **高余弦相似度本身不能证明两个向量没有区别**：少数近似恒定的共有大分量会把 cos 推到 0.999，而排序信息仍藏在其余维度或某些非主能量维度里。
- 反过来，高方差但无语义的维度也可能主导距离变化；因此做白化/去均值/PCA 降维时不能只按方差大小盲信主成分，最好配合下游任务的小规模验证（如线性探针/小读出头交叉验证）来选变换方式与保留维数 `k`。

作者：yinlb；整理日期：2026-12-30