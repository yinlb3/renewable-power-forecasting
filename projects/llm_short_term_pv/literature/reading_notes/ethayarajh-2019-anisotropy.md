# Ethayarajh 2019：上下文表示的各向异性、基线校正与“高相似≠无信息”

- **文献**：Ethayarajh K. *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings.* EMNLP-IJCNLP 2019，DOI `10.18653/v1/D19-1006`（ACL 页面 `https://aclanthology.org/D19-1006/`）。
- **阅读层级**：官方 ar5iv HTML 缓存覆盖 **Sec.1–6 Conclusion 全部正文**（附录未截取）+ 本地官方代码快照。
- **本地唯一资产**：
  - 源 HTML：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\src_ethayarajh2019.html`。
  - 清洗文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\ethayarajh2019.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\ethayarajh2019.zh_llm.txt`。
  - 官方代码本地单份克隆：`D:\Project\renewable-power-forecasting-main\cache\ref_code\contextual_ethayarajh`（commit `c10c992a20d09660bcbac1e84466a3004374317c`，仓库**无 LICENSE 文件**，仅本地阅读参考，不复制源码进项目）。

## 1. 各向异性是常态，且越高层往往越强（Sec.4, Fig.1–3）

- 作者报告在 BERT、ELMo、GPT-2 的大多数层中，随机抽取的不同上下文词向量平均余弦相似度**非零且偏向高值**（除 ELMo 字符级输入层外）；一般而言更高层更各向异性（Fig.1 及正文）。
- 词在句内与其他词的相似度（intra-sentence similarity）和自相似度（self-similarity）若直接拿原始余弦解释，会受到背景各向异性干扰。

## 2. 各向异性校正基线（Sec.3.4, 式(4)）

- 作者给出一条对研究极有启发的方法论：**当空间中任意两个随机向量的平均余弦接近 0.99 时，自相似度 0.95 反而可能代表上下文化很强**（0.95 比随机基线 0.99 更分散/更特异）。
- 校正办法（Sec.3.4）：计算均匀随机抽样表示的余弦期望基线 $\mathrm{Baseline}(f_\ell) = \mathbb{E}_{x,y\sim U(\mathcal{O})}[\cos(f_\ell(x),f_\ell(y))]$，再从原始指标中**减去该基线**；MEV（最大可解释方差）也减去随机表示第一主成分解释率的基线。估计时用 1,000 个随机抽样表示。

## 3. 结论：各向异性与上下文特异性同步增长（Sec.6 Conclusion）

- 上层 ELMo/BERT/GPT-2 产生更具上下文特异性的表示，而这种上下文特异性增长**总是伴随各向异性增长**（both trends co-occur）——直接说明“高相似/窄锥”并不排斥高任务信息量。
- 经各向异性校正后，静态词嵌入平均只能解释上下文表示方差的 **<5%**（作者据此说明静态嵌入在最佳情况下也无法替代上下文嵌入）。

## 4. 对本研究的借鉴

- 比较真实 LLM 句向量与随机向量前，先看**基线几何偏移**：如果真实嵌入整体挤在高余弦窄锥内，直接用未经校正的余弦距离判断“语义区分度”会误判；应参考式(4)计算相对随机基线的超额差异，或先做均值中心化/白化再评估。
- 注意本文测量的是 **词级 token 表示**（BERT/ELMo/GPT-2），不是句级任务向量；把结论推广到“句级 mean-pool 条件向量”时需在自己的句级缓存上重新测均值基线与有效秩。

作者：yinlb；整理日期：2026-12-30