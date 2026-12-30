# 文献阅读笔记总索引与 PDF 下载清单（无人值守阶段）

- 生成日期：2026-12-29。执行纪律：主文献全文精读；其余全部只做粗读（题名/关键词/摘要/公开 Highlights），**已下载的粗读 PDF 一律未读取**。
- 定位说明：本目录文献仅作机制证据与相关工作素材；本研究采用问题驱动、独立命名新方法的成文视角，不写「在某篇论文上改进」。当前唯一执行方案见 [research_plan_cn.md](../research_plan_cn.md)。
- 期刊门槛：中文限《中文核心期刊要目总览》2023 版（北大核心）；英文期刊严格区分 SCIE 二区以上、边缘口径（JCR Q1/Q2 但中科院 3 区）与不达标（ESCI/JCR Q3）；CCF-A 会议单列标注为非 SCI 方法参考。

## 1. 阅读笔记索引

- 主文献精读：`projects/llm_short_term_pv/literature/reading_notes/ge-2025-cov-time-llm.md`
- 中文北大核心粗读笔记（47 篇，含补检 D10）：`projects/llm_short_term_pv/literature/reading_notes/skim-zh-pku.md`
- 英文 SCI 期刊粗读笔记（37 篇，含补检英文条目，边缘/不达标单列）：`projects/llm_short_term_pv/literature/reading_notes/skim-en-sci.md`
- 方法原典与顶会参考笔记（7 篇）：`projects/llm_short_term_pv/literature/reading_notes/skim-llm-methods.md`
- 补充专题粗读笔记：NWP 多步策略、跨提前量共享与 7d 上下文建模专项（15 篇摘要级条目，**不计入下方原 91 篇初筛统计分母**）：`projects/llm_short_term_pv/literature/reading_notes/skim-nwp-strategy.md`
- 补充专题粗读笔记：2025–2026 时序基础模型（TSFM）与协变量适配前沿追踪（11 篇摘要级条目，含葛彦硕团队 2026-12 VOLT 与 2026-10 分布式 PV 6h–7d 预训练撞车预警，**不计入原 91 篇初筛统计分母**）：`projects/llm_short_term_pv/literature/reading_notes/skim-tsfm-2026.md`
- 全部 92 条结构化目录（题录、关键词、摘要、层级标签、摘要来源与完整度标志、下载状态、URL）：`projects/llm_short_term_pv/literature/catalog/enriched_catalog.json`

## 2. 层级与摘要覆盖统计（非主文献合计 91 篇）

- 北大核心 2023 中文（`tier_pass=True`）：**47** 篇
- 严格口径 SCI 二区及以上英文期刊（`tier_pass=True`，SCIE 且中科院 1/2 区/JCR Q1-Q2 一致）：**35** 篇
- CCF-A 顶会方法参考（`tier_pass=ccf_a`，非 SCI 期刊）：**6** 篇
- 边缘口径（`tier_pass=borderline`，JCR Q1/Q2 但中科院 3 区）：**2** 篇 -> ['D04', 'D09']
- 明确不达标（`tier_pass=False`）：**1** 篇 -> [53]
- 非主文献中有完整/近完整摘要的篇数：60 / 91（其余均标注为检索摘要节选或 Highlights 整理，并在条目内给出节选正文）。

## 3. 已下载 PDF 清单（全部保留在本地、Git 忽略、未作为粗读输入）

- 主文献（精读已用）：`projects\llm_short_term_pv\基于气象协变量注意力和大语言模型的日前光伏出力预测.pdf`
- `literature/papers/` 中新下载的 PDF 共 **26** 个（含粗读文献与 2 篇补检 PDF），全部经 `%PDF-` 文件头与 `%%EOF` 尾标记校验，且未覆盖任何既有文件：

| 文件名 | 大小 (MB) | 对应文献标识 |
|---|---:|---|
| `extra01_qiao_qwen_wind.pdf` | 1.40 | D10（补检） |
| `extra02_zheng_modality_alignment_arxiv.pdf` | 4.38 | M01（补检） |
| `id01_zh.pdf` | 5.07 | #1 |
| `id03_zh.pdf` | 0.85 | #3 |
| `id05_zh.pdf` | 0.86 | #5 |
| `id06_zh.pdf` | 1.56 | #6 |
| `id14_zh.pdf` | 1.04 | #14 |
| `id17_zh.pdf` | 3.77 | #17 |
| `id19_zh.pdf` | 3.16 | #19 |
| `id20_zh.pdf` | 1.95 | #20 |
| `id26_zh.pdf` | 3.26 | #26 |
| `id31_zh.pdf` | 1.04 | #31 |
| `id36_zh.pdf` | 0.88 | #36 |
| `id37_zh.pdf` | 2.12 | #37 |
| `id38_zh.pdf` | 1.47 | #38 |
| `id39_zh.pdf` | 0.48 | #39 |
| `id40_zh.pdf` | 1.14 | #40 |
| `id41_verdone.pdf` | 3.02 | #41 |
| `id53_daenens.pdf` | 1.81 | #53 |
| `id56_he.pdf` | 4.87 | #56 |
| `id61_yan.pdf` | 13.04 | #61 |
| `id73_zh.pdf` | 2.28 | #73 |
| `id76_jin.pdf` | 3.25 | #76 |
| `id77_xue.pdf` | 3.35 | #77 |
| `id78_tan.pdf` | 7.06 | #78 |
| `id79_williams.pdf` | 2.01 | #79 |

## 4. 反爬 / 限流 / 网络阻断记录（已按规则立即停止，绝不反复尝试）

- `api.openalex.org`：批量查询中途返回 **HTTP 429 Too Many Requests**，脚本未重试，立即停止使用 OpenAlex 查询。
- `api.semanticscholar.org`：批量 POST 返回 **HTTP 429 Too Many Requests**，立即停止使用 Semantic Scholar API。
- `www.sciencedirect.com`：唯一一次 PDF 直链测试（#60）返回 **HTTP 403**，立即拉黑整站；后续所有 ScienceDirect PDF（含 #72、#60 之外的 OA 直链及金色 OA）一律未再请求，全部留给用户浏览器下载。
- `coaa.istic.ac.cn`、`www.electricpower.com.cn`：首次/早期请求返回 401/403/验证页，立即列入黑名单不再访问（相关摘要由 `web_search` 服务端检索获得）。
- `aeps-info.com`（含 `www`）：随后请求返回 **HTTP 412 Precondition Failed**（WAF 拦截），立即永久停止该主机访问。
- `hve.epri.sgcc.com.cn`、`xddl.ncepujournal.com`：元数据补全请求返回 403/验证类响应，立即熔断不再访问。
- `ntps.epri.sgcc.com.cn`（电网技术、中国电机工程学报旧平台入口）：首次请求连接超时，立即熔断不再访问，不堆积慢连接。
- `pure.bit.edu.cn`：单发 GET 触发 SSL 连接错误，未重试，#46 摘要采用其搜索快照节选。
- `https://ojs.aaai.org/index.php/AAAI/article/download/41207/45168`：返回 HTML 而非 PDF，未重试，保留文章页面链接。
- CrossRef 中文 DOI：本批中文 DOI（ISTIC 注册）在 CrossRef 返回 404，属正常未收录，不作为故障重试。

## 5. 需用户手动下载的 PDF 完整网址清单（共 65 篇，均已保留本地元数据）

> 点击下列网址用浏览器打开（建议通过学校/机构 VPN 访问知网、IEEE 或 Elsevier 页面；金色 OA 页面在浏览器内可直接免费下载 PDF）。若脚本曾因反爬拦截某官网，清单优先给出 DOI 跳转链接或官方落地页链接，并附已发现的候选 PDF 直链供浏览器尝试。

- **#2**（电网技术，北大核心2023（电网技术））：邬永, 王冰, 陈玉全, 等. 融合精细化气象因素与物理约束的深度学习模型在短期风电功率预测中的应用[J]. 电网技术, 2024, 48(4): 1455-1468. DOI: 10.13335/j.1000-3673…  
  - 下载/落地网址：[https://doi.org/10.13335/j.1000-3673.pst.2023.1785](https://doi.org/10.13335/j.1000-3673.pst.2023.1785)；[http://ntps.epri.sgcc.com.cn/dwjs/CN/10.13335/j.1000-3673.pst.2023.1785](http://ntps.epri.sgcc.com.cn/dwjs/CN/10.13335/j.1000-3673.pst.2023.1785)
- **#4**（中国电机工程学报，北大核心2023（中国电机工程学报））：李丹, 唐建, 缪书唯, 等. 考虑时序特征缺失值动态插补的超短期风电功率预测[J]. 中国电机工程学报, 2025, 45(17): 6790-6803. DOI: 10.13334/j.0258-8013.pcsee…  
  - 下载/落地网址：[https://doi.org/10.13334/j.0258-8013.pcsee.240203](https://doi.org/10.13334/j.0258-8013.pcsee.240203)；[https://epjournal.csee.org.cn/rc-pub/front/front-article/download/124877905/lowqualitypdf/考虑时序特征缺失值动态插补的超短期风电功率预测.pdf](https://epjournal.csee.org.cn/rc-pub/front/front-article/download/124877905/lowqualitypdf/考虑时序特征缺失值动态插补的超短期风电功率预测.pdf)
- **#7**（电网技术，北大核心2023（电网技术））：李丹, 方泽仁, 缪书唯, 等. 考虑训练样本分布不均衡的超短期风电功率概率预测[J]. 电网技术, 2024, 48(3): 1133-1147. DOI: 10.13335/j.1000-3673.pst.2023.…  
  - 下载/落地网址：[https://doi.org/10.13335/j.1000-3673.pst.2023.1303](https://doi.org/10.13335/j.1000-3673.pst.2023.1303)；[https://opaj.napstic.cn/periodicalArticle/0120240401218003](https://opaj.napstic.cn/periodicalArticle/0120240401218003)
- **#8**（电网技术，北大核心2023（电网技术））：万思洋, 杨苹, 崔嘉雁, 等. 针对非平稳信号和高频噪声的自适应噪声完整集成经验模态分解-双向长短期记忆风功率预测模型[J]. 电网技术, 2025, 49(3): 1176-1184. DOI: 10.13335/j…  
  - 下载/落地网址：[https://doi.org/10.13335/j.1000-3673.pst.2024.1261](https://doi.org/10.13335/j.1000-3673.pst.2024.1261)；[https://opaj.napstic.cn/periodicalArticle/0120250401057375](https://opaj.napstic.cn/periodicalArticle/0120250401057375)
- **#9**（电网技术，北大核心2023（电网技术））：卢雪平, 董存, 王铮, 等. 低温寒潮天气下的风电短期功率预测技术研究[J]. 电网技术, 2024, 48(12): 4833-4843. DOI: 10.13335/j.1000-3673.pst.2024.086…  
  - 下载/落地网址：[https://doi.org/10.13335/j.1000-3673.pst.2024.0863](https://doi.org/10.13335/j.1000-3673.pst.2024.0863)；[https://opaj.napstic.cn/periodicalArticle/0120241203368130](https://opaj.napstic.cn/periodicalArticle/0120241203368130)
- **#10**（电力系统自动化，北大核心2023（电力系统自动化））：袁畅, 王森, 孙永辉, 等. 基于混合特征双重衍生和误差修正的风电功率超短期预测[J]. 电力系统自动化, 2024, 48(5): 68-76. DOI: 10.7500/AEPS20230703003.…  
  - 下载/落地网址：[https://doi.org/10.7500/AEPS20230703003](https://doi.org/10.7500/AEPS20230703003)；[https://opaj.napstic.cn/periodicalArticle/0120240401189561](https://opaj.napstic.cn/periodicalArticle/0120240401189561)
- **#11**（电力系统自动化，北大核心2023（电力系统自动化））：李宇佳, 陈富豪, 阎洁, 等. 基于迁移学习和自编码器的极端天气自适应短期风电功率预测[J]. 电力系统自动化, 2025, 49(16): 85-95.…  
  - 下载/落地网址：[http://aeps-info.com/aeps/article/abstract/20240429012](http://aeps-info.com/aeps/article/abstract/20240429012)
- **#12**（电力自动化设备，北大核心2023（电力自动化设备））：杨茂, 韩超, 张薇. 基于深度图聚类和特征重构的风电集群功率短期预测方法[J]. 电力自动化设备, 2025, 45(4): 53-59. DOI: 10.16081/j.epae.202412025.…  
  - 下载/落地网址：[https://doi.org/10.16081/j.epae.202412025](https://doi.org/10.16081/j.epae.202412025)；[https://epjournal.csee.org.cn/thesisDetails#10.16081/j.epae.202412025&lang=zh](https://epjournal.csee.org.cn/thesisDetails#10.16081/j.epae.202412025&lang=zh)
- **#13**（电力自动化设备，北大核心2023（电力自动化设备））：张越, 臧海祥, 程礼临, 等. 基于自适应时序表征和多级注意力的超短期风电功率预测[J]. 电力自动化设备, 2024, 44(2): 117-125. DOI: 10.16081/j.epae.202306018.…  
  - 下载/落地网址：[https://doi.org/10.16081/j.epae.202306018](https://doi.org/10.16081/j.epae.202306018)；[https://epjournal.csee.org.cn/thesisDetails#10.16081/j.epae.202306018&lang=zh](https://epjournal.csee.org.cn/thesisDetails#10.16081/j.epae.202306018&lang=zh)
- **#15**（电力系统保护与控制，北大核心2023（电力系统保护与控制））：苏向敬, 朱敏轩, 宇海波, 等. 基于频谱注意力和无交叉联合分位数回归的海上风电功率超短期概率预测[J]. 电力系统保护与控制, 2024, 52(21): 103-116. DOI: 10.19783/j.cnki.…  
  - 下载/落地网址：[https://doi.org/10.19783/j.cnki.pspc.240173](https://doi.org/10.19783/j.cnki.pspc.240173)；[https://opaj.napstic.cn/periodicalArticle/0120241103735104](https://opaj.napstic.cn/periodicalArticle/0120241103735104)
- **#16**（电力系统保护与控制，北大核心2023（电力系统保护与控制））：胡宇晗, 朱利鹏, 李佳勇, 等. 融合深度误差反馈学习和注意力机制的短期风电功率预测[J]. 电力系统保护与控制, 2024, 52(4): 100-108. DOI: 10.19783/j.cnki.pspc.230…  
  - 下载/落地网址：[https://doi.org/10.19783/j.cnki.pspc.230914](https://doi.org/10.19783/j.cnki.pspc.230914)；[https://www.dlbh.net/dlbh/ch/reader/create_pdf.aspx?file_no=20240410&flag=1&year_id=2024&quarter_id=4](https://www.dlbh.net/dlbh/ch/reader/create_pdf.aspx?file_no=20240410&flag=1&year_id=2024&quarter_id=4)
- **#18**（电工技术学报，北大核心2023（电工技术学报））：张振龙, 聂达文, 张新生, 等. 融合特征筛选与信号分解协同优化的xLSTM-Informer风电功率预测[J]. 电工技术学报, 2026, 41(17): 5903-5916. DOI: 10.19595/j.cn…  
  - 下载/落地网址：[https://doi.org/10.19595/j.cnki.1000-6753.tces.251380](https://doi.org/10.19595/j.cnki.1000-6753.tces.251380)；[https://dgjsxb.ces-transaction.com/fileup/HTML/2026-17-5903.htm](https://dgjsxb.ces-transaction.com/fileup/HTML/2026-17-5903.htm)
- **#22**（电力系统自动化，北大核心2023（电力系统自动化））：陈殿昊, 臧海祥, 蒋雨楠, 等. 基于多层次云图特征与宽度学习的超短期光伏功率预测[J]. 电力系统自动化, 2024, 48(22): 131-139.…  
  - 下载/落地网址：[https://opaj.napstic.cn/periodicalArticle/0120241201683187](https://opaj.napstic.cn/periodicalArticle/0120241201683187)
- **#23**（上海交通大学学报，北大核心2023（上海交通大学学报））：王于波, 郝玲, 徐飞, 等. 分布式光伏集群发电功率波动模式识别与超短期概率预测[J]. 上海交通大学学报, 2024, 58(9): 1334-1343. DOI: 10.16183/j.cnki.jsjtu.202…  
  - 下载/落地网址：[https://doi.org/10.16183/j.cnki.jsjtu.2023.048](https://doi.org/10.16183/j.cnki.jsjtu.2023.048)；[https://xuebao.sjtu.edu.cn/cn/article/doi/10.16183/j.cnki.jsjtu.2023.048](https://xuebao.sjtu.edu.cn/cn/article/doi/10.16183/j.cnki.jsjtu.2023.048)
- **#24**（高电压技术，北大核心2023（高电压技术））：赵洪山, 孙承妍, 温开云, 等. 无气象信息条件下基于AGCRN的分布式光伏出力超短期预测方法[J]. 高电压技术, 2024, 50(1): 65-73. DOI: 10.13336/j.1003-6520.hve.…  
  - 下载/落地网址：[https://doi.org/10.13336/j.1003-6520.hve.20230605](https://doi.org/10.13336/j.1003-6520.hve.20230605)；[https://opaj.napstic.cn/periodicalArticle/0120240301421929](https://opaj.napstic.cn/periodicalArticle/0120240301421929)
- **#25**（高电压技术，北大核心2023（高电压技术））：谢宇辰, 孙玉玺, 耿光超, 等. 基于两阶段级联模型的光伏功率群体预测方法[J]. 高电压技术, 2025, 51(7): 3510-3518. DOI: 10.13336/j.1003-6520.hve.202408…  
  - 下载/落地网址：[https://doi.org/10.13336/j.1003-6520.hve.20240830](https://doi.org/10.13336/j.1003-6520.hve.20240830)；[http://hve.epri.sgcc.com.cn/CN/10.13336/j.1003-6520.hve.20240830](http://hve.epri.sgcc.com.cn/CN/10.13336/j.1003-6520.hve.20240830)
- **#27**（电网技术，北大核心2023（电网技术））：赵如意, 王晓辉, 郑碧煌, 等. 基于特征优化和混合改进灰狼算法优化BiLSTM网络的短期光伏功率预测[J]. 电网技术, 2025, 49(1): 209-222. DOI: 10.13335/j.1000-3673…  
  - 下载/落地网址：[https://doi.org/10.13335/j.1000-3673.pst.2024.0281](https://doi.org/10.13335/j.1000-3673.pst.2024.0281)；[https://opaj.napstic.cn/periodicalArticle/0120250201024887](https://opaj.napstic.cn/periodicalArticle/0120250201024887)
- **#28**（电力建设，北大核心2023（电力建设））：王舒雨, 李豪, 马刚, 等. 基于TCN和DLinear的光伏发电功率多步预测模型[J]. 电力建设, 2025, 46(4): 173-184. DOI: 10.12204/j.issn.1000-7229.2025…  
  - 下载/落地网址：[https://doi.org/10.12204/j.issn.1000-7229.2025.04.015](https://doi.org/10.12204/j.issn.1000-7229.2025.04.015)；[https://opaj.napstic.cn/periodicalArticle/0120250402118381](https://opaj.napstic.cn/periodicalArticle/0120250402118381)
- **#29**（广东电力，北大核心2023（广东电力））：王旭光, 李云, 王聪, 等. 基于超图像的短期光伏功率预测[J]. 广东电力, 2025, 38(10): 14-29.…  
  - 下载/落地网址：[https://opaj.napstic.cn/periodicalArticle/0120251200122552](https://opaj.napstic.cn/periodicalArticle/0120251200122552)
- **#30**（系统仿真学报，北大核心2023（系统仿真学报））：梅华威, 杨鹏慧, 余洋. 计及数据漂移改进PatchTST的超短期光伏功率预测[J]. 系统仿真学报, 2026, 38(5): 1239-1254. DOI: 10.16182/j.issn1004731x.joss…  
  - 下载/落地网址：[https://doi.org/10.16182/j.issn1004731x.joss.25-0396](https://doi.org/10.16182/j.issn1004731x.joss.25-0396)
- **#32**（电测与仪表，北大核心2023（电测与仪表））：张海涛, 李文娟, 李雪峰, 等. 基于变分模态分解和时间注意力机制TCN网络的光伏发电功率预测[J]. 电测与仪表, 2024, 61(12): 156-163. DOI: 10.19753/j.issn1001-13…  
  - 下载/落地网址：[https://doi.org/10.19753/j.issn1001-1390.2024.12.019](https://doi.org/10.19753/j.issn1001-1390.2024.12.019)；[https://opaj.napstic.cn/periodicalArticle/0120241203340310](https://opaj.napstic.cn/periodicalArticle/0120241203340310)
- **#33**（中国电力，北大核心2023（中国电力））：陈璨, 苏紫诺, 马原, 等. 基于分层关联性建模的分布式光伏功率超短期概率预测[J]. 中国电力, 2024, 57(12): 50-59. DOI: 10.11930/j.issn.1004-9649.2024050…  
  - 下载/落地网址：[https://doi.org/10.11930/j.issn.1004-9649.202405022](https://doi.org/10.11930/j.issn.1004-9649.202405022)；[https://opaj.napstic.cn/periodicalArticle/0120250100461640](https://opaj.napstic.cn/periodicalArticle/0120250100461640)
- **#34**（中国电力，北大核心2023（中国电力））：战文华, 车建峰, 王勃, 等. 基于网格化数值天气预报的区域光伏发电多输出功率预测方法[J]. 中国电力, 2024, 57(3): 144-151. DOI: 10.11930/j.issn.1004-9649.20…  
  - 下载/落地网址：[https://doi.org/10.11930/j.issn.1004-9649.202305029](https://doi.org/10.11930/j.issn.1004-9649.202305029)；[https://opaj.napstic.cn/periodicalArticle/0120240401534929](https://opaj.napstic.cn/periodicalArticle/0120240401534929)
- **#35**（现代电力，北大核心2023（现代电力））：杨秀, 闫钟宇, 孙改平, 等. 基于多类型天气识别的光伏功率日前预测[J]. 现代电力, 2026, 43(2): 253-264. DOI: 10.19725/j.cnki.1007-2322.2024.0007.…  
  - 下载/落地网址：[https://doi.org/10.19725/j.cnki.1007-2322.2024.0007](https://doi.org/10.19725/j.cnki.1007-2322.2024.0007)；[http://xddl.ncepujournal.com/cn/article/doi/10.19725/j.cnki.1007-2322.2024.0007](http://xddl.ncepujournal.com/cn/article/doi/10.19725/j.cnki.1007-2322.2024.0007)
- **#42**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Gao J, Cheng Y, Zhang D, et al. Physics-constrained wind power forecasting aligned with probability distributi…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2025.125295](https://doi.org/10.1016/j.apenergy.2025.125295)
- **#43**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Li T, Ai L, Yang Q, et al. Short-term wind power prediction based on multiscale numerical simulation coupled w…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2025.122951](https://doi.org/10.1016/j.renene.2025.122951)
- **#44**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Fan Y, Song T, Feng C, et al. Wind power forecasting using foundation large time series models enhanced by tim…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2025.126535](https://doi.org/10.1016/j.apenergy.2025.126535)
- **#45**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Meng Q, Gao Y, He Y, et al. PowerMistral: A data-efficient wind power forecasting framework leveraging pre-tra…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2026.127625](https://doi.org/10.1016/j.apenergy.2026.127625)
- **#46**（Energy，SCIE 中科院1区 / JCR Q1）：Jin H, Yang G, Dong S, et al. Wind power forecasting for newly built wind farms based on deep learning with du…  
  - 下载/落地网址：[https://doi.org/10.1016/j.energy.2025.138275](https://doi.org/10.1016/j.energy.2025.138275)
- **#47**（IEEE Transactions on Power Systems，SCIE 中科院1区 / JCR Q1）：Li M, Yang M, Yu Y, et al. Short-term wind power forecast based on continuous conditional random field[J]. IEE…  
  - 下载/落地网址：[https://doi.org/10.1109/TPWRS.2023.3270662](https://doi.org/10.1109/TPWRS.2023.3270662)
- **#48**（IEEE Transactions on Power Systems，SCIE 中科院1区 / JCR Q1）：Pan C, Wen S, Zhu M, et al. Hedge backpropagation based online LSTM architecture for ultra-short-term wind pow…  
  - 下载/落地网址：[https://doi.org/10.1109/TPWRS.2023.3304898](https://doi.org/10.1109/TPWRS.2023.3304898)
- **#49**（IEEE Transactions on Sustainable Energy，SCIE 中科院1区Top / JCR Q1）：Zhao Y, Pan S, Chen Y, et al. Intraday wind power forecasting by ensemble of overlapping historical numerical …  
  - 下载/落地网址：[https://doi.org/10.1109/TSTE.2024.3521384](https://doi.org/10.1109/TSTE.2024.3521384)
- **#50**（IEEE Transactions on Sustainable Energy，SCIE 中科院1区Top / JCR Q1）：Liu G, Zhang Y, Zhang P, et al. Spatiotemporal graph contrastive learning for wind power forecasting[J]. IEEE …  
  - 下载/落地网址：[https://doi.org/10.1109/TSTE.2025.3540541](https://doi.org/10.1109/TSTE.2025.3540541)
- **#51**（Energy，SCIE 中科院1区 / JCR Q1）：Tang Y, Zhang S, Zhang Z. A privacy-preserving framework integrating federated learning and transfer learning …  
  - 下载/落地网址：[https://doi.org/10.1016/j.energy.2023.129639](https://doi.org/10.1016/j.energy.2023.129639)
- **#52**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Chen Y, Xiao J W, Wang Y W, et al. Non-crossing quantile probabilistic forecasting of cluster wind power consi…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2024.124356](https://doi.org/10.1016/j.apenergy.2024.124356)
- **#54**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Yang Y, Liu Y, Zhang Y, et al. DEST-GNN: A double-explored spatio-temporal graph neural network for multi-site…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2024.124744](https://doi.org/10.1016/j.apenergy.2024.124744)
- **#55**（IEEE Transactions on Sustainable Energy，SCIE 中科院1区Top / JCR Q1）：Zhang H, Yang J, Fan S, et al. An ultra-short-term distributed photovoltaic power forecasting method based on …  
  - 下载/落地网址：[https://doi.org/10.1109/TSTE.2025.3564975](https://doi.org/10.1109/TSTE.2025.3564975)
- **#57**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Tian Z, Chen Y, Wang G. Enhancing PV power forecasting accuracy through nonlinear weather correction based on …  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2025.125525](https://doi.org/10.1016/j.apenergy.2025.125525)
- **#58**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Chen J, Peng T, Qian S, et al. An error-corrected deep Autoformer model via Bayesian optimization algorithm an…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2024.124738](https://doi.org/10.1016/j.apenergy.2024.124738)
- **#59**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Yang M, Jiang Y, Zhang W, et al. Short-term interval prediction strategy of photovoltaic power based on meteor…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2024.121834](https://doi.org/10.1016/j.renene.2024.121834)
- **#60**（Solar Energy，SCIE JCR Q1（部分年份Q2）/ 中科院2区）：Xu S, Zhang R, Ma H, et al. On vision transformer for ultra-short-term forecasting of photovoltaic generation …  
  - 下载/落地网址：[https://doi.org/10.1016/j.solener.2023.112203](https://doi.org/10.1016/j.solener.2023.112203)；[https://www.sciencedirect.com/science/article/pii/S0038092X2300837X/pdf](https://www.sciencedirect.com/science/article/pii/S0038092X2300837X/pdf)
- **#62**（IEEE Transactions on Power Systems，SCIE 中科院1区 / JCR Q1）：Lin F, Zhang Y, Zhao H, et al. Short-term probabilistic forecasting for regional PV power based on convolution…  
  - 下载/落地网址：[https://doi.org/10.1109/TPWRS.2024.3503288](https://doi.org/10.1109/TPWRS.2024.3503288)
- **#63**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Bashyal A, Bangre C P, Boroukhian T, et al. Unsupervised domain adaptation framework for photovoltaic power fo…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2025.126606](https://doi.org/10.1016/j.apenergy.2025.126606)
- **#64**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Li H, Wu W, Chen W, et al. RTI-Net: Physics-informed deep learning for photovoltaic power forecasting[J]. Rene…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2025.124152](https://doi.org/10.1016/j.renene.2025.124152)
- **#65**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Lyu J, Zhu G, He C. Data-driven short-term photovoltaic power forecasting under extreme weather conditions usi…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2025.124756](https://doi.org/10.1016/j.renene.2025.124756)
- **#66**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Hasnat M A, Asadi S, Alemazkoor N. A graph attention network framework for generalized-horizon multi-plant sol…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2025.122520](https://doi.org/10.1016/j.renene.2025.122520)
- **#67**（Applied Energy，SCIE 中科院1区Top / JCR Q1）：Zhu N, Wang Y, Yuan K, et al. GGNet: A novel graph structure for power forecasting in renewable power plants c…  
  - 下载/落地网址：[https://doi.org/10.1016/j.apenergy.2024.123194](https://doi.org/10.1016/j.apenergy.2024.123194)
- **#68**（电力系统自动化，北大核心2023（电力系统自动化））：陈昕钰, 余光正, 陈汝斯, 王思源, 沈凌旭. 考虑沙戈荒地区复杂气象因素的超短期光伏功率预测[J]. 电力系统自动化, 2026, 50(2): 83-94.（2026, 50(2): 83-94）…  
  - 下载/落地网址：[http://www.aeps-info.com/aeps/article/abstract/20250114007](http://www.aeps-info.com/aeps/article/abstract/20250114007)
- **#69**（现代电力，北大核心2023（现代电力））：张扬帆, 付雪姣, 王枭枭, 等. 数据–物理混合驱动的降雪全过程光伏功率预测方法[J/OL]. 现代电力. DOI: 10.19725/j.cnki.1007-2322.2025.0137.…  
  - 下载/落地网址：[https://doi.org/10.19725/j.cnki.1007-2322.2025.0137](https://doi.org/10.19725/j.cnki.1007-2322.2025.0137)；[http://xddl.ncepujournal.com/cn/article/doi/10.19725/j.cnki.1007-2322.2025.0137](http://xddl.ncepujournal.com/cn/article/doi/10.19725/j.cnki.1007-2322.2025.0137)
- **#70**（上海交通大学学报，北大核心2023（上海交通大学学报））：苍施龙, 李艳婷. 基于物理信息风向感知图网络的风电功率概率预测[J/OL]. 上海交通大学学报. DOI: 10.16183/j.cnki.jsjtu.2025.399.…  
  - 下载/落地网址：[https://doi.org/10.16183/j.cnki.jsjtu.2025.399](https://doi.org/10.16183/j.cnki.jsjtu.2025.399)；[https://xuebao.sjtu.edu.cn/cn/article/doi/10.16183/j.cnki.jsjtu.2025.399](https://xuebao.sjtu.edu.cn/cn/article/doi/10.16183/j.cnki.jsjtu.2025.399)
- **#71**（电网技术，北大核心2023（电网技术））：赵媛, 赵永宁, 陈延旭, 等. 考虑误差路径分析和参数差异化更新的超短期风电功率预测方法[J/OL]. 电网技术. DOI: 10.13335/j.1000-3673.pst.2025.0662.…  
  - 下载/落地网址：[https://doi.org/10.13335/j.1000-3673.pst.2025.0662](https://doi.org/10.13335/j.1000-3673.pst.2025.0662)；[http://ntps.epri.sgcc.com.cn/dwjs/CN/10.13335/j.1000-3673.pst.2025.0662](http://ntps.epri.sgcc.com.cn/dwjs/CN/10.13335/j.1000-3673.pst.2025.0662)
- **#72**（Engineering，SCIE 中科院1区 / JCR Q1（IF 12.2））：Yan J, Li Y, Wang H, Han S, Shang W, Liu Y. Wind Power Forecasting Based on Large Time Series Model[J/OL]. Eng…  
  - 下载/落地网址：[https://doi.org/10.1016/j.eng.2025.11.007](https://doi.org/10.1016/j.eng.2025.11.007)；[https://www.sciencedirect.com/science/article/pii/S2095809925007246/pdf](https://www.sciencedirect.com/science/article/pii/S2095809925007246/pdf)
- **#74**（中国电力，北大核心2023（中国电力））：刘青, 冀星沛, 尤培培, 等. 基于“四个效应”机理分析与时序大模型的盛夏最大负荷预测[J]. 中国电力, 2026, 59(8): 30-38. DOI: 10.11930/j.issn.1004-9649.2026…  
  - 下载/落地网址：[https://doi.org/10.11930/j.issn.1004-9649.202607100](https://doi.org/10.11930/j.issn.1004-9649.202607100)；[https://www.electricpower.com.cn/cn/article/doi/10.11930/j.issn.1004-9649.202607100](https://www.electricpower.com.cn/cn/article/doi/10.11930/j.issn.1004-9649.202607100)
- **#75**（中国电力，北大核心2023（中国电力））：王艺衡, 杨强. 大模型驱动的电力系统时序预测方法[J]. 中国电力, 2026, 59(9): 176-194. DOI: 10.11930/j.issn.1004-9649.202608101.…  
  - 下载/落地网址：[https://doi.org/10.11930/j.issn.1004-9649.202608101](https://doi.org/10.11930/j.issn.1004-9649.202608101)；[https://coaa.istic.ac.cn/openjournal/periodicalArticle/0120261000668880](https://coaa.istic.ac.cn/openjournal/periodicalArticle/0120261000668880)
- **D01（补检）**（Expert Systems with Applications，SCIE 中科院1区Top / JCR Q1）：Duan Z, Bian C, Yang S, et al. Prompting large language model for multi-location multi-step zero-shot wind pow…  
  - 下载/落地网址：[https://doi.org/10.1016/j.eswa.2025.127436](https://doi.org/10.1016/j.eswa.2025.127436)
- **D02（补检）**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Duan Z, Yang S, et al. Zero-shot forecasting of volatile wind power against data missing with large language m…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2025.124808](https://doi.org/10.1016/j.renene.2025.124808)
- **D03（补检）**（Renewable Energy，SCIE 中科院1区 / JCR Q1）：Meng/Chen et al. (作者以 DOI 页为准). PEFT-based large language model for wind power forecasting and risk-tunable en…  
  - 下载/落地网址：[https://doi.org/10.1016/j.renene.2026.125297](https://doi.org/10.1016/j.renene.2026.125297)
- **D04（补检）**（Electric Power Systems Research，SCIE 中科院3区 / JCR Q2（按中科院口径不达二区，仅作防撞车参考））：Authors to verify. Photovoltaic power forecasting based on large language models: A prompt-learning and two-st…  
  - 下载/落地网址：[https://doi.org/10.1016/j.epsr.2025.112461](https://doi.org/10.1016/j.epsr.2025.112461)
- **D05（补检）**（Expert Systems with Applications，SCIE 中科院1区Top / JCR Q1）：Authors to verify. TSFFA-LLM: Frequency-time fusion for LLM-empowered time series forecasting[J]. Expert Syste…  
  - 下载/落地网址：[https://doi.org/10.1016/j.eswa.2026.134915](https://doi.org/10.1016/j.eswa.2026.134915)
- **D06（补检）**（Energy Conversion and Management，SCIE 中科院1区Top / JCR Q1）：Authors to verify. CMLLM: A novel cross-modal large language model for wind power forecasting[J]. Energy Conve…  
  - 下载/落地网址：[https://doi.org/10.1016/j.enconman.2025.119673](https://doi.org/10.1016/j.enconman.2025.119673)
- **D07（补检）**（Energy Conversion and Management，SCIE 中科院1区Top / JCR Q1）：Authors to verify. BERT4ST: Fine-tuning pre-trained large language model for wind power forecasting[J]. Energy…  
  - 下载/落地网址：[https://doi.org/10.1016/j.enconman.2024.118331](https://doi.org/10.1016/j.enconman.2024.118331)
- **D08（补检）**（IEEE Transactions on Sustainable Energy，SCIE 中科院1区Top / JCR Q1）：Yu M, Han J, Wu H, et al. Short-Term Wind Power Prediction Based on Wind2vec-BERT Model[J]. IEEE Transactions …  
  - 下载/落地网址：[https://ieeexplore.ieee.org/document/10745561](https://ieeexplore.ieee.org/document/10745561)
- **D09（补检）**（Chinese Journal of Mechanical Engineering，SCIE JCR Q1 但中科院3区（边缘口径，非核心论据））：Authors to verify. Modality alignment-driven large language model for wind farm power forecasting[J]. Chinese …  
  - 下载/落地网址：[https://doi.org/10.1016/j.cjme.2026.100218](https://doi.org/10.1016/j.cjme.2026.100218)
- **D11（补检）**（Advanced Engineering Informatics，SCIE 中科院1区Top / JCR Q1）：Authors to verify. Action prompt integration in large language models for time series forecasting of nuclear p…  
  - 下载/落地网址：[https://doi.org/10.1016/j.aei.2026.105033](https://doi.org/10.1016/j.aei.2026.105033)
- **M02（补检）**（AAAI (CCF-A会议，非SCI)，CCF-A 顶会（AAAI 2026，非SCI期刊分区））：Authors to verify. Satellite-Text-Prompted Large Language Model for Photovoltaic Power Forecasting[C]//AAAI-26…  
  - 下载/落地网址：[https://ojs.aaai.org/index.php/AAAI/article/view/41207](https://ojs.aaai.org/index.php/AAAI/article/view/41207)

## 6. 2026-12-30 源码与全文补充核查索引及待手动下载 PDF

- 本次将原粗读库中已在旁工作区存有 PDF 的 Tan（`id78_tan.pdf`）、Time-LLM（`id76_jin.pdf`）、Zheng 模态对齐（`extra02_zheng_modality_alignment_arxiv.pdf`）以及 PromptCast（`id77_xue.pdf`）、Context is Key（`id79_williams.pdf`）、马敏涵《中国电力》（`id73_zh.pdf`）、乔骥《工程科学与技术》（`extra01_qiao_qwen_wind.pdf`）升级为**全文 PDF 笔记**，PDF 全部原地引用、未复制。
- 新发现的光伏开源论文 **SolarTime-LLM**（Liu R. 等，IJEPES 2026，DOI `10.1016/j.ijepes.2026.111642`，官方 Apache-2.0 代码 `https://github.com/18271631957/SolarTime-LLM`）已完成官方源码精读笔记：`reading_notes/liu-2026-solar-time-llm-code.md`；出版社 PDF 未读。
- 其余新补充笔记、`literature_assets_20261230.json` 单份资产登记表、`github_refs_20261230.json` 代码参考表的位置与分类见 [README.md](README.md) 的“2026-12-30 新增分类笔记与跨方向共享资产规则”一节。

**待用户用浏览器手动下载的开放 PDF（放入唯一共享 PDF 目录，不要同时放进 PVOD 目录造成两份）**：

> 本机直连外网 PDF SSL 超时，平台 `web_fetch` 不支持二进制 PDF；本次已把 ar5iv HTML 前 100 KB（及 Rahimi 官方摘要页）落盘为本地忽略的源缓存并在笔记中如实标注已读范围。后续浏览器下载 PDF 后，建议统一放到 `projects/llm_short_term_pv/literature/papers/`，按 `<作者首字母> et al - <年份> - <标题下划线>.pdf` 命名，再只为尚不存在的文本生成一份 `.txt`，不要给两个方向各存一套。

| 文献 | 对应本地笔记 | 建议保存文件名 | 浏览器下载 PDF 地址 |
|---|---|---|---|
| BERT-whitening (Su et al. 2021) | `reading_notes/su-2021-bert-whitening.md` | `Su J et al - 2021 - Whitening_Sentence_Representations_for_Better_Semantics_and_Faster_Retrieval.pdf` | https://arxiv.org/pdf/2103.15316 |
| Rogue Dimensions (Timkey & van Schijndel 2021) | `reading_notes/timkey-2021-rogue-dimensions.md` | `Timkey W et al - 2021 - All_Bark_and_No_Bite_Rogue_Dimensions_in_Transformer_Language_Models_Obscure_Representational_Quality.pdf` | https://arxiv.org/pdf/2109.04404 |
| Contextual Word Representations (Ethayarajh 2019) | `reading_notes/ethayarajh-2019-anisotropy.md` | `Ethayarajh K - 2019 - How_Contextual_are_Contextualized_Word_Representations.pdf` | https://aclanthology.org/D19-1006.pdf |
| SimCSE (Gao et al. 2021) | `reading_notes/gao-2021-simcse-anisotropy.md` | `Gao T et al - 2021 - SimCSE_Simple_Contrastive_Learning_of_Sentence_Embeddings.pdf` | https://aclanthology.org/2021.emnlp-main.552.pdf |
| FiLM (Perez et al. 2018) | `reading_notes/perez-2018-film-conditioning.md` | `Perez E et al - 2018 - FiLM_Visual_Reasoning_with_a_General_Conditioning_Layer.pdf` | https://arxiv.org/pdf/1709.07871 |
| Random Features (Rahimi & Recht 2007) | `reading_notes/rahimi-2007-random-features.md` | `Rahimi A et al - 2007 - Random_Features_for_Large-Scale_Kernel_Machines.pdf` | https://proceedings.neurips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf |
| Context is Key arXiv 文本版备查（本地已有 `id79_williams.pdf`，勿重复下载） | `reading_notes/williams-2025-context-is-key.md` | 无需重复下载 | https://arxiv.org/pdf/2410.18959 |
| SolarTime-LLM 出版社正式 PDF（需浏览器机构权限或手动） | `reading_notes/liu-2026-solar-time-llm-code.md` | `Liu R et al - 2026 - Ultra-short-term_photovoltaic_power_prediction_based_on_reprogrammed_large_language_models.pdf` | https://doi.org/10.1016/j.ijepes.2026.111642 |
