# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-29
# @author yinlb
"""Configuration tables and regex rules for paper evidence digesting."""

from __future__ import annotations

import re

PAGE_SPLIT = re.compile(r'===== PAGE (\d+) =====')
NUM_HEAD = re.compile(r'^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([^\n]{2,88})$')
REF_HEAD = re.compile(
    r'^\s*(References|REFERENCES|Bibliography|参考文献)\s*[:：]?\s*$'
)
APP_HEAD = re.compile(r'^\s*(Appendix\s*[A-Z0-9]?|Appendices)\b.*$')
ROMAN_HEAD = re.compile(r'^([IVX]{1,5})\.\s+(.{2,65})$')
ALPHA_HEAD = re.compile(r'^([A-H])\.[ \t]+([A-Z][^\n]{1,52})$')

ROMAN_MAP = {
    'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5,
    'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10,
}

NOISE_LINE = re.compile(
    r'^\s*(?:VOLUME\s+\d+.*|\d+\s+VOLUME.*|\d{4,5}\s*|'
    r'\u00a9\s*20\d{2}.*|All rights reserved\.?|'
    r'Authorized licensed use limited to:.*|'
    r'Article\s+https?://\S+|'
    r'https?://doi\.org/10\.\d{4,9}/[^\s]+)\s*$',
    re.I,
)

PLAIN_HEADS = (
    'abstract', 'summary', 'introduction', 'background', 'methods',
    'methodology', 'materials and methods', 'data', 'data and methods',
    'data description', 'experimental setup', 'experiments',
    'experimental setup and results', 'results', 'results and discussion',
    'discussion', 'conclusion', 'conclusions', 'conclusions and future work',
    'data availability', 'code availability', 'code and data availability',
    'implementation details', 'training details', 'training configuration',
    'data pre-processing', 'data preprocessing', 'hyperparameters',
    'limitations', 'supplementary information', 'acknowledgements',
    'acknowledgments', 'appendix',
)

ZH_PLAIN_HEADS = frozenset({
    '摘要', '关键词', '关键字', '引言', '绪论', '结论', '结语', '总结与展望',
})

ZH_NOISE_LINE = re.compile(
    r'^\s*(?:第\s*\d+\s*[卷期]|中国电力|ELECTRIC\s+POWER|'
    r'Vol\.\s*\d+,\s*No\.\s*\d+|20\d{2}\s*年\s*\d{1,2}\s*月|'
    r'[A-Z][a-z]{2}\.\s*20\d{2}|.{2,8}等\s*[:：]\s*.{6,50})\s*$'
)

MONTHS = (
    'january', 'february', 'march', 'april', 'may', 'june', 'july',
    'august', 'september', 'october', 'november', 'december',
)

VERB_WORDS = re.compile(
    r'\b(?:is|are|was|were|be|been|can|could|will|would|have|has|'
    r'we|our|it|this|that|these)\b', re.I,
)

LOWER_CONJ = re.compile(
    r'\b(?:of|for|in|on|with|and|to|using|by)\b'
)

LIGATURES = str.maketrans({
    '\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl',
    '\ufb03': 'ffi', '\ufb04': 'ffl',
})

# Each entry maps dimension name to (regex, weight) tuples.
DIMENSIONS: dict[str, dict[str, list[tuple[str, float]]]] = {
    'baseline': {
        'identity_scope': [
            (r'\b(?:nameplate|rated|installed)\s+(?:power\s+)?capacity\b', 3.0),
            (r'\bMWp?\b|\bkWp\b|\bGWp\b', 1.5),
            (r'\b(?:latitude|longitude)\b', 2.0),
            (r'\b(?:15[- ]min(?:ute)?s?|hourly|30[- ]min)\b', 2.0),
            (r'\b(?:20\d\d)\s*(?:to|-|\u2013)\s*(?:20\d\d)\b', 2.0),
            (r'\b(?:missing data|data cleaning|quality control)\b', 2.0),
        ],
        'nwp_source': [
            (r'\b(?:NAM|RDPS|ECMWF|WRF|GFS|HIRLAM|HRRR|GEM)\b', 3.0),
            (r'\b(?:00Z|12Z|00\s*UTC|12\s*UTC)\b', 2.5),
            (r'\b(?:lead time|forecast horizon|time horizon)\b', 2.5),
            (r'\b(?:spatial (?:averag|resolution)|grid (?:point|resolution)|'
             r'nodes within|km radius)\b', 3.0),
            (r'\b(?:downscal|interpolat)\w*\b', 1.5),
        ],
        'weather_vars': [
            (r'\b(?:GHI|DNI|DHI|POA)\b', 2.0),
            (r'\b(?:global|direct|diffuse)\s+(?:horizontal\s+|normal\s+)?'
             r'irradiance\b', 2.5),
            (r'\b(?:total cloud cover|TCDC|cloud cover)\b', 3.0),
            (r'\b(?:zenith angle|solar elevation|clearness index)\b', 3.0),
            (r'\b(?:separation model|transposition|decompose)\b', 2.5),
        ],
        'method_formula': [
            (r'\b(?:least.squares?|ordinary least|OLS)\b', 3.5),
            (r'\b(?:objective function|cost function|minimize)\b', 3.0),
            (r'\b(?:weight vector|weights? w|model parameters|intercept)\b',
             3.0),
            (r'\b(?:equation|Eq\.?|Equations)\s*\(\d+\)', 2.0),
            (r'\b(?:formally|we define|defined as|given by)\b', 2.0),
            (r'\b(?:similarity|distance metric|analogs?|ensemble mean|'
             r'weighted average)\b', 2.5),
        ],
        'parameters': [
            (r'\b(?:parameter|parameters)\s+(?:value|values|setting)\b', 2.5),
            (r'\b(?:threshold|window size|bandwidth|tau)\b', 2.0),
            (r'\b(?:fixed at|set to|chosen as|selected as)\b', 2.5),
            (r'\bTable\s+\d+\b', 1.5),
            (r'\b\d+(?:\.\d+)?\s*(?:W/m|h\b|km\b|%|\u00b0|deg)', 1.0),
        ],
        'train_split': [
            (r'\b(?:training set|test(?:ing)? set|validation set)\b', 3.0),
            (r'\b(?:odd months|even months|calendar months)\b', 3.0),
            (r'\b(?:chronological|sequential|rolling|walk.forward)\b', 2.5),
            (r'\b(?:split|partition|divide)\w*\b', 1.5),
            (r'\b(?:20\d\d|months?|years?)\b.*\b(?:train|test)\w*\b', 2.0),
        ],
        'postprocess_clip': [
            (r'\b(?:clipp|clamp|truncat|bounded)\w*\b', 3.0),
            (r'\b(?:negative (?:values?|predictions?|power)|set to zero)\b',
             3.0),
            (r'\b(?:post-processing|postprocessing|MOS)\b', 2.5),
            (r'\b(?:bias (?:removal|correction)|upper\s+bound|lower\s+bound)\b',
             2.5),
            (r'\b(?:smooth\w*|ensemble (?:mean|median))\b', 1.5),
        ],
        'metrics_skill': [
            (r'\b(?:nRMSE|NRMSE|normalized RMSE|normalised RMSE)\b', 3.0),
            (r'\b(?:skill (?:score|index)|forecast skill)\b', 3.5),
            (r'\b(?:RMSE|MAE|MBE)\b', 1.5),
            (r'\b(?:normalized by|relative to|divided by)\b.*'
             r'\b(?:capacity|mean|rated)\b', 3.0),
            (r'\b(?:confidence interval|bootstrap|percentile)\b', 2.0),
            (r'\bdaytime\b.*\b(?:excluded|removed)\w*\b', 2.0),
        ],
        'main_results': [
            (r'\bTable\s+[1-9]\d*\b', 2.0),
            (r'\b(?:outperform\w*|best (?:performance|model))\b', 2.0),
            (r'\b(?:forecast skill|nRMSE|RMSE)\b.*\b\d{1,2}\.\d+\b', 3.0),
            (r'\b(?:reduces?|reduction|improvement)\b.*'
             r'\d{1,2}(?:\.\d+)?\s*%', 2.5),
        ],
        'availability': [
            (r'\b(?:code|data) availability\b', 4.0),
            (r'\b(?:github\.com|zenodo|figshare|repository)\b', 4.0),
            (r'\b(?:open.source|MIT license|GPL|Apache)\b', 2.0),
        ],
        'limitations': [
            (r'\b(?:limitation|limited by|drawback|caveat)\b', 3.0),
            (r'\b(?:future work|does not account for)\b', 2.5),
            (r'\b(?:uncertainty|inter-annual variability)\b', 1.5),
        ],
    },
    'deep': {
        'identity_scope': [
            (r'\bPVOD\b', 4.0),
            (r'\b(?:S-[1-9]|station\s*\d{2}|station\d{2})\b', 3.0),
            (r'\b(?:rated power|capacity|nameplate)\b', 2.5),
            (r'\b15[- ]min\b', 2.0),
            (r'\b201[4-9][-/]\d{1,2}', 2.0),
            (r'\b(?:DKASC|Ausgrid|DKA Solar)\b', 3.0),
        ],
        'preprocess': [
            (r'\bmin-max\w*\b', 3.0),
            (r'\b(?:normaliz|standardiz)\w*\b', 2.0),
            (r'\b(?:linear interpolation|interpolat\w*)\b', 2.5),
            (r'\b(?:nighttime|night)\b.*\b(?:zero|assigned)\b', 3.0),
            (r'\b(?:missing (?:values|data)|imputat\w*)\b', 2.5),
            (r'\b(?:inverse_transform|denormaliz)\w*\b', 2.5),
            (r'\bentire training set\b|\breference domain\b', 3.5),
        ],
        'lookback_hist': [
            (r'\blook-back\s+(?:window|length)\b', 3.5),
            (r'\b(?:previous|past|preceding)\s+\d+\s+(?:days?|hours?)\b', 3.5),
            (r'\bseq_len\b|\blabel_len\b', 4.0),
            (r'\bhistorical (?:data|measurements|window|observations)\b', 2.5),
        ],
        'future_nwp': [
            (r'\bforward-looking\b|\bNWP data\b', 2.5),
            (r'\b(?:issued (?:at|daily|by)|issuance|00:00 UTC)\b', 3.0),
            (r'\blead time\b|\b28.{0,6}54\b', 3.0),
            (r'\bmeteorological (?:forecast )?channels\b', 3.0),
            (r'\bNWP channels\b|\bweather features\b', 3.0),
            (r'\bECMWF\b|\bERA5\b|\bWRF\b|\bHimawari\b', 1.5),
            (r'\bforecast-like\b|\bproxy weather\b', 3.5),
        ],
        'arch_channels': [
            (r'\b(?:input channels|enc_in|dec_in|c_out)\b', 3.0),
            (r'\bchannels\b', 1.2),
            (r'\b(?:encoder|decoder|cross-attention)\b', 1.5),
            (r'\b(?:d_model|n_heads|e_layers|d_layers|d_ff)\b', 4.0),
            (r'\b(?:patch_len|stride|seg_len|kernel size)\b', 3.0),
            (r'\b(?:Bi-LSTM|LSTM|convolutional|CNN)\b', 1.5),
            (r'\b(?:loss function|multi-task loss|loss term)\b', 3.0),
            (r'\b(?:correction|domain generalization)\b', 1.5),
        ],
        'window_alignment': [
            (r'\b(?:sliding window|windowing)\b', 3.0),
            (r'\b(?:prediction window|target window|forecast window)\b', 3.0),
            (r'\b(?:alignment|aligns? with)\b', 2.5),
            (r'\b(?:stride|step size)\s+\d*\b', 2.0),
            (r'\[\s*t\s*\+\s*1|t\+tp|t \+ tp\b', 3.5),
            (r'\b(?:overlap\w*|non-overlapping)\b', 2.5),
        ],
        'train_split': [
            (r'\b(?:train(?:ing)?|validation|test(?:ing)?)\s+set\b', 2.0),
            (r'\b(?:80%|70%|60%|10%|7:1:2|80/10/10)\b', 3.0),
            (r'\bchronological\w*\b', 3.5),
            (r'\b(?:split into|divided into|samples are split)\b', 3.0),
            (r'\b20\d\d[-/]\d{2}[-/]\d{2}\b', 3.0),
        ],
        'optim_hyper': [
            (r'\bAdam\b', 3.0),
            (r'\b(?:learning rate|batch size)\b', 3.5),
            (r'\b(?:epochs?|early stopping|patience)\b', 3.0),
            (r'\b(?:dropout|weight decay)\b', 2.0),
            (r'\b(?:random seed|random initialization)\w*\b', 2.5),
            (r'\b(?:A100|H100|V100|RTX|GPU|CUDA)\b', 3.0),
            (r'\b(?:training time|per epoch)\b', 3.0),
        ],
        'postprocess_eval': [
            (r'\bpost-processing\b|\bpostprocessing\b', 3.5),
            (r'\bclipp\w*\b|\bbounded\b', 2.5),
            (r'\binverse\b|\bdenormaliz\w*\b', 2.0),
            (r'\bnRMSE\b|\bRMSE\b|\bMAE\b|\bACC\b', 2.0),
            (r'\b(?:averaged over|runs|seeds)\b', 1.5),
        ],
        'main_results': [
            (r'\boutperform\w*\b|\bbest performance\b', 2.0),
            (r'\bTable\s+\d+\b|\bFig\.\s*\d+\b', 1.0),
            (r'\b(?:RMSE|MAE|ACC)\b.*\b0?\.\d{3,4}\b', 2.5),
            (r'\b(?:improvement of|reduced by|reduction of)\b.*'
             r'\d+(?:\.\d+)?\s*%', 2.5),
        ],
        'code_repo': [
            (r'\bcode availability\b|\bdata availability\b', 4.0),
            (r'\b(?:github\.com|huggingface\.co|zenodo)\b', 4.0),
            (r'\b(?:parameters\b.*\b\d{4,}|model size)\b', 2.5),
            (r'\bApache\b|\bMIT\b|\blicense\b', 2.0),
        ],
        'limitations': [
            (r'\b(?:limitation\w*|limited by|drawbacks?)\b', 3.0),
            (r'\bcomputational (?:cost|complexity|expense)\b', 2.5),
            (r'\b(?:future work|future research)\b', 2.0),
        ],
    },
    'spec': {
        'baseline_def': [
            (r'\bbaseline\b|\bbenchmark\b', 3.0),
            (r'\bpersistence\b', 3.0),
            (r'\b(?:clear.sky persistence|climatology)\b', 3.0),
            (r'\bnaive forecast\b|\breference forecast\b', 3.0),
            (r'\brecommended baseline\b', 3.0),
        ],
        'skill_formula': [
            (r'\b(?:skill score|forecast skill)\b', 3.0),
            (r'\bRMSE_p\b|\bpersistence skill\b', 2.5),
            (r'\b(?:equation|Eq\.?)\s*\(\d+\)', 1.5),
            (r'\b(?:defined as|given by|formula|denominator)\b', 2.0),
        ],
        'metric_norm': [
            (r'\b(?:normaliz|normalis)\w*\b', 2.5),
            (r'\b(?:nameplate|installed|rated)\s+(?:capacity|power)\b', 3.0),
            (r'\bmean (?:measured|observed|true)\b', 2.5),
            (r'\b(?:nRMSE|NRMSE|nMAE|NMAE|RMSE|MAE)\b', 1.5),
            (r'\bdaytime\b|\bzenith angle\b|\bnighttime\b', 2.0),
            (r'\b(?:spatial|temporal)\s+(?:averag|aggregation)\w*\b', 2.0),
        ],
        'uncertainty_stat': [
            (r'\bconfidence interval\b|\bconfidence level\b', 3.0),
            (r'\bbootstrap\b|\bresampl\w*', 3.0),
            (r'\bstatistical significance\b', 3.0),
            (r'\bDiebold\b|\bWilcoxon\b|\bLjung', 3.5),
            (r'\buncertainty\b', 2.0),
        ],
        'cv_validity': [
            (r'\bcross-validation\b|\bcross validation\b', 3.5),
            (r'\b(?:autocorrelat\w*|serial correlation)\b', 3.0),
            (r'\bdata leakage\b|\bleakage\b', 3.0),
            (r'\btraining set.*test set\b', 2.5),
            (r'\bblock(?:ed)? cross-validation\b', 3.0),
        ],
        'recommendations': [
            (r'\bwe recommend\b|\brecommended\b|\bguideline\b', 3.5),
            (r'\btarget value\w*\b|\bshould be used\b', 3.0),
            (r'\bkey findings\b|\bin summary\b', 2.5),
            (r'\bmust not\b|\bshould not\b', 2.5),
        ],
        'main_numbers': [
            (r'\bTable\s+\d+\b', 2.0),
            (r'\b\d{1,2}(?:\.\d+)?\s*%', 2.0),
            (r'\btarget value\w*\b', 3.0),
        ],
    },
    'zh_llm': {
        'task_data': [
            (r'数据集|公开数据|实测数据|站点|风电场|光伏电站', 2.5),
            (r'装机容量|额定容量|装机', 3.0),
            (r'分辨率|采样间隔|\d+\s*min|分钟级|小时级|逐小时', 2.5),
            (r'训练集|验证集|测试集|训练样本|测试样本', 3.0),
            (r'时间顺序|随机划分|交叉验证|比例|切分', 2.0),
            (r'缺失|插补|归一化|标准化|标幺', 2.5),
            (r'20\d{2}\s*[-—年/]', 1.5),
        ],
        'input_covariates': [
            (r'气象协变量|协变量|气象因素|气象特征', 3.0),
            (r'辐照度|辐射|云量|温度|湿度|风速|气压', 2.0),
            (r'数值天气预报|NWP|天气预报', 3.0),
            (r'历史功率|历史出力|滞后|前一时刻', 2.5),
            (r'预测日|目标日|日前|超短期|短期', 2.0),
        ],
        'llm_arch': [
            (r'大语言模型|大模型|LLM|LLMs', 2.5),
            (r'Time-LLM|GPT|Llama|Mistral|BERT', 3.0),
            (r'重编程|reprogramming|提示词|提示|prompt', 3.0),
            (r'冻结|微调|LoRA|参数高效|骨干网络|预训练', 2.5),
            (r'分词|补丁|Patch|patch|嵌入|词向量', 2.0),
            (r'交叉注意力|自注意力|多头注意力|注意力机制', 2.5),
        ],
        'method_formula': [
            (r'式\s*[（(]?\d+[)）]?|公式', 2.5),
            (r'定义为|表示为|计算公式|映射为|投影', 2.5),
            (r'损失函数|目标函数|优化目标|误差函数', 3.0),
            (r'权重矩阵|可学习参数|查询|键|值向量', 2.0),
            (r'输入嵌入|输出层|全连接|线性层', 2.0),
        ],
        'train_hyper': [
            (r'超参数|参数设置|参数选取', 3.0),
            (r'学习率|批大小|batch|迭代次数|轮次|epoch', 3.0),
            (r'Adam|AdamW|优化器|早停', 2.5),
            (r'GPU|CPU|显存|显卡|PyTorch', 2.5),
            (r'窗口长度|滑动距离|步长|隐藏层|维度', 2.0),
        ],
        'baselines_metrics': [
            (r'基线|对比模型|基准模型', 3.0),
            (r'Transformer|LSTM|GRU|Informer|PatchTST|DLinear', 2.0),
            (r'RMSE|MAE|MAPE|nRMSE|均方根误差|平均绝对误差', 2.5),
            (r'评价指标|考核指标|准确率|合格率|决定系数', 2.5),
            (r'DM\s*检验|统计检验|置信区间|p\s*值', 3.0),
        ],
        'main_results': [
            (r'表\s*\d+|图\s*\d+', 1.5),
            (r'降低|下降|减少|减小', 2.0),
            (r'提高|提升|优于|改进', 2.0),
            (r'\d+\.\d+\s*%', 2.0),
            (r'显著|最优|最佳', 1.5),
        ],
        'ablation_robust': [
            (r'消融|消融实验|模块有效性', 3.5),
            (r'零样本|迁移|跨站点|跨季节', 2.5),
            (r'场景|极端|寒潮|高温|阴雨|晴天', 2.0),
            (r'敏感性|可解释|权重分布', 2.5),
            (r'鲁棒|抗噪|噪声', 2.0),
        ],
        'limitations_future': [
            (r'局限|不足|缺点|缺陷', 3.0),
            (r'未来|展望|后续研究|进一步研究', 2.5),
            (r'尚未|未能|有待|仍需|还需', 2.5),
            (r'仅考虑|只考虑|忽略了|未考虑', 2.5),
        ],
    },
}

PROFILE_DIMS = {name: tuple(spec) for name, spec in DIMENSIONS.items()}

# Explicit per-dimension passage counts (no .get defaults).
DIM_TOP_K = {
    'identity_scope': 3, 'nwp_source': 3, 'weather_vars': 3,
    'method_formula': 4, 'parameters': 4, 'train_split': 4,
    'postprocess_clip': 3, 'metrics_skill': 3, 'main_results': 4,
    'availability': 3, 'limitations': 3, 'preprocess': 3,
    'lookback_hist': 4, 'future_nwp': 4, 'arch_channels': 4,
    'window_alignment': 3, 'optim_hyper': 4, 'postprocess_eval': 3,
    'code_repo': 3, 'baseline_def': 3, 'skill_formula': 3,
    'metric_norm': 3, 'uncertainty_stat': 3, 'cv_validity': 4,
    'recommendations': 3, 'main_numbers': 3,
    'task_data': 4, 'input_covariates': 4, 'llm_arch': 5,
    'method_formula': 5, 'train_hyper': 4, 'baselines_metrics': 4,
    'ablation_robust': 4, 'limitations_future': 3,
}
