# happy-rec：搜广推从零基础到工业前沿全栈详尽讲义与笔面试题库

<p align="center">
  <img src="./assets/overview-architecture.svg" alt="happy-rec 全书五阶段三十章知识图谱" width="96%"/>
</p>

本仓库是一套面向**零搜广推背景学习者与算法实习求职者**编写的系统化、高可视化中文深度讲义。全书共 **5 大阶段、30 个完整章节**，以 Datawhale `fun-rec`（深度推荐算法实践）的知识脉络为参考骨架，大幅扩充了**底层数学直觉、工业工程细节、手算数值算例、搜索与计算广告核心机制**，并完整覆盖 **2024–2026 年大模型时代的生成式搜广推前沿范式**（语义 ID、`HSTU`、`MTGR`、`RankMixer`、`OneRec`、`OneSearch`、`EGA` 等）。

---

## 本套讲义的核心特色

1. **零基础友好，直抵底层本质**：拒绝干瘪的概念罗列与跳跃式大纲。每一个核心模型与机制均按照「前代方法的真实痛点 $\to$ 破局直觉 $\to$ 严谨公式与逐符号物理含义 $\to$ 代入具体小数字手算一遍的直观算例 $\to$ 线上落地的工程取舍与缺陷边界」层层展开。
2. **双重高清可视化图解**：全书专门绘制了 **61 张高清 SVG 彩色矢量图**（均配有浅色圆角底板，在 GitHub 浅色与暗色主题下均清晰可读）与数十张原生 `Mermaid` 架构/时序流程图，把抽象的二部图权重衰减、向量空间几何分布、正交实验流量路由、注意力机制与残差量化树变成一眼看懂的直觉图景。
3. **沉浸式折叠笔面试题库**：全书累计超过 **56 万纯中文字符**，各章末尾及第五阶段专项卷共配套 **262 张可点击展开的 `<details>` 折叠解析卡片**（涵盖概念排雷、一步不跳公式手算、Python/PyTorch 白板手撕代码与三层递进压力面试），建议先独立思考或动笔演算，再展开核对。

---

## 全书学习路线图

```mermaid
flowchart LR
    S1["第一阶段：认知底座<br/>第 01 ~ 03 章<br/>全局漏斗 · 日志样本 · 评估与AB"]
    S2["第二阶段：经典推荐主干<br/>第 04 ~ 13 章<br/>召回 → 粗排 → 精排 → 重排 → 生态<br/>含经典论文精读"]
    S3["第三阶段：搜索与计算广告<br/>第 14 ~ 18 章<br/>Query与相关性 · 定价校准与竞价博弈<br/>含搜广论文精读"]
    S4["第四阶段：生成式搜广推前沿<br/>第 19 ~ 25 章<br/>语义ID · Scaling Law · 端到端OneRec<br/>含前沿论文精读"]
    S5["第五阶段：体系融通与面试验收<br/>第 26 ~ 30 章<br/>知识树串讲 · 系统设计 · 模拟笔面试<br/>陷阱辨析与项目指南"]

    S1 --> S2 --> S3 --> S4 --> S5
```

---

## 全书 30 章详细导航目录

### 第一阶段：认知破冰与评估底座（立全局 · 第 01 ~ 03 章）

本阶段帮你建立工业级搜广推系统的全局视野，搞懂每一次刷新的 100 毫秒内后台发生了什么、训练模型的样本与特征从何而来、以及如何用科学的离线指标和线上 A/B 实验衡量任何算法改动的真实价值。

| 章节 | 标题与跳转链接 | 核心内容与图解亮点 |
| :---: | :--- | :--- |
| **第 01 章** | [搜广推的本质与百毫秒四级漏斗全景](./stage1-foundation/01-panorama-and-funnel.md) | 人货场三要素、判别式与生成式双范式算力对比、四代演进、召回/粗排/精排/重排百毫秒漏斗、搜广推本质对比、宏观生态三角 |
| **第 02 章** | [工业级数据日志、特征工程与训练样本构造](./stage1-foundation/02-logs-features-samples.md) | 四条日志流与 $t_0$ 特征快照防穿越、归因窗口、贝叶斯平滑手算、One-Hot 与 Embedding 查表、连续特征分桶、负采样概率回校推导 |
| **第 03 章** | [离线评估指标全解与线上正交分层 A/B 实验体系](./stage1-foundation/03-metrics-and-ab-testing.md) | `Recall@K`、`NDCG@K` 三层拆解、`AUC` 秩和公式、全局 `AUC` 悖论与 `GAUC`、`LogLoss/PCOC/ECE`、正交分层实验、`CUPED/SRM`、离在线不一致排查 |

---

### 第二阶段：经典工业推荐全链路主干（搭主干 · 第 04 ~ 13 章）

沿着一次真实线上请求流经的四级漏斗顺序，从最早期的统计共现一路推演到千亿特征深度交叉、万级长序列注意力、多目标多场景建模、列表重排打散与长期生态去偏，并在阶段末精读四篇工业界奠基论文。

| 章节 | 标题与跳转链接 | 核心内容与图解亮点 |
| :---: | :--- | :--- |
| **第 04 章** | [召回第一站 —— 协同过滤、Swing 二部图反作弊与矩阵分解](./stage2-classic-pipeline/04-retrieval-cf-swing-mf.md) | `UserCF` vs `ItemCF` 工程选型、热门惩罚 `IUF`、阿里 `Swing` 二部图小圈子降权与 `Surprise` 互补推荐、`BiasSVD` 与 `BPR` 成对损失推导 |
| **第 05 章** | [召回第二站 —— 序列与图视角下的向量表征（Item2Vec、Airbnb 与阿里 EGES）](./stage2-classic-pipeline/05-retrieval-sequence-graph-embedding.md) | `Skip-Gram` 与负采样直觉、`Item2Vec`、Airbnb 全局成单正样本与同城难负样本改造、阿里 `EGES` 融合边信息注意力破解新品冷启动 |
| **第 06 章** | [召回第三站 —— 双塔模型、采样纠偏、向量检索 ANN 与多兴趣召回](./stage2-classic-pipeline/06-retrieval-two-tower-ann-multi-interest.md) | `DSSM` 与 `YouTubeDNN` 内积解耦、批内负采样与 `LogQ` 纠偏推导、`IVF-PQ` 与 `HNSW` 近似近邻检索、多兴趣胶囊/注意力 `MIND` 与 `SDM` |
| **第 07 章** | [承上启下的算力咽喉 —— 粗排架构演进（双塔到 COLD）与知识蒸馏](./stage2-classic-pipeline/07-preranking-architecture-distillation.md) | 粗排存在的算力必然性、双塔缓存与三塔浅层交互、阿里 `COLD` 特征剪枝与算力弹性控制、精排向粗排的 Pointwise/Pairwise/Listwise 蒸馏对齐 |
| **第 08 章** | [精排第一维 —— 特征交叉的五代演进（LR、Wide&Deep、DeepFM、DCNv2 与 AutoInt）](./stage2-classic-pipeline/08-ranking-feature-crossing.md) | `LR` 记忆基线、`Wide & Deep`、`FM` 二阶隐向量化简 $O(kn)$ 完整推导、`DeepFM`、`DCN v1/v2` 低秩显式高阶交叉、`xDeepFM` 与 `AutoInt` |
| **第 09 章** | [精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./stage2-classic-pipeline/09-ranking-behavior-sequence.md) | 池化瓶颈与 `DIN` 目标注意力局部激活、`DIEN` 兴趣演化与 `AUGRU`、`DSIN` 会话切分、阿里 `SIM` 两阶段检索与快手 `TWIN` 检索一致性突破 |
| **第 10 章** | [精排第三维 —— 多目标与多场景联合建模（MMoE、PLE、ESMM、STAR 与 PEPNet）](./stage2-classic-pipeline/10-ranking-multi-task-multi-scenario.md) | 负迁移与跷跷板效应、`MMoE` 与腾讯 `PLE` 解耦、阿里 `ESMM` 全空间消除 `CVR` 样本选择偏差、线上多目标融分公式、阿里 `STAR` 与快手 `PEPNet` |
| **第 11 章** | [漏斗最后一站 —— 重排多样性打散（MMR / DPP）与上下文列表建模（PRM）](./stage2-classic-pipeline/11-reranking-diversity-context.md) | 单点高分 $\neq$ 整页最优、滑动窗口规则、`MMR` 边际相关度递减、`DPP` 行列式平行多面体体积几何直觉、阿里 `PRM` 列表自注意力与评估器-生成器 |
| **第 12 章** | [长期生态闭环 —— 冷启动破冰、Bandit 探索利用与推荐去偏（PAL / IPS / MACR）](./stage2-classic-pipeline/12-ecosystem-coldstart-bandit-debias.md) | 新用户/新物品流量破冰机制、多臂老虎机 `Epsilon-Greedy` / `UCB` / 汤普森采样、位置偏置 `PAL` 双塔解耦、流行度偏置 `IPS` 与反事实 `MACR` |
| **第 13 章** | [论文专题研读（一）—— 判别式工业推荐四大奠基之作深度拆解](./stage2-classic-pipeline/13-paper-seminar-1-classic-recsys.md) | 逐篇精读 Google `YouTubeDNN`、阿里妈妈 `DIN`、Google `MMoE` 与阿里 `ESMM` 的问题建模、实验设计与工业工程启示 |

---

### 第三阶段：横向拓展 —— 搜索系统与计算广告核心机制（拓版图 · 第 14 ~ 18 章）

在推荐底座之上复用七成表征与排序功底，直击搜索系统的**字面与语义相关性硬约束**，以及计算广告系统的**商业定价、概率校准与博弈拍卖机制**。

| 章节 | 标题与跳转链接 | 核心内容与图解亮点 |
| :---: | :--- | :--- |
| **第 14 章** | [搜索系统（上）—— Query 理解、倒排索引、BM25 推导与语义双塔检索](./stage3-search-and-ads/14-search-query-understanding-retrieval.md) | `Query` 分词/纠错/改写扩展与类目意图识别、倒排拉链跳表求交、从 `TF-IDF` 到 `BM25` 词频饱和与长度归一化推导、语义检索 `EBR` 双路融合 |
| **第 15 章** | [搜索系统（下）—— 相关性分档硬约束、个性化排序与搜推联动机制](./stage3-search-and-ads/15-search-relevance-ranking-synergy.md) | 为什么高点击率不能越过相关性红线、四档相关性模型（双塔蒸馏自交叉编码器）、分层/约束个性化精排、工业界「搜推一体」双向意图增强 |
| **第 16 章** | [计算广告（上）—— 计费演进（CPM 到 oCPM）、概率校准与转化延迟反馈建模](./stage3-search-and-ads/16-ads-pricing-calibration-delayed-feedback.md) | `CPM/CPC/CPA/oCPM` 风险转移逻辑、`eCPM` 排序公式、保序回归与 `Platt Scaling` 分维度校准、广告转化延迟反馈（生存分析与重要度加权） |
| **第 17 章** | [计算广告（下）—— 竞价拍卖博弈（GSP 与 VCG）、预算平滑控制与自然内容混排](./stage3-search-and-ads/17-ads-auction-pacing-blending.md) | 一价拍卖锯齿震荡、广义二价 `GSP` 扣费公式与非真实出价局限、`VCG` 社会福利外部性定价推导（`IC` 与 `IR`）、`PID` 预算平滑控制、动态广告混排 |
| **第 18 章** | [论文专题研读（二）与搜广推全维度横向对比](./stage3-search-and-ads/18-paper-seminar-2-search-ads-comparison.md) | 精读 Facebook `EBR` 搜索语义召回与 Criteo `Delayed Feedback` 延迟反馈开山作；汇总《搜索 vs 计算广告 vs 推荐系统全维度对比总表》 |

---

### 第四阶段：纵向跃迁 —— 大模型时代的生成式搜广推前沿（看未来 · 第 19 ~ 25 章）

全面对标 2024–2026 年工业界正在发生的范式革命：看懂传统级联漏斗为何撞上算力利用率天花板，以及各大厂如何用语义 Token 化、生成式自回归架构与强化学习偏好对齐重构整个搜广推管线。

| 章节 | 标题与跳转链接 | 核心内容与图解亮点 |
| :---: | :--- | :--- |
| **第 19 章** | [范式变革起点 —— 传统漏斗算力瓶颈与物品层次化语义 ID（VQ-VAE 与 RQ-VAE）](./stage4-generative-frontier/19-generative-paradigm-semantic-id.md) | 传统 `DLRM` 内存墙与低 `MFU` 根源、原子随机 ID 的语义孤岛、`VQ-VAE` 直通梯度估计、`RQ-VAE` 残差量化构建层次化语义 ID 与防码本坍缩 |
| **第 20 章** | [突破推荐算力天花板 —— Meta HSTU、GenRank/MTGR 与硬件感知统一架构](./stage4-generative-frontier/20-scaling-law-hstu-unified-arch.md) | Meta `HSTU` 序列化统一输入与点积聚合注意力（去 Softmax 保强度 + `KV Cache` 提速）、小红书 `GenRank` 与美团 `MTGR`、字节 `RankMixer` 与 `OneTrans` |
| **第 21 章** | [端到端生成式搜广推 —— 快手 OneRec、生成式搜索与生成式广告（EGA）](./stage4-generative-frontier/21-end-to-end-onerec-onesearch-ega.md) | 快手 `OneRec`（V1 到 V2 `Lazy Decoder-Only`、前缀树合法解码、`DPO` 多奖励偏好对齐）、生成式搜索 `OneSug/OneSearch`、满足 `IC/IR` 的生成式广告 `EGA` |
| **第 22 章** | [前沿双翼 —— 协同语义对齐、显式推理推荐（OneRec-Think）与扩散推荐](./stage4-generative-frontier/22-reasoning-and-diffusion-recsys.md) | 协同信号与语言语义空间对齐（`LC-Rec / PLUM`）、「先推理意图再生成推荐」的 `OneRec-Think / RecZero`、扩散加噪去噪在序列增强与可控生成上的应用 |
| **第 23 章** | [论文专题研读（三 · 上）—— 生成式召回开山作 TIGER 与 HSTU 精读](./stage4-generative-frontier/23-paper-seminar-3a-tiger-and-hstu.md) | 深度拆解 Google `TIGER` (NeurIPS 2023) 的 `RQ-VAE` 语义编码生成范式，以及 Meta `HSTU` (ICML 2024) 首次跑通推荐万亿参数幂律扩展的关键设计 |
| **第 24 章** | [论文专题研读（三 · 下）—— 快手 OneRec V1 & V2 技术报告精读](./stage4-generative-frontier/24-paper-seminar-3b-onerec-deep-dive.md) | 深入工业界首个在亿级日活主场景承接核心流量的端到端生成式推荐系统，剖析算力降本 90%、停留时长显著提升背后的架构与强化学习细节 |
| **第 25 章** | [工业在线推理架构、流式特征与新旧范式混合演进](./stage4-generative-frontier/25-engineering-architecture-hybrid-paradigm.md) | 离线/近线/在线三层工程拓扑、参数服务器与特征存储、超时熔断降级机制；客观辨析「经典判别式漏斗与生成式架构何时替代、何时长期互补共存」 |

---

### 第五阶段：体系融通、系统设计与算法实习总验收（稳收官 · 第 26 ~ 30 章）

把前 25 章学到的散落知识点拧成一棵逻辑严密的决策树，攻克算法实习面试里最拉分、最难准备的开放式场景设计题、指标异动排障题与深水区反直觉追问。

| 章节 | 标题与跳转链接 | 核心内容与图解亮点 |
| :---: | :--- | :--- |
| **第 26 章** | [搜广推全知识体系总串讲与易混概念深度辨析手册](./stage5-interview-capstone/26-full-knowledge-tree-synthesis.md) | 一张大图串起「数据 $\to$ 召回 $\to$ 粗精重排 $\to$ 搜广博弈 $\to$ 生成式重构」全部脉络；系统辨析 20 组面试高频易混概念对 |
| **第 27 章** | [开放式推荐/搜索/广告系统设计与线上指标暴跌排障实战](./stage5-interview-capstone/27-system-design-and-troubleshooting.md) | 开放系统设计五步通用答题框架；手把手拆解短视频冷启动系统、电商大促搜索系统、广告混排系统与四大线上指标异动排障真题 |
| **第 28 章** | [全真综合模拟笔试卷与 60 分钟深度连环追问模拟面试](./stage5-interview-capstone/28-mock-written-exam-and-interview.md) | 含标准计时模拟笔试卷（选择 + 推导计算 + 编程手撕 Attention/AUC）与一轮三层递进式压力追问模拟面试实录及评分标准 |
| **第 29 章** | [算法面试深水区 —— 三十道底层原理陷阱与反直觉追问](./stage5-interview-capstone/29-high-frequency-pitfalls-deep-qna.md) | 专治似懂非懂：精选 30 道面试官最爱追问的底层死角（如双塔温度系数为什么不能乱调、`ESMM` 除零与预估偏高陷阱、`GSP` 为何不是占优策略等） |
| **第 30 章** | [搜广推实习项目复现改造、简历写法与面试叙事指南](./stage5-interview-capstone/30-internship-project-resume-guide.md) | 零大厂实习经历的在校生如何基于开源公开数据集做出有区分度的进阶实验（消融、纠偏、蒸馏、语义 ID）、简历 `STAR` 量化写法与反问策略 |

---

## 高效阅读与刷题建议

- **按序精读 + 动笔手算**：前两阶段（第 01 ~ 13 章）是整个搜广推大厦的地基，建议顺次精读。遇到章内的**小数字手算算例**（如贝叶斯平滑、负采样回校、`GAUC` 悖论、`Swing` 得分、`FM` 化简），拿草稿纸跟着算一遍，理解深度会远超只用眼睛扫过。
- **善用折叠题库自测**：每章末尾的 `<details>` 解析框默认收起。读完一章后，先合上正文试着用自己的话口述回答每道题，再点开折叠框对照推导步骤与面试得分点。
- **结合参考代码库实践**：建议配合 Datawhale 开源的 [`fun-rec`](https://github.com/datawhalechina/fun-rec) 代码实践一起食用——用本讲义打通直观原理、数学推导与工业视角，用代码跑通张量维度与训练闭环。
