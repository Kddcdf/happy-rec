> ⬅️ 上一章：[第 20 章：突破推荐算力天花板 —— Meta HSTU、GenRank/MTGR 与硬件感知统一架构](./第20章-推荐ScalingLaw-HSTU与MTGR与统一架构.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 22 章：前沿双翼 —— 协同语义对齐、显式推理推荐（OneRec-Think）与扩散推荐](./第22章-协同语义对齐显式推理OneRec-Think与扩散推荐.md)

# 第 21 章：端到端生成式搜广推 —— 快手 OneRec、生成式搜索与生成式广告（EGA）

在前两章中，我们探讨了层次化语义 ID 如何将数亿离散物品压缩进可控词表，也分析了 Meta `HSTU` 等架构如何在单模块内突破推荐算力的扩展瓶颈。然而，审视工业界真实的在线服务拓扑，早期生成式改造大多仍依附于延续十余年的多阶段级联架构（MCA）：工程团队往往只是用生成式模型替换了召回或精排中的某一环，而「召回 → 粗排 → 精排 → 重排」四级漏斗依然横亘在线上链路之中。

只要多阶段漏斗依然存在，系统就难以摆脱三大结构性瓶颈：
1. **算力碎片化与跨服务通信黑洞**：一次在线请求需跨越数十个微服务节点，超过 50% 的服务器资源与延迟并未用于神经网络矩阵运算，而是消耗在候选集特征拉取、序列化反序列化与跨机房网络搬运上，导致推荐集群的 GPU 实际算力利用率（MFU）长期低于 20%，远逊于大语言模型。
2. **各阶段目标割裂与误差累积**：召回优化命中率，粗排拟合蒸馏分，精排预估单点 `CTR` 与时长，重排施加多样性规则；上游一旦误杀高潜候选，下游模型再精密也无法挽回。
3. **难以贯通强化学习后训练生态**：级联链路中间夹杂着不可微的截断与规则过滤，使大语言模型成熟的偏好对齐技术（如 `DPO`、`GRPO`）无法端到端穿透全链路。

由此引出了极具变革意义的工业命题：**能否彻底掀翻四级级联漏斗，仅用一个端到端生成式大模型，输入用户多尺度上下文，直接输出整页有序曝光结果？**

当端到端生成范式从自然推荐走向电商搜索、再走向计算广告时，系统面临的业务与理论约束呈阶梯式跃升：自然推荐（快手 `OneRec`）追求极致的训练推理效率、动态库存合法性以及突破历史曝光上限的强化学习对齐；电商搜索（快手 `OneSug` 与 `OneSearch`）在此基础上叠加了不可妥协的**强文本相关性底线**，必须根治相邻商品型号的生成幻觉；计算广告（`EGA` 与微信 `GPR`）则引入了独立的理性博弈方——广告主，必须在生成过程中同时决定标的分配、动态创意组合与竞价扣费，并严守**激励相容（`IC`）与个体理性（`IR`）** 的拍卖经济学铁律。

```mermaid
flowchart TB
    subgraph Old["传统多阶段级联架构 (MCA)：通信搬运超 50% + 目标割裂"]
        direction LR
        O1["亿级物料库"] -->|"多路召回<br/>优化命中率"| O2["千级候选<br/>跨服务搬运特征"]
        O2 -->|"粗排截断<br/>优化蒸馏对齐"| O3["百级候选<br/>拉取交叉特征"]
        O3 -->|"精排打分<br/>优化单点 CTR/时长"| O4["数十候选<br/>规则/DPP 重排"]
        O4 --> O5["整页曝光列表"]
    end

    subgraph New["端到端生成式搜广推全版图：单一底座直接输出整页列表"]
        direction LR
        N1["用户多尺度历史序列<br/>+ 实时查询 / 广告出价"] --> N2["统一端到端生成大模型<br/>OneRec / OneSearch / EGA / GPR"]
        N2 -->|"Trie 合法库存约束解码<br/>+ DPO/RL 与可微拍卖对齐"| N3["直接自回归输出整页<br/>视频 / 商品 / (广告POI+创意)"]
    end

    Old -.->|"掀翻漏斗 · 算力集中于目标生成 · 全局商业目标端到端对齐"| New
```

---

## 21.1 快手 OneRec（V1 到 V2 演进）：跑通亿级主场景的端到端生成式推荐

快手团队提出的 `OneRec` 是全球首个在亿级日活短视频主场景承载全量真实流量的端到端生成式推荐系统。从开创性的 `OneRec-V1` 到计算开销暴降一个数量级的 `OneRec-V2`，其演进路径系统解答了端到端生成式推荐在架构效率、库存合法性与商业后训练对齐上的三大核心难题。

### 21.1.1 会话级列表生成与协同多模态语义 ID

早期生成式召回（如 `TIGER`）每次仅孤立预测单个下一物品（Point-wise Generation），再靠集束搜索取出前 $K$ 条路径拼成一页。若直接用这种方式替代包含重排在内的全链路，集束搜索选出的高概率路径往往高度同质化——用户刚看完一条猫咪视频，生成的前 5 条结果可能全是雷同的猫咪视频，列表多样性与节奏把控荡然无存。

`OneRec` 将任务升级为**会话级列表生成（Session-wise List Generation）**：针对用户单次下拉刷新的整刷列表（设含 $K$ 个视频），将列表内各视频的语义 ID 按展示顺序首尾相连，令解码器在感知前序已生成视频的前提下自回归生成整页结果：

$$
P(\mathcal{S}_{\text{session}} \mid \mathcal{C}_u) = \prod_{m=1}^{K} \prod_{j=1}^{L_t} P\left(s_{m}^{j} \,\middle|\, s_{m}^{\lt j},\, \mathcal{S}_{1:m-1},\, \mathcal{C}_u\right)
$$

式中， $\mathcal{C} _ u$ 为用户 $u$ 的多尺度上下文， $s _ m^j \in \lbrace 1, \dots, N _ t \rbrace$ 为整刷列表中第 $m$ 个视频的第 $j$ 层语义 ID（取层数 $L _ t = 3$ ，单层词表 $N _ t = 8192$ ）， $\mathcal{S} _ {1:m-1}$ 为同一刷内排在第 $m$ 个视频之前的已生成序列。借助条件项 $\mathcal{S} _ {1:m-1}$ ，模型在生成第 2 个视频时已完整知晓第 1 个视频的题材风格，从而在单次自回归中同时完成了传统召回、精排与重排的多样性穿插。

在码本构建上，`OneRec` 兼顾多模态语义与协同信号：先用视觉语言模型提取视频标题、语音转文字（ASR）、画面文字（OCR）及抽帧特征，经 `Q-Former` 压缩为紧凑表征 $\tilde{\boldsymbol{M}} _ i$ ，并在同用户正向共现视频对 $(i, j) \in \mathcal{B}$ 上施加对比学习损失拉近协同距离：

$$
\mathcal{L}_{\text{I2I}} = -\frac{1}{|\mathcal{B}|} \sum_{(i,j) \in \mathcal{B}} \ln \frac{\exp\left(\text{sim}(\tilde{\boldsymbol{M}}_i, \tilde{\boldsymbol{M}}_j) / \tau\right)}{\sum_{(i',j') \in \mathcal{B}} \exp\left(\text{sim}(\tilde{\boldsymbol{M}}_i, \tilde{\boldsymbol{M}}_{j'}) / \tau\right)}
$$

其中 $\text{sim}(\cdot, \cdot)$ 为余弦相似度， $\tau$ 为温度系数。随后在残差空间逐层运行 3 层确定性的 **残差 K-means（RQ-Kmeans）** 聚类： $\mathcal{C}^{(l)} = \text{K-means}(\mathcal{R}^{(l)}, N _ t)$ ，取最近邻簇编号 $s _ i^l$ 并将残差 $\mathcal{R} _ i^{(l+1)} = \mathcal{R} _ i^{(l)} - \boldsymbol{c} _ {s _ i^l}^{(l)}$ 传入下一层，为十亿级视频赋予由粗到细的语义三元组 $(s _ i^1, s _ i^2, s _ i^3)$ 。

---

### 21.1.2 架构大瘦身：从 OneRec-V1 到 OneRec-V2（Lazy Decoder-Only）

`OneRec-V1` 采用 **Encoder-Decoder + 稀疏混合专家（MoE）** 架构。编码器设计了四条并行通路刻画多时间尺度兴趣：(1) **用户静态通路**（基础画像，1 个 Token）；(2) **短期行为通路**（最近 $L _ s=20$ 次细粒度交互）；(3) **正反馈行为通路**（ $L _ p=256$ 次高参与度交互）；(4) **超长期历史通路**（10 万级历史记录先经分层 K-means 动态聚类选出 2000 个代表物品，再由 `Q-Former` 通过 128 个可学习查询向量压缩为 128 个 Token）。四路拼接共 $1+20+256+128=405$ （扩展特征后常达 500～1000）个上下文 Token 送入双向 Transformer 编码器得到 $\boldsymbol{z} _ {\text{enc}}$ ，再由带稀疏 `MoE` 前馈层的解码器自回归输出目标语义 ID。

然而，当团队尝试将 `OneRec-V1` 向数十亿参数扩展时，暴露出严重的**算力分配失衡**。我们代入具体数字手算一笔账：设编码器与解码器层数相当（总参数 1B），上下文长度 $L _ {\text{enc}} = 500$ ，单目标解码输入 `[BOS, s^1, s^2]` 长度仅 $L _ {\text{dec}} = 3$ 。由于线性投影与 FFN 运算量正比于序列长度，编码器与解码器的矩阵乘法算力之比高达 $\frac{500}{3} \approx 166.7$ ，即**约 98% 的算力消耗在编码静态历史序列上，真正直接产出推荐 Token 并提供监督梯度的解码端仅占约 2% 算力**。即便换成标准大语言模型的 `Decoder-Only`（将 500 个历史 Token 与 3 个目标 Token 拼成 503 长序列），前 500 个前缀 Token 仍需在每层重复穿过庞大的 QKV 投影与 FFN，算力浪费丝毫未减。

为此，`OneRec-V2` 提出了 **Lazy Decoder-Only（惰性纯解码器）** 架构，核心直觉是**彻底砍掉重型编码器，将冗长用户上下文视为不进入自回归主干的静态条件，用极轻量模块一次性打包为共享键值对（KV），把近 100% 的深度网络算力集中到目标推荐 Token 上**。它包含两大核心组件：

1. **轻量上下文处理器（Context Processor）**：将所有异构用户历史拼成上下文序列后，不做自注意力与深层 FFN，仅做一次轻量线性映射至维度 $d _ {\text{context}} = S _ {kv} \cdot L _ {kv} \cdot G _ {kv} \cdot d _ {\text{head}}$ （ $d _ {\text{head}}$ 为头维度， $G _ {kv}$ 为分组查询注意力 `GQA` 的键值头组数， $L _ {kv}$ 为键值组层数， $S _ {kv} \in \lbrace 1, 2 \rbrace$ 控制键值合一或分离）。随后沿特征维切分为 $L _ {kv}$ 组并经 `RMSNorm` 归一化，直接生成静态键值对：

$$
\boldsymbol{k}_l = \text{RMSNorm}_{k,l}\left(\boldsymbol{C}_{l \cdot S_{kv}}\right), \quad \boldsymbol{v}_l = \begin{cases} \text{RMSNorm}_{v,l}\left(\boldsymbol{C}_{l \cdot S_{kv} + 1}\right), & S_{kv} = 2 \\ \boldsymbol{k}_l, & S_{kv} = 1 \end{cases}
$$

2. **惰性解码块（Lazy Decoder Block）**：进入 $N _ {\text{layer}}$ 层主干网络的序列**仅含目标语义 ID**（如 $\boldsymbol{h}^{(0)} = \text{Embed}([\text{BOS}, s^1, s^2]) \in \mathbb{R}^{3 \times d _ {\text{model}}}$ ）。第 $l$ 层依次执行：

$$
\begin{aligned}
\boldsymbol{h}_{\text{cross}}^{(l)} &= \boldsymbol{h}^{(l-1)} + \text{LazyCrossAttn}\left(\text{RMSNorm}(\boldsymbol{h}^{(l-1)}),\, \boldsymbol{k}_{l_{kv}},\, \boldsymbol{v}_{l_{kv}}\right) \\
\boldsymbol{h}_{\text{self}}^{(l)} &= \boldsymbol{h}_{\text{cross}}^{(l)} + \text{CausalSelfAttn}\left(\text{RMSNorm}(\boldsymbol{h}_{\text{cross}}^{(l)})\right) \\
\boldsymbol{h}^{(l)} &= \boldsymbol{h}_{\text{self}}^{(l)} + \text{FFN/MoE}^{(l)}\left(\text{RMSNorm}(\boldsymbol{h}_{\text{self}}^{(l)})\right)
\end{aligned}
$$

其惰性（Lazy）省算力机制体现在三点：(1) **免除解码层内的** $W _ K, W _ V$ **投影矩阵**，直接读取第 $l _ {kv} = \lfloor (l-1)L _ {kv}/N _ {\text{layer}} \rfloor$ 组预计算静态 KV；(2) **多层共享同一组 KV**（实验表明即便取极致配置 $L _ {kv}=1, S _ {kv}=1$ 全层共享同一组键值合一向量，收敛损失也几乎无损），结合 `GQA` 显著降低显存带宽；(3) **重型 FFN / MoE 仅对短短几个目标 Token 运算**。

实测同为 1B 参数规模时，`OneRec-V2` 单样本计算量从 V1 的 **296.36 GFLOPs 暴降至 18.89 GFLOPs（锐减 94%）**，训练资源节省 90%，收敛损失从 3.28 进一步优化至 3.27，并顺利扩展至 **8B 参数**，验证了幂律扩展定律 $\hat{L}(N) = 3.13 + 3660 / N^{0.489}$ 。

---

### 21.1.3 合法性与商业目标对齐双保险：Trie 约束解码与 DPO / RL 后训练闭环

端到端模型上线必须解决两大现实风险：**一是生成了对应不到真实在线视频的非法空号；二是纯模仿历史日志无法超越旧漏斗上限**。

#### 1. 前缀树（Trie）约束集束搜索：100% 合法在库生成

当 $N _ t = 8192, L _ t = 3$ 时，理论编码空间高达 $8192^3 \approx 5.5 \times 10^{11}$ ，而线上实时合法在库视频（剔除下架、违规及已曝光）仅约 $10^8$ 量级，超过 99.98% 的编码组合（如 `(23, 108, 99)`）都是悬空空号。

为此，系统将全量合法在库视频的语义 ID 预先组织为一棵深度为 $L _ t = 3$ 的 **前缀树（Trie）**。在集束搜索解码第 $l$ 步、给定已生成前缀 $s _ {\lt l}$ 时，以 $O(1)$ 时间查出当前树节点下的合法子节点集 $\mathcal{V} _ {\text{valid}}(s _ {\lt l})$ ，对原始输出 Logits $\boldsymbol{z}$ 施加硬性掩码：

$$
P_{\text{Trie}}\left(s^l \,\middle|\, s_{\lt l},\, \mathcal{C}_u\right) = \frac{\exp\left(z_{s^l} + m_{s^l}\right)}{\sum_{v=1}^{N_t} \exp\left(z_v + m_v\right)}, \quad m_v = \begin{cases} 0, & v \in \mathcal{V}_{\text{valid}}(s_{\lt l}) \\ -\infty, & v \notin \mathcal{V}_{\text{valid}}(s_{\lt l}) \end{cases}
$$

**【手算算例】** 设简化词表 $N _ t=4$ ，深度 $L _ t=3$ （总空间 64），当前合法在库视频仅 4 个：`A:[1,2,1]`、`B:[1,2,3]`、`C:[1,4,2]`、`D:[3,1,2]`（原视频 `E:[1,3,1]` 刚下架从 Trie 摘除），束宽 $B=2$ ：
- **第 1 步**：根节点合法子集为 $\lbrace 1, 3 \rbrace$ 。若原始 Logits 为 $[2.0, 3.5, 1.0, 0.5]$ ，最高分码字 `2`（3.5）因无库存被置 $-\infty$ 淘汰；仅在 `{1, 3}` 上归一化得 $P(1) = \frac{e^2}{e^2+e^1} \approx 0.731$ （对数 -0.313）， $P(3) \approx 0.269$ （对数 -1.313），保留前缀 `[1]` 与 `[3]`。
- **第 2 步**：前缀 `[1]` 下因 `E` 已下架，合法子集仅 `{2, 4}`；若输出 Logits 为 $[0.2, 1.5, 4.0, 1.5]$ ，已下架高分分支 `s^2=3`（4.0）被精准置 $-\infty$ 剪除，`2` 和 `4` 各得条件概率 0.5（对数 -0.693），累计得 `[1,2]`（-1.006）与 `[1,4]`（-1.006）；前缀 `[3]` 下唯一合法子节点 `1` 得条件概率 1.0，累计 `[3,1]`（-1.313）。选 Top-2 保留 `[1,2]` 与 `[1,4]`。
- **第 3 步**：`[1,2]` 下合法子集 `{1, 3}`（设概率 $0.8, 0.2$ ）产出 `A:[1,2,1]`（累计 -1.229）与 `B:[1,2,3]`（-2.615）；`[1,4]` 下唯一子节点 `2` 产出 `C:[1,4,2]`（累计 -1.006）。最终输出在库视频 `C` 和 `A`，零空号、零越界。

#### 2. 多目标奖励指导的迭代式 DPO 与有界梯度强化学习（ECPO / GBPO）

仅用下一个 Token 预测（`NTP`）交叉熵损失在历史正样本上预训练，本质是在模仿旧级联系统的曝光分布，上限被旧系统锁死。`OneRec` 引入「奖励建模 + 偏好对齐 / 强化学习」后训练闭环冲破天花板：

- **奖励信号演进**：`OneRec-V1` 基于 `SIM` 多塔网络训练个性化偏好模型 **P-Score**，融合 `CTR`、完播率（`VTR`）、长播率（`LVTR`）、点赞率（`LTR`）输出综合奖励 $r _ i$ ，并支持生态治理直接乘系数降权（如标题党病毒内容奖励乘 $\alpha \in (0,1)$ ，线上不良曝光立降 9.59%）。`OneRec-V2` 则直接利用线上真实播放反馈，提出**时长感知奖励塑形**：为消除长视频天然播放秒数高的偏差，先按视频总片长对数分桶 $b = \lfloor \log _ \beta(d + \epsilon) \rfloor$ ，再计算实际观看时长 $p _ i$ 在该用户同桶历史分布 $P _ {u,b}$ 中的百分位排名 $q _ i$ ，取前 25%（ $q _ i > 0.75$ 且无负反馈）为正例 $A _ i = +1$ ，显式点踩/不喜欢为负例 $A _ i = -1$ ，其余模糊样本置 $A _ i = 0$ 过滤。
- **从迭代式 `DPO` 到 `ECPO` 与 `GBPO`**：
  在轻量对齐场景下，每一轮由当前策略 $\pi _ \theta$ 为同一用户 $u$ 在线采样候选集，经奖励打分选出胜出正例 $y _ w$ 与落败负例 $y _ l$ ，以预训练策略 $\pi _ {\text{ref}}$ 为锚点执行 **迭代式 `DPO`**：

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(u, y_w, y_l)} \left[ \ln \sigma \left( \beta \ln \frac{\pi_\theta(y_w \mid u)}{\pi_{\text{ref}}(y_w \mid u)} - \beta \ln \frac{\pi_\theta(y_l \mid u)}{\pi_{\text{ref}}(y_l \mid u)} \right) \right]
$$

  为进一步扩大组采样探索空间，V1 引入组相对策略优化改进版 **`ECPO`**：采样 $G$ 个候选计算组内标准化优势 $A _ i = (r _ i - \mu _ r)/\sigma _ r$ ，通过修正分母 $\pi' _ {\theta _ {\text{old}}} = \max\left(\frac{\text{sg}(\pi _ \theta)}{1+\epsilon+\delta}, \pi _ {\theta _ {\text{old}}}\right)$ 提前封顶负优势比率，并加入合法格式奖励防止负梯度把合法 Token 概率压低到与非法空号混同（即**挤压效应 Squeezing Effect**）。
  到了 V2 吸收线上真实曝光样本（此时新旧策略比率等于 1，传统 `[1-\epsilon, 1+\epsilon]` 裁剪完全失效）时，策略梯度导数为 $-A _ i \frac{1}{\pi _ \theta} \nabla _ \theta \pi _ \theta$ 。若某负样本（ $A _ i = -1$ ）当前概率 $\pi _ \theta$ 极小，分母 $\pi _ \theta$ 会引发百倍梯度爆炸。V2 借鉴二元交叉熵（BCE）负例有界梯度特性，提出 **`GBPO`（Gradient-Bounded Policy Optimization）**：

$$
\mathcal{J}_{\text{GBPO}}(\theta) = -\mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{\pi_\theta(o_i \mid u)}{\pi'_{\theta_{\text{old}}}(o_i \mid u)} \cdot A_i \right], \quad \pi'_{\theta_{\text{old}}}(o_i \mid u) = \begin{cases} \max\left(\pi_{\theta_{\text{old}}},\, \text{sg}(\pi_\theta)\right), & A_i \ge 0 \\ \max\left(\pi_{\theta_{\text{old}}},\, 1 - \text{sg}(\pi_\theta)\right), & A_i < 0 \end{cases}
$$

**【手算对比】** 设某真实曝光负例 $A _ i = -1$ ，当前预测概率 $\pi _ \theta = \pi _ {\theta _ {\text{old}}} = 0.01$ 。传统裁剪因比率 $1.0 \in [0.8, 1.2]$ 不触发，反传梯度缩放系数高达 $\left|\frac{-1}{0.01}\right| = \mathbf{100.0}$ ，极易冲垮参数；而在 `GBPO` 下，因 $A _ i < 0$ ，分母自动切为 $\max(0.01, 1 - 0.01) = 0.99$ ，梯度系数被稳稳限制在 $\frac{1}{0.99} \approx \mathbf{1.01}$ ，而在正例（ $A _ i = +1, \pi _ \theta=0.01$ ）上仍保留 100.0 的强拉升梯度挖掘潜力好内容。

<p align="center"><img src="../assets/stage4/ch21-onerec-trie-dpo.svg" alt="快手 OneRec V1到V2架构演进与Trie约束解码及DPO/RL后训练闭环" width="92%"/></p>
<p align="center"><em>图 21-1：快手 OneRec 核心架构 —— 上半部分对比 V1 到 V2 Lazy Decoder-Only 的算力瘦身；下半部分展示 Trie 合法库存约束解码与多目标奖励指导 DPO/RL 后训练双保险</em></p>

> [!IMPORTANT]
> **工程落地的动态边界**：`OneRec` 取消了多阶段级联模型，但线上依然维持着「静态码本 + 动态前缀树」的高效分工。`RQ-Kmeans` 聚类码本无需实时重训，新发布视频只需穿过冻结的多模态协同编码器做一次最近邻查表，即可在毫秒级获得语义 ID 完成零冷启动入库；而当视频触发审核下架或作者删帖时，流式引擎直接摘除在线内存 `Trie` 树中对应的叶子分支，从而在固定词表空间内无缝支撑亿级流式动态视频库。

<p align="center">
  <img src="../assets/papers/onerec.png" alt="图 21-1a：快手 OneRec 端到端生成式推荐整体框架原报告图（多通路用户序列编码 → MoE 解码生成整刷列表 → 奖励模型 DPO/RL 偏好对齐）" width="88%"/>
</p>
<p align="center"><sub>图 21-1a：快手 OneRec 端到端生成式推荐整体框架原报告图（多通路用户序列编码 → MoE 解码生成整刷列表 → 奖励模型 DPO/RL 偏好对齐）</sub></p>

<p align="center">
  <img src="../assets/papers/onerec_lazy_decoder_only.png" alt="图 21-1b：快手 OneRec-V2 Lazy Decoder-Only 架构原报告图 —— 轻量 Context Processor 与跨层共享 KV 投影的 Lazy Cross-Attention 将总算力暴降 94%" width="84%"/>
</p>
<p align="center"><sub>图 21-1b：快手 OneRec-V2 Lazy Decoder-Only 架构原报告图 —— 轻量 Context Processor 与跨层共享 KV 投影的 Lazy Cross-Attention 将总算力暴降 94%</sub></p>


---

## 21.2 端到端生成式搜索：从快手 OneSug 到 OneSearch

与自然推荐不同，电商搜索不仅前置着繁琐的纠错、改写与分词流水线，更受制于**强文本相关性硬约束**：用户搜 `iPhone 15`，即便其消费力极高、且 `iPhone 16` 在多模态与协同向量空间与 `iPhone 15` 极度贴近，一旦生成偏成 `iPhone 16` 便是严重的相关性幻觉。快手通过 **`OneSug`** 与 **`OneSearch`** 分别打通了搜索前半程（下拉词补全）与后半程（商品检索）。

### 21.2.1 OneSug：融合实时画像的前缀补全与奖励加权排序（RWR）

下拉词补全需在 100ms 内根据用户输入的 1～2 字短前缀（如「红色连」或歧义极大的「苹」）返回高转化完整查询。`OneSug` 将传统的「Trie 粗捞 → 粗排 → 精排」重构为端到端条件生成 $P(\text{Query} \mid \text{Prefix}, \text{UserContext})$ ：

1. **协同对齐与前缀表示增强（PRE）**：用搜索日志中的共现查询对通过对比学习微调 `BGE` 文本编码器（相关性从 0.67 升至 0.81）；随后利用 4 层 `RQ-VAE` 分层码快速检索前缀共现的 $k$ 条完整查询 $\lbrace q _ 1^c, \dots, q _ k^c \rbrace$ ，按 $\boldsymbol{e} _ p^{\ast} = (1-w)\boldsymbol{e} _ p + w \cdot \frac{1}{k}\sum _ {i=1}^k \boldsymbol{e} _ {q _ i}^c$ （ $w=0.5$ ）补全短前缀语义，再拼入用户近期 $n=10$ 条短期历史搜索词（超过 10 条会引入过期噪声）与静态画像送入 `Encoder-Decoder`，推理端用带长度归一化 $\frac{1}{|q|^\alpha}$ 的集束搜索（ $K=32$ ）输出候选词。
2. **六级反馈与奖励加权排序（RWR）**：为避免模型只推「凑热闹高点击但不下单」的提示词，`OneSug` 将用户反馈划分为 6 个商业等级：成交下单（ $\lambda=2.0$ ）> 商品点击（1.5）> 词点击（1.0）> 曝光未点（0.5）> 召回未展（0.2）> 随机负例（0.0），定义奖励 $r(x _ u, q) = \lambda \cdot e^{p _ i}$ （ $p _ i$ 为层内归一化频次）。在构造跨层级偏好对 $(q _ w, q _ l)$ 做混合 `DPO` 对齐时，引入**分差反比权重** $rw _ \Delta$ 与奖励边界 $\delta$ ：

$$
rw_\Delta = \frac{1.0}{r(x_u, q_w) - r(x_u, q_l)}, \quad \mathcal{L}_{\text{pair}} = -\mathbb{E}\left[ \ln \sigma\left( rw_\Delta \cdot \max\left(0,\, \hat{r}_\theta(x_u, q_w) - \hat{r}_\theta(x_u, q_l) - \delta\right) \right) + \alpha \ln \pi_\theta(q_w \mid x_u) \right]
$$

分差越小的难区分边界样本对（如 `<商品点击, 仅词点击>`）获得越大的 $rw _ \Delta$ 梯度权重，迫使模型精细分辨转化价值，同时 $+\alpha \ln \pi _ \theta(q _ w \mid x _ u)$ 维持正例生成流畅度。

---

### 21.2.2 OneSearch：KHQE 防型号幻觉编码、多视图序列与三阶段对齐

进入全链路商品检索，`OneSearch` 直接建模 $P(\text{商品序列} \mid \text{Query}, \text{UserContext})$ 。针对商家标题堆砌营销词（如「2025新款爆款包邮修身显瘦连衣裙」）与相邻型号混淆顽疾，其核心突破在于 **关键词增强分层量化编码（`KHQE`）**：

1. **多任务协同对齐 + Aho-Corasick 核心词 50% 显式提权**：先联合 `q2q`、`i2i`、`q2i` 对比损失与大模型难例相关性蒸馏训练商品基础向量 $\boldsymbol{e} _ i \in \mathbb{R}^{768}$ 。随后基于 NER 从高点击日志构建 **18 类结构化核心属性词表**（品牌、品类实体、精确型号、材质、规格等），利用线性时间复杂度 $O(n)$ 的 **Aho-Corasick 多模式串自动机**从嘈杂标题中精准抽取命中的核心关键词 $\lbrace k _ 1, \dots, k _ n \rbrace$ ，按等权融合强行拉高核心属性占比：

$$
\boldsymbol{e}_i^o = \frac{1}{2} \left( \boldsymbol{e}_i + \frac{1}{n}\sum_{j=1}^{n} \boldsymbol{e}_{k_j} \right)
$$

2. **前 3 层局部均衡 `RQ-Kmeans` + 后 2 层 `OPQ` 单品独特性编码**：
   - 在 $\boldsymbol{e} _ i^o$ 上运行 3 层 `RQ-Kmeans` 产出类目层次码 `[L1(4096), L2(1024), L3(512)]`。注意：**若在 L1、L2 强加均衡 K-means 会劈裂大类自然边界导致层次崩溃，故仅在最细的 L3 层施加均衡约束**。
   - 3 层聚类后的残差 $\boldsymbol{r}^{(3)} \in \mathbb{R}^{768}$ 恰好承载了同款式下的单品差异（具体型号代数、容量、价格带）。`OneSearch` 采用 **优化乘积量化（`OPQ`）** 将残差切分为 2 个 384 维子空间，独立聚类（码本 256）产出 `[OPQ1, OPQ2]`，构成 5 层混合编码 $\text{SID} _ i = [\text{L1}, \text{L2}, \text{L3}, \text{OPQ1}, \text{OPQ2}]$ （总词表仅 6144，寻址空间超 $10^{14}$ ；若 5 层全用平行 `OPQ` 则会丧失由粗到细的自回归渐进层次，性能显著倒退）。

**【手算算例：KHQE 如何区分 `iPhone 15` 与 `iPhone 16`】** 设 4 维简化向量（前两维为公共手机/营销语义，第 3 维为型号代数，第 4 维为容量）：
- 标题堆满 `"爆款包邮"` 时，甲（`iPhone 15`）与乙（`iPhone 16`）原始向量极近： $\boldsymbol{e} _ {\text{甲}}=[0.90, 0.88, 0.12, 0.20]$ ， $\boldsymbol{e} _ {\text{乙}}=[0.90, 0.88, 0.16, 0.20]$ ，普通 3 层量化后同落入 `[3856, 724, 385]` 产生幻觉。
- 经 AC 自动机剔除营销词、抽取核心词均值 $\bar{\boldsymbol{e}} _ {k,\text{甲}}=[0.60, 0.60, -0.80, 0.50]$ 与 $\bar{\boldsymbol{e}} _ {k,\text{乙}}=[0.60, 0.60, +0.80, 0.50]$ 并 50% 融合后，得 $\boldsymbol{e}^o _ {\text{甲}}=[0.75, 0.74, -0.34, 0.35]$ ， $\boldsymbol{e}^o _ {\text{乙}}=[0.75, 0.74, +0.48, 0.35]$ 。前 3 层 `RQ-Kmeans` 抽取公共簇中心 $[0.75, 0.74, 0.07, 0.30]$ 后，两者仍共享前缀 `[3856, 724, 385]`（共享手机品类协同信号），但残差 $\boldsymbol{r}^{(3)} _ {\text{甲}}=[0, 0, -0.41, 0.05]$ 与 $\boldsymbol{r}^{(3)} _ {\text{乙}}=[0, 0, +0.41, 0.05]$ 在后半子空间正负分明，经 `OPQ1` 分别量化为 `142` 与 `89`，最终编码 `[3856, 724, 385, 142, 201]` 与 `[3856, 724, 385, 89, 201]` 实现单品级精确隔离。

在此基础上，`OneSearch` 通过 **多视角序列注入（`Mu-Seq`）** 将用户行为喂入 `BART` 编码器：(1) 用短期与长期点击商品 `SID` 按 $\exp(\sqrt{i})$ 加权向上取整拼出 10 位**行为驱动语义 UserID**（相似品味共享相近 ID，冷启动填查询下 Top 商品默认序列）；(2) 注入近期查询与点击序列并做滑动窗口增强；(3) 将万级长期点击/下单记录按 L1/L2/L3 聚类中心分层求和为 $3\times 3=9$ 个多粒度向量，再经 `Q-Former` 压缩为 128 个连续 Token。

最后配合 **偏好感知奖励系统（`PARS`）** 完成相关性与转化率双重对齐：模型先经历「`文本 ↔ SID` 双向互译 → `查询 ↔ 商品` 海量共现同步 → 个性化完整上下文微调」三阶段 SFT；随后为消除长尾新品曝光少导致的统计抖动，采用对数平滑计算商品平滑点击率 $\widetilde{\text{Ctr}} = \frac{\ln(\text{Cnt} _ {\text{clk}}+10)}{\text{Cnt} _ T}$ 与平滑转化率 $\widetilde{\text{Cvr}} = \frac{\ln(\text{Cnt} _ {\text{ord}}+10)}{\ln(\text{Cnt} _ {\text{clk}}+10)}$ 的调和平均构造自适应样本权重，并训练基于 `SIM` 的三塔奖励模型打分——其中刻意将离线校准的相关性得分 $S _ {\text{Rel}}$ **放大 10 倍权重**：

$$
\text{RScore}(u, q, i) = \lambda_1 \widehat{\text{CTR}} + \lambda_2 \widehat{\text{CVR}} + \lambda_3 \widehat{\text{CTCVR}} + 10 \cdot \lambda_4 S_{\text{Rel}}
$$

这一重锤严守搜索相关性底线，结合离线 `List-wise DPO` 与线上小时级真实下单/未点反馈持续学习，彻底打通了电商搜索全链路。

```mermaid
flowchart LR
    A["用户输入短前缀<br/>例如：苹果15"] --> B["前半程 OneSug<br/>PRE 协同增强 + RWR 排序对齐"]
    B -->|"100ms 内生成高转化查询<br/>iPhone 15 256G 国行"| C["后半程 OneSearch<br/>Mu-Seq 三视角序列 + BART 编码"]
    D["KHQE 商品编码库<br/>50% 核心词 + 3层RQ + 2层OPQ"] -->|"构建有效商品 SID 约束池"| E["自回归集束解码"]
    C --> E
    E -->|"PARS 10倍相关性兜底<br/>+ 小时级在线 DPO"| F["直接输出精准匹配且高转化的<br/>有序商品列表 (杜绝 iPhone 16 幻觉)"]
```

<p align="center">
  <img src="../assets/papers/one_sug.png" alt="图 21-2a：快手端到端生成式搜索下拉词推荐（OneSug）原论文架构图" width="84%"/>
</p>
<p align="center"><sub>图 21-2a：快手端到端生成式搜索下拉词推荐（OneSug）原论文架构图</sub></p>

<p align="center">
  <img src="../assets/papers/onesearch.png" alt="图 21-2b：快手端到端生成式商品搜索系统（OneSearch）原论文全景架构图 —— KHQE 关键词增强分层量化编码、多视图序列注入与三阶段偏好对齐" width="88%"/>
</p>
<p align="center"><sub>图 21-2b：快手端到端生成式商品搜索系统（OneSearch）原论文全景架构图 —— KHQE 关键词增强分层量化编码、多视图序列注入与三阶段偏好对齐</sub></p>


---

## 21.3 端到端生成式计算广告：满足拍卖激励相容约束的 EGA 与微信 GPR

将端到端生成范式引入计算广告，难度远超自然推荐与搜索——因为广告并非平台一言堂，而是 **「用户、广告主、平台」的三方博弈**，模型必须在单次推理中同时敲定**广告坑位分配（Allocation）、千人千面动态创意生成（Creative Generation）以及竞价扣费（Payment）**。

### 21.3.1 拍卖大厦的经济学铁律：为什么黑盒大模型不能直接吃出价吐广告？

设广告主 $i$ 对单次点击的真实心理估值为 $v _ i$ ，申报出价为 $b _ i$ ，平台实际扣费为 $p _ i$ ，点击率为 $\text{pCTR} _ i$ ，其余对手出价为 $\boldsymbol{b} _ {-i}$ ，则广告主期望净效用为 $u _ i(v _ i; b _ i, \boldsymbol{b} _ {-i}) = (v _ i - p _ i) \cdot \text{pCTR} _ i$ 。健康的拍卖机制必须满足两大经济学约束：
- **激励相容（`IC`, Incentive Compatibility）**：如实申报真实估值（ $b _ i = v _ i$ ）永远使广告主自身效用最大化，即 $u _ i(v _ i; v _ i, \boldsymbol{b} _ {-i}) \ge u _ i(v _ i; b _ i, \boldsymbol{b} _ {-i}),\; \forall b _ i > 0$ ；
- **个体理性（`IR`, Individual Rationality）**：实际扣费不超过申报出价 $p _ i \le b _ i$ ，确保诚实参拍绝不亏损。

根据 Myerson 单参数机制设计定理，满足 `IC` 的充要条件是**分配概率关于出价单调不减**，且扣费由临界价格积分唯一确定。若直接把 $b _ i$ 当普通特征喂进黑盒生成大模型并按自身出价比例扣费：一方面广告主发现压低报价能少交钱且照样赢（赢家诅咒），全网将陷入恶意压价震荡；另一方面黑盒神经网络无法保证对出价特征的单调性——一旦广告主发现故意改低出价反而能触发某条非线性神经通路骗取更高曝光率，整个竞价商业体系将瞬间崩塌。

---

### 21.3.2 EGA（End-to-end Generative Advertising）：双解码联合生成与可微单调拍卖

`EGA` 通过 **兴趣预训练 + 拍卖后训练** 两阶段解耦架构，将拍卖机制严谨内嵌进生成网络：

1. **双模态语义 ID 与「先 POI 后创意」的概率分解预训练**：
   用两套 3 层 `RQ-VAE`（单层码本 $W=1024$ ）分别编码广告商户标的 $\boldsymbol{a}^{\text{poi}}$ 与创意图片 $\boldsymbol{a}^{\text{img}}$ 。为避免单解码器拼出「川菜馆 A 商户 + 健身房 B 海报」的错配组合，`EGA` 在编码自然内容与广告混合历史序列 $\mathcal{S}^u$ 后，采用并联双解码器按条件概率分解生成：

$$
P\left(\boldsymbol{a}_{t+1}^{\text{poi}},\, \boldsymbol{a}_{t+1}^{\text{img}} \,\middle|\, \mathcal{S}^u_{1:t}\right) = P\left(\boldsymbol{a}_{t+1}^{\text{poi}} \,\middle|\, \mathcal{S}^u_{1:t}\right) \cdot P\left(\boldsymbol{a}_{t+1}^{\text{img}} \,\middle|\, \boldsymbol{a}_{t+1}^{\text{poi}},\, \mathcal{S}^u_{1:t}\right)
$$

   先由 `POI 解码器` 选定商户，再以 $\boldsymbol{a} _ {t+1}^{\text{poi}}$ 为硬条件令 `创意解码器` 从该店过审素材中挑出最契合当前用户的海报（如对吃货出招牌菜特写，对价格敏感用户出满减券），预训练阶段屏蔽出价，通过 $\mathcal{L} _ {\text{NTP}}^{\text{POI}} + \mathcal{L} _ {\text{MTP}}^{\text{Creative}}$ 纯粹学习用户兴趣。

2. **排列感知奖励模型（解决位置外部性）**：
   传统 `GSP` 拍卖假设各广告点击率相互独立，无法刻画整页列表中「相邻两家火锅店互相分流抑制」或「坑位注意力衰减」等**位置外部性**。`EGA` 将整页生成序列输入全局双向 `Self-Attention` 建模列表上下文交互，再分出 `POI-CTR`、`Creative-CTR`、`CVR` 三塔精准预估列表上下文价值 $\hat{r} _ i^{\text{pctr}}$ 。

3. **Token 级最大值单调竞价调制与自排除事后遗憾支付网络**：
   - **单调分配引导**：解码第 $j$ 层语义码字 $a^j$ 时，其背后挂载一批共享该前缀的候选广告 $\lbrace x _ 1, \dots, x _ N \rbrace$ 。`EGA` 采用**最大值聚合** $b(a^j) = \max(b _ 1, \dots, b _ N)$ （防止高出价黑马商户在前层被同簇低价商户均值淹没），定义单调权重 $w(a^j) = [b(a^j)]^\alpha + \beta$ 调制解码对数几率 $\ell _ {a^j}$ ：

$$
z(a^j) = \frac{w(a^j) \cdot \exp(\ell_{a^j})}{\sum_{k=1}^{W} w(a^{j,k}) \cdot \exp(\ell_{a^{j,k}})}
$$

   当 $\alpha > 0$ 时，广告主提高出价 $b _ i$ 会使自身路径分配概率 $z _ i$ **严格单调不减**；而自然内容（ $b=0$ ）凭借偏置 $\beta > 0$ 获得平滑混排概率。
   - **分配与支付解耦**：开辟独立的 **POI 级可微支付网络**，输入生成列表表示 $\mathcal{S}^{\ast}$ 、**剔除商户** $i$ **自身出价的自排除竞价矩阵** $\mathcal{B}^- = \lbrace \boldsymbol{b} _ {-1}, \dots, \boldsymbol{b} _ {-K} \rbrace$ 及期望价值 $\mathcal{Z}\cdot\Theta$ ，经 Sigmoid 输出支付率 $\eta _ i \in (0, 1)$ 并计算实际扣费 $p _ i = \eta _ i \cdot b _ i$ （因 $\eta _ i \le 1$ ，**100% 严格满足个体理性 `IR` 约束** $p _ i \le b _ i$ ）。
   - **事后遗憾（Ex-post Regret）拉格朗日优化**：采样 $N _ v$ 个假出价 $\lbrace b' _ j \rbrace$ 度量广告主撒谎所能攫取的最大额外净利 $\widehat{\text{rgt}} _ i = \frac{1}{N _ v}\sum _ {j=1}^{N _ v} \max\left(0,\, u _ i(v _ i; b' _ j, \boldsymbol{b} _ {-i}) - u _ i(v _ i; v _ i, \boldsymbol{b} _ {-i})\right)$ ，通过增广拉格朗日对偶法交替更新支付网络与乘子 $\lambda _ i$ ，在最大化平台营收 $\sum p _ i \hat{r} _ i^{\text{pctr}}$ 的同时将 $\widehat{\text{rgt}} _ i$ 压向 0：

$$
\mathcal{L}_{\text{Pay}} = -\frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} \left( \sum_{i=1}^{K} p_i \hat{r}_i^{\text{pctr}} - \sum_{i=1}^{K} \lambda_i \widehat{\text{rgt}}_i - \frac{\rho}{2} \sum_{i=1}^{K} \left(\widehat{\text{rgt}}_i\right)^2 \right), \quad \lambda_i \leftarrow \lambda_i + \rho \cdot \widehat{\text{rgt}}_i
$$

   同时，按反事实移除边际贡献 $r _ {y _ i} = \text{Rev}(\mathcal{S}^{\ast}) - \text{Rev}(\mathcal{S}^{\ast} _ {-i})$ 构造策略梯度更新生成器，达成三方共赢。

**【手算算例：单调分配与零遗憾扣费验证】** 设单步竞争（ $\alpha=1, \beta=0$ ，两店兴趣项均为 1.0， $\text{pCTR}=0.1$ ）：川菜馆真实估值 $v _ 1 = 10$ 元，对手火锅店出价 $b _ 2 = 6$ 元。
1. **分配单调性**：川菜馆分配概率 $z _ 1(b _ 1) = \frac{b _ 1}{b _ 1 + 6}$ 。报 6 元得 0.50，如实报 10 元得 0.625，虚报 14 元得 0.70，严格单调递增。
2. **扣费博弈对比**：若按一价扣费 $p _ 1 = b _ 1$ ，如实报 10 元净赚 0，压价谎报 6 元却能净赚 $0.50 \times (10-6) \times 0.1 = 0.20$ 元（遗憾 $\text{rgt} _ 1 \ge 0.20 > 0$ ，必诱发压价）。而经 `EGA` 拉格朗日训练收敛至 Myerson 临界支付 $p _ 1(b _ 1) = b _ 1 - \frac{1}{z _ 1(b _ 1)}\int _ 0^{b _ 1} \frac{x}{x+6}\mathrm{d}x$ 后：如实报 $b _ 1=10$ 元时，支付率 $\eta _ 1 \approx 0.3416$ ，扣费 $p _ 1 = 3.416 \le 10$ 元（满足 `IR`），净效用为 $0.625 \times (10 - 3.416) \times 0.1 = \mathbf{0.4115}$ 元；若压价报 6 元（对应扣费 2.318 元），净效用降为 $0.50 \times (10 - 2.318) \times 0.1 = \mathbf{0.3841}$ 元；若虚报 14 元（对应扣费 4.318 元），净效用亦降为 $0.70 \times (10 - 4.318) \times 0.1 = \mathbf{0.3977}$ 元。高报低报均不如诚实报 10 元，事后遗憾 $\text{rgt} _ 1 = 0$ 。

<p align="center"><img src="../assets/stage4/ch21-onesearch-ega-ads.svg" alt="OneSearch KHQE防搜索型号幻觉机制与生成式广告EGA可微单调拍卖架构" width="92%"/></p>
<p align="center"><em>图 21-2：端到端生成式搜索与广告架构 —— 左图展示 OneSearch 的 KHQE 关键词显式增强与 RQ+OPQ 混合编码；右图展示 EGA 双解码器联合生成与满足 IC/IR 约束的可微单调拍卖网络</em></p>

---

### 21.3.3 延伸视野：微信多场景广告预训练大模型 GPR

面对微信生态横跨**视频号、朋友圈、公众号、小程序**的多模态异构场景、用户长达数万步的行为时间线以及实时预算/定向过滤需求，腾讯团队进一步提出了最高 8B 参数的 **`GPR`（Generative Pre-trained Recommender）**：
- **四类异构统一 Token 与 `RQ-Kmeans+`**：将跨场景轨迹统一编排为 `U-Token`（用户画像）、`E-Token`（时间、城市与当前场景标识）、`O-Token`（自然短视频/图文/文章）与 `I-Token`（广告标的与创意）；通过残差 K-means 初始化叠加编码器残差跳连 $\boldsymbol{z} = \text{Encoder}(\boldsymbol{e}) + \alpha\boldsymbol{e}$ ，将广告码本利用率从 65% 提升至 **92%**。
- **三层解耦异构分层解码器（`HHD`）**：第一层 `HSD`（意图理解层）采用 `U/O/E` 上下文双向交互、`I-Token` 因果掩码的 **Hybrid Attention Mask** 与异构独立归一化，一次性提炼数万步长序列意图；第二层 `PTD`（渐进推理生成层）脱离原长序列，仅用 $K=4$ 个思考向量（Thinking Tokens）抽取信号并经条件扩散去噪（Refining）二次提纯后自回归解码语义 ID；第三层 `HTE`（逐层价值评估器）在每生成一层 Token 时即刻预估期望 `eCPM` 价值 $v^l$ 。
- **价值引导动态 Trie 集束搜索与 `HEPO` 强化学习**：在线推理前实时过滤预算耗尽与定向不符广告构建个性化 `Trie` 树（有效候选率从 40% 升至 **95%**），并按 $B _ {\text{next}}(a^l) = \max\left(B _ {\text{min}}, B _ {\text{base}}\exp((v^l - \bar{v})/\tau)\right)$ 动态为高 `eCPM` 分支拓宽束宽、剪枝低价值分支，将延迟从级联系统的 200ms+ 压降至 **80ms**；离线配合融合低方差 Token 级优势与全局 Item 级优势的 **`HEPO`** 策略优化，在微信视频号广告全量落地。

<p align="center">
  <img src="../assets/papers/ega_training.png" alt="图 21-3a：端到端生成式计算广告（EGA）原论文架构图 —— 兴趣预训练与满足激励相容（IC）/ 个体理性（IR）约束的排列级拍卖支付后训练闭环" width="88%"/>
</p>
<p align="center"><sub>图 21-3a：端到端生成式计算广告（EGA）原论文架构图 —— 兴趣预训练与满足激励相容（IC）/ 个体理性（IR）约束的排列级拍卖支付后训练闭环</sub></p>

<p align="center">
  <img src="../assets/papers/gpr_architecture.png" alt="图 21-3b：腾讯微信广告多场景生成式预训练推荐底座（GPR）异构分层解码器原论文架构图" width="86%"/>
</p>
<p align="center"><sub>图 21-3b：腾讯微信广告多场景生成式预训练推荐底座（GPR）异构分层解码器原论文架构图</sub></p>


---

## 21.4 全景横向对比与本章小结

纵览推荐、搜索与广告三大工业里程碑，端到端生成式架构均遵循「领域定制语义 ID 编码 → 高效条件自回归解码 + `Trie` 合法性掩码 → 后训练奖励/博弈对齐」的统一范式，各系统核心差异对照如下：

| 维度 | 快手 OneRec (V1 → V2) | 快手 OneSug | 快手 OneSearch | 生成式广告 EGA | 微信广告 GPR |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心场景与刚性约束** | 短视频推荐：算力效率 + 整刷多样性 + 停留时长 | 搜索下拉词：100ms 延迟 + 短前缀消歧 + 下单转化 | 商品检索：**强相关性底线**（严防相邻型号幻觉） | 信息流竞价广告：**`IC` & `IR` 拍卖约束** + 位置外部性 | 微信跨场景广告：多模态万级长序列 + 实时预算定向 |
| **离散编码设计** | 协同多模态对比 + 3 层 `RQ-Kmeans` | 文本子词（辅以 4 层 `RQ-VAE` 检索增强前缀） | **`KHQE`**：AC 自动机 50% 核心词提权 + 3 层 `RQ` + 2 层 `OPQ` | 双模态独立 3 层 `RQ-VAE`（`POI` 3 词 + 创意 3 词） | 四类异构 Token (`U/O/E/I`) + **`RQ-Kmeans+`** |
| **主干生成架构** | V1: `Enc-Dec` + `MoE`<br/>V2: **Context Processor + Lazy Decoder-Only** | `PRE` 前缀协同增强 + `Encoder-Decoder` | `Mu-Seq` 三视角序列（动态语义 UserID + `Q-Former`）+ `BART` | `Encoder` + **并联双解码器**（先 `POI` 后条件生成创意） | **异构分层解码器 `HHD`**（混合掩码 `HSD` + `PTD` + `HTE`） |
| **合法性与效率解码** | 在库视频 **`Trie` 前缀树掩码集束搜索** | 长度归一化集束搜索（ $K=32$ ） | 有效商品 `SID` 索引约束集束搜索 | 过审创意绑定约束 + **Token 级最大值单调竞价调制** | **实时预算定向 `Trie` + 价值动态伸缩束宽**（80ms） |
| **后训练对齐机制** | V1: `P-Score` + 迭代 `DPO`/`ECPO`<br/>V2: 时长分桶百分位 + **`GBPO`** | 6 级商业反馈 + **`RWR` 难样本反比加权 `DPO`** | **`PARS`**：三阶段 SFT + **10 倍相关性兜底** + 小时级在线 `DPO` | 排列感知三塔奖励 + **自排除支付网络 + 事后遗憾拉格朗日** | 多任务价值微调 + **`HEPO` 双层强化学习** |

> [!TIP]
> **本章核心启示**：语义 ID 编码决定了细粒度区分上限（如搜索的 `KHQE`），`Trie` 约束与惰性/分层解码决定了线上百毫秒合法交付底线，而 `DPO`、有界梯度强化学习及可微拍卖网络则是打破历史日志天花板、对齐真实商业灵魂的胜负手。下一章我们将进一步探索：生成模型能否在吐出语义 ID 前先显式展开思维链推理（`OneRec-Think`），或引入连续扩散生成（Diffusion）机制。

---

## 本章笔试与面试实战题库

### 第 1 题：【架构与算力手算】OneRec-V1 到 V2 Lazy Decoder-Only 省算力原理
**题目**：为什么 `OneRec-V1` 的 `Encoder-Decoder` 架构中历史上下文计算吞噬了近 98% 的算力？若直接改用大语言模型主流的标准 `Decoder-Only` 架构（将历史上下文作为 Prefix Prompt 与目标语义 ID 拼成一条序列），能否解决该训练算力瓶颈？请详述 `OneRec-V2` 的 `Context Processor + Lazy Cross-Attention` 省去了哪些运算，并按 $L _ {\text{ctx}}=512, L _ {\text{dec}}=4$ 估算主干稠密矩阵计算量的降幅。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
标准 LLM 的 `Decoder-Only` **无法解决该瓶颈**，因为推荐系统每次请求的实时用户上下文都在变化（难以跨请求复用固定 Prompt 缓存），在训练与首次前向中，512 个前缀 Token 仍必须在每一层穿过完整的 QKV 投影与重型 FFN，无效前缀算力占比高达 $\frac{512}{516} \approx 99.2$% 。`OneRec-V2` 通过将上下文踢出自回归流并共享无投影静态 KV，使主干计算量暴降约 **94%**。

**完整推导要点**：
1. **`OneRec-V2` 砍掉的三项冗余**：(1) 砍掉深层双向 Encoder 的自注意力与 FFN，`Context Processor` 仅经一次窄映射与 `RMSNorm` 切分即产出静态 KV；(2) `Lazy Cross-Attention` **免除每层解码器的** $W _ K^{(l)}, W _ V^{(l)}$ **投影矩阵**，直接复用预计算静态 KV；(3) 多层共享同一组 KV（如 $L _ {kv}=1, S _ {kv}=1$ ）并配合 `GQA` 压降显存带宽。
2. **FLOPs 手算对比**：设隐藏维 $d$ 、FFN 中间维 $4d$ 、共 $N$ 层。标准 `Decoder-Only` 每层单 Token 稠密投影约 $12d^2$ ，总开销 $N \times (512+4) \times 12d^2 = 6192 N d^2$ ；而 `OneRec-V2` 的 $N$ 层 `Lazy Decoder` 中所有投影与 FFN（约 $14d^2$ ）**仅作用于** $L _ {\text{dec}}=4$ **个目标 Token**，主干仅需 $N \times 4 \times 14d^2 = 56 N d^2$ （加上入口一次轻量映射与 $4\times 512$ 点积，总 GFLOPs 从 V1 的 `296.36` 降至 `18.89`，降幅 93.6%）。

</details>

---

### 第 2 题：【解码算法与工程】前缀树（Trie）约束集束搜索复杂度与秒级上下架热更新
**题目**：设语义 ID 共 $L _ t$ 层、单层词表 $N _ t$ ，在库合法物品数 $|\mathcal{I}| \ll N _ t^{L _ t}$ ，集束宽度为 $B$ 。请推导 `Trie` 约束集束搜索的空间复杂度与单次解码时间复杂度，并说明线上视频/商品每秒高频上下架及用户已读去重在推理引擎中如何无锁高效实现？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
`Trie` 树空间复杂度为 $O(L _ t \cdot |\mathcal{I}|)$ （前缀共享后非叶节点位图仅占数百 MB～数 GB）；单次解码时间复杂度为 $O(L _ t \cdot B \cdot N _ t)$ **，与总库存量** $|\mathcal{I}|$ **完全解耦**。线上通过「节点引用计数 + 原子位图翻转（或双缓冲 RCU）」实现微秒级热更新，配合叶子层局部差集掩码完成用户去重。

**推导与工程实现脉络**：
1. **复杂度**：每步对 $B$ 条活跃前缀以 $O(1)$ 查树节点取出 $N _ t$ 维合法子节点位图掩码加至 Logits，再在 $B \times N _ t$ 个得分中取 Top- $B$ ，共执行 $L _ t$ 步，总耗时 $O(L _ t \cdot B \cdot N _ t)$ ，100% 消除空号幻觉。
2. **动态上下架与去重**：(1) 每个树节点维护下属有效物品计数 `ref_count`，商品下架时流式递减叶节点计数，归零时原子翻转父节点位图对应比特位，无需重建整树；(2) 用户个性化已曝光去重无需复制全局 `Trie`，仅在解码至第 $L _ t$ 层叶子时将该用户近期已读列表对应的语义 ID 置 $-\infty$ 即可。

</details>

---

### 第 3 题：【后训练深水区】为什么 NTP 预训练突破不了旧漏斗上限？对比 DPO、ECPO 与 GBPO
**题目**：既然预训练阶段已用海量正向交互训练了 Next-Token 交叉熵（`NTP`），为什么必须接 `DPO` 或强化学习才能超越传统漏斗？在推荐大词表下直接套用 `GRPO` 有何隐患，`ECPO`（V1）与 `GBPO`（V2）各自在梯度公式上做了什么关键修正？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
纯 `NTP` 是在旧级联漏斗产生的有偏曝光日志上做最大似然行为克隆，既受困于历史曝光选择偏差，又缺乏负反馈抑制与多目标时长/生态对齐能力，故上限被旧系统锁死。直接套用 `GRPO` 会引发**负优势梯度爆炸**与**合法 Token 概率挤压效应**，`ECPO` 用早期分母裁剪缓解，`GBPO` 则用 BCE 有界梯度彻底根治比率为 1 时的低概率负例崩溃。

**核心辨析要点**：
1. **迭代式 `DPO`**：在线自采样构造同用户 $(y _ w, y _ l)$ 对优化隐式奖励差，稳定免 Critic，但成对比较在大词表下的全局探索效率不及组采样 RL。
2. **`ECPO` vs 挤压效应**：强压负优势合法视频会把其概率压至与非法空号同级；`ECPO` 以 $\pi' _ {\theta _ {\text{old}}} = \max\left(\frac{\text{sg}(\pi _ \theta)}{1+\epsilon+\delta}, \pi _ {\theta _ {\text{old}}}\right)$ 封顶负优势比率，并配格式合法奖励保护在库词表空间。
3. **`GBPO` 根治真实曝光负例爆炸**：线上真实曝光样本新旧比率为 1，常规 `[1-\epsilon, 1+\epsilon]` 裁剪失效，导数 $-\frac{A _ i}{\pi _ \theta}\nabla \pi _ \theta$ 在 $A _ i=-1, \pi _ \theta=0.001$ 时会放大 1000 倍梯度。`GBPO` 在 $A _ i < 0$ 时将分母切为 $\max(\pi _ {\theta _ {\text{old}}}, 1 - \text{sg}(\pi _ \theta))$ ，把缩放系数平滑锁定在 $\frac{1}{1-\pi _ \theta} \approx 1.001$ ，实现全样本有界稳定训练。

</details>

---

### 第 4 题：【生成式搜索防幻觉】OneSearch 的 KHQE 如何根治把 `iPhone 15` 误生成为 `iPhone 16`？
**题目**：在电商搜索中直接套用普通 3 层 `RQ-VAE` 语义 ID 极易产生相邻型号幻觉。请从文本提纯、层次聚类约束、残差量化与后训练奖励四个环节详解 `OneSearch` 如何解决该问题，并说明为何不能把 5 层编码全部换成 `OPQ`？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
`OneSearch` 通过 **AC 自动机 50% 核心属性提权 → 前 3 层局部均衡 `RQ-Kmeans` 保类目树 → 后 2 层 `OPQ` 子空间切分锁单品型号 → `PARS` 10 倍相关性奖励硬兜底** 四道防线协同消除型号幻觉。

**得分要点**：
1. **源头降噪**：商家标题营销词冗余会淹没型号数字；`KHQE` 用 NER 构建 18 类核心属性词表，经 $O(n)$ AC 自动机抽取后按 $\boldsymbol{e} _ i^o = 0.5\boldsymbol{e} _ i + 0.5\bar{\boldsymbol{e}} _ {\text{kw}}$ 强制赋予品牌与型号 50% 表征权重。
2. **局部均衡 RQ + 残差 OPQ**：前 3 层 `RQ-Kmeans`（`4096→1024→512`）仅在 L3 施加均衡约束（若在 L1/L2 强行均衡会劈裂大类语义导致层次崩溃）；第 3 层残差保留了 `15` 与 `16` 代数及容量差异，切分为 2 个子向量做独立 `OPQ`（码本 256）精准隔离单品。
3. **为何不全用 `OPQ`**：`OPQ` 各子空间平行无序，缺乏从大类到细款式的树状递进关系，自回归解码失去条件收敛阶梯会导致检索性能大跌。
4. **奖励兜底**：`PARS` 三塔奖励分 $\text{RScore}$ 将相关性分 $S _ {\text{Rel}}$ 放大 10 倍权重，严惩跨型号越界候选。

</details>

---

### 第 5 题：【前缀补全与损失设计】OneSug 反比权重 rw_Delta 的梯度直觉与脏数据防护
**题目**：`OneSug` 在 `RWR` 混合 `DPO` 损失中令样本对权重 $rw _ \Delta = \frac{1.0}{r(x _ u, q _ w) - r(x _ u, q _ l)}$ （奖励分差越小权重反而越大）。请从梯度视角解释其设计动机，并指出在工业长尾噪声日志下该公式有何数值风险及工程防护手段？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
$rw _ \Delta$ 充当了**自适应难样本挖掘与动态逆温度系数**，将梯度预算聚焦于决定排位胜负的相邻层级细微转化差异；但分母趋零或低频误触会引发梯度爆炸与噪声过拟合，工程上需施加分母平滑截断、跨级采样与频次对数平滑。

**推导与防护要点**：
1. **梯度动机**：损失对隐式奖励差的导数正比于 $rw _ \Delta(1 - \sigma(rw _ \Delta \Delta\hat{r} _ \theta))$ 。悬殊对（如 `<下单, 随机负例>`）在 SFT 后已极易区分；真正影响下拉框前排 GMV 的是 `<下单, 点商品>` 或 `<点击, 曝光未点>` 等分差小的近似前缀词，增大其 $rw _ \Delta$ 可强化模型对高转化词的细粒度排序分辨力。
2. **风险与三项工程防护**：当 $r(q _ w) - r(q _ l) \to 0^+$ 时权重趋于无穷大。防护措施：(1) 截断平滑 $rw _ \Delta = \text{clip}\left(\frac{1}{r _ w - r _ l + \epsilon}, w _ {\min}, w _ {\max}\right)$ ；(2) 仅在严格跨业务等级的 9 类组合间造对，不在同等级内强行配对；(3) 借鉴对数频次平滑 $\ln(\text{Cnt}+10)$ 抑制单次曝光偶然点击噪声。

</details>

---

### 第 6 题：【生成式广告博弈论】EGA 为何不能忽略 IC/IR 单调性约束？详解分配与支付解耦
**题目**：为什么不能直接把广告主出价 $b _ i$ 拼进 Prompt 让黑盒大模型端到端生成广告并按出价比例扣费？请结合 Myerson 单参数机制设计定理，详解 `EGA` 如何通过「Token 级最大值竞价调制」与「自排除事后遗憾支付网络」保障 `IC` 与 `IR` 约束？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
根据 Myerson 定理，单参数拍卖满足激励相容（`IC`，诚实出价 $b _ i=v _ i$ 最优）的充要条件是**分配概率关于出价单调不减**且**支付由临界价格包络积分决定**。黑盒网络吃出价特征无法保证分配单调性（可能低报反而获更高生成率），按自身出价比例扣费则会诱发全网压价博弈。`EGA` 通过显式单调分配调制与自排除拉格朗日支付网络解耦，在计入列表位置外部性的同时守住了经济学底线。

**机制拆解要点**：
1. **保障分配单调性**：解码主干不接触出价，仅在输出端用同码字广告**最大值聚合** $b(a^j) = \max _ {x \in a^j} b _ x$ （避免高价黑马在前层被低价均值稀释）经幂函数 $w = [b(a^j)]^\alpha + \beta$ （ $\alpha > 0$ ）乘性调制 Softmax，从数学结构上保证 $b _ i \uparrow \implies z _ i \uparrow$ ，且 $\beta$ 自然控制有机内容混排率。
2. **保障严格 `IR` 与近似 `IC`**：支付网络以 Sigmoid 输出折扣率 $\eta _ i \in (0, 1)$ 乘 $b _ i$ 得扣费 $p _ i = \eta _ i b _ i \le b _ i$ ，100% 满足 `IR`；输入端采用**剔除自身出价的自排除竞价矩阵** $\mathcal{B}^-$ 与排列感知 `pCTR`，训练端通过假出价采样计算经验事后遗憾 $\widehat{\text{rgt}} _ i$ 并用增广拉格朗日对偶法将其压向 0，逼近诚实出价纳什均衡。

</details>

---

### 第 7 题：【跨场景广告大模型设计】微信 GPR 万级异构长序列与 80ms 在线推理解码设计
**题目**：面对微信视频号、朋友圈、公众号多场景交织的 20,000 步用户历史序列、实时预算/地域定向过滤以及 100ms 延迟红线，请结合微信 `GPR` 说明如何从「输入表征 → 分层解码器解耦 → 动态束宽剪枝」三层设计将在线延迟压进 80ms？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：
核心在于**避免自回归生成每一步都与两万步原序列做交叉注意力**，并**将业务定向过滤与商业价值剪枝前置到逐层 `Trie` 解码内部**。

**三层系统设计脉络**：
1. **统一输入与防坍缩量化**：用 `U/E/O/I` 四类异构 Token 串联跨场景轨迹（`E-Token` 注入即时场景与时空特征），配合 `RQ-Kmeans+`（残差聚类初始化 + 编码器输入残差跳连）将码本利用率提至 92%。
2. **`HHD` 三层解耦主干**：(1) `HSD` 意图层基于改进 `HSTU` 与 **Hybrid Attention Mask**（`U/O/E` 双向交互、`I` 因果掩码）及异构独立归一化，每次请求仅对长序列前向提取一次意图；(2) `PTD` 生成层仅用 $K=4$ 个 `Thinking Tokens` 浓缩信号并经条件扩散去噪精炼，在极短向量上自回归吐出广告 ID，彻底与两万步长度脱钩；(3) `HTE` 逐层预估前缀期望 `eCPM` 价值 $v^l$ 。
3. **80ms 在线解码加速**：解码前按实时预算余额与用户地域/年龄位图动态裁剪出个性化合法 `Trie` 树（有效候选率从 40% 升至 95%），再按 $B _ {\text{next}}(a^l) = \max\left(B _ {\text{min}}, B _ {\text{base}}\exp((v^l - \bar{v})/\tau)\right)$ 动态伸缩束宽，算力向高 `eCPM` 分支集中、低价值分支提前剪枝，端到端耗时稳控在 80ms。

</details>

---

> ⬅️ 上一章：[第 20 章：突破推荐算力天花板 —— Meta HSTU、GenRank/MTGR 与硬件感知统一架构](./第20章-推荐ScalingLaw-HSTU与MTGR与统一架构.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 22 章：前沿双翼 —— 协同语义对齐、显式推理推荐（OneRec-Think）与扩散推荐](./第22章-协同语义对齐显式推理OneRec-Think与扩散推荐.md)
