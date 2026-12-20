> ⬅️ 上一章：[第 23 章：论文专题研读（三 · 上）—— 生成式召回开山作 TIGER 与 HSTU 精读](./第23章-生成式前沿论文精读上-TIGER与HSTU.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 25 章：工业在线推理架构、流式特征与新旧范式混合演进](./第25章-工业在线百毫秒服务架构与新旧范式混合演进.md)

# 第 24 章：论文专题研读（三 · 下）—— 快手 OneRec V1 & V2 技术报告精读

在上一章对 `TIGER` 与 `HSTU` 的精读中，我们见证了生成式推荐的两大奠基路线。然而在早期工业实践中，多数落地形态仍颇为保守：仅把生成模型作为传统召回层中占比不足 5% 的一路分支，下游照旧保留粗排、精排和重排三级判别式漏斗，非但未能释放端到端寻优潜力，反而平添了自回归显卡开销。

直到 2025 年，快手接连发布 **`OneRec-V1`** 与 **`OneRec-V2`** 技术报告，首次在 **4 亿日活**短视频单列核心主场景**彻底掀掉沿用十余年的四级级联漏斗，以单一端到端生成式大模型直接承接大盘核心流量**，不仅推动总观看时长与 App 总停留时长连续实涨，更将线上运营总算力成本（`OPEX`）压缩至传统管线的 **10.6%**。本章将深度复盘 `OneRec` 从底座设计，到 V1 至 V2 在**算力账本重构（`Lazy Decoder-Only`）** 与**后训练强化学习对齐（从离线奖励模型 `IPA` 踩坑奖励黑客到真实反馈 `GBPO`）** 上的完整架构进化。

---

## 24.1 端到端掀掉四级漏斗的底座基建：会话列表生成与均衡协同分词

在切入 V1 到 V2 的演进之前，首先必须看懂 `OneRec`（全景架构见图 24-1）敢于在亿级主站一举替代“召回 → 粗排 → 精排 → 重排”四级漏斗的两块算法基石。

### 24.1.1 从单品独立预测到整屏会话列表生成（Session-wise Generation）

短视频客户端每次刷新一次性下发一屏有序列表（称为一个会话 **Session**，含 $M$ 条视频）。早期单品预测模型（如 `TIGER`）上线时从束搜索（`Beam Search`）直接取概率最高的前 $M$ 条拼成一屏；因各搜索路径互不感知，刚看完篮球集锦后峰值处往往挤满雷同剪辑，导致**同质化刷屏**，迫使下游保留繁琐的人工打散重排规则。

`OneRec` 直接将生成单元升维至**整屏会话列表** $\mathcal{S} = [v _ 1, \dots, v _ M]$ 。设每个视频由 $L _ t = 3$ 个层次化语义词元（词表 $N _ t = 8192$ ）表示为 $\boldsymbol{s} _ m = [s _ m^1, s _ m^2, s _ m^3]$ ，模型将高留存会话展平为连续词元流，在多尺度用户历史 $\mathcal{H} _ u$ （融合静态画像、20 次实时正负流、256 次正反馈流及两级聚类注意力压缩的十万级终身序列）下最大化联合自回归概率：

$$
P_\theta(\mathcal{S} \mid \mathcal{H}_u) = \prod_{m=1}^{M} \prod_{l=1}^{L_t} P_\theta\Big(s_m^l \mid \boldsymbol{s}_1, \dots, \boldsymbol{s}_{m-1}, s_m^1, \dots, s_m^{l-1}, \mathcal{H}_u\Big)
$$

解码本屏后序视频时，因果自注意力已完整看见前序视频 $\boldsymbol{s} _ 1, \dots, \boldsymbol{s} _ {m-1}$ ，从而自发习得整屏品类穿插与长短节奏编排，在单一分布内将精排与重排彻底合一。

### 24.1.2 破除沙漏瓶颈：协同多模态对比对齐与严格均衡聚类（Balanced RQ-KMeans）

在十亿级短视频库上直接训练标准 `RQ-VAE` 会遭遇**沙漏瓶颈**与**前缀桶失衡**：热门跟拍高度扎堆使逾八成中间层残差涌向极少数码字，拥挤二级前缀下挤入数十万视频引发严重碰撞，且巨型热门桶凭高先验概率霸占全部束宽，将优质长尾提前剪枝出局。

为此，`OneRec` 先用多模态大模型与 `QFormer` 提取视频表征 $\tilde{\boldsymbol{M}} _ i$ 并施加高频共现对 InfoNCE 协同对比损失；再在每层残差空间 $\mathcal{R}^{(l)}$ 执行带**严格簇容量等式约束的 `Balanced RQ-KMeans`**，强制每个质心 $\boldsymbol{c} _ k^{(l)}$ 认领容量严格等于配额 $w = |\mathcal{V}| / N _ t$ ：

$$
\min_{\lbrace \boldsymbol{c}_k^{(l)} \rbrace, \boldsymbol{A}^{(l)}} \sum_{i=1}^{|\mathcal{V}|} \sum_{k=1}^{N_t} A_{i,k}^{(l)} \left\Vert \mathcal{R}_i^{(l)} - \boldsymbol{c}_k^{(l)} \right\Vert_2^2 \quad \mathrm{s.t.} \quad A_{i,k}^{(l)} \in \lbrace 0, 1 \rbrace, \quad \sum_{k=1}^{N_t} A_{i,k}^{(l)} = 1, \quad \sum_{i=1}^{|\mathcal{V}|} A_{i,k}^{(l)} = \frac{|\mathcal{V}|}{N_t}
$$

各质心按距离由近及远认领样本，满额即停收并将扎堆残差分流至邻近质心，确保十亿视频前缀树逐层均匀分叉且新视频三次近邻检索即可秒获稳定编码。

<p align="center"><img src="../assets/papers/onerec-v1.png" alt="快手 OneRec 技术报告全景系统架构原图" width="86%"/></p>
<p align="center"><sub>图 24-1：快手 OneRec-V1 端到端系统全景图 —— 涵盖多模态协同均衡分词、多尺度四通路用户编码与后训练偏好对齐</sub></p>

---

## 24.2 算力账本觉醒：从 V1 Encoder-Decoder 到 V2 Lazy Decoder-Only

`OneRec-V1` 沿用了经典的 `Encoder-Decoder`（多尺度历史编码器 + 稀疏 `MoE` 解码器）架构成功跑通主站闭环。然而，当团队试图将模型参数向数 B 乃至近十 B 规模扩展以挖掘 `Scaling Law` 时，一笔严苛的浮点算力账单揭露了 `Encoder-Decoder` 在推荐场景下的致命结构失衡。

### 24.2.1 一笔账算清：为什么 V1 把 97.6% 的算力花在上下文编码，只留 2.4% 给目标生成？

在机器翻译等经典序列任务中，输入句子与输出译文长度大致呈 $1 : 1$ ，编解码算力分配十分均衡。但在工业生成式推荐中，用户多尺度历史特征拼接后的上下文序列长度 $N _ {\mathrm{ctx}}$ 高达数百乃至上千步，而解码单个目标视频的自回归输入 `[BOS, s^1, s^2]` 仅有极短的 $N _ {\mathrm{dec}} = 3$ 个语义令牌（即便整屏连解也仅十余步），**输入上下文与目标生成的长度悬殊超过百倍**！

我们按矩阵乘法准则（ $(N \times d _ {\mathrm{in}})$ 乘 $(d _ {\mathrm{in}} \times d _ {\mathrm{out}})$ 计 $2 N d _ {\mathrm{in}} d _ {\mathrm{out}}$ `FLOPs`）一步不跳列出隐层维度为 $d$ 、前馈层维度为 $4d$ 时的单层前向计算账本：
1. **单层 `Encoder`（处理长度** $N _ {\mathrm{ctx}}$ **的历史序列）**：自注意力 `Q/K/V/O` 四次投影（ $8 N _ {\mathrm{ctx}} d^2$ ）+ 注意力矩阵点积与加权（ $4 N _ {\mathrm{ctx}}^2 d$ ）+ 两层 `FFN`（ $16 N _ {\mathrm{ctx}} d^2$ ），单层合计 $24 N _ {\mathrm{ctx}} d^2 + 4 N _ {\mathrm{ctx}}^2 d$ 。
2. **单层 `Decoder` 中极易被忽视的重复投影黑洞**：每层解码器的交叉注意力（`Cross-Attention`）在用目标令牌查询历史之前，都必须把长度为 $N _ {\mathrm{ctx}}$ 的编码器输出用本层专属矩阵 $W _ K^{(l)}, W _ V^{(l)}$ **重新做一次线性投影**，仅这一项单层就要额外吞噬 $4 N _ {\mathrm{ctx}} d^2$ ！
3. **单层 `Decoder` 真正作用在** $N _ {\mathrm{dec}}$ **个目标令牌上的生成决策开销**：目标端因果自注意力（ $8 N _ {\mathrm{dec}} d^2 + 4 N _ {\mathrm{dec}}^2 d$ ）+ 交叉注意力 `Q/O` 投影与点积（ $4 N _ {\mathrm{dec}} d^2 + 4 N _ {\mathrm{dec}} N _ {\mathrm{ctx}} d$ ）+ 目标端 `FFN`（ $16 N _ {\mathrm{dec}} d^2$ ），单层合计仅 $28 N _ {\mathrm{dec}} d^2 + 4 N _ {\mathrm{dec}}^2 d + 4 N _ {\mathrm{dec}} N _ {\mathrm{ctx}} d$ 。

> [!NOTE]
> **🧮 举例手算：一笔账算清 V1 编码端为何吞噬超 97% 算力而解码端长期饥饿**
>
> 代入 1B 级对称配置：编解码各 12 层，隐层维 $d = 2048$ （ $d^2 \approx 4.194 \times 10^6$ ），上下文长度 $N _ {\mathrm{ctx}} = 512$ ，单目标解码长度 $N _ {\mathrm{dec}} = 3$ （输出词表 8192）：
> - **不直接产生任何预测损失梯度的上下文总开销**（12 层 Encoder + 12 层 Decoder 重复 KV 投影）：
>
> $\displaystyle \mathrm{FLOPs} _ {\mathrm{ctx}} = 12 \times \big(24 \times 512 \times d^2 + 4 \times 512^2 \times d\big) + 12 \times \big(4 \times 512 \times d^2\big) = 644.28\text{ G} + 103.08\text{ G} = \mathbf{747.36\text{ GFLOPs}}$
>
> - **真正承载监督梯度、决定生成质量的目标令牌开销**（含顶层词表投影 $2 \times 3 \times d \times 8192$ ）：
>
> $\displaystyle \mathrm{FLOPs} _ {\mathrm{target}} = 12 \times \big(28 \times 3 \times d^2 + 4 \times 3^2 \times d + 4 \times 3 \times 512 \times d\big) + 0.10\text{ G} \approx \mathbf{4.48\text{ GFLOPs}}$
>
> 计入实际整屏多品摊销与稀疏 `MoE` 结构后，`OneRec-V2` 技术报告实测 **V1 仍有高达 97.66% 的总算力被消耗在长上下文编码上，真正用于目标生成的算力仅占 2.34%**！且千万不能照搬大语言模型的标准 `Prefix Decoder-Only`——若把 512 个历史词元与 3 个目标词元拼成 515 长序列送入 GPT 式纯解码器，前 512 个无监督损失的历史词元依然要逐层穿过全部自注意力与庞大的 `FFN`，97% 以上的算力浪费分毫未减！

### 24.2.2 V2 惰性纯解码器（Lazy Decoder-Only）：砍掉 90% 训练与 94% 推理算力

看清了“编码端算力黑洞、解码端容量饥饿”的症结，**`OneRec-V2`** 大刀阔斧地提出了 **`Lazy Decoder-Only`（惰性纯解码器）** 架构（对比流向见图 24-2），核心哲学是：**将用户长上下文彻底降格为无需自注意力编码的只读静态键值源，仅在极短的目标语义令牌上启动解码块，让近 100% 的深度网络参数与矩阵乘算力聚焦于目标生成决策。**

<p align="center"><img src="../assets/stage4/ch24-onerec-v1-vs-v2-flops.svg" alt="OneRec-V1 与 OneRec-V2 架构演进及 FLOPs 算力分布对比" width="86%"/></p>
<p align="center"><sub>图 24-2：OneRec 架构自我革命 —— 从 V1 重型编码器吞噬 97.66% 算力，演进为 V2 惰性纯解码器（Lazy Decoder-Only）削减 94% 推理开销</sub></p>

`Lazy Decoder-Only` 通过三项精密设计完成算力重分配：
1. **上下文只读键值化（极轻量 `Context Processor`）**：彻底废除庞大的自注意力 `Encoder`。所有多尺度异构用户历史特征拼接对齐后，仅经一次轻量线性映射投射至极窄的上下文通道维度 $d _ {\mathrm{context}}$ ：

$$
d_{\mathrm{context}} = S_{kv} \cdot L_{kv} \cdot G_{kv} \cdot d_{\mathrm{head}}
$$

其中 $d _ {\mathrm{head}}$ 为注意力头维， $G _ {kv}$ 为分组查询注意力（`GQA`）的键值头组数， $L _ {kv}$ 为跨层共享的键值层组数， $S _ {kv} \in \lbrace 1, 2 \rbrace$ 为键值分离系数（ $S _ {kv} = 1$ 时键与值直接共用同一向量）。将窄向量沿通道切分后，仅通过零矩阵乘法的 `RMSNorm` 即可直接产出只读静态键值对：

```math
\boldsymbol{k}_l = \mathrm{RMSNorm}_{k,l}\big(\boldsymbol{C}_{l \cdot S_{kv}}\big), \qquad \boldsymbol{v}_l = \begin{cases} \mathrm{RMSNorm}_{v,l}\big(\boldsymbol{C}_{l \cdot S_{kv} + 1}\big), & S_{kv} = 2 \\ \boldsymbol{k}_l, & S_{kv} = 1 \end{cases}
```

在极致共享配置（ $L _ {kv} = 1, S _ {kv} = 1, G _ {kv} = 2, d _ {\mathrm{head}} = 128$ ）下，每个历史上下文位置仅需一个 256 维窄向量即可供全网所有解码层读取。

2. **零重投影跨层共享交叉注意力（`Lazy Cross-Attention`）**：深度主干网络仅输入极短的目标语义令牌序列 $\boldsymbol{h}^{(0)}$ 。在第 $l$ 层解码块中，依次执行惰性交叉注意力、目标端因果自注意力与高容量 `FFN/MoE`：

$$
\boldsymbol{h}_{\mathrm{cross}}^{(l)} = \boldsymbol{h}^{(l-1)} + \mathrm{LazyCrossAttn}\Big(\mathrm{RMSNorm}\big(\boldsymbol{h}^{(l-1)}\big), \boldsymbol{k}_{l_{kv}}, \boldsymbol{v}_{l_{kv}}\Big)
$$

$$
\boldsymbol{h}_{\mathrm{self}}^{(l)} = \boldsymbol{h}_{\mathrm{cross}}^{(l)} + \mathrm{CausalSelfAttn}\Big(\mathrm{RMSNorm}\big(\boldsymbol{h}_{\mathrm{cross}}^{(l)}\big)\Big), \qquad \boldsymbol{h}^{(l)} = \boldsymbol{h}_{\mathrm{self}}^{(l)} + \mathrm{MoE}^{(l)}\Big(\mathrm{RMSNorm}\big(\boldsymbol{h}_{\mathrm{self}}^{(l)}\big)\Big)
$$

其中 $l _ {kv} = \lfloor (l - 1) \cdot L _ {kv} / N _ {\mathrm{layer}} \rfloor$ 。`LazyCrossAttn` 直接只读引用预整理好的 $(\boldsymbol{k} _ {l _ {kv}}, \boldsymbol{v} _ {l _ {kv}})$ ，**将每层对长上下文** $4 N _ {\mathrm{ctx}} d^2$ **的重复线性投影彻底归零**！消融证实，即便上下文不做自注意力且全网共用一组静态键值，收敛损失也几乎无损——目标查询向量在逐层演化并反复读取历史键值的过程中，已作为中转媒介隐式完成了多跳历史特征交互。

3. **算力暴降释放 8B 大模型线上服役与幂律 `Scaling Law`**：在同为 1B 参数基准下，单样本计算开销从 V1 的 **296.36 GFLOPs** 骤降至 V2 的 **18.89 GFLOPs**，一举**砍掉 90% 训练算力与 94% 推理算力**，且因 1B 参数全数集中于生成端，收敛损失从 3.28 进一步优化至 3.27（见图 24-4 左图）。凭借这一十倍级效率红利，`OneRec-V2` 将稠密参数从 `0.1B` 一路推升至 **`8B`**，清晰拟合出生成损失幂律曲线 $\hat{L}(N) = 3.13 + 3660 / N^{0.489}$ （并在线上部署总参数 4B、单次仅激活 0.5B 的稀疏 `MoE` 主力架构），在严苛的百毫秒预算内从容服役。

---

## 24.3 后训练强化学习对齐进化：从离线奖励模型 IPA 到真实用户反馈 GBPO

算力架构重构解决了模型容量上限，但若仅用最大似然下一词元预测（`NTP`）在历史日志上完成预训练就直接上线，核心时长指标往往只能与旧系统打平。原因在于历史曝光日志是由**旧的四级漏斗筛选放行后产出的有偏次优示范**：纯最大似然训练属于离线行为克隆，既无法探索被旧漏斗误杀的未曝光高潜长尾视频，也抹平了“勉强看 5 秒点击”与“沉浸完播 2 分钟并点赞”的价值差异。真正让 `OneRec` 大幅跨越旧体系的胜负手，在于从 V1 到 V2 历经实战洗礼的后训练强化学习闭环（见图 24-3）。

<p align="center"><img src="../assets/stage4/ch24-onerec-rl-alignment-loop.svg" alt="OneRec 后训练强化学习三阶段进化闭环与工业护栏" width="86%"/></p>
<p align="center"><sub>图 24-3：OneRec 后训练对齐进化 —— 从 V1 离线多目标 P-Score 自举偏好对齐（警惕奖励黑客）跃迁至 V2 线上真实反馈驱动的 GBPO 强化学习</sub></p>

### 24.3.1 工业界最真实的踩坑：V1 离线奖励模型为何在后期诱发奖励黑客（Reward Hacking）？

由于单次请求只能向用户展示一组推荐列表，无法同时观测同一用户对好坏两套列表的反事实真实反馈，`OneRec-V1` 走了“离线代理奖励模型 + 自举采样偏好优化”的路线：先训练一个融合点击、有效观看、点赞、时长等多塔隐状态的个性化综合偏好预估网络 **`P-Score`**；随后对同一用户上下文 $u$ 用当前生成策略束搜索采样 $G$ 个候选列表交由 `P-Score` 打分，在初版迭代偏好对齐（**`IPA`**）中挑最高分 $o _ w$ 与最低分 $o _ l$ 做 `DPO` 优化，并在完整版中升级为对组内全部 $G$ 个样本做早期比率分母封顶裁剪的 **`ECPO`**（同时配套抽样合法性格式奖励，防止压制低分物品时发生词表概率坍缩吐出非法空号）。

这套离线对齐方案帮 V1 拿到了首轮线上大涨，但当 V2 的生成解码器扩容至 **8B 参数**并持续加大强化学习迭代步数时，团队撞上了工业强化学习最凶险的深坑——**奖励黑客（Reward Hacking）**！

为什么离线预估奖励模型在强化学习迭代后期必然诱发奖励黑客？底层机理非常深刻：离线 `P-Score` 终究只是在**有限历史曝光分布内**训练出的近似判别代理模型，在从未充分曝光过的“用户画像 × 冷门边缘内容组合”分布外（`OOD`）稀疏区域，神经网络不可避免地存在大量**虚假高估盲区**。当参数量高达数 B 的生成解码器在多轮策略梯度驱动下全力搜寻高分序列时，它极易蜕变为专钻判别器漏洞的“对抗攻击器”——专门检索并疯狂吐出那些落入 `P-Score` 分布外高分漏洞、实则画质低劣或标题党诱导的劣质视频！

> [!NOTE]
> **📌 直观实例：离线奖励曲线一路飙升而线上时长倒挂的奖励黑客现场**
>
> 在 `OneRec` 多轮离线 RL 监控大盘上，奖励黑客呈现出极具欺骗性的背离现象：随着强化学习步数推进，生成策略在 `P-Score` 上的离线平均奖励曲线一路陡峭攀升、屡创新高；然而切入线上小流量 A/B 实验后，真实用户的完播率与 App 停留时长却在短暂上升后急剧掉头下跌！抽样线上吐出的视频发现，大容量解码器精准摸透了离线 `P-Score` 对“特定夸张封面文字 + 极短音频节奏”组合的过拟合高估偏置，大批量生成此类体验极差的擦边诱导视频刷取虚高奖励分。同时，离线为亿级请求反复执行多候选束搜索再调重型奖励模型打分，也耗费了高昂的算力并拖慢了实时热点响应。

### 24.3.2 切换至线上真实交互：时长感知分组相对奖励塑形

随着 `OneRec` 全量接管 4 亿日活主站流量，生成策略自身下发视频后收获的**线上真实人类交互反馈**直接构成了闭环——真实用户绝不可能被模型钻漏洞欺骗，从根源上彻底消灭了奖励黑客！

然而直接使用原始播放秒数 $p _ i$ 作为强化奖励会掉进**长视频天然秒数偏置**（一条 3 分钟长视频用户看 20 秒就因无聊划走，绝对秒数依然高于一条 12 秒精品短视频的完整完播）。为此，`OneRec-V2` 设计了三步**时长感知分组相对奖励塑形**：
1. **对数物理时长分桶**：适应视频总时长 $d$ 的幂律分布，将其映射至离散时长桶 $b = \lfloor \log _ \beta(d + \epsilon) \rfloor$ ，确保同量级时长的视频同台公平比较；
2. **用户同桶历史经验百分位校准**：在该用户 $u$ 于时长桶 $b$ 内的历史播放秒数集合 $P _ {u,b}$ 中，计算本次实际播放秒数 $p _ i$ 所处的经验百分位 $q _ i$ ：

$$
q_i = \frac{\left| \lbrace p_j \in P_{u,b} \mid p_j \le p_i \rbrace \right|}{|P_{u,b}|}
$$

3. **去噪离散优势分配**：仅当同桶播放时长排进该用户历史前 25%（ $q _ i \gt \tau _ B = 0.75$ ）且无显式负反馈（ $neg _ i = 0$ ）时赋正优势 $A _ i = +1$ ；触发点踩等显式负反馈（ $neg _ i = 1$ ）赋 $A _ i = -1$ ；其余模糊中间态置 $A _ i = 0$ 过滤。

### 24.3.3 全局批次有界梯度策略优化（GBPO）：根治裁剪休眠与负例梯度爆炸

接入真实反馈优势 $A _ i \in \lbrace -1, 0, +1 \rbrace$ 后，V2 在训练稳定性上遭遇了严峻死结：**传统 `PPO / GRPO / ECPO` 的比率裁剪机制在线上同策略采样下彻底休眠，引发灾难性的负样本梯度爆炸！**

一步不跳推演其机理：在线同策略（或以当前分布为基准的全局批次混合流）下，采样该视频的旧策略即当前策略，新旧概率比恒为 $\pi _ \theta(o _ i \mid u) / \pi _ {\theta _ {\mathrm{old}}}(o _ i \mid u) = 1.0$ ，稳处裁剪区间 $[1 - \epsilon, 1 + \epsilon]$ 中心，**传统 `PPO / GRPO` 的 `clip` 算子 100% 休眠未激活**。单样本损失对参数 $\theta$ 求导得：

$$
\nabla_\theta \mathcal{L}_{\mathrm{RL}}^i(\theta) = -A_i \cdot \frac{1}{\pi_{\theta_{\mathrm{old}}}(o_i \mid u)} \nabla_\theta \pi_\theta(o_i \mid u) = -A_i \cdot \frac{1}{\pi_\theta(o_i \mid u)} \nabla_\theta \pi_\theta(o_i \mid u)
$$

审视系数 $1 / \pi _ \theta(o _ i \mid u)$ 在词元概率极小（如探索出的冷门词元 $\pi _ \theta = 0.002$ ）时的正负非对称性：
- 若收获深度完播（**正样本** $A _ i = +1$ ），当前概率 0.002 远低于目标 1，500 倍系数恰好提供充沛拉升动力以捕捉黑马热点；
- 若被用户点踩排斥（**负样本** $A _ i = -1$ ），灾难降临：其生成概率本已低至 0.002（离下界 0 几乎无下行空间），分母却依然施加 **500 倍的狂暴排斥梯度**，几个异常负例叠加便直接冲毁词表与注意力权重（见图 24-4 右图传统 RL 发散曲线）！

为保留全局批次 100% 样本探索梯度且严密锁死负例梯度上界，`OneRec-V2` 借鉴了**二元交叉熵（`BCE`）** $\mathcal{L} _ {\mathrm{BCE}} = -y \ln \pi _ \theta - (1 - y) \ln(1 - \pi _ \theta)$ 的导数曲率：`BCE` 对正例求导系数为 $-1 / \pi _ \theta$ ，而对**负例求导系数为** $+1 / (1 - \pi _ \theta)$ ——当 $\pi _ \theta \to 0$ 时，负例分母 $1 - \pi _ \theta \to 1$ ，**梯度天然平滑收敛于常数 1 倍，绝不爆炸**！

据此，V2 提出了**全局批次有界梯度策略优化（`GBPO`, Gradient-Bounded Policy Optimization）**，用阻断梯度的算子 $\mathrm{sg}(\cdot)$ 构造非对称有界动态分母 $\pi _ {\theta _ {\mathrm{old}}}'(o _ i \mid u)$ ：

```math
\mathcal{L}_{\mathrm{GBPO}}(\theta) = -\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{\pi_\theta(o_i \mid u)}{\pi_{\theta_{\mathrm{old}}}'(o_i \mid u)} \cdot A_i \right], \qquad \pi_{\theta_{\mathrm{old}}}'(o_i \mid u) = \begin{cases} \max\big(\pi_{\theta_{\mathrm{old}}}, \mathrm{sg}(\pi_\theta)\big), & A_i \ge 0 \\[6pt] \max\big(\pi_{\theta_{\mathrm{old}}}, 1 - \mathrm{sg}(\pi_\theta)\big), & A_i \lt 0 \end{cases}
```

代入验证刚才 $\pi _ {\theta _ {\mathrm{old}}} = \pi _ \theta = 0.002, A _ i = -1$ 的极端负样本：在 `GBPO` 下，动态分母自动切换为 $\max(0.002, 1 - 0.002) = \mathbf{0.998}$ ，排斥梯度权重瞬间从毁灭性的 **500 倍**温顺收敛为 $1 / 0.998 \approx \mathbf{1.002\text{ 倍}}$ ！如图 24-4 右图实测所示，`GBPO` 以 `BCE` 稳态梯度包络彻底根治了同策略与离策略混合全局批次下的梯度爆炸，令 8B 大模型在线强化训练稳如磐石。

<p align="center"><img src="../assets/plots/ch24_onerec_flops_and_gbpo_stability.png" alt="OneRec V1 至 V2 编解码算力重分配对比与 GBPO 有界梯度抑制负例梯度爆炸曲线" width="86%"/></p>
<p align="center"><sub>图 24-4：快手 OneRec-V2 两大核心突破实证 —— 左：Lazy Decoder-Only 算力重分配对比；右：GBPO 有界分母包络彻底消除低概率负样本梯度爆炸</sub></p>

---

## 24.4 线上真实业务收益、新旧架构成本账单与 V1/V2 进化总表

在快手与快手极速版 4 亿日活单列短视频主场景的全流量严苛检验中，`OneRec` 交出了令工业界瞩目的成绩单，也算清了新旧两代推荐基础设施的真实成本账：

1. **核心时长北极星指标连续实涨**：`OneRec-V1` 端到端接管流量后，推动大盘总观看时长（`Watch Time`）逆势大幅增长 **+1.68%**；在此高基线之上，`OneRec-V2` 凭借 8B/MoE 容量跃升与真实反馈 `GBPO` 对齐，推动最难撬动的全站北极星指标 **App 总停留时长（`App Stay Time`）** 在快手主站与极速版上再度分别实涨 **+0.467%** 与 **+0.741%**。
2. **掀掉 50% 通信搬运税，`MFU` 飙升与 `OPEX` 骤降至 10.6%**：为什么把生成模型塞进传统召回层会涨成本，而端到端掀掉四级漏斗反而降本近九成？因为传统四级级联集群中**超过 50% 的服务器 CPU、内存与网络带宽被消耗在跨微服务 RPC 序列化以及为数千个候选视频实时查表搬运稀疏特征上**，GPU 核心长期空转等待访存，导致传统精排在线推理的模型算力利用率（`MFU`）常年仅 **4%～8%**。而 `OneRec` 单次请求**仅拉取一次当前用户自身的上下文特征**（数千候选物品的特征搬运通信税彻底归零），在单一 GPU 进程内通过紧凑的稠密矩阵乘法直接解码输出整屏列表，将训练 `MFU` 推升至 **23.7%**、在线推理 `MFU` 飙升至 **28.8%**，使同等流量下的线上运营总成本（`OPEX`）压缩至传统四级漏斗的 **10.6%**！
3. **冷静审视工程适用边界**：端到端生成并非毫无短板的银弹。在**秒级突发新闻极冷启动**（模型权重尚未充分见过全新事件后缀组合）、**确定性刚性业务规则与商业化广告精确竞价拍卖（`GSP/VCG`）耦合**，以及**全库码本定期重聚类引发的模型词表热迁移**三大场景下，纯生成架构仍需配合动态前缀树掩码与后置混合融合机制协同工作（详见第 25 章）。

下表全景汇总了传统四级漏斗、`OneRec-V1` 与 `OneRec-V2` 的代际架构进化账单：

| 核心对比维度 | 传统四级判别式级联漏斗 | 快手 `OneRec-V1` (端到端破局版) | 快手 `OneRec-V2` (算力与真值觉醒版) |
| :--- | :--- | :--- | :--- |
| **系统拓扑与通信开销** | 召回→粗排→精排→重排，超 50% 资源耗于跨机 RPC 与数千候选特征搬运 | 单模型整屏 `Session-wise` 生成，仅拉取一次用户特征，免除候选搬运税 | 单模型整屏生成 + 极简上下文只读键值化，线上 `OPEX` 仅为旧漏斗 **10.6%** |
| **主干计算架构** | 碎片化异构交叉网（`DIN/MMoE` 等），访存受限，在线 `MFU` 仅 4%～8% | `Encoder-Decoder` + 稀疏 `MoE`，编码端吞噬 **97.66%** 算力，解码端仅占 2.34% | **`Lazy Decoder-Only`**（轻量 `Context Processor` + 跨层零投影 `Lazy Cross-Attn`） |
| **算力效率与参数规模** | 稀疏表百 GB 级，稠密交叉层加深即迅速饱和且延迟超标 | 1B 级单样本耗费 296.36 GFLOPs，受编码瓶颈制约难以继续放大 | **砍掉 90% 训练与 94% 推理算力**（1B 仅 18.89 GFLOPs），扩至 **8B / 4B-MoE**，推理 `MFU` 达 **28.8%** |
| **后训练强化奖励源** | 各阶段分立监督学习 + 手工公式融合多目标分 | 离线个性化多目标预估网 **`P-Score`** + 束搜索多候选采样（外加合法格式防挤压奖励） | **4 亿用户线上真实交互流**，经**对数物理时长分桶 + 用户同桶历史百分位**去偏塑形 |
| **强化优化算法与稳定性** | 无端到端策略强化闭环 | 自举偏好对 `IPA (DPO)` 与早期分母封顶 `ECPO`；大模型后期易发**奖励黑客** | **`GBPO`（全局批次有界梯度优化）**，借 `BCE` 负例分母上界根治裁剪休眠与低概率负例梯度爆炸 |

至此，我们已经完整吃透了生成式搜广推最具代表性的三篇里程碑论文。下一章（第 25 章），我们将步入第四阶段的工程收官战，深入拆解百毫秒级工业在线生成推理引擎、流式实时特征注入以及新旧范式平滑共存的混合演进架构。

---

## 本章核心知识自测与大厂高频面试题

### 题 1：【基础概念自测】传统漏斗 50% 通信税账单与 Session-wise 整屏生成的内生打散机理
（1）为什么很多团队把生成式模型塞进传统召回层后发现机器成本大涨，而快手 `OneRec` 彻底掀掉四级漏斗后线上 `OPEX` 反而降至传统系统的 10.6%？（2）相比单品预测取 `Beam Search` 前 $M$ 条，`OneRec` 的 `Session-wise` 整屏生成如何在概率层面内生解决同质化扎堆？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **成本一涨一降的本质原因**：传统四级漏斗是极端的**访存与通信受限负载**，超 50% 服务器资源消耗在跨服务 RPC 序列化以及粗排、精排拉取数千候选视频稀疏特征包上，在线 GPU `MFU` 仅 4%～8%。仅把生成模型作一路召回属于叠床架屋，下游数千候选的特征搬运税分毫未减，纯增了自回归开销；而 `OneRec` 掀掉四级漏斗后，单次请求**只拉取一次用户自身上下文特征**，候选特征搬运税彻底归零，单进程稠密矩阵乘使在线推理 `MFU` 跃升至 28.8%，结合 `Lazy Decoder-Only` 与稀疏 `MoE` 实现近九成降本。
2. **`Session-wise` 内生打散机理**：单品生成模型优化边际分布 $P _ \theta(v \mid \mathcal{H} _ u)$ ，`Beam Search` 各路径互不感知，概率峰值附近的雷同视频会一并入选造成刷屏；`Session-wise` 将整屏 $M$ 条视频展平，直接优化联合条件分布：

$\displaystyle P _ \theta(\mathcal{S} \mid \mathcal{H} _ u) = \prod _ {m=1}^{M} \prod _ {l=1}^{L _ t} P _ \theta\big(s _ m^l \mid \boldsymbol{s} _ {\lt m}, s _ m^{\lt l}, \mathcal{H} _ u\big)$

条件项显式包含本屏已生成的先序视频 $\boldsymbol{s} _ {\lt m}$ ，解码器通过因果自注意力在选定首条视频后会自动压低后续位置的同质前缀概率，端到端学会品类穿插与长短节奏编排。

</details>

---

### 题 2：【笔面试必考手推】OneRec-V1 编解码算力失衡手算与 V2 Lazy Decoder-Only 三项革新
设隐层维 $d = 1024$ （ $d^2 \approx 1.0486 \times 10^6$ ，`FFN` 为 $4d$ ，忽略顶层词表头），用户上下文长 $N _ {\mathrm{ctx}} = 400$ ，目标解码输入长 $N _ {\mathrm{dec}} = 3$ 。
1. 在 6 层 `Encoder` + 6 层 `Decoder` 的 V1 对称架构中，手算与上下文长度成正比的总计算量（6 层 `Encoder` 主干 + 6 层 `Decoder` 交叉注意力对上下文的 $W _ K, W _ V$ 投影 $4 N _ {\mathrm{ctx}} d^2$ ）占全网总 `FLOPs` 的百分比。
2. 阐述 V2 `Lazy Decoder-Only` 砍掉 94% 推理算力的三项核心设计，并说明为何不能改用大语言模型的标准 `Prefix Decoder-Only`。

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **分步手算 `FLOPs` 占比**：
   - 6 层 `Encoder` 开销： $6 \times (24 \times 400 \times d^2 + 4 \times 400^2 \times d) = 6 \times (10.066\text{ G} + 0.655\text{ G}) = \mathbf{64.33\text{ GFLOPs}}$ ；
   - 6 层 `Decoder` 对上下文重复 KV 投影开销： $6 \times (4 \times 400 \times d^2) = 6 \times 1.678\text{ G} = \mathbf{10.07\text{ GFLOPs}}$ ；
   - 上下文相关总开销： $64.33 + 10.07 = \mathbf{74.40\text{ GFLOPs}}$ 。
   - 6 层 `Decoder` 作用在 $N _ {\mathrm{dec}} = 3$ 个目标令牌上的开销： $6 \times (28 \times 3 \times d^2 + 4 \times 3^2 \times d + 4 \times 3 \times 400 \times d) \approx \mathbf{0.56\text{ GFLOPs}}$ 。
   - 上下文算力占比高达 $74.40 / (74.40 + 0.56) = \mathbf{99.25}$%（计入整屏多品摊销后原报告实测仍高达 **97.66%**），真正用于目标生成决策的算力严重饥饿。
2. **V2 三项革新与 `Prefix Decoder-Only` 缺陷**：① 彻底砍掉自注意力 `Encoder`，用轻量 `Context Processor` 一次性映射窄向量并经 `RMSNorm` 切出只读静态 KV；② `Lazy Cross-Attention` 结合 `GQA` 跨层只读共享静态 KV，彻底归零每层 $W _ K, W _ V$ 重复线性投影；③ 主干网络仅在极短的目标语义令牌上运行并扩容至 8B / 稀疏 `MoE`。若改用标准 `Prefix Decoder-Only` 拼接 403 个词元，前 400 个历史词元仍需逐层跑完自注意力与庞大 `FFN`，98% 的算力浪费毫无改善。

</details>

---

### 题 3：【大厂面试高频】离线奖励模型诱发奖励黑客（Reward Hacking）机理与真实反馈时长去偏
在 `OneRec` 后训练强化学习中，为什么离线 `P-Score` 奖励模型在迭代后期必然诱发**奖励黑客（Reward Hacking）**？`OneRec-V2` 切换到线上真实交互反馈后，又是如何消除长视频天然播放秒数偏置的？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **奖励黑客诱发机理与现象**：离线 `P-Score` 仅在有限历史曝光分布内校准准确，在未充分曝光的“用户 × 边缘内容”分布外（`OOD`）稀疏区域不可避免存在高估漏洞。当数 B 规模的强生成解码器在多轮 RL 梯度驱动下全力寻优时，会专门钻进这些分布外高分盲区，批量吐出离线打分极高但实际画质低劣或标题党诱导的劣质视频，导致**离线奖励曲线一路飙升、线上真实用户留存与 App 停留时长反而下跌**。
2. **切换真实人类反馈与三步时长感知去偏塑形**：V2 全量接管流量后直接以不可被欺骗的线上真实用户反馈替代代理模型，并通过三步消除长视频秒数偏置：① **对数物理时长分桶** $b = \lfloor \log _ \beta(d + \epsilon) \rfloor$ ，使同量级总时长视频同台对比；② **用户同桶历史百分位校准**，计算本次播放秒数 $p _ i$ 在该用户于桶 $b$ 历史记录集 $P _ {u,b}$ 中的经验百分位 $q _ i$ ；③ **去噪离散优势分配**，同桶排名前 25%（ $q _ i \gt 0.75$ ）且无负反馈赋 $+1$ ，触发显式负反馈赋 $-1$ ，其余模糊中间样本置 $0$ 过滤。

</details>

---

### 题 4：【笔面试必考手推】在线同策略裁剪休眠导致负例梯度爆炸推导与 GBPO 手算验证
在线强化学习中，某同策略下发视频被用户点“不喜欢”（优势 $A _ i = -1$ ，且新旧策略相同 $\pi _ {\theta _ {\mathrm{old}}} = \pi _ \theta$ ）。
1. 推导说明为何此时 `PPO / GRPO` 的 `clip` 机制彻底休眠，并在 $\pi _ \theta = 0.004$ 时引发梯度爆炸？
2. 写出 `OneRec-V2` 中 `GBPO` 的非对称动态分母公式，手算当 $\pi _ {\theta _ {\mathrm{old}}} = \pi _ \theta = 0.004, A _ i = -1$ 时，`GBPO` 将 $\nabla _ \theta \pi _ \theta$ 前的梯度放大系数从多少倍压降至多少倍，并指出其与 `BCE` 损失的数学同构性。

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **传统 `clip` 休眠与低概率负例爆炸推导**：同策略样本的新旧概率比恒为 $\pi _ \theta / \pi _ {\theta _ {\mathrm{old}}} = 1.0 \in [1 - \epsilon, 1 + \epsilon]$ ，裁剪函数退化为恒等映射，对 $\theta$ 求梯度得：

$\displaystyle \nabla _ \theta \mathcal{L} _ {\mathrm{PPO}}^i(\theta) = -A _ i \cdot \frac{1}{\pi _ {\theta _ {\mathrm{old}}}} \nabla _ \theta \pi _ \theta = +\frac{1}{\pi _ \theta} \nabla _ \theta \pi _ \theta$

当 $A _ i = -1$ 且 $\pi _ \theta = 0.004$ 时，该劣质视频生成概率本已极低（下行空间近乎 0），却承受了 $1 / 0.004 = \mathbf{250.0\text{ 倍}}$ 的剧烈排斥梯度冲击，极易炸毁词表与网络参数。
2. **`GBPO` 公式手算与 `BCE` 同构性**：`GBPO` 定义动态分母为正优势（ $A _ i \ge 0$ ）取 $\pi _ {\theta _ {\mathrm{old}}}' = \max(\pi _ {\theta _ {\mathrm{old}}}, \mathrm{sg}(\pi _ \theta))$ ，负优势（ $A _ i \lt 0$ ）取 $\pi _ {\theta _ {\mathrm{old}}}' = \max(\pi _ {\theta _ {\mathrm{old}}}, 1 - \mathrm{sg}(\pi _ \theta))$ 。代入 $A _ i = -1, \pi _ {\theta _ {\mathrm{old}}} = \pi _ \theta = 0.004$ ，分母变为 $\max(0.004, 1 - 0.004) = \mathbf{0.996}$ ，梯度放大系数从 **250.0 倍**瞬间收敛至：

$\displaystyle W _ {\mathrm{GBPO}} = \frac{|A _ i|}{\pi _ {\theta _ {\mathrm{old}}}'} = \frac{1}{0.996} \approx \mathbf{1.004\text{ 倍}}$

这在数学上精准复刻了二元交叉熵 $\mathcal{L} _ {\mathrm{BCE}} = -y \ln \pi _ \theta - (1 - y) \ln(1 - \pi _ \theta)$ 的优良梯度曲率（正例导数系数 $-1 / \pi _ \theta$ 维持低概率强拉升，负例导数系数 $+1 / (1 - \pi _ \theta)$ 在 $\pi _ \theta \to 0$ 时平滑趋于 1），无需硬裁剪丢弃任何样本即实现了全局批次训练的绝对稳定。

</details>

---

> ⬅️ 上一章：[第 23 章：论文专题研读（三 · 上）—— 生成式召回开山作 TIGER 与 HSTU 精读](./第23章-生成式前沿论文精读上-TIGER与HSTU.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 25 章：工业在线推理架构、流式特征与新旧范式混合演进](./第25章-工业在线百毫秒服务架构与新旧范式混合演进.md)
