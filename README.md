# MAGTKD
Jie Li, Shifei Ding, Lili Guo, and Xuan Li, "Multi-modal Anchor Gated Transformer with Knowledge Distillation for Emotion Recognition in Conversation". (IJCAI 2025, Pytorch Code)

## Abstract
Emotion Recognition in Conversation (ERC) aims to detect the emotions of individual utterances within a conversation. Generating efficient and modality-specific representations for each utterance remains a significant challenge. Previous studies have proposed various models to integrate features extracted using different modality-specific encoders. However, they neglect the varying contributions of modalities to this task and introduce high complexity by aligning modalities at the frame level. To address these challenges, we propose the Multi-modal Anchor Gated Transformer with Knowledge Distillation (MAGTKD) for the ERC task. Specifically, prompt learning is employed to enhance textual modality representations, while knowledge distillation is utilized to strengthen representations of weaker modalities. Furthermore, we introduce a multi-modal anchor gated transformer to effectively integrate utterance-level representations across modalities. Extensive experiments on the IEMOCAP and MELD datasets demonstrate the effectiveness of knowledge distillation in enhancing modality representations and achieve state-of-the-art performance in emotion recognition. Our code is available at: https://github.com/JieLi-dd/MAGTKD.

<picture>
<img src="./src/Framework.jpg" width="700">
</picture>

## Requirements
The following pretrained models are used for feature extraction from the three modalities:
1. Text Modality: [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large)
2. Audio Modality: [data2vec-audio-base-960h](https://huggingface.co/facebook/data2vec-audio-base-960h)
3. Video Modality: [Videomae-base and](https://huggingface.co/MCG-NJU/videomae-base) and 
[Timesformer-base-finetuned-k400](https://huggingface.co/facebook/timesformer-base-finetuned-k400)

Python environment dependencies:
```
python==3.9.19
torch==1.13.1+cu116
torchvision==0.14.1+cu116   
torchaudio==0.13.1+cu116
transformers==4.27.2
```

## Clone

本仓库部分大文件通过 Git LFS 托管，克隆前请先安装 [Git LFS](https://git-lfs.github.com/)：

```bash
git lfs install
git clone https://github.com/debugmax/Emotion_Calculation.git
cd Emotion_Calculation
```

## Download Missing Model Weights

受 GitHub 单文件大小限制，`MELD/MELD/save_model/` 中部分一阶段模型权重未包含在仓库内。请从 ModelScope 下载后解压，并**合并**到该目录。

**下载地址**：[ModelScope - max2003/magtkd](https://www.modelscope.cn/models/max2003/magtkd/files)

**目标目录**：`MELD/MELD/save_model/`

**仓库中已包含**（无需重复下载）：

| 文件 | 说明 |
|------|------|
| `multimodal_fusion_best.bin` | 最优融合模型（Git LFS） |
| `checkpoint_config.json` | 最优训练/推理配置 |
| `multimodal_fusion_best.json` | 测试集预测结果（用于校验） |

**需从 ModelScope 下载并合并**：

| 文件 | 说明 |
|------|------|
| `text.bin` | 文本模态一阶段模型 |
| `audio.bin` | 音频模态一阶段模型 |
| `video.bin` | 视频模态一阶段模型 |
| `text_KD_audio.bin` | 文本→音频知识蒸馏模型 |
| `text_KD_video.bin` | 文本→视频知识蒸馏模型 |
| `fusion_head_best.bin` | 融合头权重（非 fixed 模式时使用，可选） |

**操作步骤**：

1. 打开 [ModelScope 模型文件页](https://www.modelscope.cn/models/max2003/magtkd/files)，下载压缩包或对应 `.bin` 文件；
2. 解压下载内容；
3. 将上述缺失文件复制到 `MELD/MELD/save_model/`，与仓库已有文件合并（**不要覆盖** `multimodal_fusion_best.bin`、`checkpoint_config.json`、`multimodal_fusion_best.json`）。

合并完成后，目录结构如下：

```
MELD/MELD/save_model/
├── text.bin                      # ModelScope 下载
├── audio.bin                     # ModelScope 下载
├── video.bin                     # ModelScope 下载
├── text_KD_audio.bin             # ModelScope 下载
├── text_KD_video.bin             # ModelScope 下载
├── fusion_head_best.bin          # ModelScope 下载（可选）
├── multimodal_fusion_best.bin    # 仓库已提供
├── checkpoint_config.json        # 仓库已提供
└── multimodal_fusion_best.json   # 仓库已提供
```

> **预训练模型**：`pretrained_model/` 目录（RoBERTa-large、data2vec、Timesformer 等）未上传至 GitHub，请按上方 Requirements 中的链接自行下载，放置到项目根目录 `pretrained_model/` 下。

## MELD Inference (Optimized)

本仓库包含 MELD 多模态融合优化代码。仅复现最优推理结果时，需确保已具备：

- `MELD/feature/first_stage_test_features.pkl`（仓库已包含）
- `MELD/MELD/save_model/multimodal_fusion_best.bin`（仓库已包含）

```bash
cd MELD
python inference.py \
  --checkpoint ./MELD/save_model/multimodal_fusion_best.bin \
  --config ./MELD/save_model/checkpoint_config.json \
  --split test
```

预期输出：`accuracy=67.05, f1=65.52`。详细实验说明见 [`MELD/EXPERIMENT_REPORT.md`](MELD/EXPERIMENT_REPORT.md)。


## Train and test
To train from scratch on the MELD dataset:
```
# 1. Extract text features
python text.py  

# 2. Extract audio features
python audio.py  

# 3. Extract raw video features
python video_feature_extract.py  

# 4. Process video features
python video.py  

# 5. Perform knowledge distillation (audio student, text teacher)
python KD.py --student audio --teacher text  

# 6. Perform knowledge distillation (video student, text teacher)
python KD.py --student video --teacher text  

# 7. Extract fused features from all modalities (first stage)
python extract_first_stage_features.py  

# 8. Perform multimodal fusion training and testing
python multimodel_fusion.py
```

大模型后训练技术演进｜精简讲稿

31 页对应口述稿，重点看每页的一段话即可。

01  大模型后训练技术演进
今天的核心问题是：为什么一个很强的数学模型不一定是一个很好的通用模型？我会从后训练的基本方法讲起，再介绍如何整合不同领域的能力，最后用 CAD 举一个工业例子。

02  大模型训练的阶段划分与目标
可以把流程分成四步：预训练学知识，SFT 学怎么回答，RL 通过反馈提升能力，OPD 用教师指导学生。最后一步不是必需的，实际模型也可以组合这些方法。

03  预训练：基础知识与语言建模能力
预训练就是让模型阅读大量文本和代码，不断预测下一个词。DeepSeek-V4 的预训练用了约 32 到 33 万亿个 token。得到的 Base Model 有基础能力，但还需要学习如何完成用户任务。

04  SFT：通过监督示范建立任务行为
SFT 像给模型看参考答案。这里有一道题和一份完整解法，模型学习如何按照这种方式回答。数据可以是数学解题、代码或者多轮对话。训练后的模型更适合接受用户指令。

05  SFT 数据的构建、扩展与组织
一道题可以产生多份正确解法。以 Nemotron-Cascade 为例，35 万道数学题扩展成 277 万条示范。不同领域的数据可以混合训练，也可以各自训练。题目数和示范数是两个概念。

06  RL / GRPO：在任务反馈中优化生成策略
RL 像让学生自己做题。模型针对同一个问题生成多个答案，再根据正确性给分。GRPO 比较这一组答案的奖励，鼓励高分的回答方式，让模型逐渐做得更好。

07  SFT 与 RL 样本结构的具体对照
SFT 需要参考解法，而 RL 可以只提供能判断正确与否的规则。例如数学检查答案，代码运行测试，Agent 检查任务是否完成。因此不用人为写出每一步正确操作。

08  RL 数据：任务定义、奖励机制与训练体量
小米的数学和指令专家各训练约 17.5 万条生成序列，软件工程约 15 万条。每题生成八个回答。联合训练和最终蒸馏采用 35:35:30 的领域配比。注意这些是训练序列，不是题目数。

09  多领域后训练的三种技术路线
真正的难点不是学会某一项技能，而是让多个专业技能在同一个模型中共存。三种路线分别是一起学、依次学、先各自学好再整合。

10  Mix RL：多领域联合强化学习
Mix RL 就是多科一起学。同一个模型同时回答数学、指令遵循和软件工程问题，每类问题使用自己的评分规则，然后统一更新模型。难点是不同领域可能相互影响，训练比例需要调整。

11  Cascade RL：分阶段领域强化学习
Cascade RL 就是一科一科学。先训练数学，再继承权重学习代码等领域。好处是每个阶段可单独优化，缺点是后学的能力可能影响先学的能力。图中的曲线只是示意。

12  真正的难点：多个专业能力如何共存？
三种路线并不是三种不同的 GRPO 算法，而是三种处理多领域矛盾的方式。Mix RL 要平衡多个目标，Cascade 要防止学了后面忘了前面。MOPD 则先把专业能力训好，再解决整合问题；冲突没有消失，而是换了发生位置。

13  OPD：在策略蒸馏的核心原理
OPD 是在策略蒸馏。传统蒸馏是老师先写答案，学生模仿；OPD 是学生先生成回答，老师在学生已经写出的内容上，给出下一步的概率建议。这样学生在自己实际遇到的情形中学习。

14  OPD：在学生轨迹上对齐 token 分布
看这个例子，学生已经写到 34。教师认为接下来写 0 的概率是 80%，学生只有 45%。蒸馏就是让学生的概率判断接近教师，而不是只看最终答案是否正确。图中数字是示意。

15  OPD 的数据流与实现方式
教师可以只告诉学生实际生成的那个 token 的概率，也可以给出最可能的若干 token，或全部词表的概率。小米尝试了前两种，DeepSeek-V4 使用全词表。给的信息越多，通常开销也越大。

16  MOPD：独立领域优化与统一能力蒸馏
这里分清两阶段：专家先各自进行 RL，全部训练好后冻结。MOPD 再让学生回答问题，由对应教师对学生的完整答案逐 Token 给出概率监督。最后只更新学生。

17  MOPD：多领域教师与训练资源组织
三组专家可以独立训练，各自使用合适的任务和奖励。训练学生时混合不同领域问题，再分发给对应专家。这样专业团队能并行研发，不过额外的教师推理和蒸馏也有成本。

18  更强的教师，不一定是更好的教师
一个反直觉结果是，更大的数学教师反而让学生表现下降。原因可能在于教师与学生习惯的解题路径差异太大。这也是小米选择共享 SFT 的理由之一：要考虑学生能否学得进去，而不只是教师有多强。

19  训练与推理：专家模型的使用方式
最后实际部署的只有统一学生模型，不需要把所有教师一起部署。不要和 MoE 混淆：MoE 是一个模型内部的专家网络，MOPD 是后训练时整合多个教师能力的方法。

20  2025–2026：主流模型后训练技术演进
这张表不用逐行读。重点是 2025 年末已经有混合 RL、级联 RL 和 MOPD 三种路线。之后 NVIDIA 和 DeepSeek 都引入或强化了 MOPD，说明能力整合越来越受到重视。

21  DeepSeek 与 Nemotron 的技术路线演进
值得注意的是，DeepSeek 把最终 Mix RL 替换成 MOPD，而 NVIDIA 在中间整合能力后继续 RL。这说明两者不必互斥：RL 可以获取新能力，蒸馏可以整合已有能力。

22  多领域能力整合的实验比较
小米把独立专家的提升当成 100%。MOPD 平均保留约 94%，Mix RL 约 88%，Cascade 约 78%。这里真正重要的是 MOPD 在各领域表现更均衡，而不是只让某一个领域分数变高。

23  MOPD 实验：原始基准成绩与公平性
这个实验控制了 SFT 起点和评测方式，结果支持 MOPD 整合效果更均衡。但没有严格对齐总训练成本，也没验证多个能力组合使用时是否更强。不能把这个结论过度推广。

24  工业价值：样本效率与研发流程的解耦
工业界更关心的不只是分数，而是迭代能不能更快。论文里 MOPD 整合阶段只需几万样本就能接近教师。多个团队也可以独立训练，最后统一整合。但前面专家训练的开销不能忽略，样本更少并不代表总算力更少。

25  8 卡 A100/A800：可开展的后训练规模
实验室只有八张卡也可以开展。公开案例中，4B 用五千条 RL 数据约十六小时，8B 用约九千条 SFT 和三千五百余条 RL 数据，报告约三十二小时。30B-A3B 已有四卡训练、四卡采样的跑通记录，但没披露完整时长。建议用 4B 验证流程、8B 做主实验，最后扩展到 30B。

26  8 卡 A100：4B / 8B MOPD 实验方案
八卡条件下，专家不需要同时训练：先用八卡训练数学，再用八卡训练指令专家；蒸馏时四卡做学生训练和采样，两个冻结教师各用两卡。每个专家先跑一百步，4B 预留半天到一天，8B 预留一天到两天。时间只是预算，先用二十步实测校准，显存不足可缩短序列或用 LoRA。

27  工业应用：参数化 CAD 智能生成
如何将这个思路用于工业？先不要急着讨论用哪种 RL，而要看任务能否验证。例如 CAD 可以执行建模程序、比较几何结果，因此它比单纯评价图片漂亮与否更适合可验证后训练。

28  FutureCAD：高保真参数化 CAD 生成框架
FutureCAD 是 ICML 2026 Spotlight 论文。它研究复杂的 CAD 生成，特别是如何让模型找到需要修改的边和面。数据包含约 14 万份 CAD 条目，其中约 2.8 万涉及高级操作。

29  FutureCAD：语言驱动的几何元素定位
比如要求给某条边做圆角。语言模型生成建模程序和几何查询，再由定位模块找到具体边，CAD 引擎执行。它还通过 SFT 和 RL 学习生成有效、准确的模型。

30  FutureCAD：训练策略与几何定位消融实验
这组结果不是因为单纯换了 RL 算法。CAD 任务能执行、能检查几何结果，而且配合定位工具，才让无效生成率从约 43% 降到约 1%。这不等于制造合格率。

31  总结：可验证的专业能力与可整合的通用模型
最后留给大家三个判断：专业能力能否用可靠反馈训练？多个领域是否能独立优化？最后能否整合到统一模型而不明显损失？CAD 案例说明，第一个问题往往需要专业工具和数据，而不仅是更大的模型。

