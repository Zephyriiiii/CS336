先给Evaluation下一个定义：given a fixed model, how "good" is it.

## how_to_think_about_evaluation
看起来评估是一个非常机械的过程，只需要写一个脚本然后输入给已有模型，拿到输出，对输出做一些处理。但实际上没有这么简单。
显然，没有一个适用于所有场景的evaluation，没有一个永远正确的evaluation。用什么来评估取决于你想要用这个评估来回答什么问题，即你的场景与目的是什么。下面有几种场景：
1. 用户或者公司针对他们的使用场景确定购买哪种模型或者plan
2. 科研人员需要在什么方面评估自己的模型
3. 模型开发者想要通过评估结果的反馈提升模型
...

可以为评估抽象出一个Framework：
1. 输入是什么？
2. 怎么调用Language Model
3. 怎么评估和处理这些输出
4. 怎么解释这些结果
针对每一个点又可以延伸出多个细分的问题。具体就不一一展开了，见下图。
![[Pasted image 20260329160613.png]]

## perplexity
perplexity：困惑度。一个语言模型是在token序列上的概率分布 $p(x)$。困惑度 $(1/p(D))^{(1/|D|)}$ 衡量了这个概率分布p对特定数据集的高概率分配程度。简单来说，困惑度（PPL）越低，说明模型回答的自信程度越高，预测越准。
对于一个数据集 $D = (x_1, x_2, ..., x_N)$，语言模型给出的概率为：
$$
\text{PPL}(D)=\left(\frac{1}{p(D)}\right)^{\frac{1}{N}}=\exp\left(-\frac{1}{N}\sum_{i=1}^N \log p(x_i|x_{<i})\right)
$$
从第一个等式来看，模型给整个序列的概率是 p(D)，如果模型给真实数据的概率越高就说明困惑度越低。从第二个等式来看， 括号里面的就是平均负对数似然（cross-entropy），困惑度 = exp(交叉熵)。
在预训练阶段，我们需要最小化PPL，标准做法是划分训练集和测试集。
现在更多的评估任务是针对特定的下游任务的，而不是单纯用PPL，PPL的粒度比较细，对每个token都有做比较。

----
下面会介绍多种benchmark，包括knowledge, instruction following, agent, pure reasoning, safety benchmarks.
## knowledge benchmarks

### Massive Multitask Language Understanding(MMLU)
2020年的一个benchmark，涵盖多个方向，包括数学、历史、法律等等，以多选题的形式出现。由学生在网上搜集。主要是测试知识而不是语言的理解能力。GPT3用它来评估（few-shot prompt）
![[Pasted image 20260329163154.png]]
可以看到只用了两个问答形式的prompt就能做出预测，这就是few-shot prompt.

### MMLU-Pro
2024年的benchmark，从MMLU里面删掉了一些noisy/trivial的问题，从4个选项变成了10个选项；用CoT来评估（给模型更多的机会）。

### Graduate-Level Google-Proof Q&A (GPQA)
2023年的benchmark，重点是极难的问题，PhD Level。MMLU只是互联网级别的问题。由多个PhD编写。整体的制作过程比较复杂，需要经过多轮专家评估修改。
![[Pasted image 20260329163840.png]]

### Humanity's Last Exam
2025年的benchmark，人类最后测试。一共有2500个问题，多模态，多主题，包括多选题和简答题。现在的[leaderborad](https://agi.safe.ai/)
这些问题仍然是有确定性答案的，因此还是只能覆盖一些方向。因为有很多问题都是开放性的，它无法评估这些问题。整体的评审过程也非常严格，经过了多轮的筛选。
![[Pasted image 20260329164236.png]]


## Instruction following benchmarks
Instruction following指的是只需要让模型跟随指令做任务，没有严格的限制，不像前面的做选择题一定要做对，给出严格的答案。挑战在于怎么评估一个开放问题。
### Chatbot Arena
2024的benchmark。非常经典，比如我们在用LLM的时候会跳出来两种回复问你更喜欢哪一种，基于这些打分对不同模型做排序。
### Instruction-Following Eval (IFEval)
2023年的benchmark。核心的思想是测试语言模型在特定约束下的能力。即需要遵循一系列的约束，看遵循的有多好。比如：
![[Pasted image 20260329165002.png]]
可以看到主要是对输出格式的一些限制。不难想到这个benchmark的优点在于最后模型输出的内容我们可以自动验证是否满足约束。但是问题在于它集中于模型是否能遵循约束，并没有测试生成内容的语义的质量如何。

### AlpacaEval
解决如何评估开放式回答的问题。方法是把同一个问题给一个baseline model(GPT-4 preview) 和目标模型回答，两种答案丢给一个裁判模型(GPT-4 preview) 判断哪个答的好。

### WildBench
1024个人机交互对话的例子，并且用裁判模型打分。
![[Pasted image 20260329165930.png]]
checklist定义了一些规范，即打分时需要考虑的点。

## agent benchmarks
有一些任务涉及工具使用，需要持续一段时间。Agent=LM+如何决定怎么样使用LM。
### SWEBench
2023年。有针对12个python仓库的一共2294个任务，提供codebase和issue，让模型提交一个PR。评估方法：单元测试。
![[Pasted image 20260329170423.png]]
### CyBench
40个CTF任务；用一血时间作为任务难度的评判方式。
![[Pasted image 20260329170524.png]]
### MLEBench
Kaggle竞赛是数据科学/机器学习相关的竞赛，通过建模型、训练模型来解决具体问题。MLEBench就通过75个Kaggle 竞赛的任务来评估LLM 。LLM需要用题目信息来建模，训练模型，调整超参数，最后由Grader给出分数。
![[Pasted image 20260329170759.png]]
## pure reasoning benchmarks
前面的任务都需要一定的语言和通用的知识，问题是我们能不能把知识本身分离并且提取出来，做一个专注于纯粹的推理的benchmark。我们希望奖励模型的创造力和解决新问题的能力，ARC- AGI就是做这个的。
### ARC-AGI
2019年就提出了。第一版是处理一些pattern，识别规律，画出最后一个pattern。没有任何语言描述，和任务描述。
![[Pasted image 20260329171001.png]]
第二版更难一些，同样没有任何语言的任务描述。是一个涂色的任务，根据图形的孔洞数量涂不同的颜色。
![[Pasted image 20260329171005.png]]

## safety benchmarks
### HarmBench
定义了510种有害的行为，并且测试了语言模型能否遵循指令。一个[例子](https://crfm.stanford.edu/helm/safety/latest/#/runs/harm_bench:model=anthropic_claude-3-7-sonnet-20250219?instancesPage=4)
### AIR-Bench
研究了不同的法规和公司的安全政策，做了一个有关安全类型的分类。一共分了314种危险的种类，5694条危险的prompt。
### Jailbreaking
虽然模型在训练的时候就被告知拒绝有害的指令，但是现在有一些工具可以通过优化指令来绕过安全保护机制。比如这个工作就开发了一种优化提示词的方法。通过测试模型能防住多少这种攻击来评估模型的安全性。

## validity
最后是我们怎么知道我们的评估是有效的呢？
### Train-test overlap
不要在测试集上训练。以前的模型可以分离好训练集和测试集，现在基本都是在整个互联网上训练，然后不告诉别人具体用了哪些数据训练。在这种情况下很难判断模型到底有没有在一个测试集上训练过，下面有两种方法。
1. 一种是看模型对顺序的偏好。
	![[Pasted image 20260329172438.png]]
2. 另一种是去规范模型厂商，让他们去公开声明是否测试了某一个测试集不在训练集中

### Dataset quality
去验证已有的一些benchmark的问题质量是否高，然后做一些优化。
