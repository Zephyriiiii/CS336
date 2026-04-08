先给Inference下一个定义：given a **fixed model**, generate responses given prompts
先理解推理的工作量的分析（即开销的分析），再讨论如何加速推理

## Understanding the inference workload
### landscape
推理的使用场景非常广泛，包括实际模型的使用（如chat，代码补全等），模型评估，用强化学习训练模型也需要进行推理。
为什么推理重要呢？因为训练只是一个 one-time 的开销，而推理需要被多次重复。
推理的性能评估有多个metrics，包括：
- Time-to-first-token(TTFT)：用户收到第一个token的时间
- Latency(seconds/token)：token之间的延迟，即每出现一个token经过的时间
- Throughput(tokens/second)：单位时间内生成的token数，用来评估批处理的应用
> 这些指标和我们学体系的时候用的基本都是一样的，只是应用场景做了迁移而已。

下面来考虑一下训练和推理性能的差别。在有监督的训练过程中，所有token都是可见的，可以通过矩阵乘法并行；但是推理过程是预测生成下一个token，后续的token在当前不可见，因此只能串行生成token，从原理上就无法并行。
### review_transformer
回顾一下transformer的FLOPs计算
![[Pasted image 20260326224708.png]]
这张图我感觉属于一张“神图”，展示了一层transformer的矩阵计算规模的流动。
这些Symbol之间一般满足 $F=4D, D=NH, N=KG, S=T$
一次前向过程中的FLOPs为 ： $6*(B*T)*(\text{num\_params} + O(T))$  
### review_of_arithmetic_intensity
以矩阵 X(B $\times$ D) 和 W(D $\times$ F) 的乘法为例，计算 arithmetic intensity。
分别计算FLOPs 和 内存访问次数。可以拆分为以下几个步骤：
先初始化 flops=bytes_transferred=0
1. 从HBM读入 X. bytes_transferred += $2*B*D$ 
2. 从HBM读入 W. bytes_transferred += $2*D*F$
3. 计算 Y=X@W. flops += $2*B*D*F$
4. 把Y写入HBM. bytes_transferred += $2*B*F$
arithmetic intensity 的概念就是每一个byte ransferred我们需要做多少计算，也就相当于FLOPs/byte_transffered. 我们希望这个值越大越好。
假设B远小于D和F，有：
$$
\frac{BDF}{BD+BF+DF} = \frac{B}{\frac{B}{F}+\frac{B}{D}+1} \approx \frac{B}{0+0+1} = B 
$$
假设硬件为H100，那么硬件的FLOP/s 和 内存的数据传输速率（带宽）的比例约为 295. 那么如果 B>295, 我们可以说这个任务是 **compute-limited** ，反之，则为 **memory-limited** 。我们肯定希望一个任务是计算受限而非内存受限，因此针对这个矩阵乘法，要把B设置为大于295的数。
假设我们只用一个Batch，那么此时的intensity为1，显然是内存受限的，读了D$\times$F大小的矩阵，但是只做了2DF的FLOP，性价比太低了，但是这种情况是实际在推理的token生成过程中发生的，也更加证明了提升模型推理性能的重要性。
### arithmetic_intensity_of_inference
下面来计算推理过程中的 arithmetyic intensity
先看没有KVCache的推理过程。每次都把prompt+之前生成的token输入到transformer中，生成T个token需要 O($T^3$) FLOPs（前面分析过单次前向的复杂度为 O($T^2$) 。
![[Pasted image 20260326233347.png]]
在HBM中引入KVCache后，就能省去很多重复的计算过程。
带KVCache的推理有两个步骤，第一步是Prefill，把用户输入的Prompt嵌入成向量，存到KVCache中；第二步是Generate，一个一个生成token。
![[Pasted image 20260326233539.png]]
下面分别分析MLP计算和Attention计算的arithmetic intensity
#### MLP Layers (only looking at the matrix multiplications)
flops = bytes_transferred = 0
1. 从HBM中读 X. bytes_transferred += $2*B*T*D$
2. 从HBM中读三个权重矩阵 bytes_transferred += $3 * 2*D*F$
3. 计算 U=X@Wup. flops += $2*B*T*D*F$ 
4. 把U写到HBM. bytes_transferred += $2*B*T*F$
5. 计算 G=X@Wgate. flops+= $2*B*T*D*F$
6. 把G写到HBM. bytes_transferred += $2*B*T*F$
7. 计算 Y=GeLU(G) U@Wdown. flops += $2*B*T*D*F$ 
8. 把Y写到HBM. bytes_transferred += $2*B*T*D$
B是Batch数，T是我们正在生成的token数。
最终，flops=$6*B*T*D*F$ ; bytes_transferred = $4*B*T*D+4*B*T*F+6*D*F$ 
假设BT远小于D和F，intensity为：
$$
\frac{3BDFT}{2BDT+2BFT+3DF}=\frac{3BT}{\frac{2BT}{F}+\frac{2BT}{D}+3}\approx BT
$$
对于prefill来说，只需要让BT变大即可；
对于generation来说，T=1，B是并发的请求数，很难变得足够大。
#### Attention Layers (focus on the matrixs multiplications with FlashAttention)
flops = bytes_transferred = 0
1. 从HBM中读 Q,K,V. bytes_transferred += $2*B*T*D+2*B*S*D+2*B*S*D$
2. 计算 A = Q@K. flops += $2*B*S*T*D$ 
3. 计算 Y = softmax(A) @ V. flops += $2*B*S*T*D$
4. 把 Y 写回HBM. bytes_transferred += $2*B*T*D$
最终，flops=4BSTD ; bytes_transferred = 4BSD+4BTD. intensity为：
$$
\frac{4BSTD}{4BSD+4BTD} = \frac{ST}{S+T}
$$
对于prefill阶段来说，T=S. 因此intensity为 S/2 ，只要序列较长就是好的，而长序列又是比较好达成的；对于generation阶段来说，T=1，intensity为 S/S+1 < 1. 永远小于1，这是非常差的。
不像MLP层，intensity与B毫无关系，因此增大批次对增大intensity没有帮助。
为什么呢？在MLP层中，每一个序列的MLP参数都
是相同的，与B无关；而Attention层中，每一个序列都有自己的KV Cache，QKV矩阵和B强相关。

----
小结：Prefill 阶段是计算受限的；generation阶段是内存受限的。也比较好理解，因为Prefill过程拥有一定的“批次性”，用户的输入量可能比较大，因此计算受限是合理的，而generation过程只能一个一个token吐出来，每次从内存中加载完数据后能够做的计算量实在有限，因此是内存受限的。
MLP层的intensity为B，是可以通过并发请求提升的；而Attention过程的intensity为1，理论上就无法提升。
### throughput_and_latency
我们刚刚搞清楚了推理过程是内存受限的。下面计算单次请求的理论最大延迟和吞吐量。
以llama2 13b 模型为例，假设使用的配置为：
![[Pasted image 20260327190657.png]]
Transformer的参数量为 2VD + DF3L + (2DNH+2DKH)L. 用bf16的精度存储（训练用fp32），需要的内存为 2(2VD+3DFL+(2DNH+2DKH)L) .
推理过程不需要存储梯度、优化器状态；但是需要存储KV Cache。每一个Sequence（长度为S），需要的KV Cache大小为：S (KH) L $\times2$ $\times 2$ . 含义为每个Sequence S个token，每个层的维度为 每个Head K/V矩阵的维度K 乘以头的个数H，一共有L层。第一个2 代表K+V，第二个2代表用bf16精度存
那么总共的内存占用为 memory = B $\times$ kv_cache_size + parameter_size.'
Latency = memory / memory_bandwidth
Throughput = B / latency （本来吞吐量应该是延迟的倒数，但是由于有B个过程并行，因此乘以B）
根据不同Batch Size得到以下数据：
![[Pasted image 20260327193338.png]]
从中就可以看出latency和throughput之间有tradeoff：batch越大，吞吐量越大，但是延迟也越高

> 我们之前还提到一个TTFT，它其实是一个关于prefill过程的函数。在prefill过程中的Batch size越小，那么TTFT就越小，即第一个token被生成的越快。在generation过程中增大batch size可以提升吞吐量。
## Taking shortcut (lossy)
本讲虽然名为推理，但实际上还是会涉及到很多模型架构层面上的内容，因为许多模型架构的变化会直接影响推理性能
### reduce_kv_cache_size
当前的主要瓶颈是KVCache。由于推理过程是内存受限的，如果能够减小内存占用量，那么能极大提高推理性能。减小KVCache肯定不是免费的，必然会带来精度等的损失，我们要尽量减少这个损失。
#### Grouped-query attention (GQA)
对于QKV三个矩阵来说，Q是不需要放到KV Cache中的，因此能否让多个Query 共享一些KV呢？这就是GQA 的Idea。一共有N个 query head，但是只有K个 K/V head，每一个K/V head和 N/K 个 query head交互。
![[Pasted image 20260327201205.png]]
结果是 KV Cache的大小减小了 N/K 倍，并且能够减小latency。这意味着我们可以使用更大的 Batch Size 来增大吞吐量，并且延迟控制在可以接受的范围内。更重要的是，之前大的Batch Size可能根本放不进内存，现在可以了。
#### Multi-head latent attention (MLA)
DeekSeek 提出的技术。Idea是 原来的K和V矩阵维度为N H （每个head的维度乘以head数量），现在把他压缩到C维度。在DeepSeek v2中，它把维度从16384压缩到了512.但是MLA和 RoPE是不兼容的，需要额外加64维度用于RoPE。
![[Pasted image 20260327201714.png]]
> 这个技术当时在MoE掌节提了一嘴
#### Cross-layer attention (CLA)
 GQA通过在head间共享KV Cache来减少内存占用，CLA通过在Layer间共享KV Cache来减少内存占用。这个技术和GQA/MQA是正交的，因此和他们兼容，可以一起使用。
 ![[Pasted image 20260327202200.png]]
#### Local attention 
不看全局sequence的信息，把注意力放在更小的序列范围内。这样能极大减小需要存储的矩阵大小。对于原始版本来说，第t个token需要看到第1-t-1个token的信息；而对于local attention来说，则需要看第 t-w+1 ~ t-1 个（窗口大小为w）。这样只需要缓存窗口大小的K/V矩阵。这样，KVCache的大小就和序列长度无关了，只和窗口大小有关。
![[Pasted image 20260327214854.png]]
这种做法的问题在于会对准确率造成影响，比如窗口大小为4，位置10的token直接看到6789，经过第二层时，位置6其实隐含了2345的信息，那么10也能通过6间接看到2345的信息，但是这种间接信息会随着层数增加越来越薄弱。解决方法是使用全局attention+局部attention的混合层架构，每隔几层加一个global的注意力层（有点像一个中继器，延续信号）
### alternatives_to_the_transformer
从我们上面的分析可以看出，transformer架构在设计时就没有特别考虑到推理性能，即它在推理阶段是内存受限的。那么有什么架构在推理阶段的性能比transformer要好呢？ 下面就介绍两种架构，state-space models 和 diffusion models.
> 这一部分讲的非常草率 因此应该只需要简单了解
#### State-space models
源于信号处理与控制理论，最初的目的是建模长序列的上下文使其不受平方级别的复杂度增长困扰。用线性的动态系统建模长上下文
![[Pasted image 20260327221343.png]]
这些模型在语言建模上并不好，我认为是存储状态的方式过于简单，对于下面的任务，输入这么一长串序列，前面是Key + Value，后面想让模型输出Key对应的Value，这个任务被State-space model做的很差。
![[Pasted image 20260327221810.png]]
在非注意力的层中，它把原本的 O(T) KV Cache 开销降低为 O(1) 的 State 开销，在推理任务上有优势。
#### Diffusion models
Diffusion model在图像生成任务中很流行，但是在文本生成任务中不太行。Idea就是不一个一个token生成，而是并行生成多个token。第一步生成出来的东西肯定是不连贯的（大概率），因此需要进行多次迭代优化直到最后输出。在推理阶段，Diffusion model可以充分利用GPU资源，在token处理速度上有极大优势，但是在文本生成任务上仍有一段路要走。
![[Pasted image 20260327222224.png]]

### quantization
Idea：降低数值存储的大小。更小的内存存储意味着更高的吞吐量和更小的延迟。当然这必然涉及精度的tradeoff。有几种常用的精度：fp32,bf16,fp8,int8,int4. 
![[Pasted image 20260327222701.png]]
一般有两种做法，第一种是在训练时进行量化（QAT）；更常用的是训练后的量化（PTQ），对现有模型进行量化。
#### LLM.int8()
下面简单讲一下 LLM.int8 这篇work。从下图中可以看到，把fp16（两字节）的浮点数通过一个量化因子转化成1字节的 int8 向量；在使用时再通过除以这个量化因子把它变回fp16浮点数。量化因子通过找出最大的浮点数，然后把它和一个数相乘变成127，这个数就是量化因子。
![[Pasted image 20260327223028.png]]
实际上矩阵中可能会出现一些异常值（极大或极小），如果按上面的方法处理，那么量化后的精度会损失的很严重（比如一个极大值会导致一个极小的量化因子，导致其他很小的浮点数都被量化成同一个很小的整数）。这个工作的方法就是先识别出这些值，单独量化他们。
#### Activation-aware quantization
基于激活值决定量化哪些权重，直接从 fp16 量化到 int3. 先获取训练好的模型，其中肯定有部分权重或者激活值异常大，对这些做单独处理，其他部分就可以低精度处理。具体做法和前面有什么区别以及有什么优劣都没有讲清，这里就TBD吧。
![[Pasted image 20260327223542.png]]

### model_pruning
直接从一个训练好的昂贵的模型中剪枝掉一部分让它变得便宜。在NVIDIA的work里面，它的算法是：
1. 在一个小的数据集上评估各个组件的子部件的重要性
2. 去掉最不重要的子部件
3. 用原模型蒸馏剪枝后的模型
为什么一定要蒸馏呢？直接剪枝后的模型其实是不可用的，因为Transformer实际上是一个高耦合的分布式系统，他们都是协同工作的，因此去掉一部分后对整体性能的影响是很大的。整个空间维度会直接缺失一部分，这一部分几乎没有任何部分能够代替它工作。因此需要原始模型指导新模型工作，告诉新模型这些缺失的部分的答案是什么，这就是蒸馏的过程。把这些缺失的功能平均压到本不应该负责这些功能的维度上，让每一个组件带有更多信息。
![[Pasted image 20260327224240.png]]

----
小结：以上的几种方法都是在几乎不对accuracy造成很大影响的情况下减少推理复杂度。
有两种做法，第一种是从头开始，直接定义全新的架构，在设计的时候就考虑让推理速度尽量快，然后从头训练它。另一种做法是蒸馏，同样也是先定义一个更快的新架构，然后用已有模型的权重初始化它的权重（这里由于架构不匹配，会出现一些问题，比如剪枝的时候缺失了很多维度），接下来就是通过蒸馏，让原始模型指导新模型，修复这个新的模型让它能正常工作。
### Use shortcuts but double check (lossless)
所有以上的方法都不尽人意，因为存在信息的损失，我们会担心新的蒸馏出来的模型可能不如原版的优秀。而推测采样的方法允许既享受原模型又能提高推理的速度。
#### speculative_sampling
推理有两个阶段：prefill 和 generation。前者是给一个序列，把他们并行地编码成token；后者是一次生成一个token。前者是计算受限的，后者是内存受限的。
Speculative sampling的思路是用一个简单的draft model p去猜测一些token，然后用目标模式 q去评估这些token，如果他们质量高就accept。接受率基本决定了加速效果。
可以看这个[demo](https://storage.googleapis.com/gweb-research2023-media/media/SpeculativeDecoding-1-Illustration.mp4)
形式化的算法表述为：
![[Pasted image 20260327225942.png]]
从中可以看到，评估这些token的方法是计算这k个token被目标模型生成的概率。每个token以 q/p 的概率接受。为了避免死循环，如果被拒绝就直接从贵的模型采样。
现有的很多工作都通过这种方法来优化推理速度。Medusa通过让draft model并行生成token来优化；EAGLE通过从目标模型提取高层特征来指导draft model生成token。
![[Pasted image 20260327230608.png]]
本质上这种做法就是在目标模型中采样，从数学上能够严谨证明这种做法就是从目标模型中的采样过程。具体[证明](https://cs336.stanford.edu/spring2025-lectures/?trace=var%2Ftraces%2Flecture_10.json&step=436) 在这。因此，我们完全不必担心之前的“蒸馏出来的模型是否和原始模型一样好”的问题了，因为这种做法实际上就是在目标模型上采样。
### Handling dynamic workloads
推理的负载是动态的，因为用户请求在不同时间到达；序列间可能共享部分前缀；序列间有不同的分长度。这就导致推理过程和训练过程完全不一样，后者有非常对齐的batch输入，不需要考虑这种复杂的输入问题。
#### continuous_batching
为了解决这种推理时数据动态到达的问题，提出了一种通过iteration-level调度的方法。
如果仍然采用传统 batching，即将一批请求收集后统一处理直到全部完成，那么系统的执行时间会被最长的请求拖累，较短的请求即使已经结束，仍然占据 batch 位置，导致 GPU 利用率下降。
continuous batching 的核心思想是把调度粒度从“请求级”降低到“token 生成步（iteration）级”。在自回归生成中，每个请求都是逐 token 推进的，因此可以把所有请求的“当前生成步”对齐，在每一步中将所有尚未完成的请求组成一个动态 batch，共同计算下一 token。关键在于，这个 batch 不是静态的，而是在每一步中不断更新：已经生成结束的请求会被移除，新到达的请求可以立即插入，无需等待当前 batch 完成。这样，系统始终维持一个尽可能满的 batch，从而提高硬件利用率。

然而，这种做法引入了一个核心技术难点：不同请求的序列长度不同，而 Transformer 的计算通常假设输入是规则张量。为了解决这个问题，引出了selective batching. 实际系统会将模型计算拆分为两类。第一类是 attention 计算，这部分依赖于每个序列的历史上下文（KV cache）、长度以及 mask，因此必须以“每个序列独立”的方式处理。换句话说，在逻辑上 attention 仍然是 per-sequence 的。第二类是非 attention 计算，例如线性层和 MLP，这些操作只依赖于 token 的表示向量，不依赖序列结构，因此可以将所有请求当前步的 token 拼接在一起，形成一个大的 [N, H] 张量统一计算。这里的 N 是所有活跃请求当前 token 数之和，这种拼接使得 GPU 能够在这些计算密集型操作上获得高利用率。

可以构造一个推理场景。假设系统中依次到来四个请求：A 和 B 在时间 0 到达，分别需要生成 5 和 8 个 token；C 在时间 3 到达，需要生成 4 个 token；D 在时间 6 到达，需要生成 6 个 token。模型按自回归方式逐 token 生成，每一步可以看作一个时间步。
如果采用传统 batching，系统会在时间 0 将 A 和 B 组成一个 batch，一起执行直到两者都完成。虽然 A 在第 5 步已经结束，但由于 batch 是静态的，系统必须继续等待 B 生成到第 8 步才能结束这一批。在此期间，A 已经不再产生有效计算，但它原先占据的 batch 位置无法释放。与此同时，请求 C 虽然在第 3 步已经到达，却必须等到第 8 步才能被调度执行。接下来 C 会单独运行到第 12 步，随后 D 再单独运行到第 18 步。整个过程呈现出明显的“串行批处理”特征：每一批必须整体结束，后续请求才能开始。这种调度方式导致两个问题，一是短请求被长请求拖累，二是 GPU 在很多时刻只能处理很小的 batch，利用率较低。
采用 continuous batching 后，在时间 0，batch 初始化为 [A, B]；在第 3 步，当 C 到达时，它可以立即加入当前 batch，变为 [A, B, C]；在第 5 步，A 完成后会被移出 batch，此时 batch 变为 [B, C]；在第 6 步，D 到达并加入，batch 更新为 [B, C, D]；随着生成继续推进，C 和 B 分别在后续步骤结束并被移除，最终只剩 D 运行直至结束。可以看到，batch 在整个过程中是动态变化的：请求可以随时加入，完成后立即退出，没有任何“必须等整批结束”的约束。

![[Pasted image 20260327231521.png]]
#### paged_attention
vllm论文中的一部分，解决了内存问题。这个技术就和操作系统非常像了，更像是一个系统层面的work。考虑下面的内存分配场景，我们需要为每一个序列分配一大块内存，因为我们实际上不能确定这个序列到底会生成多长，因此会出现internal + external 的fragmentation。
![[Pasted image 20260327233125.png]]
那么类比我们的操作系统，自然地就可以提出以page为粒度的分配方式。我们把整个KV Cache分割成多个blocks，一个序列会被拆分到多个不连续的block中。
![[Pasted image 20260327233405.png]]
像页表一样，为每个请求维护一个逻辑block号（连续）到物理block号（不连续）的映射。这样能根除external fragmentaion的问题。
![[Pasted image 20260327233447.png]]
并且，有一些请求的system prompt是一样的，即共享一个序列前缀，那么我们可以通过把它们映射到同样的物理block来节省空间，防止重复分配。
![[Pasted image 20260327233619.png]]
同样，万一共享的block是不满的，那么在各自生成不同的token的时候，使用CoW的方式处理。
> 这很操作系统
![[Pasted image 20260327233723.png]]