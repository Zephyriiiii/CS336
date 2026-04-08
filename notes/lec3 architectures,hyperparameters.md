## architecture
### Pre-vs-post Norm
原始的Transformer架构是 post norm 的，现在基本所有架构都是 pre norm 的
![[Pasted image 20260316132645.png]]
原始的transformer在attention层和全连接层做完后，与残差流相加后会做一次 LayerNorm。pre norm则把这个LayerNorm的过程从残差流移除，放到attention层和全连接层前。
在没有warmup的情况下，post norm非常容易出现梯度爆炸的现象，而prenorm不会。并且prenorm可以增强训练过程中的稳定性。
为什么在残差流中加入Norm是不好的？没有“证据”能够证明它，但是从直观上来看，残差提供了恒等连接，贯穿了整个网络。这使得在训练非常深的网络时，会让梯度传播变得更容易。在残差流中间加入norm层可能会影响这种梯度行为。
在一些较新的架构中，人们也提出了double norm的形式，也就是在attention和FFN层的前后都加一个Norm层，当然是在不影响残差流的前提下进行的。这种方式可能使得对大的模型的训练更稳定
> 这种不放置在残差流中的post norm也称为 non-residual post norm
![[Pasted image 20260316133431.png]]
### LayerNorm vs RMSNorm
在原始transformer中，norm层使用的公式是LayerNorm
$$
y=\frac{x-\text{E}[x]}{\sqrt{\text{Var}[x]+\epsilon}}*\gamma+\beta
$$
它的操作是：
1. 计算均值：计算输入数据的平均值
2. 计算方差：计算数据的离散程度
3. 归一化
- 减去均值使数据中心化
- 除以标准差使数据分布更均匀
- ε是一个很小的数（默认1e-5），防止除零
- 缩放和偏移：γ + β
	- γ（weight）和β（bias）是可学习的参数
	- 让模型能够适应不同的数据分布
而现在，几乎所有模型都转向了 RMSNorm，其公式为：
$$
y=\frac{x}{\sqrt{\|x\|_2^2 +\epsilon}}*\gamma
$$
即相比于LayerNorm，去掉了减去均值，和加上bias的步骤。
为什么要使用RMSNorm呢？原因就是计算的速度快而且和LayerNorm的效果相当。速度会快的原因是，如果去掉了减去均值的操作，操作总数显然更少；如果去掉了bias，参数更少，且每次就不需要从内存中加载bias到计算单元。
虽然在我们之前的认知里，矩阵乘法才是占据了FLOPs的大头，但是flop并不直接等于runtime。因为还有很多内存移动的开销需要考虑，而norm计算等就需要大量的内存移动，占据总runtime的25%左右。因此值得使用RMSNorm来优化runtime。
![[Pasted image 20260316135235.png]]
往更泛化的方向上来看，其实现在大部分实现都去掉了bias项，以获得更高效稳定的训练。
![[Pasted image 20260316135910.png]]
### Activations, Gating
激活函数有很多，比如：ReLU, GeLU, Swish, ELU, GLU, GeGLU, ReGLU, SeLU, SwiGLU, LiGLU等
经典的ReLU和GeLU如下：
![[Pasted image 20260316141709.png]]
另外这里重点讨论的其实是GLU函数族，它相比前面的激活函数多了一个“门控”的思想，比如ReGLU相比ReLU，其公式如下：
$$
FF(x)=(\max(0,xW_1)\otimes xV )W_2
$$
多用了一个参数V来控制特定激活值的大小。
下面举了GeGLU和 SwiGLU的例子，本质上都是加了一个门控单元。现在基本所有模型都使用Gated函数族作为激活函数。
![[Pasted image 20260316142041.png]]
由于引入了新的参数V，那么就需要考虑对参数大小做调整。一般的做法是让隐藏层维度$d_{ff}$ （也就是公式中W的维度）减小到原来的 2/3，这样再加上V就差不多能维持总参数量不变。
> 当然，2/3只是一个经验数值
### Serial vs parallel Layers
一般的Transformer架构都是串行的，这主要是指全连接层和Attention层是串行的。GPT-J中首次实现了并行layers的架构，并行计算 Attention 和MLP。
![[Pasted image 20260316164819.png]]
但是目前并行层的方法并没有流行起来，绝大多数模型采用的都是串行层结构。
### Position Embedding
传统的位置编码方式有：绝对位置编码、正余弦编码、相对位置编码、旋转位置编码（RoPE）。
#### Sine embedding
传统的Transformer架构使用的编码方式。
$$
Embed(x,i)=v_x + PE_{pos}
$$
$$
PE_{(pos,2i)} = \sin{(\frac{pos}{10000^{2i/d_{model}}})}
$$
$$
PE_{(pos,2i+1)}=\cos{(\frac{pos}{10000^{2i/d_{model}}})}
$$
#### Absolute embedding
直接使用固定的位置向量与词向量相加。
$$
Embed(x,i)=v_x+u_i
$$
#### Relative embedding
在attention的计算过程中加一个位置向量。
$$
e_{ij}=\frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\sqrt{d_z}}
$$
#### Rotary position embedding
即RoPE，重点介绍的位置编码方法。该方法的思想是编码向量间的相对位置，highlevel的表示是：
$$
<f(x,i),f(y,j)> = g(x,y,i-j)
$$
那么对于向量来说，什么属性是一个绝对位置无关，但是能表达相对位置的呢？答案就是内积。因此两个向量的相对位置编码需要保证内积不变，那么旋转自然就是一个好的实现。RoPE的原理如图
![[Pasted image 20260316170402.png]]
由于词向量的维度很大，高维空间中的旋转操作并不好理解与表示，因此RoPE团队采用了一 种方法让所有旋转都是在二维空间中的，具体的方法如下：
![[Pasted image 20260316170945.png]]
有d维，一半给Q，一半给K，分为d/2组。每一维选用不同的base角 $\theta_i$ ，每个维度中序列中第 i 位的词旋转 $i\theta_i$ 角度。这样可以保证不同维度间不会冲突，且能够表示相对位置。如果知道角 $\theta_i$ 其实也就能确定绝对位置，但模型一般不会学到绝对位置。
> $\theta$ 角可以理解成旋转速度的快慢，每一维表示了不同旋转速度

在数学上，旋转操作就是矩阵乘法。这个旋转矩阵由于我们分解成了d/2组的二维旋转，也非常好理解。它的对角线上有d/2组的 $2\times 2$ 的旋转矩阵。
![[Pasted image 20260316172023.png]]
在代码实现上呢，可以参考以下代码。
![[Pasted image 20260316172050.png]]


## hyperparameter
### Feedforward - model dimension ratio
Feedforward层的工作是：
$$
FFN(x) = \max{(0,xW_1 + b_1)}W_2 + b_2
$$
这里有两个超参数，一个是$d_{model}$ ，也就是输入的维度（即x的维度）；一个是$d_{ff}$ ，即隐藏层的维度（$W_1$ 肯定是一个 $d_{model} \times d_{ff}$ 大小的矩阵，其列数就是隐藏层维度；计算激活后会再通过$W_2$ $d_{ff} \times d_{model}$ 大小投影回模型维度）
那么这两个超参数到底应该怎么设置呢？从经验上看，基本都满足：
$$
d_{ff} = 4d_{model}
$$
下面我们来看一些例外。
我们在讲GLU门控激活函数的时候讲到，由于新的门控向量参数的引入，为了控制总参数保持一致，需要减小隐藏层维度为原来的2/3，因此对于采用了GLU激活函数的模型来说，其比例变为
$$
d_{ff} = \frac{8}{3} d_{model}
$$
另一个例外是某些模型会采用特别激进的超参数设置，比如T5的11B模型的比例为64倍，Gemma2为8倍，SmolLM/Gemma3为4倍（GLU）
### Head-dim * num-heads to model-dim ratio
先来看看多头注意力维度相关的基本内容。
![[Pasted image 20260316175232.png]]
在传统的实现中都会把维度重新平均分给所有头，即$d/h$ ，这样可以保证所有头的维度之和和模型维度保持一致。也就是 Head-dim * num-heads / model-dim = 1。
当然，只要保证每个头的维度一样，分配多一些参数也完全没有问题，即这个ratio大于1. 但是对于大部分模型来说，他们还是选择了1附近的ratio。
![[Pasted image 20260316175540.png]]
### Aspect ratios
这里我们关注的是，模型要宽一些（隐藏层维度大）好，还是深一些（层数多）好。这个ratio代表了 $d_{model} / n_{layer}$ ，ratio越大，说明模型越宽。这个比例和计算的并行强相关。一种并行的方法是每个层丢给一个设备执行，那么其每层的维度（即该ratio）就会受限于具体的设备。
![[Pasted image 20260316180001.png]]
对于比较宽的模型，会使用张量并行的方法把高维度矩阵进行拆分，分布到多个设备进行计算。张量并行需要高速网络，对网络的要求远高于管道并行（即上述拆分层的并行方法）。那么网络约束也会很大程度上影响这个比例的选择。从下图来看，该ratio设置为100是个不错的选择
![[Pasted image 20260316191704.png]]


### vocabulary sizes
比较直观，单一语言的模型要求的vocabulary较小，多语言模型的vocabulary的大小比较大。之前有些公司的模型也会对不同语言地区做不同收费，因为用的人少的语言一般都会用很少的token表示，推理效果和开销也就比大众语言小。
> 这可能也说明用英文提示词可能会提高推理质量
![[Pasted image 20260316191818.png]]

### Dropout and other regularization
Dropout和weight decay 是两种正则化方法，都是为了防止模型过拟合，从而提高模型在未见过的数据中的泛化能力。先简单介绍一下这两种正则化方法。
Weight Decay (权重衰减 / L2 正则化)：核心思想是惩罚过大的权重参数，强迫网络使用较小的权重，从而使得模型更平滑、更简单。具体做法是在原始的损失函数后面加上一个惩罚项，通常是所有权重参数的平方和（即 L2 范数）。  过拟合的模型通常会有异常庞大的权重（为了去迎合局部的噪声数据）。限制权重大小，可以让模型对输入的微小变化不那么敏感，决策边界更平滑。

Dropout：核心思想是在训练过程中，随机干掉一部分神经元，防止神经元之间产生依赖。具体做法是在训练阶段每次前向传播时，按照设定的概率随机将隐藏层中的部分神经元的输出置为 0。为了保证下一层接收到的总信号强度期望不变，未被丢弃的神经元输出通常会乘以一个比例放大。在推理时不丢弃任何神经元，所有神经元都参与计算。
现在引出了两个问题：
1. 越来越少的模型使用Dropout了，但依然有很多模型使用weight decay，为什么？
2. 有些模型在预训练阶段仍然使用weight decay，为什么？（预训练阶段通常只使用很少的数据训练一轮，因此基本不会过拟合）
答案是weight decay在预训练过程中并不是为了防止过拟合，而是会和学习率调度器相互作用
![[Pasted image 20260316200140.png]]
> 具体原因应该不需要了解，现在也没有准确的分析和证明
## stability tricks
训练的稳定性变得越来越重要了。随着模型规模变大，训练周期变长，训练的稳定性成为各个厂商追求的目标。看到下图，蓝色模型虽然loss低，但是其L2范数的梯度爆炸，非常不稳定。因此人们现在更喜欢橙色曲线而不是蓝色。
![[Pasted image 20260316200309.png]]
### Softmax
训练的稳定性与softmax很相关。transformer中，softmax出现在两个地方：网络的最后一层，以及自注意力模块中的后部。
![[Pasted image 20260316200827.png]]
处理网络最后一层的输出softmax的优化策略是 z-loss ，它的目的是减少指对数运算，因为指对数运算非常不友好。思路如图，主要是把 $\log{(Z(x))}$ 这个项变为1，因此把它加到最终的loss function中。在该项为0的情况下，z-loss就等于 $U_r(x)$ ，完全不涉及指对数运算，是一个数值稳定的操作。   
![[Pasted image 20260316201109.png]]
处理自注意力模块中的softmax的优化策略是 QKnorm，在QK矩阵做内积前先分别进行LayerNorm，通过控制输入数据使得softmax的输出规模受限，进而抑制softmax的不良行为
![[Pasted image 20260316201657.png]]
还有一种方法是 Logit soft-capping，在计算完内积后，用一个 soft_cap 来强行控制logit的最大值，对其进行截断。这种方法用的并不多。
![[Pasted image 20260316202005.png]]
### Attention heads
主要讲两种优化cost的策略，第一种是GQA/MQA，第二种是Sparse or sliding window attention
#### GQA/MQA
b是batch数量，n是序列长度，d是隐藏层维度。这里分析得计算操作有 $bnd^2$ 次，内存操作有 $bnd+bhn^2+d^2$ 次，比例为 $O((\frac{1}{k} + \frac{1}{bn})^{-1})$ 。我们的目标是让这个比例变大，因为内存操作对GPU来说是昂贵的。
![[Pasted image 20260316202720.png]]
问题来了，b 和 n在训练时都是比较大的数值，而在推理时没有这些大矩阵相乘，那么会显著改变算法的行为。由于推理时是逐个token生成的，即吐出一个token后把这个token加到输入里再跑一轮推理出第二个token，以此类推。这就说明整个推理（token生成）过程是没法很好并行起来的。如果没有优化手段，我们只能每次生成一个token都重复计算一遍注意力。一个直观的想法是，能不能把前面查过的注意力缓存起来，因为他们不会在后面的过程被改变，这里就引入了大名鼎鼎的KV Cache。[这里](https://medium.com/@joaolages/kv-caching-explained-276520203249)贴出了动画演示过程
![[Pasted image 20260316203442.png]]
加了KV cache后，再来分析一下开销。一共需要 $bnd^2$ 次计算，$bn^2 d + nd^2$ 次内存访问，计算强度（即计算开销和内存访问开销的比值）为 $O((\frac{n}{d}+\frac{1}{b})^{-1})$ .
![[Pasted image 20260316203715.png]]
现在想要这个比值大，要么增大批次，要么减小序列长度，增大隐藏层维度。但是显然我们不希望一个极大的模型和一个极短的序列长度，这就导致了在推理开销上的一个tradeoff。这里才引出了解决这个问题的两种方法，MQA和GQA
##### MQA
KV cache的创建过程需要很多内存访问，因此一个想法就是K和V都减小成只有一个头，Q有多个头。K和V被所有Q的头共享。现在我们大量减少了内存访问的开销，最终的计算强度为:
$$
O((\frac{1}{d}+\frac{n}{dh}+\frac{1}{b})^{-1})
$$
那么现在更长的序列就可以了，第二项可以用Q的更多头来分担掉，所有项都能被控制。
![[Pasted image 20260316204059.png]]
##### GQA
由于从Multi-head直接跳到Multi-query过于激进，因此提出了一个过渡方案 Grouped-query

![[Pasted image 20260316204114.png]]
#### Sparse or sliding window attention
##### Sparse attention
OpenAI在2019年提出了稀疏注意力机制，不需要关注整个序列，而是只关注一个局部窗口，用这种方式扩大注意力的窗口
![[Pasted image 20260316204635.png]]

##### Sliding window attention
另一种方案是滑动窗口。每一层都滑动一段，感受野为窗口大小乘以层数。
![[Pasted image 20260316204820.png]]
