集中在大规模模型训练时的多机器分布式训练场景。 
## Basics of networking for LLMs
由于计算能力和内存限制的scaling law，提升他们不可避免的需要很长时间，所以现在就需要引入多机器并行的策略来加速训练，经典的架构图如下，同一个物理机架内有多个GPU，GPU间用高速的 NVSwitch 连接。
![[Pasted image 20260404193641.png]]
下面介绍几种基础的分布式通信策略，看图就能看懂了。
![[Pasted image 20260404194013.png]]
有两种实现 Reduce 的方法，一种是用 All Reduce 方法，每个数据需要复制给其他所有GPU，然后在GPU本地计算求和；另一种是 Reduce-Scatter + All-gather 的方法，把每个GPU中的数据进行切分，每个GPU负责算求和的一部分，最后每个GPU把自己的这一部分广播给别人
> 有点像之前上过的多方安全计算了

在带宽受限的场景下，第二种方法是通信开销最小的最优解。

![[Pasted image 20260404194529.png]]

##  Standard LLM parallelization primitives
### Data parallelism
把数据分布到多个GPU上训练 
#### Naïve data parallel
 回忆一下随机梯度下降（SGD）的公式
 ![[Pasted image 20260404195920.png]]
 不同Batch之间是没有依赖的，因此自然地可以想到切分Batch size的数据到M个机器上，最后彼此交换梯度来同步状态。
 结果是每个GPU拿到了B/M大小的数据，每个batch都有两倍的参数量的通信开销。每个GPU都需要交换参数、交换优化器的状态，所以对于内存读写的开销来说是很差的。
 仔细研究一下内存使用情况，实际上非常糟糕。从图中可以看到，每个参数需要16字节的内存开销，分别来自模型参数、梯度、优化器状态。
 ![[Pasted image 20260404200522.png]]
#### ZeRO levels 1-3
从上面的分析中也可以看出来，主要的内存被复制的多个优化器状态占用。ZeRO的Idea就是减少不必要的优化器状态复制。如果把优化器状态分片，那么就是第二行的情况；如果把梯度分片，那么就是第三行；如果同时分片参数，那就是第四行的情况。
![[Pasted image 20260404200843.png]]
 Stage1，每个GPU保留所有参数和梯度，但是把优化器状态split掉。每个GPU只负责保存一部分参数的优化器状态。只要每个GPU都能看到全局的所有参数和梯度，那么计算这一轮的总梯度是没问题的，问题在于它不知道全局优化器状态，所以不能更新全局梯度。因此Stage1的关键在于如何分布式地更新局部参数，每个GPU更新自己负责的优化器状态对应的部分参数。具体做法在下面详细讲解。
 ![[Pasted image 20260404201049.png]]
 主要分为四步：
 1. 每个GPU对自己的batch数据算一份梯度
 2. 把所有梯度按参数split掉，每个GPU负责一部分参数的梯度。比如如图，假设不同GPU的梯度分别为ABCD，每份梯度切成四份A1A2A3A4...，这一步就是，GPU A 收集所有A1B1C1D1，GPU B收集 A2B2C2D2... ，这样 GPU x 就拥有了 x 部分的全部梯度。
 3. 下一步，我们把第一部分参数的优化器状态交给 GPU1 保存维护，这样在第一部分训练结束后GPU1就能独自更新该部分参数的梯度（因为GPU1拥有全局数据的该部分参数、该部分参数的梯度、该部分参数的梯度的优化器状态m,v），然后再把这些梯度广播给所有GPU。GPU2，3，4同理
 4. 最后，每个GPU都能拿到所有部分参数更新后的梯度
> 注意，各个部分参数之间没有时间先后依赖，因此不同GPU的参数更新可以并行完成。
![[Pasted image 20260404201535.png]]

虽然没有降低通信开销，但是免费地获取了内存优化。
![[Pasted image 20260404202701.png]]
下面来看Stage2. 它把梯度也split给各个GPU了，在反向传播过程中，我们不能实例化所有梯度向量，而是只能获取其中一部分，还是假设GPU x 负责x部分的参数的梯度更新，在Stage2中GPU x 不保存全局的梯度，只能看到x部分的梯度。下面我们看看具体怎么做的。
> 不保存，不等于不可见。对于每个GPU负责的那一批数据，肯定是能够算出那一批数据的所有梯度的，只不过算出来了以后没必要全部保存在我这里，而是把我自己要更新的这部分参数的梯度保存下来，其他部分的分发给对应的GPU。

![[Pasted image 20260404202936.png]]
主要分为三个步骤：
1. 在算完一层的梯度后，把这一层里面的梯度分发给对应GPU。这一部分不属于自己负责的梯度当然也就没有必要继续往后传播了，因此也能减少很多梯度计算，并且不需要的梯度可以直接把对应的内存free掉，减少梯度的内存占用。
2. 每个GPU更新自己部分参数的梯度（因为别的GPU已经把这一部分梯度发给自己了，而且自己拥有这一部分参数的梯度的优化器状态，自然可以更新）
3. 合并广播所有参数
![[Pasted image 20260404203141.png]]
这个Stage看起来和前面的计算过程基本没区别，而且减少了梯度部分的内存占用，那么这也是免费的吗？显然不是，每一层的梯度都需要被同步，这会产生一些开销，但其实开销并不是很大。
下面来看看Stage 3（aka FSDP）.所有内容都按GPU数量均分，可以最大程度节省内存开销。和Stage2相比，多了参数的split。
![[Pasted image 20260404210303.png]]
看下面这张图，对于每一层来说没有一个GPU拥有所有参数，都需要在刚开始的时候做一个All-gather的操作共享参数才能走前向计算，算完一层的激活值以后，这一层的参数就可以全部丢掉了，这样能保证内存中最多只有一层的参数的占用，但是激活值还是会一直在的，这会产生一定的内存开销。 然后在反向传播前也类似需要一次 all-gather，最后每个GPU要更新自己的那部分梯度，需要做一次 reduce-scatter.
![[Pasted image 20260404211533.png]]
现在的总通信成本是3倍参数量，是之前的1.5倍。这种方法的计算量和通信量其实都在上升，但是可以采用类似预取的方法在后台进行通信，这样通信和计算在一定程度上就能并行起来，通信的开销也不显得过大了。如下图，假设我们要算一个 $(W_1W_0 + W_2W_0)x = y$  
![[Pasted image 20260404212358.png]]
小结
![[Pasted image 20260404212940.png]]
### Model parallelism
把模型切成多个部分放到不同的GPU上。和ZeRO3类似，切模型实际上也是切参数，但是不像ZeRO3通过通信交换参数，而是交换激活值，激活值往往比参数少很多
#### Pipeline parallel
##### Layer-wise parallel
比较直观的模型并行方式，每一层放到一个GPU上，在前向/反向的时候通信每一层的激活值。
![[Pasted image 20260404213428.png]]
其实可以和传统系统里面的流水线类比，这种就像多周期CPU的实现，把通路分为多个部分，每个部分的任务由一部分组件完成，但是实际上每个组件的利用率低下。
![[Pasted image 20260404213632.png]]
因此自然可以引入流水线的概念，复用空闲的组件来提高组件的利用率，在大模型训练中就是提高GPU负责的Layer的利用率。
![[Pasted image 20260404213749.png]]
由于前向和反向的部件重叠特性，即使流水线化后还是会有一部分bubble，最前面的指令在跑反向前要等后面所有指令的前向都做完。另外，Batch size越大，整体Bubble会越小

为什么流水线并行会产生bubble还要用呢？因为它能节省很多内存，主要是只交换激活值而不是参数，这比数据并行要好；另外，有良好的通信特性，往往是点对点的通信而不是一对全部。通常用于较慢的网络链路。
下面讲解 'Zero bubble' pipelining. 它把反向传播的过程切成了两部分。在反向传播中，梯度计算可以分为两类：
一类是沿计算图主路径传播的梯度（如 ∇x），它们参与链式法则，必须立即计算并传递；
另一类是对参数的梯度（如 ∇W），它们不参与后续计算，只在优化器更新时使用，因此可以延迟计算。
Zero Bubble 的本质就是把链式依赖上的梯度（∇x）优先执行，把局部终止的梯度（∇W）当作可调度任务填补空闲。
![[Pasted image 20260404214415.png]]
> 下面由GPT生成，但是核心就是Loss对z的梯度在 z=Wx 这里分叉成两条，B就是再对x向量求偏导；W就是对W矩阵求偏导。前者需要马上算出来往反向传播链条传下去，后者可以延迟计算

Pipeline Parallel 中 Zero Bubble 的核心在于对反向传播结构的重新理解。考虑一层最基本的线性与激活组合
$$
z = Wx,\quad y = \sigma(z),\quad L = \text{loss}(y)
$$

反向传播按照链式法则展开：
$$
\nabla_y L = \frac{\partial L}{\partial y}
$$
$$
\nabla_z L = \frac{d\sigma(z)}{dz} \odot \nabla_y L
$$

在 ($z = Wx$) 处，梯度分为两部分：

对输入的梯度（传播梯度）：
$$
\nabla_x L = \frac{\partial L}{\partial x} = W^T \nabla_z L
$$

对参数的梯度（参数梯度）：
$$
\nabla_W L = \frac{\partial L}{\partial W} = \nabla_z L \cdot x^T
$$

其中参数梯度可以从元素级推导得到：
$$
\frac{\partial L}{\partial W_{ij}} = \frac{\partial L}{\partial z_i} \cdot x_j
$$

从结构上看，反向传播可以表示为一条依赖链：
$$
L \rightarrow y \rightarrow z \rightarrow x
$$
对应梯度传播：
$$
\nabla_y L \rightarrow \nabla_z L \rightarrow \nabla_x L
$$
而参数梯度是从中间节点分叉出的局部计算：
$$
\nabla_z L \rightarrow \nabla_W L
$$
参数更新过程为：
$$
W \leftarrow W - \eta \cdot \nabla_W L
$$

Zero Bubble 的关键在于利用如下事实：
$$
\nabla_x L \text{ 参与链式法则，必须立即计算}
$$
$$
\nabla_W L \text{ 不参与后续计算，只需在参数更新前完成}
$$

因此可以将反向传播拆分为：
$$
\text{Backward} = \underbrace{\nabla_x L}{\text{依赖链}} + \underbrace{\nabla_W L}{\text{局部计算}}
$$
并在调度上优先执行 $\nabla_x L$，将 $\nabla_W L$ 延迟执行以填补计算空闲，从而实现 zero bubble。

#### Tensor parallel
##### Model parallel along the width axes
前面讲的是层之间的split，现在把视角旋转九十度，讲层内矩阵的split。可以利用矩阵乘法的形式拆分成多个子矩阵先相乘后相加。
![[Pasted image 20260405001606.png]]

这就是Tensor paralle的Idea，把大矩阵乘法拆分成子矩阵。
![[Pasted image 20260405001734.png]]
引入了f函数复制输入成多份（注意，每份输入都是相同的），g函数对子矩阵路径计算得到的结果做合并（当然反向传播的时候f和g的功能相反）。每个层由于需要合并求和，因此需要做同步，需要通信，这会带来一定的开销。有一个经验规则：tensor parallel适用于一个node内（最多8GPU）因为有较多的通信开销，需要高速互联。

下面把pipeline 和 tensor parallell做对比，tensor的好处是没有bubble，如果网络够快通信开销就低（主要来源于同步）；低复杂性，修改少；不需要依赖大的batch size。 劣势是需要更多的通信开销
![[Pasted image 20260405003032.png]]
### Activation parallelism
激活值也占了内存的一大部分，从下图中可见，前向过程中激活值越来越多；反向过程中激活值越来越少。
![[Pasted image 20260405003343.png]]
#### What's the activation memory per layer?

![[Pasted image 20260405003714.png]]
如果用了 tensor parallel，这个值会变小。
![[Pasted image 20260405003747.png]]

引入 tensor parallel 后，剩下有 LayerNorm, Dropout , inputs to the attention and MLP 没有被优化，他们都不是矩阵乘法部件（矩阵乘法都可以被tensor parallel 优化）
#### Sequence parallel
这个Idea就来源于split 上面提到的非乘法部件，它们可以在sequence级别被并行。序列中不同位置的Layer Norm互不影响，比如有一个1024长度的序列，可以把这个序列任意split到不同设备去计算LayerNorm，他们之间完全没有依赖。Dropout也同理。这里也会引入g来做同步，用$\bar{g}$ 来分发。

![[Pasted image 20260405004159.png]]

tensor和sequence是完全兼容的，所以可以把他们叠加，形成了下面这张表格：
![[Pasted image 20260405004541.png]]
### Other parallelism strategies
TBD
![[Pasted image 20260405004709.png]]
### '3D parallelism'
你需要不断叠加这些并行策略直到：
1. 你的模型能够放到内存里面（包括参数、激活值等）：在同一个machine的多个GPU间用tensotensor parallel；再考虑机器间Pipeline paralleparallel。
2. GPU用完后，尝试做data parallel
3. 如果batch size很小，可以通过调整batch size提升通信效率

 
## Scaling and training big LMs with parallelism
最近的模型怎么做并行化？
### Dolma -7B
用FDSP（Zero3）

### DeepSeek
ZeRO stage 1 with Tensor, Sequence, and Pipeline parallel
V3: Pipeline Parallel (16), Expert Parallel(64-way, 8 nodes),ZeRO stage 1

### Yi
ZeRO stage1 + Tensor + Pipeline
-> ZeRO stage1 + Expert + Pipeline

### Llama3 405B
![[Pasted image 20260405005605.png]]
具体细节是：
![[Pasted image 20260405005656.png]]
### Gemma2
用 TPU 训练
ZeRO-3 , MP(=Tensor Parallel +Sequence Parallel), DP