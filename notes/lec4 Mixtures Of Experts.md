## Basic 
什么是MoE？把大的FFN拆分成多个小的FFN加一个Router。
![[Pasted image 20260318144938.png]]
Moe可以增加并行度，把不同的专家部模块署到不同设备，由于是稀疏激活的，只需要将token路由到对应设备即可，这也叫做专家并行。
需要拆分的大规模模型的场景下，MoE才发挥出它最好的作用。
也可以用MoE的思想做稀疏注意力，非常自然的想法，但是实际上效果一般，没什么人用。
![[Pasted image 20260319203034.png]]
下面来看MoE在设计上有什么不同的角度，即在设计时可能变化的因素，尽量覆盖MoE组件的设计空间
## Routing function
路由函数是MoE的核心组件，它的本质是把一个token映射到一个专家上。基本可以分为三种算法，核心是怎么选 "top k" 。第一种是以token的视角来看，每个token有自己的专家偏好，从top-k个专家里面选；第二种是以专家的视角来看，每个专家有自己的token偏好，从top-k个token里面选；第三种是在全局层面做映射，这种方法需要解决复杂的优化问题，确保专家和token的映射保持平衡。

![[Pasted image 20260319171745.png]]
早期的几乎所有MoE都采用Token choice topk机制。
总的来说，MoE的设计肯定不止有TopK类型的，但是Top-k routing就是大多数MoE模型中使用的token路由方法。下面可以看到，除了Top-k 类型外，还有Hashing，RL to learn, Solve a matching problem 等方法。
![[Pasted image 20260319172546.png]]
![[Pasted image 20260319172622.png]]
具体来看一下 Top-K routing 是怎么工作的。从下往上看，首先，$u_t^l$ 是输入的向量，我们要先选择哪些专家要被激活。$e_i^l$ 相当于表示了每个专家擅长的领域，这些向量有不同的方向。把两者作内积，与专家匹配度高的值就会大，然后用Softmax作为 $s_{i,t}$输出，它的含义是对于每个token $t$来说，专家 $i$ 和它的适配度是多少。然后进入第二行，即选取Top-k个值激活，其他都置0，相当于把token路由到了这top-k个专家上。最后来到第一行，其实就是在原本的FFN操作上加了一个加权平均，然后把结果加到残差流中。
>这里的softmax其实最主要的作用是进行归一化，这样有利于后面的加权平均。但是显然可以argue，如果第一步做了Softmax，那么经过了topk的操作，最后肯定是不可能归一的。但是归不归一其实无所谓，因为每一层都有层归一化的操作，可以再把它放大。但是到这里似乎又和刚刚提到的主要作用是进行归一化冲突了（难绷）我觉得教授这里的说辞可能还是为了给后面的变体作铺垫，因为如果把Softmax操作放到后面，其实可以发现能够省掉一次归一化的动作。
![[Pasted image 20260319173157.png]]
## Expert sizes
后来，国内开源大模型包括DeepSeek和Qwen在MoE路由上都有一些细微调整。最初用了top-2（也称为Sparse Expert），后来DeepSeek的想法是我在保证激活的参数数量相同的情况下，增加一些专家数量，同时减小每个专家的大小，因此就引出了top-4（也称为Fine-grained Expert），然后又有一个insight被抛了出来：“拥有至少一个能捕捉全局共享结构的MLP对训练是有帮助的”，因此后面又变成top3+shared expert，即有一个专家一直被启用用来提供全局的共享视角。
![[Pasted image 20260319175450.png]]
可以看看一些模型具体的MoE配置。
>Fine-grained ratio代表每个专家的size相比原来的缩小比例
![[Pasted image 20260319180439.png]]

## Training objectives
训练对于MoE来说是非常困难的一件事。首先，训练时不能激活所有专家，否则就需要支付所有专家的计算成本，FLOPS会变得非常大。我们需要在训练时引入稀疏选择，但是最主要的挑战在于，稀疏选择本身是离散的，它不可导，传统的梯度下降法根本无法work。
其不可导的根源在于Top-k引入的“阶跃函数”。怎么理解它带来的问题呢？假设专家 A 的得分为 0.51，专家 B 的得分为 0.49。如果 $K=1$，A 被选中，B 被丢弃。 如果路由器的权重发生微小的变化（比如让 B 的得分变成 0.499，A 变成 0.501），选择的结果依然不变，输出结果完全没有变化。 既然输出不随权重的微小变化而变化，那么梯度就是 0。模型根本无从得知如果把 B 的分数再提高一点点跨过阈值，整体效果会不会更好。
这样看来，没有连续的梯度作为指导，整个训练过程完全偏向于利用而不是探索，大部分专家容易starving，拿不到梯度，进而拿不到训练的机会。
业界有三种solution：
1. Reinforcment learning to optimize gating policies
	把路由选择看作是离散的Action，用Policy Gradient等算法来给路由器reward，绕过直接求导
2. Stochastic perturbations
	在计算得分时加入一点随机噪声，就像在抽奖箱里搅了一下，强制去探索未被选中的专家，给他们一点梯度。
3. Heuristic ‘balancing’ losses.
	这是目前最主流的做法。既然路由器自己学不会均衡，那就人为添加一个惩罚项。如果系统监控到某个专家太忙，或者某个专家太闲，就直接在总 Loss 里加惩罚，强行逼迫路由器把 Token 均匀地分发出去。
### RL for MoEs
可以把不可微分的路由视为一个策略，然后用强化学习处理。但是事实上它不比其他方法更好。实际确实很少有人真正使用强化学习优化门控决策。
### Stochastic approximations
![[Pasted image 20260319183306.png]]
这种做法和之前的区别在于在选专家的时候不只是输入和专家向量做一下内积了，而是加了一个噪声项，噪声也是一个可学习参数，目标是模型探索与利用的平衡。随机性的引入会导致专家变得不专精，可能效果会更差，但是训练时的稳定性显然更好。
### Heuristic balancing losses
其实稀疏路由导致的问题本质上就是路由选择陷入了局部最优解，轻微的变化不能跳出这个局部最优，导致一直选择某一个专家，这个专家什么都会，其他专家什么都不会。人们最终采用的方式是对loss fuction下手，直接给它加上了一个惩罚项。在Google的Switch Transformer这篇工作中，它的loss的定义为 $\alpha \cdot N \cdot \sum_{i=1}^N f_i\cdot P_i$   ，其中 $f_i$ 就是分配给专家 $i$ 的token比例，$P_i$ 是分配给专家 $i$ 的路由概率，简单来说，前者是实际的分配情况，后者是理论上预期的分配情况。并且，loss function对于 $p_i(x)$ 的偏导数大小与其被分配到的token数量有关，获得更多token的专家在梯度反向传播的时候做出的调整更显著。该work的目标是在每个batch内部平衡好专家的使用。
![[Pasted image 20260319184048.png]]
我们来简单求个导：
$$
\begin{aligned}
\frac{\partial \text{loss}}{\partial p_i(x)} 
&= \frac{\partial}{\partial p_i(x)} \left(\alpha N \sum\limits_{j=1}^N f_jP_j\right)  \\
&\text{由于只有当j=i时，Pj中才包含pi(x)，因此}\\
&=\alpha N f_i \cdot \frac{1}{T}  \\
&= \frac{\alpha N}{T^2} \sum\limits_{x\in \mathbb{B}} \mathbb{1} \{\text{argmax}p(x)=i\}
\end{aligned}
$$
从这里就可以看出来和 $f_i$ 成正比，和我们刚刚的分析一致。
下面分析的都是DeepSeek的做法，目标仍然是每个Batch内的专家分配要平均，就得到了下面的 Per-expert balancing。 在系统层面，我们也希望每个device分配到的专家数量是平均的，因此又有了新的loss function的定义，即下面的 Per-device balancing。
![[Pasted image 20260319190413.png]]
DeepSeek V3中，提出了首个非Google提出的MoE Loss相关的想法。他们把loss function中的 Per-expert 的部分完全去掉了，直接加在了MoE组件上面，在Top-k的时候加了一组参数 $b_i$ 用来调整每个专家的概率，对于获得比较高token的专家，$b_i$ 会比较大幅度地降低它的概率，这被称为 'auxiliary loss free balancing' 。但实际上在后面还是对loss function动手了，加了一些项，用来在序列级别而不是batch级别平衡专家，被称为辅助序列的辅助损失

![[Pasted image 20260319190353.png]]
### System Side
下图展示了各种并行模式，比如Data/Model/Expert Parallelism。
![[Pasted image 20260319191814.png]]
假设在单个设备上有多个专家，可以通过块稀疏矩阵乘法的运算优化来优化并行程度。
![[Pasted image 20260319192115.png]]
下面讲到一个经典问题，为什么temperature=0时模型的输出并不是确定的，一种解释是这是MoE组件带来的额外的随机性。如下图所示，有一个batch的所有token都偏向Expert 3 ，但是每个专家所在设备的内存有限，无法加载所有token，就会发生Token Dropping。被丢掉的token不会参与MLP的运算，残差流按原样流下去，这就导致丢或不丢的情况下，模型的输出不同。在实际生产环境中，假设两个用户同时输入，token会竞争某个专家，这个竞争结果的随机性也会带来输出的随机性。
> 关于这个现象的讨论，还可以看 [Thinking Machine Blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) ，它给出了MoE以外的视角。
![[Pasted image 20260319192545.png]]
### Stability
MoE组件的微调和训练非常困难，主要原因是不稳定。有一些工作就集中于解决MoE训练时的稳定性问题。
路由计算全部使用float32，有时候还会添加一个辅助z-loss（可以看[[lec3 architectures,hyperparameters#stability tricks#Softmax]]），这是z-loss应用的一个典型场景
![[Pasted image 20260319195756.png]]
在微调时，微调MoE层很容易出现过拟合的现象，即训练集和验证集差距很大，模型的泛化能力过低。一种解决方案是在模型中交替使用密集层和稀疏层（即MoE），微调时只微调密集层。另一个解决方案就是使用大量的数据去训练，力大砖飞，这也就是DeepSeek实际的做法。
### Upcycling
这是一种用预训练模型来初始化MoE模型的方法，就是以一个低的开销把密集模型升级成稀疏模型。把预训练的密集模型的MLP层复制多份，然后加一些扰动，在这个基础上去形成一个MoE模型。
![[Pasted image 20260319200415.png]]

### DeepSeek Examples
总结DeepSeek MoE v1-v2-v3 的变化
#### v1
16B，2.8B激活。2共享专家+64细粒度专家（同时激活4组）。标准的Topk Routing，加了一个Loss辅助项，包括Per Expert和 Per Device.

![[Pasted image 20260319200627.png]]

#### v2
236B, 21B 激活。架构基本一致，只是调整了一些超参数。当专家数量增多，size变小的时候，通信成本会上升。注意到这一点，deepseek加了一个Top- M device routing。在路由前首先缩小允许选择的设备集合为前M个，控制了通信开销。另外还加了通信平衡loss，通信成本包括输入和输出成本，它们加了一个loss function控制输出通信成本。

![[Pasted image 20260319200643.png]]
#### v3
671B, 37B 激活。架构仍然没有变化。改动是把之前吐槽的Softmax归一化问题后置了，放到了TopK操作后面，这样就可以保证真正归一化了。另外，在原本归一化的位置换成了sigmoid。在Loss function中，使用了上文提到的 $b_i$ 方法和 序列级别的辅助loss。为什么要平衡单个序列的专家呢？因为训练时的序列分布一般比较可控，但是推理时的序列不可控，因此可能需要更强大的序列级别的专家平衡机制。


![[Pasted image 20260319201209.png]]
#### Bonus
DeepSeek V3的非MoE部分。教授认为既然都讲完了MoE部分，不如把剩下的也讲完（
注意力部分，引入了MLA，是基于推理阶段KVCache的优化。它把输入 $h_t$ 先投影到一个更低的维度形成 $c_t^{KV}$ ，再把这个向量拆成K和V进行缓存，这样对内存的开销就小了。即在存储到KVCache的时候压缩KV的维度，计算的时候再拼回来。（不展开了，TBD）

![[Pasted image 20260319201536.png]]


![[Pasted image 20260319201703.png]]
在Loss Function上，引入了MTP，并行预测多个token（不展开了，TBD）
![[Pasted image 20260319201711.png]]
