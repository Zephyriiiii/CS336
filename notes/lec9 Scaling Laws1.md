之前有一部分做法是直接在大模型上微调超参数，但是这样的效率比较低，因此如果能够利用Scaling Law，就能在小的模型上微调超参数，然后外推到大的模型上。

## Scaling laws, history and background
对于数据来说，Scaling Law是和自然和合理的。
我们从统计机器学习的领域开始。Scaling Law在一定程度上反映了当我们改变数据的规模，模型应表现出特定的行为。
人们希望能有一种方法在不实际训练一个大模型的前提下预测大规模模型训练的性能。最早人们会关注data scaling，实验能够验证只要能提供足够多的数据，模型的性能就能大幅提升
![[Pasted image 20260323164250.png]]
最开始人们一直在找某种函数形式去拟合模型性能和数据规模的关系
![[Pasted image 20260323164351.png]]
## Neural (LLM) scaling behaviors

### Data Scaling

Loss和 数据规模在log-log标度的图中成线性关系。
![[Pasted image 20260323170329.png]]

如果一个函数在log-log标度下呈现线性关系，那么在正常标度上就应该是多项式关系。为什么多项式的衰减是自然的呢？下面举两个例子来说明。
![[Pasted image 20260323170512.png]]
第一，估计数据集均值。输入符合高斯分布，那么Error和n的关系在对数轴上是线性的。
![[Pasted image 20260323170643.png]]
第二，神经网络并不是简单的估计均值，理论上它能拟合任何函数。那么可以建模成以下模型。绘制出的log-log图的斜率大致为 $-1/d$ ，对于这种非参数函数类，预期会出现维度依赖性。在某种意义上，斜率几乎能够反映维度或者任务的学习难度。
![[Pasted image 20260323170803.png]]
参数 $\alpha$ 和数据内在的维度息息相关，但是数据内在维度的估计本身就是一个极其困难的问题，和整体数据建模一样困难。
![[Pasted image 20260323222457.png]]
利用Data Scaling Law可以实现很多事情，可以利用它做很多的工程决策。 
下面介绍三种进一步的Data Scaling Law研究。
#### Distribution Shift
之前分析的是数据集的大小和性能如何相关，现在分析数据集的组成如何影响性能。下图展示了数据的组成只会影响偏移量，不会影响斜率。
![[Pasted image 20260323223052.png]]

#### Scaling laws under data repetition
下面讨论的是用重复的数据训练对性能的影响。用同一份数据做多个epoch训练时，在第4个epoch后会迅速面临收益递减的问题。通过修正原来的公式（加上边际递减效应的补偿）后，可以得到有效数据量。
![[Pasted image 20260324104039.png]]
#### Data selection scaling and accounting for finiteness
把上面两个想法结合，可以研究一下训练大模型时的data scaling技巧。是重复训练一些高质量数据，还是包含新数据更好。需要在重复数据和新的低质量数据时间做 trade-off ，这种决策并不简单。
### Model Scaling
#### Architecture: transformers vs LSTMs
直接把LSTM扩展到GPT3 的规模，然后比较训练时的loss差距。实验证明无论LSTM的架构如何，都不如Transformer的表现。这里主要分析了如何对比不同架构的性能，一般都是把两个架构scale到类似规模进行比较。
#### Optimizer choice
同样，保证计算量、数据集规模类似。
#### Depth/Width
h更深的层效果更好，层数1->2提升很大，后续的提升都比较小。
#### Batch size


#### Learning Rate
