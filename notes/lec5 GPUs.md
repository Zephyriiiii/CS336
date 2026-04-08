## How GPUs work and important parts
### GPU和CPU的区别
GPU比CPU少了对逻辑组件的需求，比如分支跳转等，但是有大量小的ALU；CPU的目的是减少单条指令的延迟，让任务能够被快速提交；GPU的目的是优化吞吐量，即一段时间内提交的总指令数
![[Pasted image 20260322140324.png]]
### GPU的内部组件
以A100 GPU为例，里面以SM（streaming multiprocessors）为单位，共有128个SM，每个SM中有很多SP（streaming processor），他们能并行地执行线程。可以理解成SM本身有控制逻辑，决定执行内容并操作。每个SP能够执行大量线程，他们对不同的数据执行同一条指令。
![[Pasted image 20260322140659.png]]
另外，内存和SM的距离越近，其速度越快。L1和shared memory在SM内部；L2 cache在边缘；global memory在GPU外面的memory chip上面。
![[Pasted image 20260322141636.png]]
### Execution model of a GPU
区分 Block, Warp, Threads。CUDA程序会把线程分为多个block，每个block含有多个warp，warp是线程的束。每一个block会被分配到一个SM中，每一个warp里面的所有线程执行的都是同一条指令，但是数据不同。这就是重要的 SIMT 概念（Single Instruction , Muitiple Threads），因此warp是GPU的硬件调度单位，GPU向warp发指令而不是thread，一个warp大概有32个thread。
![[Pasted image 20260322142040.png]]

### Memory model of a GPU
GPU上的代码可以读写寄存器/各种内存；Host的代码一般只能读写global and constant的内存。跨block的内存访问必须通过global memory。由于thread间的数据不同，因此每个thread要有自己的寄存器
![[Pasted image 20260322142726.png]]
### Scaling
对于GPU来说，Compute的Scaling比memory scaling快，这说明现在以及后续内存将成为瓶颈而不是FLOPs。
## Making ML workloads fast on a GPU
### Roofline model
如下图，当处于斜线部分时，整体的吞吐量是内存受限的，因此我们的目标是尽量让计算过程处于右侧的平稳过程，充分利用算力，不被内存瓶颈限制。
![[Pasted image 20260322143707.png]]
因此，下面会提出很多优化的思路和方法。第一个方法和指令序列有关，后续的方法全部和内存有关，因为我们要尽量避免陷入memory bound的情况。
### Control divergence
之前我们提到，同一warp中的所有thread执行相同指令，应用于不同数据。但是如果有一个条件语句块，有一部分数据满足分支A，一部分满足分支B，就会强行出现指令的分叉，怎么办呢？实际上，如图所示，前四个thread要执行A B，后四个要执行XY，那么在执行A时，就会让后四个thread休眠，串行执行这些不同指令。从中可以看出，分支指令对于GPU的并行性是非常不友好的。
![[Pasted image 20260322144649.png]]
### Low precision computation
不同精度的数值在内存中存储的大小不同。如图，对于ReLU(x) 的操作，x的精度分别为float32 和 float16 时的Memory access和Intensity完全不同，前者是后者的两倍。因此低精度运算能够以非常简单的操作快速降低计算成本，提高整体的吞吐量。
![[Pasted image 20260322145137.png]]
但是低精度也会带来很多问题（正如其名，其精度很低）因此设计哪些部分可以用低精度降低开销，哪些部分不能就是非常重要的问题了。如图，一些操作可能需要高精度，比如一个大数加一个很小的数；比如一些指对数的数值操作如softmax，normalization；一些操作可能需要更高的数值范围，比如指对数操作，计算损失函数等。
![[Pasted image 20260322145437.png]]
### Operator fusion
算子融合也是大家很容易想到的。既然我们知道Compute发展的比memory快，那么我们可以通过增加算子的复杂程度，降低内存访问次数，进而在整体上提升执行效率。如果一系列的操作之间的依赖的数据很少，仅占用少量内存，那么完全可以在sharedmemory或者寄存器上暂存这些数据，形成一个大的算子。这可以通过 torch.compile 等方法来实现。
![[Pasted image 20260322145826.png]]

### Recomputation
和算子融合的思路差不多，通过引入计算的冗余减少内存访问次数。在经典的前向/反向过程中，反向传播过程计算梯度需要存储前向过程中的激活值。如图，假设有两层中间激活值，我们在算前向的时候就需要存下s1,s2，一共需要1次read+3次write；反向时还需要从内存中读出这些激活值，一共需要3次read+1次write。那么现在的优化思路就很清楚了，我们不存前向的激活值，而是在反向的过程中重新算一遍每一层的激活值，这样就能省下绝大部分的内存访问开销。
![[Pasted image 20260322150648.png]]
如图，优化后，前向只需要1次read+1次write；反向需要两次read+1次write。是原始的5/8
![[Pasted image 20260322150945.png]]
### Memory coalescing and DRAM
DRAM的读取是 burst 的，即一次读取返回多个bytes，我们可以利用这个性质做优化。
比如一共4G的内存，每128B分成一个burst section，对该section的一个byte的读，DRAM会返回该section的所有bytes。
![[Pasted image 20260322151145.png]]
那下面以矩阵乘法为例。如果这些thread是按行读取的，即一个thread读一行的数据，那么完全不会利用到DRAM的burst mode的优化，因为不同行的数据不是连续存储的。并且由于thread的内存访问基本都是同时发生的，列的数据是相邻存储的，那么每个thread分一列就可以完美利用busrt mode的优化了，每一行只需要一次内存访问，总共的内存访问次数减小了row倍。

![[Pasted image 20260322151420.png]]
### Tiling
最重要，最核心，也是最难理解的点。基本的思路就是对数据做分组。在没有tiling的版本中，矩阵乘法过程是很低效的，如图，在这个$2*2$矩阵的计算过程中，每一行/列都会被重复读取一遍。这些读取是发生在 global memory 中的，因此很慢。下面来看tiling后的版本。
![[Pasted image 20260322151717.png]]

tiling后，我们不能避免重复的读取（因为数学上矩阵乘法的定义就是这样的），但是我们可以把读取从 global memory 移到 shared memory中，这能带来极大的速度提升。如图，现在的计算过程就是先读$M_{0,0}$ 块，分别和 $N_{0,0}$ 和 $N_{2,0}$ 块相乘。那么在这两个小矩阵乘法前后，$M_{0,0}$ 是一直被存储在 shared memory中的，没有发生对global memory的重复读取，其实本质上就是利用了空间局部性 
![[Pasted image 20260322151922.png]]
在没有tiling的版本中，每一个输入都要被从global memory中读入N次；引入tiling后，每一个块要被从global memory中读入N次，相当于块中每一个元素之需要被从 global memory中读入 N/T 次。
![[Pasted image 20260322152519.png]]
到这里tiling还是很好理解的，那么复杂性源于什么呢？主要是两个部分。
#### Complexities1: tile size
矩阵的大小可能非常畸形，如 $256*257$ ，那么就没法很好的tiling，最后一块非常稀疏，导致被分配到这些块的thread利用率很低。那么是否之需要按需动态平均分配tile size就好了呢？理论上是这样的，但是tile size不能随便改。首先，要考虑合并内存访问的性能影响；要考虑tile size不能超过 shared memory大小；最后是可能矩阵维度非常畸形根本没法整除。
![[Pasted image 20260322152934.png]]
#### Complexities2: memory alignment

![[Pasted image 20260322153328.png]]
burst section的大小和矩阵的大小可能不是契合的很好的。假设一个burst section的大小能够整除矩阵大小，那么所有burst读出来的数据和tile都是对齐的。但是如果矩阵多了一列呢？从第二行开始就会像图中一样产生错位，产生额外的内存访问次数，不能像之前一样一行（或者说一个tile中的一行）读一次。如果多了一次读取，那么相当于就是翻倍了内存访问次数，对性能的影响是很大的。由于矩阵的大小我们完全不可控，因此一个简单的做法就是做padding，让它补齐到burst section的倍数。
## Flash Attention
应用上面的知识理解 Flash Attention 做的优化。先回顾一下传统的Attention计算，它一共需要做三次矩阵乘法和一次softmax。因此优化的思路就可以分为：优化矩阵乘法；优化softmax。
![[Pasted image 20260322154254.png]]
### tiling for the KQV matrix multiply
在矩阵乘法上，他们只是用了分块矩阵乘法，即tiling的思想，让重复内存访问从global的变成shared memory的。一块一块地拼出最后的结果。由于和V的乘法也是分块的，那么问题就在于softmax要怎么办？softmax需要归一化所有的数值，但是分块和V相乘前我就要算出softmax对分块的QK的结果，因此我们需要一个在线的softmax算法。

![[Pasted image 20260322154557.png]]
### incremental computation of the softmax
下面的算法把softmax变成在线算法来支持tile后的QKV矩阵乘法。主要就是分母是每个元素的指数求和，这个和需要动态维护。当然，最后分块算完后输出的时候需要把前面所有块的分母做一个 rescale，换成最后的分母。
![[Pasted image 20260322154934.png]]

### the forward pass of flash attention
flash attention的前向如下，就是我们刚刚分析的tile QKV乘法+online softmax。当然，他们还对指数运算算子做了融合，并且在反向传播的时候使用了逐tile的recompute技术。这些都被我们上面的分析 coverd。
![[Pasted image 20260322155144.png]]