## benchmarking and profiling
### benchmarking
编写高性能代码务必要做好性能分析，做好端到端的benchmarking。benchmark 主要测量了整体运行的时间。
benchmark需要warmup，因为我们往往更关心程序稳定运行时的耗时。如果在python中写计时代码，真正的代码被分发到CUDA kernel，然后被交付到GPU，CPU会异步地继续往下执行，从中可以发现我们的benchmark并没有实际上测量GPU的执行时间。这时候可以使用 `torch.cuda.synchronize` 来同步CPU和GPU，实际上是CPU等待CUDA thread结束（当然也可能是GPU在等CPU）。
### profilling
profiling（性能分析）的粒度更细，能告诉我们哪里花了多少时间，即某个组件某段代码的耗时。torch有很好的built-in profiler，可以看几个例子：
![[Pasted image 20260322193205.png]]

![[Pasted image 20260322193218.png]]

![[Pasted image 20260322193336.png]]

不同规模的矩阵对于同一个操作调用的也会是不同的CUDA代码实现，比如更小的 128维矩阵乘法：
![[Pasted image 20260322193705.png]]
上面的操作基本上都是基本操作，把一个单一操作挪到GPU上执行，只在GPU中执行一个步骤，下面来看一些复杂操作。
首先是Cdist，生成两组向量之间的欧氏距离。操作包括点积、开根号等。从图中可以看出，他分解出了多个子操作，包括矩阵乘法、cat、CatArrayBatchCopy、pow、sum等。
![[Pasted image 20260322194352.png]]
下面是更熟悉的Gelu和Softmax。
![[Pasted image 20260322194626.png]]
![[Pasted image 20260322194638.png]]

最后是MLP的前向和反向操作。
![[Pasted image 20260322194706.png]]
后面讲了如何用Nsight Systems做非常具体的性能分析，这里我就不复现了，有空再说。

## Kernel fusion 
### Motivation
下面会编写GeLU代码以及用多种方式写ReLU的kernel代码。首先对比两种GeLU实现，一种是pytorch的实现， 一种是手动的实现：
![[Pasted image 20260322203547.png]]
对这两种实现做性能测试，benchmark得到的整体时间差了七倍多接近八倍。
![[Pasted image 20260322203646.png]]
做Profiling可以看到具体的CUDA操作情况，可以看到Pytorch把gelu融合成一个算子，原子性地完成了整个GeLU操作，不需要多次内存访问。
![[Pasted image 20260322203735.png]]
![[Pasted image 20260322203804.png]]
下面尝试通过kernel代码编写优化手动的gelu到接近pytorch实现的水平。

### CUDA
我们会使用C++的API，用C++编写CUDA内核（并非在最底层写代码）。 CUDA是C++用来管理GPU的一组API，简单的来说，它实现的功能就是我们编写 `f(i)` ，它对于向量/矩阵中的所有元素都计算 `f(i)` ，实现并行性。
具体来说，我们先定义一个grid，里面有很多thread，thread又可以按block为单位划分。我们需要用 `(blockIdx, blockDim, threadIdx)` 三元组来定位 `i` 在矩阵/向量中的位置。下面是示例代码，为了实现CUDA算子，我们需要先实现一个warpper：
```c++
inline unsigned int cdiv(unsigned int a, unsigned int b) {
	// Compute ceil(a / b)
	return (a + b - 1) / b;
}
torch::Tensor gelu(torch::Tensor x) {
	TORCH_CHECK(x.device().is_cuda());
	TORCH_CHECK(x.is_contiguous());
	// Allocate empty tensor
	torch::Tensor y = torch::empty_like(x);
	// Determine grid (elements divided into blocks)
	int num_elements = x.numel();
	int block_size = 1024;  // Number of threads
	int num_blocks = cdiv(num_elements, block_size);
	// Launch the kernel
	gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), num_elements);
	C10_CUDA_KERNEL_LAUNCH_CHECK();  // Catch errors immediately
	return y;
}
```
先判断x是否在GPU上，且内存是否连续（如果不连续就无法用index准确定位元素）。然后在GPU上开一块新的连续内存y，形状和x一致，赋值为0.接着以1024为blocksize去拆分x，然后调用真正的算子 `gelu_kernel` 执行GeLU运算。下面是 `gelu_kernel` 的实现。
```c++
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
__global void gelu_kernel(float* in, float* out, int num_elements) {
	// Get the index into the tensor
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < num_elements) {  
		// To handle the case when n < numBlocks * blockDim
		// Do the actual computation
		out[i] = 0.5 * in[i] * (1.0 + tanh(0.79788456 * (in[i] + 0.044715 * in[i] * in[i] * in[i])));
	}
}
```
`__global` 是CUDA对于算子的定义要求。首先，从三元组`(blockIdx, blockDim, threadIdx)` 生成下标 `i` （注意，这里对于运行时的每个block、thread来说，`i` 的值都是不同的，因此实现了SIMT的效果），接着进行越界检查，检查通过后执行实际的ReLU计算。
然后编译CUDA代码，把它和Python的module绑定后即可使用。
![[Pasted image 20260323001720.png]]
### Triton
Triton是OpenAI在2021年开发的Python语言的编写管理GPU的代码的工具。它更关注Block而不是Thread。与CUDA的区别如图，可见Triton有更智能的编译器，能够自动完成内存合并、Shared Memory管理、SMs内调度的工作。
![[Pasted image 20260323001955.png]]
整个Triton算子的写法和CUDA尽量保持一致，先写一个warpper：
```python
def triton_gelu(x: torch.Tensor):
	assert x.is_cuda
	assert x.is_contiguous()
	# Allocate output tensor
	y = torch.empty_like(x)
	# Determine grid (elements divided into blocks)
	num_elements = x.numel()
	block_size = 1024 # Number of threads
	num_blocks = triton.cdiv(num_elements, block_size)
	triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=block_size)
	return y
```
先确认x在GPU上，且内存连续，然后算好block size，调用 `triton_gelu_kernel` 。其真正算子的代码如下：
```python
@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
	# Input is at `x_ptr` and output is at `y_ptr`
	# | Block 0 | Block 1 | ... |
	# BLOCK_SIZE num_elements
	pid = tl.program_id(axis=0)
	block_start = pid * BLOCK_SIZE
	# Indices where this thread block should operate
	offsets = block_start + tl.arange(0, BLOCK_SIZE)
	# Handle boundary
	mask = offsets < num_elements
	# Read
	x = tl.load(x_ptr + offsets, mask=mask)
	# Approx gelu is 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
	# Compute (tl.tanh doesn't exist, use tanh(a) = (exp(2a) - 1) / (exp(2a) + 1)
	a = 0.79788456 * (x + 0.044715 * x * x * x)
	exp = tl.exp(2 * a)
	tanh = (exp - 1) / (exp + 1)
	y = 0.5 * x * (1 + tanh)
	# Store
	tl.store(y_ptr + offsets, y, mask=mask)
```
先把offset算好，然后把里面的数读出来赋值给 x，接着计算GeLU赋值给y，再用一次内存写把结果写入对应位置。

### Torch Compile
编写kernel代码是复杂的，编写高性能的kernel代码更是苦难，因此torch提供了一个JIT来把一段python代码编译成triton的kernel代码，非常方便。我们用compile编译一个用普通python写的GeLU代码：
```python
compiled_gelu = torch.compile(manual_gelu)
```
这样就可以了，并且这个JIT编译出的代码性能不差，一般比我们手动写的triton代码性能要好

### triton softmax
我们前面实现的算子都是对每个元素做相同操作，不涉及元素间的依赖。但是有部分操作需要进行跨元素操作，比如softmax的分母需要算每行所有元素的指数和，这种情况下我们要怎么设计和实现kernel呢？
先看看不通过kernel代码的简单实现。
```python
def manual_softmax(x: torch.Tensor):
	# M: number of rows, N: number of columns
	M, N = x.shape
	# Compute the max of each row (MN reads, M writes)
	x_max = x.max(dim=1)[0]
	# Subtract off the max (MN + M reads, MN writes)
	x = x - x_max[:, None]
	# Exponentiate (MN reads, MN writes)
	numerator = torch.exp(x)
	# Compute normalization constant (MN reads, M writes)
	denominator = numerator.sum(dim=1)
	# Normalize (MN reads, MN writes)
	y = numerator / denominator[:, None]
	# Total: 5MN + M reads, 3MN + 2M writes
	# In principle, should have MN reads, MN writes (speedup of 4x!)
	return y
```
先减去一行中的最大值，然后求指数，求和得到分母，再乘上分子得到y后输出。
下面写triton kernel的代码。
```python
def triton_softmax(x: torch.Tensor):
	# Allocate output tensor
	y = torch.empty_like(x)
	# Determine grid
	M, N = x.shape # Number of rows x number of columns
	block_size = triton.next_power_of_2(N) # Each block contains all the columns
	num_blocks = M # Each block is a row
	# Launch kernel
	triton_softmax_kernel[(M,)](
		x_ptr=x, y_ptr=y,
		x_row_stride=x.stride(0), y_row_stride=y.stride(0),
		num_cols=N, BLOCK_SIZE=block_size
	)
	return y
```
我们把block size定为col的大小，这样相当于把一行分给一个block，这样再调用真正的处理一行的softmax的算子 `triton_softmax_kernel` ：
```python
@triton.jit
def triton_softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, num_cols, BLOCK_SIZE: tl.constexpr):
	assert num_cols <= BLOCK_SIZE
	# Process each row independently
	row_idx = tl.program_id(0)
	col_offsets = tl.arange(0, BLOCK_SIZE)
	# Read from global memory
	x_start_ptr = x_ptr + row_idx * x_row_stride
	x_ptrs = x_start_ptr + col_offsets
	x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))
	# Compute
	x_row = x_row - tl.max(x_row, axis=0)
	numerator = tl.exp(x_row)
	denominator = tl.sum(numerator, axis=0)
	y_row = numerator / denominator
	# Write back to global memory
	y_start_ptr = y_ptr + row_idx * y_row_stride
	y_ptrs = y_start_ptr + col_offsets
	tl.store(y_ptrs, y_row, mask=col_offsets < num_cols)
```
所以这种涉及多个元素的运算的算子的kernel代码需要做一些额外设计。
