
下图展示了GPU的memory hierarchy
1. single node , single GPU : L1 cache / shared memory
2. single node, single GPU : HBM
3. single node, multi-GPU : NVLink
4. Multi-node, multi-GPU : NVSwitch
![[Pasted image 20260405135642.png]]
## building blocks of distributed communication/computation
### collective operations
collective operations 是分布式编程中的一系列原语，实际上在上一个lecture里面也介绍了。
![[Pasted image 20260405140211.png]]
![[Pasted image 20260405140222.png]]
### torch distributed
#### Hardware
传统的硬件布局中，比如家用网络，GPU间的布局可能如下图所示。每个电脑内部的GPU通过PCIe总线和CPU交互；电脑之间的GPU通过Ethernet交互。
![[Pasted image 20260405140624.png]]
现代的布局中，同一个Node里面的GPU通过NVLink直接相连，可以绕过CPU；不同Node的GPU可以通过NVSwitch相连，可以绕过Ethernet。
![[Pasted image 20260405140729.png]]
#### NVIDIA Collective Communication Libarary (NCCL)
一个软件库，把Collective Operation转换成实际在GPU之间传输的包。它会检测硬件的实际拓扑结构，优化GPU之间通信的路径，运行CUDA kernel来收发数据。
#### PyTorch distributed library (torch.distributed)
NCCL还是太低层了，更常用的是用python直接写的PyTorch的分布式训练库，提供了清晰的Collective Operation的接口，并且支持多种硬件后端比如gloo（CPU），nccl（GPU）等。下面提供了一个使用示例，用distributed库做了 all reduce , reduce-scatter + all-gather 操作。

```python
def collective_operations_main(rank: int, world_size: int):
	"""This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
	setup(rank, world_size) # 互相发现
	
	# All-reduce
	dist.barrier() # 会等待所有进程都到达这一行，即同步
	
	# Both input and output
	tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank 
	
	# 做all reduce，执行不同进程张量的相加
	dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False) 
	
	# Reduce-scatter
	dist.barrier()
	
	input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank # Input
	output = torch.empty(1, device=get_device(rank))
	
	dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
	
	# All-gather
	dist.barrier()
	input = output # Input is the output of reduce-scatter
	output = torch.empty(world_size, device=get_device(rank))
	dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
	
	# Indeed, all-reduce = reduce-scatter + all-gather!
	cleanup()
```


### benchmarking
分别测试一下 all-reduce 和 reduce-scatter 的性能。
#### all reduce
程序就不展示了，直接贴结果。
![[Pasted image 20260405142628.png]]

#### reduce-scatter
![[Pasted image 20260405142641.png]]


## distributed training
主要内容和上一讲差不多，但是都给了一些基本代码来演示每种并行策略的实现。
### data parallelism
相当于把数据切开了
![[Pasted image 20260405143146.png]]
来看一下实际的代码。
```python
def data_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_steps: int):
	setup(rank, world_size)
	
	# Get the slice of data for this rank 
	# (in practice, each rank should load only its own data)
	batch_size = data.size(0)
	num_dim = data.size(1)
	# 每个device分到多少batch
	local_batch_size = int_divide(batch_size, world_size)
	# 为每个device加载自己的数据，相当于把全部data split给所有device
	start_index = rank * local_batch_size
	end_index = start_index + local_batch_size
	data = data[start_index:end_index].to(get_device(rank))
	
	# Create MLP parameters params[0], ..., params[num_layers - 1] 
	# (each rank has all parameters)
	params = [get_init_params(num_dim, num_dim, rank) for i in range(num_layers)]
	
	# Each rank has own optimizer state
	optimizer = torch.optim.AdamW(params, lr=1e-3) 
	
	for step in range(num_steps):
		# Forward pass
		x = data
		for param in params:
			x = x @ param
			x = F.gelu(x)
		loss = x.square().mean() # Loss function is average squared magnitude
		
		# Backward pass
		loss.backward()
		
		# Sync gradients across workers
		# (only difference between standard training and DDP)
		# 在更新参数前，需要同步所有梯度，这样每个device都有全部的参数、梯度、优化器状态
		for param in params:
			dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)
		
		# Update parameters
		optimizer.step()
		print(...)
	cleanup()
```
可以看看运行结果，所有device都状态都是一致的。
![[Pasted image 20260405143834.png]]
> 没有做任何ZeRO优化
### tensor parallelism
把大矩阵拆成小矩阵
![[Pasted image 20260405143911.png]]
实现的前向传播代码如下：
```python
def tensor_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int):
	setup(rank, world_size)
	data = data.to(get_device(rank))
	batch_size = data.size(0)
	num_dim = data.size(1)
	local_num_dim = int_divide(num_dim, world_size) # Shard `num_dim`
	
	# Create model (each rank gets 1/world_size of the parameters)
	params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]
	
	# Forward pass
	x = data
	for i in range(num_layers):
		# Compute activations (batch_size x local_num_dim)
		x = x @ params[i] # Note: this is only on a slice of the parameters
		x = F.gelu(x)
		
		# Allocate memory for activations
		#  (world_size x batch_size x local_num_dim)
		activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
		
		# Send activations via all gather
		# 要把每个device的激活值共享
		dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
		
		# Concatenate them to get batch_size x num_dim
		# 把激活值拼成一个原始尺寸大小的矩阵
		x = torch.cat(activations, dim=1)
	print(...)
	# Backward pass: homework exercise
	cleanup()
```
![[Pasted image 20260405143957.png]]
### pipeline parallelism
每个rank拿到一些层，把所有激活值进行通信
![[Pasted image 20260405144317.png]]
```python
def pipeline_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_micro_batches: int):
	setup(rank, world_size)
	# Use all the data
	data = data.to(get_device(rank))
	batch_size = data.size(0)
	num_dim = data.size(1)
	# Split up layers
	local_num_layers = int_divide(num_layers, world_size)
	
	# Each rank gets a subset of layers
	local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]
	
	# Forward pass
	# Break up into micro batches to minimize the bubble
	micro_batch_size = int_divide(batch_size, num_micro_batches) # @inspect micro_batch_size
	if rank == 0:
		# The data
		micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
	else:
		# Allocate memory for activations
		micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank)) for _ in range(num_micro_batches)]
	
	for x in micro_batches:
		# Get activations from previous rank
		# 从负责上一层的rank中拿到激活值
		if rank - 1 >= 0:
			dist.recv(tensor=x, src=rank - 1)
		
		# Compute layers assigned to this rank
		for param in local_params:
			x = x @ param
			x = F.gelu(x)
		# 把激活值送到下一个rank上
		if rank + 1 < world_size:
			print(...)
			dist.send(tensor=x, dst=rank + 1)
	
	# Not handled: 
	# overlapping communication/computation to eliminate pipeline bubbles
	# Backward pass: homework exercise
	cleanup()
```

![[Pasted image 20260405144625.png]]