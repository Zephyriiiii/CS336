# Tokenizer
## Character-based tokenization
每个Unicode分配一个Token，utf-8下一个Unicode对应1-4个字节。问题在于Unicode的种类过多，导致Vocabulary 的size过大，且绝大多数的Unicode不常用，导致Vocabulary的利用率低下。
## Byte-based tokenization
粒度更细，每一个字节分配一个Token。好处是Vocabulary的size被压缩的很小（0-255），但是问题在于它根本没有对序列进行压缩，Tokenization后的token序列和原序列一样长（压缩比为1）。
## Word-based tokenization
以Word（即单词）为粒度分割Token（和NLP中的做法类似），一般可以用正则表达式匹配出来。
![[Pasted image 20260311213424.png]]
这种方法的问题在于，首先Vocabulary的size仍然是很大的。更严重的是，其size大小是不固定的，而且推理时可能遇到训练时根本没碰到的词，此时只能用一个 `UNK` Token表示。
## Byte Pair Encoding （BPE）
GPT2使用的Tokenizer。核心思想是对Tokenizer新增一个训练过程，在训练过程中对于出现频率比较高的序列组合，把他们合并成一个Token；出现频率较低的序列用多个Token表示。
GPT2是基于 Word-based 的分割方法做的。但是下面的先用Byte-based 的分割方法示范，比较简单清晰，易于理解。整个训练过程有 `num_merges` 轮，每轮进行以下操作：
1. 遍历indices，记录相邻两个token序列出现的次数(即`(token1, token2) -> count`)
2. 取出现次数最大的token对 `(token1, token2)`
3. 把他们合并起来生成一个新的token `token3 = token1,token2` ，记录到Vocabulary的256偏移后（因为Byte-based一开始只会用到前256个indices）
4. 正式merge原来的token序列，把 `token1, token2` 替换成 `token3` 
每轮训练能提升整个tokenization过程的压缩率。
训练完后会得到一个对于该Tokenizer的参数，参数包括词典Vocabulary，以及对应的Merges（记录了 `(token1, token2) -> token3` 的映射。
在使用时，encode方法会根据 Vocabulary 和 Merges 遍历整个序列，能合并的就合并。
以上实现的是基础版本的BPE，在Lab中需要做以下扩展：
- Encode时，不merge所有的对，只合并必要的合并
- 能够检测并保留特殊token
- 实现预分词，比如GPT2先基于Word-based方法实现了分词，再用BPE方法合并
- 提升分词速度
下面是slides中基础版本BPE训练的代码：
![[Pasted image 20260311215736.png]]
![[Pasted image 20260311215802.png]]
