"""手写 PagedAttention 的 block allocator：free list + 引用计数 + fork（前缀共享）+ 写时复制。"""


class BlockAllocator:
    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks - 1, -1, -1))   # 栈式 free list，pop 出小块号
        self.ref = {}                                     # block_id -> 引用计数

    def alloc(self, n=1):
        """分配 n 个物理块，引用计数置 1；不够时整批失败，不会半分配泄漏。"""
        if len(self.free) < n:
            raise RuntimeError("out of KV blocks")
        out = [self.free.pop() for _ in range(n)]
        for b in out:
            self.ref[b] = 1
        return out

    def fork(self, block_ids):
        """前缀共享：子序列与父序列指向同一批物理块，引用计数 +1。"""
        for b in block_ids:
            if b not in self.ref:
                raise KeyError("fork 了未分配的块: %d" % b)
            self.ref[b] += 1
        return list(block_ids)

    def free_blocks(self, block_ids):
        """释放一批块；只有引用计数归零才真正回到 free list。"""
        for b in block_ids:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                del self.ref[b]
                self.free.append(b)

    def writable(self, block_ids, pos):
        """写第 pos 个块之前调用：被共享（ref>1）就先复制一份（copy-on-write），返回可写块 id。"""
        b = block_ids[pos]
        if self.ref[b] == 1:
            return b
        nb = self.alloc(1)[0]
        self.ref[b] -= 1
        block_ids[pos] = nb
        return nb


if __name__ == "__main__":
    a = BlockAllocator(4)
    p = a.alloc(3)
    assert p == [0, 1, 2] and len(a.free) == 1 and len(a.ref) == 3
    c = a.fork(p)                                     # 前缀共享：两个序列共用这 3 个块
    assert all(a.ref[b] == 2 for b in p)
    nb = a.writable(c, 2)                             # 子序列要改第 3 个块 -> 触发 copy-on-write
    assert nb == 3 and c == [0, 1, 3] and a.ref[2] == 1 and a.ref[3] == 1
    a.free_blocks(p)                                  # 父序列结束：共享块计数 2 -> 1，不回收
    assert set(a.ref) == {0, 1, 3} and len(a.free) == 1
    a.free_blocks(c)                                  # 子序列结束：全部归零
    assert len(a.ref) == 0 and len(a.free) == 4
    try:
        a.alloc(5)
        raise AssertionError("应当抛出 OOM")
    except RuntimeError:
        pass
    print("block_allocator ok")
