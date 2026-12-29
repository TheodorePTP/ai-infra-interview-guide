"""手写 LRU 前缀缓存（prefix cache）：哈希表 + 双向链表，Python 里 OrderedDict 就够。"""
from collections import OrderedDict


class PrefixCache:
    def __init__(self, capacity):
        self.cap = capacity
        self.od = OrderedDict()                         # key(块哈希) -> kv

    def get(self, key):
        if key not in self.od:
            return None
        self.od.move_to_end(key)                        # 命中后移到队尾 = 最近使用
        return self.od[key]

    def put(self, key, kv):
        if key in self.od:
            self.od.move_to_end(key)                    # 更新已有 key，不增加占用
        self.od[key] = kv
        if len(self.od) > self.cap:
            self.od.popitem(last=False)                 # 淘汰队头 = 最久未使用

    def __len__(self):
        return len(self.od)


if __name__ == "__main__":
    c = PrefixCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1                              # a 变成最近使用
    c.put("c", 3)                                       # 淘汰最久未使用的 b
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    c.put("a", 10)                                      # 更新已有 key 不增加容量
    assert len(c) == 2 and c.get("a") == 10
    print("prefix_cache ok")
