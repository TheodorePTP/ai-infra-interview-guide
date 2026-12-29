// 单生产者单消费者无锁环形队列：acquire-release 内存序 + 牺牲一格区分空满
#include <atomic>
#include <cstddef>

template <typename T, size_t N>
class SpscRingBuffer {
    static_assert(N >= 2, "capacity must be at least 2");

public:
    static constexpr size_t capacity() { return N - 1; }   // 实际可用容量是 N-1

    // 仅生产者线程调用
    bool push(const T& v) {
        const size_t tail = tail_.load(std::memory_order_relaxed);   // 只有生产者写 tail
        const size_t next = (tail + 1) % N;
        if (next == head_.load(std::memory_order_acquire)) return false;  // 满
        buf_[tail] = v;                                              // 先写数据
        tail_.store(next, std::memory_order_release);                // 再发布 tail
        return true;
    }

    // 仅消费者线程调用
    bool pop(T& v) {
        const size_t head = head_.load(std::memory_order_relaxed);   // 只有消费者写 head
        if (head == tail_.load(std::memory_order_acquire)) return false;  // 空
        v = buf_[head];                                              // 先读数据
        head_.store((head + 1) % N, std::memory_order_release);      // 再释放槽位
        return true;
    }

private:
    alignas(64) std::atomic<size_t> head_{0};    // 分开缓存行，避免伪共享
    alignas(64) std::atomic<size_t> tail_{0};
    alignas(64) T buf_[N];
};
