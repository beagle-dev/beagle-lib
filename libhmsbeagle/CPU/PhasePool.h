/*
 * PhasePool.h
 *
 * Copyright 2026 Phylogenetic Likelihood Working Group
 * This file is part of BEAGLE.
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 *
 * TEST (BEAGLE_FLAG_PARALLELOPS_CONTRACT): a fork-join pool for the independent steps of one contraction phase.
 * run(n, f) calls f(i) for i in [0, n): the calling thread takes i = 0, T + 1, ..., worker w takes i = w, w + T + 1,
 * ..., and run returns once every worker has finished the phase. Workers spin for a while between phases (phases
 * follow each other within microseconds) and then sleep until the next one.
 */

#ifndef __BEAGLE_PHASE_POOL_H__
#define __BEAGLE_PHASE_POOL_H__

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace beagle {

class PhasePool {
public:
    explicit PhasePool(int workers) : stride(workers + 1) {
        for (int w = 1; w <= workers; w++)
            threads.emplace_back(&PhasePool::work, this, w);
    }

    ~PhasePool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto& t : threads)
            t.join();
    }

    int size() const { return stride; }

    void run(int n, const std::function<void(int)>& f) {
        if (threads.empty() || n <= 1) {
            for (int i = 0; i < n; i++)
                f(i);
            return;
        }
        fn = &f;
        count = n;
        finished.store(0);
        {
            std::lock_guard<std::mutex> lock(mutex);
            generation.fetch_add(1);
        }
        cv.notify_all();
        for (int i = 0; i < n; i += stride)
            f(i);
        while (finished.load() < stride - 1)
            std::this_thread::yield();
    }

private:
    void work(int w) {
        int seen = 0;
        for (;;) {
            int spins = 0;
            while (generation.load() == seen && !stop) {
                if (++spins < (1 << 16)) {
                    std::this_thread::yield();
                } else {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [&] { return generation.load() != seen || stop; });
                }
            }
            if (stop)
                return;
            seen = generation.load();
            const std::function<void(int)>& f = *fn;
            for (int i = w; i < count; i += stride)
                f(i);
            finished.fetch_add(1);
        }
    }

    const int stride; // the workers and the calling thread
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<int> generation{0};
    std::atomic<int> finished{0};
    std::atomic<bool> stop{false};
    const std::function<void(int)>* fn = nullptr;
    int count = 0;
};

} // namespace beagle

#endif // __BEAGLE_PHASE_POOL_H__
