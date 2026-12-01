#pragma once
#include "pipeline/ring.hpp"
#include <chrono>
#include <atomic>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace maizvision::pipeline {
// HTTP producers never call MPI. Only pump() (one dedicated thread) owns
// requests and their backing buffers, even after an HTTP waiter times out.
class Dispatcher {
    using Clock = std::chrono::steady_clock;
    struct Job {
        FrameHeader header{};
        std::vector<uint8_t> jpeg;
        std::promise<ResultHeader> promise;
        Clock::time_point deadline;
        MPI_Request sends[2]{MPI_REQUEST_NULL, MPI_REQUEST_NULL};
        bool answered = false;
    };
    std::mutex mutex;
    std::deque<std::shared_ptr<Job>> queue;
    std::map<int,std::shared_ptr<Job>> active;
    static constexpr size_t capacity = 4, slots = 2;
public:
    std::atomic<unsigned> dropped{0};
    std::atomic<bool> stopping{false};
    std::future<ResultHeader> submit(FrameHeader h, std::vector<uint8_t> bytes, Clock::time_point deadline) {
        auto j = std::make_shared<Job>();
        j->header = h; j->jpeg = std::move(bytes); j->deadline = deadline;
        auto future = j->promise.get_future();
        std::lock_guard<std::mutex> lock(mutex);
        if (queue.size() == capacity) {
            queue.front()->promise.set_exception(std::make_exception_ptr(std::runtime_error("queue_full")));
            queue.pop_front(); ++dropped;
        }
        queue.push_back(j); return future;
    }
    void pump() {
        while (!stopping || !active.empty()) {
            int flag = 0; MPI_Status s{};
            MPI_Iprobe(MPI_ANY_SOURCE,kTagResult,MPI_COMM_WORLD,&flag,&s);
            if (flag) {
                ResultHeader r{}; recvResult(s.MPI_SOURCE,r);
                auto it = active.find(r.frameId);
                if (it != active.end() && !it->second->answered) {
                    it->second->answered = true; it->second->promise.set_value(r);
                }
            }
            for (auto it = active.begin(); it != active.end();) {
                int sent = 0; MPI_Testall(2,it->second->sends,&sent,MPI_STATUSES_IGNORE);
                if (sent && it->second->answered) it = active.erase(it); else ++it;
            }
            if (active.size() < slots && !stopping) {
                std::shared_ptr<Job> j;
                { std::lock_guard<std::mutex> lock(mutex);
                  if (!queue.empty()) { j = queue.front(); queue.pop_front(); } }
                if (j && Clock::now() < j->deadline) {
                    active.emplace(j->header.frameId,j);
                    MPI_Isend(&j->header,sizeof(FrameHeader),MPI_BYTE,1,kTagFrame,MPI_COMM_WORLD,&j->sends[0]);
                    MPI_Isend(j->jpeg.data(),j->header.jpegSize,MPI_BYTE,1,kTagFrame,MPI_COMM_WORLD,&j->sends[1]);
                    continue;
                } else if (j) ++dropped;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};
}
