#pragma once

#include "vector/vector_repository.hpp"

#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace mse {

// Callers must exclude readers and other writers throughout insertion.
// Register each inverse before its first throwing mutation.
class AddTransaction {
public:
    AddTransaction(VectorRepository& repository, std::size_t previous_width) noexcept
        : repository_(repository), previous_width_(previous_width) {}
    AddTransaction(const AddTransaction&) = delete;
    AddTransaction& operator=(const AddTransaction&) = delete;

    template<class Undo>
    void record(Undo&& undo) {
        static_assert(std::is_nothrow_invocable_v<Undo&>);
        undo_.emplace_back(std::forward<Undo>(undo));
    }

    template<class T>
    void trackAppend(std::vector<T>& values) {
        record([&values, size = values.size()]() noexcept { values.resize(size); });
    }

    void commit() noexcept { committed_ = true; }

    ~AddTransaction() {
        if (committed_) return;
        for (auto it = undo_.rbegin(); it != undo_.rend(); ++it) (*it)();
        repository_.undoLastAdd(previous_width_);
    }

private:
    VectorRepository& repository_;
    std::size_t previous_width_;
    bool committed_ = false;
    std::vector<std::function<void()>> undo_;
};

} // namespace mse
