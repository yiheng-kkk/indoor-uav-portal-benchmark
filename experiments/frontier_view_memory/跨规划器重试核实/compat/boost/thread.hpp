#pragma once
#include <mutex>
// Costmap2D only uses these two Boost lock interfaces. Both have recursive semantics.
namespace boost {
using recursive_mutex = std::recursive_mutex;
template<class Mutex>
using unique_lock = std::unique_lock<Mutex>;
}
