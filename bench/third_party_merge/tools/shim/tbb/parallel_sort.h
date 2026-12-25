// Minimal stand-in for <tbb/parallel_sort.h>, used only to compile the RNSM code (hnswlib/mergealg.h) without oneTBB.
// mergealg.h calls tbb::parallel_sort only in MergeHierarchicalNSW::construct_blocks, which the RGTM and NGM merge
// paths do not call (RGTM uses greedy_construct_blocks); a sequential std::sort keeps the name resolvable.
#pragma once
#include <algorithm>
namespace tbb {
template <typename It, typename Cmp>
void parallel_sort(It first, It last, const Cmp& cmp) { std::sort(first, last, cmp); }
template <typename It>
void parallel_sort(It first, It last) { std::sort(first, last); }
}  // namespace tbb
