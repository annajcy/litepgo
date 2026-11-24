#pragma once

#include <stdexcept>
#include <utility>
#include <vector>

namespace litepgo::common {

// Disjoint sets of integer IDs in [0, count), with path compression and union by size.
class DisjointSet {
  public:
    explicit DisjointSet(int count) {
        if (count < 0)
            throw std::invalid_argument("DisjointSet requires a nonnegative count");
        links_.assign(count, -1);
    }

    int find(int id) {
        int root = id;
        while (links_.at(root) >= 0)
            root = links_[root];
        while (id != root) {
            const int parent = links_[id];
            links_[id] = root;
            id = parent;
        }
        return root;
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return;
        if (links_[a] > links_[b])
            std::swap(a, b);
        links_[a] += links_[b];
        links_[b] = a;
    }

  private:
    std::vector<int> links_; // Root entries store the negative set size.
};

} // namespace litepgo::common
