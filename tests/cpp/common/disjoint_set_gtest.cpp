#include "litepgo/common/disjoint_set.hpp"
#include <gtest/gtest.h>

namespace litepgo::common {
TEST(DisjointSet, TransitiveUnionAndIndependentSingleton) {
    DisjointSet sets(5);
    sets.unite(1, 0);
    sets.unite(2, 3);
    sets.unite(0, 3);
    sets.unite(1, 1);
    EXPECT_EQ(sets.find(1), sets.find(2));
    EXPECT_NE(sets.find(4), sets.find(0));
    EXPECT_THROW(sets.find(-1), std::out_of_range);
    EXPECT_THROW(sets.unite(0, 5), std::out_of_range);
    EXPECT_THROW(DisjointSet(-1), std::invalid_argument);
}
} // namespace litepgo::common
