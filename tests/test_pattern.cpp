#include <cassert>
#include <iostream>
#include <vector>
#include <cstdint>
using Row = std::vector<int32_t>;
#include "m5_pattern.h"
int main() {
    M5Pattern p(4000);
    // Deliberately non-monotone vocabulary. Numbers are decoded values, not token IDs.
    auto num=[](int i){return 1500+(i*137)%1000;};
    for(int i=0;i<1000;++i) p.add(num(i),i);
    int32_t d[8]={};
    Row csv={num(7),3001,num(8),3001,num(9),3001};
    auto before=csv;
    assert(p.propose(csv,d,7)==7);
    assert(Row(d,d+7)==Row({num(10),3001,num(11),3001,num(12),3001,num(13)}));
    assert(csv==before && d[7]==0);
    Row json;
    for(int i=5;i>=3;--i) json.insert(json.end(),{3100,3101,num(i),3102,num(2*i),3103});
    assert(p.propose(json,d,5)==5);
    assert(Row(d,d+5)==Row({3100,3101,num(2),3102,num(4)}));
    assert(!p.propose({num(1),3001,num(2),3001},d,7));
    assert(!p.propose({num(1),3001,num(2),3001,num(5),3001},d,7));
    assert(!p.propose({num(1),1,num(2),1,num(3),1},d,7));
    assert(!p.propose({num(997),3001,num(998),3001,num(999),3001},d,7));
    assert(!p.propose({3000,3001,3000,3001,3000,3001},d,7));
    assert(!p.propose({-1,4001,5000},d,7));
    assert(!p.propose(csv,d,0));
    std::cout<<"pattern fixtures passed\n";
}