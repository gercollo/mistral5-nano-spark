# Exercise the unchanged production greedy acceptance loop on CPU without CUDA.
from pathlib import Path
import subprocess
s=Path('src/models/m5/m5_mtp.cu').read_text()
b=s.index('        if (mtp_q2_stats_enabled() && !used_suffix && actual_kd > 0u)')
a=s.rindex('        for (uint32_t d = 0u; d < actual_kd; ++d)',0,b)
code = r'''#include <cassert>
#include <cstdint>
#include <cstdio>
int main(){
 for(uint32_t actual_kd : {3u,5u,7u}) for(uint32_t mismatch=0;mismatch<=actual_kd;++mismatch){
    int32_t h_tgt[8]={},verify_seq[8]={},out_tokens[8]={};
    uint32_t n_acc=0,out_count=0;
    for(uint32_t i=0;i<=actual_kd;++i) {
        h_tgt[i]=1100+i;
        if(i<actual_kd) verify_seq[1+i]=i<mismatch?h_tgt[i]:9999;
    }
''' + s[a:b] + r'''
    assert(n_acc==mismatch && out_count==mismatch+1);
    for(uint32_t i=0;i<out_count;++i) assert(out_tokens[i]==h_tgt[i]);
 }
 puts("production greedy verifier acceptance: all mismatch positions and bonus passed");
}
'''
subprocess.run(['g++','-std=c++17','-include','initializer_list','-x','c++','-','-o','build/test_accept'],input=code,text=True,check=True)
subprocess.run(['build/test_accept'],check=True)
assert 'mtp->pattern->propose(' in s[:a]
assert s.index('mtp->pattern->propose(')<s.index('if (!used_suffix && allow_mtp)',s.index('mtp->pattern->propose('))<s.rindex('const bool verify_ok = use_q2_verify',0,a)