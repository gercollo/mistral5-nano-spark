#include "sparkles_scheduler.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
using namespace sparkles;
#undef assert
#define assert(x) do { if(!(x)) {fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); exit(1);} } while(0)
// CPU-only scheduler fixture. Count tokens, never execute a model.
struct Host : SparklesBackend {
    BackendCapabilities c;
    int copied=0;
    bool save_ok=true;
    BackendSnapshot alloc_snapshot() override {return new uint32_t(0);}
    void free_snapshot(BackendSnapshot snap) override {delete static_cast<uint32_t*>(snap);}
    bool save_snapshot(uint32_t,BackendSnapshot snap) override {return save_ok && snap;}
    bool restore_snapshot(uint32_t,BackendSnapshot snap,uint32_t pos) override {return snap && pos>0;}
    Host() { c.uses_state_snapshots=true; c.model_arch="m5"; c.max_batch=4; c.max_ctx=8192; c.paged_kv=true;
             c.kv_pool_pages=2048; c.max_pages_per_seq=512; }
    const BackendCapabilities& caps() const override { return c; }
    double gpu_allocated_gb() const override {return 0;}
    void sync_stream() override {}
    void reset_session(uint32_t) override {}
    uint32_t session_pos(uint32_t) const override {return 0;}
    bool set_session_pages(uint32_t,const int32_t*,uint32_t) override {return true;}
    bool copy_kv_page(int32_t dst,int32_t src) override {assert(dst!=src); ++copied; return true;}
    bool prefill_chunk(uint32_t,const int32_t*,uint32_t,bool last,const SamplingParams*,int32_t* out,bool) override {
        if(last && out) *out=1;
        return true;
    }
    bool decode_batch(uint32_t,const uint32_t*,const int32_t*,const SamplingParams*,int32_t*) override {abort();}
};
RequestSpec request(int tail) {
    RequestSpec r;
    r.prompt_tokens.assign(2050,7); r.prompt_tokens.back()=tail;
    r.max_tokens=1; r.turn_checkpoints={2049};
    r.rendered_bytes="P18:[/AVAILABLE_TOOLS];";
    r.turn_byte_offsets={(uint32_t)r.rendered_bytes.size()};
    return r;
}
int main() {
    setenv("SPARKLES_M5_SHARE_MS","30000",1);
    SchedulerConfig cfg; cfg.solo_prefill_quantum=512;
    Host h; SparklesScheduler s(&h,cfg);
    auto a=s.submit(request(8)); auto b=s.submit(request(9));
    assert(s.step_once()); assert(s.stats().waiting_requests==1);
    for(int i=0;i<32 && s.has_pending_work();++i) assert(s.step_once());
    assert(!s.has_pending_work()); assert(a->cached_tokens==0 && b->cached_tokens==2049);
    assert(s.stats().total_prefill_tokens==2051 && h.copied>0);
    puts("PASS simultaneous different tails + partial-page COW");
    for(int mode=0;mode<10;mode++) {
        Host host; SchedulerConfig opt=cfg;
        RequestSpec r=request(10);
        setenv("SPARKLES_M5_SHARE_MS","30000",1);
        switch(mode) {
        case 0: r.prompt_tokens[2048]++; break; // identical domain hash
        case 1: r.steering.decode_only=false; r.steering.vector_id=1; r.steering.add_scale=1; break;
        case 2: r.images.resize(1); r.images.front().meta.tok_offset=1000; r.images.front().meta.tok_len=2; break;
        case 3: r.return_prompt_logprobs=true; break;
        case 4: r.return_gen_logprobs=true; break;
        case 5: r.turn_checkpoints.clear(); break;
        case 6: host.c.model_arch="other"; break;
        case 7: opt.max_prefix_checkpoints=0; break;
        case 8: unsetenv("SPARKLES_M5_SHARE_MS"); break;
        case 9: r.rendered_bytes[6]='X'; break;
        }
        SparklesScheduler q(&host,opt); q.submit(request(8)); assert(q.step_once());
        q.submit(r); q.step_once(); assert(q.stats().total_requests==2);
    }
    puts("PASS 10 isolation/disable cases");
    for(int mode=0;mode<4;mode++) {
        setenv("SPARKLES_M5_SHARE_MS",mode==0?"100":"30000",1);
        Host host; SparklesScheduler q(&host,cfg);
        auto first=q.submit(request(1)); auto next=q.submit(request(2));
        assert(q.step_once()); assert(q.stats().waiting_requests==1);
        if(mode==0) usleep(120000);
        if(mode==1) first->cancel();
        if(mode==2) {
            auto other=request(3); other.prompt_tokens[2000]++; q.submit(other);
            assert(q.step_once()); assert(q.stats().waiting_requests==1 && q.stats().total_requests==2);
            next->cancel();
        }
        if(mode==3) host.save_ok=false;
        q.step_once();
        if(mode!=3) assert(q.stats().waiting_requests==0);
        for(int i=0;i<32 && q.has_pending_work();++i) q.step_once();
        assert(!q.has_pending_work()); assert(next->cached_tokens==0);
        if(mode==3) assert(q.stats().total_prefill_tokens==4100);
    }
    puts("PASS timeout, cancellation, unrelated bypass, failed snapshot fallback");
}