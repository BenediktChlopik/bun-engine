namespace fk {
Block B; Dim grid, blk, bidx; char* stacks; alignas(64) char dynmem[1 << 18]; 
}
__asm__(R"(
.text
.globl fk_switch
.type fk_switch,@function
fk_switch:
    pushq %rbp; pushq %rbx; pushq %r12; pushq %r13; pushq %r14; pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15; popq %r14; popq %r13; popq %r12; popq %rbx; popq %rbp
    ret
.size fk_switch,.-fk_switch
)");
namespace fk {
static __attribute__((noinline)) void entry() {
    B.body(B.args);
    int c = B.cur; Warp& w = B.w[c / 32];
    B.f[c].done = true;
    if (--w.alive > 0 && w.count == w.alive) { w.count = 0; w.who[(w.gen & 1) ^ 1] = 0; w.gen++; }
    if (--B.alive > 0) {
        if (B.count == B.alive) { B.count = 0; B.gen++; }
        int i = c; do { i = i + 1 == B.n ? 0 : i + 1; } while (B.f[i].done);
        B.cur = i; void* dead; fk_switch(&dead, B.f[i].sp);
    } else { void* dead; fk_switch(&dead, B.main_sp); }
    __builtin_unreachable();
}
void run(void (*body)(void**), void** args, Dim g, Dim b) {
    grid = g; blk = b;
    int n = b.x * b.y * b.z;
    if (n > 1024) { fprintf(stderr, "fakecuda: block of %d threads\n", n); abort(); }
    if (!stacks) stacks = (char*)mmap(nullptr, STACK * 1024, 3, 0x4022, -1, 0);
    for (unsigned z = 0; z < g.z; z++) for (unsigned y = 0; y < g.y; y++) for (unsigned x = 0; x < g.x; x++) {
        bidx = {x, y, z};
        B.n = B.alive = n; B.count = 0; B.gen = 0; B.body = body; B.args = args;
        for (int i = 0; i < (n + 31) / 32; i++) { Warp& w = B.w[i]; w.alive = n - 32 * i < 32 ? n - 32 * i : 32; w.count = 0; w.gen = 0; w.who[0] = w.who[1] = 0; }
        for (int i = 0; i < n; i++) {
            void** sp = (void**)(stacks + STACK * (i + 1) - 64);
            *--sp = nullptr; *--sp = (void*)entry; for (int k = 0; k < 6; k++) *--sp = nullptr;
            B.f[i].sp = sp; B.f[i].done = false;
        }
        B.cur = 0;
        fk_switch(&B.main_sp, B.f[0].sp);
    }
}
}
extern "C" const fk::Kernel* fk_find(const char* name) { for (fk::Kernel* k = fk::kernels; k; k = k->next) if (!strcmp(k->name, name)) return k; return nullptr; }
extern "C" void fk_launch(const fk::Kernel* k, void** args, const unsigned* g, const unsigned* b) { fk::run(k->body, args, {g[0], g[1], g[2]}, {b[0], b[1], b[2]}); }
