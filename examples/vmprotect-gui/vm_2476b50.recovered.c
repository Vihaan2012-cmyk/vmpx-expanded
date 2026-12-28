// ==== vm_2476b50 [0x2476b50]
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
static uint64_t MASK(unsigned w){return w>=64?~0ULL:((1ULL<<w)-1);}
static uint64_t not_(uint64_t x,unsigned w){return (~x)&MASK(w);}
static uint64_t neg_(uint64_t x,unsigned w){return ((uint64_t)(-(int64_t)x))&MASK(w);}
static uint64_t add_(uint64_t a,uint64_t b,unsigned w){return (a+b)&MASK(w);}
static uint64_t sub_(uint64_t a,uint64_t b,unsigned w){return (a-b)&MASK(w);}
static uint64_t mul_(uint64_t a,uint64_t b,unsigned w){return (a*b)&MASK(w);}
static uint64_t shl_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);return b>=w?0:((a<<b)&MASK(w));}
static uint64_t shr_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);return b>=w?0:(a>>b);}
static uint64_t sar_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);uint64_t s=(a>>(w-1))&1;uint64_t f=s?MASK(w):0;if(b>=w)return f;return ((a>>b)|(b?(f<<(w-b)):0))&MASK(w);}
static uint64_t rol_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);b%=w;return b?(((a<<b)|(a>>(w-b)))&MASK(w)):a;}
static uint64_t ror_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);b%=w;return b?(((a>>b)|(a<<(w-b)))&MASK(w)):a;}
static uint64_t trunc_(uint64_t x,unsigned w){return x&MASK(w);}
static uint64_t sext_(uint64_t x,unsigned from,unsigned to){x&=MASK(from);uint64_t s=(x>>(from-1))&1;if(s)x|=~MASK(from);return x&MASK(to);}
/* runtime VM-context memory: OPAQUE (volatile) so an optimizer keeps every
load and the computation around it instead of folding it to a constant --
override these to run against real context. */
uint64_t VMPX_CTX = 0;
__attribute__((noinline)) uint64_t mem_read8(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v&0xff; }
__attribute__((noinline)) uint64_t mem_read16(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v&0xffff; }
__attribute__((noinline)) uint64_t mem_read32(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v&0xffffffff; }
__attribute__((noinline)) uint64_t mem_read64(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v; }
__attribute__((noinline)) uint64_t intrin(const char*n,...){ volatile uint64_t v=(uint64_t)(uintptr_t)n; return v&1; }

/* 23 virtual instructions; writes each pushed value to vm_out[] */
void vm_2476b50(uint64_t r11_in, uint64_t r8_in, uint64_t r9_in, uint64_t rbp_in, uint64_t rbx_in, volatile uint64_t *vm_out) {
  // ---- recovered SSA temporaries ----
  uint64_t v0 = trunc_(r8_in, 32);
  uint64_t v1 = (v0 ^ UINT64_C(0x97869135));
  uint64_t v2 = add_(v1, UINT64_C(0x1), 32);
  uint64_t v3 = (v2 ^ UINT64_C(0xcd958a88));
  uint64_t v4 = add_(v3, UINT64_C(0x78203c24), 32);
  uint64_t v5 = sext_(v4, 32, 64);
  uint64_t v6 = intrin("cf_add", rbp_in, v5);
  uint64_t v7 = (UINT64_C(0x2) | v6);
  uint64_t v8 = add_(rbp_in, v5, 64);
  uint64_t v9 = intrin("pf", v8);
  uint64_t v10 = trunc_(v9, 8);
  uint64_t v11 = shl_(v10, UINT64_C(0x2), 64);
  uint64_t v12 = trunc_(v11, 8);
  uint64_t v13 = (v7 | v12);
  uint64_t v14 = intrin("af_add", rbp_in, v5);
  uint64_t v15 = trunc_(v14, 8);
  uint64_t v16 = shl_(v15, UINT64_C(0x4), 64);
  uint64_t v17 = trunc_(v16, 8);
  uint64_t v18 = (v13 | v17);
  uint64_t v19 = intrin("zf", v8);
  uint64_t v20 = trunc_(v19, 8);
  uint64_t v21 = shl_(v20, UINT64_C(0x6), 64);
  uint64_t v22 = trunc_(v21, 8);
  uint64_t v23 = (v18 | v22);
  uint64_t v24 = intrin("sf", v8);
  uint64_t v25 = trunc_(v24, 8);
  uint64_t v26 = shl_(v25, UINT64_C(0x7), 64);
  uint64_t v27 = trunc_(v26, 8);
  uint64_t v28 = (v23 | v27);
  uint64_t v29 = trunc_(v28, 8);
  uint64_t v30 = trunc_(v6, 8);
  uint64_t v31 = (UINT64_C(0x202) | v30);
  uint64_t v32 = (v31 | v11);
  uint64_t v33 = (v32 | v16);
  uint64_t v34 = (v33 | v21);
  uint64_t v35 = (v34 | v26);
  uint64_t v36 = intrin("of_add", rbp_in, v5);
  uint64_t v37 = trunc_(v36, 8);
  uint64_t v38 = shl_(v37, UINT64_C(0xb), 64);
  uint64_t v39 = (v35 | v38);
  uint64_t v40 = shr_(v39, UINT64_C(0x8), 64);
  uint64_t v41 = trunc_(v40, 8);
  uint64_t v42 = trunc_(v41, 8);
  uint64_t v43 = shl_(v42, UINT64_C(0x8), 64);
  uint64_t v44 = (v29 | v43);
  uint64_t v45 = shr_(v39, UINT64_C(0x10), 64);
  uint64_t v46 = trunc_(v45, 8);
  uint64_t v47 = trunc_(v46, 8);
  uint64_t v48 = shl_(v47, UINT64_C(0x10), 64);
  uint64_t v49 = (v44 | v48);
  uint64_t v50 = shr_(v39, UINT64_C(0x18), 64);
  uint64_t v51 = trunc_(v50, 8);
  uint64_t v52 = trunc_(v51, 8);
  uint64_t v53 = shl_(v52, UINT64_C(0x18), 64);
  uint64_t v54 = (v49 | v53);
  uint64_t v55 = shr_(v39, UINT64_C(0x20), 64);
  uint64_t v56 = trunc_(v55, 8);
  uint64_t v57 = trunc_(v56, 8);
  uint64_t v58 = shl_(v57, UINT64_C(0x20), 64);
  uint64_t v59 = (v54 | v58);
  uint64_t v60 = shr_(v39, UINT64_C(0x28), 64);
  uint64_t v61 = trunc_(v60, 8);
  uint64_t v62 = trunc_(v61, 8);
  uint64_t v63 = shl_(v62, UINT64_C(0x28), 64);
  uint64_t v64 = (v59 | v63);
  uint64_t v65 = shr_(v39, UINT64_C(0x30), 64);
  uint64_t v66 = trunc_(v65, 8);
  uint64_t v67 = trunc_(v66, 8);
  uint64_t v68 = shl_(v67, UINT64_C(0x30), 64);
  uint64_t v69 = (v64 | v68);
  uint64_t v70 = shr_(v39, UINT64_C(0x38), 64);
  uint64_t v71 = trunc_(v70, 8);
  uint64_t v72 = trunc_(v71, 8);
  uint64_t v73 = shl_(v72, UINT64_C(0x38), 64);
  uint64_t v74 = (v69 | v73);
  uint64_t v75 = shr_(v74, UINT64_C(0x8), 64);
  uint64_t v76 = trunc_(v75, 8);
  uint64_t v77 = trunc_(v76, 8);
  uint64_t v78 = shl_(v77, UINT64_C(0x8), 64);
  uint64_t v79 = (v29 | v78);
  uint64_t v80 = shr_(v74, UINT64_C(0x10), 64);
  uint64_t v81 = trunc_(v80, 8);
  uint64_t v82 = trunc_(v81, 8);
  uint64_t v83 = shl_(v82, UINT64_C(0x10), 64);
  uint64_t v84 = (v79 | v83);
  uint64_t v85 = shr_(v74, UINT64_C(0x18), 64);
  uint64_t v86 = trunc_(v85, 8);
  uint64_t v87 = trunc_(v86, 8);
  uint64_t v88 = shl_(v87, UINT64_C(0x18), 64);
  uint64_t v89 = (v84 | v88);
  uint64_t v90 = shr_(v74, UINT64_C(0x20), 64);
  uint64_t v91 = trunc_(v90, 8);
  uint64_t v92 = trunc_(v91, 8);
  uint64_t v93 = shl_(v92, UINT64_C(0x20), 64);
  uint64_t v94 = (v89 | v93);
  uint64_t v95 = shr_(v74, UINT64_C(0x28), 64);
  uint64_t v96 = trunc_(v95, 8);
  uint64_t v97 = trunc_(v96, 8);
  uint64_t v98 = shl_(v97, UINT64_C(0x28), 64);
  uint64_t v99 = (v94 | v98);
  uint64_t v100 = shr_(v74, UINT64_C(0x30), 64);
  uint64_t v101 = trunc_(v100, 8);
  uint64_t v102 = trunc_(v101, 8);
  uint64_t v103 = shl_(v102, UINT64_C(0x30), 64);
  uint64_t v104 = (v99 | v103);
  uint64_t v105 = shr_(v74, UINT64_C(0x38), 64);
  uint64_t v106 = trunc_(v105, 8);
  uint64_t v107 = trunc_(v106, 8);
  uint64_t v108 = shl_(v107, UINT64_C(0x38), 64);
  uint64_t v109 = (v104 | v108);
  uint64_t t1 = v109;
  // ---- virtual-instruction stream (observable pushes) ----
  vm_out[0] = UINT64_C(0x14234b638); // vip@0x22202f2
  vm_out[1] = UINT64_C(0x0); // vip@0x22202f2
  vm_out[2] = UINT64_C(0x0); // vip@0x257268f
  vm_out[3] = UINT64_C(0x0); // vip@0x22202f2
  vm_out[4] = rbx_in; // vip@0x259d073
  vm_out[5] = UINT64_C(0xffff17ffffffff18); // vip@0x288e4d9
  vm_out[6] = UINT64_C(0x14234b640); // vip@0x22202f2
  vm_out[7] = UINT64_C(0x0); // vip@0x22202f2
  vm_out[8] = UINT64_C(0x0); // vip@0x257268f
  vm_out[9] = r11_in; // vip@0x22202f2
  uint64_t v110 = sub_(r11_in, UINT64_C(0x1), 64);
  vm_out[10] = v110; // vip@0x26f636a
  uint64_t v111 = mem_read64(UINT64_C(0x7fff00000008));
  vm_out[11] = v111; // vip@0x259de20
  vm_out[12] = v111; // vip@0x259de58
  uint64_t v112 = mem_read64(UINT64_C(0x7fff00000004));
  vm_out[13] = v112; // vip@0x22202f2
  uint64_t v113 = mem_read64(UINT64_C(0x7fff00000006));
  vm_out[14] = v113; // vip@0x2607a38
  vm_out[15] = v110; // vip@0x22202f2
  vm_out[16] = UINT64_C(0x14234b648); // vip@0x22202f2
  vm_out[17] = UINT64_C(0x0); // vip@0x22202f2
  vm_out[18] = UINT64_C(0x0); // vip@0x2575dfe
  vm_out[19] = UINT64_C(0x0); // vip@0x2575f86
  uint64_t v114 = trunc_(r9_in, 8);
  uint64_t v115 = trunc_(v4, 8);
  uint64_t v116 = (v114 ^ v115);
  uint64_t v117 = trunc_(v116, 8);
  vm_out[20] = v117; // vip@0x2575f86
  uint64_t v118 = shl_(v117, UINT64_C(0x10), 64);
  uint64_t v119 = (v117 | v118);
  vm_out[21] = v119; // vip@0x22202f2
  uint64_t v120 = mem_read64(UINT64_C(0x7ffefffffff0));
  vm_out[22] = v120; // vip@0x264a8dc
}

int main(void) {
  static volatile uint64_t out[23];
  vm_2476b50(0, 0, 0, 0, 0, out);
  uint64_t cksum = 0;
  for (unsigned i = 0; i < 23; i++) cksum ^= out[i];
  printf("vm_2476b50: 23 pushes, cksum=%016llx\n", (unsigned long long)cksum);
  return 0;
}

