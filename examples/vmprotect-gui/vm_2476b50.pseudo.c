// vm_2476b50 — recovered PSEUDOCODE (VMProtect 3.12 (Ultimate) GUI self-VM)
//
// High-level view of the recovered function. This is the full three-address C
// (vm_2476b50.recovered.c) after the gcc -O2 round-trip proved VMProtect's x86
// EFLAGS reconstruction dead and deleted it (~80 lines of flag arithmetic the
// function computes but never stores), leaving the transform + the 23-slot
// VM-stack frame this handler writes.
//
// Recovered from 11 virtual instructions / 8 handlers.
// Command:
//   VMPX_THREADED=1 VMPX_FOLLOWER_BOOTSTRAP=1 VMPX_EMIT_C=1 VMPX_REOPT=2 \
//       vmpx decompile --translate --rva 0x2476b50 VMProtect.exe.mapped.bin

func vm_2476b50(r8, r9, r11, rbx) -> out[23]:

    // transform on the low 32 bits of r8
    // (VMProtect's byte-lane MBA gate-trees folded back to 3 ops)
    x   := (u32)r8
    x   := (x ^ 0x97869135) + 1
    x   := (x ^ 0xcd958a88) + 0x78203c24
    mix := (u8)(r9 ^ x)              // low byte mixed into the result

    // the VM-stack frame this handler pushes (zeroed slots omitted)
    out[0]  := 0x14234b638
    out[4]  := rbx
    out[5]  := 0xffff17ffffffff18
    out[6]  := 0x14234b640
    out[9]  := r11
    out[10] := out[15] := r11 - 1
    out[11] := out[12] := mem64(0x7fff00000008)
    out[13] := mem64(0x7fff00000004)
    out[14] := mem64(0x7fff00000006)
    out[16] := 0x14234b648
    out[20] := mix
    out[21] := mix | (mix << 16)
    out[22] := mem64(0x7ffefffffff0)
