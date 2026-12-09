; M6 shadow_source — replace the auth function with one that validates the lease
; pointer in rcx and returns 1 only if non-null, else 0. Assembled at attach time
; by the engine (iced code_asm). Shows registers, memory, labels, and jcc.
    test rcx, rcx       ; lease pointer null?
    je   deny
    mov  eax, 1         ; authorized
    ret
deny:
    xor  eax, eax       ; denied
    ret
