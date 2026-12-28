// ============================================================================
// suPiposition: kernels/x86-64-v4.s
//
// Instruction-set level:
//   x86-64-v4 (AVX512F, AVX512BW, AVX512CD, AVX512DQ, AVX512VL, AVX2, FMA,
//   BMI1, BMI2, F16C, LZCNT, MOVBE), plus ADX (ADCX, ADOX) for the six limb
//   kernels; mul_base and sqr_base also work in the 512-bit registers above
//   their calibrated scalar crossover. Assembled by the assembler of the Rust
//   compiler in Intel syntax.
//   Contains zero instructions outside x86-64-v4 + ADX (no VBMI, no IFMA).
//   Serves the processors that lack an instruction set of gr.s (kernels/lib.rs).
//
// Operating-system adaptation (SUPI_OS passed by kernels/build.rs):
//   SUPI_OS == 0 : Linux   (SysV AMD64 ABI, ELF)
//   SUPI_OS == 1 : Windows (Microsoft x64 ABI, COFF)
//
// Exported symbol:
//   supi_bind(table: *mut usize, abi: u64)
//   One body per kernel across all 24 entries of KernelTable (SUPI_ABI_VERSION = 7).
// ============================================================================

// ============================================================================
// 1. Cross-OS Assembler Macro Preamble
// ============================================================================

.macro TEXT_SECTION
    .text
.endm

.macro RODATA_SECTION
.if SUPI_OS == 0
    .section .rodata,"a",@progbits
.elseif SUPI_OS == 1
    .section .rdata,"dr"
.else
    .text
.endif
.endm

.macro EXPORT_BIND
    .p2align 4
    .globl supi_bind
supi_bind:
.endm

.macro LOCAL_FN name
    .p2align 4
\name:
.endm

// Unified GPR-only prologue:
// Normalizes arguments 1..4 into (rdi, rsi, rdx, rcx) on both SysV and Win64,
// saves all callee-saved GPRs, and allocates \scratch bytes aligned to 64 bytes
// at [rsp]. No limb kernel that enters through it touches XMM/YMM/ZMM.
.macro GPR_ENTER scratch=0
    push rbp
    mov  rbp, rsp
    push rbx
.if SUPI_OS == 1
    push rdi
    push rsi
.endif
    push r12
    push r13
    push r14
    push r15
.if SUPI_OS == 1
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
.endif
.if \scratch >= 4096
    // one store to every page on the way down (the saves above have written the first one)
    .rept (\scratch / 4096)
        sub  rsp, 4096
        mov  qword ptr [rsp], 0
    .endr
.endif
.if (\scratch % 4096) > 0
    sub  rsp, (\scratch % 4096)
.endif
.if \scratch > 0
    and  rsp, -64
    mov  qword ptr [rsp], 0
.endif
.endm

.macro GPR_LEAVE
.if SUPI_OS == 1
    lea  rsp, [rbp - 56]
.else
    lea  rsp, [rbp - 40]
.endif
    pop  r15
    pop  r14
    pop  r13
    pop  r12
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    pop  rbx
    pop  rbp
    ret
.endm

// Ultra-lightweight caller-saved prologue for leaf kernels using only volatile GPRs
// (rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11; saves only rdi/rsi on Win64, zero pushes on SysV).
.macro LIMB_ENTER_FAST
.if SUPI_OS == 1
    push rdi
    push rsi
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
.endif
.endm

.macro LIMB_LEAVE_FAST
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    ret
.endm

// Unified AVX-512 vector prologue:
// Normalizes arguments 1..4 into (rdi, rsi, rdx, rcx), saves callee-saved GPRs
// and (on Windows) xmm6..xmm15, and allocates \scratch bytes aligned to 64 bytes
// at [rsp] (kept well within a single 4 KiB stack page).
.macro VEC_ENTER scratch=0
    push rbp
    mov  rbp, rsp
    push rbx
.if SUPI_OS == 1
    push rdi
    push rsi
.endif
    push r12
    push r13
    push r14
    push r15
.if SUPI_OS == 1
    sub  rsp, 168
    vmovups xmmword ptr [rbp - 72],  xmm6
    vmovups xmmword ptr [rbp - 88],  xmm7
    vmovups xmmword ptr [rbp - 104], xmm8
    vmovups xmmword ptr [rbp - 120], xmm9
    vmovups xmmword ptr [rbp - 136], xmm10
    vmovups xmmword ptr [rbp - 152], xmm11
    vmovups xmmword ptr [rbp - 168], xmm12
    vmovups xmmword ptr [rbp - 184], xmm13
    vmovups xmmword ptr [rbp - 200], xmm14
    vmovups xmmword ptr [rbp - 216], xmm15
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
.endif
.if \scratch >= 4096
    // one store to every page on the way down (the saves above have written the first one)
    .rept (\scratch / 4096)
        sub  rsp, 4096
        mov  qword ptr [rsp], 0
    .endr
.endif
.if (\scratch % 4096) > 0
    sub  rsp, (\scratch % 4096)
.endif
.if \scratch > 0
    and  rsp, -64
    mov  qword ptr [rsp], 0
.endif
.endm

.macro VEC_LEAVE
    vzeroupper
.if SUPI_OS == 1
    vmovups xmm6,  xmmword ptr [rbp - 72]
    vmovups xmm7,  xmmword ptr [rbp - 88]
    vmovups xmm8,  xmmword ptr [rbp - 104]
    vmovups xmm9,  xmmword ptr [rbp - 120]
    vmovups xmm10, xmmword ptr [rbp - 136]
    vmovups xmm11, xmmword ptr [rbp - 152]
    vmovups xmm12, xmmword ptr [rbp - 168]
    vmovups xmm13, xmmword ptr [rbp - 184]
    vmovups xmm14, xmmword ptr [rbp - 200]
    vmovups xmm15, xmmword ptr [rbp - 216]
    lea  rsp, [rbp - 56]
.else
    lea  rsp, [rbp - 40]
.endif
    pop  r15
    pop  r14
    pop  r13
    pop  r12
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    pop  rbx
    pop  rbp
    ret
.endm

// Lightweight AVX-512 prologue for kernels that only touch volatile zmm0..zmm5 and zmm16..zmm31
// (never xmm6..xmm15, avoiding 20 XMM save/restore instructions per call on Win64).
.macro VEC_ENTER_FAST
    push rbp
    mov  rbp, rsp
    push rbx
.if SUPI_OS == 1
    push rdi
    push rsi
.endif
    push r12
    push r13
    push r14
    push r15
.if SUPI_OS == 1
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
.endif
.endm

.macro VEC_LEAVE_FAST
    vzeroupper
.if SUPI_OS == 1
    lea  rsp, [rbp - 56]
.else
    lea  rsp, [rbp - 40]
.endif
    pop  r15
    pop  r14
    pop  r13
    pop  r12
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    pop  rbx
    pop  rbp
    ret
.endm

// Conditional Win64 XMM6..XMM15 save/restore for supi_k_fft_fwd and supi_k_fft_inv (scratch = 64):
// When n_complex <= 32 (3rd arg: rdx), both kernels touch only volatile zmm0..zmm5 and zmm16..zmm31,
// avoiding all 20 Win64 XMM stack memory operations across millions of small FFT calls.
.macro VEC_ENTER_FFT64
    push rbp
    mov  rbp, rsp
    push rbx
.if SUPI_OS == 1
    push rdi
    push rsi
.endif
    push r12
    push r13
    push r14
    push r15
.if SUPI_OS == 1
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
    cmp  rdx, 32
    jbe  1f
    sub  rsp, 232
    vmovups xmmword ptr [rbp - 72],  xmm6
    vmovups xmmword ptr [rbp - 88],  xmm7
    vmovups xmmword ptr [rbp - 104], xmm8
    vmovups xmmword ptr [rbp - 120], xmm9
    vmovups xmmword ptr [rbp - 136], xmm10
    vmovups xmmword ptr [rbp - 152], xmm11
    vmovups xmmword ptr [rbp - 168], xmm12
    vmovups xmmword ptr [rbp - 184], xmm13
    vmovups xmmword ptr [rbp - 200], xmm14
    vmovups xmmword ptr [rbp - 216], xmm15
    and  rsp, -64
    jmp  2f
1:
    sub  rsp, 64
    and  rsp, -64
2:
.else
    sub  rsp, 64
    and  rsp, -64
.endif
.endm

.macro VEC_LEAVE_FFT64
    vzeroupper
.if SUPI_OS == 1
    lea  rax, [rbp - 256]
    cmp  rsp, rax
    ja   1f
    vmovups xmm6,  xmmword ptr [rbp - 72]
    vmovups xmm7,  xmmword ptr [rbp - 88]
    vmovups xmm8,  xmmword ptr [rbp - 104]
    vmovups xmm9,  xmmword ptr [rbp - 120]
    vmovups xmm10, xmmword ptr [rbp - 136]
    vmovups xmm11, xmmword ptr [rbp - 152]
    vmovups xmm12, xmmword ptr [rbp - 168]
    vmovups xmm13, xmmword ptr [rbp - 184]
    vmovups xmm14, xmmword ptr [rbp - 200]
    vmovups xmm15, xmmword ptr [rbp - 216]
1:
    lea  rsp, [rbp - 56]
.else
    lea  rsp, [rbp - 40]
.endif
    pop  r15
    pop  r14
    pop  r13
    pop  r12
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    pop  rbx
    pop  rbp
    ret
.endm

// Zero-XMM-spill Win64 prologue/epilogue for supi_k_ntt_pmul:
// supi_k_ntt_pmul uses strictly volatile zmm0..zmm5 and zmm16..zmm31, touching only rdi/rsi on Win64.
.macro VEC_ENTER_PMUL
.if SUPI_OS == 1
    push rdi
    push rsi
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
.endif
.endm

.macro VEC_LEAVE_PMUL
    vzeroupper
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    ret
.endm

// Exact 8-lane f64 modular multiplication modulo P (zmm29 = p, zmm30 = inv_p, zmm31 = 0.0):
// Computes \A = (\A * \B) mod p in 7 vector operations matching refk::fma_mul_mod bit-for-bit.
.macro ZMM_MUL_MOD A, B, H, Q, MASK=k1
    vmulpd       \H, \A, \B
    vmulpd       \Q, \H, zmm30
    vfmsub213pd  \A, \B, \H
    vrndscalepd  \Q, \Q, 8
    vfnmadd231pd \H, \Q, zmm29
    vaddpd       \A, \H, \A
    vcmppd       \MASK, \A, zmm31, 1
    vaddpd       \A {\MASK}, \A, zmm29
.endm

// Four-vector scale multiply by zmm28 modulo P using ONLY zmm16..zmm23 and k1..k4
// (preserving zmm24..zmm27 twiddle registers across inner loops).
.macro ZMM_SCALE4 A0, A1, A2, A3
    vmulpd       zmm16, \A0, zmm28
    vmulpd       zmm17, \A1, zmm28
    vmulpd       zmm18, \A2, zmm28
    vmulpd       zmm19, \A3, zmm28
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub213pd  \A0, zmm28, zmm16
    vfmsub213pd  \A1, zmm28, zmm17
    vfmsub213pd  \A2, zmm28, zmm18
    vfmsub213pd  \A3, zmm28, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       \A0, zmm16, \A0
    vaddpd       \A1, zmm17, \A1
    vaddpd       \A2, zmm18, \A2
    vaddpd       \A3, zmm19, \A3
    vcmppd       k1, \A0, zmm31, 1
    vcmppd       k2, \A1, zmm31, 1
    vcmppd       k3, \A2, zmm31, 1
    vcmppd       k4, \A3, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
    vaddpd       \A2 {k3}, \A2, zmm29
    vaddpd       \A3 {k4}, \A3, zmm29
.endm


// Shoup four-vector scale multiply by zmm28 modulo P (with \SWP = fl(scale * inv_p) for |A| <= 1.3p).
.macro ZMM_SCALE4_SHOUP A0, A1, A2, A3, SWP:vararg
    vmulpd       zmm16, \A0, zmm28
    vmulpd       zmm17, \A1, zmm28
    vmulpd       zmm18, \A2, zmm28
    vmulpd       zmm19, \A3, zmm28
    vmulpd       zmm20, \A0, \SWP
    vmulpd       zmm21, \A1, \SWP
    vmulpd       zmm22, \A2, \SWP
    vmulpd       zmm23, \A3, \SWP
    vfmsub213pd  \A0, zmm28, zmm16
    vfmsub213pd  \A1, zmm28, zmm17
    vfmsub213pd  \A2, zmm28, zmm18
    vfmsub213pd  \A3, zmm28, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       \A0, zmm16, \A0
    vaddpd       \A1, zmm17, \A1
    vaddpd       \A2, zmm18, \A2
    vaddpd       \A3, zmm19, \A3
    vcmppd       k1, \A0, zmm31, 1
    vcmppd       k2, \A1, zmm31, 1
    vcmppd       k3, \A2, zmm31, 1
    vcmppd       k4, \A3, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
    vaddpd       \A2 {k3}, \A2, zmm29
    vaddpd       \A3 {k4}, \A3, zmm29
.endm

.macro ZMM_ADD_MOD DST, A, B, MASK=k1
    vaddpd \DST, \A, \B
    vcmppd \MASK, \DST, zmm29, 13
    vsubpd \DST {\MASK}, \DST, zmm29
.endm

.macro ZMM_SUB_MOD DST, A, B, MASK=k1
    vsubpd \DST, \A, \B
    vcmppd \MASK, \DST, zmm31, 1
    vaddpd \DST {\MASK}, \DST, zmm29
.endm

// Single DIF butterfly: V = (X * W) mod p; U' = (U + V) mod p; X' = (U - V) mod p.
.macro NTT_DIF1 U, X, W, H=zmm16, Q=zmm20
    vmulpd       \H, \X, \W
    vmulpd       \Q, \H, zmm30
    vfmsub213pd  \X, \W, \H
    vrndscalepd  \Q, \Q, 8
    vfnmadd231pd \H, \Q, zmm29
    vaddpd       \H, \H, \X
    vcmppd       k1, \H, zmm31, 1
    vaddpd       \H {k1}, \H, zmm29
    vsubpd       \X, \U, \H
    vaddpd       \U, \U, \H
    vcmppd       k1, \X, zmm31, 1
    vcmppd       k2, \U, zmm29, 13
    vaddpd       \X {k1}, \X, zmm29
    vsubpd       \U {k2}, \U, zmm29
.endm

// Four independent DIF butterflies interleaved across dual 512-bit FMA pipes.
// Scratch: zmm16..zmm23; constants: zmm29=p, zmm30=inv_p, zmm31=0.0; masks: k1..k4.
.macro NTT_DIF4 U0, X0, W0, U1, X1, W1, U2, X2, W2, U3, X3, W3
    vmulpd       zmm16, \X0, \W0
    vmulpd       zmm17, \X1, \W1
    vmulpd       zmm18, \X2, \W2
    vmulpd       zmm19, \X3, \W3

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30

    vfmsub213pd  \X0, \W0, zmm16
    vfmsub213pd  \X1, \W1, zmm17
    vfmsub213pd  \X2, \W2, zmm18
    vfmsub213pd  \X3, \W3, zmm19

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vaddpd       zmm18, zmm18, \X2
    vaddpd       zmm19, zmm19, \X3

    vcmppd       k1, zmm16, zmm31, 1
    vcmppd       k2, zmm17, zmm31, 1
    vcmppd       k3, zmm18, zmm31, 1
    vcmppd       k4, zmm19, zmm31, 1
    vaddpd       zmm16 {k1}, zmm16, zmm29
    vaddpd       zmm17 {k2}, zmm17, zmm29
    vaddpd       zmm18 {k3}, zmm18, zmm29
    vaddpd       zmm19 {k4}, zmm19, zmm29

    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vsubpd       \X2, \U2, zmm18
    vsubpd       \X3, \U3, zmm19

    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
    vaddpd       \U2, \U2, zmm18
    vaddpd       \U3, \U3, zmm19

    vcmppd       k1, \X0, zmm31, 1
    vcmppd       k2, \X1, zmm31, 1
    vcmppd       k3, \X2, zmm31, 1
    vcmppd       k4, \X3, zmm31, 1
    vaddpd       \X0 {k1}, \X0, zmm29
    vaddpd       \X1 {k2}, \X1, zmm29
    vaddpd       \X2 {k3}, \X2, zmm29
    vaddpd       \X3 {k4}, \X3, zmm29

    vcmppd       k1, \U0, zmm29, 13
    vcmppd       k2, \U1, zmm29, 13
    vcmppd       k3, \U2, zmm29, 13
    vcmppd       k4, \U3, zmm29, 13
    vsubpd       \U0 {k1}, \U0, zmm29
    vsubpd       \U1 {k2}, \U1, zmm29
    vsubpd       \U2 {k3}, \U2, zmm29
    vsubpd       \U3 {k4}, \U3, zmm29
.endm

// Single DIT butterfly: sum = (U + V) mod p; diff = (U - V) mod p; U' = sum; V' = (diff * W) mod p.
.macro NTT_DIT1 U, V, W, H=zmm16, Q=zmm20
    vaddpd       \H, \U, \V
    vsubpd       \V, \U, \V
    vcmppd       k1, \H, zmm29, 13
    vcmppd       k2, \V, zmm31, 1
    vsubpd       \U, \H, zmm29
    vmovapd      \H {k1}, \U
    vmovapd      \U, \H
    vaddpd       \V {k2}, \V, zmm29
    ZMM_MUL_MOD  \V, \W, \H, \Q, k1
.endm

// Four independent DIT butterflies interleaved across dual 512-bit FMA pipes.
.macro NTT_DIT4 U0, V0, W0, U1, V1, W1, U2, V2, W2, U3, V3, W3
    vaddpd       zmm16, \U0, \V0
    vaddpd       zmm17, \U1, \V1
    vaddpd       zmm18, \U2, \V2
    vaddpd       zmm19, \U3, \V3

    vsubpd       \V0, \U0, \V0
    vsubpd       \V1, \U1, \V1
    vsubpd       \V2, \U2, \V2
    vsubpd       \V3, \U3, \V3

    vcmppd       k1, zmm16, zmm29, 13
    vcmppd       k2, zmm17, zmm29, 13
    vcmppd       k3, zmm18, zmm29, 13
    vcmppd       k4, zmm19, zmm29, 13
    vsubpd       zmm16 {k1}, zmm16, zmm29
    vsubpd       zmm17 {k2}, zmm17, zmm29
    vsubpd       zmm18 {k3}, zmm18, zmm29
    vsubpd       zmm19 {k4}, zmm19, zmm29

    vmovapd      \U0, zmm16
    vmovapd      \U1, zmm17
    vmovapd      \U2, zmm18
    vmovapd      \U3, zmm19

    vcmppd       k1, \V0, zmm31, 1
    vcmppd       k2, \V1, zmm31, 1
    vcmppd       k3, \V2, zmm31, 1
    vcmppd       k4, \V3, zmm31, 1
    vaddpd       \V0 {k1}, \V0, zmm29
    vaddpd       \V1 {k2}, \V1, zmm29
    vaddpd       \V2 {k3}, \V2, zmm29
    vaddpd       \V3 {k4}, \V3, zmm29

    vmulpd       zmm16, \V0, \W0
    vmulpd       zmm17, \V1, \W1
    vmulpd       zmm18, \V2, \W2
    vmulpd       zmm19, \V3, \W3

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30

    vfmsub213pd  \V0, \W0, zmm16
    vfmsub213pd  \V1, \W1, zmm17
    vfmsub213pd  \V2, \W2, zmm18
    vfmsub213pd  \V3, \W3, zmm19

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vaddpd       \V0, zmm16, \V0
    vaddpd       \V1, zmm17, \V1
    vaddpd       \V2, zmm18, \V2
    vaddpd       \V3, zmm19, \V3

    vcmppd       k1, \V0, zmm31, 1
    vcmppd       k2, \V1, zmm31, 1
    vcmppd       k3, \V2, zmm31, 1
    vcmppd       k4, \V3, zmm31, 1
    vaddpd       \V0 {k1}, \V0, zmm29
    vaddpd       \V1 {k2}, \V1, zmm29
    vaddpd       \V2 {k3}, \V2, zmm29
    vaddpd       \V3 {k4}, \V3, zmm29
.endm

// Unmasked signed modular reduction: maps exact integers in (-7.5p, 7.5p) to [-0.501p, 0.501p].
.macro ZMM_RED4_SIGNED A0, A1, A2, A3
    vmulpd       zmm20, \A0, zmm30
    vmulpd       zmm21, \A1, zmm30
    vmulpd       zmm22, \A2, zmm30
    vmulpd       zmm23, \A3, zmm30
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd \A0, zmm20, zmm29
    vfnmadd231pd \A1, zmm21, zmm29
    vfnmadd231pd \A2, zmm22, zmm29
    vfnmadd231pd \A3, zmm23, zmm29
.endm

.macro ZMM_RED2_SIGNED A0, A1
    vmulpd       zmm20, \A0, zmm30
    vmulpd       zmm21, \A1, zmm30
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd \A0, zmm20, zmm29
    vfnmadd231pd \A1, zmm21, zmm29
.endm

.macro ZMM_RED1_SIGNED A0
    vmulpd       zmm20, \A0, zmm30
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd \A0, zmm20, zmm29
.endm

// Canonical reduction: maps exact integers in (-7.5p, 7.5p) to [0, p) bit-for-bit.
.macro ZMM_CANON4 A0, A1, A2, A3
    ZMM_RED4_SIGNED \A0, \A1, \A2, \A3
    vcmppd       k1, \A0, zmm31, 1
    vcmppd       k2, \A1, zmm31, 1
    vcmppd       k3, \A2, zmm31, 1
    vcmppd       k4, \A3, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
    vaddpd       \A2 {k3}, \A2, zmm29
    vaddpd       \A3 {k4}, \A3, zmm29
.endm


.macro ZMM_CANON2 A0, A1
    ZMM_RED2_SIGNED \A0, \A1
    vcmppd       k1, \A0, zmm31, 1
    vcmppd       k2, \A1, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
.endm

// Lazy signed FMA DIF butterflies (zero masks; exact integers in (-7.4p, 7.4p) over 4 stages).
.macro NTT_DIF1_LAZY U, X, W, H=zmm16, Q=zmm20
    vmulpd       \H, \X, \W
    vmulpd       \Q, \H, zmm30
    vfmsub213pd  \X, \W, \H
    vrndscalepd  \Q, \Q, 8
    vfnmadd231pd \H, \Q, zmm29
    vaddpd       \H, \H, \X
    vsubpd       \X, \U, \H
    vaddpd       \U, \U, \H
.endm

.macro NTT_DIF2_LAZY U0, X0, W0, U1, X1, W1
    vmulpd       zmm16, \X0, \W0
    vmulpd       zmm17, \X1, \W1
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vfmsub213pd  \X0, \W0, zmm16
    vfmsub213pd  \X1, \W1, zmm17
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
.endm

.macro NTT_DIF4_LAZY U0, X0, W0, U1, X1, W1, U2, X2, W2, U3, X3, W3
    vmulpd       zmm16, \X0, \W0
    vmulpd       zmm17, \X1, \W1
    vmulpd       zmm18, \X2, \W2
    vmulpd       zmm19, \X3, \W3

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30

    vfmsub213pd  \X0, \W0, zmm16
    vfmsub213pd  \X1, \W1, zmm17
    vfmsub213pd  \X2, \W2, zmm18
    vfmsub213pd  \X3, \W3, zmm19

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vaddpd       zmm18, zmm18, \X2
    vaddpd       zmm19, zmm19, \X3

    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vsubpd       \X2, \U2, zmm18
    vsubpd       \X3, \U3, zmm19

    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
    vaddpd       \U2, \U2, zmm18
    vaddpd       \U3, \U3, zmm19
.endm

// Lazy signed FMA DIT butterflies (zero masks; exact integers in (-7.4p, 7.4p) over 4 stages).
.macro NTT_DIT1_LAZY U, V, W, H=zmm16, Q=zmm20
    vsubpd       \H, \U, \V
    vaddpd       \U, \U, \V
    vmulpd       \V, \H, \W
    vmulpd       \Q, \V, zmm30
    vfmsub213pd  \H, \W, \V
    vrndscalepd  \Q, \Q, 8
    vfnmadd231pd \V, \Q, zmm29
    vaddpd       \V, \V, \H
.endm

.macro NTT_DIT2_LAZY U0, V0, W0, U1, V1, W1
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vaddpd       \U0, \U0, \V0
    vaddpd       \U1, \U1, \V1
    vmulpd       \V0, zmm16, \W0
    vmulpd       \V1, zmm17, \W1
    vmulpd       zmm20, \V0, zmm30
    vmulpd       zmm21, \V1, zmm30
    vfmsub213pd  zmm16, \W0, \V0
    vfmsub213pd  zmm17, \W1, \V1
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd \V0, zmm20, zmm29
    vfnmadd231pd \V1, zmm21, zmm29
    vaddpd       \V0, \V0, zmm16
    vaddpd       \V1, \V1, zmm17
.endm

.macro NTT_DIT4_LAZY U0, V0, W0, U1, V1, W1, U2, V2, W2, U3, V3, W3
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vsubpd       zmm18, \U2, \V2
    vsubpd       zmm19, \U3, \V3

    vaddpd       \U0, \U0, \V0
    vaddpd       \U1, \U1, \V1
    vaddpd       \U2, \U2, \V2
    vaddpd       \U3, \U3, \V3

    vmulpd       \V0, zmm16, \W0
    vmulpd       \V1, zmm17, \W1
    vmulpd       \V2, zmm18, \W2
    vmulpd       \V3, zmm19, \W3

    vmulpd       zmm20, \V0, zmm30
    vmulpd       zmm21, \V1, zmm30
    vmulpd       zmm22, \V2, zmm30
    vmulpd       zmm23, \V3, zmm30

    vfmsub213pd  zmm16, \W0, \V0
    vfmsub213pd  zmm17, \W1, \V1
    vfmsub213pd  zmm18, \W2, \V2
    vfmsub213pd  zmm19, \W3, \V3

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd \V0, zmm20, zmm29
    vfnmadd231pd \V1, zmm21, zmm29
    vfnmadd231pd \V2, zmm22, zmm29
    vfnmadd231pd \V3, zmm23, zmm29

    vaddpd       \V0, \V0, zmm16
    vaddpd       \V1, \V1, zmm17
    vaddpd       \V2, \V2, zmm18
    vaddpd       \V3, \V3, zmm19
.endm

// Shoup-FMA lazy DIF/DIT butterflies: Q_raw = fl(X * WP) starts in parallel with H = fl(X * W),
// cutting 4 cycles of serial FMA latency per stage while keeping exact integers in (-5.51p, 5.51p).
.macro NTT_PREP_WP4 W0, W1, W2, W3
    vmulpd       zmm20, \W0, zmm30
    vmulpd       zmm21, \W1, zmm30
    vmulpd       zmm22, \W2, zmm30
    vmulpd       zmm23, \W3, zmm30
.endm

.macro NTT_DIF4_SHOUP U0, X0, W0, WP0, U1, X1, W1, WP1, U2, X2, W2, WP2, U3, X3, W3, WP3
    vmulpd       zmm16, \X0, \W0
    vmulpd       zmm17, \X1, \W1
    vmulpd       zmm18, \X2, \W2
    vmulpd       zmm19, \X3, \W3

    vmulpd       zmm20, \X0, \WP0
    vmulpd       zmm21, \X1, \WP1
    vmulpd       zmm22, \X2, \WP2
    vmulpd       zmm23, \X3, \WP3

    vfmsub132pd  \X0, zmm16, \W0
    vfmsub132pd  \X1, zmm17, \W1
    vfmsub132pd  \X2, zmm18, \W2
    vfmsub132pd  \X3, zmm19, \W3

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vaddpd       zmm18, zmm18, \X2
    vaddpd       zmm19, zmm19, \X3

    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vsubpd       \X2, \U2, zmm18
    vsubpd       \X3, \U3, zmm19

    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
    vaddpd       \U2, \U2, zmm18
    vaddpd       \U3, \U3, zmm19
.endm

.macro NTT_DIF4_SHOUP_MEM U0, X0, W0, WP0, U1, X1, W1, WP1, U2, X2, W2, WP2, U3, X3, W3, WP3
    vmulpd       zmm16, \X0, qword ptr [\W0]{1to8}
    vmulpd       zmm17, \X1, qword ptr [\W1]{1to8}
    vmulpd       zmm18, \X2, qword ptr [\W2]{1to8}
    vmulpd       zmm19, \X3, qword ptr [\W3]{1to8}

    vmulpd       zmm20, \X0, qword ptr [\WP0]{1to8}
    vmulpd       zmm21, \X1, qword ptr [\WP1]{1to8}
    vmulpd       zmm22, \X2, qword ptr [\WP2]{1to8}
    vmulpd       zmm23, \X3, qword ptr [\WP3]{1to8}

    vfmsub132pd  \X0, zmm16, qword ptr [\W0]{1to8}
    vfmsub132pd  \X1, zmm17, qword ptr [\W1]{1to8}
    vfmsub132pd  \X2, zmm18, qword ptr [\W2]{1to8}
    vfmsub132pd  \X3, zmm19, qword ptr [\W3]{1to8}

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vaddpd       zmm18, zmm18, \X2
    vaddpd       zmm19, zmm19, \X3

    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vsubpd       \X2, \U2, zmm18
    vsubpd       \X3, \U3, zmm19

    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
    vaddpd       \U2, \U2, zmm18
    vaddpd       \U3, \U3, zmm19
.endm

.macro NTT_DIT4_SHOUP U0, V0, W0, WP0, U1, V1, W1, WP1, U2, V2, W2, WP2, U3, V3, W3, WP3
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vsubpd       zmm18, \U2, \V2
    vsubpd       zmm19, \U3, \V3

    vaddpd       \U0, \U0, \V0
    vaddpd       \U1, \U1, \V1
    vaddpd       \U2, \U2, \V2
    vaddpd       \U3, \U3, \V3

    vmulpd       \V0, zmm16, \W0
    vmulpd       \V1, zmm17, \W1
    vmulpd       \V2, zmm18, \W2
    vmulpd       \V3, zmm19, \W3

    vmulpd       zmm20, zmm16, \WP0
    vmulpd       zmm21, zmm17, \WP1
    vmulpd       zmm22, zmm18, \WP2
    vmulpd       zmm23, zmm19, \WP3

    vfmsub132pd  zmm16, \V0, \W0
    vfmsub132pd  zmm17, \V1, \W1
    vfmsub132pd  zmm18, \V2, \W2
    vfmsub132pd  zmm19, \V3, \W3

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd \V0, zmm20, zmm29
    vfnmadd231pd \V1, zmm21, zmm29
    vfnmadd231pd \V2, zmm22, zmm29
    vfnmadd231pd \V3, zmm23, zmm29

    vaddpd       \V0, \V0, zmm16
    vaddpd       \V1, \V1, zmm17
    vaddpd       \V2, \V2, zmm18
    vaddpd       \V3, \V3, zmm19
.endm

.macro NTT_DIT4_SHOUP_MEM U0, V0, W0, WP0, U1, V1, W1, WP1, U2, V2, W2, WP2, U3, V3, W3, WP3
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vsubpd       zmm18, \U2, \V2
    vsubpd       zmm19, \U3, \V3

    vaddpd       \U0, \U0, \V0
    vaddpd       \U1, \U1, \V1
    vaddpd       \U2, \U2, \V2
    vaddpd       \U3, \U3, \V3

    vmulpd       \V0, zmm16, qword ptr [\W0]{1to8}
    vmulpd       \V1, zmm17, qword ptr [\W1]{1to8}
    vmulpd       \V2, zmm18, qword ptr [\W2]{1to8}
    vmulpd       \V3, zmm19, qword ptr [\W3]{1to8}

    vmulpd       zmm20, zmm16, qword ptr [\WP0]{1to8}
    vmulpd       zmm21, zmm17, qword ptr [\WP1]{1to8}
    vmulpd       zmm22, zmm18, qword ptr [\WP2]{1to8}
    vmulpd       zmm23, zmm19, qword ptr [\WP3]{1to8}

    vfmsub132pd  zmm16, \V0, qword ptr [\W0]{1to8}
    vfmsub132pd  zmm17, \V1, qword ptr [\W1]{1to8}
    vfmsub132pd  zmm18, \V2, qword ptr [\W2]{1to8}
    vfmsub132pd  zmm19, \V3, qword ptr [\W3]{1to8}

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8

    vfnmadd231pd \V0, zmm20, zmm29
    vfnmadd231pd \V1, zmm21, zmm29
    vfnmadd231pd \V2, zmm22, zmm29
    vfnmadd231pd \V3, zmm23, zmm29

    vaddpd       \V0, \V0, zmm16
    vaddpd       \V1, \V1, zmm17
    vaddpd       \V2, \V2, zmm18
    vaddpd       \V3, \V3, zmm19
.endm

// Twiddle-free w == 1.0 DIF/DIT butterflies (pure add/sub, 0 multiplies).
.macro NTT_BFY4_W1 U0, V0, U1, V1, U2, V2, U3, V3
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vsubpd       zmm18, \U2, \V2
    vsubpd       zmm19, \U3, \V3
    vaddpd       \U0,   \U0, \V0
    vaddpd       \U1,   \U1, \V1
    vaddpd       \U2,   \U2, \V2
    vaddpd       \U3,   \U3, \V3
    vmovapd      \V0,   zmm16
    vmovapd      \V1,   zmm17
    vmovapd      \V2,   zmm18
    vmovapd      \V3,   zmm19
.endm

.macro NTT_BFY2_W1 U0, V0, U1, V1
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vaddpd       \U0,   \U0, \V0
    vaddpd       \U1,   \U1, \V1
    vmovapd      \V0,   zmm16
    vmovapd      \V1,   zmm17
.endm

.macro NTT_DIF2_SHOUP U0, X0, W0, WP0, U1, X1, W1, WP1
    vmulpd       zmm16, \X0, \W0
    vmulpd       zmm17, \X1, \W1
    vmulpd       zmm20, \X0, \WP0
    vmulpd       zmm21, \X1, \WP1
    vfmsub132pd  \X0, zmm16, \W0
    vfmsub132pd  \X1, zmm17, \W1
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
.endm

.macro NTT_DIF2_SHOUP_MEM U0, X0, W0, WP0, U1, X1, W1, WP1
    vmulpd       zmm16, \X0, qword ptr [\W0]{1to8}
    vmulpd       zmm17, \X1, qword ptr [\W1]{1to8}
    vmulpd       zmm20, \X0, qword ptr [\WP0]{1to8}
    vmulpd       zmm21, \X1, qword ptr [\WP1]{1to8}
    vfmsub132pd  \X0, zmm16, qword ptr [\W0]{1to8}
    vfmsub132pd  \X1, zmm17, qword ptr [\W1]{1to8}
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vaddpd       zmm16, zmm16, \X0
    vaddpd       zmm17, zmm17, \X1
    vsubpd       \X0, \U0, zmm16
    vsubpd       \X1, \U1, zmm17
    vaddpd       \U0, \U0, zmm16
    vaddpd       \U1, \U1, zmm17
.endm

.macro NTT_DIT2_SHOUP U0, V0, W0, WP0, U1, V1, W1, WP1
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vaddpd       \U0, \U0, \V0
    vaddpd       \U1, \U1, \V1
    vmulpd       \V0, zmm16, \W0
    vmulpd       \V1, zmm17, \W1
    vmulpd       zmm20, zmm16, \WP0
    vmulpd       zmm21, zmm17, \WP1
    vfmsub132pd  zmm16, \V0, \W0
    vfmsub132pd  zmm17, \V1, \W1
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd \V0, zmm20, zmm29
    vfnmadd231pd \V1, zmm21, zmm29
    vaddpd       \V0, \V0, zmm16
    vaddpd       \V1, \V1, zmm17
.endm

.macro NTT_DIT2_SHOUP_MEM U0, V0, W0, WP0, U1, V1, W1, WP1
    vsubpd       zmm16, \U0, \V0
    vsubpd       zmm17, \U1, \V1
    vaddpd       \U0, \U0, \V0
    vaddpd       \U1, \U1, \V1
    vmulpd       \V0, zmm16, qword ptr [\W0]{1to8}
    vmulpd       \V1, zmm17, qword ptr [\W1]{1to8}
    vmulpd       zmm20, zmm16, qword ptr [\WP0]{1to8}
    vmulpd       zmm21, zmm17, qword ptr [\WP1]{1to8}
    vfmsub132pd  zmm16, \V0, qword ptr [\W0]{1to8}
    vfmsub132pd  zmm17, \V1, qword ptr [\W1]{1to8}
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vfnmadd231pd \V0, zmm20, zmm29
    vfnmadd231pd \V1, zmm21, zmm29
    vaddpd       \V0, \V0, zmm16
    vaddpd       \V1, \V1, zmm17
.endm

// Two complex DIF butterflies interleaved across dual 512-bit FMA pipes (bit-exact with ref_fft_fwd).
// Scratch: zmm28..zmm29; preserves zmm0..zmm27 and zmm30..zmm31.
.macro FFT_DIF2 U0, X0, WR0, WI0, U1, X1, WR1, WI1
    vshufpd        zmm28, \X0, \X0, 0x55
    vshufpd        zmm29, \X1, \X1, 0x55
    vmulpd         zmm28, zmm28, \WI0
    vmulpd         zmm29, zmm29, \WI1
    vfmaddsub231pd zmm28, \X0, \WR0
    vfmaddsub231pd zmm29, \X1, \WR1
    vsubpd         \X0, \U0, zmm28
    vsubpd         \X1, \U1, zmm29
    vaddpd         \U0, \U0, zmm28
    vaddpd         \U1, \U1, zmm29
.endm

.macro FFT_DIF2_MEM U0, X0, WR0, WI0, U1, X1, WR1, WI1
    vshufpd        zmm28, \X0, \X0, 0x55
    vshufpd        zmm29, \X1, \X1, 0x55
    vmulpd         zmm28, zmm28, qword ptr [\WI0]{1to8}
    vmulpd         zmm29, zmm29, qword ptr [\WI1]{1to8}
    vfmaddsub231pd zmm28, \X0, qword ptr [\WR0]{1to8}
    vfmaddsub231pd zmm29, \X1, qword ptr [\WR1]{1to8}
    vsubpd         \X0, \U0, zmm28
    vsubpd         \X1, \U1, zmm29
    vaddpd         \U0, \U0, zmm28
    vaddpd         \U1, \U1, zmm29
.endm

// Two complex DIT butterflies interleaved across dual 512-bit FMA pipes (bit-exact with ref_fft_inv).
// Scratch: zmm28, zmm29; preserves zmm0..zmm27 (including zmm22 = 1.0 / orig_n).
.macro FFT_DIT2 U0, V0, WR0, WI0, U1, V1, WR1, WI1
    vsubpd         zmm28, \U0, \V0
    vsubpd         zmm29, \U1, \V1
    vaddpd         \U0,   \U0, \V0
    vaddpd         \U1,   \U1, \V1
    vshufpd        \V0,   zmm28, zmm28, 0x55
    vshufpd        \V1,   zmm29, zmm29, 0x55
    vmulpd         \V0,   \V0, \WI0
    vmulpd         \V1,   \V1, \WI1
    vfmaddsub231pd \V0,   zmm28, \WR0
    vfmaddsub231pd \V1,   zmm29, \WR1
.endm

.macro FFT_DIT2_MEM U0, V0, WR0, WI0, U1, V1, WR1, WI1
    vsubpd         zmm28, \U0, \V0
    vsubpd         zmm29, \U1, \V1
    vaddpd         \U0,   \U0, \V0
    vaddpd         \U1,   \U1, \V1
    vshufpd        \V0,   zmm28, zmm28, 0x55
    vshufpd        \V1,   zmm29, zmm29, 0x55
    vmulpd         \V0,   \V0, qword ptr [\WI0]{1to8}
    vmulpd         \V1,   \V1, qword ptr [\WI1]{1to8}
    vfmaddsub231pd \V0,   zmm28, qword ptr [\WR0]{1to8}
    vfmaddsub231pd \V1,   zmm29, qword ptr [\WR1]{1to8}
.endm

// Four complex DIF butterflies interleaved across dual 512-bit FMA pipes.
// Scratch: zmm28..zmm31; preserves zmm0..zmm27.
.macro FFT_DIF4 U0, X0, WR0, WI0, U1, X1, WR1, WI1, U2, X2, WR2, WI2, U3, X3, WR3, WI3
    vshufpd        zmm28, \X0, \X0, 0x55
    vshufpd        zmm29, \X1, \X1, 0x55
    vshufpd        zmm30, \X2, \X2, 0x55
    vshufpd        zmm31, \X3, \X3, 0x55
    vmulpd         zmm28, zmm28, \WI0
    vmulpd         zmm29, zmm29, \WI1
    vmulpd         zmm30, zmm30, \WI2
    vmulpd         zmm31, zmm31, \WI3
    vfmaddsub231pd zmm28, \X0, \WR0
    vfmaddsub231pd zmm29, \X1, \WR1
    vfmaddsub231pd zmm30, \X2, \WR2
    vfmaddsub231pd zmm31, \X3, \WR3
    vsubpd         \X0, \U0, zmm28
    vsubpd         \X1, \U1, zmm29
    vsubpd         \X2, \U2, zmm30
    vsubpd         \X3, \U3, zmm31
    vaddpd         \U0, \U0, zmm28
    vaddpd         \U1, \U1, zmm29
    vaddpd         \U2, \U2, zmm30
    vaddpd         \U3, \U3, zmm31
.endm

// Four complex DIT butterflies interleaved across dual 512-bit FMA pipes.
// Scratch: zmm28..zmm31; preserves zmm0..zmm27 (including zmm22 = 1.0 / orig_n).
.macro FFT_DIT4 U0, V0, WR0, WI0, U1, V1, WR1, WI1, U2, V2, WR2, WI2, U3, V3, WR3, WI3
    vsubpd         zmm28, \U0, \V0
    vsubpd         zmm29, \U1, \V1
    vsubpd         zmm30, \U2, \V2
    vsubpd         zmm31, \U3, \V3
    vaddpd         \U0,   \U0, \V0
    vaddpd         \U1,   \U1, \V1
    vaddpd         \U2,   \U2, \V2
    vaddpd         \U3,   \U3, \V3
    vshufpd        \V0,   zmm28, zmm28, 0x55
    vshufpd        \V1,   zmm29, zmm29, 0x55
    vshufpd        \V2,   zmm30, zmm30, 0x55
    vshufpd        \V3,   zmm31, zmm31, 0x55
    vmulpd         \V0,   \V0, \WI0
    vmulpd         \V1,   \V1, \WI1
    vmulpd         \V2,   \V2, \WI2
    vmulpd         \V3,   \V3, \WI3
    vfmaddsub231pd \V0,   zmm28, \WR0
    vfmaddsub231pd \V1,   zmm29, \WR1
    vfmaddsub231pd \V2,   zmm30, \WR2
    vfmaddsub231pd \V3,   zmm31, \WR3
.endm

TEXT_SECTION

// ============================================================================
// 2. CPU Probe and supi_bind(table, abi)
// ============================================================================

EXPORT_BIND
    GPR_ENTER 0
.if SUPI_OS > 1
    jmp  .Lbind_exit
.endif
    test rdi, rdi
    jz   .Lbind_exit
    cmp  rsi, 7
    jne  .Lbind_exit

    mov  r12, rdi                       // r12 = KernelTable *

    // Check max basic CPUID leaf >= 7
    xor  eax, eax
    cpuid
    cmp  eax, 7
    jb   .Lbind_exit

    // Check extended CPUID leaf >= 0x80000001 and LZCNT (ECX bit 5)
    mov  eax, 0x80000000
    cpuid
    cmp  eax, 0x80000001
    jb   .Lbind_exit
    mov  eax, 0x80000001
    cpuid
    bt   ecx, 5                         // LZCNT
    jnc  .Lbind_exit

    // Leaf 1: SSE3(0), SSSE3(9), FMA(12), CMPXCHG16B(13), SSE4.1(19),
    //         SSE4.2(20), MOVBE(22), POPCNT(23), AVX(28), F16C(29) = 0x30D83201
    mov  eax, 1
    cpuid
    mov  r13d, ecx                      // save leaf1 ECX (incl. OSXSAVE bit 27)
    mov  eax, ecx
    and  eax, 0x30D83201
    cmp  eax, 0x30D83201
    jne  .Lbind_exit

    // Leaf 7 subleaf 0: BMI1(3), AVX2(5), BMI2(8), AVX512F(16), AVX512DQ(17),
    //                   AVX512CD(28), AVX512BW(30), AVX512VL(31) = 0xD0030128
    mov  eax, 7
    xor  ecx, ecx
    cpuid
    mov  r14d, ebx                      // save leaf7 EBX (incl. ADX bit 19)
    mov  eax, ebx
    mov  edx, 0xD0030128
    and  eax, edx
    cmp  eax, edx
    jne  .Lbind_exit

    // Chip is x86-64-v4. Bind five of the six limb kernels where ADX (bit 19) is present
    // (Section 8: `sqr_base` binds its pure-GPR scalar entry until OS ZMM state is confirmed);
    // `mul_base` and the vector-tiled `sqr_base` are bound after the OS ZMM state check.
    bt   r14d, 19
    jnc  .Lbind_check_zmm_os

    lea  rax, [rip + supi_k_add_n]
    mov  [r12 + 0*8], rax
    lea  rax, [rip + supi_k_sub_n]
    mov  [r12 + 1*8], rax
    lea  rax, [rip + supi_k_mul_1]
    mov  [r12 + 2*8], rax
    lea  rax, [rip + supi_k_addmul_1]
    mov  [r12 + 3*8], rax
    lea  rax, [rip + supi_k_sqr_base_scalar]
    mov  [r12 + 5*8], rax

.Lbind_check_zmm_os:
    // Check OS 512-bit register saving for mul_base, sqr_base, and the 18 vector kernels.
    bt   r13d, 27                       // OSXSAVE
    jnc  .Lbind_exit
    xor  ecx, ecx
    xgetbv
    and  eax, 0xE6                      // XMM(1) | YMM(2) | opmask(5) | ZMM_Hi256(6) | Hi16_ZMM(7)
    cmp  eax, 0xE6
    jne  .Lbind_exit

    bt   r14d, 19                       // mul_base and sqr_base: ADX too
    jnc  .Lbind_vector_kernels
    lea  rax, [rip + supi_k_mul_base]
    mov  [r12 + 4*8], rax
    lea  rax, [rip + supi_k_sqr_base]
    mov  [r12 + 5*8], rax
.Lbind_vector_kernels:

    lea  rax, [rip + supi_k_fft_split]
    mov  [r12 + 6*8], rax
    lea  rax, [rip + supi_k_fft_fwd]
    mov  [r12 + 7*8], rax
    lea  rax, [rip + supi_k_fft_inv]
    mov  [r12 + 8*8], rax
    lea  rax, [rip + supi_k_fft_pmul]
    mov  [r12 + 9*8], rax
    lea  rax, [rip + supi_k_fft_pmuladd]
    mov  [r12 + 10*8], rax
    lea  rax, [rip + supi_k_fft_carry]
    mov  [r12 + 11*8], rax

    lea  rax, [rip + supi_k_ntt_split]
    mov  [r12 + 12*8], rax
    lea  rax, [rip + supi_k_ntt_fwd]
    mov  [r12 + 13*8], rax
    lea  rax, [rip + supi_k_ntt_inv]
    mov  [r12 + 14*8], rax
    lea  rax, [rip + supi_k_ntt_fwd_cols]
    mov  [r12 + 15*8], rax
    lea  rax, [rip + supi_k_ntt_inv_cols]
    mov  [r12 + 16*8], rax
    lea  rax, [rip + supi_k_ntt_pmul]
    mov  [r12 + 17*8], rax
    lea  rax, [rip + supi_k_ntt_pmuladd]
    mov  [r12 + 18*8], rax
    lea  rax, [rip + supi_k_ntt_crt]
    mov  [r12 + 19*8], rax

    lea  rax, [rip + supi_k_gather]
    mov  [r12 + 20*8], rax
    lea  rax, [rip + supi_k_scatter]
    mov  [r12 + 21*8], rax

    lea  rax, [rip + supi_k_to_digits]
    mov  [r12 + 22*8], rax
    lea  rax, [rip + supi_k_check_n]
    mov  [r12 + 23*8], rax

.Lbind_exit:
    GPR_LEAVE

// ============================================================================
// 3. Family 1, Limb Kernels (6): MULX + ADCX/ADOX across GPRs; mul_base also has a vector form
// ============================================================================

// [0] add_n(dst: rdi, a: rsi, b: rdx, n: rcx) -> rax (carry)

// ---------------------------------------------------------------------------
// Shared structural macros (bit-exact instruction deduplication)
// ---------------------------------------------------------------------------
.macro NTT_LOAD16_R4
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm0,  [r9 + 0]
    vmovupd zmm1,  [r9 + 64]
    vmovupd zmm2,  [r9 + rbx + 0]
    vmovupd zmm3,  [r9 + rbx + 64]
    vmovupd zmm4,  [r11 + 0]
    vmovupd zmm5,  [r11 + 64]
    vmovupd zmm6,  [r11 + rbx + 0]
    vmovupd zmm7,  [r11 + rbx + 64]
    vmovupd zmm8,  [r9 + 128]
    vmovupd zmm9,  [r9 + 192]
    vmovupd zmm10, [r9 + rbx + 128]
    vmovupd zmm11, [r9 + rbx + 192]
    vmovupd zmm12, [r11 + 128]
    vmovupd zmm13, [r11 + 192]
    vmovupd zmm14, [r11 + rbx + 128]
    vmovupd zmm15, [r11 + rbx + 192]
.endm

.macro NTT_STORE16_R4
    vmovupd [r9 + 0],          zmm0
    vmovupd [r9 + 64],         zmm1
    vmovupd [r9 + rbx + 0],    zmm2
    vmovupd [r9 + rbx + 64],   zmm3
    vmovupd [r11 + 0],         zmm4
    vmovupd [r11 + 64],        zmm5
    vmovupd [r11 + rbx + 0],   zmm6
    vmovupd [r11 + rbx + 64],  zmm7
    vmovupd [r9 + 128],        zmm8
    vmovupd [r9 + 192],        zmm9
    vmovupd [r9 + rbx + 128],  zmm10
    vmovupd [r9 + rbx + 192],  zmm11
    vmovupd [r11 + 128],       zmm12
    vmovupd [r11 + 192],       zmm13
    vmovupd [r11 + rbx + 128], zmm14
    vmovupd [r11 + rbx + 192], zmm15
.endm

.macro NTT_LOAD16_R8
    lea  r11, [r9 + 4*rbx]
    vmovupd zmm0,  [r9 + 0]
    vmovupd zmm1,  [r9 + 64]
    vmovupd zmm2,  [r9 + rbx + 0]
    vmovupd zmm3,  [r9 + rbx + 64]
    vmovupd zmm4,  [r9 + 2*rbx + 0]
    vmovupd zmm5,  [r9 + 2*rbx + 64]
    vmovupd zmm6,  [r9 + rax + 0]
    vmovupd zmm7,  [r9 + rax + 64]
    vmovupd zmm8,  [r11 + 0]
    vmovupd zmm9,  [r11 + 64]
    vmovupd zmm10, [r11 + rbx + 0]
    vmovupd zmm11, [r11 + rbx + 64]
    vmovupd zmm12, [r11 + 2*rbx + 0]
    vmovupd zmm13, [r11 + 2*rbx + 64]
    vmovupd zmm14, [r11 + rax + 0]
    vmovupd zmm15, [r11 + rax + 64]
.endm

.macro NTT_STORE16_R8
    vmovupd [r9 + 0],          zmm0
    vmovupd [r9 + 64],         zmm1
    vmovupd [r9 + rbx + 0],    zmm2
    vmovupd [r9 + rbx + 64],   zmm3
    vmovupd [r9 + 2*rbx + 0],  zmm4
    vmovupd [r9 + 2*rbx + 64], zmm5
    vmovupd [r9 + rax + 0],    zmm6
    vmovupd [r9 + rax + 64],   zmm7
    vmovupd [r11 + 0],         zmm8
    vmovupd [r11 + 64],        zmm9
    vmovupd [r11 + rbx + 0],   zmm10
    vmovupd [r11 + rbx + 64],  zmm11
    vmovupd [r11 + 2*rbx + 0], zmm12
    vmovupd [r11 + 2*rbx + 64],zmm13
    vmovupd [r11 + rax + 0],   zmm14
    vmovupd [r11 + rax + 64],  zmm15
.endm

.macro ZMM_CANON8_NEG
    vcmppd k1, zmm0, zmm31, 1
    vcmppd k2, zmm1, zmm31, 1
    vcmppd k3, zmm2, zmm31, 1
    vcmppd k4, zmm3, zmm31, 1
    vaddpd zmm0 {k1}, zmm0, zmm29
    vaddpd zmm1 {k2}, zmm1, zmm29
    vaddpd zmm2 {k3}, zmm2, zmm29
    vaddpd zmm3 {k4}, zmm3, zmm29
    vcmppd k1, zmm4, zmm31, 1
    vcmppd k2, zmm5, zmm31, 1
    vcmppd k3, zmm6, zmm31, 1
    vcmppd k4, zmm7, zmm31, 1
    vaddpd zmm4 {k1}, zmm4, zmm29
    vaddpd zmm5 {k2}, zmm5, zmm29
    vaddpd zmm6 {k3}, zmm6, zmm29
    vaddpd zmm7 {k4}, zmm7, zmm29
.endm

.macro GATHER_UNPACK4_CORE
    vpermw     zmm0, zmm4, zmm0
    vpermw     zmm1, zmm4, zmm1
    vpermw     zmm2, zmm4, zmm2
    vpermw     zmm3, zmm4, zmm3
    vpsrlvq    zmm0, zmm0, zmm5
    vpsrlvq    zmm1, zmm1, zmm5
    vpsrlvq    zmm2, zmm2, zmm5
    vpsrlvq    zmm3, zmm3, zmm5
    vpandq     zmm0, zmm0, zmm16
    vpandq     zmm1, zmm1, zmm16
    vpandq     zmm2, zmm2, zmm16
    vpandq     zmm3, zmm3, zmm16
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
.endm

.macro GATHER_UNPACK8_CORE
    vpermw     zmm0,  zmm4, zmm0
    vpermw     zmm1,  zmm4, zmm1
    vpermw     zmm2,  zmm4, zmm2
    vpermw     zmm3,  zmm4, zmm3
    vpermw     zmm17, zmm4, zmm17
    vpermw     zmm18, zmm4, zmm18
    vpermw     zmm19, zmm4, zmm19
    vpermw     zmm20, zmm4, zmm20
    vpsrlvq    zmm0,  zmm0,  zmm5
    vpsrlvq    zmm1,  zmm1,  zmm5
    vpsrlvq    zmm2,  zmm2,  zmm5
    vpsrlvq    zmm3,  zmm3,  zmm5
    vpsrlvq    zmm17, zmm17, zmm5
    vpsrlvq    zmm18, zmm18, zmm5
    vpsrlvq    zmm19, zmm19, zmm5
    vpsrlvq    zmm20, zmm20, zmm5
    vpandq     zmm0,  zmm0,  zmm16
    vpandq     zmm1,  zmm1,  zmm16
    vpandq     zmm2,  zmm2,  zmm16
    vpandq     zmm3,  zmm3,  zmm16
    vpandq     zmm17, zmm17, zmm16
    vpandq     zmm18, zmm18, zmm16
    vpandq     zmm19, zmm19, zmm16
    vpandq     zmm20, zmm20, zmm16
    vcvtuqq2pd zmm0,  zmm0
    vcvtuqq2pd zmm1,  zmm1
    vcvtuqq2pd zmm2,  zmm2
    vcvtuqq2pd zmm3,  zmm3
    vcvtuqq2pd zmm17, zmm17
    vcvtuqq2pd zmm18, zmm18
    vcvtuqq2pd zmm19, zmm19
    vcvtuqq2pd zmm20, zmm20
.endm

.macro GATHER_STORE8_CORE
    vmovupd    [rdi + 0],   zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    vmovupd    [rdi + 256], zmm17
    vmovupd    [rdi + 320], zmm18
    vmovupd    [rdi + 384], zmm19
    vmovupd    [rdi + 448], zmm20
.endm

.macro CRT_R30_ACC_V0123
    vcvttpd2uqq zmm0, [rbx + 0]
    vpandq zmm16, zmm0, zmm30
    vpsrlq zmm17, zmm0, 30
    vcvttpd2uqq zmm1, [rbx + 512]
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm6
    vpmuludq zmm5,  zmm0, zmm7
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm6
    vpmuludq zmm18, zmm1, zmm7
    vpaddq   zmm17, zmm17, zmm4
    vcvttpd2uqq zmm1, [rbx + 1024]
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm8
    vpmuludq zmm5,  zmm0, zmm9
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm8
    vpmuludq zmm5,  zmm1, zmm9
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, zmm10
    vpmuludq zmm19, zmm0, zmm11
    vpaddq   zmm18, zmm18, zmm4
    vpmuludq zmm4,  zmm1, zmm10
    vpmuludq zmm20, zmm1, zmm11
    vpaddq   zmm19, zmm19, zmm4
    vcvttpd2uqq zmm1, [rbx + 1536]
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm12
    vpmuludq zmm5,  zmm0, zmm13
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm12
    vpmuludq zmm5,  zmm1, zmm13
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, zmm14
    vpmuludq zmm5,  zmm0, zmm15
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm14
    vpmuludq zmm5,  zmm1, zmm15
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, zmm21
    vpmuludq zmm23, zmm1, zmm21
    vpaddq   zmm20, zmm20, zmm4
.endm

.macro MOD61_SCALAR_STEP
    mov  rdx, rax
    and  rdx, r10
    shl  rdx, 3
    shr  rax, 58
    add  rax, rdx
    mov  rdx, rax
    sub  rdx, r9
    cmovae rax, rdx
    add  rax, rsi
    mov  rdx, rax
    sub  rdx, r9
    cmovae rax, rdx
.endm

.macro MOD61_VEC_PAIR_BODY
    vpandq    zmm2, zmm0,  zmm19
    vpandq    zmm5, zmm18, zmm19
    vpsllq    zmm2, zmm2,  48
    vpsllq    zmm5, zmm5,  48
    vpsrlq    zmm0,  zmm0,  13
    vpsrlq    zmm18, zmm18, 13
    vpaddq    zmm0,  zmm0,  zmm2
    vpaddq    zmm18, zmm18, zmm5
    vpandq    zmm3,  zmm1, zmm16
    vpandq    zmm20, zmm4, zmm16
    vpsrlq    zmm1,  zmm1, 61
    vpsrlq    zmm4,  zmm4, 61
    vpaddq    zmm3,  zmm3,  zmm1
    vpaddq    zmm20, zmm20, zmm4
    vpaddq    zmm0,  zmm0,  zmm3
    vpaddq    zmm18, zmm18, zmm20
.endm

.macro MOD61_VEC_ODD_BODY
    vpandq    zmm2, zmm0, zmm17
    vpsllq    zmm2, zmm2, 24
    vpsrlq    zmm0, zmm0, 37
    vpaddq    zmm0, zmm0, zmm2
    vpandq    zmm3, zmm1, zmm16
    vpsrlq    zmm1, zmm1, 61
    vpaddq    zmm3, zmm3, zmm1
    vpaddq    zmm0, zmm0, zmm3
.endm


.macro FFT_SPLIT_BALANCE_8
    vpcmpuq      k1, zmm0, zmm24, 5
    vpcmpeqq     k2, zmm0, zmm25
    kmovw        eax, k1
    kmovw        edi, k2
    lea          eax, [rdx + 2*rax]
    add          eax, edi
    mov          edx, eax
    shr          edx, 8
    xor          eax, edi
    movzx        eax, al
    kmovw        k3, eax
    vpaddq       zmm0 {k3}, zmm0, zmm27
    vpcmpuq      k4, zmm0, zmm24, 5
    vpsubq       zmm0 {k4}, zmm0, zmm26
    vcvtqq2pd    zmm0, zmm0
.endm

.macro FFT_SPLIT_EXTRACT_8
    vpbroadcastq zmm16, rax
    vpaddq       zmm16, zmm16, zmm20
    vpsrlq       zmm17, zmm16, 6
    vpaddq       zmm18, zmm17, zmm27
    vpermq       zmm0,  zmm17, zmm3
    vpermq       zmm1,  zmm18, zmm3
    vpandq       zmm16, zmm16, zmm22
    vpsrlvq      zmm0,  zmm0,  zmm16
    vpxorq       zmm19, zmm16, zmm22
    vpsllq       zmm1,  zmm1,  1
    vpsllvq      zmm1,  zmm1,  zmm19
    vporq        zmm0,  zmm0,  zmm1
    vpandq       zmm0,  zmm0,  zmm23
.endm

.macro FFT_INV_BOT_STG12
    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm1,  zmm24, zmm25, 0xDD
    vshuff64x2 zmm24, zmm4,  zmm5,  0x88
    vshuff64x2 zmm25, zmm4,  zmm5,  0xDD
    vshuff64x2 zmm4,  zmm26, zmm27, 0x88
    vshuff64x2 zmm5,  zmm26, zmm27, 0xDD
    vmovupd    zmm16, [rsi + 8*rcx + 0]
    vmovupd    zmm18, [rsi + 8*rcx + 64]
    vmovupd    zmm20, [rsi + 8*rcx + 128]
    vmovupd    zmm26, [rsi + 8*rcx + 192]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm27, zmm26
    vshufpd    zmm26, zmm26, zmm26, 0xFF
    FFT_DIT4 zmm2, zmm3, zmm17, zmm16, zmm0, zmm1, zmm19, zmm18, zmm24, zmm25, zmm21, zmm20, zmm4, zmm5, zmm27, zmm26
    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm27, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm25, zmm24, zmm25, 0xDD
    vshuff64x2 zmm2,  zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovupd    zmm4,  [rsi + 4*rcx + 0]
    vmovupd    zmm24, [rsi + 4*rcx + 64]
    vshuff64x2 zmm16, zmm4,  zmm4,  0x44
    vshuff64x2 zmm18, zmm4,  zmm4,  0xEE
    vshuff64x2 zmm20, zmm24, zmm24, 0x44
    vshuff64x2 zmm23, zmm24, zmm24, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm4,  zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm26, zmm3, zmm17, zmm16, zmm27, zmm1, zmm19, zmm18, zmm0, zmm25, zmm21, zmm20, zmm2, zmm5, zmm4, zmm23
    vshuff64x2 zmm4,  zmm26, zmm3,  0x88
    vshuff64x2 zmm3,  zmm26, zmm3,  0xDD
    vshuff64x2 zmm24, zmm27, zmm1,  0x88
    vshuff64x2 zmm1,  zmm27, zmm1,  0xDD
    vshuff64x2 zmm26, zmm0,  zmm25, 0x88
    vshuff64x2 zmm25, zmm0,  zmm25, 0xDD
    vshuff64x2 zmm27, zmm2,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm2,  zmm5,  0xDD
.endm

.macro NTT_COLS_R4_LOAD8
    vmovupd zmm0, [r9]
    vmovupd zmm1, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm2, [r11]
    vmovupd zmm3, [r11 + rbx]
    lea  rcx, [r9 + rdx]
    vmovupd zmm4, [rcx]
    vmovupd zmm5, [rcx + rbx]
    lea  rax, [rcx + 2*rbx]
    vmovupd zmm6, [rax]
    vmovupd zmm7, [rax + rbx]
    lea  r9,  [r9 + 2*rdx]
.endm

.macro NTT_COLS_R4_STORE8
    mov  rcx, [rsp + 56]
    mov  rax, [rsp + 48]
    lea  r11, [r15 + 2*rax]
    vmovupd [r15],       zmm0
    vmovupd [r15 + rax], zmm1
    vmovupd [r11],       zmm2
    vmovupd [r11 + rax], zmm3
    add  r15, rcx
    lea  r11, [r15 + 2*rax]
    vmovupd [r15],       zmm4
    vmovupd [r15 + rax], zmm5
    vmovupd [r11],       zmm6
    vmovupd [r11 + rax], zmm7
    add  r15, rcx
.endm

.macro NTT_R16_LOAD16
    vmovupd zmm0,  [r9]
    vmovupd zmm1,  [r9 + rbx]
    vmovupd zmm2,  [r9 + 2*rbx]
    vmovupd zmm3,  [r9 + rax]
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovupd zmm4,  [r11]
    vmovupd zmm5,  [r11 + rbx]
    vmovupd zmm6,  [r11 + 2*rbx]
    vmovupd zmm7,  [r11 + rax]
    vmovupd zmm8,  [r8]
    vmovupd zmm9,  [r8 + rbx]
    vmovupd zmm10, [r8 + 2*rbx]
    vmovupd zmm11, [r8 + rax]
    lea  r11, [r8 + 4*rbx]
    vmovupd zmm12, [r11]
    vmovupd zmm13, [r11 + rbx]
    vmovupd zmm14, [r11 + 2*rbx]
    vmovupd zmm15, [r11 + rax]
.endm

.macro NTT_R16_STORE16
    vmovupd [r9],         zmm0
    vmovupd [r9 + rbx],   zmm1
    vmovupd [r9 + 2*rbx], zmm2
    vmovupd [r9 + rax],   zmm3
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovupd [r11],         zmm4
    vmovupd [r11 + rbx],   zmm5
    vmovupd [r11 + 2*rbx], zmm6
    vmovupd [r11 + rax],   zmm7
    vmovupd [r8],          zmm8
    vmovupd [r8 + rbx],    zmm9
    vmovupd [r8 + 2*rbx],  zmm10
    vmovupd [r8 + rax],    zmm11
    lea  r11, [r8 + 4*rbx]
    vmovupd [r11],         zmm12
    vmovupd [r11 + rbx],   zmm13
    vmovupd [r11 + 2*rbx], zmm14
    vmovupd [r11 + rax],   zmm15
.endm

.macro NTT_STORE8_R2
    vmovupd [r9 + 0],         zmm0
    vmovupd [r9 + 64],        zmm1
    vmovupd [r9 + 128],       zmm2
    vmovupd [r9 + 192],       zmm3
    vmovupd [r9 + rbx + 0],   zmm4
    vmovupd [r9 + rbx + 64],  zmm5
    vmovupd [r9 + rbx + 128], zmm6
    vmovupd [r9 + rbx + 192], zmm7
.endm

.macro NTT_LOAD8_R2
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + 128]
    vmovupd zmm3, [r9 + 192]
    vmovupd zmm4, [r9 + rbx + 0]
    vmovupd zmm5, [r9 + rbx + 64]
    vmovupd zmm6, [r9 + rbx + 128]
    vmovupd zmm7, [r9 + rbx + 192]
.endm

.macro CRT_R30_PACK_W01
    vpsllq zmm4, zmm17, 30
    vporq  zmm0, zmm16, zmm4
    vpsllq zmm5, zmm18, 60
    vporq  zmm0, zmm0,  zmm5
    vpsrlq zmm1, zmm18, 4
    vpsllq zmm4, zmm19, 26
    vporq  zmm1, zmm1,  zmm4
    vpsllq zmm5, zmm20, 56
    vporq  zmm1, zmm1,  zmm5
.endm

.macro CRT_GARNER8_SHP_PRE
    vmulpd zmm8,  zmm0, zmm24
    vmulpd zmm9,  zmm1, zmm24
    vmulpd zmm10, zmm2, zmm24
    vmulpd zmm11, zmm3, zmm24
    vmulpd zmm12, zmm4, zmm24
    vmulpd zmm13, zmm5, zmm24
    vmulpd zmm14, zmm6, zmm24
    vmulpd zmm15, zmm7, zmm24
    vmulpd zmm16, zmm0, zmm25
    vmulpd zmm17, zmm1, zmm25
    vmulpd zmm18, zmm2, zmm25
    vmulpd zmm19, zmm3, zmm25
    vmulpd zmm20, zmm4, zmm25
    vmulpd zmm21, zmm5, zmm25
    vmulpd zmm22, zmm6, zmm25
    vmulpd zmm23, zmm7, zmm25
    vfmsub213pd zmm0, zmm24, zmm8
    vfmsub213pd zmm1, zmm24, zmm9
    vfmsub213pd zmm2, zmm24, zmm10
    vfmsub213pd zmm3, zmm24, zmm11
    vfmsub213pd zmm4, zmm24, zmm12
    vfmsub213pd zmm5, zmm24, zmm13
    vfmsub213pd zmm6, zmm24, zmm14
    vfmsub213pd zmm7, zmm24, zmm15
    vrndscalepd zmm16, zmm16, 8
    vrndscalepd zmm17, zmm17, 8
    vrndscalepd zmm18, zmm18, 8
    vrndscalepd zmm19, zmm19, 8
    vrndscalepd zmm20, zmm20, 8
    vrndscalepd zmm21, zmm21, 8
    vrndscalepd zmm22, zmm22, 8
    vrndscalepd zmm23, zmm23, 8
.endm

.macro CRT_GARNER8_SHP_POST
    vfnmadd231pd zmm8,  zmm16, zmm29
    vfnmadd231pd zmm9,  zmm17, zmm29
    vfnmadd231pd zmm10, zmm18, zmm29
    vfnmadd231pd zmm11, zmm19, zmm29
    vfnmadd231pd zmm12, zmm20, zmm29
    vfnmadd231pd zmm13, zmm21, zmm29
    vfnmadd231pd zmm14, zmm22, zmm29
    vfnmadd231pd zmm15, zmm23, zmm29
    vaddpd zmm0, zmm8,  zmm0
    vaddpd zmm1, zmm9,  zmm1
    vaddpd zmm2, zmm10, zmm2
    vaddpd zmm3, zmm11, zmm3
    vaddpd zmm4, zmm12, zmm4
    vaddpd zmm5, zmm13, zmm5
    vaddpd zmm6, zmm14, zmm6
    vaddpd zmm7, zmm15, zmm7
.endm


.macro NTT_COLS_R2_LOAD8
    vmovupd zmm0, [r9]
    vmovupd zmm1, [r9 + rbx]
    lea  rcx, [r9 + rdx]
    vmovupd zmm2, [rcx]
    vmovupd zmm3, [rcx + rbx]
    lea  r11, [r9 + 2*rdx]
    vmovupd zmm4, [r11]
    vmovupd zmm5, [r11 + rbx]
    lea  rax, [r11 + rdx]
    vmovupd zmm6, [rax]
    vmovupd zmm7, [rax + rbx]
    lea  r9,  [r9 + 4*rdx]
.endm

.macro NTT_COLS_R2_STORE8
    mov  rcx, [rsp + 56]
    mov  rax, [rsp + 48]
    vmovupd [r15],       zmm0
    vmovupd [r15 + rax], zmm1
    add  r15, rcx
    vmovupd [r15],       zmm2
    vmovupd [r15 + rax], zmm3
    add  r15, rcx
    vmovupd [r15],       zmm4
    vmovupd [r15 + rax], zmm5
    add  r15, rcx
    vmovupd [r15],       zmm6
    vmovupd [r15 + rax], zmm7
    add  r15, rcx
.endm

.macro CRT_R30_SPLIT_6 base
    mov  rcx, rbx
    and  ecx, 0x3FFFFFFF
    mov  [rsp + \base + 0], rcx
    mov  rcx, rbx
    shr  rcx, 30
    and  ecx, 0x3FFFFFFF
    mov  [rsp + \base + 8], rcx
    shr  rbx, 60
    mov  rcx, rdx
    shl  rcx, 4
    or   rbx, rcx
    and  ebx, 0x3FFFFFFF
    mov  [rsp + \base + 16], rbx
    mov  rcx, rdx
    shr  rcx, 26
    and  ecx, 0x3FFFFFFF
    mov  [rsp + \base + 24], rcx
    shr  rdx, 56
    mov  rcx, rsi
    shl  rcx, 8
    or   rdx, rcx
    and  edx, 0x3FFFFFFF
    mov  [rsp + \base + 32], rdx
    mov  rcx, rsi
    shr  rcx, 22
    and  ecx, 0x3FFFFFFF
    mov  [rsp + \base + 40], rcx
.endm

LOCAL_FN supi_k_add_n
    LIMB_ENTER_FAST
    xor  eax, eax
    cmp  rcx, 8
    jb   .Ladd_tail

.p2align 4
.Ladd_loop8:
    bt   eax, 0
    mov  r8,  [rsi + 0]
    mov  r9,  [rsi + 8]
    mov  r10, [rsi + 16]
    mov  r11, [rsi + 24]
    adcx r8,  [rdx + 0]
    adcx r9,  [rdx + 8]
    adcx r10, [rdx + 16]
    adcx r11, [rdx + 24]
    mov  [rdi + 0],  r8
    mov  [rdi + 8],  r9
    mov  [rdi + 16], r10
    mov  [rdi + 24], r11

    mov  r8,  [rsi + 32]
    mov  r9,  [rsi + 40]
    mov  r10, [rsi + 48]
    mov  r11, [rsi + 56]
    adcx r8,  [rdx + 32]
    adcx r9,  [rdx + 40]
    adcx r10, [rdx + 48]
    adcx r11, [rdx + 56]
    mov  [rdi + 32], r8
    mov  [rdi + 40], r9
    mov  [rdi + 48], r10
    mov  [rdi + 56], r11
    setc al

    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Ladd_loop8

.Ladd_tail:
    test rcx, rcx
    jz   .Ladd_done
    bt   eax, 0
.Ladd_loop1:
    mov  r8, [rsi]
    adcx r8, [rdx]
    mov  [rdi], r8
    lea  rsi, [rsi + 8]
    lea  rdx, [rdx + 8]
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Ladd_loop1
    setc al

.Ladd_done:
    movzx eax, al
    LIMB_LEAVE_FAST

// [1] sub_n(dst: rdi, a: rsi, b: rdx, n: rcx) -> rax (borrow)
LOCAL_FN supi_k_sub_n
    LIMB_ENTER_FAST
    xor  eax, eax
    cmp  rcx, 8
    jb   .Lsub_tail

.p2align 4
.Lsub_loop8:
    bt   eax, 0
    mov  r8,  [rsi + 0]
    mov  r9,  [rsi + 8]
    mov  r10, [rsi + 16]
    mov  r11, [rsi + 24]
    sbb  r8,  [rdx + 0]
    sbb  r9,  [rdx + 8]
    sbb  r10, [rdx + 16]
    sbb  r11, [rdx + 24]
    mov  [rdi + 0],  r8
    mov  [rdi + 8],  r9
    mov  [rdi + 16], r10
    mov  [rdi + 24], r11

    mov  r8,  [rsi + 32]
    mov  r9,  [rsi + 40]
    mov  r10, [rsi + 48]
    mov  r11, [rsi + 56]
    sbb  r8,  [rdx + 32]
    sbb  r9,  [rdx + 40]
    sbb  r10, [rdx + 48]
    sbb  r11, [rdx + 56]
    mov  [rdi + 32], r8
    mov  [rdi + 40], r9
    mov  [rdi + 48], r10
    mov  [rdi + 56], r11
    setc al

    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lsub_loop8

.Lsub_tail:
    test rcx, rcx
    jz   .Lsub_done
    bt   eax, 0
.Lsub_loop1:
    mov  r8, [rsi]
    sbb  r8, [rdx]
    mov  [rdi], r8
    lea  rsi, [rsi + 8]
    lea  rdx, [rdx + 8]
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Lsub_loop1
    setc al

.Lsub_done:
    movzx eax, al
    LIMB_LEAVE_FAST

// [2] mul_1(dst: rdi, a: rsi, n: rdx, m: rcx) -> rax (carry)
LOCAL_FN supi_k_mul_1
    LIMB_ENTER_FAST
    mov  r8, rdx                        // r8 = n
    mov  rdx, rcx                       // rdx = m (implicit source for MULX)
    xor  eax, eax                       // rax = 64-bit carry limb
    cmp  r8, 4
    jb   .Lmul1_tail

.p2align 4
.Lmul1_loop4:
    xor  r11d, r11d                     // CF = 0, r11 = 0
    mulx r10, r9,  [rsi + 0]
    adcx r9,  rax
    mov  [rdi + 0],  r9

    mulx rax, rcx, [rsi + 8]
    adcx rcx, r10
    mov  [rdi + 8],  rcx

    mulx r10, r9,  [rsi + 16]
    adcx r9,  rax
    mov  [rdi + 16], r9

    mulx rax, rcx, [rsi + 24]
    adcx rcx, r10
    mov  [rdi + 24], rcx

    adcx rax, r11                       // rax = hi3 + CF
    lea  rsi, [rsi + 32]
    lea  rdi, [rdi + 32]
    sub  r8, 4
    cmp  r8, 4
    jae  .Lmul1_loop4

.Lmul1_tail:
    test r8, r8
    jz   .Lmul1_done
.Lmul1_loop1:
    xor  r11d, r11d
    mulx r10, r9, [rsi]
    adcx r9,  rax
    adcx r10, r11
    mov  [rdi], r9
    mov  rax, r10
    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 8]
    dec  r8
    jnz  .Lmul1_loop1

.Lmul1_done:
    LIMB_LEAVE_FAST

// [3] addmul_1(dst: rdi, a: rsi, n: rdx, m: rcx) -> rax (carry)
// Uses dual independent carry chains (ADCX for product hi limbs, ADOX for dst accumulation).
LOCAL_FN supi_k_addmul_1
    LIMB_ENTER_FAST
    mov  r8, rdx                        // r8 = n
    mov  rdx, rcx                       // rdx = m
    xor  eax, eax                       // rax = incoming 64-bit carry limb
    mov  rcx, r8
    shr  rcx, 2                         // blocks of four limbs
    jz   .Laddmul1_tail
    xor  r11d, r11d                     // CF = 0, OF = 0, r11 = 0

    // Both carry chains run through the whole loop: nothing in it but ADCX and ADOX touches
    // CF or OF (LEA and JRCXZ leave the flags alone), so a limb costs one step of each chain.
.p2align 4
.Laddmul1_loop4:
    mulx r10, r9, [rsi + 0]
    adcx r9,  rax
    adox r9,  [rdi + 0]
    mov  [rdi + 0], r9

    mulx rax, r9, [rsi + 8]
    adcx r9,  r10
    adox r9,  [rdi + 8]
    mov  [rdi + 8], r9

    mulx r10, r9, [rsi + 16]
    adcx r9,  rax
    adox r9,  [rdi + 16]
    mov  [rdi + 16], r9

    mulx rax, r9, [rsi + 24]
    adcx r9,  r10
    adox r9,  [rdi + 24]
    mov  [rdi + 24], r9

    lea  rsi, [rsi + 32]
    lea  rdi, [rdi + 32]
    lea  rcx, [rcx - 1]
    jrcxz .Laddmul1_loop4_end
    jmp  .Laddmul1_loop4
.Laddmul1_loop4_end:
    adcx rax, r11                       // close both chains into the carry limb
    adox rax, r11
    and  r8, 3

.Laddmul1_tail:
    test r8, r8
    jz   .Laddmul1_done
.Laddmul1_loop1:
    xor  r11d, r11d
    mulx r10, r9, [rsi]
    adcx r9,  rax
    adox r9,  [rdi]
    mov  [rdi], r9
    adcx r10, r11
    adox r10, r11
    mov  rax, r10
    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 8]
    dec  r8
    jnz  .Laddmul1_loop1

.Laddmul1_done:
    LIMB_LEAVE_FAST

// [4] mul_base(dst: rdi, a: rsi, b: rdx, lens: rcx /* &[na, nb, rows_max] */)
//
// dst[0 .. na + nb] = a * b, a row for every limb of the shorter operand: the first row is the
// product of the longer operand and one limb, every other row adds such a product into dst.
// A row runs on two carry chains, CF for the high half of a limb's product into the low half
// of the next and OF for the sums with dst; both are clear when a row ends, since its top limb
// cannot overflow.
//
// Rows of up to eight limbs are straight code, one copy for each length, reached once a call
// through a table. Longer rows run an eight-limb loop that is entered where its first pass
// takes ((na - 1) mod 8) + 1 limbs, so that no row has a tail.
//
// Where the shorter operand has more than rows_max limbs and at most 64, and the longer at
// most 128, the product is made on 28-bit digits in the 512-bit registers instead (.Lvmb, after
// the rows). rows_max is the caller's: the length up to which rows are the faster of the two on
// the machine at hand, which the plan measures. The two bounds above it are this body's own.

// One limb of a row: rdx = the row's limb of b, rsi and rdi = a and dst at the pass, \T = the
// limb's place in it. Its high half goes to r9 where \T is even and to r10 where it is odd,
// and the high half before it comes from the other of the two. \ADD = 1 adds dst in.
.macro MB_LIMB T, ADD
.if ((\T) & 1) == 0
    mulx r9,  rax, [rsi + 8*(\T)]
    adcx rax, r10
.else
    mulx r10, rax, [rsi + 8*(\T)]
    adcx rax, r9
.endif
.if \ADD
    adox rax, [rdi + 8*(\T)]
.endif
    mov  [rdi + 8*(\T)], rax
.endm

// A whole row of \N limbs (1..8) and its top limb. r8 = 0; CF and OF are clear before and after.
.macro MB_SMALL_ROW N, ADD
    mulx r9,  rax, [rsi]
.if \ADD
    adox rax, [rdi]
.endif
    mov  [rdi], rax
.if \N > 1
    MB_LIMB 1, \ADD
.endif
.if \N > 2
    MB_LIMB 2, \ADD
.endif
.if \N > 3
    MB_LIMB 3, \ADD
.endif
.if \N > 4
    MB_LIMB 4, \ADD
.endif
.if \N > 5
    MB_LIMB 5, \ADD
.endif
.if \N > 6
    MB_LIMB 6, \ADD
.endif
.if \N > 7
    MB_LIMB 7, \ADD
.endif
.if ((\N) & 1) == 1
.if \N > 1
    adcx r9,  r8
.endif
.if \ADD
    adox r9,  r8
.endif
    mov  [rdi + 8*(\N)], r9
.else
    adcx r10, r8
.if \ADD
    adox r10, r8
.endif
    mov  [rdi + 8*(\N)], r10
.endif
.endm

// The product for a longer operand of \N limbs (1..8): r11 = the end of b, rcx = the row less
// the number of rows (it counts up to zero; INC leaves CF alone and clears OF here).
// Uses only volatile GPRs (+ rdi, rsi on Win64), avoiding 12 callee-saved push/pops on <= 8 limbs.
.macro MB_SMALL N
.p2align 4
.Lmb_small_\N:
    xor  r8d, r8d                       // r8 = 0, CF = OF = 0
    MB_SMALL_ROW \N, 0
    inc  rcx
    jz   .Lmb_small_done_\N
.p2align 4
.Lmb_small_row_\N:
    mov  rdx, [r11 + 8*rcx]
    lea  rdi, [rdi + 8]
    MB_SMALL_ROW \N, 1
    inc  rcx
    jnz  .Lmb_small_row_\N
.Lmb_small_done_\N:
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    ret
.endm

LOCAL_FN supi_k_mul_base
.if SUPI_OS == 1
    push rdi
    push rsi
    mov  rdi, rcx
    mov  rsi, rdx
    mov  rdx, r8
    mov  rcx, r9
.endif
    mov  r8,  [rcx + 0]                 // na
    mov  rax, [rcx + 16]                // rows_max
    mov  rcx, [rcx + 8]                 // nb
    test r8,  r8
    jz   .Lmb_small_ret
    test rcx, rcx
    jz   .Lmb_small_ret
    cmp  r8,  rcx
    jae  .Lmulbase_ordered
    xchg r8,  rcx
    xchg rsi, rdx
.Lmulbase_ordered:                      // a = rsi (r8 limbs, the longer), b = rdx (rcx limbs), rax = rows_max
    cmp  r8,  8
    ja   .Lmb_long
    lea  r11, [rdx + 8*rcx]             // the end of b
    neg  rcx
    mov  rdx, [r11 + 8*rcx]             // b[0]
    cmp  r8,  4
    ja   .Lmb_small_5to8
    cmp  r8,  2
    ja   .Lmb_small_3to4
    cmp  r8,  1
    je   .Lmb_small_1
    jmp  .Lmb_small_2
.Lmb_small_3to4:
    cmp  r8,  3
    je   .Lmb_small_3
    jmp  .Lmb_small_4
.Lmb_small_5to8:
    cmp  r8,  6
    ja   .Lmb_small_7to8
    je   .Lmb_small_6
    jmp  .Lmb_small_5
.Lmb_small_7to8:
    cmp  r8,  7
    je   .Lmb_small_7
    jmp  .Lmb_small_8

    MB_SMALL 1
    MB_SMALL 2
    MB_SMALL 3
    MB_SMALL 4
    MB_SMALL 5
    MB_SMALL 6
    MB_SMALL 7
    MB_SMALL 8

.p2align 4
.Lmb_long:
    // Shorter operand <= rows_max stays on scalar MULX/ADCX/ADOX rows; above rows_max uses
    // direct 28-bit vector multiplication (.Lvmb) up to 64 x 128 and 2D vector block tiling above.
    cmp  rcx, rax
    jbe  .Lmb_long_scalar
    cmp  rcx, 64
    ja   .Lmb_tiled_vmb
    cmp  r8,  128
    jbe  .Lvmb

.Lmb_tiled_vmb:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 1664
    and  rsp, -64
    mov  qword ptr [rsp], 0
    mov  [rsp + 1536], rdi              // dst
    mov  [rsp + 1544], rsi              // a
    mov  [rsp + 1552], r8               // na
    mov  [rsp + 1560], rdx              // b
    mov  [rsp + 1568], rcx              // nb
    mov  [rsp + 1576], rax              // rows_max

    lea  rcx, [r8 + rcx]
    mov  r9,  rdi
    xor  eax, eax
.Lmb_tiled_zero:
    mov  [r9], rax
    lea  r9, [r9 + 8]
    dec  rcx
    jnz  .Lmb_tiled_zero

    xor  eax, eax
    mov  [rsp + 1592], rax              // ib = 0
.Lmb_tiled_ib_loop:
    mov  rax, [rsp + 1592]              // ib
    mov  rcx, [rsp + 1568]              // nb
    sub  rcx, rax                       // rem_b = nb - ib
    mov  edx, 64
    cmp  rcx, 64
    cmova rcx, rdx                      // lb = min(64, nb - ib)
    mov  [rsp + 1600], rcx

    xor  eax, eax
    mov  [rsp + 1608], rax              // ia = 0
.Lmb_tiled_ia_loop:
    mov  rax, [rsp + 1608]              // ia
    mov  r8,  [rsp + 1552]              // na
    sub  r8,  rax                       // rem_a = na - ia
    mov  edx, 128
    cmp  r8,  128
    cmova r8, rdx                       // la = min(128, na - ia)
    mov  [rsp + 1616], r8

    mov  rsi, [rsp + 1544]
    lea  rsi, [rsi + 8*rax]             // &a[ia]
    mov  rbx, [rsp + 1592]              // ib
    mov  rdx, [rsp + 1560]
    lea  rdx, [rdx + 8*rbx]             // &b[ib]
    mov  rcx, [rsp + 1600]              // lb

    cmp  r8,  rcx
    jae  .Lmb_tiled_ord
    xchg r8,  rcx
    xchg rsi, rdx
.Lmb_tiled_ord:
    cmp  rcx, [rsp + 1576]
    jbe  .Lmb_tiled_do_sc
    cmp  r8,  9
    jb   .Lmb_tiled_do_sc

    mov  rdi, rsp                       // tile_prod[0..192]
    call .Lvmb_core
    mov  rax, [rsp + 1592]
    add  rax, [rsp + 1608]              // ia + ib
    mov  rdi, [rsp + 1536]
    lea  rdi, [rdi + 8*rax]             // &dst[ia + ib]
    mov  rsi, rsp
    mov  rcx, [rsp + 1600]
    add  rcx, [rsp + 1616]              // la + lb
    call .Lblk_add_into_dst
    jmp  .Lmb_tiled_ia_next

.Lmb_tiled_do_sc:
    mov  rax, [rsp + 1592]
    add  rax, [rsp + 1608]
    mov  rdi, [rsp + 1536]
    lea  rdi, [rdi + 8*rax]
    call .Lblk_acc_scalar

.Lmb_tiled_ia_next:
    mov  rax, [rsp + 1608]
    add  rax, 128
    cmp  rax, [rsp + 1552]
    jae  .Lmb_tiled_ib_next
    mov  [rsp + 1608], rax
    jmp  .Lmb_tiled_ia_loop

.Lmb_tiled_ib_next:
    mov  rax, [rsp + 1592]
    add  rax, 64
    cmp  rax, [rsp + 1568]
    jae  .Lmb_tiled_done
    mov  [rsp + 1592], rax
    jmp  .Lmb_tiled_ib_loop

.Lmb_tiled_done:
    lea  rsp, [rbp - 40]
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    jmp  .Lmb_small_ret

.Lmb_long_scalar:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r15, rcx                       // nb
    mov  r12, rsi                       // a
    mov  r13, rdx                       // b, at the row's limb
    mov  r14, rdi                       // dst, at the row's first limb
    lea  rax, [r8 - 1]
    mov  rbx, rax
    shr  rbx, 3
    inc  rbx                            // passes a row
    and  eax, 7                         // limbs of a row's first pass, less one
    lea  r8,  [8*rax - 56]              // the first pass ends with the loop's eighth limb
    lea  r11, [rip + .Lmb_long_table]
    movsxd r10, dword ptr [r11 + 4*rax + 32]
    movsxd rax, dword ptr [r11 + 4*rax]
    add  rax, r11                       // where the first row enters its loop
    add  r11, r10                       // where every other row enters its loop
    mov  rdx, [r13]
    lea  rsi, [r12 + r8]
    lea  rdi, [r14 + r8]
    mov  rcx, rbx
    xor  r9d, r9d                       // no high half yet; CF = OF = 0
    xor  r10d, r10d
    jmp  rax

    // The first row: dst = a * b[0]. Nothing in the loop but ADCX touches CF (LEA and JRCXZ
    // leave the flags alone).
.p2align 4
.Lmb_long_first_top:
.Lmb_long_first_e8:
    MB_LIMB 0, 0
.Lmb_long_first_e7:
    MB_LIMB 1, 0
.Lmb_long_first_e6:
    MB_LIMB 2, 0
.Lmb_long_first_e5:
    MB_LIMB 3, 0
.Lmb_long_first_e4:
    MB_LIMB 4, 0
.Lmb_long_first_e3:
    MB_LIMB 5, 0
.Lmb_long_first_e2:
    MB_LIMB 6, 0
.Lmb_long_first_e1:
    MB_LIMB 7, 0
    lea  rcx, [rcx - 1]
    jrcxz .Lmb_long_first_end
    lea  rsi, [rsi + 64]
    lea  rdi, [rdi + 64]
    jmp  .Lmb_long_first_top
.Lmb_long_first_end:
    adcx r10, rcx                       // rcx = 0: the top limb
    mov  [rdi + 64], r10
    dec  r15
    jz   .Lmulbase_done

    // Every other row: dst[j .. j + na + 1] += a * b[j].
.p2align 4
.Lmb_long_row:
    lea  r13, [r13 + 8]
    lea  r14, [r14 + 8]
    mov  rdx, [r13]
    lea  rsi, [r12 + r8]
    lea  rdi, [r14 + r8]
    mov  rcx, rbx
    xor  r9d, r9d                       // no high half yet; CF = OF = 0
    xor  r10d, r10d
    jmp  r11

.p2align 4
.Lmb_long_row_top:
.Lmb_long_row_e8:
    MB_LIMB 0, 1
.Lmb_long_row_e7:
    MB_LIMB 1, 1
.Lmb_long_row_e6:
    MB_LIMB 2, 1
.Lmb_long_row_e5:
    MB_LIMB 3, 1
.Lmb_long_row_e4:
    MB_LIMB 4, 1
.Lmb_long_row_e3:
    MB_LIMB 5, 1
.Lmb_long_row_e2:
    MB_LIMB 6, 1
.Lmb_long_row_e1:
    MB_LIMB 7, 1
    lea  rcx, [rcx - 1]
    jrcxz .Lmb_long_row_end
    lea  rsi, [rsi + 64]
    lea  rdi, [rdi + 64]
    jmp  .Lmb_long_row_top
.Lmb_long_row_end:
    adcx r10, rcx                       // rcx = 0: the top limb
    adox r10, rcx
    mov  [rdi + 64], r10
    dec  r15
    jnz  .Lmb_long_row

.Lmulbase_done:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
.Lmb_small_ret:
.if SUPI_OS == 1
    pop  rsi
    pop  rdi
.endif
    ret

// Where the code for each length starts, as distances from the table (kept in the text
// section, next to the code they point into, so that they are plain numbers).
.p2align 2
.Lmb_long_table:
    .long .Lmb_long_first_e1 - .Lmb_long_table
    .long .Lmb_long_first_e2 - .Lmb_long_table
    .long .Lmb_long_first_e3 - .Lmb_long_table
    .long .Lmb_long_first_e4 - .Lmb_long_table
    .long .Lmb_long_first_e5 - .Lmb_long_table
    .long .Lmb_long_first_e6 - .Lmb_long_table
    .long .Lmb_long_first_e7 - .Lmb_long_table
    .long .Lmb_long_first_e8 - .Lmb_long_table
    .long .Lmb_long_row_e1 - .Lmb_long_table
    .long .Lmb_long_row_e2 - .Lmb_long_table
    .long .Lmb_long_row_e3 - .Lmb_long_table
    .long .Lmb_long_row_e4 - .Lmb_long_table
    .long .Lmb_long_row_e5 - .Lmb_long_table
    .long .Lmb_long_row_e6 - .Lmb_long_table
    .long .Lmb_long_row_e7 - .Lmb_long_table
    .long .Lmb_long_row_e8 - .Lmb_long_table


// ---------------------------------------------------------------------------
// mul_base on the vector unit: a short operand of up to 64 limbs, a long one of up to 128.
//
// Both operands are cut into digits of 28 bits. A digit of the long operand, in all eight
// lanes, multiplies the short operand's digits eight at a time (VPMULUDQ), and the products are
// added to column sums held in up to twenty registers; a column takes at most 147 products
// below 2^56, so a sum stays below 2^64 and no carry is looked at until the end. The products
// of a digit start one column further up than those of the digit before it: the short operand
// is kept in eight copies, each a lane further up than the last, so that every load is a whole
// aligned register. After eight digits the lowest register is complete, is stored, and the
// registers move down by one.
//
// At the end column c is S_c = l_c + 2^28 h_c: the columns are put together two by two,
// P_m = (l_2m + h_(2m-1)) + 2^28 (l_(2m+1) + h_2m) < 2^64, and the product is the sum of
// P_m 2^(56 m): seven bytes a pair, with what a pair has above them carried into the next.
// What a pair has above its seven bytes is less than 2^8, so the seven bytes of the pair above
// plus that carry stay within seven bytes unless those bytes are within 2^8 of all ones: for
// every pair but the last eight or fewer, the bytes are therefore made eight pairs at a time
// from each pair and the one below it alone, and written fifty-six bytes a step. The sums are
// collected, and where one of them did outgrow its seven bytes, which no product of ordinary
// numbers does, the whole product is written again by the chain that carries pair by pair. That
// chain also writes the last pairs, whose stores have to end with the product.
//
// The bounds: twenty registers of sums take a short operand of up to 66 limbs (64 is used),
// and the frame is laid out for a long operand of 128 limbs. From which length of the short
// operand this is the faster of the two ways is not this file's to say: it is the caller's
// rows_max (14 limbs and more on a Zen 5 core, alone and two threads to the core).
//
// Stack: [0, 160) xmm6..xmm15 (Windows), [160, 192) scalars, [192, 2688) the long operand's
// digits, [2688, 13440) the eight copies of the short operand (1344 bytes apart),
// [13440, 17344) the column sums, then the pairs.
// ---------------------------------------------------------------------------

// zmm0 = eight limbs (seven are used) -> zmm2 = digits 0..7, zmm0 = digits 8..15.
// zmm4 = .Lvmb_perm_d, zmm5 = .Lvmb_shuf_in, zmm16 = 2^28 - 1, zmm17/zmm18 = .Lvmb_il_lo/_hi.
.macro VMB_SPLIT
    vpermd    zmm0, zmm4, zmm0          // the fourteen bytes of two pairs of digits to each lane
    vpshufb   zmm0, zmm0, zmm5          // a pair of digits (56 bits) in each quadword
    vpsrlq    zmm1, zmm0, 28            // the odd digits
    vpandq    zmm0, zmm0, zmm16         // the even digits
    vmovdqa64 zmm2, zmm17
    vpermi2q  zmm2, zmm0, zmm1
    vpermt2q  zmm0, zmm18, zmm1
.endm

// min(8, rcx) limbs at rsi, the rest zero -> zmm0
.macro VMB_LOAD
    mov  eax, 8
    cmp  rcx, 8
    cmovb eax, ecx
    mov  edx, -1
    bzhi edx, edx, eax
    kmovw k1, edx
    vmovdqu64 zmm0{k1}{z}, [rsi]
.endm

// The vector \CUR of the short operand's digits in its eight copies, \PREV = the vector before it.
.macro VMB_COPIES CUR, PREV, OFF
    vmovdqa64 [rbx + \OFF], \CUR
    valignq   zmm1, \CUR, \PREV, 7
    vmovdqa64 [rbx + \OFF + 1344], zmm1
    valignq   zmm1, \CUR, \PREV, 6
    vmovdqa64 [rbx + \OFF + 2688], zmm1
    valignq   zmm1, \CUR, \PREV, 5
    vmovdqa64 [rbx + \OFF + 4032], zmm1
    valignq   zmm1, \CUR, \PREV, 4
    vmovdqa64 [rbx + \OFF + 5376], zmm1
    valignq   zmm1, \CUR, \PREV, 3
    vmovdqa64 [rbx + \OFF + 6720], zmm1
    valignq   zmm1, \CUR, \PREV, 2
    vmovdqa64 [rbx + \OFF + 8064], zmm1
    valignq   zmm1, \CUR, \PREV, 1
    vmovdqa64 [rbx + \OFF + 9408], zmm1
.endm

// The products of two digits of the long operand (zmm0, zmm1) and one vector of the short
// operand, in the copies of the two digits' shifts, into the sum zmm\R.
.macro VMB_PAIR I, R, W
.Lvmb_row_e\W:
    vpmuludq zmm2, zmm0, [rsi + 64*\I]
    vpmuludq zmm3, zmm1, [rsi + 1344 + 64*\I]
    vpaddq   zmm2, zmm2, zmm3
    vpaddq   zmm\R, zmm\R, zmm2
.endm

.p2align 4
.Lvmb:                                  // tail-jump entry: rdi = dst, rsi = long (r8), rdx = short (rcx)
    call .Lvmb_core
    jmp  .Lmb_small_ret

.p2align 4
.Lvmb_core:                             // callable: rdi = dst, rsi = long (r8 <= 128), rdx = short (rcx <= 64)
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r15, rcx
    .rept 4
    sub  rsp, 4096
    mov  qword ptr [rsp], 0
    .endr
    sub  rsp, 960
    and  rsp, -64
    mov  qword ptr [rsp], 0
    mov  [rsp + 160], rdi
    lea  rax, [r8 + r15]
    mov  [rsp + 168], rax               // limbs of the product
    mov  r13, r8                        // limbs of the long operand
    mov  r14, rdx                       // the short operand
    vmovdqa64 zmm4,  [rip + .Lvmb_perm_d]
    vmovdqa64 zmm5,  [rip + .Lvmb_shuf_in]
    vpbroadcastq zmm16, [rip + .Lvmb_m28]
    vmovdqa64 zmm17, [rip + .Lvmb_il_lo]
    vmovdqa64 zmm18, [rip + .Lvmb_il_hi]

    // the long operand's digits, sixteen to seven limbs
    lea  rbx, [rsp + 192]
    mov  rcx, r13
.p2align 4
.Lvmb_long_blk:
    VMB_LOAD
    VMB_SPLIT
    vmovdqa64 [rbx], zmm2
    vmovdqa64 [rbx + 64], zmm0
    add  rsi, 56
    add  rbx, 128
    sub  rcx, 7
    jg   .Lvmb_long_blk

    // the short operand's digits, in eight copies
    lea  rbx, [rsp + 2688]
    mov  rsi, r14
    mov  rcx, r15
    vpxorq zmm3, zmm3, zmm3             // the vector before the first
.p2align 4
.Lvmb_short_blk:
    VMB_LOAD
    VMB_SPLIT
    VMB_COPIES zmm2, zmm3, 0
    VMB_COPIES zmm0, zmm2, 64
    vmovdqa64 zmm3, zmm0
    add  rsi, 56
    add  rbx, 128
    sub  rcx, 7
    jg   .Lvmb_short_blk
    vpxorq zmm0, zmm0, zmm0
    VMB_COPIES zmm0, zmm3, 0            // what the last vector leaves for the one above it

    // W = sums a digit's products reach = (d + 6) / 8 + 1 for d = ceil(16 ns / 7) digits;
    // x / 7 = (x * 9363) >> 16 for x below 13000
    mov  eax, r15d
    shl  eax, 4
    add  eax, 6
    imul eax, eax, 9363
    shr  eax, 16
    add  eax, 6
    shr  eax, 3
    inc  eax
    mov  ecx, 20
    sub  ecx, eax                       // the sums are the registers zmm(12 + rcx) .. zmm31
.if SUPI_OS == 1
    cmp  ecx, 4
    jae  1f
    vmovups xmmword ptr [rsp + 96], xmm12
    vmovups xmmword ptr [rsp + 112], xmm13
    vmovups xmmword ptr [rsp + 128], xmm14
    vmovups xmmword ptr [rsp + 144], xmm15
1:
.endif
    lea  r11, [rip + .Lvmb_table]
    movsxd r9,  dword ptr [r11 + 4*rcx]
    movsxd r10, dword ptr [r11 + 4*rcx + 80]
    movsxd rax, dword ptr [r11 + 4*rcx + 160]
    movsxd rdi, dword ptr [r11 + 4*rcx + 240]
    add  r9,  r11                       // where a pair of rows starts
    add  r10, r11                       // where the lowest sum is stored and the others move down
    add  rax, r11                       // where the sums are stored at the end
    add  rdi, r11                       // where active sum registers are zeroed
    mov  [rsp + 176], rax
    shl  rcx, 6
    mov  [rsp + 184], rcx
    lea  rsi, [rsp + 2688]
    sub  rsi, rcx                       // the copies, so that zmm(12 + i) goes with [rsi + 64 i]
    lea  r11, [rsp + 13440]
    // epochs of eight digits: ceil(d / 8) for the long operand's d = ceil(16 nl / 7) digits
    mov  eax, r13d
    shl  eax, 4
    add  eax, 6
    imul eax, eax, 9363
    shr  eax, 16
    add  eax, 7
    shr  eax, 3
    mov  r8d, eax
    lea  rdx, [rsp + 192]
    mov  ecx, 4
    jmp  rdi
.Lvmb_zero_e20:
    vpxorq zmm12, zmm12, zmm12
.Lvmb_zero_e19:
    vpxorq zmm13, zmm13, zmm13
.Lvmb_zero_e18:
    vpxorq zmm14, zmm14, zmm14
.Lvmb_zero_e17:
    vpxorq zmm15, zmm15, zmm15
.Lvmb_zero_e16:
    vpxorq zmm16, zmm16, zmm16
.Lvmb_zero_e15:
    vpxorq zmm17, zmm17, zmm17
.Lvmb_zero_e14:
    vpxorq zmm18, zmm18, zmm18
.Lvmb_zero_e13:
    vpxorq zmm19, zmm19, zmm19
.Lvmb_zero_e12:
    vpxorq zmm20, zmm20, zmm20
.Lvmb_zero_e11:
    vpxorq zmm21, zmm21, zmm21
.Lvmb_zero_e10:
    vpxorq zmm22, zmm22, zmm22
.Lvmb_zero_e9:
    vpxorq zmm23, zmm23, zmm23
.Lvmb_zero_e8:
    vpxorq zmm24, zmm24, zmm24
.Lvmb_zero_e7:
    vpxorq zmm25, zmm25, zmm25
.Lvmb_zero_e6:
    vpxorq zmm26, zmm26, zmm26
.Lvmb_zero_e5:
    vpxorq zmm27, zmm27, zmm27
.Lvmb_zero_e4:
    vpxorq zmm28, zmm28, zmm28
.Lvmb_zero_e3:
    vpxorq zmm29, zmm29, zmm29
.Lvmb_zero_e2:
    vpxorq zmm30, zmm30, zmm30
.Lvmb_zero_e1:
    vpxorq zmm31, zmm31, zmm31

.p2align 4
.Lvmb_rows:
    vpbroadcastq zmm0, [rdx]
    vpbroadcastq zmm1, [rdx + 8]
    jmp  r9
.p2align 4
    VMB_PAIR 0, 12, 20
    VMB_PAIR 1, 13, 19
    VMB_PAIR 2, 14, 18
    VMB_PAIR 3, 15, 17
    VMB_PAIR 4, 16, 16
    VMB_PAIR 5, 17, 15
    VMB_PAIR 6, 18, 14
    VMB_PAIR 7, 19, 13
    VMB_PAIR 8, 20, 12
    VMB_PAIR 9, 21, 11
    VMB_PAIR 10, 22, 10
    VMB_PAIR 11, 23, 9
    VMB_PAIR 12, 24, 8
    VMB_PAIR 13, 25, 7
    VMB_PAIR 14, 26, 6
    VMB_PAIR 15, 27, 5
    VMB_PAIR 16, 28, 4
    VMB_PAIR 17, 29, 3
    VMB_PAIR 18, 30, 2
    VMB_PAIR 19, 31, 1
    add  rsi, 2688
    add  rdx, 16
    dec  ecx
    jnz  .Lvmb_rows
    jmp  r10

.Lvmb_rot_e20:
    vmovdqa64 [r11], zmm12
    jmp  .Lvmb_rot_c0
.Lvmb_rot_e19:
    vmovdqa64 [r11], zmm13
    jmp  .Lvmb_rot_c1
.Lvmb_rot_e18:
    vmovdqa64 [r11], zmm14
    jmp  .Lvmb_rot_c2
.Lvmb_rot_e17:
    vmovdqa64 [r11], zmm15
    jmp  .Lvmb_rot_c3
.Lvmb_rot_e16:
    vmovdqa64 [r11], zmm16
    jmp  .Lvmb_rot_c4
.Lvmb_rot_e15:
    vmovdqa64 [r11], zmm17
    jmp  .Lvmb_rot_c5
.Lvmb_rot_e14:
    vmovdqa64 [r11], zmm18
    jmp  .Lvmb_rot_c6
.Lvmb_rot_e13:
    vmovdqa64 [r11], zmm19
    jmp  .Lvmb_rot_c7
.Lvmb_rot_e12:
    vmovdqa64 [r11], zmm20
    jmp  .Lvmb_rot_c8
.Lvmb_rot_e11:
    vmovdqa64 [r11], zmm21
    jmp  .Lvmb_rot_c9
.Lvmb_rot_e10:
    vmovdqa64 [r11], zmm22
    jmp  .Lvmb_rot_c10
.Lvmb_rot_e9:
    vmovdqa64 [r11], zmm23
    jmp  .Lvmb_rot_c11
.Lvmb_rot_e8:
    vmovdqa64 [r11], zmm24
    jmp  .Lvmb_rot_c12
.Lvmb_rot_e7:
    vmovdqa64 [r11], zmm25
    jmp  .Lvmb_rot_c13
.Lvmb_rot_e6:
    vmovdqa64 [r11], zmm26
    jmp  .Lvmb_rot_c14
.Lvmb_rot_e5:
    vmovdqa64 [r11], zmm27
    jmp  .Lvmb_rot_c15
.Lvmb_rot_e4:
    vmovdqa64 [r11], zmm28
    jmp  .Lvmb_rot_c16
.Lvmb_rot_e3:
    vmovdqa64 [r11], zmm29
    jmp  .Lvmb_rot_c17
.Lvmb_rot_e2:
    vmovdqa64 [r11], zmm30
    jmp  .Lvmb_rot_c18
.Lvmb_rot_e1:
    vmovdqa64 [r11], zmm31
    jmp  .Lvmb_rot_c19
.Lvmb_rot_c0:
    vmovdqa64 zmm12, zmm13
.Lvmb_rot_c1:
    vmovdqa64 zmm13, zmm14
.Lvmb_rot_c2:
    vmovdqa64 zmm14, zmm15
.Lvmb_rot_c3:
    vmovdqa64 zmm15, zmm16
.Lvmb_rot_c4:
    vmovdqa64 zmm16, zmm17
.Lvmb_rot_c5:
    vmovdqa64 zmm17, zmm18
.Lvmb_rot_c6:
    vmovdqa64 zmm18, zmm19
.Lvmb_rot_c7:
    vmovdqa64 zmm19, zmm20
.Lvmb_rot_c8:
    vmovdqa64 zmm20, zmm21
.Lvmb_rot_c9:
    vmovdqa64 zmm21, zmm22
.Lvmb_rot_c10:
    vmovdqa64 zmm22, zmm23
.Lvmb_rot_c11:
    vmovdqa64 zmm23, zmm24
.Lvmb_rot_c12:
    vmovdqa64 zmm24, zmm25
.Lvmb_rot_c13:
    vmovdqa64 zmm25, zmm26
.Lvmb_rot_c14:
    vmovdqa64 zmm26, zmm27
.Lvmb_rot_c15:
    vmovdqa64 zmm27, zmm28
.Lvmb_rot_c16:
    vmovdqa64 zmm28, zmm29
.Lvmb_rot_c17:
    vmovdqa64 zmm29, zmm30
.Lvmb_rot_c18:
    vmovdqa64 zmm30, zmm31
.Lvmb_rot_c19:
    vpxorq zmm31, zmm31, zmm31
    add  r11, 64
    sub  rsi, 10752
    mov  ecx, 4
    dec  r8d
    jnz  .Lvmb_rows

    mov  rax, [rsp + 176]
    sub  r11, [rsp + 184]
    jmp  rax
.Lvmb_flush_e20:
    vmovdqa64 [r11 + 0], zmm12
.Lvmb_flush_e19:
    vmovdqa64 [r11 + 64], zmm13
.Lvmb_flush_e18:
    vmovdqa64 [r11 + 128], zmm14
.Lvmb_flush_e17:
    vmovdqa64 [r11 + 192], zmm15
.Lvmb_flush_e16:
    vmovdqa64 [r11 + 256], zmm16
.Lvmb_flush_e15:
    vmovdqa64 [r11 + 320], zmm17
.Lvmb_flush_e14:
    vmovdqa64 [r11 + 384], zmm18
.Lvmb_flush_e13:
    vmovdqa64 [r11 + 448], zmm19
.Lvmb_flush_e12:
    vmovdqa64 [r11 + 512], zmm20
.Lvmb_flush_e11:
    vmovdqa64 [r11 + 576], zmm21
.Lvmb_flush_e10:
    vmovdqa64 [r11 + 640], zmm22
.Lvmb_flush_e9:
    vmovdqa64 [r11 + 704], zmm23
.Lvmb_flush_e8:
    vmovdqa64 [r11 + 768], zmm24
.Lvmb_flush_e7:
    vmovdqa64 [r11 + 832], zmm25
.Lvmb_flush_e6:
    vmovdqa64 [r11 + 896], zmm26
.Lvmb_flush_e5:
    vmovdqa64 [r11 + 960], zmm27
.Lvmb_flush_e4:
    vmovdqa64 [r11 + 1024], zmm28
.Lvmb_flush_e3:
    vmovdqa64 [r11 + 1088], zmm29
.Lvmb_flush_e2:
    vmovdqa64 [r11 + 1152], zmm30
.Lvmb_flush_e1:
    vmovdqa64 [r11 + 1216], zmm31
    vpxorq zmm0, zmm0, zmm0
    vmovdqa64 [r11 + 1280], zmm0
    vmovdqa64 [r11 + 1344], zmm0

    // columns to pairs, sixteen columns a step; the pairs go where the columns were. The steps
    // are ceil(limbs of the product / 7), and all but the last also write their pairs' bytes:
    // a step writes 58 bytes from 56 times its number on, which for those steps ends inside
    // the product.
    lea  rsi, [rsp + 13440]
    mov  rbx, rsi
    mov  rdi, [rsp + 160]
    mov  eax, [rsp + 168]
    add  eax, 6
    imul eax, eax, 9363
    shr  eax, 16
    lea  r12d, [rax - 1]                // the steps that write bytes (one at least: ten limbs and more)
    mov  ecx, r12d
    vpbroadcastq zmm16, [rip + .Lvmb_m28]
    vpxorq    zmm17, zmm17, zmm17       // what the column before the step has above 28 bits
    vmovdqa64 zmm18, [rip + .Lvmb_even]
    vmovdqa64 zmm19, [rip + .Lvmb_odd]
    vpbroadcastq zmm20, [rip + .Lvmb_m56]
    vbroadcasti32x4 zmm21, xmmword ptr [rip + .Lvmb_shuf_out]
    vpxorq    zmm22, zmm22, zmm22       // every sum of seven bytes and a carry, or-ed together
    vpxorq    zmm23, zmm23, zmm23       // what the pair before the step has above seven bytes
.p2align 4
.Lvmb_fin_vec:
    vmovdqa64 zmm0, [rsi]
    vmovdqa64 zmm1, [rsi + 64]
    vpsrlq  zmm2, zmm0, 28
    vpsrlq  zmm3, zmm1, 28
    vpandq  zmm0, zmm0, zmm16
    vpandq  zmm1, zmm1, zmm16
    valignq zmm17, zmm2, zmm17, 7       // each column's upper part to the column above
    valignq zmm2, zmm3, zmm2, 7
    vpaddq  zmm0, zmm0, zmm17
    vpaddq  zmm1, zmm1, zmm2
    vmovdqa64 zmm17, zmm3
    vmovdqa64 zmm2, zmm18
    vpermi2q zmm2, zmm0, zmm1           // the even columns
    vpermt2q zmm0, zmm19, zmm1          // the odd columns
    vpsllq  zmm0, zmm0, 28
    vpaddq  zmm2, zmm2, zmm0
    vmovdqa64 [rbx], zmm2               // the pairs, for the last step's carry and the chain
    vpsrlq  zmm0, zmm2, 56              // what each pair has above its seven bytes
    vpandq  zmm2, zmm2, zmm20
    valignq zmm1, zmm0, zmm23, 7        // ... goes to the pair above
    vmovdqa64 zmm23, zmm0
    vpaddq  zmm2, zmm2, zmm1
    vporq   zmm22, zmm22, zmm2
    vpshufb zmm2, zmm2, zmm21           // two pairs' fourteen bytes to the bottom of each lane
    vmovdqu xmmword ptr [rdi], xmm2     // sixteen bytes a lane: the two on top are the next lane's
    vextracti32x4 xmmword ptr [rdi + 14], zmm2, 1
    vextracti32x4 xmmword ptr [rdi + 28], zmm2, 2
    vextracti32x4 xmmword ptr [rdi + 42], zmm2, 3
    add  rdi, 56
    add  rsi, 128
    add  rbx, 64
    dec  ecx
    jnz  .Lvmb_fin_vec

    // the last step: its pairs only
    vmovdqa64 zmm0, [rsi]
    vmovdqa64 zmm1, [rsi + 64]
    vpsrlq  zmm2, zmm0, 28
    vpsrlq  zmm3, zmm1, 28
    vpandq  zmm0, zmm0, zmm16
    vpandq  zmm1, zmm1, zmm16
    valignq zmm17, zmm2, zmm17, 7
    valignq zmm2, zmm3, zmm2, 7
    vpaddq  zmm0, zmm0, zmm17
    vpaddq  zmm1, zmm1, zmm2
    vmovdqa64 zmm2, zmm18
    vpermi2q zmm2, zmm0, zmm1
    vpermt2q zmm0, zmm19, zmm1
    vpsllq  zmm0, zmm0, 28
    vpaddq  zmm2, zmm2, zmm0
    vmovdqa64 [rbx], zmm2

    // pairs to bytes by the chain: seven a pair, what a pair has above them goes to the next.
    // It takes the pairs of the last step, after the carry of the pair below them, or, where a
    // sum above outgrew its seven bytes, all of them.
    mov  rcx, [rsp + 168]
    mov  rdx, [rsp + 160]
    lea  r8,  [rdx + 8*rcx - 8]         // the last place a whole word may be stored
    vpsrlq  zmm0, zmm22, 56
    vptestmq k1, zmm0, zmm0
    kortestw k1, k1
    jnz  .Lvmb_fin_all
    shl  r12, 6                         // rdi is 56 bytes a step on; the pairs are 64
    lea  rsi, [rsp + r12 + 13440]
    mov  rax, [rsi - 8]
    shr  rax, 56
    jmp  .Lvmb_fin_pair
.Lvmb_fin_all:
    mov  rdi, rdx
    lea  rsi, [rsp + 13440]
    xor  eax, eax
.p2align 4
.Lvmb_fin_pair:
    add  rax, [rsi]
    mov  [rdi], rax                     // the eighth byte is written again by the next pair
    shr  rax, 56
    add  rsi, 8
    add  rdi, 7
    cmp  rdi, r8
    jbe  .Lvmb_fin_pair
    add  rax, [rsi]                     // the last one to seven bytes
    lea  rcx, [r8 + 8]
    sub  rcx, rdi
    mov  edx, -1
    bzhi edx, edx, ecx
    kmovw k1, edx
    vmovq xmm0, rax
    vmovdqu8 xmmword ptr [rdi]{k1}, xmm0

.if SUPI_OS == 1
    cmp  qword ptr [rsp + 184], 256
    jae  1f
    vmovups xmm12, xmmword ptr [rsp + 96]
    vmovups xmm13, xmmword ptr [rsp + 112]
    vmovups xmm14, xmmword ptr [rsp + 128]
    vmovups xmm15, xmmword ptr [rsp + 144]
1:
.endif
    vzeroupper
    lea  rsp, [rbp - 40]
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

// Add src[0..rcx] (rsi) into dst[0..] (rdi) and ripple any carry.
.p2align 4
.Lblk_add_into_dst:
    xor  eax, eax
.Lblk_add_lp:
    mov  r8, [rsi]
    adcx r8, [rdi]
    mov  [rdi], r8
    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Lblk_add_lp
    jnc  .Lblk_add_ret
.Lblk_add_ripple:
    add  qword ptr [rdi], 1
    lea  rdi, [rdi + 8]
    jc   .Lblk_add_ripple
.Lblk_add_ret:
    ret

// Accumulate long[0..r8] (rsi) * short[0..rcx] (rdx) into dst[0..] (rdi) with carry ripple.
.p2align 4
.Lblk_acc_scalar:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rsi                       // long_ptr
    mov  r13, rdx                       // short_ptr
    mov  r14, rdi                       // dst_row_ptr
    mov  r15, rcx                       // n_short
.Lblk_sc_row:
    mov  rdx, [r13]                     // m = short[j]
    mov  rsi, r12
    mov  rdi, r14
    mov  rcx, r8                        // n_long
    xor  eax, eax                       // prev_carry = 0
.Lblk_sc_limb:
    xor  ebx, ebx
    mulx r10, r9, [rsi]
    adcx r9,  rax
    adox r9,  [rdi]
    mov  [rdi], r9
    adcx r10, rbx
    adox r10, rbx
    mov  rax, r10
    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Lblk_sc_limb
    add  [rdi], rax
    jnc  .Lblk_sc_next_row
.Lblk_sc_ripple:
    lea  rdi, [rdi + 8]
    add  qword ptr [rdi], 1
    jc   .Lblk_sc_ripple
.Lblk_sc_next_row:
    lea  r13, [r13 + 8]
    lea  r14, [r14 + 8]
    dec  r15
    jnz  .Lblk_sc_row
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret

.p2align 2
.Lvmb_table:
    .long .Lvmb_row_e20 - .Lvmb_table
    .long .Lvmb_row_e19 - .Lvmb_table
    .long .Lvmb_row_e18 - .Lvmb_table
    .long .Lvmb_row_e17 - .Lvmb_table
    .long .Lvmb_row_e16 - .Lvmb_table
    .long .Lvmb_row_e15 - .Lvmb_table
    .long .Lvmb_row_e14 - .Lvmb_table
    .long .Lvmb_row_e13 - .Lvmb_table
    .long .Lvmb_row_e12 - .Lvmb_table
    .long .Lvmb_row_e11 - .Lvmb_table
    .long .Lvmb_row_e10 - .Lvmb_table
    .long .Lvmb_row_e9 - .Lvmb_table
    .long .Lvmb_row_e8 - .Lvmb_table
    .long .Lvmb_row_e7 - .Lvmb_table
    .long .Lvmb_row_e6 - .Lvmb_table
    .long .Lvmb_row_e5 - .Lvmb_table
    .long .Lvmb_row_e4 - .Lvmb_table
    .long .Lvmb_row_e3 - .Lvmb_table
    .long .Lvmb_row_e2 - .Lvmb_table
    .long .Lvmb_row_e1 - .Lvmb_table
    .long .Lvmb_rot_e20 - .Lvmb_table
    .long .Lvmb_rot_e19 - .Lvmb_table
    .long .Lvmb_rot_e18 - .Lvmb_table
    .long .Lvmb_rot_e17 - .Lvmb_table
    .long .Lvmb_rot_e16 - .Lvmb_table
    .long .Lvmb_rot_e15 - .Lvmb_table
    .long .Lvmb_rot_e14 - .Lvmb_table
    .long .Lvmb_rot_e13 - .Lvmb_table
    .long .Lvmb_rot_e12 - .Lvmb_table
    .long .Lvmb_rot_e11 - .Lvmb_table
    .long .Lvmb_rot_e10 - .Lvmb_table
    .long .Lvmb_rot_e9 - .Lvmb_table
    .long .Lvmb_rot_e8 - .Lvmb_table
    .long .Lvmb_rot_e7 - .Lvmb_table
    .long .Lvmb_rot_e6 - .Lvmb_table
    .long .Lvmb_rot_e5 - .Lvmb_table
    .long .Lvmb_rot_e4 - .Lvmb_table
    .long .Lvmb_rot_e3 - .Lvmb_table
    .long .Lvmb_rot_e2 - .Lvmb_table
    .long .Lvmb_rot_e1 - .Lvmb_table
    .long .Lvmb_flush_e20 - .Lvmb_table
    .long .Lvmb_flush_e19 - .Lvmb_table
    .long .Lvmb_flush_e18 - .Lvmb_table
    .long .Lvmb_flush_e17 - .Lvmb_table
    .long .Lvmb_flush_e16 - .Lvmb_table
    .long .Lvmb_flush_e15 - .Lvmb_table
    .long .Lvmb_flush_e14 - .Lvmb_table
    .long .Lvmb_flush_e13 - .Lvmb_table
    .long .Lvmb_flush_e12 - .Lvmb_table
    .long .Lvmb_flush_e11 - .Lvmb_table
    .long .Lvmb_flush_e10 - .Lvmb_table
    .long .Lvmb_flush_e9 - .Lvmb_table
    .long .Lvmb_flush_e8 - .Lvmb_table
    .long .Lvmb_flush_e7 - .Lvmb_table
    .long .Lvmb_flush_e6 - .Lvmb_table
    .long .Lvmb_flush_e5 - .Lvmb_table
    .long .Lvmb_flush_e4 - .Lvmb_table
    .long .Lvmb_flush_e3 - .Lvmb_table
    .long .Lvmb_flush_e2 - .Lvmb_table
    .long .Lvmb_flush_e1 - .Lvmb_table
    .long .Lvmb_zero_e20 - .Lvmb_table
    .long .Lvmb_zero_e19 - .Lvmb_table
    .long .Lvmb_zero_e18 - .Lvmb_table
    .long .Lvmb_zero_e17 - .Lvmb_table
    .long .Lvmb_zero_e16 - .Lvmb_table
    .long .Lvmb_zero_e15 - .Lvmb_table
    .long .Lvmb_zero_e14 - .Lvmb_table
    .long .Lvmb_zero_e13 - .Lvmb_table
    .long .Lvmb_zero_e12 - .Lvmb_table
    .long .Lvmb_zero_e11 - .Lvmb_table
    .long .Lvmb_zero_e10 - .Lvmb_table
    .long .Lvmb_zero_e9 - .Lvmb_table
    .long .Lvmb_zero_e8 - .Lvmb_table
    .long .Lvmb_zero_e7 - .Lvmb_table
    .long .Lvmb_zero_e6 - .Lvmb_table
    .long .Lvmb_zero_e5 - .Lvmb_table
    .long .Lvmb_zero_e4 - .Lvmb_table
    .long .Lvmb_zero_e3 - .Lvmb_table
    .long .Lvmb_zero_e2 - .Lvmb_table
    .long .Lvmb_zero_e1 - .Lvmb_table

// [5] sqr_base(dst: rdi, a: rsi, n: rdx, rows_max: rcx)
LOCAL_FN supi_k_sqr_base_scalar
    LIMB_ENTER_FAST
    mov  rcx, -1                        // force GPR-only scalar rows/triangle (no ZMM)
    jmp  .Lsqr_base_body

LOCAL_FN supi_k_sqr_base
    LIMB_ENTER_FAST
.Lsqr_base_body:
    test rdx, rdx
    jz   .Lmb_small_ret
    cmp  rdx, 8
    ja   .Lsqr_gt8
    mov  rax, rcx
    mov  r8,  rdx
    mov  rcx, rdx
    mov  rdx, rsi
    jmp  .Lmulbase_ordered
.Lsqr_gt8:
    cmp  rdx, rcx
    jbe  .Lsqr_scalar_tri
    cmp  rdx, 64
    ja   .Lsqr_tiled_vmb
    mov  rax, rcx
    mov  r8,  rdx
    mov  rcx, rdx
    mov  rdx, rsi
    jmp  .Lvmb

.Lsqr_tiled_vmb:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 1664
    and  rsp, -64
    mov  qword ptr [rsp], 0
    mov  [rsp + 1536], rdi              // dst
    mov  [rsp + 1544], rsi              // a
    mov  [rsp + 1552], rdx              // n
    mov  [rsp + 1560], rcx              // rows_max

    lea  rcx, [rdx + rdx]
    mov  r9,  rdi
    xor  eax, eax
.Lsqr_tiled_zero:
    mov  [r9], rax
    lea  r9, [r9 + 8]
    dec  rcx
    jnz  .Lsqr_tiled_zero

    // 1. Symmetric upper-triangle off-diagonal blocks (64 x <=128 via .Lvmb_core):
    xor  eax, eax
    mov  [rsp + 1568], rax              // ik = 0
.Lsqr_tiled_ik_chk:
    mov  rax, [rsp + 1568]              // ik
    lea  rbx, [rax + 64]                // ik + 64
    cmp  rbx, [rsp + 1552]
    jae  .Lsqr_tiled_double
    mov  [rsp + 1584], rbx              // ja = ik + 64

.Lsqr_tiled_ja_loop:
    mov  rbx, [rsp + 1584]              // ja
    mov  r8,  [rsp + 1552]              // n
    sub  r8,  rbx                       // n - ja
    mov  edx, 128
    cmp  r8,  128
    cmova r8, rdx                       // lj = min(128, n - ja)
    mov  [rsp + 1592], r8

    mov  rsi, [rsp + 1544]
    mov  rax, [rsp + 1568]              // ik
    lea  rdx, [rsi + 8*rax]             // &a[ik] (64 limbs)
    lea  rsi, [rsi + 8*rbx]             // &a[ja] (lj limbs)
    mov  ecx, 64

    cmp  r8,  rcx
    jae  .Lsqr_tiled_ord
    xchg r8,  rcx
    xchg rsi, rdx
.Lsqr_tiled_ord:
    cmp  rcx, [rsp + 1560]
    jbe  .Lsqr_tiled_off_sc

    mov  rdi, rsp
    call .Lvmb_core
    mov  rax, [rsp + 1568]
    add  rax, [rsp + 1584]              // ik + ja
    mov  rdi, [rsp + 1536]
    lea  rdi, [rdi + 8*rax]
    mov  rsi, rsp
    mov  rcx, [rsp + 1592]
    add  rcx, 64
    call .Lblk_add_into_dst
    jmp  .Lsqr_tiled_ja_next

.Lsqr_tiled_off_sc:
    mov  rax, [rsp + 1568]
    add  rax, [rsp + 1584]
    mov  rdi, [rsp + 1536]
    lea  rdi, [rdi + 8*rax]
    call .Lblk_acc_scalar

.Lsqr_tiled_ja_next:
    mov  rbx, [rsp + 1584]
    add  rbx, 128
    cmp  rbx, [rsp + 1552]
    jae  .Lsqr_tiled_ik_next
    mov  [rsp + 1584], rbx
    jmp  .Lsqr_tiled_ja_loop

.Lsqr_tiled_ik_next:
    mov  rax, [rsp + 1568]
    add  rax, 64
    mov  [rsp + 1568], rax
    jmp  .Lsqr_tiled_ik_chk

    // 2. Shift dst[0 .. 2*n] left by 1 bit:
.Lsqr_tiled_double:
    mov  rdi, [rsp + 1536]
    mov  rcx, [rsp + 1552]
    add  rcx, rcx
    xor  eax, eax
.Lsqr_tiled_shl1:
    mov  r8, [rdi]
    adcx r8, r8
    mov  [rdi], r8
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Lsqr_tiled_shl1

    // 3. Add diagonal block squares A_k^2 into dst[2*ik ..]:
    xor  eax, eax
    mov  [rsp + 1568], rax              // ik = 0
.Lsqr_tiled_diag_loop:
    mov  rax, [rsp + 1568]              // ik
    mov  r8,  [rsp + 1552]              // n
    sub  r8,  rax                       // n - ik
    mov  edx, 64
    cmp  r8,  64
    cmova r8, rdx                       // lk = min(64, n - ik)
    mov  [rsp + 1576], r8

    mov  rsi, [rsp + 1544]
    lea  rsi, [rsi + 8*rax]             // &a[ik]
    mov  rdx, rsi
    mov  rcx, r8

    cmp  rcx, [rsp + 1560]
    jbe  .Lsqr_tiled_diag_sc
    cmp  r8,  9
    jb   .Lsqr_tiled_diag_sc

    mov  rdi, rsp
    call .Lvmb_core
    mov  rax, [rsp + 1568]
    add  rax, rax                       // 2 * ik
    mov  rdi, [rsp + 1536]
    lea  rdi, [rdi + 8*rax]
    mov  rsi, rsp
    mov  rcx, [rsp + 1576]
    add  rcx, rcx                       // 2 * lk
    call .Lblk_add_into_dst
    jmp  .Lsqr_tiled_diag_next

.Lsqr_tiled_diag_sc:
    mov  rax, [rsp + 1568]
    add  rax, rax
    mov  rdi, [rsp + 1536]
    lea  rdi, [rdi + 8*rax]
    call .Lblk_acc_scalar

.Lsqr_tiled_diag_next:
    mov  rax, [rsp + 1568]
    add  rax, 64
    cmp  rax, [rsp + 1552]
    jae  .Lsqr_tiled_done
    mov  [rsp + 1568], rax
    jmp  .Lsqr_tiled_diag_loop

.Lsqr_tiled_done:
    lea  rsp, [rbp - 40]
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    jmp  .Lmb_small_ret

.Lsqr_scalar_tri:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 64
    mov  [rsp + 0],  rdi                // base dst
    mov  [rsp + 8],  rsi                // base a
    mov  [rsp + 16], rdx                // n

    // Zero dst[0 .. 2*n] with GPR stores (no vector instructions in Family 1)
    lea  rcx, [rdx + rdx]
    mov  r8,  rdi
    xor  eax, eax
.Lsqr_zero:
    mov  [r8], rax
    lea  r8, [r8 + 8]
    dec  rcx
    jnz  .Lsqr_zero

    // Off-diagonal triangle: for i = 0 .. n - 2:
    //   addmul_1(&dst[2*i + 1], &a[i + 1], n - 1 - i, a[i]) -> dst[i + n]
    xor  rcx, rcx                       // i = 0
.Lsqr_tri_check:
    mov  r9,  [rsp + 16]                // n
    dec  r9                             // n - 1
    cmp  rcx, r9
    jae  .Lsqr_double
    mov  [rsp + 24], rcx                // save i

    mov  r8,  r9
    sub  r8,  rcx                       // len = (n - 1) - i
    mov  rbx, [rsp + 8]                 // base a
    mov  rdx, [rbx + 8*rcx]             // m = a[i]
    lea  rsi, [rbx + 8*rcx + 8]         // &a[i + 1]
    mov  rdi, [rsp + 0]                 // base dst
    lea  rax, [rcx + rcx + 1]
    lea  rdi, [rdi + 8*rax]             // &dst[2*i + 1]
    xor  eax, eax
    cmp  r8,  4
    jb   .Lsqr_tri_tail

.p2align 4
.Lsqr_tri_loop4:
    xor  ebx, ebx
    mulx r10, r9,  [rsi + 0]
    adcx r9,  rax
    adox r9,  [rdi + 0]
    mov  [rdi + 0], r9

    mulx r12, r11, [rsi + 8]
    adcx r11, r10
    adox r11, [rdi + 8]
    mov  [rdi + 8], r11

    mulx r14, r13, [rsi + 16]
    adcx r13, r12
    adox r13, [rdi + 16]
    mov  [rdi + 16], r13

    mulx rax, r15, [rsi + 24]
    adcx r15, r14
    adox r15, [rdi + 24]
    mov  [rdi + 24], r15

    adcx rax, rbx
    adox rax, rbx

    lea  rsi, [rsi + 32]
    lea  rdi, [rdi + 32]
    sub  r8,  4
    cmp  r8,  4
    jae  .Lsqr_tri_loop4

.Lsqr_tri_tail:
    test r8,  r8
    jz   .Lsqr_tri_store_c
.Lsqr_tri_loop1:
    xor  ebx, ebx
    mulx r10, r9, [rsi]
    adcx r9,  rax
    adox r9,  [rdi]
    mov  [rdi], r9
    adcx r10, rbx
    adox r10, rbx
    mov  rax, r10
    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 8]
    dec  r8
    jnz  .Lsqr_tri_loop1

.Lsqr_tri_store_c:
    mov  [rdi], rax                     // dst[i + n] = carry
    mov  rcx, [rsp + 24]
    inc  rcx
    jmp  .Lsqr_tri_check

.Lsqr_double:
    // Shift dst[0 .. 2*n] left by 1 bit using unbroken ADCX chain (DEC preserves CF)
    mov  rdi, [rsp + 0]
    mov  rcx, [rsp + 16]
    add  rcx, rcx                       // 2 * n
    xor  eax, eax                       // CF = 0
.Lsqr_shl1:
    mov  r8, [rdi]
    adcx r8, r8
    mov  [rdi], r8
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Lsqr_shl1

    // Add diagonal squares a[i]^2 into dst[2*i .. 2*i + 2] on unbroken ADCX chain
    mov  rdi, [rsp + 0]
    mov  rsi, [rsp + 8]
    mov  rcx, [rsp + 16]                // n
    xor  eax, eax                       // CF = 0
.Lsqr_diag:
    mov  rdx, [rsi]
    mulx r9,  r8, rdx
    adcx r8,  [rdi + 0]
    adcx r9,  [rdi + 8]
    mov  [rdi + 0], r8
    mov  [rdi + 8], r9
    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 16]
    dec  rcx
    jnz  .Lsqr_diag

    lea  rsp, [rbp - 40]
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    jmp  .Lmb_small_ret


// ============================================================================
// 4. Family 2, FFT Kernels (6): 4 complex f64 per ZMM, FMA throughout
// ============================================================================

// [6] fft_split(out_complex: rdi, limbs: rsi, weights: rdx, cfg: rcx)
// FftSplitCfg: in_limbs@0, n_complex@8, coeff_bits@16
LOCAL_FN supi_k_fft_split
    VEC_ENTER_FAST
    sub  rsp, 64
    and  rsp, -64
    mov  r8,  [rcx + 0]                 // in_limbs
    mov  r9,  [rcx + 8]                 // n_complex
    mov  r10, [rcx + 16]                // coeff_bits (b)

    test r9,  r9
    jz   .Lfftsplit_done

    // Save parameters for weight pass
    mov  r12, rdi                       // out_complex
    mov  r13, rdx                       // weights
    mov  r14, r9                        // n_complex

    // Single-pass fused balanced-split + weight fast path when all imaginary digits are 0:
    //   2 <= b <= 56, (n_complex & 7) == 0, n_complex >= 16, total_in_bits >= 512,
    //   and total_in_bits <= (n_complex - 1) * b (guarantees k_end <= n_complex)!
    mov  r15, r8
    shl  r15, 6                         // total_in_bits = in_limbs * 64
    lea  rax, [r10 - 2]
    cmp  rax, 54
    ja   .Lfftsplit_gen_entry
    test r14, 7
    jnz  .Lfftsplit_gen_entry
    cmp  r14, 16
    jb   .Lfftsplit_gen_entry
    lea  rax, [r14 - 1]
    imul rax, r10
    mov  rcx, r8
.Lfftsplit_trim_top:
    test rcx, rcx
    jz   .Lfftsplit_exact_zero
    mov  rdx, [rsi + 8*rcx - 8]
    test rdx, rdx
    jnz  .Lfftsplit_got_top
    dec  rcx
    jmp  .Lfftsplit_trim_top
.Lfftsplit_exact_zero:
    xor  edx, edx
    jmp  .Lfftsplit_cmp_exact
.Lfftsplit_got_top:
    lzcnt rdx, rdx
    shl  rcx, 6
    sub  rcx, rdx
    mov  rdx, rcx
.Lfftsplit_cmp_exact:
    cmp  rdx, rax
    ja   .Lfftsplit_f2p_entry

    mov  eax, 1
    shlx r11, rax, r10                  // base = 1 << b
    lea  rcx, [r10 - 1]
    shlx rbx, rax, rcx                  // half = 1 << (b - 1)
    lea  rax, [r14 - 8]
    mov  [rsp + 24], rax                // max_vec_k = n_complex - 8

    vpxorq       zmm31, zmm31, zmm31    // +0.0
    vmovdqa64    zmm20, [rip + .Lconst_idx_even]
    vpsrlq       zmm20, zmm20, 1
    vpbroadcastq zmm21, r10
    vpmullq      zmm20, zmm20, zmm21    // [0, b, 2b, 3b, 4b, 5b, 6b, 7b]
    mov          eax, 63
    vpbroadcastq zmm22, rax             // 63
    lea          rax, [r11 - 1]
    vpbroadcastq zmm23, rax             // bmask = (1 << b) - 1
    vpbroadcastq zmm24, rbx             // half  = 1 << (b - 1)
    lea          rax, [rbx - 1]
    vpbroadcastq zmm25, rax             // half - 1
    vpbroadcastq zmm26, r11             // base  = 1 << b
    mov          eax, 1
    vpbroadcastq zmm27, rax             // 1
    vmovdqa64    zmm28, [rip + .Lconst_idx_00112233]
    mov          eax, 4
    vpbroadcastq zmm29, rax
    vpaddq       zmm29, zmm28, zmm29    // [4, 4, 5, 5, 6, 6, 7, 7]
    vpsrlq       zmm21, zmm20, 6        // word_idx0 = [0, b, ..., 7b] >> 6
    vpaddq       zmm30, zmm21, zmm27    // word_idx1 = word_idx0 + 1
    vpandq       zmm19, zmm20, zmm22    // sh_r      = [0, b, ..., 7b] & 63
    vpxorq       zmm18, zmm19, zmm22    // sh_l      = 63 ^ sh_r

    xor  edx, edx                       // borrow_carry = 0
    xor  r9d, r9d                       // bit_pos = 0
    xor  ecx, ecx                       // k = 0
    test r8,  r8
    jz   .Lfftsplit_f1p_zero_rem
    cmp  qword ptr [rsi], 0
    jne  .Lfftsplit_f1p_after_zskip
    xor  eax, eax
.Lfftsplit_f1p_zscan:
    inc  rax
    cmp  rax, r8
    jae  .Lfftsplit_f1p_zero_rem
    cmp  qword ptr [rsi + 8*rax], 0
    je   .Lfftsplit_f1p_zscan
    shl  rax, 6                         // z_bits = z_words * 64
    xor  edx, edx
    div  r10                            // q = z_bits / b
    and  rax, -8                        // k_zero = q & !7
    jz   .Lfftsplit_f1p_zskip_done
    cmp  rax, r14
    cmova rax, r14
    mov  rcx, rax
    mov  rdi, r12
.Lfftsplit_f1p_zlead:
    vmovupd [rdi + 0],  zmm31
    vmovupd [rdi + 64], zmm31
    add  rdi, 128
    sub  rax, 8
    jnz  .Lfftsplit_f1p_zlead
    mov  r9, rcx
    imul r9, r10                        // bit_pos = k_zero * b ((r9 & 7) == 0)
.Lfftsplit_f1p_zskip_done:
    xor  edx, edx                       // borrow_carry = 0
.Lfftsplit_f1p_after_zskip:
    cmp  r15, 512
    jb   .Lfftsplit_f1p_tail_vec8
    lea  rdi, [r15 - 512]
    mov  [rsp + 16], rdi                // max_vec_bp = total_in_bits - 512

.p2align 4
.Lfftsplit_f1p_vec8:
    cmp          r9,  [rsp + 16]
    ja           .Lfftsplit_f1p_tail_vec8
    cmp          rcx, [rsp + 24]
    ja           .Lfftsplit_f1p_tail_vec8

    mov          rdi, r9
    shr          rdi, 3
    vmovdqu64    zmm3, [rsi + rdi]
    vpermq       zmm0, zmm21, zmm3
    vpermq       zmm1, zmm30, zmm3
    vpsrlvq      zmm0, zmm0,  zmm19
    vpsllq       zmm1, zmm1,  1
    vpsllvq      zmm1, zmm1,  zmm18
    vporq        zmm0, zmm0,  zmm1
    vpandq       zmm0, zmm0,  zmm23

    FFT_SPLIT_BALANCE_8

    vpermq       zmm1, zmm28, zmm0
    vpermq       zmm2, zmm29, zmm0
    mov          rdi, rcx
    shl          rdi, 4
    vmulpd       zmm1, zmm1, [r13 + rdi + 0]
    vmulpd       zmm2, zmm2, [r13 + rdi + 64]
    vaddpd       zmm1, zmm1, zmm31
    vaddpd       zmm2, zmm2, zmm31
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_f1p_vec8

.p2align 4
.Lfftsplit_f1p_tail_vec8:
    // Qword-masked 8-digit AVX-512 tail for the final <= 512 bits (zero branch mispredicts,
    // zero out-of-bounds loads; n_complex is a multiple of 8 so rcx steps cleanly to r14).
    cmp          rcx, r14
    jae          .Lfftsplit_done
    cmp          r9,  r15
    jb           .Lfftsplit_f1p_tv_inb
    test         edx, edx
    jz           .Lfftsplit_f1p_zero_rem
    vpxorq       zmm3, zmm3, zmm3
    xor          eax, eax
    jmp          .Lfftsplit_f1p_tv_bal
.Lfftsplit_f1p_tv_inb:
    mov          rdi, r9
    shr          rdi, 6
    mov          rax, r8
    sub          rax, rdi
    mov          edi, 0xFF
    bzhi         eax, edi, eax
    kmovw        k1, eax
    mov          rdi, r9
    shr          rdi, 6
    vmovdqu64    zmm3 {k1}{z}, [rsi + 8*rdi]
    mov          eax, r9d
    and          eax, 63
.Lfftsplit_f1p_tv_bal:
    FFT_SPLIT_EXTRACT_8

    FFT_SPLIT_BALANCE_8

    vpermq       zmm1, zmm28, zmm0
    vpermq       zmm2, zmm29, zmm0
    mov          rdi, rcx
    shl          rdi, 4
    vmulpd       zmm1, zmm1, [r13 + rdi + 0]
    vmulpd       zmm2, zmm2, [r13 + rdi + 64]
    vaddpd       zmm1, zmm1, zmm31
    vaddpd       zmm2, zmm2, zmm31
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_f1p_tail_vec8

.Lfftsplit_f1p_zero_rem:
    mov  rax, rcx
    shl  rax, 4
    add  rax, r12
    mov  rdx, r14
    sub  rdx, rcx
    jz   .Lfftsplit_done
    cmp  rdx, 4
    jb   .Lfftsplit_f1p_z1
.p2align 4
.Lfftsplit_f1p_z4:
    vmovupd [rax], zmm31
    lea  rax, [rax + 64]
    sub  rdx, 4
    cmp  rdx, 4
    jae  .Lfftsplit_f1p_z4
.Lfftsplit_f1p_z1:
    test rdx, rdx
    jz   .Lfftsplit_done
.Lfftsplit_f1p_z1_loop:
    vmovupd [rax], xmm31
    lea  rax, [rax + 16]
    dec  rdx
    jnz  .Lfftsplit_f1p_z1_loop
    jmp  .Lfftsplit_done

    // Two-half AVX-512 split + fused weight pass when 2 <= b <= 56, (n_complex & 7) == 0,
    // n_complex >= 16, and exact_in_bits > (n_complex - 1) * b:
    //   Computes j_im_zero = min(n_complex, (((max(0, exact_in_bits - n_complex*b)) / b) + 9) & !7).
    //   Pass 1 (pure 8-lane AVX-512): stores unweighted [xr_j, xr_j] only for j < j_im_zero,
    //           and fuses final [xr_j*wr, xr_j*wi] directly in Pass 1 for all j >= j_im_zero!
    //   Pass 2 (pure 8-lane AVX-512): extracts xi_j and fuses [xr_j*wr - xi_j*wi, xr_j*wi + xi_j*wr]
    //           strictly for j < j_im_zero (zero scalar tails, zero second pass over j >= j_im_zero!).
.p2align 4
.Lfftsplit_f2p_entry:
    mov  rax, r14
    imul rax, r10                       // n_complex * b
    cmp  rdx, rax
    ja   .Lfftsplit_f2p_calc_j
    mov  eax, 8                         // im_bits == 0 -> only j == 0 can take carry, so j_im_zero = 8
    jmp  .Lfftsplit_f2p_got_j
.Lfftsplit_f2p_calc_j:
    mov  rax, rdx
    mov  rcx, r14
    imul rcx, r10
    sub  rax, rcx                       // im_bits = exact_in_bits - n_complex * b
    xor  edx, edx
    div  r10                            // q = im_bits / b
    lea  rax, [rax + 9]                 // q + 2 rounded up to multiple of 8
    and  rax, -8
    cmp  rax, r14
    cmova rax, r14                      // j_im_zero = min(n_complex, (q + 9) & !7)
.Lfftsplit_f2p_got_j:
    mov  [rsp + 32], rax                // j_im_zero

    mov  eax, 1
    shlx r11, rax, r10                  // base = 1 << b
    lea  rcx, [r10 - 1]
    shlx rbx, rax, rcx                  // half = 1 << (b - 1)
    lea  rax, [r14 - 8]
    mov  [rsp + 24], rax                // last_vec_k = n_complex - 8

    vpxorq       zmm31, zmm31, zmm31    // +0.0
    vmovdqa64    zmm20, [rip + .Lconst_idx_even]
    vpsrlq       zmm20, zmm20, 1
    vpbroadcastq zmm21, r10
    vpmullq      zmm20, zmm20, zmm21    // [0, b, 2b, 3b, 4b, 5b, 6b, 7b]
    mov          eax, 63
    vpbroadcastq zmm22, rax             // 63
    lea          rax, [r11 - 1]
    vpbroadcastq zmm23, rax             // bmask = (1 << b) - 1
    vpbroadcastq zmm24, rbx             // half  = 1 << (b - 1)
    lea          rax, [rbx - 1]
    vpbroadcastq zmm25, rax             // half - 1
    vpbroadcastq zmm26, r11             // base  = 1 << b
    mov          eax, 1
    vpbroadcastq zmm27, rax             // 1
    vmovdqa64    zmm28, [rip + .Lconst_idx_00112233]
    mov          eax, 4
    vpbroadcastq zmm29, rax
    vpaddq       zmm29, zmm28, zmm29    // [4, 4, 5, 5, 6, 6, 7, 7]
    vpsrlq       zmm21, zmm20, 6        // word_idx0 = [0, b, ..., 7b] >> 6
    vpaddq       zmm30, zmm21, zmm27    // word_idx1 = word_idx0 + 1
    vpandq       zmm19, zmm20, zmm22    // sh_r      = [0, b, ..., 7b] & 63
    vpxorq       zmm18, zmm19, zmm22    // sh_l      = 63 ^ sh_r

    xor  edx, edx                       // borrow_carry = 0
    xor  r9d, r9d                       // bit_pos = 0
    xor  ecx, ecx                       // k = 0
    cmp  qword ptr [rsi], 0
    jne  .Lfftsplit_f2p_re_after_zskip
    xor  eax, eax
.Lfftsplit_f2p_re_zscan:
    inc  rax
    cmp  rax, r8
    jae  .Lfftsplit_f2p_re_after_zskip
    cmp  qword ptr [rsi + 8*rax], 0
    je   .Lfftsplit_f2p_re_zscan
    shl  rax, 6
    xor  edx, edx
    div  r10
    and  rax, -8
    jz   .Lfftsplit_f2p_re_zskip_done
    cmp  rax, r14
    cmova rax, r14
    mov  rcx, rax
    mov  rdi, r12
.Lfftsplit_f2p_re_zlead:
    vmovupd [rdi + 0],  zmm31
    vmovupd [rdi + 64], zmm31
    add  rdi, 128
    sub  rax, 8
    jnz  .Lfftsplit_f2p_re_zlead
    mov  r9, rcx
    imul r9, r10
.Lfftsplit_f2p_re_zskip_done:
    xor  edx, edx
.Lfftsplit_f2p_re_after_zskip:
    cmp  r15, 512
    jb   .Lfftsplit_f2p_re_tail_vec8
    lea  rdi, [r15 - 512]
    mov  [rsp + 16], rdi                // max_vec_bp = total_in_bits - 512

.p2align 4
.Lfftsplit_f2p_re_vec8:
    cmp          rcx, r14
    jae          .Lfftsplit_f2p_im_start
    cmp          r9,  [rsp + 16]
    ja           .Lfftsplit_f2p_re_tail_vec8

    mov          rdi, r9
    shr          rdi, 3
    vmovdqu64    zmm3, [rsi + rdi]
    vpermq       zmm0, zmm21, zmm3
    vpermq       zmm1, zmm30, zmm3
    vpsrlvq      zmm0, zmm0,  zmm19
    vpsllq       zmm1, zmm1,  1
    vpsllvq      zmm1, zmm1,  zmm18
    vporq        zmm0, zmm0,  zmm1
    vpandq       zmm0, zmm0,  zmm23

    FFT_SPLIT_BALANCE_8

    vpermq       zmm1, zmm28, zmm0
    vpermq       zmm2, zmm29, zmm0
    mov          rdi, rcx
    shl          rdi, 4
    cmp          rcx, [rsp + 32]
    jb           .Lfftsplit_f2p_re_st
    vmulpd       zmm1, zmm1, [r13 + rdi + 0]
    vmulpd       zmm2, zmm2, [r13 + rdi + 64]
    vaddpd       zmm1, zmm1, zmm31
    vaddpd       zmm2, zmm2, zmm31
.Lfftsplit_f2p_re_st:
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_f2p_re_vec8

.p2align 4
.Lfftsplit_f2p_re_tail_vec8:
    cmp          rcx, r14
    jae          .Lfftsplit_f2p_im_start
    cmp          r9,  r15
    jb           .Lfftsplit_f2p_re_tv_inb
    vpxorq       zmm3, zmm3, zmm3
    xor          eax, eax
    jmp          .Lfftsplit_f2p_re_tv_bal
.Lfftsplit_f2p_re_tv_inb:
    mov          rdi, r9
    shr          rdi, 6
    mov          rax, r8
    sub          rax, rdi
    mov          edi, 8
    cmp          rax, rdi
    cmova        rax, rdi
    mov          edi, 0xFF
    bzhi         eax, edi, eax
    kmovw        k1, eax
    mov          rdi, r9
    shr          rdi, 6
    vmovdqu64    zmm3 {k1}{z}, [rsi + 8*rdi]
    mov          eax, r9d
    and          eax, 63
.Lfftsplit_f2p_re_tv_bal:
    FFT_SPLIT_EXTRACT_8

    FFT_SPLIT_BALANCE_8

    vpermq       zmm1, zmm28, zmm0
    vpermq       zmm2, zmm29, zmm0
    mov          rdi, rcx
    shl          rdi, 4
    cmp          rcx, [rsp + 32]
    jb           .Lfftsplit_f2p_re_tv_st
    vmulpd       zmm1, zmm1, [r13 + rdi + 0]
    vmulpd       zmm2, zmm2, [r13 + rdi + 64]
    vaddpd       zmm1, zmm1, zmm31
    vaddpd       zmm2, zmm2, zmm31
.Lfftsplit_f2p_re_tv_st:
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_f2p_re_tail_vec8

.Lfftsplit_f2p_im_start:
    vpandq       zmm19, zmm20, zmm22    // restore sh_r (clobbered by re_tail_vec8)
    vpxorq       zmm18, zmm19, zmm22    // restore sh_l
    xor  ecx, ecx                       // j = 0
    cmp  r15, 512
    jb   .Lfftsplit_f2p_im_tail_vec8

.p2align 4
.Lfftsplit_f2p_im_vec8:
    cmp          rcx, [rsp + 32]
    jae          .Lfftsplit_done
    cmp          r9,  [rsp + 16]
    ja           .Lfftsplit_f2p_im_tail_vec8
    cmp          rcx, [rsp + 24]
    jae          .Lfftsplit_f2p_im_tail_vec8

    mov          rdi, r9
    shr          rdi, 3
    vmovdqu64    zmm3, [rsi + rdi]
    vpermq       zmm0, zmm21, zmm3
    vpermq       zmm1, zmm30, zmm3
    vpsrlvq      zmm0, zmm0,  zmm19
    vpsllq       zmm1, zmm1,  1
    vpsllvq      zmm1, zmm1,  zmm18
    vporq        zmm0, zmm0,  zmm1
    vpandq       zmm0, zmm0,  zmm23

    FFT_SPLIT_BALANCE_8

    vpermq       zmm1,  zmm28, zmm0
    vpermq       zmm2,  zmm29, zmm0
    mov          rdi,   rcx
    shl          rdi,   4
    vmovupd      zmm3,  [r12 + rdi + 0]
    vmovupd      zmm4,  [r12 + rdi + 64]
    vmovupd      zmm5,  [r13 + rdi + 0]
    vmovupd      zmm16, [r13 + rdi + 64]
    vshufpd      zmm0,  zmm5,  zmm5,  0x55
    vshufpd      zmm17, zmm16, zmm16, 0x55
    vmulpd       zmm1,  zmm1,  zmm0
    vmulpd       zmm2,  zmm2,  zmm17
    vfmaddsub231pd zmm1, zmm3, zmm5
    vfmaddsub231pd zmm2, zmm4, zmm16
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_f2p_im_vec8

.p2align 4
.Lfftsplit_f2p_im_tail_vec8:
    cmp          rcx, [rsp + 32]
    jae          .Lfftsplit_done
    cmp          r9,  r15
    jb           .Lfftsplit_f2p_im_tv_inb
    test         edx, edx
    jz           .Lfftsplit_f2p_im_zero_rem
    vpxorq       zmm3, zmm3, zmm3
    xor          eax, eax
    jmp          .Lfftsplit_f2p_im_tv_bal
.Lfftsplit_f2p_im_tv_inb:
    mov          rdi, r9
    shr          rdi, 6
    mov          rax, r8
    sub          rax, rdi
    mov          edi, 8
    cmp          rax, rdi
    cmova        rax, rdi
    mov          edi, 0xFF
    bzhi         eax, edi, eax
    kmovw        k1, eax
    mov          rdi, r9
    shr          rdi, 6
    vmovdqu64    zmm3 {k1}{z}, [rsi + 8*rdi]
    mov          eax, r9d
    and          eax, 63
.Lfftsplit_f2p_im_tv_bal:
    FFT_SPLIT_EXTRACT_8

    vpcmpuq      k1, zmm0, zmm24, 5
    vpcmpeqq     k2, zmm0, zmm25
    kmovw        eax, k1
    kmovw        edi, k2
    lea          eax, [rdx + 2*rax]
    add          eax, edi
    mov          edx, eax
    shr          edx, 8
    xor          eax, edi
    movzx        eax, al
    kmovw        k3, eax
    vpaddq       zmm0 {k3}, zmm0, zmm27
    vpcmpuq      k4, zmm0, zmm24, 5
    cmp          rcx, [rsp + 24]
    jb           1f
    kmovw        eax, k4
    and          eax, 0x7F
    kmovw        k4, eax
1:
    vpsubq       zmm0 {k4}, zmm0, zmm26
    vcvtqq2pd    zmm0, zmm0

    vpermq       zmm1,  zmm28, zmm0
    vpermq       zmm2,  zmm29, zmm0
    mov          rdi,   rcx
    shl          rdi,   4
    vmovupd      zmm3,  [r12 + rdi + 0]
    vmovupd      zmm4,  [r12 + rdi + 64]
    vmovupd      zmm5,  [r13 + rdi + 0]
    vmovupd      zmm16, [r13 + rdi + 64]
    vshufpd      zmm17, zmm5,  zmm5,  0x55
    vshufpd      zmm18, zmm16, zmm16, 0x55
    vmulpd       zmm1,  zmm1,  zmm17
    vmulpd       zmm2,  zmm2,  zmm18
    vfmaddsub231pd zmm1, zmm3, zmm5
    vfmaddsub231pd zmm2, zmm4, zmm16
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_f2p_im_tail_vec8

.Lfftsplit_f2p_im_zero_rem:
    mov  rdi, rcx
    shl  rdi, 4
    mov  rdx, [rsp + 32]
    sub  rdx, rcx
    jbe  .Lfftsplit_done
    cmp  rdx, 4
    jb   .Lfftsplit_f2p_im_z1
.p2align 4
.Lfftsplit_f2p_im_z4:
    vmovupd zmm1, [r12 + rdi]
    vmulpd  zmm1, zmm1, [r13 + rdi]
    vaddpd  zmm1, zmm1, zmm31
    vmovupd [r12 + rdi], zmm1
    add  rdi, 64
    sub  rdx, 4
    cmp  rdx, 4
    jae  .Lfftsplit_f2p_im_z4
.Lfftsplit_f2p_im_z1:
    test rdx, rdx
    jz   .Lfftsplit_done
.Lfftsplit_f2p_im_z1_loop:
    vmovupd xmm1, [r12 + rdi]
    vmulpd  xmm1, xmm1, [r13 + rdi]
    vaddpd  xmm1, xmm1, xmm31
    vmovupd [r12 + rdi], xmm1
    add  rdi, 16
    dec  rdx
    jnz  .Lfftsplit_f2p_im_z1_loop
    jmp  .Lfftsplit_done

.Lfftsplit_gen_entry:
    // Fast-zero out_complex[0 .. 2*n_complex] so digit extraction & weighting can early-exit
    // once bit_pos >= total_in_bits && borrow_carry == 0!
    vpxorq zmm0, zmm0, zmm0
    mov  rax, r12
    mov  rcx, r14                       // n_complex (16 bytes each)
    cmp  rcx, 4
    jb   .Lfftsplit_zero_tail
.p2align 4
.Lfftsplit_zero4:
    vmovupd [rax], zmm0
    lea  rax, [rax + 64]
    sub  rcx, 4
    cmp  rcx, 4
    jae  .Lfftsplit_zero4
.Lfftsplit_zero_tail:
    test rcx, rcx
    jz   .Lfftsplit_zero_done
.Lfftsplit_zero1:
    vmovupd [rax], xmm0
    lea  rax, [rax + 16]
    dec  rcx
    jnz  .Lfftsplit_zero1
.Lfftsplit_zero_done:

    // Compute total_in_bits = in_limbs * 64, base = 1 << b, half = 1 << (b - 1)
    mov  r15, r8
    shl  r15, 6                         // total_in_bits
    mov  eax, 1
    shlx r11, rax, r10                  // base = 1 << b
    lea  rcx, [r10 - 1]
    shlx rbx, rax, rcx                  // half = 1 << (b - 1)

    // Extract m_digits = 2 * n_complex balanced digits:
    //   k = 0 .. n_complex - 1       -> out_complex[2*k]     (real part)
    //   k = n_complex .. 2*n - 1     -> out_complex[2*(k-n) + 1] (imag part)
    lea  rax, [r14 + r14]               // m_digits = 2 * n_complex
    mov  [rsp + 0], rax                 // save m_digits
    xor  edx, edx                       // borrow_carry = 0
    xor  r9d, r9d                       // bit_pos = 0
    xor  ecx, ecx                       // k = 0

    // Fast 8-lane AVX-512 branchless balanced split when b <= 56, (n_complex & 7) == 0,
    // m_digits >= 16, and total_in_bits >= 512:
    // Because 7 + 8 * 56 = 455 <= 512, all 8 digits fit inside ONE 64-byte load (`vmovdqu64`)
    // and two 1-cycle qword permutes (`vpermq`), with register-only masking + unmasked 64B stores!
    cmp  r10, 56
    ja   .Lfftsplit_digit_loop
    test r14, 7
    jnz  .Lfftsplit_digit_loop
    cmp  rax, 16
    jb   .Lfftsplit_digit_loop
    cmp  r15, 512
    jb   .Lfftsplit_digit_loop
    sub  rax, 9
    mov  [rsp + 24], rax                // max_vec_k = m_digits - 9 (k + 8 < m_digits)
    mov  rdi, r15
    sub  rdi, 512
    mov  [rsp + 16], rdi                // max_vec_bp = total_in_bits - 512

    vmovdqa64    zmm20, [rip + .Lconst_idx_even]
    vpsrlq       zmm20, zmm20, 1
    vpbroadcastq zmm21, r10
    vpmullq      zmm20, zmm20, zmm21    // [0, b, 2b, 3b, 4b, 5b, 6b, 7b]
    mov          eax, 63
    vpbroadcastq zmm22, rax             // 63
    lea          rax, [r11 - 1]
    vpbroadcastq zmm23, rax             // bmask = (1 << b) - 1
    vpbroadcastq zmm24, rbx             // half  = 1 << (b - 1)
    lea          rax, [rbx - 1]
    vpbroadcastq zmm25, rax             // half - 1
    vpbroadcastq zmm26, r11             // base  = 1 << b
    mov          eax, 1
    vpbroadcastq zmm27, rax             // 1
    vmovdqa64    zmm28, [rip + .Lconst_idx_00112233]
    mov          eax, 4
    vpbroadcastq zmm29, rax
    vpaddq       zmm29, zmm28, zmm29    // [4, 4, 5, 5, 6, 6, 7, 7]
    mov          eax, 0x55
    kmovw        k5, eax                // even f64 lanes (real)
    mov          eax, 0xAA
    kmovw        k6, eax                // odd f64 lanes (imag)

.p2align 4
.Lfftsplit_vec8:
    cmp          r9,  [rsp + 16]
    ja           .Lfftsplit_digit_loop
    cmp          rcx, [rsp + 24]
    ja           .Lfftsplit_digit_loop

    mov          rdi, r9
    shr          rdi, 3                 // base_byte = bit_pos >> 3
    vmovdqu64    zmm3, [rsi + rdi]      // single 64-byte load covers all 8 digits!
    mov          eax, r9d
    and          eax, 7                 // base_bit = bit_pos & 7
    FFT_SPLIT_EXTRACT_8

    FFT_SPLIT_BALANCE_8

    vpermq       zmm1, zmm28, zmm0
    vpermq       zmm2, zmm29, zmm0
    cmp          rcx, r14
    jae          .Lfftsplit_vec8_im
    mov          rdi, rcx
    shl          rdi, 4
    vmovapd      zmm1 {k5}{z}, zmm1
    vmovapd      zmm2 {k5}{z}, zmm2
    vmovupd      [r12 + rdi + 0],  zmm1
    vmovupd      [r12 + rdi + 64], zmm2
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_vec8

.Lfftsplit_vec8_im:
    mov          rdi, rcx
    sub          rdi, r14
    shl          rdi, 4
    vmovupd      zmm3, [r12 + rdi + 0]
    vmovupd      zmm4, [r12 + rdi + 64]
    vmovapd      zmm3 {k6}, zmm1
    vmovapd      zmm4 {k6}, zmm2
    vmovupd      [r12 + rdi + 0],  zmm3
    vmovupd      [r12 + rdi + 64], zmm4
    lea          r9,  [r9 + 8*r10]
    add          rcx, 8
    jmp          .Lfftsplit_vec8

.p2align 4
.Lfftsplit_digit_loop:
    cmp  r9,  r15
    jb   .Lfftsplit_in_bounds
    test edx, edx
    jz   .Lfftsplit_digits_done         // bit_pos >= total_in_bits && borrow_carry == 0 -> rest are 0!
    xor  eax, eax
    jmp  .Lfftsplit_got_raw

.Lfftsplit_in_bounds:
    // Fast single unaligned u64 load when b <= 57 and bit_pos + 64 <= total_in_bits
    cmp  r10, 57
    ja   .Lfftsplit_slow_raw
    lea  rdi, [r9 + 64]
    cmp  rdi, r15
    ja   .Lfftsplit_slow_raw
    mov  rdi, r9
    shr  rdi, 3
    mov  eax, r9d
    and  eax, 7
    shrx rax, [rsi + rdi], rax
    bzhi rax, rax, r10
    jmp  .Lfftsplit_got_raw

.Lfftsplit_slow_raw:
    xor  eax, eax                       // raw = 0
    mov  rdi, r9
    shr  rdi, 6                         // limb_idx = bit_pos >> 6
    cmp  rdi, r8
    jae  .Lfftsplit_got_raw

    mov  eax, r9d
    and  eax, 63                        // bit_off
    shrx rax, [rsi + 8*rdi], rax        // limbs[limb_idx] >> bit_off
    mov  [rsp + 8], rdx                 // save borrow_carry
    mov  edx, r9d
    and  edx, 63
    add  rdx, r10                       // bit_off + b
    cmp  rdx, 64
    jbe  .Lfftsplit_mask_raw
    lea  rdx, [rdi + 1]
    cmp  rdx, r8
    jae  .Lfftsplit_mask_raw
    mov  edx, 64
    mov  edi, r9d
    and  edi, 63
    sub  edx, edi                       // 64 - bit_off
    mov  rdi, r9
    shr  rdi, 6
    shlx rdx, [rsi + 8*rdi + 8], rdx
    or   rax, rdx

.Lfftsplit_mask_raw:
    bzhi rax, rax, r10
    mov  rdx, [rsp + 8]                 // restore borrow_carry

.Lfftsplit_got_raw:
    add  rax, rdx                       // v = raw + borrow_carry
    xor  edx, edx                       // next borrow_carry = 0
    lea  rdi, [rcx + 1]
    cmp  rdi, [rsp + 0]                 // k + 1 < m_digits ?
    jae  .Lfftsplit_store_dig
    mov  rdi, rax
    sub  rdi, r11
    cmp  rax, rbx                       // v >= half ?
    cmovge rax, rdi
    setge dl

.Lfftsplit_store_dig:
    vcvtsi2sd xmm0, xmm0, rax
    cmp  rcx, r14                       // k < n_complex ?
    jae  .Lfftsplit_store_im
    mov  rdi, rcx
    shl  rdi, 4
    vmovsd [r12 + rdi], xmm0
    jmp  .Lfftsplit_next_k
.Lfftsplit_store_im:
    mov  rdi, rcx
    sub  rdi, r14
    shl  rdi, 4
    vmovsd [r12 + rdi + 8], xmm0

.Lfftsplit_next_k:
    add  r9,  r10                       // bit_pos += b
    inc  rcx
    cmp  rcx, [rsp + 0]
    jb   .Lfftsplit_digit_loop

.Lfftsplit_digits_done:
    // Multiply only nonzero prefix [0 .. min(k_end, n_complex)) by weights 8 complex per iter!
    mov  rdi, r12                       // out_complex
    mov  rdx, r13                       // weights
    cmp  rcx, r14
    cmova rcx, r14                      // w_count = min(k_end, n_complex)
    cmp  rcx, 8
    jb   .Lfftsplit_w_check4

.p2align 4
.Lfftsplit_w_loop8:
    vmovupd  zmm0,  [rdi + 0]
    vmovupd  zmm1,  [rdx + 0]
    vmovupd  zmm5,  [rdi + 64]
    vmovupd  zmm16, [rdx + 64]
    vmovddup zmm2,  zmm1
    vshufpd  zmm3,  zmm1,  zmm1,  0xFF
    vshufpd  zmm4,  zmm0,  zmm0,  0x55
    vmovddup zmm17, zmm16
    vshufpd  zmm18, zmm16, zmm16, 0xFF
    vshufpd  zmm19, zmm5,  zmm5,  0x55
    vmulpd   zmm4,  zmm4,  zmm3
    vmulpd   zmm19, zmm19, zmm18
    vfmaddsub213pd zmm0, zmm2,  zmm4
    vfmaddsub213pd zmm5, zmm17, zmm19
    vmovupd  [rdi + 0],  zmm0
    vmovupd  [rdi + 64], zmm5
    lea  rdi, [rdi + 128]
    lea  rdx, [rdx + 128]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftsplit_w_loop8

.Lfftsplit_w_check4:
    cmp  rcx, 4
    jb   .Lfftsplit_w_tail

.p2align 4
.Lfftsplit_w_loop4:
    vmovupd  zmm0, [rdi]
    vmovupd  zmm1, [rdx]
    vmovddup zmm2, zmm1                 // wr duplicated
    vshufpd  zmm3, zmm1, zmm1, 0xFF     // wi duplicated
    vshufpd  zmm4, zmm0, zmm0, 0x55     // [xi, xr]
    vmulpd   zmm4, zmm4, zmm3           // [xi*wi, xr*wi]
    vfmaddsub213pd zmm0, zmm2, zmm4     // [xr*wr - xi*wi, xi*wr + xr*wi]
    vmovupd  [rdi], zmm0
    lea  rdi, [rdi + 64]
    lea  rdx, [rdx + 64]
    sub  rcx, 4
    cmp  rcx, 4
    jae  .Lfftsplit_w_loop4

.Lfftsplit_w_tail:
    test rcx, rcx
    jz   .Lfftsplit_done
.Lfftsplit_w_loop1:
    vmovsd   xmm0, [rdi + 0]            // xr
    vmovsd   xmm1, [rdi + 8]            // xi
    vmovsd   xmm2, [rdx + 0]            // wr
    vmovsd   xmm3, [rdx + 8]            // wi
    vmulsd   xmm4, xmm1, xmm3           // xi * wi
    vfmsub231sd xmm4, xmm0, xmm2        // xr * wr - xi * wi
    vmulsd   xmm5, xmm1, xmm2           // xi * wr
    vfmadd231sd xmm5, xmm0, xmm3        // xr * wi + xi * wr
    vmovsd   [rdi + 0], xmm4
    vmovsd   [rdi + 8], xmm5
    lea  rdi, [rdi + 16]
    lea  rdx, [rdx + 16]
    dec  rcx
    jnz  .Lfftsplit_w_loop1

.Lfftsplit_done:
    VEC_LEAVE_FAST

// [7] fft_fwd(buf: rdi, twiddles: rsi, n_complex: rdx, l1_sub_n: rcx)
LOCAL_FN supi_k_fft_fwd
    VEC_ENTER_FFT64
    cmp  rdx, 1
    jbe  .Lfftfwd_done
    cmp  rdx, 2
    je   .Lfftfwd_n2

    mov  [rsp + 0], rdi                 // orig_buf
    mov  [rsp + 8], rdx                 // orig_n
    cmp  rcx, rdx
    jae  .Lfftfwd_sub_single
    mov  eax, 64
    cmp  rcx, 64
    cmovb rcx, rax
    lzcnt rax, rcx
    mov  ecx, 63
    sub  ecx, eax
    mov  eax, 1
    shl  rax, cl                        // sub_cap = largest power of two >= 64 and <= l1_sub_n
    cmp  rdx, rax
    jbe  .Lfftfwd_sub_single
    cmp  ecx, 10
    jne  .Lfftfwd_keep_sub_cap
    tzcnt r8, rdx
    test r8d, 1
    jz   .Lfftfwd_keep_sub_cap
    dec  ecx
    shr  rax, 1                         // sub_cap = 512 (2 L1 passes + pure R4 top passes for odd log2(n)!)
.Lfftfwd_keep_sub_cap:
    mov  [rsp + 40], rax                // sub_cap

    // Top stages above sub_cap before decomposing into L1-sized sub_cap complex sub-FFTs:
    mov  r8,  1                         // b_blocks = 1
    mov  r9,  rdx
    shr  r9,  1                         // m = orig_n >> 1

.Lfftfwd_top_r4_check:
    mov  rax, [rsp + 40]
    add  rax, rax                       // 2 * sub_cap
    cmp  r9,  rax
    jb   .Lfftfwd_top_r2_check

    mov  r15, r9
    shr  r15, 1                         // mh = m / 2 (>= 1024, multiple of 8)
    mov  r11, r15
    shl  r11, 4                         // mh_bytes = mh * 16
    xor  r10d, r10d                     // j = 0

.Lfftfwd_top_r4_block:
    mov  rcx, r10
    imul rcx, r11
    shl  rcx, 2
    lea  r12, [rdi + rcx]
    lea  r13, [r12 + r11]
    lea  rcx, [r13 + r11]
    lea  rax, [rcx + r11]
    mov  r14, r15

    lea  rdx, [r8 + r10]
    cmp  rdx, 1
    je   .Lfftfwd_top_r4_j0_entry

    shl  rdx, 4
    vbroadcastsd zmm16, [rsi + rdx + 0]
    vbroadcastsd zmm17, [rsi + rdx + 8]
    add  rdx, rdx
    vbroadcastsd zmm18, [rsi + rdx + 0]
    vbroadcastsd zmm19, [rsi + rdx + 8]
    vbroadcastsd zmm20, [rsi + rdx + 16]
    vbroadcastsd zmm21, [rsi + rdx + 24]

.p2align 4
.Lfftfwd_top_r4_loop8:
    vmovupd  zmm0, [r12 + 0]
    vmovupd  zmm1, [r13 + 0]
    vmovupd  zmm2, [rcx + 0]
    vmovupd  zmm3, [rax + 0]
    vmovupd  zmm6, [r12 + 64]
    vmovupd  zmm7, [r13 + 64]
    vmovupd  zmm8, [rcx + 64]
    vmovupd  zmm9, [rax + 64]

    vshufpd  zmm4,  zmm2, zmm2, 0x55
    vshufpd  zmm5,  zmm3, zmm3, 0x55
    vshufpd  zmm10, zmm8, zmm8, 0x55
    vshufpd  zmm11, zmm9, zmm9, 0x55
    vmulpd   zmm4,  zmm4,  zmm17
    vmulpd   zmm5,  zmm5,  zmm17
    vmulpd   zmm10, zmm10, zmm17
    vmulpd   zmm11, zmm11, zmm17
    vfmaddsub231pd zmm4,  zmm2, zmm16
    vfmaddsub231pd zmm5,  zmm3, zmm16
    vfmaddsub231pd zmm10, zmm8, zmm16
    vfmaddsub231pd zmm11, zmm9, zmm16

    vaddpd   zmm2, zmm0, zmm4
    vsubpd   zmm0, zmm0, zmm4
    vaddpd   zmm3, zmm1, zmm5
    vsubpd   zmm1, zmm1, zmm5
    vaddpd   zmm8, zmm6, zmm10
    vsubpd   zmm6, zmm6, zmm10
    vaddpd   zmm9, zmm7, zmm11
    vsubpd   zmm7, zmm7, zmm11

    vshufpd  zmm4,  zmm3, zmm3, 0x55
    vshufpd  zmm5,  zmm1, zmm1, 0x55
    vshufpd  zmm10, zmm9, zmm9, 0x55
    vshufpd  zmm11, zmm7, zmm7, 0x55
    vmulpd   zmm4,  zmm4,  zmm19
    vmulpd   zmm5,  zmm5,  zmm21
    vmulpd   zmm10, zmm10, zmm19
    vmulpd   zmm11, zmm11, zmm21
    vfmaddsub231pd zmm4,  zmm3, zmm18
    vfmaddsub231pd zmm5,  zmm1, zmm20
    vfmaddsub231pd zmm10, zmm9, zmm18
    vfmaddsub231pd zmm11, zmm7, zmm20

    vaddpd   zmm3, zmm2, zmm4
    vsubpd   zmm2, zmm2, zmm4
    vaddpd   zmm1, zmm0, zmm5
    vsubpd   zmm0, zmm0, zmm5
    vaddpd   zmm9, zmm8, zmm10
    vsubpd   zmm8, zmm8, zmm10
    vaddpd   zmm7, zmm6, zmm11
    vsubpd   zmm6, zmm6, zmm11

    vmovupd  [r12 + 0],  zmm3
    vmovupd  [r13 + 0],  zmm2
    vmovupd  [rcx + 0],  zmm1
    vmovupd  [rax + 0],  zmm0
    vmovupd  [r12 + 64], zmm9
    vmovupd  [r13 + 64], zmm8
    vmovupd  [rcx + 64], zmm7
    vmovupd  [rax + 64], zmm6

    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    lea  rcx, [rcx + 128]
    lea  rax, [rax + 128]
    sub  r14, 8
    jnz  .Lfftfwd_top_r4_loop8
    jmp  .Lfftfwd_top_r4_next_blk

.Lfftfwd_top_r4_j0_entry:
    vmovapd  zmm21, [rip + .Lconst_fft_neg_im]
.p2align 4
.Lfftfwd_top_r4_j0_loop8:
    vmovupd  zmm0, [r12 + 0]
    vmovupd  zmm1, [r13 + 0]
    vmovupd  zmm2, [rcx + 0]
    vmovupd  zmm3, [rax + 0]
    vmovupd  zmm6, [r12 + 64]
    vmovupd  zmm7, [r13 + 64]
    vmovupd  zmm8, [rcx + 64]
    vmovupd  zmm9, [rax + 64]

    vaddpd   zmm4,  zmm0, zmm2
    vsubpd   zmm0,  zmm0, zmm2
    vaddpd   zmm5,  zmm1, zmm3
    vsubpd   zmm1,  zmm1, zmm3
    vaddpd   zmm10, zmm6, zmm8
    vsubpd   zmm6,  zmm6, zmm8
    vaddpd   zmm11, zmm7, zmm9
    vsubpd   zmm7,  zmm7, zmm9

    vaddpd   zmm3,  zmm4, zmm5
    vsubpd   zmm2,  zmm4, zmm5
    vaddpd   zmm9,  zmm10, zmm11
    vsubpd   zmm8,  zmm10, zmm11

    vshufpd  zmm4,  zmm1, zmm1, 0x55
    vshufpd  zmm10, zmm7, zmm7, 0x55
    vxorpd   zmm4,  zmm4, zmm21
    vxorpd   zmm10, zmm10, zmm21
    vaddpd   zmm1,  zmm0, zmm4
    vsubpd   zmm0,  zmm0, zmm4
    vaddpd   zmm7,  zmm6, zmm10
    vsubpd   zmm6,  zmm6, zmm10

    vmovupd  [r12 + 0],  zmm3
    vmovupd  [r13 + 0],  zmm2
    vmovupd  [rcx + 0],  zmm1
    vmovupd  [rax + 0],  zmm0
    vmovupd  [r12 + 64], zmm9
    vmovupd  [r13 + 64], zmm8
    vmovupd  [rcx + 64], zmm7
    vmovupd  [rax + 64], zmm6

    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    lea  rcx, [rcx + 128]
    lea  rax, [rax + 128]
    sub  r14, 8
    jnz  .Lfftfwd_top_r4_j0_loop8

.Lfftfwd_top_r4_next_blk:
    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_top_r4_block

    shl  r8,  2
    shr  r9,  2
    jmp  .Lfftfwd_top_r4_check

.Lfftfwd_top_r2_check:
    mov  r11, [rsp + 40]                // sub_cap
    cmp  r9,  r11
    jb   .Lfftfwd_subs_start

    xor  r10d, r10d
    shl  r11, 4                         // m_bytes = sub_cap * 16
.Lfftfwd_top_r2_block:
    mov  rcx, r10
    imul rcx, r11
    add  rcx, rcx                       // j * 2 * m_bytes
    lea  r12, [rdi + rcx]
    lea  r13, [r12 + r11]
    mov  r14, [rsp + 40]                // sub_cap (>= 64, multiple of 8)
    lea  rax, [r8 + r10]
    cmp  rax, 1
    je   .Lfftfwd_top_r2_j0_loop8
    shl  rax, 4
    vbroadcastsd zmm6, [rsi + rax + 0]
    vbroadcastsd zmm7, [rsi + rax + 8]
.p2align 4
.Lfftfwd_top_r2_loop8:
    vmovupd  zmm0, [r12 + 0]
    vmovupd  zmm1, [r13 + 0]
    vmovupd  zmm2, [r12 + 64]
    vmovupd  zmm3, [r13 + 64]
    vshufpd  zmm4, zmm1, zmm1, 0x55
    vshufpd  zmm5, zmm3, zmm3, 0x55
    vmulpd   zmm4, zmm4, zmm7
    vmulpd   zmm5, zmm5, zmm7
    vfmaddsub231pd zmm4, zmm1, zmm6
    vfmaddsub231pd zmm5, zmm3, zmm6
    vaddpd   zmm1, zmm0, zmm4
    vsubpd   zmm0, zmm0, zmm4
    vaddpd   zmm3, zmm2, zmm5
    vsubpd   zmm2, zmm2, zmm5
    vmovupd  [r12 + 0],  zmm1
    vmovupd  [r13 + 0],  zmm0
    vmovupd  [r12 + 64], zmm3
    vmovupd  [r13 + 64], zmm2
    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    sub  r14, 8
    jnz  .Lfftfwd_top_r2_loop8
    jmp  .Lfftfwd_top_r2_next_blk

.p2align 4
.Lfftfwd_top_r2_j0_loop8:
    vmovupd  zmm0, [r12 + 0]
    vmovupd  zmm1, [r13 + 0]
    vmovupd  zmm2, [r12 + 64]
    vmovupd  zmm3, [r13 + 64]
    vaddpd   zmm4, zmm0, zmm1
    vsubpd   zmm0, zmm0, zmm1
    vaddpd   zmm5, zmm2, zmm3
    vsubpd   zmm2, zmm2, zmm3
    vmovupd  [r12 + 0],  zmm4
    vmovupd  [r13 + 0],  zmm0
    vmovupd  [r12 + 64], zmm5
    vmovupd  [r13 + 64], zmm2
    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    sub  r14, 8
    jnz  .Lfftfwd_top_r2_j0_loop8

.Lfftfwd_top_r2_next_blk:

    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_top_r2_block
    shl  r8,  1

.Lfftfwd_subs_start:
    mov  [rsp + 16], r8                 // num_subs = orig_n / sub_cap
    mov  qword ptr [rsp + 24], 0        // sb = 0
    mov  rax, [rsp + 40]
    mov  [rsp + 32], rax                // sub_n = sub_cap
    jmp  .Lfftfwd_sub_loop

.Lfftfwd_sub_single:
    mov  qword ptr [rsp + 16], 1        // num_subs = 1
    mov  qword ptr [rsp + 24], 0        // sb = 0
    mov  [rsp + 32], rdx                // sub_n = orig_n

.Lfftfwd_sub_loop:
    mov  rax, [rsp + 24]                // sb
    mov  rcx, [rsp + 16]                // num_subs
    mov  rdx, [rsp + 32]                // sub_n
    mov  rdi, [rsp + 0]
    mov  r11, rax
    imul r11, rdx
    shl  r11, 4                         // sb * sub_n * 16
    add  rdi, r11                       // sub_buf
    lea  rbx, [rcx + rax]               // k_base = num_subs + sb

    // 1a. Execute 4-stage Radix-16 passes from m = 512 down to m = 64, leaving m <= 32 for a
    // single in-register Radix-64 (bot6), Radix-32 (bot5), Radix-16 (bot4), or Radix-8 (bot3) pass!
    mov  r8,  1                         // b_local = 1
    mov  r9,  rdx
    shr  r9,  1                         // m = sub_n >> 1

.Lfftfwd_r16_check:
    cmp  r9,  64
    jb   .Lfftfwd_r4_check

    mov  r15, r9
    shr  r15, 3                         // ms = m / 8 >= 4 (multiple of 4)
    mov  r11, r15
    shl  r11, 4                         // ms_bytes = ms * 16
    xor  r10d, r10d                     // j = 0

.Lfftfwd_r16_block:
    lea  rax, [rbx + r10]
    cmp  rax, 1
    je   .Lfftfwd_r16_block_j0
    shl  rax, 4
    vbroadcastsd zmm16, [rsi + rax + 0] // stg1: wr0
    vbroadcastsd zmm17, [rsi + rax + 8] // stg1: wi0
    add  rax, rax
    vbroadcastsd zmm18, [rsi + rax + 0] // stg2: wr10
    vbroadcastsd zmm19, [rsi + rax + 8] // stg2: wi10
    vbroadcastsd zmm20, [rsi + rax + 16]// stg2: wr11
    vbroadcastsd zmm21, [rsi + rax + 24]// stg2: wi11
    add  rax, rax
    lea  r13, [rsi + rax]               // &tw[4 * k0] (stg3)
    vbroadcastsd zmm22, [r13 + 0]
    vbroadcastsd zmm23, [r13 + 8]
    vbroadcastsd zmm30, [r13 + 16]
    vbroadcastsd zmm31, [r13 + 24]
    vbroadcastsd zmm24, [r13 + 32]
    vbroadcastsd zmm25, [r13 + 40]
    vbroadcastsd zmm26, [r13 + 48]
    vbroadcastsd zmm27, [r13 + 56]
    add  rax, rax
    lea  rdx, [rsi + rax]               // &tw[8 * k0] (stg4)

    mov  rcx, r10
    imul rcx, r11
    shl  rcx, 4                         // j * 16 * ms_bytes
    lea  r12, [rdi + rcx]               // s0
    mov  r14, r15                       // count = ms
    lea  rax, [r11 + 2*r11]             // 3 * ms_bytes
    jmp  .Lfftfwd_r16_vec

.Lfftfwd_r16_block_j0:
    vmovapd zmm21, [rip + .Lconst_fft_neg_im]
    lea  r13, [rsi + 64]                // &tw[4] (stg3: tw[4]=(1,0), tw[5]=(0,-1)!)
    vbroadcastsd zmm30, [r13 + 32]      // tw[6].re
    vbroadcastsd zmm31, [r13 + 40]      // tw[6].im
    vbroadcastsd zmm16, [r13 + 48]      // tw[7].re
    vbroadcastsd zmm17, [r13 + 56]      // tw[7].im
    lea  rdx, [rsi + 128]               // &tw[8] (stg4: tw[8]=(1,0), tw[9]=(0,-1)!)
    vbroadcastsd zmm18, [rdx + 64]      // tw[12].re
    vbroadcastsd zmm19, [rdx + 72]      // tw[12].im
    vbroadcastsd zmm22, [rdx + 80]      // tw[13].re
    vbroadcastsd zmm23, [rdx + 88]      // tw[13].im
    mov  r12, rdi                       // s0 (j == 0)
    mov  r14, r15                       // count = ms
    lea  rax, [r11 + 2*r11]             // 3 * ms_bytes

.p2align 4
.Lfftfwd_r16_vec_j0:
    vmovupd zmm0,  [r12]
    vmovupd zmm1,  [r12 + r11]
    vmovupd zmm2,  [r12 + 2*r11]
    vmovupd zmm3,  [r12 + rax]
    lea  rcx, [r12 + 4*r11]
    vmovupd zmm4,  [rcx]
    vmovupd zmm5,  [rcx + r11]
    vmovupd zmm6,  [rcx + 2*r11]
    vmovupd zmm7,  [rcx + rax]
    lea  rcx, [r12 + 8*r11]
    vmovupd zmm8,  [rcx]
    vmovupd zmm9,  [rcx + r11]
    vmovupd zmm10, [rcx + 2*r11]
    vmovupd zmm11, [rcx + rax]
    lea  rcx, [rcx + 4*r11]
    vmovupd zmm12, [rcx]
    vmovupd zmm13, [rcx + r11]
    vmovupd zmm14, [rcx + 2*r11]
    vmovupd zmm15, [rcx + rax]

    // Stage 1 (k0 == 1: tw[1] = (1, 0))
    vsubpd  zmm28, zmm0, zmm8
    vsubpd  zmm29, zmm1, zmm9
    vaddpd  zmm0,  zmm0, zmm8
    vaddpd  zmm1,  zmm1, zmm9
    vmovapd zmm8,  zmm28
    vmovapd zmm9,  zmm29
    vsubpd  zmm28, zmm2, zmm10
    vsubpd  zmm29, zmm3, zmm11
    vaddpd  zmm2,  zmm2, zmm10
    vaddpd  zmm3,  zmm3, zmm11
    vmovapd zmm10, zmm28
    vmovapd zmm11, zmm29
    vsubpd  zmm28, zmm4, zmm12
    vsubpd  zmm29, zmm5, zmm13
    vaddpd  zmm4,  zmm4, zmm12
    vaddpd  zmm5,  zmm5, zmm13
    vmovapd zmm12, zmm28
    vmovapd zmm13, zmm29
    vsubpd  zmm28, zmm6, zmm14
    vsubpd  zmm29, zmm7, zmm15
    vaddpd  zmm6,  zmm6, zmm14
    vaddpd  zmm7,  zmm7, zmm15
    vmovapd zmm14, zmm28
    vmovapd zmm15, zmm29

    // Stage 2 (k0 == 1: tw[2] = (1, 0), tw[3] = (0, -1))
    vsubpd  zmm28, zmm0, zmm4
    vsubpd  zmm29, zmm1, zmm5
    vaddpd  zmm0,  zmm0, zmm4
    vaddpd  zmm1,  zmm1, zmm5
    vmovapd zmm4,  zmm28
    vmovapd zmm5,  zmm29
    vsubpd  zmm28, zmm2, zmm6
    vsubpd  zmm29, zmm3, zmm7
    vaddpd  zmm2,  zmm2, zmm6
    vaddpd  zmm3,  zmm3, zmm7
    vmovapd zmm6,  zmm28
    vmovapd zmm7,  zmm29

    vshufpd zmm28, zmm12, zmm12, 0x55
    vshufpd zmm29, zmm13, zmm13, 0x55
    vxorpd  zmm28, zmm28, zmm21
    vxorpd  zmm29, zmm29, zmm21
    vsubpd  zmm12, zmm8,  zmm28
    vsubpd  zmm13, zmm9,  zmm29
    vaddpd  zmm8,  zmm8,  zmm28
    vaddpd  zmm9,  zmm9,  zmm29
    vshufpd zmm28, zmm14, zmm14, 0x55
    vshufpd zmm29, zmm15, zmm15, 0x55
    vxorpd  zmm28, zmm28, zmm21
    vxorpd  zmm29, zmm29, zmm21
    vsubpd  zmm14, zmm10, zmm28
    vsubpd  zmm15, zmm11, zmm29
    vaddpd  zmm10, zmm10, zmm28
    vaddpd  zmm11, zmm11, zmm29

    // Stage 3 (k0 == 1: tw[4] = (1, 0), tw[5] = (0, -1), tw[6] & tw[7] in regs)
    vsubpd  zmm28, zmm0, zmm2
    vsubpd  zmm29, zmm1, zmm3
    vaddpd  zmm0,  zmm0, zmm2
    vaddpd  zmm1,  zmm1, zmm3
    vmovapd zmm2,  zmm28
    vmovapd zmm3,  zmm29
    vshufpd zmm28, zmm6, zmm6, 0x55
    vshufpd zmm29, zmm7, zmm7, 0x55
    vxorpd  zmm28, zmm28, zmm21
    vxorpd  zmm29, zmm29, zmm21
    vsubpd  zmm6,  zmm4, zmm28
    vsubpd  zmm7,  zmm5, zmm29
    vaddpd  zmm4,  zmm4, zmm28
    vaddpd  zmm5,  zmm5, zmm29
    FFT_DIF2 zmm8,  zmm10, zmm30, zmm31, zmm9,  zmm11, zmm30, zmm31
    FFT_DIF2 zmm12, zmm14, zmm16, zmm17, zmm13, zmm15, zmm16, zmm17

    // Stage 4 (k0 == 1: tw[8] = (1, 0), tw[9] = (0, -1))
    vsubpd  zmm28, zmm0, zmm1
    vaddpd  zmm0,  zmm0, zmm1
    vmovapd zmm1,  zmm28
    vshufpd zmm29, zmm3, zmm3, 0x55
    vxorpd  zmm29, zmm29, zmm21
    vsubpd  zmm3,  zmm2, zmm29
    vaddpd  zmm2,  zmm2, zmm29

    FFT_DIF2_MEM zmm4,  zmm5,  rdx+32, rdx+40,  zmm6,  zmm7,  rdx+48,  rdx+56
    FFT_DIF2     zmm8,  zmm9,  zmm18,  zmm19,   zmm10, zmm11, zmm22,   zmm23
    FFT_DIF2_MEM zmm12, zmm13, rdx+96, rdx+104, zmm14, zmm15, rdx+112, rdx+120
    jmp     .Lfftfwd_r16_store

.p2align 4
.Lfftfwd_r16_vec:
    vmovupd zmm0,  [r12]
    vmovupd zmm1,  [r12 + r11]
    vmovupd zmm2,  [r12 + 2*r11]
    vmovupd zmm3,  [r12 + rax]
    lea  rcx, [r12 + 4*r11]
    vmovupd zmm4,  [rcx]
    vmovupd zmm5,  [rcx + r11]
    vmovupd zmm6,  [rcx + 2*r11]
    vmovupd zmm7,  [rcx + rax]
    lea  rcx, [r12 + 8*r11]
    vmovupd zmm8,  [rcx]
    vmovupd zmm9,  [rcx + r11]
    vmovupd zmm10, [rcx + 2*r11]
    vmovupd zmm11, [rcx + rax]
    lea  rcx, [rcx + 4*r11]
    vmovupd zmm12, [rcx]
    vmovupd zmm13, [rcx + r11]
    vmovupd zmm14, [rcx + 2*r11]
    vmovupd zmm15, [rcx + rax]

    // Stage 1 (stride 8)
    FFT_DIF2 zmm0, zmm8,  zmm16, zmm17, zmm1, zmm9,  zmm16, zmm17
    FFT_DIF2 zmm2, zmm10, zmm16, zmm17, zmm3, zmm11, zmm16, zmm17
    FFT_DIF2 zmm4, zmm12, zmm16, zmm17, zmm5, zmm13, zmm16, zmm17
    FFT_DIF2 zmm6, zmm14, zmm16, zmm17, zmm7, zmm15, zmm16, zmm17

    // Stage 2 (stride 4)
    FFT_DIF2 zmm0, zmm4,  zmm18, zmm19, zmm1, zmm5,  zmm18, zmm19
    FFT_DIF2 zmm2, zmm6,  zmm18, zmm19, zmm3, zmm7,  zmm18, zmm19
    FFT_DIF2 zmm8, zmm12, zmm20, zmm21, zmm9, zmm13, zmm20, zmm21
    FFT_DIF2 zmm10, zmm14, zmm20, zmm21, zmm11, zmm15, zmm20, zmm21

    // Stage 3 (stride 2)
    FFT_DIF2 zmm0,  zmm2,  zmm22, zmm23, zmm1,  zmm3,  zmm22, zmm23
    FFT_DIF2 zmm4,  zmm6,  zmm30, zmm31, zmm5,  zmm7,  zmm30, zmm31
    FFT_DIF2 zmm8,  zmm10, zmm24, zmm25, zmm9,  zmm11, zmm24, zmm25
    FFT_DIF2 zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27

    // Stage 4 (stride 1)
    FFT_DIF2_MEM zmm0,  zmm1,  rdx+0,  rdx+8,   zmm2,  zmm3,  rdx+16,  rdx+24
    FFT_DIF2_MEM zmm4,  zmm5,  rdx+32, rdx+40,  zmm6,  zmm7,  rdx+48,  rdx+56
    FFT_DIF2_MEM zmm8,  zmm9,  rdx+64, rdx+72,  zmm10, zmm11, rdx+80,  rdx+88
    FFT_DIF2_MEM zmm12, zmm13, rdx+96, rdx+104, zmm14, zmm15, rdx+112, rdx+120

.Lfftfwd_r16_store:
    vmovupd [r12],         zmm0
    vmovupd [r12 + r11],   zmm1
    vmovupd [r12 + 2*r11], zmm2
    vmovupd [r12 + rax],   zmm3
    lea  rcx, [r12 + 4*r11]
    vmovupd [rcx],         zmm4
    vmovupd [rcx + r11],   zmm5
    vmovupd [rcx + 2*r11], zmm6
    vmovupd [rcx + rax],   zmm7
    lea  rcx, [r12 + 8*r11]
    vmovupd [rcx],         zmm8
    vmovupd [rcx + r11],   zmm9
    vmovupd [rcx + 2*r11], zmm10
    vmovupd [rcx + rax],   zmm11
    lea  rcx, [rcx + 4*r11]
    vmovupd [rcx],         zmm12
    vmovupd [rcx + r11],   zmm13
    vmovupd [rcx + 2*r11], zmm14
    vmovupd [rcx + rax],   zmm15

    lea  r12, [r12 + 64]
    sub  r14, 4
    jz   .Lfftfwd_r16_blk_done
    lea  rcx, [rbx + r10]
    cmp  rcx, 1
    je   .Lfftfwd_r16_vec_j0
    jmp  .Lfftfwd_r16_vec
.Lfftfwd_r16_blk_done:

    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_r16_block

    shl  r8,  4
    shl  rbx, 4
    shr  r9,  4
    mov  rdx, [rsp + 32]
    jmp  .Lfftfwd_r16_check

.Lfftfwd_r4_check:
    cmp  r9,  32
    je   .Lfftfwd_m32_to_m1
    cmp  r9,  16
    je   .Lfftfwd_m16_m8_m4_m2_m1
    jb   .Lfftfwd_stage_check

    mov  r15, r9
    shr  r15, 1                         // mh = m / 2
    mov  r11, r15
    shl  r11, 4                         // mh_bytes = mh * 16
    xor  r10d, r10d                     // j = 0

.Lfftfwd_r4_block:
    lea  rax, [rbx + r10]
    shl  rax, 4
    vbroadcastsd zmm16, [rsi + rax + 0] // wr0
    vbroadcastsd zmm17, [rsi + rax + 8] // wi0
    add  rax, rax
    vbroadcastsd zmm18, [rsi + rax + 0] // wr1
    vbroadcastsd zmm19, [rsi + rax + 8] // wi1
    vbroadcastsd zmm20, [rsi + rax + 16]// wr2
    vbroadcastsd zmm21, [rsi + rax + 24]// wi2

    mov  rcx, r10
    imul rcx, r11
    shl  rcx, 2                         // j * 4 * mh_bytes
    lea  r12, [rdi + rcx]               // q0
    lea  r13, [r12 + r11]               // q1
    lea  rcx, [r13 + r11]               // q2
    lea  rax, [rcx + r11]               // q3
    mov  r14, r15                       // count = mh (multiple of 4)
    cmp  r14, 8
    jb   .Lfftfwd_r4_tail4

.p2align 6
.Lfftfwd_r4_loop8:
    vmovupd  zmm0,  [r12 + 0]
    vmovupd  zmm1,  [r13 + 0]
    vmovupd  zmm2,  [rcx + 0]
    vmovupd  zmm3,  [rax + 0]
    vmovupd  zmm22, [r12 + 64]
    vmovupd  zmm23, [r13 + 64]
    vmovupd  zmm24, [rcx + 64]
    vmovupd  zmm25, [rax + 64]

    vshufpd  zmm4,  zmm2,  zmm2,  0x55
    vshufpd  zmm5,  zmm3,  zmm3,  0x55
    vshufpd  zmm26, zmm24, zmm24, 0x55
    vshufpd  zmm27, zmm25, zmm25, 0x55
    vmulpd   zmm4,  zmm4,  zmm17
    vmulpd   zmm5,  zmm5,  zmm17
    vmulpd   zmm26, zmm26, zmm17
    vmulpd   zmm27, zmm27, zmm17
    vfmaddsub231pd zmm4,  zmm2,  zmm16
    vfmaddsub231pd zmm5,  zmm3,  zmm16
    vfmaddsub231pd zmm26, zmm24, zmm16
    vfmaddsub231pd zmm27, zmm25, zmm16

    vaddpd   zmm2,  zmm0,  zmm4
    vsubpd   zmm0,  zmm0,  zmm4
    vaddpd   zmm3,  zmm1,  zmm5
    vsubpd   zmm1,  zmm1,  zmm5
    vaddpd   zmm24, zmm22, zmm26
    vsubpd   zmm22, zmm22, zmm26
    vaddpd   zmm25, zmm23, zmm27
    vsubpd   zmm23, zmm23, zmm27

    vshufpd  zmm4,  zmm3,  zmm3,  0x55
    vshufpd  zmm5,  zmm1,  zmm1,  0x55
    vshufpd  zmm26, zmm25, zmm25, 0x55
    vshufpd  zmm27, zmm23, zmm23, 0x55
    vmulpd   zmm4,  zmm4,  zmm19
    vmulpd   zmm5,  zmm5,  zmm21
    vmulpd   zmm26, zmm26, zmm19
    vmulpd   zmm27, zmm27, zmm21
    vfmaddsub231pd zmm4,  zmm3,  zmm18
    vfmaddsub231pd zmm5,  zmm1,  zmm20
    vfmaddsub231pd zmm26, zmm25, zmm18
    vfmaddsub231pd zmm27, zmm23, zmm20

    vaddpd   zmm3,  zmm2,  zmm4
    vsubpd   zmm2,  zmm2,  zmm4
    vaddpd   zmm1,  zmm0,  zmm5
    vsubpd   zmm0,  zmm0,  zmm5
    vaddpd   zmm25, zmm24, zmm26
    vsubpd   zmm24, zmm24, zmm26
    vaddpd   zmm23, zmm22, zmm27
    vsubpd   zmm22, zmm22, zmm27

    vmovupd  [r12 + 0],  zmm3
    vmovupd  [r13 + 0],  zmm2
    vmovupd  [rcx + 0],  zmm1
    vmovupd  [rax + 0],  zmm0
    vmovupd  [r12 + 64], zmm25
    vmovupd  [r13 + 64], zmm24
    vmovupd  [rcx + 64], zmm23
    vmovupd  [rax + 64], zmm22

    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    lea  rcx, [rcx + 128]
    lea  rax, [rax + 128]
    sub  r14, 8
    cmp  r14, 8
    jae  .Lfftfwd_r4_loop8

.Lfftfwd_r4_tail4:
    test r14, r14
    jz   .Lfftfwd_r4_next_blk
    vmovupd  zmm0, [r12]
    vmovupd  zmm1, [r13]
    vmovupd  zmm2, [rcx]
    vmovupd  zmm3, [rax]

    vshufpd  zmm4, zmm2, zmm2, 0x55
    vshufpd  zmm5, zmm3, zmm3, 0x55
    vmulpd   zmm4, zmm4, zmm17
    vmulpd   zmm5, zmm5, zmm17
    vfmaddsub231pd zmm4, zmm2, zmm16
    vfmaddsub231pd zmm5, zmm3, zmm16

    vaddpd   zmm2, zmm0, zmm4
    vsubpd   zmm0, zmm0, zmm4
    vaddpd   zmm3, zmm1, zmm5
    vsubpd   zmm1, zmm1, zmm5

    vshufpd  zmm4, zmm3, zmm3, 0x55
    vshufpd  zmm5, zmm1, zmm1, 0x55
    vmulpd   zmm4, zmm4, zmm19
    vmulpd   zmm5, zmm5, zmm21
    vfmaddsub231pd zmm4, zmm3, zmm18
    vfmaddsub231pd zmm5, zmm1, zmm20

    vaddpd   zmm3, zmm2, zmm4
    vsubpd   zmm2, zmm2, zmm4
    vaddpd   zmm1, zmm0, zmm5
    vsubpd   zmm0, zmm0, zmm5

    vmovupd  [r12], zmm3
    vmovupd  [r13], zmm2
    vmovupd  [rcx], zmm1
    vmovupd  [rax], zmm0

.Lfftfwd_r4_next_blk:
    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_r4_block

    shl  r8,  2
    shl  rbx, 2
    shr  r9,  2
    jmp  .Lfftfwd_r4_check

    // 1b-even. Fused 6-stage Radix-64 (m = 32, 16, 8, 4, 2, 1) in zmm0..zmm15 with zero spills!
.Lfftfwd_m32_to_m1:
    xor  r10d, r10d                     // j = 0 .. r8 - 1 (64 complex = 1024B per block)
.p2align 6
.Lfftfwd_m32_to_m1_loop:
    mov  rax, r10
    shl  rax, 10                        // j * 1024
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm2,  [rdi + rax + 128]
    vmovupd  zmm3,  [rdi + rax + 192]
    vmovupd  zmm4,  [rdi + rax + 256]
    vmovupd  zmm5,  [rdi + rax + 320]
    vmovupd  zmm6,  [rdi + rax + 384]
    vmovupd  zmm7,  [rdi + rax + 448]
    vmovupd  zmm8,  [rdi + rax + 512]
    vmovupd  zmm9,  [rdi + rax + 576]
    vmovupd  zmm10, [rdi + rax + 640]
    vmovupd  zmm11, [rdi + rax + 704]
    vmovupd  zmm12, [rdi + rax + 768]
    vmovupd  zmm13, [rdi + rax + 832]
    vmovupd  zmm14, [rdi + rax + 896]
    vmovupd  zmm15, [rdi + rax + 960]

    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m32 + j) * 16

    // Stage m = 32 across halves [0..31] and [32..63]:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIF4 zmm0, zmm8,  zmm16, zmm17, zmm1, zmm9,  zmm16, zmm17, zmm2, zmm10, zmm16, zmm17, zmm3, zmm11, zmm16, zmm17
    FFT_DIF4 zmm4, zmm12, zmm16, zmm17, zmm5, zmm13, zmm16, zmm17, zmm6, zmm14, zmm16, zmm17, zmm7, zmm15, zmm16, zmm17
    add  rcx, rcx                       // 2 * (k_m32 + j) * 16

    // Stage m = 16 across quarters [0..15]/[16..31] and [32..47]/[48..63]:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIF4 zmm0, zmm4,  zmm16, zmm17, zmm1, zmm5,  zmm16, zmm17, zmm2,  zmm6,  zmm16, zmm17, zmm3,  zmm7,  zmm16, zmm17
    FFT_DIF4 zmm8, zmm12, zmm18, zmm19, zmm9, zmm13, zmm18, zmm19, zmm10, zmm14, zmm18, zmm19, zmm11, zmm15, zmm18, zmm19
    add  rcx, rcx                       // 4 * (k_m32 + j) * 16 = k_m8 * 16

    // Stage m = 8 across all 4 16-complex sub-blocks:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    vbroadcastsd zmm20, [rsi + rcx + 32]
    vbroadcastsd zmm21, [rsi + rcx + 40]
    vbroadcastsd zmm22, [rsi + rcx + 48]
    vbroadcastsd zmm23, [rsi + rcx + 56]
    FFT_DIF4 zmm0, zmm2,  zmm16, zmm17, zmm1, zmm3,  zmm16, zmm17, zmm4,  zmm6,  zmm18, zmm19, zmm5,  zmm7,  zmm18, zmm19
    FFT_DIF4 zmm8, zmm10, zmm20, zmm21, zmm9, zmm11, zmm20, zmm21, zmm12, zmm14, zmm22, zmm23, zmm13, zmm15, zmm22, zmm23

    // Stage m = 4 across all 8 eighths:
    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm22, [rsi + 2*rcx + 48]
    vbroadcastsd zmm23, [rsi + 2*rcx + 56]
    FFT_DIF4 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19, zmm4, zmm5, zmm20, zmm21, zmm6, zmm7, zmm22, zmm23

    vbroadcastsd zmm16, [rsi + 2*rcx + 64]
    vbroadcastsd zmm17, [rsi + 2*rcx + 72]
    vbroadcastsd zmm18, [rsi + 2*rcx + 80]
    vbroadcastsd zmm19, [rsi + 2*rcx + 88]
    vbroadcastsd zmm20, [rsi + 2*rcx + 96]
    vbroadcastsd zmm21, [rsi + 2*rcx + 104]
    vbroadcastsd zmm22, [rsi + 2*rcx + 112]
    vbroadcastsd zmm23, [rsi + 2*rcx + 120]
    FFT_DIF4 zmm8, zmm9, zmm16, zmm17, zmm10, zmm11, zmm18, zmm19, zmm12, zmm13, zmm20, zmm21, zmm14, zmm15, zmm22, zmm23

    // Stage m = 2 across first half (zmm0..zmm7):
    vshuff64x2 zmm24, zmm0,  zmm1,  0x44
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xEE
    vmovapd    zmm0,  zmm24
    vshuff64x2 zmm25, zmm2,  zmm3,  0x44
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xEE
    vmovapd    zmm2,  zmm25
    vshuff64x2 zmm26, zmm4,  zmm5,  0x44
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xEE
    vmovapd    zmm4,  zmm26
    vshuff64x2 zmm27, zmm6,  zmm7,  0x44
    vshuff64x2 zmm7,  zmm6,  zmm7,  0xEE
    vmovapd    zmm6,  zmm27
    vmovupd    zmm24, [rsi + 4*rcx + 0]
    vmovupd    zmm25, [rsi + 4*rcx + 64]
    vshuff64x2 zmm28, zmm24, zmm24, 0x50
    vshuff64x2 zmm29, zmm24, zmm24, 0xFA
    vshuff64x2 zmm30, zmm25, zmm25, 0x50
    vshuff64x2 zmm31, zmm25, zmm25, 0xFA
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19, zmm4, zmm5, zmm20, zmm21, zmm6, zmm7, zmm22, zmm23

    // Stage m = 2 across second half (zmm8..zmm15):
    vshuff64x2 zmm24, zmm8,  zmm9,  0x44
    vshuff64x2 zmm9,  zmm8,  zmm9,  0xEE
    vmovapd    zmm8,  zmm24
    vshuff64x2 zmm25, zmm10, zmm11, 0x44
    vshuff64x2 zmm11, zmm10, zmm11, 0xEE
    vmovapd    zmm10, zmm25
    vshuff64x2 zmm26, zmm12, zmm13, 0x44
    vshuff64x2 zmm13, zmm12, zmm13, 0xEE
    vmovapd    zmm12, zmm26
    vshuff64x2 zmm27, zmm14, zmm15, 0x44
    vshuff64x2 zmm15, zmm14, zmm15, 0xEE
    vmovapd    zmm14, zmm27
    vmovupd    zmm24, [rsi + 4*rcx + 128]
    vmovupd    zmm25, [rsi + 4*rcx + 192]
    vshuff64x2 zmm28, zmm24, zmm24, 0x50
    vshuff64x2 zmm29, zmm24, zmm24, 0xFA
    vshuff64x2 zmm30, zmm25, zmm25, 0x50
    vshuff64x2 zmm31, zmm25, zmm25, 0xFA
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm8, zmm9, zmm16, zmm17, zmm10, zmm11, zmm18, zmm19, zmm12, zmm13, zmm20, zmm21, zmm14, zmm15, zmm22, zmm23

    // Stage m = 1 + interleave & store across first half (zmm0..zmm7):
    vshuff64x2 zmm24, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm25, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm26, zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vshuff64x2 zmm27, zmm6,  zmm7,  0x88
    vshuff64x2 zmm7,  zmm6,  zmm7,  0xDD
    vmovupd    zmm28, [rsi + 8*rcx + 0]
    vmovupd    zmm29, [rsi + 8*rcx + 64]
    vmovupd    zmm30, [rsi + 8*rcx + 128]
    vmovupd    zmm31, [rsi + 8*rcx + 192]
    vshuff64x2 zmm28, zmm28, zmm28, 0xD8
    vshuff64x2 zmm29, zmm29, zmm29, 0xD8
    vshuff64x2 zmm30, zmm30, zmm30, 0xD8
    vshuff64x2 zmm31, zmm31, zmm31, 0xD8
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm24, zmm1, zmm16, zmm17, zmm25, zmm3, zmm18, zmm19, zmm26, zmm5, zmm20, zmm21, zmm27, zmm7, zmm22, zmm23

    vmovdqa64  zmm28, [rip + .Lconst_idx_pair_lo]
    vmovdqa64  zmm29, [rip + .Lconst_idx_pair_hi]
    vmovapd    zmm0,  zmm24
    vpermt2pd  zmm0,  zmm28, zmm1
    vpermt2pd  zmm24, zmm29, zmm1
    vmovapd    zmm2,  zmm25
    vpermt2pd  zmm2,  zmm28, zmm3
    vpermt2pd  zmm25, zmm29, zmm3
    vmovapd    zmm4,  zmm26
    vpermt2pd  zmm4,  zmm28, zmm5
    vpermt2pd  zmm26, zmm29, zmm5
    vmovapd    zmm6,  zmm27
    vpermt2pd  zmm6,  zmm28, zmm7
    vpermt2pd  zmm27, zmm29, zmm7
    vmovupd    [rdi + rax + 0],   zmm0
    vmovupd    [rdi + rax + 64],  zmm24
    vmovupd    [rdi + rax + 128], zmm2
    vmovupd    [rdi + rax + 192], zmm25
    vmovupd    [rdi + rax + 256], zmm4
    vmovupd    [rdi + rax + 320], zmm26
    vmovupd    [rdi + rax + 384], zmm6
    vmovupd    [rdi + rax + 448], zmm27

    // Stage m = 1 + interleave & store across second half (zmm8..zmm15):
    vshuff64x2 zmm24, zmm8,  zmm9,  0x88
    vshuff64x2 zmm9,  zmm8,  zmm9,  0xDD
    vshuff64x2 zmm25, zmm10, zmm11, 0x88
    vshuff64x2 zmm11, zmm10, zmm11, 0xDD
    vshuff64x2 zmm26, zmm12, zmm13, 0x88
    vshuff64x2 zmm13, zmm12, zmm13, 0xDD
    vshuff64x2 zmm27, zmm14, zmm15, 0x88
    vshuff64x2 zmm15, zmm14, zmm15, 0xDD
    vmovupd    zmm28, [rsi + 8*rcx + 256]
    vmovupd    zmm29, [rsi + 8*rcx + 320]
    vmovupd    zmm30, [rsi + 8*rcx + 384]
    vmovupd    zmm31, [rsi + 8*rcx + 448]
    vshuff64x2 zmm28, zmm28, zmm28, 0xD8
    vshuff64x2 zmm29, zmm29, zmm29, 0xD8
    vshuff64x2 zmm30, zmm30, zmm30, 0xD8
    vshuff64x2 zmm31, zmm31, zmm31, 0xD8
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm24, zmm9, zmm16, zmm17, zmm25, zmm11, zmm18, zmm19, zmm26, zmm13, zmm20, zmm21, zmm27, zmm15, zmm22, zmm23

    vmovdqa64  zmm28, [rip + .Lconst_idx_pair_lo]
    vmovdqa64  zmm29, [rip + .Lconst_idx_pair_hi]
    vmovapd    zmm8,  zmm24
    vpermt2pd  zmm8,  zmm28, zmm9
    vpermt2pd  zmm24, zmm29, zmm9
    vmovapd    zmm10, zmm25
    vpermt2pd  zmm10, zmm28, zmm11
    vpermt2pd  zmm25, zmm29, zmm11
    vmovapd    zmm12, zmm26
    vpermt2pd  zmm12, zmm28, zmm13
    vpermt2pd  zmm26, zmm29, zmm13
    vmovapd    zmm14, zmm27
    vpermt2pd  zmm14, zmm28, zmm15
    vpermt2pd  zmm27, zmm29, zmm15
    vmovupd    [rdi + rax + 512], zmm8
    vmovupd    [rdi + rax + 576], zmm24
    vmovupd    [rdi + rax + 640], zmm10
    vmovupd    [rdi + rax + 704], zmm25
    vmovupd    [rdi + rax + 768], zmm12
    vmovupd    [rdi + rax + 832], zmm26
    vmovupd    [rdi + rax + 896], zmm14
    vmovupd    [rdi + rax + 960], zmm27

    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_m32_to_m1_loop
    jmp  .Lfftfwd_next_sub

    // 1b. Fused 5-stage Radix-32 (m = 16, 8, 4, 2, 1), 4-stage Radix-16, or 3-stage Radix-8 bottom pass!
.Lfftfwd_m16_m8_m4_m2_m1:
    xor  r10d, r10d                     // j = 0 .. r8 - 1 (32 complex = 512B per block)
.p2align 6
.Lfftfwd_m16_m8_m4_m2_m1_loop:
    mov  rax, r10
    shl  rax, 9                         // j * 512
    vmovupd  zmm0,  [rdi + rax + 0]     // [c0..c3]
    vmovupd  zmm1,  [rdi + rax + 64]    // [c4..c7]
    vmovupd  zmm2,  [rdi + rax + 128]   // [c8..c11]
    vmovupd  zmm3,  [rdi + rax + 192]   // [c12..c15]
    vmovupd  zmm4,  [rdi + rax + 256]   // [c16..c19]
    vmovupd  zmm5,  [rdi + rax + 320]   // [c20..c23]
    vmovupd  zmm24, [rdi + rax + 384]   // [c24..c27]
    vmovupd  zmm25, [rdi + rax + 448]   // [c28..c31]

    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m16 + j) * 16

    // Stage m = 16 across halves [0..15] and [16..31]:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIF4 zmm0, zmm4, zmm16, zmm17, zmm1, zmm5, zmm16, zmm17, zmm2, zmm24, zmm16, zmm17, zmm3, zmm25, zmm16, zmm17
    add  rcx, rcx                       // 2 * (k_m16 + j) * 16

    // Stage m = 8 across both 16-complex halves:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIF4 zmm0, zmm2, zmm16, zmm17, zmm1, zmm3, zmm16, zmm17, zmm4, zmm24, zmm18, zmm19, zmm5, zmm25, zmm18, zmm19

    // Stage m = 4 across all 4 quarters:
    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm22, [rsi + 2*rcx + 48]
    vbroadcastsd zmm23, [rsi + 2*rcx + 56]
    FFT_DIF4 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19, zmm4, zmm5, zmm20, zmm21, zmm24, zmm25, zmm22, zmm23

    // Stage m = 2 across all 8 eighths:
    vshuff64x2 zmm26, zmm0,  zmm1,  0x44
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xEE
    vshuff64x2 zmm27, zmm2,  zmm3,  0x44
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xEE
    vshuff64x2 zmm0,  zmm4,  zmm5,  0x44
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xEE
    vshuff64x2 zmm2,  zmm24, zmm25, 0x44
    vshuff64x2 zmm25, zmm24, zmm25, 0xEE
    vmovupd    zmm4,  [rsi + 4*rcx + 0]
    vmovupd    zmm24, [rsi + 4*rcx + 64]
    vshuff64x2 zmm28, zmm4,  zmm4,  0x50
    vshuff64x2 zmm29, zmm4,  zmm4,  0xFA
    vshuff64x2 zmm30, zmm24, zmm24, 0x50
    vshuff64x2 zmm31, zmm24, zmm24, 0xFA
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm26, zmm1, zmm16, zmm17, zmm27, zmm3, zmm18, zmm19, zmm0, zmm5, zmm20, zmm21, zmm2, zmm25, zmm22, zmm23

    // Stage m = 1 across all 16 pairs:
    vshuff64x2 zmm4,  zmm26, zmm1,  0x88
    vshuff64x2 zmm1,  zmm26, zmm1,  0xDD
    vshuff64x2 zmm24, zmm27, zmm3,  0x88
    vshuff64x2 zmm3,  zmm27, zmm3,  0xDD
    vshuff64x2 zmm26, zmm0,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm0,  zmm5,  0xDD
    vshuff64x2 zmm27, zmm2,  zmm25, 0x88
    vshuff64x2 zmm25, zmm2,  zmm25, 0xDD
    vmovupd    zmm28, [rsi + 8*rcx + 0]
    vmovupd    zmm29, [rsi + 8*rcx + 64]
    vmovupd    zmm30, [rsi + 8*rcx + 128]
    vmovupd    zmm31, [rsi + 8*rcx + 192]
    vshuff64x2 zmm28, zmm28, zmm28, 0xD8
    vshuff64x2 zmm29, zmm29, zmm29, 0xD8
    vshuff64x2 zmm30, zmm30, zmm30, 0xD8
    vshuff64x2 zmm31, zmm31, zmm31, 0xD8
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm4, zmm1, zmm16, zmm17, zmm24, zmm3, zmm18, zmm19, zmm26, zmm5, zmm20, zmm21, zmm27, zmm25, zmm22, zmm23

    vmovdqa64  zmm16, [rip + .Lconst_idx_pair_lo]
    vmovdqa64  zmm17, [rip + .Lconst_idx_pair_hi]
    vmovapd    zmm0,  zmm4
    vpermt2pd  zmm0,  zmm16, zmm1
    vpermt2pd  zmm4,  zmm17, zmm1
    vmovapd    zmm2,  zmm24
    vpermt2pd  zmm2,  zmm16, zmm3
    vpermt2pd  zmm24, zmm17, zmm3
    vmovapd    zmm18, zmm26
    vpermt2pd  zmm18, zmm16, zmm5
    vpermt2pd  zmm26, zmm17, zmm5
    vmovapd    zmm19, zmm27
    vpermt2pd  zmm19, zmm16, zmm25
    vpermt2pd  zmm27, zmm17, zmm25
    vmovupd  [rdi + rax + 0],   zmm0
    vmovupd  [rdi + rax + 64],  zmm4
    vmovupd  [rdi + rax + 128], zmm2
    vmovupd  [rdi + rax + 192], zmm24
    vmovupd  [rdi + rax + 256], zmm18
    vmovupd  [rdi + rax + 320], zmm26
    vmovupd  [rdi + rax + 384], zmm19
    vmovupd  [rdi + rax + 448], zmm27

    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_m16_m8_m4_m2_m1_loop
    jmp  .Lfftfwd_next_sub

.Lfftfwd_stage_check:
    cmp  r9,  8
    jb   .Lfftfwd_chk_m4

    xor  r10d, r10d                     // j = 0 .. r8 - 1 (16 complex = 256B per block)
    cmp  r8,   2
    jb   .Lfftfwd_m8_m4_m2_m1_vec

.p2align 6
.Lfftfwd_m8_m4_m2_m1_vec2:
    mov  rax, r10
    shl  rax, 8                         // j * 256
    vmovupd  zmm0,  [rdi + rax + 0]     // block j:   [c0..c3]
    vmovupd  zmm1,  [rdi + rax + 64]    // block j:   [c4..c7]
    vmovupd  zmm2,  [rdi + rax + 128]   // block j:   [c8..c11]
    vmovupd  zmm3,  [rdi + rax + 192]   // block j:   [c12..c15]
    vmovupd  zmm4,  [rdi + rax + 256]   // block j+1: [d0..d3]
    vmovupd  zmm5,  [rdi + rax + 320]   // block j+1: [d4..d7]
    vmovupd  zmm24, [rdi + rax + 384]   // block j+1: [d8..d11]
    vmovupd  zmm25, [rdi + rax + 448]   // block j+1: [d12..d15]

    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m8 + j) * 16

    // Stage m = 8 across blocks j and j+1:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIF4 zmm0, zmm2, zmm16, zmm17, zmm1, zmm3, zmm16, zmm17, zmm4, zmm24, zmm18, zmm19, zmm5, zmm25, zmm18, zmm19

    // Stage m = 4 across all 4 halves:
    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm22, [rsi + 2*rcx + 48]
    vbroadcastsd zmm23, [rsi + 2*rcx + 56]
    FFT_DIF4 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19, zmm4, zmm5, zmm20, zmm21, zmm24, zmm25, zmm22, zmm23

    // Stage m = 2 across all 8 quarters:
    vshuff64x2 zmm26, zmm0,  zmm1,  0x44
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xEE
    vshuff64x2 zmm27, zmm2,  zmm3,  0x44
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xEE
    vshuff64x2 zmm0,  zmm4,  zmm5,  0x44
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xEE
    vshuff64x2 zmm2,  zmm24, zmm25, 0x44
    vshuff64x2 zmm25, zmm24, zmm25, 0xEE
    vmovupd    zmm4,  [rsi + 4*rcx + 0]
    vmovupd    zmm24, [rsi + 4*rcx + 64]
    vshuff64x2 zmm28, zmm4,  zmm4,  0x50
    vshuff64x2 zmm29, zmm4,  zmm4,  0xFA
    vshuff64x2 zmm30, zmm24, zmm24, 0x50
    vshuff64x2 zmm31, zmm24, zmm24, 0xFA
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm26, zmm1, zmm16, zmm17, zmm27, zmm3, zmm18, zmm19, zmm0, zmm5, zmm20, zmm21, zmm2, zmm25, zmm22, zmm23

    // Stage m = 1 across all 16 pairs:
    vshuff64x2 zmm4,  zmm26, zmm1,  0x88
    vshuff64x2 zmm1,  zmm26, zmm1,  0xDD
    vshuff64x2 zmm24, zmm27, zmm3,  0x88
    vshuff64x2 zmm3,  zmm27, zmm3,  0xDD
    vshuff64x2 zmm26, zmm0,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm0,  zmm5,  0xDD
    vshuff64x2 zmm27, zmm2,  zmm25, 0x88
    vshuff64x2 zmm25, zmm2,  zmm25, 0xDD
    vmovupd    zmm28, [rsi + 8*rcx + 0]
    vmovupd    zmm29, [rsi + 8*rcx + 64]
    vmovupd    zmm30, [rsi + 8*rcx + 128]
    vmovupd    zmm31, [rsi + 8*rcx + 192]
    vshuff64x2 zmm28, zmm28, zmm28, 0xD8
    vshuff64x2 zmm29, zmm29, zmm29, 0xD8
    vshuff64x2 zmm30, zmm30, zmm30, 0xD8
    vshuff64x2 zmm31, zmm31, zmm31, 0xD8
    vmovddup   zmm16, zmm28
    vshufpd    zmm17, zmm28, zmm28, 0xFF
    vmovddup   zmm18, zmm29
    vshufpd    zmm19, zmm29, zmm29, 0xFF
    vmovddup   zmm20, zmm30
    vshufpd    zmm21, zmm30, zmm30, 0xFF
    vmovddup   zmm22, zmm31
    vshufpd    zmm23, zmm31, zmm31, 0xFF
    FFT_DIF4 zmm4, zmm1, zmm16, zmm17, zmm24, zmm3, zmm18, zmm19, zmm26, zmm5, zmm20, zmm21, zmm27, zmm25, zmm22, zmm23

    vmovdqa64  zmm16, [rip + .Lconst_idx_pair_lo]
    vmovdqa64  zmm17, [rip + .Lconst_idx_pair_hi]
    vmovapd    zmm0,  zmm4
    vpermt2pd  zmm0,  zmm16, zmm1
    vpermt2pd  zmm4,  zmm17, zmm1
    vmovapd    zmm2,  zmm24
    vpermt2pd  zmm2,  zmm16, zmm3
    vpermt2pd  zmm24, zmm17, zmm3
    vmovapd    zmm18, zmm26
    vpermt2pd  zmm18, zmm16, zmm5
    vpermt2pd  zmm26, zmm17, zmm5
    vmovapd    zmm19, zmm27
    vpermt2pd  zmm19, zmm16, zmm25
    vpermt2pd  zmm27, zmm17, zmm25
    vmovupd  [rdi + rax + 0],   zmm0
    vmovupd  [rdi + rax + 64],  zmm4
    vmovupd  [rdi + rax + 128], zmm2
    vmovupd  [rdi + rax + 192], zmm24
    vmovupd  [rdi + rax + 256], zmm18
    vmovupd  [rdi + rax + 320], zmm26
    vmovupd  [rdi + rax + 384], zmm19
    vmovupd  [rdi + rax + 448], zmm27

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftfwd_m8_m4_m2_m1_vec2
    jmp  .Lfftfwd_next_sub

.p2align 4
.Lfftfwd_m8_m4_m2_m1_vec:
    mov  rax, r10
    shl  rax, 8                         // j * 256
    vmovupd  zmm0, [rdi + rax + 0]      // [c0..c3]
    vmovupd  zmm1, [rdi + rax + 64]     // [c4..c7]
    vmovupd  zmm2, [rdi + rax + 128]    // [c8..c11]
    vmovupd  zmm3, [rdi + rax + 192]    // [c12..c15]

    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m8 + j) * 16

    // Stage m = 8:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIF2 zmm0, zmm2, zmm16, zmm17, zmm1, zmm3, zmm16, zmm17

    // Stage m = 4:
    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    FFT_DIF2 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19

    // Stage m = 2 across both 8-complex halves:
    vshuff64x2 zmm4,  zmm0,  zmm1,  0x44
    vshuff64x2 zmm5,  zmm0,  zmm1,  0xEE
    vshuff64x2 zmm24, zmm2,  zmm3,  0x44
    vshuff64x2 zmm25, zmm2,  zmm3,  0xEE
    vmovupd    zmm20, [rsi + 4*rcx]
    vshuff64x2 zmm21, zmm20, zmm20, 0x50
    vshuff64x2 zmm22, zmm20, zmm20, 0xFA
    vmovddup   zmm16, zmm21
    vshufpd    zmm17, zmm21, zmm21, 0xFF
    vmovddup   zmm18, zmm22
    vshufpd    zmm19, zmm22, zmm22, 0xFF
    FFT_DIF2 zmm4, zmm5, zmm16, zmm17, zmm24, zmm25, zmm18, zmm19

    // Stage m = 1 across all 8 pairs:
    vshuff64x2 zmm0,  zmm4,  zmm5,  0x88
    vshuff64x2 zmm1,  zmm4,  zmm5,  0xDD
    vshuff64x2 zmm2,  zmm24, zmm25, 0x88
    vshuff64x2 zmm3,  zmm24, zmm25, 0xDD
    vmovupd    zmm20, [rsi + 8*rcx + 0]
    vmovupd    zmm21, [rsi + 8*rcx + 64]
    vshuff64x2 zmm20, zmm20, zmm20, 0xD8
    vshuff64x2 zmm21, zmm21, zmm21, 0xD8
    vmovddup   zmm16, zmm20
    vshufpd    zmm17, zmm20, zmm20, 0xFF
    vmovddup   zmm18, zmm21
    vshufpd    zmm19, zmm21, zmm21, 0xFF
    FFT_DIF2 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19

    vshuff64x2 zmm4,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm5,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm24, zmm2,  zmm3,  0x88
    vshuff64x2 zmm25, zmm2,  zmm3,  0xDD
    vshuff64x2 zmm4,  zmm4,  zmm4,  0xD8
    vshuff64x2 zmm5,  zmm5,  zmm5,  0xD8
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vmovupd  [rdi + rax + 0],   zmm4
    vmovupd  [rdi + rax + 64],  zmm5
    vmovupd  [rdi + rax + 128], zmm24
    vmovupd  [rdi + rax + 192], zmm25

    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_m8_m4_m2_m1_vec
    jmp  .Lfftfwd_next_sub

.Lfftfwd_chk_m4:
    cmp  r9,  4
    jb   .Lfftfwd_m2_m1

    xor  r10d, r10d                     // j = 0 .. r8
    cmp  r8,  2
    jb   .Lfftfwd_m4_m2_m1_vec
    vmovdqa64 zmm26, [rip + .Lconst_idx_pair_lo]
    vmovdqa64 zmm27, [rip + .Lconst_idx_pair_hi]

.p2align 4
.Lfftfwd_m4_m2_m1_vec2:
    mov  rax, r10
    shl  rax, 7                         // j * 128
    vmovupd  zmm0, [rdi + rax + 0]      // block j:   [c0..c3]
    vmovupd  zmm1, [rdi + rax + 64]     // block j:   [c4..c7]
    vmovupd  zmm2, [rdi + rax + 128]    // block j+1: [d0..d3]
    vmovupd  zmm3, [rdi + rax + 192]    // block j+1: [d4..d7]

    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m4 + j) * 16

    // Stage m = 4 across blocks j and j+1:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIF2 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19

    // Stage m = 2 across all 4 quarters:
    vshuff64x2 zmm4,  zmm0,  zmm1,  0x44
    vshuff64x2 zmm5,  zmm0,  zmm1,  0xEE
    vshuff64x2 zmm24, zmm2,  zmm3,  0x44
    vshuff64x2 zmm25, zmm2,  zmm3,  0xEE
    vmovupd    zmm20, [rsi + 2*rcx]
    vshuff64x2 zmm21, zmm20, zmm20, 0x50
    vshuff64x2 zmm22, zmm20, zmm20, 0xFA
    vmovddup   zmm16, zmm21
    vshufpd    zmm17, zmm21, zmm21, 0xFF
    vmovddup   zmm18, zmm22
    vshufpd    zmm19, zmm22, zmm22, 0xFF
    FFT_DIF2 zmm4, zmm5, zmm16, zmm17, zmm24, zmm25, zmm18, zmm19

    // Stage m = 1 across all 8 pairs:
    vshuff64x2 zmm0,  zmm4,  zmm5,  0x88
    vshuff64x2 zmm1,  zmm4,  zmm5,  0xDD
    vshuff64x2 zmm2,  zmm24, zmm25, 0x88
    vshuff64x2 zmm3,  zmm24, zmm25, 0xDD
    vmovupd    zmm20, [rsi + 4*rcx + 0]
    vmovupd    zmm21, [rsi + 4*rcx + 64]
    vshuff64x2 zmm20, zmm20, zmm20, 0xD8
    vshuff64x2 zmm21, zmm21, zmm21, 0xD8
    vmovddup   zmm16, zmm20
    vshufpd    zmm17, zmm20, zmm20, 0xFF
    vmovddup   zmm18, zmm21
    vshufpd    zmm19, zmm21, zmm21, 0xFF
    FFT_DIF2 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19

    vmovapd   zmm4,  zmm0
    vpermt2pd zmm4,  zmm26, zmm1
    vpermt2pd zmm0,  zmm27, zmm1
    vmovapd   zmm24, zmm2
    vpermt2pd zmm24, zmm26, zmm3
    vpermt2pd zmm2,  zmm27, zmm3
    vmovupd  [rdi + rax + 0],   zmm4
    vmovupd  [rdi + rax + 64],  zmm0
    vmovupd  [rdi + rax + 128], zmm24
    vmovupd  [rdi + rax + 192], zmm2

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftfwd_m4_m2_m1_vec2
    jmp  .Lfftfwd_next_sub

.p2align 4
.Lfftfwd_m4_m2_m1_vec:
    mov  rax, r10
    shl  rax, 7                         // j * 128
    vmovupd  zmm0, [rdi + rax + 0]      // [c0, c1, c2, c3]
    vmovupd  zmm1, [rdi + rax + 64]     // [c4, c5, c6, c7]

    // Stage m = 4:
    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m4 + j) * 16
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vshufpd  zmm4, zmm1, zmm1, 0x55
    vmulpd   zmm4, zmm4, zmm17
    vfmaddsub231pd zmm4, zmm1, zmm16
    vsubpd   zmm1, zmm0, zmm4
    vaddpd   zmm0, zmm0, zmm4

    // Stage m = 2 across both 4-complex halves:
    vshuff64x2 zmm2,  zmm0, zmm1, 0x44
    vshuff64x2 zmm3,  zmm0, zmm1, 0xEE
    vmovupd    ymm5,  [rsi + 2*rcx]
    vshuff64x2 zmm5,  zmm5, zmm5, 0x50
    vmovddup   zmm16, zmm5
    vshufpd    zmm17, zmm5, zmm5, 0xFF
    vshufpd    zmm4,  zmm3, zmm3, 0x55
    vmulpd     zmm4,  zmm4, zmm17
    vfmaddsub231pd zmm4, zmm3, zmm16
    vaddpd     zmm0,  zmm2, zmm4
    vsubpd     zmm1,  zmm2, zmm4

    // Stage m = 1 across all 4 pairs:
    vshuff64x2 zmm2,  zmm0, zmm1, 0x88
    vshuff64x2 zmm3,  zmm0, zmm1, 0xDD
    vmovupd    zmm5,  [rsi + 4*rcx]
    vshuff64x2 zmm5,  zmm5, zmm5, 0xD8
    vmovddup   zmm16, zmm5
    vshufpd    zmm17, zmm5, zmm5, 0xFF
    vshufpd    zmm4,  zmm3, zmm3, 0x55
    vmulpd     zmm4,  zmm4, zmm17
    vfmaddsub231pd zmm4, zmm3, zmm16
    vaddpd     zmm0,  zmm2, zmm4
    vsubpd     zmm1,  zmm2, zmm4

    vshuff64x2 zmm2, zmm0, zmm1, 0x88
    vshuff64x2 zmm2, zmm2, zmm2, 0xD8
    vshuff64x2 zmm3, zmm0, zmm1, 0xDD
    vshuff64x2 zmm3, zmm3, zmm3, 0xD8
    vmovupd  [rdi + rax + 0],  zmm2
    vmovupd  [rdi + rax + 64], zmm3

    inc  r10
    cmp  r10, r8
    jb   .Lfftfwd_m4_m2_m1_vec
    jmp  .Lfftfwd_next_sub

    // 2. Full 512-bit ZMM fused pass for final stages m = 2 and m = 1 (8 complex / 2 groups per iter).
    // Here r8 == sub_n / 4 (groups), rbx == k_m2, 2 * rbx == k_m1.
.Lfftfwd_m2_m1:
    lea  r9,  [rbx + rbx]               // k_m1 = 2 * k_m2
    xor  r10d, r10d                     // g = 0
    cmp  r8,  2
    jb   .Lfftfwd_m2_m1_tail1

.p2align 4
.Lfftfwd_m2_m1_vec2:
    mov  rax, r10
    shl  rax, 6
    vmovupd  zmm0, [rdi + rax + 0]      // [c0, c1, c2, c3]
    vmovupd  zmm1, [rdi + rax + 64]     // [c4, c5, c6, c7]

    // Stage m = 2 across 2 groups: u = [c0, c1, c4, c5], x = [c2, c3, c6, c7]
    vshuff64x2 zmm2, zmm0, zmm1, 0x44
    vshuff64x2 zmm3, zmm0, zmm1, 0xEE
    lea  rcx, [rbx + r10]
    shl  rcx, 4
    vmovupd    ymm5,  [rsi + rcx]       // [wg0, wg1]
    vshuff64x2 zmm5,  zmm5, zmm5, 0x50  // [wg0, wg0, wg1, wg1]
    vmovddup   zmm16, zmm5
    vshufpd    zmm17, zmm5, zmm5, 0xFF
    vshufpd    zmm4,  zmm3, zmm3, 0x55
    vmulpd     zmm4,  zmm4, zmm17
    vfmaddsub231pd zmm4, zmm3, zmm16
    vaddpd     zmm0,  zmm2, zmm4        // [c0', c1', c4', c5']
    vsubpd     zmm1,  zmm2, zmm4        // [c2', c3', c6', c7']

    // Stage m = 1 across 2 groups: u = [c0', c4', c2', c6'], x = [c1', c5', c3', c7']
    vshuff64x2 zmm2, zmm0, zmm1, 0x88
    vshuff64x2 zmm3, zmm0, zmm1, 0xDD
    lea  rcx, [r10 + r10]
    add  rcx, r9
    shl  rcx, 4
    vmovupd    zmm5,  [rsi + rcx]       // [w0, w1, w2, w3]
    vshuff64x2 zmm5,  zmm5, zmm5, 0xD8  // [w0, w2, w1, w3]
    vmovddup   zmm16, zmm5
    vshufpd    zmm17, zmm5, zmm5, 0xFF
    vshufpd    zmm4,  zmm3, zmm3, 0x55
    vmulpd     zmm4,  zmm4, zmm17
    vfmaddsub231pd zmm4, zmm3, zmm16
    vaddpd     zmm0,  zmm2, zmm4        // [c0'', c4'', c2'', c6'']
    vsubpd     zmm1,  zmm2, zmm4        // [c1'', c5'', c3'', c7'']

    vshuff64x2 zmm2, zmm0, zmm1, 0x88   // [c0'', c2'', c1'', c3'']
    vshuff64x2 zmm2, zmm2, zmm2, 0xD8   // [c0'', c1'', c2'', c3'']
    vshuff64x2 zmm3, zmm0, zmm1, 0xDD   // [c4'', c6'', c5'', c7'']
    vshuff64x2 zmm3, zmm3, zmm3, 0xD8   // [c4'', c5'', c6'', c7'']
    vmovupd  [rdi + rax + 0],  zmm2
    vmovupd  [rdi + rax + 64], zmm3

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftfwd_m2_m1_vec2
    jmp  .Lfftfwd_next_sub

.Lfftfwd_m2_m1_tail1:
    // Single group fallback only when orig_n == 4 (r8 == 1, r10 == 0):
    vmovupd  zmm0, [rdi]
    vextractf64x4 ymm1, zmm0, 1
    mov  rcx, rbx
    shl  rcx, 4
    vbroadcastsd ymm16, [rsi + rcx + 0]
    vbroadcastsd ymm17, [rsi + rcx + 8]
    vshufpd  ymm2, ymm1, ymm1, 0x05
    vmulpd   ymm2, ymm2, ymm17
    vfmaddsub231pd ymm2, ymm1, ymm16
    vaddpd   ymm3, ymm0, ymm2
    vsubpd   ymm4, ymm0, ymm2

    mov  rcx, r9
    shl  rcx, 4
    vmovupd  ymm5,  [rsi + rcx]
    vmovddup ymm16, ymm5
    vshufpd  ymm17, ymm5, ymm5, 0x0F
    vshuff64x2 ymm0, ymm3, ymm4, 0x00
    vshuff64x2 ymm1, ymm3, ymm4, 0x03
    vshufpd  ymm2, ymm1, ymm1, 0x05
    vmulpd   ymm2, ymm2, ymm17
    vfmaddsub231pd ymm2, ymm1, ymm16
    vaddpd   ymm3, ymm0, ymm2
    vsubpd   ymm4, ymm0, ymm2
    vshuff64x2 ymm0, ymm3, ymm4, 0x00
    vshuff64x2 ymm1, ymm3, ymm4, 0x03
    vinsertf64x4 zmm0, zmm0, ymm1, 1
    vmovupd  [rdi], zmm0

.Lfftfwd_next_sub:
    mov  rax, [rsp + 24]
    inc  rax
    cmp  rax, [rsp + 16]
    jae  .Lfftfwd_done
    mov  [rsp + 24], rax
    jmp  .Lfftfwd_sub_loop

.Lfftfwd_n2:
    vmovupd  xmm0,  [rdi + 0]
    vmovupd  xmm1,  [rdi + 16]
    vmovddup xmm16, [rsi + 16]
    vmovddup xmm17, [rsi + 24]
    vshufpd  xmm2,  xmm1, xmm1, 0x01
    vmulpd   xmm2,  xmm2, xmm17
    vfmaddsub231pd xmm2, xmm1, xmm16
    vaddpd   xmm3,  xmm0, xmm2
    vsubpd   xmm4,  xmm0, xmm2
    vmovupd  [rdi + 0],  xmm3
    vmovupd  [rdi + 16], xmm4

.Lfftfwd_done:
    VEC_LEAVE_FFT64

// Fused 6-stage Radix-64 DIT bottom body (m = 1, 2, 4, 8, 16, 32) on 64 complex points in zmm0..zmm15.
// Inputs: rdi = base buf, rsi = inv_twiddles, rbx = k_m32, r10 = block index j; preserves zmm22 = 1.0 / orig_n!
.macro FFT_INV_BOT6_BODY
    mov  rax, r10
    shl  rax, 10                        // j * 1024
    lea  rcx, [rbx + r10]
    shl  rcx, 6                         // 4 * (k_m32 + j) * 16 = k_m8 * 16

    // First half (32 complex = zmm0..zmm7): stages m = 1, 2, 4
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm2,  [rdi + rax + 128]
    vmovupd  zmm3,  [rdi + rax + 192]
    vmovupd  zmm4,  [rdi + rax + 256]
    vmovupd  zmm5,  [rdi + rax + 320]
    vmovupd  zmm6,  [rdi + rax + 384]
    vmovupd  zmm7,  [rdi + rax + 448]

    vshuff64x2 zmm25, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vmovapd    zmm0,  zmm25
    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vmovapd    zmm2,  zmm26
    vshuff64x2 zmm27, zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovapd    zmm4,  zmm27
    vshuff64x2 zmm28, zmm6,  zmm7,  0x88
    vshuff64x2 zmm7,  zmm6,  zmm7,  0xDD
    vmovapd    zmm6,  zmm28
    vmovupd    zmm16, [rsi + 8*rcx + 0]
    vmovupd    zmm18, [rsi + 8*rcx + 64]
    vmovupd    zmm20, [rsi + 8*rcx + 128]
    vmovupd    zmm23, [rsi + 8*rcx + 192]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm24, zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm0, zmm1, zmm17, zmm16, zmm2, zmm3, zmm19, zmm18, zmm4, zmm5, zmm21, zmm20, zmm6, zmm7, zmm24, zmm23

    vshuff64x2 zmm25, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vmovapd    zmm0,  zmm25
    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vmovapd    zmm2,  zmm26
    vshuff64x2 zmm27, zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovapd    zmm4,  zmm27
    vshuff64x2 zmm28, zmm6,  zmm7,  0x88
    vshuff64x2 zmm7,  zmm6,  zmm7,  0xDD
    vmovapd    zmm6,  zmm28
    vmovupd    zmm25, [rsi + 4*rcx + 0]
    vmovupd    zmm26, [rsi + 4*rcx + 64]
    vshuff64x2 zmm16, zmm25, zmm25, 0x44
    vshuff64x2 zmm18, zmm25, zmm25, 0xEE
    vshuff64x2 zmm20, zmm26, zmm26, 0x44
    vshuff64x2 zmm23, zmm26, zmm26, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm24, zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm0, zmm1, zmm17, zmm16, zmm2, zmm3, zmm19, zmm18, zmm4, zmm5, zmm21, zmm20, zmm6, zmm7, zmm24, zmm23
    vshuff64x2 zmm25, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vmovapd    zmm0,  zmm25
    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vmovapd    zmm2,  zmm26
    vshuff64x2 zmm27, zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovapd    zmm4,  zmm27
    vshuff64x2 zmm28, zmm6,  zmm7,  0x88
    vshuff64x2 zmm7,  zmm6,  zmm7,  0xDD
    vmovapd    zmm6,  zmm28

    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm23, [rsi + 2*rcx + 48]
    vbroadcastsd zmm24, [rsi + 2*rcx + 56]
    FFT_DIT4 zmm0, zmm1, zmm16, zmm17, zmm2, zmm3, zmm18, zmm19, zmm4, zmm5, zmm20, zmm21, zmm6, zmm7, zmm23, zmm24

    // Second half (32 complex = zmm8..zmm15): stages m = 1, 2, 4
    vmovupd  zmm8,  [rdi + rax + 512]
    vmovupd  zmm9,  [rdi + rax + 576]
    vmovupd  zmm10, [rdi + rax + 640]
    vmovupd  zmm11, [rdi + rax + 704]
    vmovupd  zmm12, [rdi + rax + 768]
    vmovupd  zmm13, [rdi + rax + 832]
    vmovupd  zmm14, [rdi + rax + 896]
    vmovupd  zmm15, [rdi + rax + 960]

    vshuff64x2 zmm25, zmm8,  zmm9,  0x88
    vshuff64x2 zmm9,  zmm8,  zmm9,  0xDD
    vmovapd    zmm8,  zmm25
    vshuff64x2 zmm26, zmm10, zmm11, 0x88
    vshuff64x2 zmm11, zmm10, zmm11, 0xDD
    vmovapd    zmm10, zmm26
    vshuff64x2 zmm27, zmm12, zmm13, 0x88
    vshuff64x2 zmm13, zmm12, zmm13, 0xDD
    vmovapd    zmm12, zmm27
    vshuff64x2 zmm28, zmm14, zmm15, 0x88
    vshuff64x2 zmm15, zmm14, zmm15, 0xDD
    vmovapd    zmm14, zmm28
    vmovupd    zmm16, [rsi + 8*rcx + 256]
    vmovupd    zmm18, [rsi + 8*rcx + 320]
    vmovupd    zmm20, [rsi + 8*rcx + 384]
    vmovupd    zmm23, [rsi + 8*rcx + 448]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm24, zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm8, zmm9, zmm17, zmm16, zmm10, zmm11, zmm19, zmm18, zmm12, zmm13, zmm21, zmm20, zmm14, zmm15, zmm24, zmm23

    vshuff64x2 zmm25, zmm8,  zmm9,  0x88
    vshuff64x2 zmm9,  zmm8,  zmm9,  0xDD
    vmovapd    zmm8,  zmm25
    vshuff64x2 zmm26, zmm10, zmm11, 0x88
    vshuff64x2 zmm11, zmm10, zmm11, 0xDD
    vmovapd    zmm10, zmm26
    vshuff64x2 zmm27, zmm12, zmm13, 0x88
    vshuff64x2 zmm13, zmm12, zmm13, 0xDD
    vmovapd    zmm12, zmm27
    vshuff64x2 zmm28, zmm14, zmm15, 0x88
    vshuff64x2 zmm15, zmm14, zmm15, 0xDD
    vmovapd    zmm14, zmm28
    vmovupd    zmm25, [rsi + 4*rcx + 128]
    vmovupd    zmm26, [rsi + 4*rcx + 192]
    vshuff64x2 zmm16, zmm25, zmm25, 0x44
    vshuff64x2 zmm18, zmm25, zmm25, 0xEE
    vshuff64x2 zmm20, zmm26, zmm26, 0x44
    vshuff64x2 zmm23, zmm26, zmm26, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm24, zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm8, zmm9, zmm17, zmm16, zmm10, zmm11, zmm19, zmm18, zmm12, zmm13, zmm21, zmm20, zmm14, zmm15, zmm24, zmm23
    vshuff64x2 zmm25, zmm8,  zmm9,  0x88
    vshuff64x2 zmm9,  zmm8,  zmm9,  0xDD
    vmovapd    zmm8,  zmm25
    vshuff64x2 zmm26, zmm10, zmm11, 0x88
    vshuff64x2 zmm11, zmm10, zmm11, 0xDD
    vmovapd    zmm10, zmm26
    vshuff64x2 zmm27, zmm12, zmm13, 0x88
    vshuff64x2 zmm13, zmm12, zmm13, 0xDD
    vmovapd    zmm12, zmm27
    vshuff64x2 zmm28, zmm14, zmm15, 0x88
    vshuff64x2 zmm15, zmm14, zmm15, 0xDD
    vmovapd    zmm14, zmm28

    vbroadcastsd zmm16, [rsi + 2*rcx + 64]
    vbroadcastsd zmm17, [rsi + 2*rcx + 72]
    vbroadcastsd zmm18, [rsi + 2*rcx + 80]
    vbroadcastsd zmm19, [rsi + 2*rcx + 88]
    vbroadcastsd zmm20, [rsi + 2*rcx + 96]
    vbroadcastsd zmm21, [rsi + 2*rcx + 104]
    vbroadcastsd zmm23, [rsi + 2*rcx + 112]
    vbroadcastsd zmm24, [rsi + 2*rcx + 120]
    FFT_DIT4 zmm8, zmm9, zmm16, zmm17, zmm10, zmm11, zmm18, zmm19, zmm12, zmm13, zmm20, zmm21, zmm14, zmm15, zmm23, zmm24

    // Stage m = 8 across all 4 16-complex quarters:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    vbroadcastsd zmm20, [rsi + rcx + 32]
    vbroadcastsd zmm21, [rsi + rcx + 40]
    vbroadcastsd zmm23, [rsi + rcx + 48]
    vbroadcastsd zmm24, [rsi + rcx + 56]
    FFT_DIT4 zmm0, zmm2,  zmm16, zmm17, zmm1, zmm3,  zmm16, zmm17, zmm4,  zmm6,  zmm18, zmm19, zmm5,  zmm7,  zmm18, zmm19
    FFT_DIT4 zmm8, zmm10, zmm20, zmm21, zmm9, zmm11, zmm20, zmm21, zmm12, zmm14, zmm23, zmm24, zmm13, zmm15, zmm23, zmm24

    // Stage m = 16 across halves [0..15]/[16..31] and [32..47]/[48..63]:
    shr  rcx, 1
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT4 zmm0, zmm4,  zmm16, zmm17, zmm1, zmm5,  zmm16, zmm17, zmm2,  zmm6,  zmm16, zmm17, zmm3,  zmm7,  zmm16, zmm17
    FFT_DIT4 zmm8, zmm12, zmm18, zmm19, zmm9, zmm13, zmm18, zmm19, zmm10, zmm14, zmm18, zmm19, zmm11, zmm15, zmm18, zmm19

    // Stage m = 32 across the 64-complex block:
    shr  rcx, 1
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIT4 zmm0, zmm8,  zmm16, zmm17, zmm1, zmm9,  zmm16, zmm17, zmm2, zmm10, zmm16, zmm17, zmm3, zmm11, zmm16, zmm17
    FFT_DIT4 zmm4, zmm12, zmm16, zmm17, zmm5, zmm13, zmm16, zmm17, zmm6, zmm14, zmm16, zmm17, zmm7, zmm15, zmm16, zmm17
.endm

// [8] fft_inv(buf: rdi, inv_twiddles: rsi, n_complex: rdx, l1_sub_n: rcx)
LOCAL_FN supi_k_fft_inv
    VEC_ENTER_FFT64
    cmp  rdx, 1
    jbe  .Lfftinv_done
    cmp  rdx, 2
    je   .Lfftinv_n2

    mov  r11, rcx                       // preserve l1_sub_n across zmm22 exponent setup

    // Precompute exact reciprocal 1.0 / n_complex in zmm22 via power-of-two IEEE-754 exponent!
    tzcnt rcx, rdx
    mov   eax, 1023
    sub   eax, ecx
    shl   rax, 52
    vmovq xmm22, rax
    vbroadcastsd zmm22, xmm22

    mov  [rsp + 0], rdi                 // orig_buf
    mov  [rsp + 8], rdx                 // orig_n
    cmp  r11, rdx
    jae  .Lfftinv_single_blk
    mov  eax, 64
    cmp  r11, 64
    cmovb r11, rax
    lzcnt rax, r11
    mov  ecx, 63
    sub  ecx, eax
    mov  eax, 1
    shl  rax, cl                        // sub_cap = largest power of two >= 64 and <= l1_sub_n
    cmp  rdx, rax
    jbe  .Lfftinv_single_blk
    cmp  ecx, 10
    jne  .Lfftinv_large
    tzcnt r8, rdx
    test r8d, 1
    jz   .Lfftinv_large
    dec  ecx
    shr  rax, 1                         // sub_cap = 512 (2 L1 passes + pure R4 top passes for odd log2(n)!)
    jmp  .Lfftinv_large

.Lfftinv_single_blk:
    cmp  rdx, 4
    je   .Lfftinv_m1_m2_n4

    tzcnt rax, rdx
    test  eax, 1
    jnz   .Lfftinv_m1_m2_m4_small

    mov   ecx, eax
    and   ecx, 3
    cmp   ecx, 2
    je    .Lfftinv_m1248_16_32_small

    // Fused 4-stage Radix-16 DIT bottom pass (m = 1, 2, 4, 8 in registers) for orig_n = 16, 256:
    mov  r8,  rdx
    shr  r8,  4                         // blocks = orig_n / 16
    mov  rbx, r8                        // k_m8 = orig_n / 16
    xor  r10d, r10d                     // j = 0
    cmp  r8,  1
    je   .Lfftinv_m1_m2_m4_m8_vec

.p2align 4
.Lfftinv_m1_m2_m4_m8_vec2:
    mov  rax, r10
    shl  rax, 8                         // j * 256
    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m8 + j) * 16
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]
    vmovupd  zmm4,  [rdi + rax + 256]
    vmovupd  zmm5,  [rdi + rax + 320]
    vmovupd  zmm26, [rdi + rax + 384]
    vmovupd  zmm27, [rdi + rax + 448]

    // Stage m = 1 across all 16 pairs (preserving zmm22 = 1.0 / orig_n):
    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm1,  zmm24, zmm25, 0xDD
    vshuff64x2 zmm24, zmm4,  zmm5,  0x88
    vshuff64x2 zmm25, zmm4,  zmm5,  0xDD
    vshuff64x2 zmm4,  zmm26, zmm27, 0x88
    vshuff64x2 zmm5,  zmm26, zmm27, 0xDD
    vmovupd    zmm16, [rsi + 8*rcx + 0]
    vmovupd    zmm18, [rsi + 8*rcx + 64]
    vmovupd    zmm20, [rsi + 8*rcx + 128]
    vmovupd    zmm26, [rsi + 8*rcx + 192]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm27, zmm26
    vshufpd    zmm26, zmm26, zmm26, 0xFF
    FFT_DIT4 zmm2, zmm3, zmm17, zmm16, zmm0, zmm1, zmm19, zmm18, zmm24, zmm25, zmm21, zmm20, zmm4, zmm5, zmm27, zmm26

    // Stage m = 2 across all 8 quarters:
    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm27, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm25, zmm24, zmm25, 0xDD
    vshuff64x2 zmm2,  zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovupd    zmm4,  [rsi + 4*rcx + 0]
    vmovupd    zmm24, [rsi + 4*rcx + 64]
    vshuff64x2 zmm16, zmm4,  zmm4,  0x44
    vshuff64x2 zmm18, zmm4,  zmm4,  0xEE
    vshuff64x2 zmm20, zmm24, zmm24, 0x44
    vshuff64x2 zmm23, zmm24, zmm24, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm4,  zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm26, zmm3, zmm17, zmm16, zmm27, zmm1, zmm19, zmm18, zmm0, zmm25, zmm21, zmm20, zmm2, zmm5, zmm4, zmm23
    vshuff64x2 zmm4,  zmm26, zmm3,  0x88
    vshuff64x2 zmm3,  zmm26, zmm3,  0xDD
    vshuff64x2 zmm24, zmm27, zmm1,  0x88
    vshuff64x2 zmm1,  zmm27, zmm1,  0xDD
    vshuff64x2 zmm26, zmm0,  zmm25, 0x88
    vshuff64x2 zmm25, zmm0,  zmm25, 0xDD
    vshuff64x2 zmm27, zmm2,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm2,  zmm5,  0xDD

    // Stage m = 4 across all 4 halves:
    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm0,  [rsi + 2*rcx + 48]
    vbroadcastsd zmm2,  [rsi + 2*rcx + 56]
    FFT_DIT4 zmm4, zmm3, zmm16, zmm17, zmm24, zmm1, zmm18, zmm19, zmm26, zmm25, zmm20, zmm21, zmm27, zmm5, zmm0, zmm2

    // Stage m = 8 across blocks j and j+1:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT4 zmm4, zmm24, zmm16, zmm17, zmm3, zmm1, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19, zmm25, zmm5, zmm18, zmm19

    vmovupd  [rdi + rax + 0],   zmm4
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm24
    vmovupd  [rdi + rax + 192], zmm1
    vmovupd  [rdi + rax + 256], zmm26
    vmovupd  [rdi + rax + 320], zmm25
    vmovupd  [rdi + rax + 384], zmm27
    vmovupd  [rdi + rax + 448], zmm5

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftinv_m1_m2_m4_m8_vec2
    jmp  .Lfftinv_m1248_after

.p2align 4
.Lfftinv_m1_m2_m4_m8_vec:
    mov  rax, r10
    shl  rax, 8                         // j * 256
    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m8 + j) * 16
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]

    // Stage m = 1 across all 8 pairs:
    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm26, zmm24, zmm25, 0x88
    vshuff64x2 zmm27, zmm24, zmm25, 0xDD
    vmovupd    zmm16, [rsi + 8*rcx + 0]
    vmovupd    zmm18, [rsi + 8*rcx + 64]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    FFT_DIT2 zmm2, zmm3, zmm17, zmm16, zmm26, zmm27, zmm19, zmm18

    // Stage m = 2 across all 4 quarters:
    vshuff64x2 zmm0,  zmm2,  zmm3,  0x88
    vshuff64x2 zmm1,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm24, zmm26, zmm27, 0x88
    vshuff64x2 zmm25, zmm26, zmm27, 0xDD
    vmovupd    zmm20, [rsi + 4*rcx]
    vshuff64x2 zmm16, zmm20, zmm20, 0x44
    vshuff64x2 zmm18, zmm20, zmm20, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    FFT_DIT2 zmm0, zmm1, zmm17, zmm16, zmm24, zmm25, zmm19, zmm18
    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm26, zmm24, zmm25, 0x88
    vshuff64x2 zmm27, zmm24, zmm25, 0xDD

    // Stage m = 4 across both 8-complex halves:
    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    FFT_DIT2 zmm2, zmm3, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19

    // Stage m = 8 across the 16-complex block:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIT2 zmm2, zmm26, zmm16, zmm17, zmm3, zmm27, zmm16, zmm17

    cmp  r8, 1
    je   .Lfftinv_m1248_n16
    vmovupd  [rdi + rax + 0],   zmm2
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm26
    vmovupd  [rdi + rax + 192], zmm27

    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_m1_m2_m4_m8_vec

.Lfftinv_m1248_after:
    mov  r9,  16                        // m = 16
    mov  r8,  rdx
    shr  r8,  8                         // b_local = orig_n / 256
    mov  rbx, r8                        // k_base = b_local
    mov  [rsp + 32], rdx                // limit_n = orig_n
    mov  qword ptr [rsp + 40], 1        // is_small = 1
    jmp  .Lfftinv_r16_check

.Lfftinv_m1248_n16:
    vmulpd   zmm2,  zmm2,  zmm22
    vmulpd   zmm3,  zmm3,  zmm22
    vmulpd   zmm26, zmm26, zmm22
    vmulpd   zmm27, zmm27, zmm22
    vmovupd  [rdi + 0],   zmm2
    vmovupd  [rdi + 64],  zmm3
    vmovupd  [rdi + 128], zmm26
    vmovupd  [rdi + 192], zmm27
    jmp  .Lfftinv_done

.Lfftinv_m1248_16_32_small:
    // Fused 6-stage Radix-64 DIT bottom pass (m = 1..32 in registers) for orig_n = 64, 1024:
    // cuts n = 64 to 1 pass and n = 1024 to 2 passes!
    mov  r8,  rdx
    shr  r8,  6                         // blocks = orig_n / 64
    mov  rbx, r8                        // k_m32 = orig_n / 64
    xor  r10d, r10d                     // j = 0
.p2align 6
.Lfftinv_m1248_16_32_small_lp:
    FFT_INV_BOT6_BODY
    cmp  r8,  1
    je   .Lfftinv_m1248_16_32_n64
    vmovupd  [rdi + rax + 0],   zmm0
    vmovupd  [rdi + rax + 64],  zmm1
    vmovupd  [rdi + rax + 128], zmm2
    vmovupd  [rdi + rax + 192], zmm3
    vmovupd  [rdi + rax + 256], zmm4
    vmovupd  [rdi + rax + 320], zmm5
    vmovupd  [rdi + rax + 384], zmm6
    vmovupd  [rdi + rax + 448], zmm7
    vmovupd  [rdi + rax + 512], zmm8
    vmovupd  [rdi + rax + 576], zmm9
    vmovupd  [rdi + rax + 640], zmm10
    vmovupd  [rdi + rax + 704], zmm11
    vmovupd  [rdi + rax + 768], zmm12
    vmovupd  [rdi + rax + 832], zmm13
    vmovupd  [rdi + rax + 896], zmm14
    vmovupd  [rdi + rax + 960], zmm15
    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_m1248_16_32_small_lp

    mov  r9,  64                        // m = 64
    mov  r8,  rdx
    shr  r8,  10                        // b_local = orig_n / 1024
    mov  rbx, r8                        // k_base = b_local
    mov  [rsp + 32], rdx                // limit_n = orig_n
    mov  qword ptr [rsp + 40], 1        // is_small = 1
    jmp  .Lfftinv_r16_check

.Lfftinv_m1248_16_32_n64:
    vmulpd   zmm0,  zmm0,  zmm22
    vmulpd   zmm1,  zmm1,  zmm22
    vmulpd   zmm2,  zmm2,  zmm22
    vmulpd   zmm3,  zmm3,  zmm22
    vmulpd   zmm4,  zmm4,  zmm22
    vmulpd   zmm5,  zmm5,  zmm22
    vmulpd   zmm6,  zmm6,  zmm22
    vmulpd   zmm7,  zmm7,  zmm22
    vmulpd   zmm8,  zmm8,  zmm22
    vmulpd   zmm9,  zmm9,  zmm22
    vmulpd   zmm10, zmm10, zmm22
    vmulpd   zmm11, zmm11, zmm22
    vmulpd   zmm12, zmm12, zmm22
    vmulpd   zmm13, zmm13, zmm22
    vmulpd   zmm14, zmm14, zmm22
    vmulpd   zmm15, zmm15, zmm22
    vmovupd  [rdi + 0],   zmm0
    vmovupd  [rdi + 64],  zmm1
    vmovupd  [rdi + 128], zmm2
    vmovupd  [rdi + 192], zmm3
    vmovupd  [rdi + 256], zmm4
    vmovupd  [rdi + 320], zmm5
    vmovupd  [rdi + 384], zmm6
    vmovupd  [rdi + 448], zmm7
    vmovupd  [rdi + 512], zmm8
    vmovupd  [rdi + 576], zmm9
    vmovupd  [rdi + 640], zmm10
    vmovupd  [rdi + 704], zmm11
    vmovupd  [rdi + 768], zmm12
    vmovupd  [rdi + 832], zmm13
    vmovupd  [rdi + 896], zmm14
    vmovupd  [rdi + 960], zmm15
    jmp  .Lfftinv_done

.Lfftinv_m1_m2_m4_small:
    mov  ecx, eax
    and  ecx, 3
    cmp  ecx, 1
    jne  .Lfftinv_m124_only_small

    // Fused 5-stage Radix-32 DIT bottom pass (m = 1, 2, 4, 8, 16 in registers) for orig_n = 32, 512:
    // cuts n = 32 to 1 pass and n = 512 to 2 passes!
    mov  r8,  rdx
    shr  r8,  5                         // blocks = orig_n / 32
    mov  rbx, r8                        // k_m16 = orig_n / 32
    xor  r10d, r10d                     // j = 0
.p2align 6
.Lfftinv_m1248_16_small_lp:
    mov  rax, r10
    shl  rax, 9                         // j * 512
    lea  rcx, [rbx + r10]
    shl  rcx, 5                         // 2 * (k_m16 + j) * 16
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]
    vmovupd  zmm4,  [rdi + rax + 256]
    vmovupd  zmm5,  [rdi + rax + 320]
    vmovupd  zmm26, [rdi + rax + 384]
    vmovupd  zmm27, [rdi + rax + 448]

    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm1,  zmm24, zmm25, 0xDD
    vshuff64x2 zmm24, zmm4,  zmm5,  0x88
    vshuff64x2 zmm25, zmm4,  zmm5,  0xDD
    vshuff64x2 zmm4,  zmm26, zmm27, 0x88
    vshuff64x2 zmm5,  zmm26, zmm27, 0xDD
    vmovupd    zmm16, [rsi + 8*rcx + 0]
    vmovupd    zmm18, [rsi + 8*rcx + 64]
    vmovupd    zmm20, [rsi + 8*rcx + 128]
    vmovupd    zmm26, [rsi + 8*rcx + 192]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm27, zmm26
    vshufpd    zmm26, zmm26, zmm26, 0xFF
    FFT_DIT4 zmm2, zmm3, zmm17, zmm16, zmm0, zmm1, zmm19, zmm18, zmm24, zmm25, zmm21, zmm20, zmm4, zmm5, zmm27, zmm26

    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm27, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm25, zmm24, zmm25, 0xDD
    vshuff64x2 zmm2,  zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovupd    zmm4,  [rsi + 4*rcx + 0]
    vmovupd    zmm24, [rsi + 4*rcx + 64]
    vshuff64x2 zmm16, zmm4,  zmm4,  0x44
    vshuff64x2 zmm18, zmm4,  zmm4,  0xEE
    vshuff64x2 zmm20, zmm24, zmm24, 0x44
    vshuff64x2 zmm23, zmm24, zmm24, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm4,  zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm26, zmm3, zmm17, zmm16, zmm27, zmm1, zmm19, zmm18, zmm0, zmm25, zmm21, zmm20, zmm2, zmm5, zmm4, zmm23
    vshuff64x2 zmm4,  zmm26, zmm3,  0x88
    vshuff64x2 zmm3,  zmm26, zmm3,  0xDD
    vshuff64x2 zmm24, zmm27, zmm1,  0x88
    vshuff64x2 zmm1,  zmm27, zmm1,  0xDD
    vshuff64x2 zmm26, zmm0,  zmm25, 0x88
    vshuff64x2 zmm25, zmm0,  zmm25, 0xDD
    vshuff64x2 zmm27, zmm2,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm2,  zmm5,  0xDD

    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm0,  [rsi + 2*rcx + 48]
    vbroadcastsd zmm2,  [rsi + 2*rcx + 56]
    FFT_DIT4 zmm4, zmm3, zmm16, zmm17, zmm24, zmm1, zmm18, zmm19, zmm26, zmm25, zmm20, zmm21, zmm27, zmm5, zmm0, zmm2

    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT4 zmm4, zmm24, zmm16, zmm17, zmm3, zmm1, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19, zmm25, zmm5, zmm18, zmm19

    shr  rcx, 1                         // (k_m16 + j) * 16
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIT4 zmm4, zmm26, zmm16, zmm17, zmm3, zmm25, zmm16, zmm17, zmm24, zmm27, zmm16, zmm17, zmm1, zmm5, zmm16, zmm17

    cmp  r8,  1
    je   .Lfftinv_m1248_16_n32
    vmovupd  [rdi + rax + 0],   zmm4
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm24
    vmovupd  [rdi + rax + 192], zmm1
    vmovupd  [rdi + rax + 256], zmm26
    vmovupd  [rdi + rax + 320], zmm25
    vmovupd  [rdi + rax + 384], zmm27
    vmovupd  [rdi + rax + 448], zmm5

    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_m1248_16_small_lp

    mov  r9,  32                        // m = 32
    mov  r8,  rdx
    shr  r8,  9                         // b_local = orig_n / 512
    mov  rbx, r8                        // k_base = b_local
    mov  [rsp + 32], rdx                // limit_n = orig_n
    mov  qword ptr [rsp + 40], 1        // is_small = 1
    jmp  .Lfftinv_r16_check

.Lfftinv_m1248_16_n32:
    vmulpd   zmm4,  zmm4,  zmm22
    vmulpd   zmm3,  zmm3,  zmm22
    vmulpd   zmm24, zmm24, zmm22
    vmulpd   zmm1,  zmm1,  zmm22
    vmulpd   zmm26, zmm26, zmm22
    vmulpd   zmm25, zmm25, zmm22
    vmulpd   zmm27, zmm27, zmm22
    vmulpd   zmm5,  zmm5,  zmm22
    vmovupd  [rdi + 0],   zmm4
    vmovupd  [rdi + 64],  zmm3
    vmovupd  [rdi + 128], zmm24
    vmovupd  [rdi + 192], zmm1
    vmovupd  [rdi + 256], zmm26
    vmovupd  [rdi + 320], zmm25
    vmovupd  [rdi + 384], zmm27
    vmovupd  [rdi + 448], zmm5
    jmp  .Lfftinv_done

.Lfftinv_m124_only_small:
    // Fused 3-stage Radix-8 DIT bottom pass (m = 1, 2, 4 in registers) for orig_n = 8, 128:
    mov  r8,  rdx
    shr  r8,  3                         // blocks = orig_n / 8
    mov  rbx, r8                        // k_m4 = orig_n / 8
    xor  r10d, r10d                     // j = 0
    cmp  r8,  1
    je   .Lfftinv_m1_m2_m4_vec

.p2align 4
.Lfftinv_m1_m2_m4_vec2:
    mov  rax, r10
    shl  rax, 7                         // j * 128
    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m4 + j) * 16
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]

    // Stage m = 1 across all 8 pairs:
    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm26, zmm24, zmm25, 0x88
    vshuff64x2 zmm27, zmm24, zmm25, 0xDD
    vmovupd    zmm16, [rsi + 4*rcx + 0]
    vmovupd    zmm18, [rsi + 4*rcx + 64]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    FFT_DIT2 zmm2, zmm3, zmm17, zmm16, zmm26, zmm27, zmm19, zmm18

    // Stage m = 2 across all 4 quarters:
    vshuff64x2 zmm0,  zmm2,  zmm3,  0x88
    vshuff64x2 zmm1,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm24, zmm26, zmm27, 0x88
    vshuff64x2 zmm25, zmm26, zmm27, 0xDD
    vmovupd    zmm20, [rsi + 2*rcx]
    vshuff64x2 zmm16, zmm20, zmm20, 0x44
    vshuff64x2 zmm18, zmm20, zmm20, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    FFT_DIT2 zmm0, zmm1, zmm17, zmm16, zmm24, zmm25, zmm19, zmm18
    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm26, zmm24, zmm25, 0x88
    vshuff64x2 zmm27, zmm24, zmm25, 0xDD

    // Stage m = 4 across blocks j and j+1:
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT2 zmm2, zmm3, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19

    vmovupd  [rdi + rax + 0],   zmm2
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm26
    vmovupd  [rdi + rax + 192], zmm27

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftinv_m1_m2_m4_vec2
    jmp  .Lfftinv_m1_m2_m4_after

.p2align 4
.Lfftinv_m1_m2_m4_vec:
    mov  rax, r10
    shl  rax, 7                         // j * 128
    lea  rcx, [rbx + r10]
    shl  rcx, 4                         // (k_m4 + j) * 16
    vmovupd  zmm0, [rdi + rax + 0]
    vmovupd  zmm1, [rdi + rax + 64]

    // Stage m = 1:
    vshuff64x2 zmm2,  zmm0, zmm1, 0x88
    vshuff64x2 zmm3,  zmm0, zmm1, 0xDD
    vaddpd     zmm4,  zmm2, zmm3
    vsubpd     zmm5,  zmm2, zmm3
    vmovupd    zmm1,  [rsi + 4*rcx]
    vmovddup   zmm16, zmm1
    vshufpd    zmm17, zmm1, zmm1, 0xFF
    vshufpd    zmm2,  zmm5, zmm5, 0x55
    vmulpd     zmm2,  zmm2, zmm17
    vfmaddsub231pd zmm2, zmm5, zmm16

    // Stage m = 2:
    vshuff64x2 zmm0,  zmm4, zmm2, 0x88
    vshuff64x2 zmm1,  zmm4, zmm2, 0xDD
    vaddpd     zmm3,  zmm0, zmm1
    vsubpd     zmm4,  zmm0, zmm1
    vmovupd    ymm5,  [rsi + 2*rcx]
    vshuff64x2 zmm5,  zmm5, zmm5, 0x44
    vmovddup   zmm16, zmm5
    vshufpd    zmm17, zmm5, zmm5, 0xFF
    vshufpd    zmm2,  zmm4, zmm4, 0x55
    vmulpd     zmm2,  zmm2, zmm17
    vfmaddsub231pd zmm2, zmm4, zmm16
    vshuff64x2 zmm0,  zmm3, zmm2, 0x88
    vshuff64x2 zmm1,  zmm3, zmm2, 0xDD

    // Stage m = 4:
    vaddpd     zmm3,  zmm0, zmm1
    vsubpd     zmm4,  zmm0, zmm1
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vshufpd    zmm2,  zmm4, zmm4, 0x55
    vmulpd     zmm2,  zmm2, zmm17
    vfmaddsub231pd zmm2, zmm4, zmm16

    cmp  r8,  1
    je   .Lfftinv_m124_n8
    vmovupd  [rdi + rax + 0],  zmm3
    vmovupd  [rdi + rax + 64], zmm2
    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_m1_m2_m4_vec

.Lfftinv_m1_m2_m4_after:
    mov  r9,  8                         // m = 8
    mov  r8,  rdx
    shr  r8,  7                         // b_local = orig_n / 128
    mov  rbx, r8                        // k_base = b_local
    mov  [rsp + 32], rdx                // limit_n = orig_n
    mov  qword ptr [rsp + 40], 1        // is_small = 1
    jmp  .Lfftinv_r16_check

.Lfftinv_m124_n8:
    vmulpd   zmm3, zmm3, zmm22
    vmulpd   zmm2, zmm2, zmm22
    vmovupd  [rdi + 0],  zmm3
    vmovupd  [rdi + 64], zmm2
    jmp  .Lfftinv_done

.Lfftinv_m1_m2_n4:
    // n_complex == 4 (1 group, fused 1/4 scaling):
    vmovupd  zmm0, [rdi]
    vextractf64x4 ymm1, zmm0, 1
    vshuff64x2 ymm2, ymm0, ymm1, 0x00
    vshuff64x2 ymm3, ymm0, ymm1, 0x03
    vaddpd   ymm4, ymm2, ymm3
    vsubpd   ymm5, ymm2, ymm3
    vmovupd  ymm1,  [rsi + 32]
    vmovddup ymm16, ymm1
    vshufpd  ymm17, ymm1, ymm1, 0x0F
    vshufpd  ymm2,  ymm5, ymm5, 0x05
    vmulpd   ymm2,  ymm2, ymm17
    vfmaddsub231pd ymm2, ymm5, ymm16
    vshuff64x2 ymm0, ymm4, ymm2, 0x00
    vshuff64x2 ymm1, ymm4, ymm2, 0x03
    vaddpd   ymm3, ymm0, ymm1
    vsubpd   ymm4, ymm0, ymm1
    vbroadcastsd ymm16, [rsi + 16]
    vbroadcastsd ymm17, [rsi + 24]
    vshufpd  ymm2, ymm4, ymm4, 0x05
    vmulpd   ymm2, ymm2, ymm17
    vfmaddsub231pd ymm2, ymm4, ymm16
    vinsertf64x4 zmm0, zmm3, ymm2, 1
    vmulpd   zmm0, zmm0, zmm22
    vmovupd  [rdi], zmm0
    jmp  .Lfftinv_done

    // Large n_complex > sub_cap: execute bottom stages inside L1-sized sub_cap sub-blocks!
.Lfftinv_large:
    mov  [rsp + 56], rax                // sub_cap
    mov  rax, rdx
    shr  rax, cl                        // num_subs = orig_n / sub_cap
    mov  [rsp + 16], rax
    mov  qword ptr [rsp + 24], 0        // sb = 0

.Lfftinv_sub_loop:
    mov  rax, [rsp + 24]                // sb
    mov  rcx, [rsp + 16]                // num_subs
    mov  rdi, [rsp + 0]
    mov  rdx, [rsp + 56]                // sub_cap
    mov  r11, rax
    imul r11, rdx
    shl  r11, 4                         // sb * sub_cap * 16
    add  rdi, r11                       // sub_buf
    lea  r15, [rcx + rax]               // s_idx = num_subs + sb
    mov  [rsp + 48], r15                // save s_idx

    tzcnt rcx, rdx                      // ks = log2(sub_cap) >= 6
    test  ecx, 1
    jnz   .Lfftinv_sub_odd_ks

    mov   eax, ecx
    and   eax, 3
    cmp   eax, 2
    je    .Lfftinv_sub_m1248_16_32

    // 1a. log2(sub_cap) == 8 (sub_cap == 256): 2x-unrolled 4-stage Radix-16 DIT bottom pass (m = 1..8) inside sub_buf!
    mov  r8,  rdx
    shr  r8,  4                         // blocks = sub_cap / 16 (>= 4, even)
    sub  ecx, 4
    mov  rbx, r15
    shl  rbx, cl                        // k_m8 = s_idx << (ks - 4)
    xor  r10d, r10d
.p2align 6
.Lfftinv_sub_m1248_vec2:
    mov  rax, r10
    shl  rax, 8
    lea  rcx, [rbx + r10]
    shl  rcx, 4
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]
    vmovupd  zmm4,  [rdi + rax + 256]
    vmovupd  zmm5,  [rdi + rax + 320]
    vmovupd  zmm26, [rdi + rax + 384]
    vmovupd  zmm27, [rdi + rax + 448]

    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm1,  zmm24, zmm25, 0xDD
    vshuff64x2 zmm24, zmm4,  zmm5,  0x88
    vshuff64x2 zmm25, zmm4,  zmm5,  0xDD
    vshuff64x2 zmm4,  zmm26, zmm27, 0x88
    vshuff64x2 zmm5,  zmm26, zmm27, 0xDD
    vmovupd    zmm16, [rsi + 8*rcx + 0]
    vmovupd    zmm18, [rsi + 8*rcx + 64]
    vmovupd    zmm20, [rsi + 8*rcx + 128]
    vmovupd    zmm26, [rsi + 8*rcx + 192]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm27, zmm26
    vshufpd    zmm26, zmm26, zmm26, 0xFF
    FFT_DIT4 zmm2, zmm3, zmm17, zmm16, zmm0, zmm1, zmm19, zmm18, zmm24, zmm25, zmm21, zmm20, zmm4, zmm5, zmm27, zmm26

    vshuff64x2 zmm26, zmm2,  zmm3,  0x88
    vshuff64x2 zmm3,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm27, zmm0,  zmm1,  0x88
    vshuff64x2 zmm1,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm0,  zmm24, zmm25, 0x88
    vshuff64x2 zmm25, zmm24, zmm25, 0xDD
    vshuff64x2 zmm2,  zmm4,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm4,  zmm5,  0xDD
    vmovupd    zmm4,  [rsi + 4*rcx + 0]
    vmovupd    zmm24, [rsi + 4*rcx + 64]
    vshuff64x2 zmm16, zmm4,  zmm4,  0x44
    vshuff64x2 zmm18, zmm4,  zmm4,  0xEE
    vshuff64x2 zmm20, zmm24, zmm24, 0x44
    vshuff64x2 zmm23, zmm24, zmm24, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    vmovddup   zmm21, zmm20
    vshufpd    zmm20, zmm20, zmm20, 0xFF
    vmovddup   zmm4,  zmm23
    vshufpd    zmm23, zmm23, zmm23, 0xFF
    FFT_DIT4 zmm26, zmm3, zmm17, zmm16, zmm27, zmm1, zmm19, zmm18, zmm0, zmm25, zmm21, zmm20, zmm2, zmm5, zmm4, zmm23
    vshuff64x2 zmm4,  zmm26, zmm3,  0x88
    vshuff64x2 zmm3,  zmm26, zmm3,  0xDD
    vshuff64x2 zmm24, zmm27, zmm1,  0x88
    vshuff64x2 zmm1,  zmm27, zmm1,  0xDD
    vshuff64x2 zmm26, zmm0,  zmm25, 0x88
    vshuff64x2 zmm25, zmm0,  zmm25, 0xDD
    vshuff64x2 zmm27, zmm2,  zmm5,  0x88
    vshuff64x2 zmm5,  zmm2,  zmm5,  0xDD

    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm0,  [rsi + 2*rcx + 48]
    vbroadcastsd zmm2,  [rsi + 2*rcx + 56]
    FFT_DIT4 zmm4, zmm3, zmm16, zmm17, zmm24, zmm1, zmm18, zmm19, zmm26, zmm25, zmm20, zmm21, zmm27, zmm5, zmm0, zmm2

    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT4 zmm4, zmm24, zmm16, zmm17, zmm3, zmm1, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19, zmm25, zmm5, zmm18, zmm19

    vmovupd  [rdi + rax + 0],   zmm4
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm24
    vmovupd  [rdi + rax + 192], zmm1
    vmovupd  [rdi + rax + 256], zmm26
    vmovupd  [rdi + rax + 320], zmm25
    vmovupd  [rdi + rax + 384], zmm27
    vmovupd  [rdi + rax + 448], zmm5

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftinv_sub_m1248_vec2

    mov  rdx, [rsp + 56]                // sub_cap
    mov  r15, [rsp + 48]                // s_idx
    mov  r9,  16                        // m = 16
    mov  qword ptr [rsp + 40], 0        // is_small = 0
    cmp  rdx, 64
    je   .Lfftinv_sub_r4_last
    mov  r8,  rdx
    shr  r8,  8                         // b_local = sub_cap / 256
    tzcnt rcx, rdx
    sub  ecx, 8
    mov  rbx, r15
    shl  rbx, cl                        // k_base = s_idx << (ks - 8)
    mov  rax, rdx
    shr  rax, 2
    test ecx, 3
    cmovz rax, rdx
    mov  [rsp + 32], rax                // limit_n
    jmp  .Lfftinv_r16_check

    // 1a-bot6. log2(sub_cap) in {6, 10} (sub_cap = 64, 1024): 6-stage Radix-64 DIT bottom pass (m = 1..32)!
.Lfftinv_sub_m1248_16_32:
    mov  r8,  rdx
    shr  r8,  6                         // blocks = sub_cap / 64
    sub  ecx, 6
    mov  rbx, r15
    shl  rbx, cl                        // k_m32 = s_idx << (ks - 6)
    xor  r10d, r10d
.p2align 6
.Lfftinv_sub_m1248_16_32_lp:
    FFT_INV_BOT6_BODY
    vmovupd  [rdi + rax + 0],   zmm0
    vmovupd  [rdi + rax + 64],  zmm1
    vmovupd  [rdi + rax + 128], zmm2
    vmovupd  [rdi + rax + 192], zmm3
    vmovupd  [rdi + rax + 256], zmm4
    vmovupd  [rdi + rax + 320], zmm5
    vmovupd  [rdi + rax + 384], zmm6
    vmovupd  [rdi + rax + 448], zmm7
    vmovupd  [rdi + rax + 512], zmm8
    vmovupd  [rdi + rax + 576], zmm9
    vmovupd  [rdi + rax + 640], zmm10
    vmovupd  [rdi + rax + 704], zmm11
    vmovupd  [rdi + rax + 768], zmm12
    vmovupd  [rdi + rax + 832], zmm13
    vmovupd  [rdi + rax + 896], zmm14
    vmovupd  [rdi + rax + 960], zmm15
    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_sub_m1248_16_32_lp

    mov  rdx, [rsp + 56]                // sub_cap
    cmp  rdx, 64
    je   .Lfftinv_sub_next
    mov  r15, [rsp + 48]                // s_idx
    mov  r9,  64                        // m = 64
    mov  r8,  rdx
    shr  r8,  10                        // b_local = sub_cap / 1024
    tzcnt rcx, rdx
    sub  ecx, 10
    mov  rbx, r15
    shl  rbx, cl                        // k_base = s_idx << (ks - 10)
    mov  [rsp + 32], rdx                // limit_n = sub_cap (1024)
    mov  qword ptr [rsp + 40], 0        // is_small = 0
    jmp  .Lfftinv_r16_check

    // 1b. Odd log2(sub_cap) >= 7: 5-stage Radix-32 (sub_cap == 512) or 3-stage Radix-8 (sub_cap == 128) DIT bottom pass!
.Lfftinv_sub_odd_ks:
    mov  eax, ecx
    and  eax, 3
    cmp  eax, 1
    jne  .Lfftinv_sub_odd_ks_m124

    mov  r8,  rdx
    shr  r8,  5                         // blocks = sub_cap / 32
    sub  ecx, 5
    mov  rbx, r15
    shl  rbx, cl                        // k_m16 = s_idx << (ks - 5)
    xor  r10d, r10d
.p2align 4
.Lfftinv_sub_m1248_16_lp:
    mov  rax, r10
    shl  rax, 9
    lea  rcx, [rbx + r10]
    shl  rcx, 5
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]
    vmovupd  zmm4,  [rdi + rax + 256]
    vmovupd  zmm5,  [rdi + rax + 320]
    vmovupd  zmm26, [rdi + rax + 384]
    vmovupd  zmm27, [rdi + rax + 448]

    FFT_INV_BOT_STG12

    vbroadcastsd zmm16, [rsi + 2*rcx + 0]
    vbroadcastsd zmm17, [rsi + 2*rcx + 8]
    vbroadcastsd zmm18, [rsi + 2*rcx + 16]
    vbroadcastsd zmm19, [rsi + 2*rcx + 24]
    vbroadcastsd zmm20, [rsi + 2*rcx + 32]
    vbroadcastsd zmm21, [rsi + 2*rcx + 40]
    vbroadcastsd zmm0,  [rsi + 2*rcx + 48]
    vbroadcastsd zmm2,  [rsi + 2*rcx + 56]
    FFT_DIT4 zmm4, zmm3, zmm16, zmm17, zmm24, zmm1, zmm18, zmm19, zmm26, zmm25, zmm20, zmm21, zmm27, zmm5, zmm0, zmm2

    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT4 zmm4, zmm24, zmm16, zmm17, zmm3, zmm1, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19, zmm25, zmm5, zmm18, zmm19

    shr  rcx, 1
    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    FFT_DIT4 zmm4, zmm26, zmm16, zmm17, zmm3, zmm25, zmm16, zmm17, zmm24, zmm27, zmm16, zmm17, zmm1, zmm5, zmm16, zmm17

    vmovupd  [rdi + rax + 0],   zmm4
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm24
    vmovupd  [rdi + rax + 192], zmm1
    vmovupd  [rdi + rax + 256], zmm26
    vmovupd  [rdi + rax + 320], zmm25
    vmovupd  [rdi + rax + 384], zmm27
    vmovupd  [rdi + rax + 448], zmm5

    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_sub_m1248_16_lp

    mov  rdx, [rsp + 56]                // sub_cap
    mov  r15, [rsp + 48]                // s_idx
    mov  r9,  32                        // m = 32
    mov  r8,  rdx
    shr  r8,  9                         // b_local = sub_cap / 512
    tzcnt rcx, rdx
    sub  ecx, 9
    mov  rbx, r15
    shl  rbx, cl                        // k_base = s_idx << (ks - 9)
    mov  rax, rdx
    shr  rax, 2
    test ecx, 3
    cmovz rax, rdx
    mov  [rsp + 32], rax                // limit_n
    mov  qword ptr [rsp + 40], 0        // is_small = 0
    jmp  .Lfftinv_r16_check

.Lfftinv_sub_odd_ks_m124:
    mov  r8,  rdx
    shr  r8,  3                         // blocks = sub_cap / 8 (>= 16, even)
    sub  ecx, 3
    mov  rbx, r15
    shl  rbx, cl                        // k_m4 = s_idx << (ks - 3)
    xor  r10d, r10d
.p2align 4
.Lfftinv_sub_m124_vec2:
    mov  rax, r10
    shl  rax, 7
    lea  rcx, [rbx + r10]
    shl  rcx, 4
    vmovupd  zmm0,  [rdi + rax + 0]
    vmovupd  zmm1,  [rdi + rax + 64]
    vmovupd  zmm24, [rdi + rax + 128]
    vmovupd  zmm25, [rdi + rax + 192]

    vshuff64x2 zmm2,  zmm0,  zmm1,  0x88
    vshuff64x2 zmm3,  zmm0,  zmm1,  0xDD
    vshuff64x2 zmm26, zmm24, zmm25, 0x88
    vshuff64x2 zmm27, zmm24, zmm25, 0xDD
    vmovupd    zmm16, [rsi + 4*rcx + 0]
    vmovupd    zmm18, [rsi + 4*rcx + 64]
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    FFT_DIT2 zmm2, zmm3, zmm17, zmm16, zmm26, zmm27, zmm19, zmm18

    vshuff64x2 zmm0,  zmm2,  zmm3,  0x88
    vshuff64x2 zmm1,  zmm2,  zmm3,  0xDD
    vshuff64x2 zmm24, zmm26, zmm27, 0x88
    vshuff64x2 zmm25, zmm26, zmm27, 0xDD
    vmovupd    zmm20, [rsi + 2*rcx]
    vshuff64x2 zmm16, zmm20, zmm20, 0x44
    vshuff64x2 zmm18, zmm20, zmm20, 0xEE
    vmovddup   zmm17, zmm16
    vshufpd    zmm16, zmm16, zmm16, 0xFF
    vmovddup   zmm19, zmm18
    vshufpd    zmm18, zmm18, zmm18, 0xFF
    FFT_DIT2 zmm0, zmm1, zmm17, zmm16, zmm24, zmm25, zmm19, zmm18
    vshuff64x2 zmm2,  zmm0, zmm1, 0x88
    vshuff64x2 zmm3,  zmm0, zmm1, 0xDD
    vshuff64x2 zmm26, zmm24, zmm25, 0x88
    vshuff64x2 zmm27, zmm24, zmm25, 0xDD

    vbroadcastsd zmm16, [rsi + rcx + 0]
    vbroadcastsd zmm17, [rsi + rcx + 8]
    vbroadcastsd zmm18, [rsi + rcx + 16]
    vbroadcastsd zmm19, [rsi + rcx + 24]
    FFT_DIT2 zmm2, zmm3, zmm16, zmm17, zmm26, zmm27, zmm18, zmm19

    vmovupd  [rdi + rax + 0],   zmm2
    vmovupd  [rdi + rax + 64],  zmm3
    vmovupd  [rdi + rax + 128], zmm26
    vmovupd  [rdi + rax + 192], zmm27

    add  r10, 2
    cmp  r10, r8
    jb   .Lfftinv_sub_m124_vec2

    mov  rdx, [rsp + 56]                // sub_cap
    mov  r15, [rsp + 48]                // s_idx
    mov  r9,  8                         // m = 8
    mov  r8,  rdx
    shr  r8,  7                         // b_local = sub_cap / 128
    tzcnt rcx, rdx
    sub  ecx, 7
    mov  rbx, r15
    shl  rbx, cl                        // k_base = s_idx << (ks - 7)
    mov  rax, rdx
    shr  rax, 2
    test ecx, 3
    cmovz rax, rdx
    mov  [rsp + 32], rax                // limit_n
    mov  qword ptr [rsp + 40], 0        // is_small = 0

.Lfftinv_r16_check:
    mov  rax, r9
    shl  rax, 4                         // 16 * m
    cmp  rax, [rsp + 32]
    ja   .Lfftinv_r16_done

    mov  r11, r9
    shl  r11, 4                         // ms_bytes = m * 16
    xor  r10d, r10d                     // j = 0

.Lfftinv_r16_block:
    lea  rax, [rbx + r10]
    cmp  rax, 1
    je   .Lfftinv_r16_block_j0
    shl  rax, 4
    vbroadcastsd zmm16, [rsi + rax + 0] // stg4 (8*m): wr0
    vbroadcastsd zmm17, [rsi + rax + 8] // stg4 (8*m): wi0
    add  rax, rax
    vbroadcastsd zmm18, [rsi + rax + 0] // stg3 (4*m): wr10
    vbroadcastsd zmm19, [rsi + rax + 8] // stg3 (4*m): wi10
    vbroadcastsd zmm20, [rsi + rax + 16]// stg3 (4*m): wr11
    vbroadcastsd zmm21, [rsi + rax + 24]// stg3 (4*m): wi11
    add  rax, rax
    lea  r13, [rsi + rax]               // &inv_tw[4 * k0] (stg2: 2*m, preserving zmm22 = 1/orig_n)
    vbroadcastsd zmm30, [r13 + 0]
    vbroadcastsd zmm31, [r13 + 8]
    vbroadcastsd zmm23, [r13 + 16]
    vbroadcastsd zmm24, [r13 + 24]
    vbroadcastsd zmm25, [r13 + 32]
    vbroadcastsd zmm26, [r13 + 40]
    add  rax, rax
    lea  rdx, [rsi + rax]               // &inv_tw[8 * k0] (stg1: 1*m)

    mov  rcx, r10
    imul rcx, r11
    shl  rcx, 4                         // j * 16 * ms_bytes
    lea  r12, [rdi + rcx]               // s0
    mov  r14, r9                        // count = m (multiple of 4)
    lea  rax, [r11 + 2*r11]             // 3 * ms_bytes
    jmp  .Lfftinv_r16_vec

.Lfftinv_r16_block_j0:
    // k0 == 1 (preserving zmm22 = 1.0 / orig_n!):
    vmovapd zmm21, [rip + .Lconst_fft_neg_re]
    lea  r13, [rsi + 64]                // &inv_tw[4] (stg2: inv_tw[4]=(1,0), inv_tw[5]=(0,+1)!)
    vbroadcastsd zmm16, [r13 + 32]      // inv_tw[6].re
    vbroadcastsd zmm17, [r13 + 40]      // inv_tw[6].im
    vbroadcastsd zmm18, [r13 + 48]      // inv_tw[7].re
    vbroadcastsd zmm19, [r13 + 56]      // inv_tw[7].im
    lea  rdx, [rsi + 128]               // &inv_tw[8] (stg1: inv_tw[8]=(1,0), inv_tw[9]=(0,+1)!)
    vbroadcastsd zmm20, [rdx + 64]      // inv_tw[12].re
    vbroadcastsd zmm23, [rdx + 72]      // inv_tw[12].im
    vbroadcastsd zmm30, [rdx + 80]      // inv_tw[13].re
    vbroadcastsd zmm31, [rdx + 88]      // inv_tw[13].im
    mov  r12, rdi                       // s0 (j == 0)
    mov  r14, r9                        // count = m
    lea  rax, [r11 + 2*r11]             // 3 * ms_bytes

.p2align 4
.Lfftinv_r16_vec_j0:
    vmovupd zmm0,  [r12]
    vmovupd zmm1,  [r12 + r11]
    vmovupd zmm2,  [r12 + 2*r11]
    vmovupd zmm3,  [r12 + rax]
    lea  rcx, [r12 + 4*r11]
    vmovupd zmm4,  [rcx]
    vmovupd zmm5,  [rcx + r11]
    vmovupd zmm6,  [rcx + 2*r11]
    vmovupd zmm7,  [rcx + rax]
    lea  rcx, [r12 + 8*r11]
    vmovupd zmm8,  [rcx]
    vmovupd zmm9,  [rcx + r11]
    vmovupd zmm10, [rcx + 2*r11]
    vmovupd zmm11, [rcx + rax]
    lea  rcx, [rcx + 4*r11]
    vmovupd zmm12, [rcx]
    vmovupd zmm13, [rcx + r11]
    vmovupd zmm14, [rcx + 2*r11]
    vmovupd zmm15, [rcx + rax]

    // Stage 1 (k0 == 1: inv_tw[8] = (1, 0), inv_tw[9] = (0, +1))
    vsubpd  zmm28, zmm0, zmm1
    vsubpd  zmm29, zmm2, zmm3
    vaddpd  zmm0,  zmm0, zmm1
    vaddpd  zmm2,  zmm2, zmm3
    vmovapd zmm1,  zmm28
    vshufpd zmm3,  zmm29, zmm29, 0x55
    vxorpd  zmm3,  zmm3,  zmm21

    FFT_DIT2_MEM zmm4,  zmm5,  rdx+32, rdx+40,  zmm6,  zmm7,  rdx+48,  rdx+56
    FFT_DIT2     zmm8,  zmm9,  zmm20,  zmm23,   zmm10, zmm11, zmm30,   zmm31
    FFT_DIT2_MEM zmm12, zmm13, rdx+96, rdx+104, zmm14, zmm15, rdx+112, rdx+120

    // Stage 2 (k0 == 1: inv_tw[4] = (1, 0), inv_tw[5] = (0, +1))
    vsubpd  zmm28, zmm0, zmm2
    vsubpd  zmm29, zmm1, zmm3
    vaddpd  zmm0,  zmm0, zmm2
    vaddpd  zmm1,  zmm1, zmm3
    vmovapd zmm2,  zmm28
    vmovapd zmm3,  zmm29
    vsubpd  zmm28, zmm4, zmm6
    vsubpd  zmm29, zmm5, zmm7
    vaddpd  zmm4,  zmm4, zmm6
    vaddpd  zmm5,  zmm5, zmm7
    vshufpd zmm6,  zmm28, zmm28, 0x55
    vshufpd zmm7,  zmm29, zmm29, 0x55
    vxorpd  zmm6,  zmm6,  zmm21
    vxorpd  zmm7,  zmm7,  zmm21
    FFT_DIT2 zmm8,  zmm10, zmm16, zmm17, zmm9,  zmm11, zmm16, zmm17
    FFT_DIT2 zmm12, zmm14, zmm18, zmm19, zmm13, zmm15, zmm18, zmm19
    jmp  .Lfftinv_r16_stg34_j0

.p2align 4
.Lfftinv_r16_vec:
    vmovupd zmm0,  [r12]
    vmovupd zmm1,  [r12 + r11]
    vmovupd zmm2,  [r12 + 2*r11]
    vmovupd zmm3,  [r12 + rax]
    lea  rcx, [r12 + 4*r11]
    vmovupd zmm4,  [rcx]
    vmovupd zmm5,  [rcx + r11]
    vmovupd zmm6,  [rcx + 2*r11]
    vmovupd zmm7,  [rcx + rax]
    lea  rcx, [r12 + 8*r11]
    vmovupd zmm8,  [rcx]
    vmovupd zmm9,  [rcx + r11]
    vmovupd zmm10, [rcx + 2*r11]
    vmovupd zmm11, [rcx + rax]
    lea  rcx, [rcx + 4*r11]
    vmovupd zmm12, [rcx]
    vmovupd zmm13, [rcx + r11]
    vmovupd zmm14, [rcx + 2*r11]
    vmovupd zmm15, [rcx + rax]

    // Stage 1 (stride 1: 1*m)
    FFT_DIT2_MEM zmm0,  zmm1,  rdx+0,  rdx+8,   zmm2,  zmm3,  rdx+16,  rdx+24
    FFT_DIT2_MEM zmm4,  zmm5,  rdx+32, rdx+40,  zmm6,  zmm7,  rdx+48,  rdx+56
    FFT_DIT2_MEM zmm8,  zmm9,  rdx+64, rdx+72,  zmm10, zmm11, rdx+80,  rdx+88
    FFT_DIT2_MEM zmm12, zmm13, rdx+96, rdx+104, zmm14, zmm15, rdx+112, rdx+120

    // Stage 2 (stride 2: 2*m)
    FFT_DIT2     zmm0,  zmm2,  zmm30, zmm31, zmm1,  zmm3,  zmm30, zmm31
    FFT_DIT2     zmm4,  zmm6,  zmm23, zmm24, zmm5,  zmm7,  zmm23, zmm24
    FFT_DIT2     zmm8,  zmm10, zmm25, zmm26, zmm9,  zmm11, zmm25, zmm26
    FFT_DIT2_MEM zmm12, zmm14, r13+48, r13+56, zmm13, zmm15, r13+48, r13+56

    // Stage 3 (stride 4: 4*m)
    lea  rcx, [rbx + r10]
    cmp  rcx, 1
    je   .Lfftinv_r16_stg34_j0
    FFT_DIT2 zmm0, zmm4,  zmm18, zmm19, zmm1, zmm5,  zmm18, zmm19
    FFT_DIT2 zmm2, zmm6,  zmm18, zmm19, zmm3, zmm7,  zmm18, zmm19
    FFT_DIT2 zmm8, zmm12, zmm20, zmm21, zmm9, zmm13, zmm20, zmm21
    FFT_DIT2 zmm10, zmm14, zmm20, zmm21, zmm11, zmm15, zmm20, zmm21

    // Stage 4 (stride 8: 8*m)
    FFT_DIT2 zmm0, zmm8,  zmm16, zmm17, zmm1, zmm9,  zmm16, zmm17
    FFT_DIT2 zmm2, zmm10, zmm16, zmm17, zmm3, zmm11, zmm16, zmm17
    FFT_DIT2 zmm4, zmm12, zmm16, zmm17, zmm5, zmm13, zmm16, zmm17
    FFT_DIT2 zmm6, zmm14, zmm16, zmm17, zmm7, zmm15, zmm16, zmm17
    jmp  .Lfftinv_r16_chk_scale

.Lfftinv_r16_stg34_j0:
    // Stage 3 (k0 == 1: inv_tw[2] = (1, 0), inv_tw[3] = (0, +1))
    vmovapd zmm28, [rip + .Lconst_fft_neg_re]
    vsubpd  zmm24, zmm0, zmm4
    vsubpd  zmm25, zmm1, zmm5
    vaddpd  zmm0,  zmm0, zmm4
    vaddpd  zmm1,  zmm1, zmm5
    vmovapd zmm4,  zmm24
    vmovapd zmm5,  zmm25
    vsubpd  zmm24, zmm2, zmm6
    vsubpd  zmm25, zmm3, zmm7
    vaddpd  zmm2,  zmm2, zmm6
    vaddpd  zmm3,  zmm3, zmm7
    vmovapd zmm6,  zmm24
    vmovapd zmm7,  zmm25

    vsubpd  zmm24, zmm8,  zmm12
    vsubpd  zmm25, zmm9,  zmm13
    vaddpd  zmm8,  zmm8,  zmm12
    vaddpd  zmm9,  zmm9,  zmm13
    vshufpd zmm12, zmm24, zmm24, 0x55
    vshufpd zmm13, zmm25, zmm25, 0x55
    vxorpd  zmm12, zmm12, zmm28
    vxorpd  zmm13, zmm13, zmm28
    vsubpd  zmm24, zmm10, zmm14
    vsubpd  zmm25, zmm11, zmm15
    vaddpd  zmm10, zmm10, zmm14
    vaddpd  zmm11, zmm11, zmm15
    vshufpd zmm14, zmm24, zmm24, 0x55
    vshufpd zmm15, zmm25, zmm25, 0x55
    vxorpd  zmm14, zmm14, zmm28
    vxorpd  zmm15, zmm15, zmm28

    // Stage 4 (k0 == 1: inv_tw[1] = (1, 0))
    vsubpd  zmm24, zmm0, zmm8
    vsubpd  zmm25, zmm1, zmm9
    vaddpd  zmm0,  zmm0, zmm8
    vaddpd  zmm1,  zmm1, zmm9
    vmovapd zmm8,  zmm24
    vmovapd zmm9,  zmm25
    vsubpd  zmm24, zmm2, zmm10
    vsubpd  zmm25, zmm3, zmm11
    vaddpd  zmm2,  zmm2, zmm10
    vaddpd  zmm3,  zmm3, zmm11
    vmovapd zmm10, zmm24
    vmovapd zmm11, zmm25
    vsubpd  zmm24, zmm4, zmm12
    vsubpd  zmm25, zmm5, zmm13
    vaddpd  zmm4,  zmm4, zmm12
    vaddpd  zmm5,  zmm5, zmm13
    vmovapd zmm12, zmm24
    vmovapd zmm13, zmm25
    vsubpd  zmm24, zmm6, zmm14
    vsubpd  zmm25, zmm7, zmm15
    vaddpd  zmm6,  zmm6, zmm14
    vaddpd  zmm7,  zmm7, zmm15
    vmovapd zmm14, zmm24
    vmovapd zmm15, zmm25

.Lfftinv_r16_chk_scale:
    cmp  qword ptr [rsp + 40], 0
    je   .Lfftinv_r16_store
    cmp  r8, 1
    jne  .Lfftinv_r16_store
    vmulpd zmm0,  zmm0,  zmm22
    vmulpd zmm1,  zmm1,  zmm22
    vmulpd zmm2,  zmm2,  zmm22
    vmulpd zmm3,  zmm3,  zmm22
    vmulpd zmm4,  zmm4,  zmm22
    vmulpd zmm5,  zmm5,  zmm22
    vmulpd zmm6,  zmm6,  zmm22
    vmulpd zmm7,  zmm7,  zmm22
    vmulpd zmm8,  zmm8,  zmm22
    vmulpd zmm9,  zmm9,  zmm22
    vmulpd zmm10, zmm10, zmm22
    vmulpd zmm11, zmm11, zmm22
    vmulpd zmm12, zmm12, zmm22
    vmulpd zmm13, zmm13, zmm22
    vmulpd zmm14, zmm14, zmm22
    vmulpd zmm15, zmm15, zmm22

.Lfftinv_r16_store:
    vmovupd [r12],         zmm0
    vmovupd [r12 + r11],   zmm1
    vmovupd [r12 + 2*r11], zmm2
    vmovupd [r12 + rax],   zmm3
    lea  rcx, [r12 + 4*r11]
    vmovupd [rcx],         zmm4
    vmovupd [rcx + r11],   zmm5
    vmovupd [rcx + 2*r11], zmm6
    vmovupd [rcx + rax],   zmm7
    lea  rcx, [r12 + 8*r11]
    vmovupd [rcx],         zmm8
    vmovupd [rcx + r11],   zmm9
    vmovupd [rcx + 2*r11], zmm10
    vmovupd [rcx + rax],   zmm11
    lea  rcx, [rcx + 4*r11]
    vmovupd [rcx],         zmm12
    vmovupd [rcx + r11],   zmm13
    vmovupd [rcx + 2*r11], zmm14
    vmovupd [rcx + rax],   zmm15

    lea  r12, [r12 + 64]
    sub  r14, 4
    jz   .Lfftinv_r16_blk_done
    lea  rcx, [rbx + r10]
    cmp  rcx, 1
    je   .Lfftinv_r16_vec_j0
    jmp  .Lfftinv_r16_vec
.Lfftinv_r16_blk_done:

    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_r16_block

    shl  r9,  4
    shr  r8,  4
    shr  rbx, 4
    jmp  .Lfftinv_r16_check

.Lfftinv_r16_done:
    cmp  qword ptr [rsp + 40], 0
    je   .Lfftinv_sub_after_r16
    mov  rdx, [rsp + 8]
    cmp  r9,  rdx
    jae  .Lfftinv_done
    jmp  .Lfftinv_r4_check

.Lfftinv_sub_after_r16:
    cmp  r9,  [rsp + 56]
    jae  .Lfftinv_sub_next

.Lfftinv_sub_r4_last:
    // 3. Dual-pipe 8-ZMM Radix-4 DIT pass for the final 2 stages (m = sub_cap/4, sub_cap/2) of sub_buf!
    mov  rax, [rsp + 48]                // s_idx = num_subs + sb
    shl  rax, 4
    vbroadcastsd zmm16, [rsi + rax + 0]
    vbroadcastsd zmm17, [rsi + rax + 8]
    add  rax, rax
    vbroadcastsd zmm18, [rsi + rax + 0]
    vbroadcastsd zmm19, [rsi + rax + 8]
    vbroadcastsd zmm20, [rsi + rax + 16]
    vbroadcastsd zmm21, [rsi + rax + 24]
    mov  r14, [rsp + 56]
    shr  r14, 2                         // m_last = sub_cap / 4 (>= 16, multiple of 8)
    mov  r11, r14
    shl  r11, 4                         // quarter_bytes = m_last * 16
    mov  r12, rdi
    lea  r13, [r12 + r11]
    lea  rcx, [r13 + r11]
    lea  rax, [rcx + r11]
.p2align 4
.Lfftinv_sub_r4_loop8:
    vmovupd  zmm0, [r12 + 0]
    vmovupd  zmm1, [r13 + 0]
    vmovupd  zmm2, [rcx + 0]
    vmovupd  zmm3, [rax + 0]
    vmovupd  zmm6, [r12 + 64]
    vmovupd  zmm7, [r13 + 64]
    vmovupd  zmm8, [rcx + 64]
    vmovupd  zmm9, [rax + 64]
    vaddpd   zmm4,  zmm0, zmm1
    vsubpd   zmm1,  zmm0, zmm1
    vaddpd   zmm5,  zmm2, zmm3
    vsubpd   zmm3,  zmm2, zmm3
    vaddpd   zmm10, zmm6, zmm7
    vsubpd   zmm7,  zmm6, zmm7
    vaddpd   zmm11, zmm8, zmm9
    vsubpd   zmm9,  zmm8, zmm9
    vshufpd  zmm0, zmm1, zmm1, 0x55
    vshufpd  zmm2, zmm3, zmm3, 0x55
    vshufpd  zmm6, zmm7, zmm7, 0x55
    vshufpd  zmm8, zmm9, zmm9, 0x55
    vmulpd   zmm0, zmm0, zmm19
    vmulpd   zmm2, zmm2, zmm21
    vmulpd   zmm6, zmm6, zmm19
    vmulpd   zmm8, zmm8, zmm21
    vfmaddsub231pd zmm0, zmm1, zmm18
    vfmaddsub231pd zmm2, zmm3, zmm20
    vfmaddsub231pd zmm6, zmm7, zmm18
    vfmaddsub231pd zmm8, zmm9, zmm20
    vaddpd   zmm1, zmm4,  zmm5
    vsubpd   zmm4, zmm4,  zmm5
    vaddpd   zmm3, zmm0,  zmm2
    vsubpd   zmm0, zmm0,  zmm2
    vaddpd   zmm7, zmm10, zmm11
    vsubpd   zmm10, zmm10, zmm11
    vaddpd   zmm9, zmm6,  zmm8
    vsubpd   zmm6, zmm6,  zmm8
    vshufpd  zmm5,  zmm4,  zmm4,  0x55
    vshufpd  zmm2,  zmm0,  zmm0,  0x55
    vshufpd  zmm11, zmm10, zmm10, 0x55
    vshufpd  zmm8,  zmm6,  zmm6,  0x55
    vmulpd   zmm5,  zmm5,  zmm17
    vmulpd   zmm2,  zmm2,  zmm17
    vmulpd   zmm11, zmm11, zmm17
    vmulpd   zmm8,  zmm8,  zmm17
    vfmaddsub231pd zmm5,  zmm4,  zmm16
    vfmaddsub231pd zmm2,  zmm0,  zmm16
    vfmaddsub231pd zmm11, zmm10, zmm16
    vfmaddsub231pd zmm8,  zmm6,  zmm16
    vmovupd  [r12 + 0],  zmm1
    vmovupd  [r13 + 0],  zmm3
    vmovupd  [rcx + 0],  zmm5
    vmovupd  [rax + 0],  zmm2
    vmovupd  [r12 + 64], zmm7
    vmovupd  [r13 + 64], zmm9
    vmovupd  [rcx + 64], zmm11
    vmovupd  [rax + 64], zmm8
    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    lea  rcx, [rcx + 128]
    lea  rax, [rax + 128]
    sub  r14, 8
    jnz  .Lfftinv_sub_r4_loop8

.Lfftinv_sub_next:
    mov  rax, [rsp + 24]
    inc  rax
    cmp  rax, [rsp + 16]
    jae  .Lfftinv_top_after_subs
    mov  [rsp + 24], rax
    jmp  .Lfftinv_sub_loop

.Lfftinv_top_after_subs:
    mov  rdi, [rsp + 0]                 // orig_buf
    mov  rdx, [rsp + 8]                 // orig_n
    mov  r9,  [rsp + 56]                // resume global DIT at m = sub_cap!

    // 2a. Fused 2-stage Radix-4 DIT passes while 2 * m < n_complex (2x-unrolled).
.Lfftinv_r4_check:
    lea  rax, [r9 + r9]
    cmp  rax, rdx
    jae  .Lfftinv_stage_check

    mov  r8,  rdx
    xor  ecx, ecx
    tzcnt rcx, r9
    add  ecx, 2
    shr  r8,  cl                        // b_hi = n_complex / (4 * m)
    mov  r11, r9
    shl  r11, 4                         // mh_bytes = m * 16
    xor  r10d, r10d                     // j = 0

.Lfftinv_r4_block:
    lea  rax, [r8 + r10]
    shl  rax, 4
    vbroadcastsd zmm16, [rsi + rax + 0] // wr0 (stage 2*m)
    vbroadcastsd zmm17, [rsi + rax + 8] // wi0
    add  rax, rax
    vbroadcastsd zmm18, [rsi + rax + 0] // wr1 (stage m, sub 0)
    vbroadcastsd zmm19, [rsi + rax + 8] // wi1
    vbroadcastsd zmm20, [rsi + rax + 16]// wr2 (stage m, sub 1)
    vbroadcastsd zmm21, [rsi + rax + 24]// wi2

    mov  rcx, r10
    imul rcx, r11
    shl  rcx, 2
    lea  r12, [rdi + rcx]               // q0
    lea  r13, [r12 + r11]               // q1
    lea  rcx, [r13 + r11]               // q2
    lea  rax, [rcx + r11]               // q3
    mov  r14, r9                        // count = m (multiple of 4)

    cmp  r8,  1
    je   .Lfftinv_r4_scaled_entry

    cmp  r14, 8
    jb   .Lfftinv_r4_tail4

.p2align 4
.Lfftinv_r4_loop8:
    vmovupd  zmm0,  [r12 + 0]
    vmovupd  zmm1,  [r13 + 0]
    vmovupd  zmm2,  [rcx + 0]
    vmovupd  zmm3,  [rax + 0]
    vmovupd  zmm23, [r12 + 64]
    vmovupd  zmm24, [r13 + 64]
    vmovupd  zmm25, [rcx + 64]
    vmovupd  zmm26, [rax + 64]

    vaddpd   zmm4,  zmm0,  zmm1
    vsubpd   zmm1,  zmm0,  zmm1
    vaddpd   zmm5,  zmm2,  zmm3
    vsubpd   zmm3,  zmm2,  zmm3
    vaddpd   zmm27, zmm23, zmm24
    vsubpd   zmm24, zmm23, zmm24
    vaddpd   zmm28, zmm25, zmm26
    vsubpd   zmm26, zmm25, zmm26

    vshufpd  zmm0,  zmm1,  zmm1,  0x55
    vshufpd  zmm2,  zmm3,  zmm3,  0x55
    vshufpd  zmm23, zmm24, zmm24, 0x55
    vshufpd  zmm25, zmm26, zmm26, 0x55
    vmulpd   zmm0,  zmm0,  zmm19
    vmulpd   zmm2,  zmm2,  zmm21
    vmulpd   zmm23, zmm23, zmm19
    vmulpd   zmm25, zmm25, zmm21
    vfmaddsub231pd zmm0,  zmm1,  zmm18
    vfmaddsub231pd zmm2,  zmm3,  zmm20
    vfmaddsub231pd zmm23, zmm24, zmm18
    vfmaddsub231pd zmm25, zmm26, zmm20

    vaddpd   zmm1,  zmm4,  zmm5
    vsubpd   zmm4,  zmm4,  zmm5
    vaddpd   zmm3,  zmm0,  zmm2
    vsubpd   zmm0,  zmm0,  zmm2
    vaddpd   zmm24, zmm27, zmm28
    vsubpd   zmm27, zmm27, zmm28
    vaddpd   zmm26, zmm23, zmm25
    vsubpd   zmm23, zmm23, zmm25

    vshufpd  zmm5,  zmm4,  zmm4,  0x55
    vshufpd  zmm2,  zmm0,  zmm0,  0x55
    vshufpd  zmm28, zmm27, zmm27, 0x55
    vshufpd  zmm25, zmm23, zmm23, 0x55
    vmulpd   zmm5,  zmm5,  zmm17
    vmulpd   zmm2,  zmm2,  zmm17
    vmulpd   zmm28, zmm28, zmm17
    vmulpd   zmm25, zmm25, zmm17
    vfmaddsub231pd zmm5,  zmm4,  zmm16
    vfmaddsub231pd zmm2,  zmm0,  zmm16
    vfmaddsub231pd zmm28, zmm27, zmm16
    vfmaddsub231pd zmm25, zmm23, zmm16

    vmovupd  [r12 + 0],  zmm1
    vmovupd  [r13 + 0],  zmm3
    vmovupd  [rcx + 0],  zmm5
    vmovupd  [rax + 0],  zmm2
    vmovupd  [r12 + 64], zmm24
    vmovupd  [r13 + 64], zmm26
    vmovupd  [rcx + 64], zmm28
    vmovupd  [rax + 64], zmm25

    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    lea  rcx, [rcx + 128]
    lea  rax, [rax + 128]
    sub  r14, 8
    cmp  r14, 8
    jae  .Lfftinv_r4_loop8

.Lfftinv_r4_tail4:
    test r14, r14
    jz   .Lfftinv_r4_next_block
    vmovupd  zmm0, [r12]
    vmovupd  zmm1, [r13]
    vmovupd  zmm2, [rcx]
    vmovupd  zmm3, [rax]
    vaddpd   zmm4, zmm0, zmm1
    vsubpd   zmm1, zmm0, zmm1
    vaddpd   zmm5, zmm2, zmm3
    vsubpd   zmm3, zmm2, zmm3
    vshufpd  zmm0, zmm1, zmm1, 0x55
    vshufpd  zmm2, zmm3, zmm3, 0x55
    vmulpd   zmm0, zmm0, zmm19
    vmulpd   zmm2, zmm2, zmm21
    vfmaddsub231pd zmm0, zmm1, zmm18
    vfmaddsub231pd zmm2, zmm3, zmm20
    vaddpd   zmm1, zmm4, zmm5
    vsubpd   zmm4, zmm4, zmm5
    vaddpd   zmm3, zmm0, zmm2
    vsubpd   zmm0, zmm0, zmm2
    vshufpd  zmm5, zmm4, zmm4, 0x55
    vshufpd  zmm2, zmm0, zmm0, 0x55
    vmulpd   zmm5, zmm5, zmm17
    vmulpd   zmm2, zmm2, zmm17
    vfmaddsub231pd zmm5, zmm4, zmm16
    vfmaddsub231pd zmm2, zmm0, zmm16
    vmovupd  [r12], zmm1
    vmovupd  [r13], zmm3
    vmovupd  [rcx], zmm5
    vmovupd  [rax], zmm2
    jmp  .Lfftinv_r4_next_block

.Lfftinv_r4_scaled_entry:
    // r8 == 1 implies j == 0 and k0 == 1: inv_tw[2] = (1, 0), inv_tw[3] = (0, +1), inv_tw[1] = (1, 0)!
    vmovapd  zmm21, [rip + .Lconst_fft_neg_re]
    cmp  r14, 8
    jb   .Lfftinv_r4_scaled_tail4

.p2align 4
.Lfftinv_r4_loop8_scaled:
    vmovupd  zmm0,  [r12 + 0]
    vmovupd  zmm1,  [r13 + 0]
    vmovupd  zmm2,  [rcx + 0]
    vmovupd  zmm3,  [rax + 0]
    vmovupd  zmm23, [r12 + 64]
    vmovupd  zmm24, [r13 + 64]
    vmovupd  zmm25, [rcx + 64]
    vmovupd  zmm26, [rax + 64]

    vaddpd   zmm4,  zmm0,  zmm1
    vsubpd   zmm0,  zmm0,  zmm1
    vaddpd   zmm5,  zmm2,  zmm3
    vsubpd   zmm3,  zmm2,  zmm3
    vaddpd   zmm27, zmm23, zmm24
    vsubpd   zmm23, zmm23, zmm24
    vaddpd   zmm28, zmm25, zmm26
    vsubpd   zmm26, zmm25, zmm26

    vshufpd  zmm2,  zmm3,  zmm3,  0x55
    vshufpd  zmm25, zmm26, zmm26, 0x55
    vxorpd   zmm2,  zmm2,  zmm21
    vxorpd   zmm25, zmm25, zmm21

    vaddpd   zmm1,  zmm4,  zmm5
    vsubpd   zmm5,  zmm4,  zmm5
    vaddpd   zmm3,  zmm0,  zmm2
    vsubpd   zmm2,  zmm0,  zmm2
    vaddpd   zmm24, zmm27, zmm28
    vsubpd   zmm28, zmm27, zmm28
    vaddpd   zmm26, zmm23, zmm25
    vsubpd   zmm25, zmm23, zmm25

    vmulpd   zmm1,  zmm1,  zmm22
    vmulpd   zmm3,  zmm3,  zmm22
    vmulpd   zmm5,  zmm5,  zmm22
    vmulpd   zmm2,  zmm2,  zmm22
    vmulpd   zmm24, zmm24, zmm22
    vmulpd   zmm26, zmm26, zmm22
    vmulpd   zmm28, zmm28, zmm22
    vmulpd   zmm25, zmm25, zmm22

    vmovupd  [r12 + 0],  zmm1
    vmovupd  [r13 + 0],  zmm3
    vmovupd  [rcx + 0],  zmm5
    vmovupd  [rax + 0],  zmm2
    vmovupd  [r12 + 64], zmm24
    vmovupd  [r13 + 64], zmm26
    vmovupd  [rcx + 64], zmm28
    vmovupd  [rax + 64], zmm25

    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    lea  rcx, [rcx + 128]
    lea  rax, [rax + 128]
    sub  r14, 8
    cmp  r14, 8
    jae  .Lfftinv_r4_loop8_scaled

.Lfftinv_r4_scaled_tail4:
    test r14, r14
    jz   .Lfftinv_done
    vmovupd  zmm0, [r12]
    vmovupd  zmm1, [r13]
    vmovupd  zmm2, [rcx]
    vmovupd  zmm3, [rax]
    vaddpd   zmm4, zmm0, zmm1
    vsubpd   zmm0, zmm0, zmm1
    vaddpd   zmm5, zmm2, zmm3
    vsubpd   zmm3, zmm2, zmm3
    vshufpd  zmm2, zmm3, zmm3, 0x55
    vxorpd   zmm2, zmm2, zmm21
    vaddpd   zmm1, zmm4, zmm5
    vsubpd   zmm5, zmm4, zmm5
    vaddpd   zmm3, zmm0, zmm2
    vsubpd   zmm2, zmm0, zmm2
    vmulpd   zmm1, zmm1, zmm22
    vmulpd   zmm3, zmm3, zmm22
    vmulpd   zmm5, zmm5, zmm22
    vmulpd   zmm2, zmm2, zmm22
    vmovupd  [r12], zmm1
    vmovupd  [r13], zmm3
    vmovupd  [rcx], zmm5
    vmovupd  [rax], zmm2
    jmp  .Lfftinv_done

.Lfftinv_r4_next_block:
    inc  r10
    cmp  r10, r8
    jb   .Lfftinv_r4_block

    shl  r9,  2
    jmp  .Lfftinv_r4_check

    // 2b. Leftover final single stage m == n_complex / 2 (b_blocks == 1, inv_tw[1] == (1, 0), fused 1/n scale!).
.Lfftinv_stage_check:
    cmp  r9,  rdx
    jae  .Lfftinv_done

    mov  r11, r9
    shl  r11, 4                         // m_bytes = m * 16
    mov  r12, rdi
    lea  r13, [r12 + r11]
    mov  r14, r9
    cmp  r14, 8
    jb   .Lfftinv_bfy4

.p2align 4
.Lfftinv_bfy8:
    vmovupd  zmm0, [r12 + 0]
    vmovupd  zmm1, [r13 + 0]
    vmovupd  zmm2, [r12 + 64]
    vmovupd  zmm3, [r13 + 64]
    vaddpd   zmm4, zmm0, zmm1
    vsubpd   zmm1, zmm0, zmm1
    vaddpd   zmm5, zmm2, zmm3
    vsubpd   zmm3, zmm2, zmm3
    vmulpd   zmm4, zmm4, zmm22
    vmulpd   zmm1, zmm1, zmm22
    vmulpd   zmm5, zmm5, zmm22
    vmulpd   zmm3, zmm3, zmm22
    vmovupd  [r12 + 0],  zmm4
    vmovupd  [r13 + 0],  zmm1
    vmovupd  [r12 + 64], zmm5
    vmovupd  [r13 + 64], zmm3
    lea  r12, [r12 + 128]
    lea  r13, [r13 + 128]
    sub  r14, 8
    cmp  r14, 8
    jae  .Lfftinv_bfy8

.Lfftinv_bfy4:
    test r14, r14
    jz   .Lfftinv_done
    vmovupd  zmm0, [r12]
    vmovupd  zmm1, [r13]
    vaddpd   zmm4, zmm0, zmm1
    vsubpd   zmm1, zmm0, zmm1
    vmulpd   zmm4, zmm4, zmm22
    vmulpd   zmm1, zmm1, zmm22
    vmovupd  [r12], zmm4
    vmovupd  [r13], zmm1
    jmp  .Lfftinv_done

.Lfftinv_n2:
    vmovupd  xmm0,  [rdi + 0]
    vmovupd  xmm1,  [rdi + 16]
    vaddpd   xmm3,  xmm0, xmm1
    vsubpd   xmm4,  xmm0, xmm1
    vmovddup xmm16, [rsi + 16]
    vmovddup xmm17, [rsi + 24]
    vshufpd  xmm2,  xmm4, xmm4, 0x01
    vmulpd   xmm2,  xmm2, xmm17
    vfmaddsub231pd xmm2, xmm4, xmm16
    mov  rax, 0x3FE0000000000000        // 0.5
    vmovq xmm5, rax
    vmovddup xmm5, xmm5
    vmulpd   xmm3, xmm3, xmm5
    vmulpd   xmm2, xmm2, xmm5
    vmovupd  [rdi + 0],  xmm3
    vmovupd  [rdi + 16], xmm2

.Lfftinv_done:
    VEC_LEAVE_FFT64

// [9] fft_pmul(dst: rdi, a: rsi, b: rdx, n_complex: rcx)
LOCAL_FN supi_k_fft_pmul
    LIMB_ENTER_FAST
    cmp  rcx, 8
    jb   .Lfftpmul_check4

.p2align 4
.Lfftpmul_loop8:
    vmovupd  zmm0,  [rsi + 0]
    vmovupd  zmm1,  [rdx + 0]
    vmovupd  zmm5,  [rsi + 64]
    vmovupd  zmm16, [rdx + 64]
    vmovddup zmm2,  zmm1
    vshufpd  zmm3,  zmm1,  zmm1,  0xFF
    vshufpd  zmm4,  zmm0,  zmm0,  0x55
    vmulpd   zmm4,  zmm4,  zmm3
    vfmaddsub213pd zmm0, zmm2, zmm4

    vmovddup zmm17, zmm16
    vshufpd  zmm18, zmm16, zmm16, 0xFF
    vshufpd  zmm19, zmm5,  zmm5,  0x55
    vmulpd   zmm19, zmm19, zmm18
    vfmaddsub213pd zmm5, zmm17, zmm19

    vmovupd  [rdi + 0],  zmm0
    vmovupd  [rdi + 64], zmm5
    lea  rsi, [rsi + 128]
    lea  rdx, [rdx + 128]
    lea  rdi, [rdi + 128]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftpmul_loop8

.Lfftpmul_check4:
    cmp  rcx, 4
    jb   .Lfftpmul_tail
    vmovupd  zmm0, [rsi]
    vmovupd  zmm1, [rdx]
    vmovddup zmm2, zmm1
    vshufpd  zmm3, zmm1, zmm1, 0xFF
    vshufpd  zmm4, zmm0, zmm0, 0x55
    vmulpd   zmm4, zmm4, zmm3
    vfmaddsub213pd zmm0, zmm2, zmm4
    vmovupd  [rdi], zmm0
    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 4

.Lfftpmul_tail:
    test rcx, rcx
    jz   .Lfftpmul_done
.Lfftpmul_loop1:
    vmovsd   xmm0, [rsi + 0]
    vmovsd   xmm1, [rsi + 8]
    vmovsd   xmm2, [rdx + 0]
    vmovsd   xmm3, [rdx + 8]
    vmulsd   xmm4, xmm1, xmm3
    vfmsub231sd xmm4, xmm0, xmm2
    vmulsd   xmm5, xmm1, xmm2
    vfmadd231sd xmm5, xmm0, xmm3
    vmovsd   [rdi + 0], xmm4
    vmovsd   [rdi + 8], xmm5
    lea  rsi, [rsi + 16]
    lea  rdx, [rdx + 16]
    lea  rdi, [rdi + 16]
    dec  rcx
    jnz  .Lfftpmul_loop1

.Lfftpmul_done:
    vzeroupper
    LIMB_LEAVE_FAST

// [10] fft_pmuladd(dst: rdi, ptrs: rsi, n_complex: rdx, sub_second: rcx)
LOCAL_FN supi_k_fft_pmuladd
    LIMB_ENTER_FAST
    mov  r8,  [rsi + 0]                 // a1
    mov  r9,  [rsi + 8]                 // b1
    mov  r10, [rsi + 16]                // a2
    mov  r11, [rsi + 24]                // b2
    cmp  rdx, 4
    jb   .Lfftpmuladd_tail
    test rcx, rcx
    jnz  .Lfftpmuladd_sub_entry

    cmp  rdx, 8
    jb   .Lfftpmuladd_add4
.p2align 4
.Lfftpmuladd_loop8_add:
    vmovupd  zmm0,  [r8  + 0]
    vmovupd  zmm1,  [r9  + 0]
    vmovupd  zmm16, [r8  + 64]
    vmovupd  zmm17, [r9  + 64]
    vmovddup zmm2,  zmm1
    vshufpd  zmm3,  zmm1,  zmm1,  0xFF
    vshufpd  zmm4,  zmm0,  zmm0,  0x55
    vmovddup zmm18, zmm17
    vshufpd  zmm19, zmm17, zmm17, 0xFF
    vshufpd  zmm20, zmm16, zmm16, 0x55
    vmulpd   zmm4,  zmm4,  zmm3
    vmulpd   zmm20, zmm20, zmm19
    vfmaddsub213pd zmm0,  zmm2,  zmm4
    vfmaddsub213pd zmm16, zmm18, zmm20

    vmovupd  zmm5,  [r10 + 0]
    vmovupd  zmm26, [r11 + 0]
    vmovupd  zmm21, [r10 + 64]
    vmovupd  zmm22, [r11 + 64]
    vmovddup zmm27, zmm26
    vshufpd  zmm28, zmm26, zmm26, 0xFF
    vshufpd  zmm29, zmm5,  zmm5,  0x55
    vmovddup zmm23, zmm22
    vshufpd  zmm24, zmm22, zmm22, 0xFF
    vshufpd  zmm25, zmm21, zmm21, 0x55
    vmulpd   zmm29, zmm29, zmm28
    vmulpd   zmm25, zmm25, zmm24
    vfmaddsub213pd zmm5,  zmm27, zmm29
    vfmaddsub213pd zmm21, zmm23, zmm25

    vaddpd   zmm0,  zmm0,  zmm5
    vaddpd   zmm16, zmm16, zmm21
    vmovupd  [rdi + 0],  zmm0
    vmovupd  [rdi + 64], zmm16
    lea  r8,  [r8  + 128]
    lea  r9,  [r9  + 128]
    lea  r10, [r10 + 128]
    lea  r11, [r11 + 128]
    lea  rdi, [rdi + 128]
    sub  rdx, 8
    cmp  rdx, 8
    jae  .Lfftpmuladd_loop8_add

.Lfftpmuladd_add4:
    cmp  rdx, 4
    jb   .Lfftpmuladd_tail
    vmovupd  zmm0,  [r8]
    vmovupd  zmm1,  [r9]
    vmovddup zmm2,  zmm1
    vshufpd  zmm3,  zmm1,  zmm1,  0xFF
    vshufpd  zmm4,  zmm0,  zmm0,  0x55
    vmulpd   zmm4,  zmm4,  zmm3
    vfmaddsub213pd zmm0, zmm2, zmm4
    vmovupd  zmm5,  [r10]
    vmovupd  zmm26, [r11]
    vmovddup zmm27, zmm26
    vshufpd  zmm28, zmm26, zmm26, 0xFF
    vshufpd  zmm29, zmm5,  zmm5,  0x55
    vmulpd   zmm29, zmm29, zmm28
    vfmaddsub213pd zmm5, zmm27, zmm29
    vaddpd   zmm0, zmm0, zmm5
    vmovupd  [rdi], zmm0
    lea  r8,  [r8  + 64]
    lea  r9,  [r9  + 64]
    lea  r10, [r10 + 64]
    lea  r11, [r11 + 64]
    lea  rdi, [rdi + 64]
    sub  rdx, 4
    jmp  .Lfftpmuladd_tail

.Lfftpmuladd_sub_entry:
    cmp  rdx, 8
    jb   .Lfftpmuladd_sub4
.p2align 4
.Lfftpmuladd_loop8_sub:
    vmovupd  zmm0,  [r8  + 0]
    vmovupd  zmm1,  [r9  + 0]
    vmovupd  zmm16, [r8  + 64]
    vmovupd  zmm17, [r9  + 64]
    vmovddup zmm2,  zmm1
    vshufpd  zmm3,  zmm1,  zmm1,  0xFF
    vshufpd  zmm4,  zmm0,  zmm0,  0x55
    vmovddup zmm18, zmm17
    vshufpd  zmm19, zmm17, zmm17, 0xFF
    vshufpd  zmm20, zmm16, zmm16, 0x55
    vmulpd   zmm4,  zmm4,  zmm3
    vmulpd   zmm20, zmm20, zmm19
    vfmaddsub213pd zmm0,  zmm2,  zmm4
    vfmaddsub213pd zmm16, zmm18, zmm20

    vmovupd  zmm5,  [r10 + 0]
    vmovupd  zmm26, [r11 + 0]
    vmovupd  zmm21, [r10 + 64]
    vmovupd  zmm22, [r11 + 64]
    vmovddup zmm27, zmm26
    vshufpd  zmm28, zmm26, zmm26, 0xFF
    vshufpd  zmm29, zmm5,  zmm5,  0x55
    vmovddup zmm23, zmm22
    vshufpd  zmm24, zmm22, zmm22, 0xFF
    vshufpd  zmm25, zmm21, zmm21, 0x55
    vmulpd   zmm29, zmm29, zmm28
    vmulpd   zmm25, zmm25, zmm24
    vfmaddsub213pd zmm5,  zmm27, zmm29
    vfmaddsub213pd zmm21, zmm23, zmm25

    vsubpd   zmm0,  zmm0,  zmm5
    vsubpd   zmm16, zmm16, zmm21
    vmovupd  [rdi + 0],  zmm0
    vmovupd  [rdi + 64], zmm16
    lea  r8,  [r8  + 128]
    lea  r9,  [r9  + 128]
    lea  r10, [r10 + 128]
    lea  r11, [r11 + 128]
    lea  rdi, [rdi + 128]
    sub  rdx, 8
    cmp  rdx, 8
    jae  .Lfftpmuladd_loop8_sub

.Lfftpmuladd_sub4:
    cmp  rdx, 4
    jb   .Lfftpmuladd_tail
    vmovupd  zmm0,  [r8]
    vmovupd  zmm1,  [r9]
    vmovddup zmm2,  zmm1
    vshufpd  zmm3,  zmm1,  zmm1,  0xFF
    vshufpd  zmm4,  zmm0,  zmm0,  0x55
    vmulpd   zmm4,  zmm4,  zmm3
    vfmaddsub213pd zmm0, zmm2, zmm4
    vmovupd  zmm5,  [r10]
    vmovupd  zmm26, [r11]
    vmovddup zmm27, zmm26
    vshufpd  zmm28, zmm26, zmm26, 0xFF
    vshufpd  zmm29, zmm5,  zmm5,  0x55
    vmulpd   zmm29, zmm29, zmm28
    vfmaddsub213pd zmm5, zmm27, zmm29
    vsubpd   zmm0, zmm0, zmm5
    vmovupd  [rdi], zmm0
    lea  r8,  [r8  + 64]
    lea  r9,  [r9  + 64]
    lea  r10, [r10 + 64]
    lea  r11, [r11 + 64]
    lea  rdi, [rdi + 64]
    sub  rdx, 4

.Lfftpmuladd_tail:
    test rdx, rdx
    jz   .Lfftpmuladd_done
.Lfftpmuladd_loop1:
    vmovsd   xmm0, [r8 + 0]
    vmovsd   xmm1, [r8 + 8]
    vmovsd   xmm2, [r9 + 0]
    vmovsd   xmm3, [r9 + 8]
    vmulsd   xmm4, xmm1, xmm3
    vfmsub231sd xmm4, xmm0, xmm2
    vmulsd   xmm5, xmm1, xmm2
    vfmadd231sd xmm5, xmm0, xmm3

    vmovsd   xmm16, [r10 + 0]
    vmovsd   xmm17, [r10 + 8]
    vmovsd   xmm18, [r11 + 0]
    vmovsd   xmm19, [r11 + 8]
    vmulsd   xmm20, xmm17, xmm19
    vfmsub231sd xmm20, xmm16, xmm18
    vmulsd   xmm21, xmm17, xmm18
    vfmadd231sd xmm21, xmm16, xmm19

    test rcx, rcx
    jnz  .Lfftpmuladd_sub1
    vaddsd   xmm4, xmm4, xmm20
    vaddsd   xmm5, xmm5, xmm21
    jmp  .Lfftpmuladd_store1
.Lfftpmuladd_sub1:
    vsubsd   xmm4, xmm4, xmm20
    vsubsd   xmm5, xmm5, xmm21
.Lfftpmuladd_store1:
    vmovsd   [rdi + 0], xmm4
    vmovsd   [rdi + 8], xmm5
    lea  r8,  [r8 + 16]
    lea  r9,  [r9 + 16]
    lea  r10, [r10 + 16]
    lea  r11, [r11 + 16]
    lea  rdi, [rdi + 16]
    dec  rdx
    jnz  .Lfftpmuladd_loop1

.Lfftpmuladd_done:
    vzeroupper
    LIMB_LEAVE_FAST

.macro FFT_COALESCE8 Z, C1, T4, C2
    vpsravq   \C1, \Z,  zmm20
    vpandq    \Z,  \Z,  zmm21
    valignq   \T4, \C1, zmm22, 7
    vpaddq    \Z,  \Z,  \T4
    vpsravq   \C2, \Z,  zmm20
    vpandq    \Z,  \Z,  zmm21
    vpaddq    \C1, \C1, \C2
    valignq   \T4, \C2, zmm22, 7
    vpaddq    \Z,  \Z,  \T4
    vpshufd   \T4, \Z,  0xEE
    vpsllvq   \T4, \T4, zmm20
    vpaddq    \Z,  \Z,  \T4
    vmovdqa64 \Z {k1}, \C1
.endm

// ---- fft_carry in one pass (16 <= b <= 24, n_complex a multiple of 8, n_complex * b a
// multiple of 64) ----------------------------------------------------------------------------
// A digit is a rounded coefficient, an i64, below 2^(3b - 1) in size for the coefficients of a
// product of balanced b-bit digits at any transform length in use. The real parts are digits
// 0..n-1, the imaginary parts digits n..2n-1; each half fills q0 = n*b/64 limbs. A register
// of four complex points holds digits r0, i0, r1, i1, r2, i2, r3, i3.
// Constants of a call:
//   zmm20 = b, zmm21 = 2^b - 1, zmm28 = ~(2^b - 1), zmm12 = the pairs of digits of eight points
//   gathered half by half, zmm29 / zmm30 = the left / right shifts that put each pair into the
//   limb it starts in and the one after, zmm31 / zmm11 / k5 = where those pieces go in the three
//   limbs of each half (k4), k6 = the lanes that take the bits shifted out of the limb below,
//   k3 = the first lane of each half, r8 = 8b, r14 = .Lconst_fy_acc.
// State: zmm23..zmm25 = what the top digits of the register before gave up in each round;
//   r11 / xmm8 = bits already used of the limbs in the making (xmm9 = 64 less that),
//   zmm27 = those limbs (lanes 0 and 4), r15 = their index; r10 / r9 = where the limbs of the
//   real / imaginary half go; zmm15, zmm7 = rounding error so far.

// One round: every digit keeps its low b bits and gives the rest to the next digit of its
// half, two lanes up (out of the top two lanes into \P, whose old top lanes come in at the
// bottom).
.macro FFT_CARRY_ROUND2 Z, P
    vpsravq   zmm16, \Z, zmm20
    vpandq    \Z, \Z, zmm21
    valignq   zmm17, zmm16, \P, 6
    vmovdqa64 \P, zmm16
    vpaddq    \Z, \Z, zmm17
.endm

// Digits to digits in [-1, 2^b] in three rounds: what a digit gives up is below 2^(2b - 1),
// then below 2^(b - 1) or so, then -1, 0 or 1. \K = the lanes left outside [0, 2^b): digits
// that were too large, or a last carry that met a digit at the end of its range.
.macro FFT_CARRY_SETTLE2 Z, K
    FFT_CARRY_ROUND2 \Z, zmm23
    FFT_CARRY_ROUND2 \Z, zmm24
    FFT_CARRY_ROUND2 \Z, zmm25
    vptestmq  \K, \Z, zmm28
.endm

.macro FFT_CARRY_ONE_PASS
.p2align 6
.Lfy_loop:
    // weights for eight complex points
    vmovupd  zmm0, [rsi + 0]
    vmovupd  zmm1, [rdx + 0]
    vmovddup zmm2, zmm1
    vshufpd  zmm3, zmm1, zmm1, 0xFF
    vshufpd  zmm4, zmm0, zmm0, 0x55
    vmulpd   zmm4, zmm4, zmm3
    vfmaddsub213pd zmm0, zmm2, zmm4

    vmovupd  zmm5, [rsi + 64]
    vmovupd  zmm1, [rdx + 64]
    vmovddup zmm2, zmm1
    vshufpd  zmm3, zmm1, zmm1, 0xFF
    vshufpd  zmm4, zmm5, zmm5, 0x55
    vmulpd   zmm4, zmm4, zmm3
    vfmaddsub213pd zmm5, zmm2, zmm4

    // rounding, its error, integers
    vrndscalepd zmm1, zmm0, 8
    vrndscalepd zmm2, zmm5, 8
    vsubpd      zmm0, zmm0, zmm1
    vsubpd      zmm5, zmm5, zmm2
    vrangepd    zmm15, zmm15, zmm0, 0x0B    // the larger in size, without its sign
    vrangepd    zmm7,  zmm7,  zmm5, 0x0B
    vcvttpd2qq  zmm1, zmm1
    vcvttpd2qq  zmm2, zmm2

    // carries
    FFT_CARRY_SETTLE2 zmm1, k2
    FFT_CARRY_SETTLE2 zmm2, k7
    kortestw k2, k7
    jnz  .Lfy_more
.Lfy_settled:

    // pairs of digits (lanes 0, 1, 4, 5), gathered: real half in lanes 0..3, imaginary in 4..7
    valignq  zmm16, zmm1, zmm1, 2
    vpsllq   zmm16, zmm16, xmm20
    vpaddq   zmm1, zmm1, zmm16
    valignq  zmm17, zmm2, zmm2, 2
    vpsllq   zmm17, zmm17, xmm20
    vpaddq   zmm2, zmm2, zmm17
    vpermt2q zmm1, zmm12, zmm2

    // the three limbs the eight points fill in each half
    vpsllvq  zmm16, zmm1, zmm29
    vpsrlvq  zmm17, zmm1, zmm30
    valignq  zmm18 {k5}{z}, zmm16, zmm16, 2
    vmovdqa64 zmm19, zmm16
    vpermt2q zmm19 {k4}{z}, zmm11, zmm17
    vpermt2q zmm16 {k4}{z}, zmm31, zmm17
    vpternlogq zmm16, zmm19, zmm18, 0xFE

    // to the bit the output stands at, joined to the limbs in the making; four limbs of each
    // half are stored and the two or three that are complete are kept
    vpsllq   zmm18, zmm16, xmm8
    vpsrlq   zmm16, zmm16, xmm9
    valignq  zmm16 {k6}{z}, zmm16, zmm16, 7
    vpternlogq zmm18, zmm16, zmm27, 0xFE
    vmovdqu64 [r10 + 8*r15], ymm18
    vextracti64x4 ymmword ptr [r9 + 8*r15], zmm18, 1

    lea  eax, [r11 + r8]
    mov  edi, eax
    shr  edi, 6                         // limbs completed: 2 or 3
    and  eax, 63
    mov  r11d, eax
    vpaddq xmm8, xmm8, xmm6
    vpandq xmm8, xmm8, xmmword ptr [rbx + 0]
    vpsubq xmm9, xmm26, xmm8
    add  r15, rdi
    shl  edi, 6
    vmovdqa64 zmm17, [r14 + rdi - 128]
    vpermq   zmm27 {k3}{z}, zmm17, zmm18

    lea  rsi, [rsi + 128]
    lea  rdx, [rdx + 128]
    sub  rcx, 8
    jnz  .Lfy_loop
    jmp  .Lfy_done

    // A digit is left at -1 or at 2^b: its carry has further to go than three rounds take it,
    // through digits at the end of their range. A product cut short of its length has them
    // where it is cut when what lies below is all zeros or all ones, as the top of an exact
    // quotient is. More rounds on these sixteen points alone, a digit's width further each,
    // until all are in range (eight at most, then every carry has left the points); what the
    // top digits give up joins the last round's carry for the next points. A call that needs
    // many such rounds has long runs of such digits and starts again digit by digit.
.Lfy_more:
    dec  dword ptr [rbx + 120]
    js   .Lfy_restart
    vpxorq    zmm18, zmm18, zmm18
    vpsravq   zmm16, zmm1, zmm20
    vpandq    zmm1, zmm1, zmm21
    valignq   zmm17, zmm16, zmm18, 6
    vpaddq    zmm1, zmm1, zmm17
    vpsravq   zmm19, zmm2, zmm20
    vpandq    zmm2, zmm2, zmm21
    valignq   zmm17, zmm19, zmm16, 6
    vpaddq    zmm2, zmm2, zmm17
    vpaddq    zmm25, zmm25, zmm19
    vptestmq  k2, zmm1, zmm28
    vptestmq  k7, zmm2, zmm28
    kortestw  k2, k7
    jnz  .Lfy_more
    jmp  .Lfy_settled
.endm


// [11] fft_carry(out_limbs: rdi, buf: rsi, inv_weights: rdx, cfg: rcx)
// FftCarryCfg: out_limbs@0, n_complex@8, coeff_bits@16, top_carry@24, max_err@32, check_word@40
// top_carry is written, not read: the signed carry out of the last coefficient.
// Converts balanced digits to 64-bit integers 8 at a time (vcvttpd2qq) and tracks
// max rounding error across 8 lanes with vrndscalepd + vandpd (AVX512DQ) + vmaxpd.
// From 16 to 24 bits a digit, where each half of the digits fills whole limbs, the call runs
// in one pass with the carries settled in the vector unit (FFT_CARRY_ONE_PASS): three rounds
// for every digit and more where a carry has further to go; a call with many such places
// starts again on the code below.
LOCAL_FN supi_k_fft_carry
    VEC_ENTER 128
    mov  rbx, rsp                       // rbx = fixed 64B-aligned frame base for locals
    mov  [rbx + 64], rdi                // out_limbs ptr
    mov  [rbx + 72], rsi                // buf ptr
    mov  [rbx + 80], rdx                // inv_weights ptr
    mov  [rbx + 88], rcx                // cfg ptr
    vxorpd xmm10, xmm10, xmm10          // rounding error seen by the one-by-one tail

    mov  r12, [rcx + 0]                 // out_len
    mov  r13, [rcx + 8]                 // n_complex
    mov  r14, [rcx + 16]                // b = coeff_bits

    // Fast stack sizing when FFT_CARRY_ONE_PASS can write the real half directly into out_limbs:
    //   16 <= b <= 24, n_complex >= 8, (n_complex & 7) == 0, (n_complex * b) % 64 == 0,
    //   and out_len >= q0 + 4 -> only allocate `8 * q0 + 64` bytes for the imaginary half!
    cmp  r13, 8
    jb   .Lfftcarry_alloc_full
    test r13b, 7
    jnz  .Lfftcarry_alloc_full
    cmp  r14, 16
    jb   .Lfftcarry_alloc_full
    cmp  r14, 24
    ja   .Lfftcarry_alloc_full
    mov  rax, r13
    imul rax, r14
    test al, 63
    jnz  .Lfftcarry_alloc_full
    shr  rax, 6                         // q0 = (n_complex * b) / 64
    lea  rcx, [rax + 4]
    cmp  r12, rcx
    jb   .Lfftcarry_alloc_full
    lea  rax, [8*rax + 95]
    and  rax, -64
    jmp  .Lfftcarry_probe

.Lfftcarry_alloc_full:
    // Dynamically allocate 64B-aligned `yi_buf` (`n_complex * 8` bytes, and 64 more for the
    // one-pass form's two halves) at [rsp] with 4 KiB stack probing
    lea  rax, [8*r13 + 127]
    and  rax, -64
    jz   .Lfftcarry_stk_ok
.Lfftcarry_probe:
    cmp  rax, 4096
    jbe  .Lfftcarry_probe_tail
    sub  rsp, 4096
    mov  qword ptr [rsp], 0
    sub  rax, 4096
    jmp  .Lfftcarry_probe
.Lfftcarry_probe_tail:
    sub  rsp, rax
    mov  qword ptr [rsp], 0
.Lfftcarry_stk_ok:
    mov  [rbx + 104], rsp               // yi_write_ptr = yi_buf base

    vpxorq zmm15, zmm15, zmm15          // zmm15 = max_err vector (8 lanes)
    mov  rax, 0x7FFFFFFFFFFFFFFF
    vpbroadcastq zmm14, rax             // zmm14 = abs mask for f64
    vmovdqa64 zmm12, [rip + .Lconst_idx_even]
    vmovdqa64 zmm13, [rip + .Lconst_idx_odd]

    cmp  r14, 8
    jb   .Lfftcarry_no_coal
    cmp  r14, 30
    ja   .Lfftcarry_no_coal
    vpbroadcastq zmm20, r14
    mov  eax, 1
    shlx rax, rax, r14
    dec  rax
    vpbroadcastq zmm21, rax
    vpxorq zmm22, zmm22, zmm22
    mov  eax, 0x80
    kmovw k1, eax
.Lfftcarry_no_coal:

    // Carry state across Pass 0 (real digits 0..n-1) and Pass 1 (imag digits n..2n-1):
    //   r8  = carry (signed i64)
    //   r9  = bit_buf (u64, holds r11 bits in [0..r11), high bits zero)
    //   r10 = out_limbs (*mut u64)
    //   r11 = bit_cnt (usize, 0..63)
    //   r15 = limb_idx (usize)
    xor  r8d,  r8d
    xor  r9d,  r9d
    mov  r10,  [rbx + 64]
    xor  r11d, r11d
    xor  r15d, r15d

    // Pass 0: Load `buf` and `inv_weights` ONCE, compute & round BOTH `yr` and `yi`,
    // save `yi` i64s to `yi_buf`, and carry-propagate `yr` with single-branch 64-bit packing!
    mov  rsi, [rbx + 72]                // buf
    mov  rdx, [rbx + 80]                // inv_weights
    mov  rcx, r13                       // remaining = n_complex
    cmp  rcx, 8
    jb   .Lfftcarry_p0_tail

    // 16..24 bits a digit, whole blocks of eight points, whole limbs a half: in one pass
    cmp  r14, 16
    jb   .Lfftcarry_vec8
    cmp  r14, 24
    ja   .Lfftcarry_vec8
    test r13b, 7
    jnz  .Lfftcarry_vec8
    mov  rax, r13
    imul rax, r14
    test al, 63
    jnz  .Lfftcarry_vec8
    shr  rax, 6
    mov  [rbx + 112], rax               // q0: the limbs each half fills
    lea  rdi, [rax + 4]
    cmp  r12, rdi
    jb   .Lfftcarry_fy_stack
    mov  r10, [rbx + 64]                // real half written directly into out_limbs!
    mov  r9,  rsp                       // imaginary half at [rsp]
    jmp  .Lfftcarry_fy_setup
.Lfftcarry_fy_stack:
    mov  r10, rsp                       // the real half's limbs, q0 and four of room
    lea  r9,  [rsp + 8*rax + 32]        // the imaginary half's
.Lfftcarry_fy_setup:
    vpternlogq zmm28, zmm28, zmm28, 0xFF
    vpxorq  zmm28, zmm28, zmm21         // ~(2^b - 1)
    // where a pair of digits starts among the bits of eight points: 0, 2b, 4b, 6b
    xor  edi, edi
    mov  [rbx + 0], rdi
    mov  [rbx + 32], rdi
    lea  edi, [r14 + r14]
    mov  [rbx + 8], rdi                 // 2b, in the first limb
    mov  [rbx + 40], rdi
    lea  edi, [4*r14 - 64]
    mov  [rbx + 16], rdi                // 4b, in the second
    mov  [rbx + 48], rdi
    lea  edi, [r14 + 2*r14]
    lea  edi, [2*rdi - 64]              // 6b, in the second limb up to 21 bits a digit
    vmovdqa64 zmm11, [rip + .Lconst_fy_idx2_two]
    mov  eax, 0x22
    cmp  r14, 22
    jb   1f
    sub  edi, 64                        // and in the third from 22
    vmovdqa64 zmm11, [rip + .Lconst_fy_idx2_three]
    xor  eax, eax
1:
    mov  [rbx + 24], rdi
    mov  [rbx + 56], rdi
    kmovw k5, eax
    vmovdqa64 zmm29, [rbx + 0]
    mov  qword ptr [rbx + 0], 63
    mov  qword ptr [rbx + 8], 0
    mov  eax, 64
    vpbroadcastq zmm30, rax
    vpsubq  zmm30, zmm30, zmm29
    vmovq   xmm26, rax
    vmovq   xmm9, rax                   // 64 less the bits used: none yet
    vpxor   xmm8, xmm8, xmm8
    vmovdqa64 zmm31, [rip + .Lconst_fy_idx1]
    vmovdqa64 zmm12, [rip + .Lconst_fy_gather]
    mov  eax, 0x77
    kmovw k4, eax
    mov  eax, 0x11
    kmovw k3, eax
    mov  eax, 0xEE
    kmovw k6, eax
    vpxorq  zmm23, zmm23, zmm23
    vpxorq  zmm24, zmm24, zmm24
    vpxorq  zmm25, zmm25, zmm25
    vpxorq  zmm27, zmm27, zmm27
    vpxorq  zmm7, zmm7, zmm7
    mov  dword ptr [rbx + 120], 4096     // the rounds beyond three that the call may take
    lea  r8d, [8*r14]                   // 8b
    mov  eax, r8d
    and  eax, 63
    vmovq xmm6, rax
    lea  r14, [rip + .Lconst_fy_acc]
    jmp  .Lfy_loop

.p2align 4
.Lfftcarry_vec8:
    // Load 8 complex numbers from buf and inv_weights (2 ZMMs each)
    vmovupd  zmm0, [rsi + 0]
    vmovupd  zmm1, [rdx + 0]
    vmovddup zmm2, zmm1
    vshufpd  zmm3, zmm1, zmm1, 0xFF
    vshufpd  zmm4, zmm0, zmm0, 0x55
    vmulpd   zmm4, zmm4, zmm3
    vfmaddsub213pd zmm0, zmm2, zmm4     // [yr0, yi0, yr1, yi1, yr2, yi2, yr3, yi3]

    vmovupd  zmm5, [rsi + 64]
    vmovupd  zmm6, [rdx + 64]
    vmovddup zmm7, zmm6
    vshufpd  zmm8, zmm6, zmm6, 0xFF
    vshufpd  zmm9, zmm5, zmm5, 0x55
    vmulpd   zmm9, zmm9, zmm8
    vfmaddsub213pd zmm5, zmm7, zmm9     // [yr4, yi4, yr5, yi5, yr6, yi6, yr7, yi7]

    vmovapd     zmm6, zmm0
    vpermt2pd   zmm0, zmm12, zmm5       // 8 real digits [yr0..yr7]
    vpermt2pd   zmm6, zmm13, zmm5       // 8 imag digits [yi0..yi7]

    vrndscalepd zmm1, zmm0, 8           // rr = round_ties_even(yr)
    vrndscalepd zmm7, zmm6, 8           // ri = round_ties_even(yi)
    vsubpd      zmm2, zmm0, zmm1
    vsubpd      zmm8, zmm6, zmm7
    vandpd      zmm2, zmm2, zmm14
    vandpd      zmm8, zmm8, zmm14
    vmaxpd      zmm2, zmm2, zmm8
    vmaxpd      zmm15, zmm15, zmm2      // track max_err across both yr and yi

    vcvttpd2qq  zmm1, zmm1              // 8 yr i64s
    vcvttpd2qq  zmm7, zmm7              // 8 yi i64s
    mov         [rbx + 96], rcx

    cmp  r14, 8
    jb   .Lfftcarry_p0_nocoal
    cmp  r14, 30
    ja   .Lfftcarry_p0_nocoal

    FFT_COALESCE8 zmm1, zmm3, zmm4, zmm5
    FFT_COALESCE8 zmm7, zmm3, zmm4, zmm5
    vmovdqa64   [rbx + 0], zmm1
    mov         rax, [rbx + 104]
    vmovdqa64   [rax], zmm7
    add         rax, 64
    mov         [rbx + 104], rax

    lea  ecx, [r14 + r14]               // ecx = 2*b in 16..60
    lea  rax, [r15 + 5]
    cmp  rax, r12
    ja   .Lfftcarry_prop4_safe

    .irp OFF, 0, 16, 32, 48
    mov  rax, [rbx + \OFF]
    add  rax, r8
    sarx r8,  rax, rcx
    bzhi rax, rax, rcx
    shlx rdi, rax, r11
    or   r9,  rdi
    mov  [r10 + 8*r15], r9
    mov  edi, 63
    sub  edi, r11d
    shr  rax, 1
    shrx rax, rax, rdi
    add  r11d, ecx
    mov  edi, r11d
    and  r11d, 63
    shr  edi, 6
    cmovnz r9, rax
    add  r15, rdi
    .endr
    add  r8, [rbx + 56]
    jmp  .Lfftcarry_after_prop8

.Lfftcarry_prop4_safe:
    .irp OFF, 0, 16, 32, 48
    mov  rax, [rbx + \OFF]
    add  rax, r8
    sarx r8,  rax, rcx
    bzhi rax, rax, rcx
    shlx rdi, rax, r11
    or   r9,  rdi
    add  r11, rcx
    cmp  r11, 64
    jb   1f
    cmp  r15, r12
    jae  2f
    mov  [r10 + 8*r15], r9
2:
    inc  r15
    sub  r11, 64
    mov  edi, ecx
    sub  edi, r11d
    shrx r9,  rax, rdi
1:
    .endr
    add  r8, [rbx + 56]
    jmp  .Lfftcarry_after_prop8

.Lfftcarry_p0_nocoal:
    vmovdqa64   [rbx + 0], zmm1
    mov         rax, [rbx + 104]
    vmovdqa64   [rax], zmm7
    add         rax, 64
    mov         [rbx + 104], rax

    xor  ecx, ecx                       // lane = 0..7
    cmp  r14, 64
    jae  .Lfftcarry_prop8
    lea  rax, [r15 + 8]
    cmp  rax, r12
    ja   .Lfftcarry_prop8

    .irp lane, 0, 1, 2, 3, 4, 5, 6, 7
    mov  rax, [rbx + 8*\lane]           // d (i64)
    add  rax, r8                        // val = d + carry
    sarx r8,  rax, r14                  // carry = val >> b (arithmetic, BMI2)
    bzhi rax, rax, r14                  // coeff = val & ((1 << b) - 1)
    shlx rdi, rax, r11                  // coeff << bit_cnt
    or   r9,  rdi
    mov  [r10 + 8*r15], r9
    mov  edi, 63
    sub  edi, r11d
    shr  rax, 1
    shrx rax, rax, rdi                  // hi_part = coeff >> (64 - bit_cnt)
    add  r11d, r14d                     // new_cnt = bit_cnt + b
    mov  edi, r11d
    and  r11d, 63
    shr  edi, 6                         // emit = new_cnt >> 6 in {0, 1}; ZF=0 iff emit==1
    cmovnz r9, rax
    add  r15, rdi
    .endr
    jmp  .Lfftcarry_after_prop8

.Lfftcarry_prop8:
    mov  rax, [rbx + 8*rcx]             // d (i64)
    add  rax, r8                        // val = d + carry
    sarx r8,  rax, r14                  // carry = val >> b (arithmetic, BMI2)
    bzhi rax, rax, r14                  // coeff = val & ((1 << b) - 1)
    shlx rdi, rax, r11                  // coeff << bit_cnt
    or   r9,  rdi
    add  r11, r14                       // bit_cnt += b
    cmp  r11, 64
    jb   .Lfftcarry_next_lane8
    cmp  r15, r12
    jae  .Lfftcarry_skip_store8
    mov  [r10 + 8*r15], r9
.Lfftcarry_skip_store8:
    inc  r15
    sub  r11, 64
    mov  edi, r14d
    sub  edi, r11d
    shrx r9,  rax, rdi
.Lfftcarry_next_lane8:
    inc  ecx
    cmp  ecx, 8
    jb   .Lfftcarry_prop8

.Lfftcarry_after_prop8:

    mov  rcx, [rbx + 96]
    lea  rsi, [rsi + 128]
    lea  rdx, [rdx + 128]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftcarry_vec8

.Lfftcarry_p0_tail:
    test rcx, rcx
    jz   .Lfftcarry_pass1
    mov  [rbx + 96], rcx
.Lfftcarry_p0_scalar:
    vmovsd      xmm0, [rsi + 0]         // zr
    vmovsd      xmm1, [rsi + 8]         // zi
    vmovsd      xmm2, [rdx + 0]         // wr
    vmovsd      xmm3, [rdx + 8]         // wi
    vmulsd      xmm4, xmm1, xmm3
    vfmsub231sd xmm4, xmm0, xmm2        // yr
    vmulsd      xmm7, xmm0, xmm3
    vfmadd231sd xmm7, xmm1, xmm2        // yi

    vrndscalesd xmm5, xmm4, xmm4, 8
    vrndscalesd xmm8, xmm7, xmm7, 8
    vsubsd      xmm6, xmm4, xmm5
    vsubsd      xmm9, xmm7, xmm8
    vandpd      xmm6, xmm6, xmm14
    vandpd      xmm9, xmm9, xmm14
    vmaxsd      xmm10, xmm10, xmm6      // not into xmm15: that would clear its other lanes
    vmaxsd      xmm10, xmm10, xmm9

    vcvttsd2si  rax, xmm8               // yi (i64)
    mov         rdi, [rbx + 104]
    mov         [rdi], rax
    add         rdi, 8
    mov         [rbx + 104], rdi

    vcvttsd2si  rax, xmm5               // yr (i64)
    add  rax, r8
    sarx r8,  rax, r14
    bzhi rax, rax, r14
    shlx rdi, rax, r11
    or   r9,  rdi
    add  r11, r14
    cmp  r11, 64
    jb   .Lfftcarry_p0_next1
    cmp  r15, r12
    jae  .Lfftcarry_p0_skip1
    mov  [r10 + 8*r15], r9
.Lfftcarry_p0_skip1:
    inc  r15
    sub  r11, 64
    mov  edi, r14d
    sub  edi, r11d
    shrx r9,  rax, rdi
.Lfftcarry_p0_next1:
    lea  rsi, [rsi + 16]
    lea  rdx, [rdx + 16]
    dec  qword ptr [rbx + 96]
    jnz  .Lfftcarry_p0_scalar

    // Pass 1: Pure GPR carry-propagation over pre-rounded `yi_buf` at [rsp]!
.Lfftcarry_pass1:
    mov  rsi, rsp                       // yi_buf
    mov  rcx, r13                       // n_complex
    test rcx, rcx
    jz   .Lfftcarry_after_pass1
    cmp  rcx, 8
    jb   .Lfftcarry_p1_loop

    cmp  r14, 8
    jb   .Lfftcarry_p1_check64
    cmp  r14, 30
    ja   .Lfftcarry_p1_check64
    lea  edx, [r14 + r14]               // edx = 2*b in 16..60

.p2align 4
.Lfftcarry_p1_fast4:
    lea  rax, [r15 + 5]
    cmp  rax, r12
    ja   .Lfftcarry_p1_safe4

    .irp OFF, 0, 16, 32, 48
    mov  rax, [rsi + \OFF]
    add  rax, r8
    sarx r8,  rax, rdx
    bzhi rax, rax, rdx
    shlx rdi, rax, r11
    or   r9,  rdi
    mov  [r10 + 8*r15], r9
    mov  edi, 63
    sub  edi, r11d
    shr  rax, 1
    shrx rax, rax, rdi
    add  r11d, edx
    mov  edi, r11d
    and  r11d, 63
    shr  edi, 6
    cmovnz r9, rax
    add  r15, rdi
    .endr
    add  r8, [rsi + 56]
    add  rsi, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftcarry_p1_fast4
    test rcx, rcx
    jz   .Lfftcarry_after_pass1
    jmp  .Lfftcarry_p1_loop

.Lfftcarry_p1_safe4:
    .irp OFF, 0, 16, 32, 48
    mov  rax, [rsi + \OFF]
    add  rax, r8
    sarx r8,  rax, rdx
    bzhi rax, rax, rdx
    shlx rdi, rax, r11
    or   r9,  rdi
    add  r11, rdx
    cmp  r11, 64
    jb   1f
    cmp  r15, r12
    jae  2f
    mov  [r10 + 8*r15], r9
2:
    inc  r15
    sub  r11, 64
    mov  edi, edx
    sub  edi, r11d
    shrx r9,  rax, rdi
1:
    .endr
    add  r8, [rsi + 56]
    add  rsi, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftcarry_p1_safe4
    test rcx, rcx
    jz   .Lfftcarry_after_pass1
    jmp  .Lfftcarry_p1_loop

.Lfftcarry_p1_check64:
    cmp  r14, 64
    jae  .Lfftcarry_p1_loop

.p2align 4
.Lfftcarry_p1_fast8:
    lea  rax, [r15 + 8]
    cmp  rax, r12
    ja   .Lfftcarry_p1_loop

    .irp OFF, 0, 8, 16, 24, 32, 40, 48, 56
    mov  rax, [rsi + \OFF]
    add  rax, r8
    sarx r8,  rax, r14
    bzhi rax, rax, r14
    shlx rdi, rax, r11
    or   r9,  rdi
    mov  [r10 + 8*r15], r9
    mov  edi, 63
    sub  edi, r11d
    shr  rax, 1
    shrx rax, rax, rdi
    add  r11d, r14d
    mov  edi, r11d
    and  r11d, 63
    shr  edi, 6
    cmovnz r9, rax
    add  r15, rdi
    .endr

    add  rsi, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftcarry_p1_fast8
    test rcx, rcx
    jz   .Lfftcarry_after_pass1

.p2align 4
.Lfftcarry_p1_loop:
    mov  rax, [rsi]
    add  rsi, 8
    add  rax, r8
    sarx r8,  rax, r14
    bzhi rax, rax, r14
    shlx rdi, rax, r11
    or   r9,  rdi
    add  r11, r14
    cmp  r11, 64
    jb   .Lfftcarry_p1_next
    cmp  r15, r12
    jae  .Lfftcarry_p1_skip
    mov  [r10 + 8*r15], r9
.Lfftcarry_p1_skip:
    inc  r15
    sub  r11, 64
    mov  edi, r14d
    sub  edi, r11d
    shrx r9,  rax, rdi
.Lfftcarry_p1_next:
    dec  rcx
    jnz  .Lfftcarry_p1_loop

.Lfftcarry_after_pass1:
    // Flush positive carry and remaining bit_buf into out_limbs
    xor  r10d, r10d
    cmp  r8,  0
    jle  .Lfftcarry_flush_buf
    shlx rdi, r8, r11
    or   r9,  rdi
    test r11, r11
    jz   .Lfftcarry_flush_buf
    mov  edi, 64
    sub  edi, r11d
    shrx r10, r8, rdi

.Lfftcarry_flush_buf:
    mov  rdi, [rbx + 64]
    cmp  r11, 0
    jne  .Lfftcarry_emit_last
    mov  rax, r9
    or   rax, r10
    jz   .Lfftcarry_zero_rem
.Lfftcarry_emit_last:
    cmp  r15, r12
    jae  .Lfftcarry_clamp_emit
    mov  [rdi + 8*r15], r9
    inc  r15
    test r10, r10
    jz   .Lfftcarry_zero_rem
    cmp  r15, r12
    jae  .Lfftcarry_clamp_emit
    mov  [rdi + 8*r15], r10
    inc  r15

.Lfftcarry_zero_rem:
    mov  r13, r15
    cmp  r15, r12
    jae  .Lfftcarry_clamp_emit
    vpxorq zmm0, zmm0, zmm0
    mov  rcx, r12
    sub  rcx, r15
    lea  rsi, [rdi + 8*r15]
    cmp  rcx, 8
    jb   .Lfftcarry_zrem_tail
.Lfftcarry_zrem_vec8:
    vmovdqu64 [rsi], zmm0
    add  rsi, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfftcarry_zrem_vec8
.Lfftcarry_zrem_tail:
    test rcx, rcx
    jz   .Lfftcarry_reduce_err
    xor  eax, eax
.Lfftcarry_zrem_loop:
    mov  [rsi], rax
    add  rsi, 8
    dec  rcx
    jnz  .Lfftcarry_zrem_loop
    jmp  .Lfftcarry_reduce_err

.Lfftcarry_clamp_emit:
    mov  r13, r12

.Lfftcarry_reduce_err:
    // Horizontal max of zmm15 -> xmm15[0]
    vextractf64x4 ymm0, zmm15, 1
    vmaxpd   ymm0, ymm0, ymm15
    vextractf128 xmm1, ymm0, 1
    vmaxpd   xmm0, xmm0, xmm1
    vshufpd  xmm1, xmm0, xmm0, 1
    vmaxsd   xmm0, xmm0, xmm1
    vmaxsd   xmm0, xmm0, xmm10
    mov  rcx, [rbx + 88]                // cfg
    vmovsd   [rcx + 32], xmm0           // cfg.max_err
    mov  [rcx + 24], r8                 // cfg.top_carry = the carry left after the last coefficient

    // Inline ZMM w0 reduction over emitted non-zero-padded limbs [0..r13) (zero call overhead,
    // zero trailing-zero scan, single vzeroupper in VEC_LEAVE):
    mov  r12, [rbx + 64]                // limbs = out_limbs
    mov  r9,  0x1FFFFFFFFFFFFFFF        // MOD_W0 = 2^61 - 1
    mov  r10, 0x03FFFFFFFFFFFFFF        // (1 << 58) - 1
    xor  eax, eax                       // w0 = 0
    test r13, r13
    jz   .Lfftcarry_w0_done

    mov  rcx, r13
    and  rcx, 7
    mov  r15, r13
    and  r15, -8                        // vec_n = emit_len & !7
    jz   .Lfftcarry_w0_peel_only
    test rcx, rcx
    jz   .Lfftcarry_w0_vec_init

.Lfftcarry_w0_peel_only:
    mov  r8,  r13
.Lfftcarry_w0_peel_loop:
    cmp  r8,  r15
    jbe  .Lfftcarry_w0_vec_check
    dec  r8
    mov  rdx, [r12 + 8*r8]
    mov  rsi, rdx
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx

    MOD61_SCALAR_STEP
    jmp  .Lfftcarry_w0_peel_loop

.Lfftcarry_w0_vec_check:
    test r15, r15
    jz   .Lfftcarry_w0_done

.Lfftcarry_w0_vec_init:
    vmovq        xmm0, rax
    vpbroadcastq zmm16, r9              // MOD_W0
    mov  rdx, 0x0000001FFFFFFFFF        // (1 << 37) - 1
    vpbroadcastq zmm17, rdx

    lea  rsi, [r12 + 8*r15 - 64]
    mov  rcx, r15
    shr  rcx, 3
    test cl, 1
    jz   .Lfftcarry_w0_pairs
    vmovdqu64 zmm1, [rsi]
    MOD61_VEC_ODD_BODY
    sub  rsi, 64
    dec  rcx
    jz   .Lfftcarry_w0_vec_done
.Lfftcarry_w0_pairs:
    vpxorq    zmm18, zmm18, zmm18
    mov  edx, 0x1FFF
    vpbroadcastq zmm19, rdx
.p2align 4
.Lfftcarry_w0_vec_loop:
    vmovdqu64 zmm4, [rsi]
    vmovdqu64 zmm1, [rsi - 64]
    MOD61_VEC_PAIR_BODY

    sub  rsi, 128
    sub  rcx, 2
    jnz  .Lfftcarry_w0_vec_loop

    vpandq    zmm2,  zmm18, zmm17
    vpsllq    zmm2,  zmm2,  24
    vpsrlq    zmm18, zmm18, 37
    vpaddq    zmm18, zmm18, zmm2
    vpaddq    zmm0,  zmm0,  zmm18
.Lfftcarry_w0_vec_done:
    vmovdqa64 [rbx + 0], zmm0
    xor  eax, eax
    mov  ecx, 7
.Lfftcarry_w0_hfold:
    mov  rsi, [rbx + 8*rcx]
    mov  rdx, rsi
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx

    MOD61_SCALAR_STEP
    sub  ecx, 1
    jnc  .Lfftcarry_w0_hfold

.Lfftcarry_w0_done:
    mov  rcx, [rbx + 88]
    mov  [rcx + 40], rax                // cfg.check_word = w0
    VEC_LEAVE

    FFT_CARRY_ONE_PASS

// All points done. What the top digit of the real half gave up belongs at the bottom of the
// imaginary half, whose own top digit's share is the carry out of the whole.
.Lfy_done:
    vpaddq    zmm16, zmm23, zmm24
    vpaddq    zmm16, zmm16, zmm25
    vextracti64x2 xmm16, zmm16, 3
    vmovq     rax, xmm16                // out of the real half
    vpextrq   r8, xmm16, 1              // out of the imaginary half
    vrangepd  zmm15, zmm15, zmm7, 0x0B
    cqo                                 // rdx = the limbs above rax: 0 or -1
    add  [r9], rax
    setc al
    xor  edi, edi
.Lfy_ripple:
    movzx ecx, al
    add  rcx, rdx                       // carry and limb above: nothing left when they cancel
    jz   .Lfy_copy
    inc  rdi
    cmp  rdi, r15
    jae  .Lfy_ripple_top
    add  al, 0xFF                       // the carry back into CF
    adc  [r9 + 8*rdi], rdx
    setc al
    jmp  .Lfy_ripple
.Lfy_ripple_top:
    add  r8, rcx                        // ran through the whole half: into the carry out
.Lfy_copy:
    // Copy imaginary half (and real half only if staged on stack) using 512-bit ZMM vectors
    mov  rdi, [rbx + 64]
    cmp  r10, rdi
    je   .Lfy_copy_imag_only
    cmp  r12, r15
    jbe  .Lfy_copy_real_only
    mov  rcx, r15
    mov  rsi, r10
    cmp  rcx, 8
    jb   .Lfy_copy_real_tail
.Lfy_copy_real_vec8:
    vmovdqu64 zmm0, [rsi]
    vmovdqu64 [rdi], zmm0
    add  rsi, 64
    add  rdi, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfy_copy_real_vec8
.Lfy_copy_real_tail:
    test rcx, rcx
    jz   .Lfy_copy_after_real
.Lfy_copy_real_s1:
    mov  rax, [rsi]
    mov  [rdi], rax
    add  rsi, 8
    add  rdi, 8
    dec  rcx
    jnz  .Lfy_copy_real_s1
.Lfy_copy_after_real:
    mov  rcx, r12
    sub  rcx, r15
    cmp  rcx, r15
    cmova rcx, r15
    mov  rsi, r9
    jmp  .Lfy_copy_vec
.Lfy_copy_real_only:
    mov  rcx, r12
    mov  rsi, r10
    jmp  .Lfy_copy_vec
.Lfy_copy_imag_only:
    lea  rdi, [rdi + 8*r15]
    mov  rcx, r12
    sub  rcx, r15
    cmp  rcx, r15
    cmova rcx, r15
    mov  rsi, r9
.Lfy_copy_vec:
    cmp  rcx, 32
    jb   .Lfy_copy_vec8
.p2align 4
.Lfy_copy_vec32:
    vmovdqu64 zmm0, [rsi + 0]
    vmovdqu64 zmm1, [rsi + 64]
    vmovdqu64 zmm2, [rsi + 128]
    vmovdqu64 zmm3, [rsi + 192]
    vmovdqu64 [rdi + 0],   zmm0
    vmovdqu64 [rdi + 64],  zmm1
    vmovdqu64 [rdi + 128], zmm2
    vmovdqu64 [rdi + 192], zmm3
    add  rsi, 256
    add  rdi, 256
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lfy_copy_vec32
.Lfy_copy_vec8:
    cmp  rcx, 8
    jb   .Lfy_copy_tail
.Lfy_copy_vec8_loop:
    vmovdqu64 zmm0, [rsi]
    vmovdqu64 [rdi], zmm0
    add  rsi, 64
    add  rdi, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lfy_copy_vec8_loop
.Lfy_copy_tail:
    test rcx, rcx
    jz   .Lfy_copy_done
.Lfy_copy_tail_loop:
    mov  rax, [rsi]
    mov  [rdi], rax
    add  rsi, 8
    add  rdi, 8
    dec  rcx
    jnz  .Lfy_copy_tail_loop
.Lfy_copy_done:
    // the old code's ending: a carry out above zero is one more limb, the rest of the output
    // zero, then the error and the check word
    add  r15, r15
    xor  r9d, r9d
    xor  r11d, r11d
    jmp  .Lfftcarry_after_pass1

// Too many digits did not settle in three rounds: the whole call again, digit by digit.
.Lfy_restart:
    mov  rsp, rbx
    lea  rax, [8*r13 + 127]
    and  rax, -64
    jz   .Lfy_restart_stk_ok
.Lfy_restart_probe:
    cmp  rax, 4096
    jbe  .Lfy_restart_probe_tail
    sub  rsp, 4096
    mov  qword ptr [rsp], 0
    sub  rax, 4096
    jmp  .Lfy_restart_probe
.Lfy_restart_probe_tail:
    sub  rsp, rax
    mov  qword ptr [rsp], 0
.Lfy_restart_stk_ok:
    mov  rcx, [rbx + 88]
    mov  r14, [rcx + 16]
    vmovdqa64 zmm12, [rip + .Lconst_idx_even]
    vpxorq zmm15, zmm15, zmm15
    xor  r8d,  r8d
    xor  r9d,  r9d
    mov  r10,  [rbx + 64]
    xor  r11d, r11d
    xor  r15d, r15d
    mov  [rbx + 104], rsp
    mov  rsi, [rbx + 72]
    mov  rdx, [rbx + 80]
    mov  rcx, r13
    jmp  .Lfftcarry_vec8

// ============================================================================
// 5. Family 3, NTT Kernels (8): 8 residues/ZMM, Radix-16 in ZMM0..ZMM31
// ============================================================================

// Four-vector (32-lane) f64 modular multiply helper saturating dual 512-bit FMA pipes.
// Scratch: zmm16..zmm19, zmm23..zmm26, masks k1..k4; constants zmm29=p, zmm30=inv_p, zmm31=0.0.
// Caller must NOT pass zmm16..19 or zmm23..26 as B (e.g. use zmm28).
.macro ZMM_MUL_MOD4 A0, A1, A2, A3, B
    vmulpd       zmm16, \A0, \B
    vmulpd       zmm17, \A1, \B
    vmulpd       zmm18, \A2, \B
    vmulpd       zmm19, \A3, \B
    vmulpd       zmm23, zmm16, zmm30
    vmulpd       zmm24, zmm17, zmm30
    vmulpd       zmm25, zmm18, zmm30
    vmulpd       zmm26, zmm19, zmm30
    vfmsub213pd  \A0, \B, zmm16
    vfmsub213pd  \A1, \B, zmm17
    vfmsub213pd  \A2, \B, zmm18
    vfmsub213pd  \A3, \B, zmm19
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8
    vrndscalepd  zmm26, zmm26, 8
    vfnmadd231pd zmm16, zmm23, zmm29
    vfnmadd231pd zmm17, zmm24, zmm29
    vfnmadd231pd zmm18, zmm25, zmm29
    vfnmadd231pd zmm19, zmm26, zmm29
    vaddpd       \A0, zmm16, \A0
    vaddpd       \A1, zmm17, \A1
    vaddpd       \A2, zmm18, \A2
    vaddpd       \A3, zmm19, \A3
    vcmppd       k1, \A0, zmm31, 1
    vcmppd       k2, \A1, zmm31, 1
    vcmppd       k3, \A2, zmm31, 1
    vcmppd       k4, \A3, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
    vaddpd       \A2 {k3}, \A2, zmm29
    vaddpd       \A3 {k4}, \A3, zmm29
.endm


// Lazy step of the Horner chain over 48-bit chunks, for p > 2^48 (zmm29 = p, \KP = 2^48 * inv_p):
// zmm16..19 = zmm0..3 * 2^48 - q * p with q the rounded quotient. \K holds 2^48 (exact power of 2),
// so fl((zmm0 * 2^48) * inv_p) == fl(zmm0 * (2^48 * inv_p)) bit-for-bit, breaking the serial H -> Q
// dependency (-3 cycles per step!). Scratch: zmm23..26.
.macro ZMM_MUL48_LAZY4 K, KP
    vmulpd       zmm16, zmm0, \K
    vmulpd       zmm17, zmm1, \K
    vmulpd       zmm18, zmm2, \K
    vmulpd       zmm19, zmm3, \K
    vmulpd       zmm23, zmm0, \KP
    vmulpd       zmm24, zmm1, \KP
    vmulpd       zmm25, zmm2, \KP
    vmulpd       zmm26, zmm3, \KP
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8
    vrndscalepd  zmm26, zmm26, 8
    vfnmadd231pd zmm16, zmm23, zmm29
    vfnmadd231pd zmm17, zmm24, zmm29
    vfnmadd231pd zmm18, zmm25, zmm29
    vfnmadd231pd zmm19, zmm26, zmm29
.endm

// One step of the chain: zmm0..3 = zmm0..3 * 2^48 + the chunks at \SRC, lazy.
.macro ZMM_HORNER48_LAZY4 K, KP, SRC
    ZMM_MUL48_LAZY4 \K, \KP
    vaddpd       zmm0, zmm16, [\SRC + 0]
    vaddpd       zmm1, zmm17, [\SRC + 64]
    vaddpd       zmm2, zmm18, [\SRC + 128]
    vaddpd       zmm3, zmm19, [\SRC + 192]
.endm

// \A0..\A3 += p where negative; -= p where p or more (zmm31 = 0.0).
.macro ZMM_FIX_NEG4 A0, A1, A2, A3
    vcmppd       k1, \A0, zmm31, 1
    vcmppd       k2, \A1, zmm31, 1
    vcmppd       k3, \A2, zmm31, 1
    vcmppd       k4, \A3, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
    vaddpd       \A2 {k3}, \A2, zmm29
    vaddpd       \A3 {k4}, \A3, zmm29
.endm

.macro ZMM_FIX_GE4 A0, A1, A2, A3
    vcmppd       k1, \A0, zmm29, 13
    vcmppd       k2, \A1, zmm29, 13
    vcmppd       k3, \A2, zmm29, 13
    vcmppd       k4, \A3, zmm29, 13
    vsubpd       \A0 {k1}, \A0, zmm29
    vsubpd       \A1 {k2}, \A1, zmm29
    vsubpd       \A2 {k3}, \A2, zmm29
    vsubpd       \A3 {k4}, \A3, zmm29
.endm

// The last step of the chain: zmm0..3 = (zmm0..3 * 2^48 + the chunks at \SRC) mod p, in [0, p).
.macro ZMM_HORNER48_LAST4 K, KP, SRC
    ZMM_MUL48_LAZY4 \K, \KP
    ZMM_FIX_NEG4 zmm16, zmm17, zmm18, zmm19
    vaddpd       zmm0, zmm16, [\SRC + 0]
    vaddpd       zmm1, zmm17, [\SRC + 64]
    vaddpd       zmm2, zmm18, [\SRC + 128]
    vaddpd       zmm3, zmm19, [\SRC + 192]
    ZMM_FIX_GE4 zmm0, zmm1, zmm2, zmm3
.endm

// [12] ntt_split(dst: rdi, limbs: rsi, cfg: rdx)
// NttSplitCfg: in_limbs@0, start_coeff@8, count@16, coeff_bits@24,
//              col_stride@32, cols_per_row@40, p@48, inv_p@56, mode@64
LOCAL_FN supi_k_ntt_split
    VEC_ENTER_FAST
    mov  r8,  [rdx + 16]                // count
    test r8,  r8
    jz   .Lnttsplit_fast_done
    cmp  qword ptr [rdx + 64], 2        // NTT_SPLIT_MODE_REDUCE_PLANAR
    je   .Lnttsplit_reduce_entry
.if SUPI_OS == 1
    sub  rsp, 168
    vmovups xmmword ptr [rbp - 72],  xmm6
    vmovups xmmword ptr [rbp - 88],  xmm7
    vmovups xmmword ptr [rbp - 104], xmm8
    vmovups xmmword ptr [rbp - 120], xmm9
    vmovups xmmword ptr [rbp - 136], xmm10
    vmovups xmmword ptr [rbp - 152], xmm11
    vmovups xmmword ptr [rbp - 168], xmm12
    vmovups xmmword ptr [rbp - 184], xmm13
    vmovups xmmword ptr [rbp - 200], xmm14
    vmovups xmmword ptr [rbp - 216], xmm15
.endif
    sub  rsp, 2880
    and  rsp, -64
    mov  qword ptr [rsp], 0
    cmp  qword ptr [rdx + 64], 1        // NTT_SPLIT_MODE_EXTRACT_PLANAR
    je   .Lnttsplit_extract_entry

    mov  [rsp + 192], rdi               // dst
    mov  [rsp + 200], rsi               // limbs
    mov  [rsp + 208], rdx               // cfg
    mov  r9,  [rdx + 0]                 // in_limbs
    mov  [rsp + 216], r9
    shl  r9,  6
    mov  [rsp + 224], r9                // total_in_bits = in_limbs * 64

    mov  r10, [rdx + 24]                // b = coeff_bits
    lea  rax, [r10 + 31]
    shr  rax, 5                         // num_chunks = (b + 31) / 32
    mov  [rsp + 232], rax
    lea  rax, [r10 + 47]
    xor  edx, edx
    mov  ecx, 48
    div  rcx
    mov  [rsp + 280], rax               // num_chunks_48 = (b + 47) / 48
    mov  rdx, [rsp + 208]

    vbroadcastsd zmm29, [rdx + 48]      // p
    vbroadcastsd zmm30, [rdx + 56]      // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0

    // Compute two32_mod -> zmm28, two48_mod -> zmm19, mask48 -> zmm18, use_48bit -> [rsp + 264]
    vcvttsd2usi rcx, [rdx + 48]         // p_u64
    mov  eax, 1
    shl  rax, 32
    xor  edx, edx
    div  rcx                            // rdx = 2^32 % p_u64
    vcvtusi2sd xmm0, xmm0, rdx
    vbroadcastsd zmm28, xmm0            // zmm28 = two32_mod

    mov  eax, 1
    shl  rax, 48
    xor  r8d, r8d
    cmp  rcx, rax
    seta r8b
    mov  [rsp + 264], r8                // use_48bit = (p_u64 > 2^48)
    lea  rdi, [rax - 1]
    vpbroadcastq zmm18, rdi             // zmm18 = (1 << 48) - 1
    xor  edx, edx
    div  rcx                            // rdx = 2^48 % p_u64
    vcvtusi2sd xmm0, xmm0, rdx
    vbroadcastsd zmm19, xmm0            // zmm19 = two48_mod
    vmulsd       xmm0, xmm0, xmm30      // two48_wp = two48_mod * inv_p
    vmovsd       [rsp + 288], xmm0

    // Precompute ZMM constants & reduction mode for vectorized b <= 128 fast paths:
    //   zmm18 = broadcast((1u64 << 48) - 1)
    //   zmm19 = broadcast(two48_mod)
    //   zmm21 = broadcast(hi_mask for 65 <= b <= 128)
    //   zmm22 = broadcast(1)
    //   zmm23 = broadcast(64)
    //   zmm24 = broadcast(63)
    //   zmm25 = [0, b, 2*b, 3*b, 4*b, 5*b, 6*b, 7*b]
    //   zmm26 = broadcast(0xFFFF_FFFF)
    //   zmm27 = broadcast((b >= 64) ? u64::MAX : ((1u64 << b) - 1))
    //   [rsp + 256] = mode (0: b<=52 && 2^b<=p; 1: b<=52 && 2^b<=2*p; 2: split)
    vmovdqa64    zmm25, [rip + .Lconst_idx_even]
    vpsrlq       zmm25, zmm25, 1
    vpbroadcastq zmm23, r10
    vpmullq      zmm25, zmm25, zmm23
    mov  eax, 1
    vpbroadcastq zmm22, rax
    mov  eax, 64
    vpbroadcastq zmm23, rax
    mov  eax, 63
    vpbroadcastq zmm24, rax
    mov  eax, 0xFFFFFFFF
    vpbroadcastq zmm26, rax
    mov  rax, -1
    cmp  r10, 64
    jae  .Lnttsplit_init_mask_ok
    bzhi rax, rax, r10
.Lnttsplit_init_mask_ok:
    vpbroadcastq zmm27, rax
    cmp  r10, 64
    jbe  .Lnttsplit_init_hi96_done
    cmp  r10, 128
    ja   .Lnttsplit_init_hi160
    mov  rax, -1
    cmp  r10, 128
    je   .Lnttsplit_init_hi_set
    lea  r8d, [r10d - 64]
    bzhi rax, rax, r8
    jmp  .Lnttsplit_init_hi_set
.Lnttsplit_init_hi160:
    cmp  r10, 192
    ja   .Lnttsplit_init_hi208
    mov  rax, -1
    cmp  r10, 192
    je   .Lnttsplit_init_hi_set
    lea  r8d, [r10d - 128]
    bzhi rax, rax, r8
    jmp  .Lnttsplit_init_hi_set
.Lnttsplit_init_hi208:
    cmp  r10, 240
    ja   .Lnttsplit_init_hi384
    mov  rax, -1
    lea  r8d, [r10d - 192]
    bzhi rax, rax, r8
.Lnttsplit_init_hi_set:
    vpbroadcastq zmm21, rax
    jmp  .Lnttsplit_init_hi96_done
.Lnttsplit_init_hi384:
    cmp  r10, 432
    ja   .Lnttsplit_init_hi96_done
    mov  rax, -1
    cmp  r10, 256
    jae  .Lnttsplit_init_u3_ok
    lea  r8d, [r10d - 192]
    bzhi rax, rax, r8
.Lnttsplit_init_u3_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2624], zmm0
    xor  eax, eax
    cmp  r10, 256
    jbe  .Lnttsplit_init_u4_ok
    mov  rax, -1
    cmp  r10, 320
    jae  .Lnttsplit_init_u4_ok
    lea  r8d, [r10d - 256]
    bzhi rax, rax, r8
.Lnttsplit_init_u4_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2688], zmm0
    xor  eax, eax
    cmp  r10, 320
    jbe  .Lnttsplit_init_u5_ok
    mov  rax, -1
    cmp  r10, 384
    jae  .Lnttsplit_init_u5_ok
    lea  r8d, [r10d - 320]
    bzhi rax, rax, r8
.Lnttsplit_init_u5_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2752], zmm0
    xor  eax, eax
    cmp  r10, 384
    jbe  .Lnttsplit_init_u6_ok
    mov  rax, -1
    lea  r8d, [r10d - 384]
    bzhi rax, rax, r8
.Lnttsplit_init_u6_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2816], zmm0
.Lnttsplit_init_hi96_done:
    mov  eax, 16
    mov  [rsp + 272], rax
    vpbroadcastq zmm20, rax

    mov  eax, 2                         // default mode = 2
    cmp  r10, 52
    ja   .Lnttsplit_init_mode_ok
    mov  edx, 1
    shlx rdx, rdx, r10                  // 2^b (exact, <= 2^52)
    cmp  rdx, rcx                       // 2^b <= p_u64 ?
    ja   .Lnttsplit_check_mode1
    xor  eax, eax                       // mode = 0 (direct vcvtuqq2pd!)
    jmp  .Lnttsplit_init_mode_ok
.Lnttsplit_check_mode1:
    mov  rdi, rcx
    shl  rdi, 1                         // 2 * p_u64 (< 2^54)
    cmp  rdx, rdi
    ja   .Lnttsplit_init_mode_ok
    mov  eax, 1                         // mode = 1 (single conditional subtract!)
.Lnttsplit_init_mode_ok:
    mov  [rsp + 256], rax

    mov  rdx, [rsp + 208]
    mov  r11, [rdx + 8]                 // start_coeff
    mov  r12, [rdx + 32]                // col_stride
    mov  r13, [rdx + 40]                // cols_per_row

    xor  r14d, r14d                     // out_pos = 0
    xor  r15d, r15d                     // cur_col = 0 (used when col_stride != 0)
    mov  rbx, r11                       // cur_row_base = start_coeff

.macro SPLIT64_VEC8 OUT_Z, TMP_Z
    mov  rax, rdx
    shr  rax, 6
    mov  ecx, edx
    and  ecx, 63
    vpbroadcastq zmm8,  rcx
    vpaddq       zmm8,  zmm8,  zmm25
    vpsrlq       zmm9,  zmm8,  6
    vpandq       zmm8,  zmm8,  zmm24
    vmovdqu64    zmm10, [rsi + 8*rax]
    vmovdqu64    zmm11, [rsi + 8*rax + 8]
    vpermq       \OUT_Z, zmm9, zmm10
    vpermq       \TMP_Z, zmm9, zmm11
    vpsrlvq      \OUT_Z, \OUT_Z, zmm8
    vpsubq       zmm12, zmm23, zmm8
    vpsllvq      \TMP_Z, \TMP_Z, zmm12
    vporq        \OUT_Z, \OUT_Z, \TMP_Z
    vpandq       \OUT_Z, \OUT_Z, zmm27
    add  rdx, r8
.endm

.macro SPLIT96_VEC8 HI_Z, LO_Z
    mov  rax, rdx
    shr  rax, 6
    mov  ecx, edx
    and  ecx, 63
    vpbroadcastq zmm8,  rcx
    vpaddq       zmm8,  zmm8,  zmm25
    vpsrlq       zmm9,  zmm8,  6
    vpandq       zmm8,  zmm8,  zmm24
    vpsubq       zmm10, zmm23, zmm8
    vmovdqu64    zmm11, [rsi + 8*rax + 0]
    vmovdqu64    zmm12, [rsi + 8*rax + 64]
    vmovdqa64    zmm13, zmm11
    vpermt2q     zmm13, zmm9,  zmm12
    vpaddq       zmm16, zmm9,  zmm22
    vmovdqa64    zmm14, zmm11
    vpermt2q     zmm14, zmm16, zmm12
    vpaddq       zmm16, zmm16, zmm22
    vmovdqa64    zmm15, zmm11
    vpermt2q     zmm15, zmm16, zmm12
    vpsrlvq      zmm13, zmm13, zmm8
    vpsllvq      zmm17, zmm14, zmm10
    vporq        zmm17, zmm13, zmm17
    vpsrlvq      zmm14, zmm14, zmm8
    vpsllvq      zmm15, zmm15, zmm10
    vporq        \HI_Z, zmm14, zmm15
    vpandq       \HI_Z, \HI_Z, zmm21
    vpandq       \LO_Z, zmm17, zmm18
    vpsrlq       zmm8,  zmm17, 48
    vpsllq       \HI_Z, \HI_Z, 16
    vporq        \HI_Z, \HI_Z, zmm8
    add  rdx, r8
.endm

.macro TRANSPOSE4_VEC8
    // Load 4 contiguous u64 words per lane across 8 strided lanes using only rax, rcx and
    // transpose in-register into zmm4=W0, zmm5=W1, zmm6=W2, zmm7=W3 (advances rdx += 8*r10).
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    ymm4, [rsi + 8*rax]
    lea          rcx, [rdx + 2*r10]
    shr          rcx, 6
    vinserti64x4 zmm4, zmm4, [rsi + 8*rcx], 1

    lea          rax, [rdx + r10]
    shr          rax, 6
    vmovdqu64    ymm5, [rsi + 8*rax]
    lea          rcx, [rdx + 2*r10]
    add          rcx, r10
    shr          rcx, 6
    vinserti64x4 zmm5, zmm5, [rsi + 8*rcx], 1

    lea          rdx, [rdx + 4*r10]
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    ymm6, [rsi + 8*rax]
    lea          rcx, [rdx + 2*r10]
    shr          rcx, 6
    vinserti64x4 zmm6, zmm6, [rsi + 8*rcx], 1

    lea          rax, [rdx + r10]
    shr          rax, 6
    vmovdqu64    ymm7, [rsi + 8*rax]
    lea          rcx, [rdx + 2*r10]
    add          rcx, r10
    shr          rcx, 6
    vinserti64x4 zmm7, zmm7, [rsi + 8*rcx], 1
    lea          rdx, [rdx + 4*r10]

    vpunpcklqdq  zmm11, zmm4, zmm5
    vpunpckhqdq  zmm12, zmm4, zmm5
    vpunpcklqdq  zmm13, zmm6, zmm7
    vpunpckhqdq  zmm14, zmm6, zmm7
    vshufi64x2   zmm4,  zmm11, zmm13, 0x88
    vshufi64x2   zmm5,  zmm12, zmm14, 0x88
    vshufi64x2   zmm6,  zmm11, zmm13, 0xDD
    vshufi64x2   zmm7,  zmm12, zmm14, 0xDD
.endm

.macro SPLIT128_VEC8 C2_Z, C1_DST, C0_DST
    mov  rax, rdx
    shr  rax, 6
    mov  ecx, edx
    and  ecx, 63
    vpbroadcastq zmm8,  rcx
    vpaddq       zmm8,  zmm8,  zmm25
    vpsrlq       zmm9,  zmm8,  6
    vpandq       zmm8,  zmm8,  zmm24
    vpsubq       zmm10, zmm23, zmm8
    vmovdqu64    zmm11, [rsi + 8*rax + 0]
    vmovdqu64    zmm12, [rsi + 8*rax + 64]
    vmovdqu64    zmm13, [rsi + 8*rax + 16]
    vmovdqu64    zmm14, [rsi + 8*rax + 80]
    vmovdqa64    zmm15, zmm11
    vpermt2q     zmm15, zmm9,  zmm12
    vpaddq       zmm16, zmm9,  zmm22
    vmovdqa64    zmm17, zmm11
    vpermt2q     zmm17, zmm16, zmm12
    vmovdqa64    zmm16, zmm13
    vpermt2q     zmm16, zmm9,  zmm14
    vpsrlvq      zmm15, zmm15, zmm8
    vpsllvq      zmm20, zmm17, zmm10
    vporq        zmm15, zmm15, zmm20
    vpsrlvq      zmm17, zmm17, zmm8
    vpsllvq      zmm16, zmm16, zmm10
    vporq        zmm17, zmm17, zmm16
    vpandq       zmm17, zmm17, zmm21
    vpandq       zmm20, zmm15, zmm18
    vcvtuqq2pd   zmm20, zmm20
    vmovupd      \C0_DST, zmm20
    vpsrlq       zmm15, zmm15, 48
    vpsllq       zmm16, zmm17, 16
    vporq        zmm15, zmm15, zmm16
    vpandq       zmm15, zmm15, zmm18
    vcvtuqq2pd   zmm15, zmm15
    vmovupd      \C1_DST, zmm15
    vpsrlq       \C2_Z, zmm17, 32
    vcvtuqq2pd   \C2_Z, \C2_Z
    add  rdx, r8
.endm

.macro SPLIT160_VEC8 RAW_C2_Z, C1_DST, C0_DST
    mov          ecx, edx
    and          ecx, 63
    vpbroadcastq zmm8,  rcx
    vpaddq       zmm8,  zmm8,  zmm25
    vpandq       zmm8,  zmm8,  zmm24
    vpsubq       zmm10, zmm23, zmm8
    TRANSPOSE4_VEC8
    vpsrlvq      zmm14, zmm4,  zmm8
    vpsllvq      zmm11, zmm5,  zmm10
    vporq        zmm14, zmm14, zmm11
    vpsrlvq      zmm15, zmm5,  zmm8
    vpsllvq      zmm11, zmm6,  zmm10
    vporq        zmm15, zmm15, zmm11
    vpsrlvq      zmm16, zmm6,  zmm8
    vpsllvq      zmm17, zmm7,  zmm10
    vporq        zmm16, zmm16, zmm17
    vpandq       zmm16, zmm16, zmm21
    vpandq       zmm11, zmm14, zmm18
    vcvtuqq2pd   zmm11, zmm11
    vmovupd      \C0_DST, zmm11
    vpsrlq       zmm14, zmm14, 48
    vpsllq       zmm11, zmm15, 16
    vporq        zmm14, zmm14, zmm11
    vpandq       zmm14, zmm14, zmm18
    vcvtuqq2pd   zmm14, zmm14
    vmovupd      \C1_DST, zmm14
    vpsrlq       zmm15, zmm15, 32
    vpsllq       zmm16, zmm16, 32
    vporq        \RAW_C2_Z, zmm15, zmm16
.endm

.macro SPLIT192_VEC8 C3_Z, C2_DST, C1_DST, C0_DST
    mov          ecx, edx
    and          ecx, 63
    vpbroadcastq zmm8,  rcx
    vpaddq       zmm8,  zmm8,  zmm25
    vpandq       zmm8,  zmm8,  zmm24
    vpsubq       zmm10, zmm23, zmm8
    TRANSPOSE4_VEC8
    vpsrlvq      zmm11, zmm4,  zmm8
    vpsllvq      zmm16, zmm5,  zmm10
    vporq        zmm11, zmm11, zmm16
    vpsrlvq      zmm12, zmm5,  zmm8
    vpsllvq      zmm16, zmm6,  zmm10
    vporq        zmm12, zmm12, zmm16
    vpsrlvq      zmm13, zmm6,  zmm8
    vpsllvq      zmm14, zmm7,  zmm10
    vporq        zmm13, zmm13, zmm14
    vpandq       zmm13, zmm13, zmm21
    vpandq       zmm16, zmm11, zmm18
    vcvtuqq2pd   zmm16, zmm16
    vmovupd      \C0_DST, zmm16
    vpsrlq       zmm11, zmm11, 48
    vpsllq       zmm16, zmm12, 16
    vporq        zmm11, zmm11, zmm16
    vpandq       zmm11, zmm11, zmm18
    vcvtuqq2pd   zmm11, zmm11
    vmovupd      \C1_DST, zmm11
    vpsrlq       zmm12, zmm12, 32
    vpsllq       zmm16, zmm13, 32
    vporq        zmm12, zmm12, zmm16
    vpandq       zmm12, zmm12, zmm18
    vcvtuqq2pd   zmm12, zmm12
    vmovupd      \C2_DST, zmm12
    vpsrlq       \C3_Z, zmm13, 16
    vcvtuqq2pd   \C3_Z, \C3_Z
.endm

.macro SPLIT208_VEC8 C4_Z, C3_DST, C2_DST, C1_DST, C0_DST
    mov          rax, rdx
    shr          rax, 6
    mov          ecx, edx
    and          ecx, 63
    vpbroadcastq zmm8,  rcx
    vpaddq       zmm9,  zmm8,  zmm25
    vpandq       zmm8,  zmm9,  zmm24
    vpsrlq       zmm9,  zmm9,  6
    vpsubq       zmm10, zmm23, zmm8
    vmovdqu64    zmm11, [rsi + 8*rax + 32]
    vmovdqu64    zmm12, [rsi + 8*rax + 96]
    vmovdqu64    zmm13, [rsi + 8*rax + 160]
    vmovdqu64    zmm14, [rsi + 8*rax + 224]
    vpermt2q     zmm11, zmm9,  zmm12
    vpermt2q     zmm13, zmm9,  zmm14
    vptestmq     k1,    zmm9,  zmm20
    vpblendmq    zmm15 {k1}, zmm11, zmm13
    TRANSPOSE4_VEC8
    vpsrlvq      zmm11, zmm4,  zmm8
    vpsllvq      zmm16, zmm5,  zmm10
    vporq        zmm11, zmm11, zmm16
    vpsrlvq      zmm12, zmm5,  zmm8
    vpsllvq      zmm16, zmm6,  zmm10
    vporq        zmm12, zmm12, zmm16
    vpsrlvq      zmm13, zmm6,  zmm8
    vpsllvq      zmm16, zmm7,  zmm10
    vporq        zmm13, zmm13, zmm16
    vpsrlvq      zmm14, zmm7,  zmm8
    vpsllvq      zmm15, zmm15, zmm10
    vporq        zmm14, zmm14, zmm15
    vpandq       \C4_Z, zmm14, zmm21
    vcvtuqq2pd   \C4_Z, \C4_Z
    vpandq       zmm16, zmm11, zmm18
    vcvtuqq2pd   zmm16, zmm16
    vmovupd      \C0_DST, zmm16
    vpsrlq       zmm11, zmm11, 48
    vpsllq       zmm16, zmm12, 16
    vporq        zmm11, zmm11, zmm16
    vpandq       zmm11, zmm11, zmm18
    vcvtuqq2pd   zmm11, zmm11
    vmovupd      \C1_DST, zmm11
    vpsrlq       zmm12, zmm12, 32
    vpsllq       zmm16, zmm13, 32
    vporq        zmm12, zmm12, zmm16
    vpandq       zmm12, zmm12, zmm18
    vcvtuqq2pd   zmm12, zmm12
    vmovupd      \C2_DST, zmm12
    vpsrlq       zmm13, zmm13, 16
    vcvtuqq2pd   zmm13, zmm13
    vmovupd      \C3_DST, zmm13
.endm

.macro SPLIT384_VEC8 BASE_OFF, STRIDE
    mov          ecx, edx
    and          ecx, 63
    vpbroadcastq zmm8, rcx
    vpaddq       zmm8, zmm8, zmm25
    vpandq       zmm8, zmm8, zmm24
    vpsubq       zmm9, zmm23, zmm8
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm0, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm1, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm2, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm3, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm4, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm5, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm6, [rsi + 8*rax]
    add          rdx, r10
    mov          rax, rdx
    shr          rax, 6
    vmovdqu64    zmm7, [rsi + 8*rax]
    add          rdx, r10
    vpunpcklqdq  zmm10, zmm0, zmm1
    vpunpckhqdq  zmm11, zmm0, zmm1
    vpunpcklqdq  zmm12, zmm2, zmm3
    vpunpckhqdq  zmm13, zmm2, zmm3
    vpunpcklqdq  zmm14, zmm4, zmm5
    vpunpckhqdq  zmm15, zmm4, zmm5
    vpunpcklqdq  zmm16, zmm6, zmm7
    vpunpckhqdq  zmm17, zmm6, zmm7
    vshufi64x2   zmm0, zmm10, zmm12, 0x44
    vshufi64x2   zmm2, zmm10, zmm12, 0xEE
    vshufi64x2   zmm4, zmm14, zmm16, 0x44
    vshufi64x2   zmm6, zmm14, zmm16, 0xEE
    vshufi64x2   zmm1, zmm11, zmm13, 0x44
    vshufi64x2   zmm3, zmm11, zmm13, 0xEE
    vshufi64x2   zmm5, zmm15, zmm17, 0x44
    vshufi64x2   zmm7, zmm15, zmm17, 0xEE
    vshufi64x2   zmm10, zmm0, zmm4, 0x88
    vshufi64x2   zmm12, zmm0, zmm4, 0xDD
    vshufi64x2   zmm14, zmm2, zmm6, 0x88
    vshufi64x2   zmm16, zmm2, zmm6, 0xDD
    vshufi64x2   zmm11, zmm1, zmm5, 0x88
    vshufi64x2   zmm13, zmm1, zmm5, 0xDD
    vshufi64x2   zmm15, zmm3, zmm7, 0x88
    vshufi64x2   zmm17, zmm3, zmm7, 0xDD
    vpsrlvq      zmm6, zmm16, zmm8
    vpsllvq      zmm7, zmm17, zmm9
    vporq        zmm6, zmm6, zmm7
    vpandq       zmm6, zmm6, [rsp + 2816]
    vmovdqu64    [rsp + \BASE_OFF + 8*\STRIDE], zmm6
    vpsrlvq      zmm0, zmm10, zmm8
    vpsllvq      zmm17, zmm11, zmm9
    vporq        zmm0, zmm0, zmm17
    vpsrlvq      zmm1, zmm11, zmm8
    vpsllvq      zmm17, zmm12, zmm9
    vporq        zmm1, zmm1, zmm17
    vpsrlvq      zmm2, zmm12, zmm8
    vpsllvq      zmm17, zmm13, zmm9
    vporq        zmm2, zmm2, zmm17
    vpsrlvq      zmm3, zmm13, zmm8
    vpsllvq      zmm17, zmm14, zmm9
    vporq        zmm3, zmm3, zmm17
    vpsrlvq      zmm4, zmm14, zmm8
    vpsllvq      zmm17, zmm15, zmm9
    vporq        zmm4, zmm4, zmm17
    vpsrlvq      zmm5, zmm15, zmm8
    vpsllvq      zmm17, zmm16, zmm9
    vporq        zmm5, zmm5, zmm17
    vpandq       zmm3, zmm3, [rsp + 2624]
    vpandq       zmm4, zmm4, [rsp + 2688]
    vpandq       zmm5, zmm5, [rsp + 2752]
    vpandq       zmm6, zmm0, zmm18
    vmovdqu64    [rsp + \BASE_OFF + 0*\STRIDE], zmm6
    vpsrlq       zmm6, zmm0, 48
    vpsllq       zmm7, zmm1, 16
    vporq        zmm6, zmm6, zmm7
    vpandq       zmm6, zmm6, zmm18
    vmovdqu64    [rsp + \BASE_OFF + 1*\STRIDE], zmm6
    vpsrlq       zmm6, zmm1, 32
    vpsllq       zmm7, zmm2, 32
    vporq        zmm6, zmm6, zmm7
    vpandq       zmm6, zmm6, zmm18
    vmovdqu64    [rsp + \BASE_OFF + 2*\STRIDE], zmm6
    vpsrlq       zmm6, zmm2, 16
    vmovdqu64    [rsp + \BASE_OFF + 3*\STRIDE], zmm6
    vpandq       zmm6, zmm3, zmm18
    vmovdqu64    [rsp + \BASE_OFF + 4*\STRIDE], zmm6
    vpsrlq       zmm6, zmm3, 48
    vpsllq       zmm7, zmm4, 16
    vporq        zmm6, zmm6, zmm7
    vpandq       zmm6, zmm6, zmm18
    vmovdqu64    [rsp + \BASE_OFF + 5*\STRIDE], zmm6
    vpsrlq       zmm6, zmm4, 32
    vpsllq       zmm7, zmm5, 32
    vporq        zmm6, zmm6, zmm7
    vpandq       zmm6, zmm6, zmm18
    vmovdqu64    [rsp + \BASE_OFF + 6*\STRIDE], zmm6
    vpsrlq       zmm6, zmm5, 16
    vmovdqu64    [rsp + \BASE_OFF + 7*\STRIDE], zmm6
.endm

.p2align 6
.Lnttsplit_batch_loop:
    mov  rcx, [rsp + 208]
    mov  rax, [rcx + 16]                // count
    sub  rax, r14                       // rem = count - out_pos
    jz   .Lnttsplit_done

    // Ultra-fast 32-lane (4-ZMM) path saturating both 512-bit FMA pipes when rem >= 32:
    cmp  rax, 32
    jb   .Lnttsplit_try8
    mov  ecx, 33                        // limb margin for 1 <= b <= 64
    cmp  r10, 64
    jbe  .Lnttsplit_try32_margin_ok
    cmp  r10, 432
    ja   .Lnttsplit_try8
    cmp  qword ptr [rsp + 264], 0
    je   .Lnttsplit_try8
    mov  ecx, 52                        // limb margin for 65 <= b <= 96
    cmp  r10, 96
    jbe  .Lnttsplit_try32_margin_ok
    mov  ecx, 68                        // limb margin for 97 <= b <= 128
    cmp  r10, 128
    jbe  .Lnttsplit_try32_margin_ok
    mov  ecx, 86                        // limb margin for 129 <= b <= 160
    cmp  r10, 160
    jbe  .Lnttsplit_try32_margin_ok
    mov  ecx, 116                       // limb margin for 161 <= b <= 208
    cmp  r10, 208
    jbe  .Lnttsplit_try32_margin_ok
    mov  ecx, 128                       // limb margin for 209 <= b <= 240
    cmp  r10, 240
    jbe  .Lnttsplit_try32_margin_ok
    mov  ecx, 195                       // limb margin for 241 <= b <= 384
    cmp  r10, 384
    jbe  .Lnttsplit_try32_margin_ok
    mov  ecx, 219                       // limb margin for 385 <= b <= 432
.Lnttsplit_try32_margin_ok:
    test r12, r12
    jnz  .Lnttsplit_try32_strided
    lea  rdi, [r11 + r14]
    mov  rdx, rdi
    imul rdx, r10                       // cur_bit = start_idx * b
    cmp  rdx, [rsp + 224]
    jae  .Lnttsplit_try8
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, rcx
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_try8
    jmp  .Lnttsplit_fast32_go

.Lnttsplit_try32_strided:
    lea  rdi, [r15 + 32]
    cmp  rdi, r13
    ja   .Lnttsplit_try8
    lea  rdi, [rbx + r15]
    mov  rdx, rdi
    imul rdx, r10                       // cur_bit = start_idx * b
    cmp  rdx, [rsp + 224]
    jae  .Lnttsplit_try8
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, rcx
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_try8
    add  r15, 32
    cmp  r15, r13
    jb   .Lnttsplit_fast32_go
    xor  r15d, r15d
    add  rbx, r12
    mov  rsi, [rsp + 200]               // limbs
    lea  rdi, [rbx + 4*r12]             // start_idx 5 rows ahead
    imul rdi, r10                       // bit_off 5 rows ahead
    cmp  rdi, [rsp + 224]
    jae  .Lnttsplit_fast32_pf_done
    shr  rdi, 6
    lea  rdi, [rsi + 8*rdi]
    prefetcht0 [rdi + 0]
    prefetcht0 [rdi + 64]
    prefetcht0 [rdi + 128]
    prefetcht0 [rdi + 192]
    prefetcht0 [rdi + 256]
    prefetcht0 [rdi + 320]
    prefetcht0 [rdi + 384]
    cmp  r10d, 96
    jbe  .Lnttsplit_fast32_pf_done
    prefetcht0 [rdi + 448]
    prefetcht0 [rdi + 512]
    prefetcht0 [rdi + 576]
    cmp  r10d, 160
    jbe  .Lnttsplit_fast32_pf_done
    prefetcht0 [rdi + 640]
    prefetcht0 [rdi + 704]
    prefetcht0 [rdi + 768]
    jmp  .Lnttsplit_fast32_pf_done

.Lnttsplit_fast32_go:
    mov  rsi, [rsp + 200]               // limbs
.Lnttsplit_fast32_pf_done:
    lea  r8,  [8*r10]                   // bit step per 8-lane ZMM = 8 * b
    cmp  r10d, 64
    ja   .Lnttsplit_fast32_b96

    SPLIT64_VEC8 zmm0, zmm13
    SPLIT64_VEC8 zmm1, zmm13
    SPLIT64_VEC8 zmm2, zmm13
    SPLIT64_VEC8 zmm3, zmm13

    mov  rax, [rsp + 256]
    test rax, rax
    jnz  .Lnttsplit_fast32_mode12
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    jmp  .Lnttsplit_fast32_emit

.Lnttsplit_fast32_mode12:
    cmp  eax, 1
    jne  .Lnttsplit_fast32_mode2
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vcmppd     k1, zmm0, zmm29, 13
    vcmppd     k2, zmm1, zmm29, 13
    vcmppd     k3, zmm2, zmm29, 13
    vcmppd     k4, zmm3, zmm29, 13
    vsubpd     zmm0 {k1}, zmm0, zmm29
    vsubpd     zmm1 {k2}, zmm1, zmm29
    vsubpd     zmm2 {k3}, zmm2, zmm29
    vsubpd     zmm3 {k4}, zmm3, zmm29
    jmp  .Lnttsplit_fast32_emit

.Lnttsplit_fast32_mode2:
    cmp  qword ptr [rsp + 264], 0
    je   .Lnttsplit_fast32_mode2_32
    vpandq     zmm4, zmm0, zmm18
    vpandq     zmm5, zmm1, zmm18
    vpandq     zmm6, zmm2, zmm18
    vpandq     zmm7, zmm3, zmm18
    vpsrlq     zmm0, zmm0, 48
    vpsrlq     zmm1, zmm1, 48
    vpsrlq     zmm2, zmm2, 48
    vpsrlq     zmm3, zmm3, 48
    vcvtuqq2pd zmm4, zmm4
    vcvtuqq2pd zmm5, zmm5
    vcvtuqq2pd zmm6, zmm6
    vcvtuqq2pd zmm7, zmm7
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vbroadcastsd zmm16, [rsp + 288]
    jmp  .Lnttsplit_fast32_mul48_add

.Lnttsplit_fast32_mode2_32:
    vpandq     zmm4, zmm0, zmm26
    vpandq     zmm5, zmm1, zmm26
    vpandq     zmm6, zmm2, zmm26
    vpandq     zmm7, zmm3, zmm26
    vpsrlq     zmm0, zmm0, 32
    vpsrlq     zmm1, zmm1, 32
    vpsrlq     zmm2, zmm2, 32
    vpsrlq     zmm3, zmm3, 32
    vcvtuqq2pd zmm4, zmm4
    vcvtuqq2pd zmm5, zmm5
    vcvtuqq2pd zmm6, zmm6
    vcvtuqq2pd zmm7, zmm7
    vcmppd     k1, zmm4, zmm29, 13
    vcmppd     k2, zmm5, zmm29, 13
    vcmppd     k3, zmm6, zmm29, 13
    vcmppd     k4, zmm7, zmm29, 13
    vsubpd     zmm4 {k1}, zmm4, zmm29
    vsubpd     zmm5 {k2}, zmm5, zmm29
    vsubpd     zmm6 {k3}, zmm6, zmm29
    vsubpd     zmm7 {k4}, zmm7, zmm29
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vcmppd     k1, zmm0, zmm29, 13
    vcmppd     k2, zmm1, zmm29, 13
    vcmppd     k3, zmm2, zmm29, 13
    vcmppd     k4, zmm3, zmm29, 13
    vsubpd     zmm0 {k1}, zmm0, zmm29
    vsubpd     zmm1 {k2}, zmm1, zmm29
    vsubpd     zmm2 {k3}, zmm2, zmm29
    vsubpd     zmm3 {k4}, zmm3, zmm29

    vmulpd       zmm8,  zmm0, zmm28
    vmulpd       zmm9,  zmm1, zmm28
    vmulpd       zmm10, zmm2, zmm28
    vmulpd       zmm11, zmm3, zmm28
    vmulpd       zmm12, zmm8,  zmm30
    vmulpd       zmm13, zmm9,  zmm30
    vmulpd       zmm14, zmm10, zmm30
    vmulpd       zmm15, zmm11, zmm30
    vfmsub213pd  zmm0,  zmm28, zmm8
    vfmsub213pd  zmm1,  zmm28, zmm9
    vfmsub213pd  zmm2,  zmm28, zmm10
    vfmsub213pd  zmm3,  zmm28, zmm11
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vfnmadd231pd zmm8,  zmm12, zmm29
    vfnmadd231pd zmm9,  zmm13, zmm29
    vfnmadd231pd zmm10, zmm14, zmm29
    vfnmadd231pd zmm11, zmm15, zmm29
    vaddpd       zmm0,  zmm8,  zmm0
    vaddpd       zmm1,  zmm9,  zmm1
    vaddpd       zmm2,  zmm10, zmm2
    vaddpd       zmm3,  zmm11, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29
    jmp  .Lnttsplit_fast32_add_lo

.Lnttsplit_fast32_b96:
    cmp  r10d, 96
    ja   .Lnttsplit_fast32_b128
    SPLIT96_VEC8 zmm0, zmm4
    SPLIT96_VEC8 zmm1, zmm5
    SPLIT96_VEC8 zmm2, zmm6
    SPLIT96_VEC8 zmm3, zmm7
    vcvtuqq2pd   zmm0, zmm0
    vcvtuqq2pd   zmm1, zmm1
    vcvtuqq2pd   zmm2, zmm2
    vcvtuqq2pd   zmm3, zmm3
    vcvtuqq2pd   zmm4, zmm4
    vcvtuqq2pd   zmm5, zmm5
    vcvtuqq2pd   zmm6, zmm6
    vcvtuqq2pd   zmm7, zmm7
    vbroadcastsd zmm16, [rsp + 288]
    jmp  .Lnttsplit_fast32_mul48_add

.Lnttsplit_fast32_b128:
    cmp  r10d, 128
    ja   .Lnttsplit_fast32_b160
    SPLIT128_VEC8 zmm0, [rsp + 576], [rsp + 320]
    SPLIT128_VEC8 zmm1, [rsp + 640], [rsp + 384]
    SPLIT128_VEC8 zmm2, [rsp + 704], [rsp + 448]
    SPLIT128_VEC8 zmm3, [rsp + 768], [rsp + 512]
    vbroadcastsd zmm16, [rsp + 288]
    jmp  .Lnttsplit_fast32_c2c1c0_horner

.Lnttsplit_fast32_b160:
    cmp  r10d, 160
    ja   .Lnttsplit_fast32_b192
    SPLIT160_VEC8 zmm0, [rsp + 576], [rsp + 320]
    SPLIT160_VEC8 zmm1, [rsp + 640], [rsp + 384]
    SPLIT160_VEC8 zmm2, [rsp + 704], [rsp + 448]
    SPLIT160_VEC8 zmm3, [rsp + 768], [rsp + 512]
    vbroadcastsd zmm16, [rsp + 288]
    cmp  r10d, 144
    ja   .Lnttsplit_fast32_b160_4ch
    vcvtuqq2pd   zmm0, zmm0
    vcvtuqq2pd   zmm1, zmm1
    vcvtuqq2pd   zmm2, zmm2
    vcvtuqq2pd   zmm3, zmm3
    jmp  .Lnttsplit_fast32_c2c1c0_horner

.Lnttsplit_fast32_b192:
    cmp  r10d, 192
    ja   .Lnttsplit_fast32_b208
    SPLIT192_VEC8 zmm0, [rsp + 832], [rsp + 576], [rsp + 320]
    SPLIT192_VEC8 zmm1, [rsp + 896], [rsp + 640], [rsp + 384]
    SPLIT192_VEC8 zmm2, [rsp + 960], [rsp + 704], [rsp + 448]
    SPLIT192_VEC8 zmm3, [rsp + 1024], [rsp + 768], [rsp + 512]
    vbroadcastsd zmm16, [rsp + 288]
    jmp  .Lnttsplit_fast32_c3c2c1c0_horner

.Lnttsplit_fast32_b208:
    cmp  r10d, 240
    ja   .Lnttsplit_fast32_b384
    SPLIT208_VEC8 zmm0, [rsp + 1088], [rsp + 832], [rsp + 576], [rsp + 320]
    SPLIT208_VEC8 zmm1, [rsp + 1152], [rsp + 896], [rsp + 640], [rsp + 384]
    SPLIT208_VEC8 zmm2, [rsp + 1216], [rsp + 960], [rsp + 704], [rsp + 448]
    SPLIT208_VEC8 zmm3, [rsp + 1280], [rsp + 1024], [rsp + 768], [rsp + 512]
    vbroadcastsd zmm16, [rsp + 288]
    vmovapd      zmm4, [rsp + 1088]
    vmovapd      zmm5, [rsp + 1152]
    vmovapd      zmm6, [rsp + 1216]
    vmovapd      zmm7, [rsp + 1280]
    // lazy step: acc * 2^48 is exact, the result within 0.625 p of zero, the chunk added as is
    vmulpd       zmm8,  zmm0, zmm19
    vmulpd       zmm9,  zmm1, zmm19
    vmulpd       zmm10, zmm2, zmm19
    vmulpd       zmm11, zmm3, zmm19
    vmulpd       zmm12, zmm0, zmm16
    vmulpd       zmm13, zmm1, zmm16
    vmulpd       zmm14, zmm2, zmm16
    vmulpd       zmm15, zmm3, zmm16
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vfnmadd231pd zmm8,  zmm12, zmm29
    vfnmadd231pd zmm9,  zmm13, zmm29
    vfnmadd231pd zmm10, zmm14, zmm29
    vfnmadd231pd zmm11, zmm15, zmm29
    vaddpd       zmm0, zmm8, zmm4
    vaddpd       zmm1, zmm9, zmm5
    vaddpd       zmm2, zmm10, zmm6
    vaddpd       zmm3, zmm11, zmm7
    jmp  .Lnttsplit_fast32_c3c2c1c0_horner

.Lnttsplit_fast32_b384:
    SPLIT384_VEC8 320, 256
    SPLIT384_VEC8 384, 256
    SPLIT384_VEC8 448, 256
    SPLIT384_VEC8 512, 256
    vbroadcastsd zmm16, [rsp + 288]
    mov  rcx, [rsp + 280]
    dec  rcx
    mov  rax, rcx
    shl  rax, 8
    vcvtuqq2pd   zmm0, [rsp + rax + 320]
    vcvtuqq2pd   zmm1, [rsp + rax + 384]
    vcvtuqq2pd   zmm2, [rsp + rax + 448]
    vcvtuqq2pd   zmm3, [rsp + rax + 512]
.Lnttsplit_fast32_b384_loop:
    sub  rax, 256
    vcvtuqq2pd   zmm4, [rsp + rax + 320]
    vcvtuqq2pd   zmm5, [rsp + rax + 384]
    vcvtuqq2pd   zmm6, [rsp + rax + 448]
    vcvtuqq2pd   zmm7, [rsp + rax + 512]
    // lazy step: acc * 2^48 is exact, the result within 0.625 p of zero, the chunk added as is
    vmulpd       zmm8,  zmm0, zmm19
    vmulpd       zmm9,  zmm1, zmm19
    vmulpd       zmm10, zmm2, zmm19
    vmulpd       zmm11, zmm3, zmm19
    vmulpd       zmm12, zmm0, zmm16
    vmulpd       zmm13, zmm1, zmm16
    vmulpd       zmm14, zmm2, zmm16
    vmulpd       zmm15, zmm3, zmm16
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vfnmadd231pd zmm8,  zmm12, zmm29
    vfnmadd231pd zmm9,  zmm13, zmm29
    vfnmadd231pd zmm10, zmm14, zmm29
    vfnmadd231pd zmm11, zmm15, zmm29
    vaddpd       zmm0, zmm8, zmm4
    vaddpd       zmm1, zmm9, zmm5
    vaddpd       zmm2, zmm10, zmm6
    vaddpd       zmm3, zmm11, zmm7
    dec  rcx
    jnz  .Lnttsplit_fast32_b384_loop
    // the lazy chain ends within (-0.625 p, 1.625 p)
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29
    vcmppd       k1, zmm0, zmm29, 13
    vcmppd       k2, zmm1, zmm29, 13
    vcmppd       k3, zmm2, zmm29, 13
    vcmppd       k4, zmm3, zmm29, 13
    vsubpd       zmm0 {k1}, zmm0, zmm29
    vsubpd       zmm1 {k2}, zmm1, zmm29
    vsubpd       zmm2 {k3}, zmm2, zmm29
    vsubpd       zmm3 {k4}, zmm3, zmm29
    jmp  .Lnttsplit_fast32_emit

.Lnttsplit_fast32_c3c2c1c0_horner:
    vmovapd      zmm4, [rsp + 832]
    vmovapd      zmm5, [rsp + 896]
    vmovapd      zmm6, [rsp + 960]
    vmovapd      zmm7, [rsp + 1024]
    jmp  .Lnttsplit_fast32_horner_c2_go

.Lnttsplit_fast32_b160_4ch:
    vpandq       zmm4, zmm0, zmm18
    vpandq       zmm5, zmm1, zmm18
    vpandq       zmm6, zmm2, zmm18
    vpandq       zmm7, zmm3, zmm18
    vpsrlq       zmm0, zmm0, 48
    vpsrlq       zmm1, zmm1, 48
    vpsrlq       zmm2, zmm2, 48
    vpsrlq       zmm3, zmm3, 48
    vcvtuqq2pd   zmm0, zmm0
    vcvtuqq2pd   zmm1, zmm1
    vcvtuqq2pd   zmm2, zmm2
    vcvtuqq2pd   zmm3, zmm3
    vcvtuqq2pd   zmm4, zmm4
    vcvtuqq2pd   zmm5, zmm5
    vcvtuqq2pd   zmm6, zmm6
    vcvtuqq2pd   zmm7, zmm7
.Lnttsplit_fast32_horner_c2_go:
    // lazy step: acc * 2^48 is exact, the result within 0.625 p of zero, the chunk added as is
    vmulpd       zmm8,  zmm0, zmm19
    vmulpd       zmm9,  zmm1, zmm19
    vmulpd       zmm10, zmm2, zmm19
    vmulpd       zmm11, zmm3, zmm19
    vmulpd       zmm12, zmm0, zmm16
    vmulpd       zmm13, zmm1, zmm16
    vmulpd       zmm14, zmm2, zmm16
    vmulpd       zmm15, zmm3, zmm16
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vfnmadd231pd zmm8,  zmm12, zmm29
    vfnmadd231pd zmm9,  zmm13, zmm29
    vfnmadd231pd zmm10, zmm14, zmm29
    vfnmadd231pd zmm11, zmm15, zmm29
    vaddpd       zmm0, zmm8, zmm4
    vaddpd       zmm1, zmm9, zmm5
    vaddpd       zmm2, zmm10, zmm6
    vaddpd       zmm3, zmm11, zmm7

.Lnttsplit_fast32_c2c1c0_horner:
    vmovapd      zmm4, [rsp + 576]
    vmovapd      zmm5, [rsp + 640]
    vmovapd      zmm6, [rsp + 704]
    vmovapd      zmm7, [rsp + 768]
    // lazy step: acc * 2^48 is exact, the result within 0.625 p of zero, the chunk added as is
    vmulpd       zmm8,  zmm0, zmm19
    vmulpd       zmm9,  zmm1, zmm19
    vmulpd       zmm10, zmm2, zmm19
    vmulpd       zmm11, zmm3, zmm19
    vmulpd       zmm12, zmm0, zmm16
    vmulpd       zmm13, zmm1, zmm16
    vmulpd       zmm14, zmm2, zmm16
    vmulpd       zmm15, zmm3, zmm16
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vfnmadd231pd zmm8,  zmm12, zmm29
    vfnmadd231pd zmm9,  zmm13, zmm29
    vfnmadd231pd zmm10, zmm14, zmm29
    vfnmadd231pd zmm11, zmm15, zmm29
    vaddpd       zmm0, zmm8, zmm4
    vaddpd       zmm1, zmm9, zmm5
    vaddpd       zmm2, zmm10, zmm6
    vaddpd       zmm3, zmm11, zmm7
    vmovapd      zmm4, [rsp + 320]
    vmovapd      zmm5, [rsp + 384]
    vmovapd      zmm6, [rsp + 448]
    vmovapd      zmm7, [rsp + 512]

.Lnttsplit_fast32_mul48_add:
    vmulpd       zmm8,  zmm0, zmm19
    vmulpd       zmm9,  zmm1, zmm19
    vmulpd       zmm10, zmm2, zmm19
    vmulpd       zmm11, zmm3, zmm19
    vmulpd       zmm12, zmm0, zmm16
    vmulpd       zmm13, zmm1, zmm16
    vmulpd       zmm14, zmm2, zmm16
    vmulpd       zmm15, zmm3, zmm16
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vfnmadd231pd zmm8,  zmm12, zmm29
    vfnmadd231pd zmm9,  zmm13, zmm29
    vfnmadd231pd zmm10, zmm14, zmm29
    vfnmadd231pd zmm11, zmm15, zmm29
    vcmppd       k1, zmm8, zmm31, 1
    vcmppd       k2, zmm9, zmm31, 1
    vcmppd       k3, zmm10, zmm31, 1
    vcmppd       k4, zmm11, zmm31, 1
    vaddpd       zmm8 {k1}, zmm8, zmm29
    vaddpd       zmm9 {k2}, zmm9, zmm29
    vaddpd       zmm10 {k3}, zmm10, zmm29
    vaddpd       zmm11 {k4}, zmm11, zmm29
    vaddpd       zmm0, zmm8, zmm4
    vaddpd       zmm1, zmm9, zmm5
    vaddpd       zmm2, zmm10, zmm6
    vaddpd       zmm3, zmm11, zmm7
    jmp  .Lnttsplit_fast32_red_lo

.Lnttsplit_fast32_add_lo:
    vaddpd       zmm0, zmm0, zmm4
    vaddpd       zmm1, zmm1, zmm5
    vaddpd       zmm2, zmm2, zmm6
    vaddpd       zmm3, zmm3, zmm7
.Lnttsplit_fast32_red_lo:
    vcmppd       k1, zmm0, zmm29, 13
    vcmppd       k2, zmm1, zmm29, 13
    vcmppd       k3, zmm2, zmm29, 13
    vcmppd       k4, zmm3, zmm29, 13
    vsubpd       zmm0 {k1}, zmm0, zmm29
    vsubpd       zmm1 {k2}, zmm1, zmm29
    vsubpd       zmm2 {k3}, zmm2, zmm29
    vsubpd       zmm3 {k4}, zmm3, zmm29

.Lnttsplit_fast32_emit:
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_batch_loop

.Lnttsplit_try8:
    mov  rcx, [rsp + 208]
    mov  rax, [rcx + 16]
    sub  rax, r14
    mov  ecx, 8
    cmp  rax, 8
    cmovb rcx, rax                      // batch_len = min(8, rem)
    mov  [rsp + 240], rcx

    // Fast contiguous 8-lane path when batch_len == 8 and (b <= 96 || (b <= 432 && use_48bit))
    cmp  rcx, 8
    jb   .Lnttsplit_slow_idx
    cmp  r10, 96
    jbe  .Lnttsplit_check_stride
    cmp  r10, 432
    ja   .Lnttsplit_slow_idx
    cmp  qword ptr [rsp + 264], 0
    je   .Lnttsplit_slow_idx
.Lnttsplit_check_stride:
    test r12, r12
    jnz  .Lnttsplit_check_fast_strided
    lea  rax, [r11 + r14]
    mov  rdx, rax
    imul rdx, r10                       // cur_bit = start_idx * b
    cmp  r10, 96
    jbe  .Lnttsplit_fast_go
    cmp  rdx, [rsp + 224]
    jae  .Lnttsplit_fast_go
    mov  r8d, 18
    cmp  r10, 128
    jbe  .Lnttsplit_check_margin8_ns
    mov  r8d, 24
    cmp  r10, 160
    jbe  .Lnttsplit_check_margin8_ns
    mov  r8d, 36
    cmp  r10, 240
    jbe  .Lnttsplit_check_margin8_ns
    mov  r8d, 51
    cmp  r10, 384
    jbe  .Lnttsplit_check_margin8_ns
    mov  r8d, 57
.Lnttsplit_check_margin8_ns:
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, r8
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_slow_idx
    jmp  .Lnttsplit_fast_go

.Lnttsplit_check_fast_strided:
    lea  rax, [r15 + 8]
    cmp  rax, r13
    ja   .Lnttsplit_slow_idx
    lea  rax, [rbx + r15]
    mov  rdx, rax
    imul rdx, r10                       // cur_bit = start_idx * b
    cmp  r10, 96
    jbe  .Lnttsplit_strided_advance
    cmp  rdx, [rsp + 224]
    jae  .Lnttsplit_strided_advance
    mov  r8d, 18
    cmp  r10, 128
    jbe  .Lnttsplit_check_margin8_st
    mov  r8d, 24
    cmp  r10, 160
    jbe  .Lnttsplit_check_margin8_st
    mov  r8d, 36
    cmp  r10, 240
    jbe  .Lnttsplit_check_margin8_st
    mov  r8d, 51
    cmp  r10, 384
    jbe  .Lnttsplit_check_margin8_st
    mov  r8d, 57
.Lnttsplit_check_margin8_st:
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, r8
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_slow_idx
.Lnttsplit_strided_advance:
    add  r15, 8
    cmp  r15, r13
    jb   .Lnttsplit_fast_go
    xor  r15d, r15d
    add  rbx, r12

.Lnttsplit_fast_go:
    // Fast zero path when cur_bit >= total_in_bits!
    cmp  rdx, [rsp + 224]
    jb   .Lnttsplit_fast_nonzero
    test r12, r12
    jz   .Lnttsplit_bulk_zero
    cmp  r12, r13
    jb   .Lnttsplit_fast_emit_zero8
.Lnttsplit_bulk_zero:
    // Monotonic indices (col_stride == 0 or col_stride >= cols_per_row): bulk-zero all remaining [r14 .. count) and exit!
    mov  rdi, [rsp + 192]
    mov  rcx, [rsp + 208]
    mov  rax, [rcx + 16]
    lea  rdi, [rdi + 8*r14]
    sub  rax, r14
.p2align 4
.Lnttsplit_zero_rem8:
    vmovupd [rdi], zmm31
    lea  rdi, [rdi + 64]
    sub  rax, 8
    cmp  rax, 8
    jae  .Lnttsplit_zero_rem8
    test rax, rax
    jz   .Lnttsplit_done
.Lnttsplit_zero_rem1:
    vmovsd [rdi], xmm31
    lea  rdi, [rdi + 8]
    dec  rax
    jnz  .Lnttsplit_zero_rem1
    jmp  .Lnttsplit_done

.Lnttsplit_fast_emit_zero8:
    mov  rdi, [rsp + 192]
    vmovupd [rdi + 8*r14], zmm31
    add  r14, 8
    jmp  .Lnttsplit_batch_loop

.Lnttsplit_fast_nonzero:
    mov  rsi, [rsp + 200]               // limbs
    mov  r9,  [rsp + 216]               // in_limbs
    cmp  r10d, 64
    ja   .Lnttsplit_fast96_start

    // Contiguous 2-vector load + vpermq for 1 <= b <= 64 (zero vpgatherqq!)
    mov  rax, rdx
    shr  rax, 6                         // base_limb = cur_bit >> 6
    lea  rcx, [rax + 9]
    cmp  rcx, r9                        // base_limb + 9 <= in_limbs ?
    ja   .Lnttsplit_fast64_scalar

    mov  ecx, edx
    and  ecx, 63
    vpbroadcastq zmm2, rcx
    vpaddq     zmm2, zmm2, zmm25        // rel_bit[0..7] = (cur_bit & 63) + i * b
    vpsrlq     zmm3, zmm2, 6            // rel_limb[0..7] in 0..7
    vpandq     zmm2, zmm2, zmm24        // bit_off[0..7] (& 63)
    vmovdqu64  zmm10, [rsi + 8*rax]
    vmovdqu64  zmm11, [rsi + 8*rax + 8]
    vpermq     zmm0, zmm3, zmm10
    vpermq     zmm1, zmm3, zmm11
    vpsrlvq    zmm0, zmm0, zmm2
    vpsubq     zmm4, zmm23, zmm2        // 64 - bit_off (64 -> vpsllvq yields 0)
    vpsllvq    zmm1, zmm1, zmm4
    vporq      zmm0, zmm0, zmm1
    vpandq     zmm0, zmm0, zmm27

    mov  rax, [rsp + 256]
    test rax, rax
    jnz  .Lnttsplit_vec_mode12
    vcvtuqq2pd zmm0, zmm0
    jmp  .Lnttsplit_fast_emit
.Lnttsplit_vec_mode12:
    cmp  eax, 1
    jne  .Lnttsplit_vec_mode2
    vcvtuqq2pd zmm0, zmm0
    vcmppd     k1, zmm0, zmm29, 13
    vsubpd     zmm0 {k1}, zmm0, zmm29
    jmp  .Lnttsplit_fast_emit
.Lnttsplit_vec_mode2:
    cmp        qword ptr [rsp + 264], 0
    je         .Lnttsplit_vec_mode2_32
    vpandq     zmm1, zmm0, zmm18
    vpsrlq     zmm0, zmm0, 48
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm0, zmm0
    ZMM_MUL_MOD zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1
    jmp        .Lnttsplit_fast_emit
.Lnttsplit_vec_mode2_32:
    vpandq     zmm1, zmm0, zmm26
    vpsrlq     zmm0, zmm0, 32
    vcvtuqq2pd zmm1, zmm1
    vcmppd     k1, zmm1, zmm29, 13
    vsubpd     zmm1 {k1}, zmm1, zmm29
    vcvtuqq2pd zmm0, zmm0
    vcmppd     k1, zmm0, zmm29, 13
    vsubpd     zmm0 {k1}, zmm0, zmm29
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1
    jmp  .Lnttsplit_fast_emit

.Lnttsplit_fast64_scalar:
    xor  edi, edi                       // lane = 0
.p2align 4
.Lnttsplit_fast64_loop:
    xor  eax, eax
    xor  ecx, ecx
    cmp  rdx, [rsp + 224]
    jae  .Lnttsplit_f64_store
    mov  r8,  rdx
    shr  r8,  6
    mov  ecx, edx
    and  ecx, 63
    shrx rax, [rsi + 8*r8], rcx
    add  ecx, r10d
    cmp  ecx, 64
    jbe  .Lnttsplit_f64_mask
    inc  r8
    cmp  r8,  r9
    jae  .Lnttsplit_f64_mask
    mov  ecx, edx
    and  ecx, 63
    neg  ecx
    add  ecx, 64
    shlx r8,  [rsi + 8*r8], rcx
    or   rax, r8
.Lnttsplit_f64_mask:
    cmp  r10d, 64
    jae  .Lnttsplit_f64_split
    bzhi rax, rax, r10
.Lnttsplit_f64_split:
    mov  ecx, eax
    shr  rax, 32
.Lnttsplit_f64_store:
    mov  [rsp + 0 + 8*rdi],  rcx
    mov  [rsp + 64 + 8*rdi], rax
    add  rdx, r10
    inc  edi
    cmp  edi, 8
    jb   .Lnttsplit_fast64_loop

    vcvtuqq2pd zmm1, [rsp + 0]
    vcmppd     k1, zmm1, zmm29, 13
    vsubpd     zmm1 {k1}, zmm1, zmm29
    cmp  r10d, 32
    jbe  .Lnttsplit_f64_1chunk
    vcvtuqq2pd zmm0, [rsp + 64]
    vcmppd     k1, zmm0, zmm29, 13
    vsubpd     zmm0 {k1}, zmm0, zmm29
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1
    jmp  .Lnttsplit_fast_emit
.Lnttsplit_f64_1chunk:
    vmovapd zmm0, zmm1
    jmp  .Lnttsplit_fast_emit

.Lnttsplit_fast96_start:
    // Contiguous vector loads + vpermt2q for 65 <= b <= 128 (zero vpgatherqq!)
    mov  rax, rdx
    shr  rax, 6                         // base_limb = cur_bit >> 6
    cmp  r10d, 96
    ja   .Lnttsplit_fast128_vec
    lea  rcx, [rax + 16]
    cmp  rcx, r9                        // base_limb + 16 <= in_limbs ?
    ja   .Lnttsplit_fast96_scalar

    mov  ecx, edx
    and  ecx, 63
    vpbroadcastq zmm2, rcx
    vpaddq       zmm2, zmm2, zmm25      // rel_bit[0..7] in 0..735
    vpsrlq       zmm3, zmm2, 6          // rel_limb[0..7] in 0..11
    vpandq       zmm2, zmm2, zmm24      // bit_off[0..7] (& 63)
    vpsubq       zmm4, zmm23, zmm2      // 64 - bit_off (64 -> vpsllvq yields 0)

    vmovdqu64    zmm10, [rsi + 8*rax + 0]
    vmovdqu64    zmm11, [rsi + 8*rax + 64]

    vmovdqa64    zmm0, zmm10
    vpermt2q     zmm0, zmm3, zmm11      // limbs[base + rel_limb]
    vpaddq       zmm6, zmm3, zmm22
    vmovdqa64    zmm1, zmm10
    vpermt2q     zmm1, zmm6, zmm11      // limbs[base + rel_limb + 1]
    vpaddq       zmm6, zmm6, zmm22
    vmovdqa64    zmm5, zmm10
    vpermt2q     zmm5, zmm6, zmm11      // limbs[base + rel_limb + 2]

    vpsrlvq      zmm0, zmm0, zmm2
    vpsllvq      zmm17, zmm1, zmm4
    vporq        zmm17, zmm0, zmm17     // lo64

    vpsrlvq      zmm1, zmm1, zmm2
    vpsllvq      zmm5, zmm5, zmm4
    vporq        zmm0, zmm1, zmm5       // raw hi64
    vpandq       zmm0, zmm0, zmm21      // hi (bits 64 .. b-1)

    cmp          qword ptr [rsp + 264], 0
    je           .Lnttsplit_fast96_32bit

    vpandq       zmm1, zmm17, zmm18     // lo48 (< 2^48 < p)
    vpsrlq       zmm2, zmm17, 48
    vpsllq       zmm0, zmm0, 16
    vporq        zmm0, zmm0, zmm2       // hi48 (< 2^48 < p)
    vcvtuqq2pd   zmm0, zmm0
    vcvtuqq2pd   zmm1, zmm1
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    jmp          .Lnttsplit_fast_emit

.Lnttsplit_fast96_32bit:
    vpsrlq       zmm1, zmm17, 32        // chunk1 (bits 32 .. 63)
    vpandq       zmm2, zmm17, zmm26     // chunk0 (bits 0 .. 31)

    vcvtuqq2pd   zmm0, zmm0
    vcmppd       k1, zmm0, zmm29, 13
    vsubpd       zmm0 {k1}, zmm0, zmm29
    vcvtuqq2pd   zmm1, zmm1
    vcmppd       k1, zmm1, zmm29, 13
    vsubpd       zmm1 {k1}, zmm1, zmm29
    ZMM_MUL_MOD  zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    vcvtuqq2pd   zmm1, zmm2
    vcmppd       k1, zmm1, zmm29, 13
    vsubpd       zmm1 {k1}, zmm1, zmm29
    ZMM_MUL_MOD  zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    jmp          .Lnttsplit_fast_emit

.Lnttsplit_fast128_vec:
    cmp  r10d, 128
    ja   .Lnttsplit_fast160_vec
    // 97 <= b <= 128 with p > 2^48 and base_limb + 18 <= in_limbs:
    mov  ecx, edx
    and  ecx, 63
    vpbroadcastq zmm2, rcx
    vpaddq       zmm2, zmm2, zmm25      // rel_bit[0..7] in 0..959
    vpsrlq       zmm3, zmm2, 6          // rel_limb[0..7] in 0..14
    vpandq       zmm2, zmm2, zmm24      // bit_off[0..7] (& 63)
    vpsubq       zmm4, zmm23, zmm2      // 64 - bit_off (64 -> vpsllvq yields 0)

    vmovdqu64    zmm10, [rsi + 8*rax + 0]
    vmovdqu64    zmm11, [rsi + 8*rax + 64]
    vmovdqu64    zmm12, [rsi + 8*rax + 16]
    vmovdqu64    zmm13, [rsi + 8*rax + 80]

    vmovdqa64    zmm0, zmm10
    vpermt2q     zmm0, zmm3, zmm11      // limbs[base + rel_limb]
    vpaddq       zmm6, zmm3, zmm22
    vmovdqa64    zmm1, zmm10
    vpermt2q     zmm1, zmm6, zmm11      // limbs[base + rel_limb + 1]
    vmovdqa64    zmm5, zmm12
    vpermt2q     zmm5, zmm3, zmm13      // limbs[base + 2 + rel_limb]

    vpsrlvq      zmm0, zmm0, zmm2
    vpsllvq      zmm17, zmm1, zmm4
    vporq        zmm17, zmm0, zmm17     // lo64

    vpsrlvq      zmm1, zmm1, zmm2
    vpsllvq      zmm5, zmm5, zmm4
    vporq        zmm0, zmm1, zmm5       // raw hi64
    vpandq       zmm0, zmm0, zmm21      // hi (bits 64 .. b-1)

    vpandq       zmm2, zmm17, zmm18     // chunk0: bits 0..47 (< 2^48 < p)
    vpsrlq       zmm1, zmm17, 48
    vpsllq       zmm5, zmm0, 16
    vporq        zmm1, zmm1, zmm5
    vpandq       zmm1, zmm1, zmm18      // chunk1: bits 48..95 (< 2^48 < p)
    vpsrlq       zmm0, zmm0, 32         // chunk2: bits 96..b-1 (< 2^32 < p)

    vcvtuqq2pd   zmm0, zmm0
    vcvtuqq2pd   zmm1, zmm1
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    vcvtuqq2pd   zmm1, zmm2
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    jmp          .Lnttsplit_fast_emit

.Lnttsplit_fast160_vec:
    vpbroadcastq zmm20, [rsp + 272]
    xor  r8d, r8d
    cmp  r10d, 160
    ja   .Lnttsplit_fast192_vec
    SPLIT160_VEC8 zmm0, [rsp + 64], [rsp + 0]
    cmp  r10d, 144
    ja   .Lnttsplit_fast160_4ch
    vcvtuqq2pd   zmm0, zmm0
    jmp  .Lnttsplit_fast160_c1c0
.Lnttsplit_fast160_4ch:
    vpandq       zmm1, zmm0, zmm18
    vpsrlq       zmm0, zmm0, 48
    vcvtuqq2pd   zmm0, zmm0
    vcvtuqq2pd   zmm1, zmm1
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
.Lnttsplit_fast160_c1c0:
    vmovapd      zmm1, [rsp + 64]
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    vmovapd      zmm1, [rsp + 0]
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    jmp          .Lnttsplit_fast_emit

.Lnttsplit_fast192_vec:
    cmp  r10d, 192
    ja   .Lnttsplit_fast208_vec
    SPLIT192_VEC8 zmm0, [rsp + 832], [rsp + 64], [rsp + 0]
    jmp  .Lnttsplit_fast192_c2c1c0
.Lnttsplit_fast208_vec:
    cmp  r10d, 240
    ja   .Lnttsplit_fast384_vec
    SPLIT208_VEC8 zmm0, [rsp + 1088], [rsp + 832], [rsp + 64], [rsp + 0]
    vmovapd      zmm1, [rsp + 1088]
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
.Lnttsplit_fast192_c2c1c0:
    vmovapd      zmm1, [rsp + 832]
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    jmp  .Lnttsplit_fast160_c1c0

.Lnttsplit_fast384_vec:
    SPLIT384_VEC8 320, 64
    mov  rcx, [rsp + 280]
    dec  rcx
    mov  rax, rcx
    shl  rax, 6
    vcvtuqq2pd   zmm0, [rsp + rax + 320]
.Lnttsplit_fast384_vec_loop:
    sub  rax, 64
    vcvtuqq2pd   zmm1, [rsp + rax + 320]
    ZMM_MUL_MOD  zmm0, zmm19, zmm16, zmm20, k1
    ZMM_ADD_MOD  zmm0, zmm0, zmm1, k1
    dec  rcx
    jnz  .Lnttsplit_fast384_vec_loop
    jmp  .Lnttsplit_fast_emit

.Lnttsplit_fast96_scalar:
    xor  edi, edi
.p2align 4
.Lnttsplit_fast96_loop:
    xor  eax, eax
    xor  ecx, ecx
    xor  r13d, r13d
    cmp  rdx, [rsp + 224]
    jae  .Lnttsplit_f96_store
    mov  r8,  rdx
    shr  r8,  6
    mov  rax, [rsi + 8*r8]
    xor  r11d, r11d
    inc  r8
    cmp  r8,  r9
    jae  .Lnttsplit_f96_shift
    mov  r11, [rsi + 8*r8]
    inc  r8
    cmp  r8,  r9
    jae  .Lnttsplit_f96_shift
    mov  r13, [rsi + 8*r8]
.Lnttsplit_f96_shift:
    mov  ecx, edx
    and  ecx, 63
    shrd rax, r11, cl
    shrd r11, r13, cl
    lea  r8d, [r10d - 64]
    bzhi r13, r11, r8
    mov  ecx, eax
    shr  rax, 32
.Lnttsplit_f96_store:
    mov  [rsp + 0 + 8*rdi],   rcx
    mov  [rsp + 64 + 8*rdi],  rax
    mov  [rsp + 128 + 8*rdi], r13
    add  rdx, r10
    inc  edi
    cmp  edi, 8
    jb   .Lnttsplit_fast96_loop

    mov  rdx, [rsp + 208]
    mov  r11, [rdx + 8]
    mov  r13, [rdx + 40]

    vcvtuqq2pd zmm0, [rsp + 128]
    vcmppd     k1, zmm0, zmm29, 13
    vsubpd     zmm0 {k1}, zmm0, zmm29
    vcvtuqq2pd zmm1, [rsp + 64]
    vcmppd     k1, zmm1, zmm29, 13
    vsubpd     zmm1 {k1}, zmm1, zmm29
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1
    vcvtuqq2pd zmm1, [rsp + 0]
    vcmppd     k1, zmm1, zmm29, 13
    vsubpd     zmm1 {k1}, zmm1, zmm29
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1

.Lnttsplit_fast_emit:
    mov  rdi, [rsp + 192]
    vmovupd [rdi + 8*r14], zmm0
    add  r14, 8
    jmp  .Lnttsplit_batch_loop

.Lnttsplit_slow_idx:
    // Record the 8 (or batch_len) coefficient indices in [rsp + 128 .. 192]
    xor  edi, edi
.Lnttsplit_idx_loop:
    test r12, r12                       // col_stride == 0 ?
    jnz  .Lnttsplit_strided_idx
    lea  rax, [r11 + r14]
    add  rax, rdi
    mov  [rsp + 128 + 8*rdi], rax
    jmp  .Lnttsplit_idx_next
.Lnttsplit_strided_idx:
    lea  rax, [rbx + r15]
    mov  [rsp + 128 + 8*rdi], rax
    inc  r15
    cmp  r15, r13
    jb   .Lnttsplit_idx_next
    xor  r15d, r15d
    add  rbx, r12
.Lnttsplit_idx_next:
    inc  rdi
    cmp  rdi, rcx
    jb   .Lnttsplit_idx_loop

    // Zero unused lanes so ZMM arithmetic stays clean
    cmp  rcx, 8
    jae  .Lnttsplit_chunks_start
    mov  rdi, rcx
    xor  eax, eax
.Lnttsplit_zero_lanes:
    mov  [rsp + 0 + 8*rdi], rax
    inc  rdi
    cmp  rdi, 8
    jb   .Lnttsplit_zero_lanes

.Lnttsplit_chunks_start:
    vpxorq zmm0, zmm0, zmm0             // acc = 0.0 across 8 lanes
    mov  r8,  [rsp + 232]               // chunk = num_chunks
.Lnttsplit_chunk_loop:
    dec  r8                             // chunk = num_chunks - 1 .. 0
    mov  rax, r8
    shl  rax, 5                         // chunk_bit_off = chunk * 32
    mov  rcx, r10                       // b
    sub  rcx, rax                       // width_rem = b - chunk * 32
    mov  edx, 32
    cmp  rcx, 32
    cmova rcx, rdx                      // c_w = min(32, b - chunk * 32)

    // Extract c_w bits for each lane in batch_len into [rsp + 0 .. 64]
    mov  rsi, [rsp + 200]               // limbs
    mov  r9,  [rsp + 216]               // in_limbs
    xor  edi, edi
.Lnttsplit_extract_lane:
    mov  rdx, [rsp + 128 + 8*rdi]       // coeff idx
    imul rdx, r10                       // idx * b
    add  rdx, rax                       // c_bit = idx * b + chunk * 32
    xor  r11d, r11d                     // part = 0
    cmp  rdx, [rsp + 224]               // c_bit < total_in_bits ?
    jae  .Lnttsplit_store_lane
    mov  r11, rdx
    shr  r11, 6                         // limb_idx
    cmp  r11, r9
    jae  .Lnttsplit_zero_part
    mov  [rsp + 248], rax
    mov  eax, edx
    and  eax, 63                        // bit_off
    shrx r13, [rsi + 8*r11], rax
    add  eax, ecx                       // bit_off + c_w
    cmp  eax, 64
    jbe  .Lnttsplit_mask_part
    lea  rax, [r11 + 1]
    cmp  rax, r9
    jae  .Lnttsplit_mask_part
    mov  eax, edx
    and  eax, 63
    neg  eax
    add  eax, 64                        // 64 - bit_off
    shlx r11, [rsi + 8*r11 + 8], rax
    or   r13, r11
.Lnttsplit_mask_part:
    bzhi r11, r13, rcx
    mov  rax, [rsp + 248]
    jmp  .Lnttsplit_store_lane
.Lnttsplit_zero_part:
    xor  r11d, r11d
.Lnttsplit_store_lane:
    mov  [rsp + 0 + 8*rdi], r11
    inc  rdi
    cmp  rdi, [rsp + 240]
    jb   .Lnttsplit_extract_lane

    // Restore r11 = start_coeff, r13 = cols_per_row
    mov  rdx, [rsp + 208]
    mov  r11, [rdx + 8]
    mov  r13, [rdx + 40]

    // Convert 8 u64 chunks -> f64 and reduce mod p
    vcvtuqq2pd zmm1, [rsp + 0]
    vcmppd     k1, zmm1, zmm29, 13
    vsubpd     zmm1 {k1}, zmm1, zmm29   // part_red

    // If chunk + 1 < num_chunks: acc = fma_mul_mod(acc, two32_mod, p, inv_p)
    lea  rdx, [r8 + 1]
    cmp  rdx, [rsp + 232]
    jae  .Lnttsplit_add_part
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
.Lnttsplit_add_part:
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1

    test r8,  r8
    jnz  .Lnttsplit_chunk_loop

    // Store batch_len f64 residues to dst + 8 * out_pos
    mov  rcx, [rsp + 240]
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  eax, 0xFF
    bzhi eax, eax, ecx
    kmovw k1, eax
    vmovupd [rdi] {k1}, zmm0

    add  r14, rcx
    jmp  .Lnttsplit_batch_loop

    // ========================================================================
    // Planar 48-bit chunk extraction mode (cfg.p == 0.0)
    // ========================================================================
.Lnttsplit_extract_entry:
    mov  [rsp + 192], rdi               // dst
    mov  [rsp + 200], rsi               // limbs
    mov  [rsp + 208], rdx               // cfg
    mov  r9,  [rdx + 0]                 // in_limbs
    mov  [rsp + 216], r9
    shl  r9,  6
    mov  [rsp + 224], r9                // total_in_bits = in_limbs * 64
    mov  r10, [rdx + 24]                // b = coeff_bits
    mov  rax, r8
    cmp  r8,  32
    jb   .Lnttsplit_ext_stride_ok
    add  rax, 7
    and  rax, -8
    add  rax, 8
.Lnttsplit_ext_stride_ok:
    shl  rax, 3
    mov  [rsp + 248], rax               // plane_stride_bytes

    lea  rax, [r10 + 47]
    xor  edx, edx
    mov  ecx, 48
    div  rcx
    mov  [rsp + 232], rax               // num_chunks_48 = (b + 47) / 48

    vpxorq zmm31, zmm31, zmm31
    mov  eax, 1
    shl  rax, 48
    dec  rax
    vpbroadcastq zmm18, rax             // (1 << 48) - 1
    vmovdqa64    zmm25, [rip + .Lconst_idx_even]
    vpsrlq       zmm25, zmm25, 1
    vpbroadcastq zmm23, r10
    vpmullq      zmm25, zmm25, zmm23
    mov  eax, 1
    vpbroadcastq zmm22, rax
    mov  eax, 64
    vpbroadcastq zmm23, rax
    mov  eax, 63
    vpbroadcastq zmm24, rax
    mov  rax, -1
    cmp  r10, 64
    jae  .Lnttsplit_ext_mask_ok
    bzhi rax, rax, r10
.Lnttsplit_ext_mask_ok:
    vpbroadcastq zmm27, rax
    cmp  r10, 64
    jbe  .Lnttsplit_ext_hi_done
    cmp  r10, 128
    ja   .Lnttsplit_ext_hi160
    mov  rax, -1
    cmp  r10, 128
    je   .Lnttsplit_ext_hi_set
    lea  r8d, [r10d - 64]
    bzhi rax, rax, r8
    jmp  .Lnttsplit_ext_hi_set
.Lnttsplit_ext_hi160:
    cmp  r10, 192
    ja   .Lnttsplit_ext_hi208
    mov  rax, -1
    cmp  r10, 192
    je   .Lnttsplit_ext_hi_set
    lea  r8d, [r10d - 128]
    bzhi rax, rax, r8
    jmp  .Lnttsplit_ext_hi_set
.Lnttsplit_ext_hi208:
    cmp  r10, 240
    ja   .Lnttsplit_ext_hi384
    mov  rax, -1
    lea  r8d, [r10d - 192]
    bzhi rax, rax, r8
.Lnttsplit_ext_hi_set:
    vpbroadcastq zmm21, rax
    jmp  .Lnttsplit_ext_hi_done
.Lnttsplit_ext_hi384:
    cmp  r10, 432
    ja   .Lnttsplit_ext_hi_done
    mov  rax, -1
    cmp  r10, 256
    jae  .Lnttsplit_ext_u3_ok
    lea  r8d, [r10d - 192]
    bzhi rax, rax, r8
.Lnttsplit_ext_u3_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2624], zmm0
    xor  eax, eax
    cmp  r10, 256
    jbe  .Lnttsplit_ext_u4_ok
    mov  rax, -1
    cmp  r10, 320
    jae  .Lnttsplit_ext_u4_ok
    lea  r8d, [r10d - 256]
    bzhi rax, rax, r8
.Lnttsplit_ext_u4_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2688], zmm0
    xor  eax, eax
    cmp  r10, 320
    jbe  .Lnttsplit_ext_u5_ok
    mov  rax, -1
    cmp  r10, 384
    jae  .Lnttsplit_ext_u5_ok
    lea  r8d, [r10d - 320]
    bzhi rax, rax, r8
.Lnttsplit_ext_u5_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2752], zmm0
    xor  eax, eax
    cmp  r10, 384
    jbe  .Lnttsplit_ext_u6_ok
    mov  rax, -1
    lea  r8d, [r10d - 384]
    bzhi rax, rax, r8
.Lnttsplit_ext_u6_ok:
    vpbroadcastq zmm0, rax
    vmovdqa64 [rsp + 2816], zmm0
.Lnttsplit_ext_hi_done:
    mov  eax, 16
    mov  [rsp + 272], rax
    vpbroadcastq zmm20, [rsp + 272]

    mov  ecx, 33
    mov  edx, 18
    cmp  r10, 64
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 52
    mov  edx, 30
    cmp  r10, 96
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 68
    mov  edx, 36
    cmp  r10, 128
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 86
    mov  edx, 44
    cmp  r10, 160
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 116
    mov  edx, 64
    cmp  r10, 208
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 128
    mov  edx, 68
    cmp  r10, 240
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 195
    mov  edx, 100
    cmp  r10, 384
    jbe  .Lnttsplit_ext_init_margin_ok
    mov  ecx, 219
    mov  edx, 112
.Lnttsplit_ext_init_margin_ok:
    mov  [rsp + 256], rcx               // precomputed 32-lane limb margin
    mov  [rsp + 240], rdx               // precomputed 16-lane limb margin

    mov  rdx, [rsp + 208]
    mov  rax, [rdx + 16]
    mov  [rsp + 264], rax               // count
    mov  r11, [rdx + 8]                 // start_coeff
    mov  r12, [rdx + 32]                // col_stride
    mov  r13, [rdx + 40]                // cols_per_row
    xor  r14d, r14d                     // out_pos = 0
    xor  r15d, r15d                     // cur_col = 0
    mov  rbx, r11                       // cur_row_base = start_coeff

.p2align 6
.Lnttsplit_ext_loop:
    mov  rax, [rsp + 264]               // count
    sub  rax, r14                       // rem
    jz   .Lnttsplit_done

    // Fast bulk-zero / 32-lane zero path when cur_bit >= total_in_bits!
    test r12, r12
    jnz  .Lnttsplit_ext_cur_st
    lea  rdx, [r11 + r14]
    jmp  .Lnttsplit_ext_cur_chk
.Lnttsplit_ext_cur_st:
    lea  rdx, [rbx + r15]
.Lnttsplit_ext_cur_chk:
    imul rdx, r10
    cmp  rdx, [rsp + 224]
    jb   .Lnttsplit_ext_nonzero
    test r12, r12
    jz   .Lnttsplit_ext_bulk_zero
    cmp  r12, r13
    jae  .Lnttsplit_ext_bulk_zero
    cmp  rax, 32
    jb   .Lnttsplit_ext_scalar
    lea  rdi, [r15 + 32]
    cmp  rdi, r13
    ja   .Lnttsplit_ext_scalar
    add  r15, 32
    cmp  r15, r13
    jb   .Lnttsplit_ext_zero32
    xor  r15d, r15d
    add  rbx, r12
.Lnttsplit_ext_zero32:
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    mov  rcx, [rsp + 232]
.Lnttsplit_ext_z32_plane:
    vmovupd [rdi + 0],   zmm31
    vmovupd [rdi + 64],  zmm31
    vmovupd [rdi + 128], zmm31
    vmovupd [rdi + 192], zmm31
    add  rdi, r9
    dec  rcx
    jnz  .Lnttsplit_ext_z32_plane
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext_bulk_zero:
    mov  rsi, [rsp + 192]
    lea  rsi, [rsi + 8*r14]
    mov  r9,  [rsp + 248]
    mov  r8,  [rsp + 232]
.Lnttsplit_ext_bz_plane:
    mov  rdi, rsi
    mov  rcx, rax
    cmp  rcx, 8
    jb   .Lnttsplit_ext_bz_tail
.p2align 4
.Lnttsplit_ext_bz8:
    vmovupd [rdi], zmm31
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lnttsplit_ext_bz8
.Lnttsplit_ext_bz_tail:
    test rcx, rcx
    jz   .Lnttsplit_ext_bz_next
.Lnttsplit_ext_bz1:
    vmovsd [rdi], xmm31
    lea  rdi, [rdi + 8]
    dec  rcx
    jnz  .Lnttsplit_ext_bz1
.Lnttsplit_ext_bz_next:
    add  rsi, r9
    dec  r8
    jnz  .Lnttsplit_ext_bz_plane
    jmp  .Lnttsplit_done

.Lnttsplit_ext_nonzero:
    cmp  r10, 432
    ja   .Lnttsplit_ext_scalar
    cmp  rax, 32
    jb   .Lnttsplit_ext_try16
    mov  rcx, [rsp + 256]               // 32-lane limb_margin
    test r12, r12
    jnz  .Lnttsplit_ext_try_strided
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, rcx
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_ext_try16
    jmp  .Lnttsplit_ext32_go

.Lnttsplit_ext_try_strided:
    lea  rdi, [r15 + 32]
    cmp  rdi, r13
    ja   .Lnttsplit_ext_try16
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, rcx
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_ext_try16
    mov  rsi, [rsp + 200]
    lea  rdi, [rbx + 2*r12]
    cmp  r13, 128
    jae  .Lnttsplit_ext32_pf_off
    lea  rdi, [rbx + 4*r12]
.Lnttsplit_ext32_pf_off:
    add  rdi, r15
    imul rdi, r10
    cmp  rdi, [rsp + 224]
    jae  .Lnttsplit_ext32_pf_adv
    shr  rdi, 6
    lea  rdi, [rsi + 8*rdi]
    prefetcht1 [rdi + 0]
    prefetcht1 [rdi + 64]
    prefetcht1 [rdi + 128]
    prefetcht1 [rdi + 192]
    prefetcht1 [rdi + 256]
    prefetcht1 [rdi + 320]
    prefetcht1 [rdi + 384]
    cmp  r10d, 96
    jbe  .Lnttsplit_ext32_pf_adv
    prefetcht1 [rdi + 448]
    prefetcht1 [rdi + 512]
    prefetcht1 [rdi + 576]
    cmp  r10d, 160
    jbe  .Lnttsplit_ext32_pf_adv
    prefetcht1 [rdi + 640]
    prefetcht1 [rdi + 704]
    prefetcht1 [rdi + 768]
    cmp  r10d, 208
    jbe  .Lnttsplit_ext32_pf_adv
    prefetcht1 [rdi + 832]
    prefetcht1 [rdi + 896]
.Lnttsplit_ext32_pf_adv:
    add  r15, 32
    cmp  r15, r13
    jb   .Lnttsplit_ext32_pf_done
    xor  r15d, r15d
    add  rbx, r12
    jmp  .Lnttsplit_ext32_pf_done

.Lnttsplit_ext32_go:
    mov  rsi, [rsp + 200]
.Lnttsplit_ext32_pf_done:
    lea  r8,  [8*r10]
    cmp  r10d, 64
    ja   .Lnttsplit_ext32_b96

    SPLIT64_VEC8 zmm0, zmm13
    SPLIT64_VEC8 zmm1, zmm13
    SPLIT64_VEC8 zmm2, zmm13
    SPLIT64_VEC8 zmm3, zmm13
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    cmp  r10d, 48
    ja   .Lnttsplit_ext32_b64_2ch
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_b64_2ch:
    vpandq     zmm4, zmm0, zmm18
    vpandq     zmm5, zmm1, zmm18
    vpandq     zmm6, zmm2, zmm18
    vpandq     zmm7, zmm3, zmm18
    vpsrlq     zmm0, zmm0, 48
    vpsrlq     zmm1, zmm1, 48
    vpsrlq     zmm2, zmm2, 48
    vpsrlq     zmm3, zmm3, 48
    jmp  .Lnttsplit_ext32_store_2ch

.Lnttsplit_ext32_b96:
    cmp  r10d, 96
    ja   .Lnttsplit_ext32_b128
    SPLIT96_VEC8 zmm0, zmm4
    SPLIT96_VEC8 zmm1, zmm5
    SPLIT96_VEC8 zmm2, zmm6
    SPLIT96_VEC8 zmm3, zmm7
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
.Lnttsplit_ext32_store_2ch:
    mov  r9,  [rsp + 248]
    vcvtuqq2pd zmm4, zmm4
    vcvtuqq2pd zmm5, zmm5
    vcvtuqq2pd zmm6, zmm6
    vcvtuqq2pd zmm7, zmm7
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vmovupd [rdi + 0],   zmm4
    vmovupd [rdi + 64],  zmm5
    vmovupd [rdi + 128], zmm6
    vmovupd [rdi + 192], zmm7
    add  rdi, r9
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_b128:
    cmp  r10d, 128
    ja   .Lnttsplit_ext32_b160
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    SPLIT128_VEC8 zmm0, [rdi + r9 + 0],   [rdi + 0]
    SPLIT128_VEC8 zmm1, [rdi + r9 + 64],  [rdi + 64]
    SPLIT128_VEC8 zmm2, [rdi + r9 + 128], [rdi + 128]
    SPLIT128_VEC8 zmm3, [rdi + r9 + 192], [rdi + 192]
    vmovupd [rdi + 2*r9 + 0],   zmm0
    vmovupd [rdi + 2*r9 + 64],  zmm1
    vmovupd [rdi + 2*r9 + 128], zmm2
    vmovupd [rdi + 2*r9 + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_b160:
    cmp  r10d, 160
    ja   .Lnttsplit_ext32_b192
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    SPLIT160_VEC8 zmm0, [rdi + r9 + 0],   [rdi + 0]
    SPLIT160_VEC8 zmm1, [rdi + r9 + 64],  [rdi + 64]
    SPLIT160_VEC8 zmm2, [rdi + r9 + 128], [rdi + 128]
    SPLIT160_VEC8 zmm3, [rdi + r9 + 192], [rdi + 192]
    cmp  r10d, 144
    ja   .Lnttsplit_ext32_store_4ch
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vmovupd [rdi + 2*r9 + 0],   zmm0
    vmovupd [rdi + 2*r9 + 64],  zmm1
    vmovupd [rdi + 2*r9 + 128], zmm2
    vmovupd [rdi + 2*r9 + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_b192:
    cmp  r10d, 192
    ja   .Lnttsplit_ext32_b208
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    SPLIT192_VEC8 zmm0, [rdi + 2*r9 + 0],   [rdi + r9 + 0],   [rdi + 0]
    SPLIT192_VEC8 zmm1, [rdi + 2*r9 + 64],  [rdi + r9 + 64],  [rdi + 64]
    SPLIT192_VEC8 zmm2, [rdi + 2*r9 + 128], [rdi + r9 + 128], [rdi + 128]
    SPLIT192_VEC8 zmm3, [rdi + 2*r9 + 192], [rdi + r9 + 192], [rdi + 192]
    lea  rdi, [rdi + 2*r9]
    vmovupd [rdi + r9 + 0],   zmm0
    vmovupd [rdi + r9 + 64],  zmm1
    vmovupd [rdi + r9 + 128], zmm2
    vmovupd [rdi + r9 + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_b208:
    cmp  r10d, 240
    ja   .Lnttsplit_ext32_b384
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    lea  r8,  [rdi + 2*r9]
    add  r8,  r9
    SPLIT208_VEC8 zmm0, [r8 + 0],   [rdi + 2*r9 + 0],   [rdi + r9 + 0],   [rdi + 0]
    SPLIT208_VEC8 zmm1, [r8 + 64],  [rdi + 2*r9 + 64],  [rdi + r9 + 64],  [rdi + 64]
    SPLIT208_VEC8 zmm2, [r8 + 128], [rdi + 2*r9 + 128], [rdi + r9 + 128], [rdi + 128]
    SPLIT208_VEC8 zmm3, [r8 + 192], [rdi + 2*r9 + 192], [rdi + r9 + 192], [rdi + 192]
    vmovupd [r8 + r9 + 0],   zmm0
    vmovupd [r8 + r9 + 64],  zmm1
    vmovupd [r8 + r9 + 128], zmm2
    vmovupd [r8 + r9 + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_b384:
    SPLIT384_VEC8 320, 256
    SPLIT384_VEC8 384, 256
    SPLIT384_VEC8 448, 256
    SPLIT384_VEC8 512, 256
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    mov  rcx, [rsp + 232]
    xor  eax, eax
.Lnttsplit_ext32_b384_plane:
    vcvtuqq2pd zmm4, [rsp + rax + 320]
    vcvtuqq2pd zmm5, [rsp + rax + 384]
    vcvtuqq2pd zmm6, [rsp + rax + 448]
    vcvtuqq2pd zmm7, [rsp + rax + 512]
    vmovupd [rdi + 0],   zmm4
    vmovupd [rdi + 64],  zmm5
    vmovupd [rdi + 128], zmm6
    vmovupd [rdi + 192], zmm7
    add  rdi, r9
    add  rax, 256
    dec  rcx
    jnz  .Lnttsplit_ext32_b384_plane
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext32_store_4ch:
    lea  rdi, [rdi + 2*r9]
    vpandq     zmm4, zmm0, zmm18
    vpandq     zmm5, zmm1, zmm18
    vpandq     zmm6, zmm2, zmm18
    vpandq     zmm7, zmm3, zmm18
    vpsrlq     zmm0, zmm0, 48
    vpsrlq     zmm1, zmm1, 48
    vpsrlq     zmm2, zmm2, 48
    vpsrlq     zmm3, zmm3, 48
    vcvtuqq2pd zmm4, zmm4
    vcvtuqq2pd zmm5, zmm5
    vcvtuqq2pd zmm6, zmm6
    vcvtuqq2pd zmm7, zmm7
    vmovupd [rdi + 0],   zmm4
    vmovupd [rdi + 64],  zmm5
    vmovupd [rdi + 128], zmm6
    vmovupd [rdi + 192], zmm7
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vmovupd [rdi + r9 + 0],   zmm0
    vmovupd [rdi + r9 + 64],  zmm1
    vmovupd [rdi + r9 + 128], zmm2
    vmovupd [rdi + r9 + 192], zmm3
    add  r14, 32
    jmp  .Lnttsplit_ext_loop

    // 16-lane (2-ZMM) vectorized planar extraction path for tile_cols == 16 (R >= 1024)
    // and 16..31 tails!
.Lnttsplit_ext_try16:
    cmp  rax, 16
    jb   .Lnttsplit_ext_scalar
    mov  rcx, [rsp + 240]               // 16-lane limb_margin
    test r12, r12
    jnz  .Lnttsplit_ext_try16_strided
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, rcx
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_ext_scalar
    jmp  .Lnttsplit_ext16_go

.Lnttsplit_ext_try16_strided:
    lea  rdi, [r15 + 16]
    cmp  rdi, r13
    ja   .Lnttsplit_ext_scalar
    mov  rdi, rdx
    shr  rdi, 6
    add  rdi, rcx
    cmp  rdi, [rsp + 216]
    ja   .Lnttsplit_ext_scalar
    mov  rsi, [rsp + 200]
    lea  rdi, [rbx + 4*r12]
    add  rdi, r15
    imul rdi, r10
    cmp  rdi, [rsp + 224]
    jae  .Lnttsplit_ext16_pf_adv
    shr  rdi, 6
    lea  rdi, [rsi + 8*rdi]
    prefetcht0 [rdi + 0]
    prefetcht0 [rdi + 64]
    prefetcht0 [rdi + 128]
    prefetcht0 [rdi + 192]
    cmp  r10d, 96
    jbe  .Lnttsplit_ext16_pf_adv
    prefetcht0 [rdi + 256]
    prefetcht0 [rdi + 320]
    cmp  r10d, 160
    jbe  .Lnttsplit_ext16_pf_adv
    prefetcht0 [rdi + 384]
    prefetcht0 [rdi + 448]
.Lnttsplit_ext16_pf_adv:
    add  r15, 16
    cmp  r15, r13
    jb   .Lnttsplit_ext16_pf_done
    xor  r15d, r15d
    add  rbx, r12
    jmp  .Lnttsplit_ext16_pf_done

.Lnttsplit_ext16_go:
    mov  rsi, [rsp + 200]
.Lnttsplit_ext16_pf_done:
    lea  r8,  [8*r10]
    cmp  r10d, 64
    ja   .Lnttsplit_ext16_b96

    SPLIT64_VEC8 zmm0, zmm13
    SPLIT64_VEC8 zmm1, zmm13
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    cmp  r10d, 48
    ja   .Lnttsplit_ext16_b64_2ch
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vmovupd [rdi + 0],  zmm0
    vmovupd [rdi + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_b64_2ch:
    vpandq     zmm4, zmm0, zmm18
    vpandq     zmm5, zmm1, zmm18
    vpsrlq     zmm0, zmm0, 48
    vpsrlq     zmm1, zmm1, 48
    jmp  .Lnttsplit_ext16_store_2ch

.Lnttsplit_ext16_b96:
    cmp  r10d, 96
    ja   .Lnttsplit_ext16_b128
    SPLIT96_VEC8 zmm0, zmm4
    SPLIT96_VEC8 zmm1, zmm5
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
.Lnttsplit_ext16_store_2ch:
    mov  r9,  [rsp + 248]
    vcvtuqq2pd zmm4, zmm4
    vcvtuqq2pd zmm5, zmm5
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vmovupd [rdi + 0],  zmm4
    vmovupd [rdi + 64], zmm5
    add  rdi, r9
    vmovupd [rdi + 0],  zmm0
    vmovupd [rdi + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_b128:
    cmp  r10d, 128
    ja   .Lnttsplit_ext16_b160
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    SPLIT128_VEC8 zmm0, [rdi + r9 + 0],  [rdi + 0]
    SPLIT128_VEC8 zmm1, [rdi + r9 + 64], [rdi + 64]
    vmovupd [rdi + 2*r9 + 0],  zmm0
    vmovupd [rdi + 2*r9 + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_b160:
    cmp  r10d, 160
    ja   .Lnttsplit_ext16_b192
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    SPLIT160_VEC8 zmm0, [rdi + r9 + 0],  [rdi + 0]
    SPLIT160_VEC8 zmm1, [rdi + r9 + 64], [rdi + 64]
    cmp  r10d, 144
    ja   .Lnttsplit_ext16_store_4ch
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vmovupd [rdi + 2*r9 + 0],  zmm0
    vmovupd [rdi + 2*r9 + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_b192:
    cmp  r10d, 192
    ja   .Lnttsplit_ext16_b208
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    SPLIT192_VEC8 zmm0, [rdi + 2*r9 + 0],  [rdi + r9 + 0],  [rdi + 0]
    SPLIT192_VEC8 zmm1, [rdi + 2*r9 + 64], [rdi + r9 + 64], [rdi + 64]
    lea  rdi, [rdi + 2*r9]
    vmovupd [rdi + r9 + 0],  zmm0
    vmovupd [rdi + r9 + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_b208:
    cmp  r10d, 240
    ja   .Lnttsplit_ext16_b384
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    lea  r8,  [rdi + 2*r9]
    add  r8,  r9
    SPLIT208_VEC8 zmm0, [r8 + 0],  [rdi + 2*r9 + 0],  [rdi + r9 + 0],  [rdi + 0]
    SPLIT208_VEC8 zmm1, [r8 + 64], [rdi + 2*r9 + 64], [rdi + r9 + 64], [rdi + 64]
    vmovupd [r8 + r9 + 0],  zmm0
    vmovupd [r8 + r9 + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_b384:
    SPLIT384_VEC8 320, 128
    SPLIT384_VEC8 384, 128
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  r9,  [rsp + 248]
    mov  rcx, [rsp + 232]
    xor  eax, eax
.Lnttsplit_ext16_b384_plane:
    vcvtuqq2pd zmm4, [rsp + rax + 320]
    vcvtuqq2pd zmm5, [rsp + rax + 384]
    vmovupd [rdi + 0],  zmm4
    vmovupd [rdi + 64], zmm5
    add  rdi, r9
    add  rax, 128
    dec  rcx
    jnz  .Lnttsplit_ext16_b384_plane
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext16_store_4ch:
    lea  rdi, [rdi + 2*r9]
    vpandq     zmm4, zmm0, zmm18
    vpandq     zmm5, zmm1, zmm18
    vpsrlq     zmm0, zmm0, 48
    vpsrlq     zmm1, zmm1, 48
    vcvtuqq2pd zmm4, zmm4
    vcvtuqq2pd zmm5, zmm5
    vmovupd [rdi + 0],  zmm4
    vmovupd [rdi + 64], zmm5
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vmovupd [rdi + r9 + 0],  zmm0
    vmovupd [rdi + r9 + 64], zmm1
    add  r14, 16
    jmp  .Lnttsplit_ext_loop

.Lnttsplit_ext_scalar:
    test r12, r12
    jnz  .Lnttsplit_ext_sc_strided
    lea  rdx, [r11 + r14]
    jmp  .Lnttsplit_ext_sc_idx_ok
.Lnttsplit_ext_sc_strided:
    lea  rdx, [rbx + r15]
    inc  r15
    cmp  r15, r13
    jb   .Lnttsplit_ext_sc_idx_ok
    xor  r15d, r15d
    add  rbx, r12
.Lnttsplit_ext_sc_idx_ok:
    imul rdx, r10                       // bit_pos = idx * b
    mov  rsi, [rsp + 200]
    mov  r9,  [rsp + 216]
    mov  rdi, [rsp + 192]
    lea  rdi, [rdi + 8*r14]
    mov  rax, [rsp + 232]
    mov  [rsp + 0], rax                 // rem_chunks
    xor  r8d, r8d                       // ch_bit_off = 0
.Lnttsplit_ext_sc_ch:
    mov  rcx, r10
    sub  rcx, r8
    mov  eax, 48
    cmp  rcx, rax
    cmova rcx, rax                      // c_w = min(48, b - ch_bit_off)
    lea  rax, [rdx + r8]                // c_bit
    xor  r13d, r13d
    cmp  rax, [rsp + 224]
    jae  .Lnttsplit_ext_sc_emit
    mov  r11, rax
    shr  r11, 6
    cmp  r11, r9
    jae  .Lnttsplit_ext_sc_emit
    and  eax, 63
    shrx r13, [rsi + 8*r11], rax
    inc  r11
    add  eax, ecx
    cmp  eax, 64
    jbe  .Lnttsplit_ext_sc_mask
    cmp  r11, r9
    jae  .Lnttsplit_ext_sc_mask
    sub  eax, ecx
    neg  eax
    add  eax, 64
    shlx r11, [rsi + 8*r11], rax
    or   r13, r11
.Lnttsplit_ext_sc_mask:
    bzhi r13, r13, rcx
.Lnttsplit_ext_sc_emit:
    vcvtusi2sd xmm0, xmm0, r13
    vmovsd [rdi], xmm0
    add  rdi, [rsp + 248]
    add  r8, 48
    dec  qword ptr [rsp + 0]
    jnz  .Lnttsplit_ext_sc_ch

    mov  rdx, [rsp + 208]
    mov  r11, [rdx + 8]
    mov  r13, [rdx + 40]
    inc  r14
    jmp  .Lnttsplit_ext_loop

    // ========================================================================
    // Planar 48-bit chunk modular Horner reduction mode (cfg.mode == 2)
    // ========================================================================
.Lnttsplit_reduce_entry:
    mov  r10, [rdx + 24]                // b = coeff_bits
    mov  r11, [rdx + 48]                // p (IEEE-754 f64 bits)
    vbroadcastsd zmm29, [rdx + 48]      // p
    vbroadcastsd zmm30, [rdx + 56]      // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0

    mov  r9,  r8                        // default plane_count = count
    mov  ecx, 256                       // default 32-lane source step = 256 B (contiguous)
    mov  rax, [rdx + 32]                // col_stride (0 => contiguous; != 0 => 32-col strided tile)
    test rax, rax
    jz   .Lnttsplit_red_stride_calc
    mov  r9,  [rdx + 0]                 // in_limbs = extracted total count for plane stride
    mov  rcx, [rdx + 8]                 // start_coeff = column offset within extracted row
    lea  rsi, [rsi + 8*rcx]
    lea  rcx, [8*rax]                   // source row step = col_stride * 8 bytes
.Lnttsplit_red_stride_calc:
    cmp  r9,  32
    jb   .Lnttsplit_red_stride_ok
    add  r9,  7
    and  r9,  -8
    add  r9,  8
.Lnttsplit_red_stride_ok:
    shl  r9,  3                         // plane_stride_bytes

    lea  rax, [r10 + 47]
    cmp  r10, 32768
    ja   .Lnttsplit_red_div_b
    imul rax, rax, 0xAAAB
    shr  rax, 21                        // exact (b + 47) / 48 for all b <= 65000!
    mov  r12, rax
    jmp  .Lnttsplit_red_set_step
.Lnttsplit_red_div_b:
    xor  edx, edx
    mov  r12d, 48
    div  r12
    mov  r12, rax
.Lnttsplit_red_set_step:
    mov  r10, rcx                       // r10 = source step per 32-lane iteration (256 or col_stride*8)

    movabs rax, 0x42F0000000000000      // 2^48 = 281474976710656.0 (exact IEEE-754 f64)
    cmp  r11, rax
    jbe  .Lnttsplit_red_small_p         // p_u64 <= 2^48 -> general loop
    vmovq        xmm0, rax
    vbroadcastsd zmm28, xmm0            // zmm28 = 2^48 (since p > 2^48!)
    vmulpd       zmm27, zmm28, zmm30    // zmm27 = 2^48 * inv_p (exact exponent +48!)
    cmp  r8,  32
    jb   .Lnttsplit_red_gen
    cmp  r12, 2
    je   .Lnttsplit_red2
    cmp  r12, 3
    je   .Lnttsplit_red3
    cmp  r12, 4
    je   .Lnttsplit_red4
    cmp  r12, 5
    je   .Lnttsplit_red5
    ja   .Lnttsplit_red_ge6
    jmp  .Lnttsplit_red_gen

.Lnttsplit_red_small_p:
    vmovq       xmm0, r11
    vcvttsd2usi rcx, xmm0
    mov  eax, 1
    shl  rax, 48
    xor  edx, edx
    div  rcx
    vcvtusi2sd   xmm0, xmm0, rdx
    vbroadcastsd zmm28, xmm0
    jmp  .Lnttsplit_red_gen

.Lnttsplit_red_ge6:
    mov  r13, r12
    dec  r13
    imul r13, r9
.p2align 6
.Lnttsplit_red_ge6_loop32:
    lea  rbx, [rsi + r13]
    vmovupd zmm0, [rbx + 0]
    vmovupd zmm1, [rbx + 64]
    vmovupd zmm2, [rbx + 128]
    vmovupd zmm3, [rbx + 192]
    mov  rax, r12
    dec  rax
.Lnttsplit_red_ge6_ch:
    sub  rbx, r9
    ZMM_HORNER48_LAZY4 zmm28, zmm27, rbx
    dec  rax
    jnz  .Lnttsplit_red_ge6_ch
    ZMM_FIX_NEG4 zmm0, zmm1, zmm2, zmm3     // the lazy chain ends within (-0.625 p, 1.625 p)
    ZMM_FIX_GE4 zmm0, zmm1, zmm2, zmm3
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rsi, r10
    add  rdi, 256
    sub  r8,  32
    cmp  r8,  32
    jae  .Lnttsplit_red_ge6_loop32
    jmp  .Lnttsplit_red_gen

.Lnttsplit_red2:
    lea  r13, [rsi + r9]
.p2align 6
.Lnttsplit_red2_loop32:
    vmovupd zmm0, [r13 + 0]
    vmovupd zmm1, [r13 + 64]
    vmovupd zmm2, [r13 + 128]
    vmovupd zmm3, [r13 + 192]
    ZMM_HORNER48_LAST4 zmm28, zmm27, rsi
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rsi, r10
    add  r13, r10
    add  rdi, 256
    sub  r8,  32
    cmp  r8,  32
    jae  .Lnttsplit_red2_loop32
    jmp  .Lnttsplit_red_gen

.Lnttsplit_red3:
    lea  r13, [rsi + r9]
    lea  r14, [r13 + r9]
.p2align 6
.Lnttsplit_red3_loop32:
    vmovupd zmm0, [r14 + 0]
    vmovupd zmm1, [r14 + 64]
    vmovupd zmm2, [r14 + 128]
    vmovupd zmm3, [r14 + 192]
    ZMM_HORNER48_LAZY4 zmm28, zmm27, r13
    ZMM_HORNER48_LAST4 zmm28, zmm27, rsi
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rsi, r10
    add  r13, r10
    add  r14, r10
    add  rdi, 256
    sub  r8,  32
    cmp  r8,  32
    jae  .Lnttsplit_red3_loop32
    jmp  .Lnttsplit_red_gen

.Lnttsplit_red4:
    lea  r13, [rsi + r9]
    lea  r14, [r13 + r9]
    lea  r15, [r14 + r9]
.p2align 6
.Lnttsplit_red4_loop32:
    vmovupd zmm0, [r15 + 0]
    vmovupd zmm1, [r15 + 64]
    vmovupd zmm2, [r15 + 128]
    vmovupd zmm3, [r15 + 192]
    ZMM_HORNER48_LAZY4 zmm28, zmm27, r14
    ZMM_HORNER48_LAZY4 zmm28, zmm27, r13
    ZMM_HORNER48_LAST4 zmm28, zmm27, rsi
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rsi, r10
    add  r13, r10
    add  r14, r10
    add  r15, r10
    add  rdi, 256
    sub  r8,  32
    cmp  r8,  32
    jae  .Lnttsplit_red4_loop32
    jmp  .Lnttsplit_red_gen

.Lnttsplit_red5:
    lea  r13, [rsi + r9]
    lea  r14, [r13 + r9]
    lea  r15, [r14 + r9]
    lea  rbx, [r15 + r9]
.p2align 6
.Lnttsplit_red5_loop32:
    vmovupd zmm0, [rbx + 0]
    vmovupd zmm1, [rbx + 64]
    vmovupd zmm2, [rbx + 128]
    vmovupd zmm3, [rbx + 192]
    ZMM_HORNER48_LAZY4 zmm28, zmm27, r15
    ZMM_HORNER48_LAZY4 zmm28, zmm27, r14
    ZMM_HORNER48_LAZY4 zmm28, zmm27, r13
    ZMM_HORNER48_LAST4 zmm28, zmm27, rsi
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rsi, r10
    add  r13, r10
    add  r14, r10
    add  r15, r10
    add  rbx, r10
    add  rdi, 256
    sub  r8,  32
    cmp  r8,  32
    jae  .Lnttsplit_red5_loop32

.Lnttsplit_red_gen:
    cmp  r8,  8
    jb   .Lnttsplit_red_tail
.Lnttsplit_red_loop8:
    vpxorq zmm0, zmm0, zmm0
    mov  rax, r12
    mov  rbx, r12
    dec  rbx
    imul rbx, r9
    add  rbx, rsi
.Lnttsplit_red_ch8:
    vmovupd zmm1, [rbx]
    vcmppd  k1, zmm1, zmm29, 13
    vsubpd  zmm1 {k1}, zmm1, zmm29
    cmp  rax, r12
    je   .Lnttsplit_red_add8
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
.Lnttsplit_red_add8:
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1
    sub  rbx, r9
    dec  rax
    jnz  .Lnttsplit_red_ch8
    vmovupd [rdi], zmm0
    add  rsi, 64
    add  rdi, 64
    sub  r8,  8
    cmp  r8,  8
    jae  .Lnttsplit_red_loop8

.Lnttsplit_red_tail:
    test r8,  r8
    jz   .Lnttsplit_fast_done
    mov  eax, 0xFF
    bzhi eax, eax, r8d
    kmovw k5, eax
    vpxorq zmm0, zmm0, zmm0
    mov  rax, r12
    mov  rbx, r12
    dec  rbx
    imul rbx, r9
    add  rbx, rsi
.Lnttsplit_red_cht:
    vmovupd zmm1 {k5}{z}, [rbx]
    vcmppd  k1, zmm1, zmm29, 13
    vsubpd  zmm1 {k1}, zmm1, zmm29
    cmp  rax, r12
    je   .Lnttsplit_red_addt
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
.Lnttsplit_red_addt:
    ZMM_ADD_MOD zmm0, zmm0, zmm1, k1
    sub  rbx, r9
    dec  rax
    jnz  .Lnttsplit_red_cht
    vmovupd [rdi] {k5}, zmm0

.Lnttsplit_fast_done:
    VEC_LEAVE_FAST

.Lnttsplit_done:
    VEC_LEAVE

// [13] ntt_fwd(buf: rdi, twiddles: rsi, n: rdx, prime: rcx)
// In-register Radix-16 DIF passes across ZMM0..ZMM31, plus Radix-8/4/2 top
// alignment and in-register Radix-16 bottom pass (m = 8, 4, 2, 1).
LOCAL_FN supi_k_ntt_fwd
    VEC_ENTER 1152
    cmp  rdx, 1
    jbe  .Lnttfwd_done

    mov  qword ptr [rsp + 1128], 0
    mov  qword ptr [rsp + 1144], 0

    vbroadcastsd zmm29, [rcx + 0]       // p
    vbroadcastsd zmm30, [rcx + 8]       // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0

    cmp  rdx, 16
    jb   .Lnttfwd_small

.Lnttfwd_ge16_entry:
    mov  [rsp + 0], rdi                 // orig_buf
    mov  [rsp + 8], rdx                 // orig_n
    mov  rax, [rcx + 24]                // raw l1_sub
    mov  rbx, [rcx + 32]                // raw l2_sub
    cmp  rax, rdx
    jae  .Lnttfwd_single_sub
    mov  r8d, 64
    cmp  rax, 64
    cmovb rax, r8
    lzcnt r9, rax
    mov  ecx, 63
    sub  ecx, r9d                       // k1 = log2(l1_sub) >= 6
    mov  eax, 1
    shl  rax, cl                        // l1_sub = 2^k1
    cmp  rdx, rax
    jbe  .Lnttfwd_single_sub
    cmp  ecx, 6
    jbe  .Lnttfwd_keep_k1
    tzcnt r8, rdx
    xor  r8d, ecx
    test r8d, 1
    jz   .Lnttfwd_keep_k1
    dec  ecx
    shr  rax, 1                         // halve l1_sub when log2(orig_n) - k1 is odd (pure R4 above L1)
.Lnttfwd_keep_k1:
    mov  [rsp + 1072], rax              // l1_sub
    mov  [rsp + 1080], rcx              // k1
    jmp  .Lnttfwd_above_start

.Lnttfwd_single_sub:
    mov  [rsp + 16], rdx                // sub_n = orig_n
    mov  qword ptr [rsp + 24], 1        // num_subs = 1
    mov  qword ptr [rsp + 1048], 0      // num_l2 = 0
    mov  qword ptr [rsp + 1056], 1      // sub_end = 1
    jmp  .Lnttfwd_sub_init

    // Top DIF passes above sub_n = l1_sub using 4-stream Radix-4 / 2-stream Radix-2
    // with 2-level l2_sub + l1_sub sub-blocking when n > l2_sub.
.Lnttfwd_above_start:
    cmp  rbx, rdx
    jae  .Lnttfwd_no_l2_mode
    lea  r8,  [rax + rax]               // min l2_sub = 2 * l1_sub
    cmp  rbx, r8
    cmovb rbx, r8
    lzcnt r9, rbx
    mov  ecx, 63
    sub  ecx, r9d                       // k2 = log2(l2_sub) > k1
    mov  eax, 1
    shl  rax, cl                        // l2_sub = 2^k2
    mov  r8d, ecx
    sub  r8d, [rsp + 1080]              // stages in L2 = k2 - k1
    cmp  r8d, 2
    jbe  .Lnttfwd_keep_k2
    test r8d, 1
    jz   .Lnttfwd_keep_k2
    dec  ecx
    shr  rax, 1                         // halve l2_sub when k2 - k1 is odd (pure R4 in L2 and L3)
.Lnttfwd_keep_k2:
    cmp  rdx, rax
    ja   .Lnttfwd_l2_mode

.Lnttfwd_no_l2_mode:
    mov  qword ptr [rsp + 1024], 1      // tw_root_blk = 1
    mov  qword ptr [rsp + 1032], 0      // is_l2_local = 0
    mov  qword ptr [rsp + 1048], 0      // num_l2 = 0
    tzcnt r15, rdx
    sub  r15, [rsp + 1080]              // stages above l1_sub
    mov  r12, 1                         // b_blocks = 1
    mov  r13, rdx
    shr  r13, 1                         // m = n / 2
    xor  edx, edx                       // stages since the values were last within p of zero
    jmp  .Lnttfwd_above_r4

.Lnttfwd_l2_mode:
    mov  [rsp + 1088], rax              // l2_sub
    mov  [rsp + 1096], rcx              // k2
    mov  r8,  rcx
    sub  r8,  [rsp + 1080]              // k_diff = k2 - k1 >= 1
    mov  [rsp + 1104], r8
    mov  eax, 1
    mov  ecx, r8d
    shl  rax, cl                        // subs_per_l2 = 1 << (k2 - k1)
    mov  [rsp + 1112], rax
    mov  rcx, [rsp + 1096]
    mov  rax, rdx
    shr  rax, cl
    mov  [rsp + 1048], rax              // num_l2 = orig_n / l2_sub
    mov  qword ptr [rsp + 1040], 0      // l2_idx = 0
    mov  qword ptr [rsp + 1024], 1      // tw_root_blk = 1
    mov  qword ptr [rsp + 1032], 0      // is_l2_local = 0
    tzcnt r15, rdx
    sub  r15, [rsp + 1096]              // stages above l2_sub
    mov  r12, 1                         // b_blocks = 1
    mov  r13, rdx
    shr  r13, 1                         // m = n / 2
    xor  edx, edx                       // stages since the values were last within p of zero

.Lnttfwd_above_r4:
    cmp  r15, 2
    jb   .Lnttfwd_above_r2
    // Lazy values may go through four stages between two reductions (from within p of zero
    // they stay within 7.0 p, as in the Radix-16 passes below). A pass therefore leaves its
    // reduction to the next one where the two together are four stages or fewer; the last
    // pass above sub_n always reduces. ecx: this pass reduces.
    add  edx, 2
    mov  ecx, 1
    lea  rax, [r15 - 2]                 // stages left above sub_n after this pass
    test rax, rax
    jz   .Lnttfwd_above_r4_red
    cmp  rax, 2
    mov  r9d, 2
    cmova rax, r9                       // the stages of the next pass
    add  eax, edx
    cmp  eax, 4
    ja   .Lnttfwd_above_r4_red
    xor  ecx, ecx
    jmp  .Lnttfwd_above_r4_go
.Lnttfwd_above_r4_red:
    xor  edx, edx
.Lnttfwd_above_r4_go:
    mov  r14, r13
    shr  r14, 1                         // s = m / 2 >= 2048 (multiple of 32)
    mov  rbx, r14
    shl  rbx, 3                         // s_bytes (4 streams = 8 ways across 2 SMT threads <= 12-way L1d)
    xor  r8d, r8d
.Lnttfwd_above_r4_blk:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r14
    mov  rax, [rsp + 1024]
    imul rax, r12
    add  rax, r8
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttfwd_above_r4_gen
    add  rax, rax
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttfwd_above_r4_gen_from2
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm26, zmm30
    test ecx, ecx
    jnz  .Lnttfwd_above_r4_vec_w1_red
.p2align 6
.Lnttfwd_above_r4_vec_w1:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIF4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm8, zmm9
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_above_r4_vec_w1
    jmp  .Lnttfwd_above_r4_next

.p2align 6
.Lnttfwd_above_r4_vec_w1_red:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIF4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_above_r4_vec_w1_red
    jmp  .Lnttfwd_above_r4_next

.Lnttfwd_above_r4_gen_from2:
    shr  rax, 1
.Lnttfwd_above_r4_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm31, zmm26, zmm30
    test ecx, ecx
    jnz  .Lnttfwd_above_r4_vec_red
.p2align 4
.Lnttfwd_above_r4_vec:
    NTT_LOAD16_R4
    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIF4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIF4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_above_r4_vec
    jmp  .Lnttfwd_above_r4_next

.p2align 4
.Lnttfwd_above_r4_vec_red:
    NTT_LOAD16_R4
    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIF4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIF4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_above_r4_vec_red
.Lnttfwd_above_r4_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_above_r4_blk
    shl  r12, 2
    shr  r13, 2
    sub  r15, 2
    jmp  .Lnttfwd_above_r4

.Lnttfwd_above_r2:
    test r15, r15
    jz   .Lnttfwd_above_done
    mov  rbx, r13
    shl  rbx, 3                         // m_bytes = 16384 (m = 2048, multiple of 32)
    xor  r8d, r8d
.Lnttfwd_above_r2_blk:
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r13
    mov  rax, [rsp + 1024]
    imul rax, r12
    add  rax, r8
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttfwd_above_r2_gen
.p2align 4
.Lnttfwd_above_r2_vec_w1:
    NTT_LOAD8_R2
    NTT_BFY4_W1 zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_above_r2_vec_w1
    jmp  .Lnttfwd_above_r2_next

.Lnttfwd_above_r2_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm27, zmm24, zmm30
.p2align 4
.Lnttfwd_above_r2_vec:
    NTT_LOAD8_R2
    NTT_DIF4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_above_r2_vec
.Lnttfwd_above_r2_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_above_r2_blk

.Lnttfwd_above_done:
    cmp  qword ptr [rsp + 1048], 0
    je   .Lnttfwd_no_l2_subs
    cmp  qword ptr [rsp + 1032], 0
    jne  .Lnttfwd_l2_subs_go
    mov  rax, [rsp + 1072]
    mov  [rsp + 16], rax                // sub_n = l1_sub
    mov  rcx, [rsp + 1080]              // k1
    mov  rax, [rsp + 8]
    shr  rax, cl
    mov  [rsp + 24], rax                // num_subs = orig_n / l1_sub
.Lnttfwd_l2_blk_start:
    mov  rax, [rsp + 1040]              // l2_idx
    mov  rcx, [rsp + 1048]              // num_l2
    add  rcx, rax
    mov  [rsp + 1024], rcx              // tw_root_blk = num_l2 + l2_idx
    mov  qword ptr [rsp + 1032], 1      // is_l2_local = 1
    mov  rdi, rax
    imul rdi, [rsp + 1088]
    shl  rdi, 3                         // l2_idx * l2_sub * 8
    add  rdi, [rsp + 0]                 // l2_buf
    mov  r15, [rsp + 1104]              // stages_per_l2 = k2 - k1
    mov  r12, 1
    mov  r13, [rsp + 1088]
    shr  r13, 1                         // m = l2_sub / 2
    xor  edx, edx
    jmp  .Lnttfwd_above_r4

.Lnttfwd_l2_subs_go:
    mov  rax, [rsp + 1040]              // l2_idx
    imul rax, [rsp + 1112]              // sub_idx = l2_idx * subs_per_l2
    mov  [rsp + 32], rax
    add  rax, [rsp + 1112]
    mov  [rsp + 1056], rax              // sub_end = (l2_idx + 1) * subs_per_l2
    jmp  .Lnttfwd_sub_loop

.Lnttfwd_no_l2_subs:
    mov  rax, [rsp + 1072]
    mov  [rsp + 16], rax                // sub_n = l1_sub
    mov  rcx, [rsp + 1080]              // k1
    mov  rax, [rsp + 8]
    shr  rax, cl
    mov  [rsp + 24], rax                // num_subs = orig_n / l1_sub
    mov  [rsp + 1056], rax              // sub_end = num_subs

.Lnttfwd_sub_init:
    xor  eax, eax
    mov  [rsp + 32], rax                // sub_idx = 0

    // Depth-first L1d sub-block loop (each sub-block is <= 16 KiB, 100% L1d resident)
.Lnttfwd_sub_loop:
    mov  qword ptr [rsp + 56], 1        // inputs to sub-block are within 1.0p of zero
    mov  rax, [rsp + 32]                // sub_idx
    mov  rcx, [rsp + 24]                // num_subs
    add  rcx, rax
    mov  [rsp + 40], rcx                // tw_root = num_subs + sub_idx
    mov  rdx, [rsp + 16]                // sub_n
    imul rax, rdx
    shl  rax, 3
    add  rax, [rsp + 0]
    mov  rdi, rax                       // sub_buf

    tzcnt r15, rdx
    sub  r15, 4                         // remaining stages with m >= 16 inside sub-block
    mov  r12, 1                         // b_local = 1
    mov  r13, rdx
    shr  r13, 1                         // m = sub_n / 2

    // For sub_n == 512 (r15 == 5), run Radix-8 top pass first (leaving r15 == 2 -> Bot6)!
    // For sub_n == 2048 (r15 == 7), fall into R16 (4 stages) -> r15 == 3 -> Bot7 (7 stages) = 2 L1 passes!
    cmp  r15, 5
    jne  .Lnttfwd_r16_check
    mov  rbx, rdx                       // s_bytes = (sub_n / 8) * 8 = sub_n
    lea  rax, [rbx + 2*rbx]             // 3 * s_bytes
    mov  rcx, [rsp + 40]                // tw_root (b_local == 1)
    shl  rcx, 3                         // 8 * tw_root
    mov  r9,  rdi                       // sub_buf
    mov  r10, rdx
    shr  r10, 3                         // i_rem = sub_n / 8 (256 or 64)
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + rcx], r11
    jne  .Lnttfwd_r8_top_gen
    cmp  qword ptr [rsi + 2*rcx], r11
    jne  .Lnttfwd_r8_top_gen
    cmp  qword ptr [rsi + 4*rcx], r11
    jne  .Lnttfwd_r8_top_gen
    vbroadcastsd zmm28, [rsi + 2*rcx + 8]
    vmulpd       zmm31, zmm28, zmm30
    vmovsd       xmm20, [rsi + 4*rcx + 8]
    vmulsd       xmm20, xmm20, xmm30
    vmovsd       [rsp + 64], xmm20
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
.p2align 4
.Lnttfwd_r8_top_w1:
    NTT_LOAD16_R8

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2, zmm6,  zmm3, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    NTT_DIF4_SHOUP zmm8, zmm12, zmm28, zmm31, zmm9, zmm13, zmm28, zmm31, zmm10, zmm14, zmm28, zmm31, zmm11, zmm15, zmm28, zmm31

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIF2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+64, zmm5, zmm7, rsi+4*rcx+8, rsp+64
    NTT_DIF4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    NTT_STORE16_R8

    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttfwd_r8_top_w1
    jmp  .Lnttfwd_r8_top_done

.Lnttfwd_r8_top_gen:
    mov  qword ptr [rsp + 56], 0
    vbroadcastsd zmm28, [rsi + rcx]
    vmulpd       zmm31, zmm28, zmm30
    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    vmovupd      ymm20, [rsi + 4*rcx]
    vmulpd       ymm20, ymm20, ymm30
    vmovapd      [rsp + 64], ymm20
.p2align 4
.Lnttfwd_r8_top_vec:
    NTT_LOAD16_R8

    NTT_DIF4_SHOUP zmm0, zmm8,  zmm28, zmm31, zmm1, zmm9,  zmm28, zmm31, zmm2, zmm10, zmm28, zmm31, zmm3, zmm11, zmm28, zmm31
    NTT_DIF4_SHOUP zmm4, zmm12, zmm28, zmm31, zmm5, zmm13, zmm28, zmm31, zmm6, zmm14, zmm28, zmm31, zmm7, zmm15, zmm28, zmm31

    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIF4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIF4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+64+0,  zmm1, zmm3,  rsi+4*rcx+0,  rsp+64+0,  zmm4,  zmm6,  rsi+4*rcx+8,  rsp+64+8,  zmm5,  zmm7,  rsi+4*rcx+8,  rsp+64+8
    NTT_DIF4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+64+16, zmm9, zmm11, rsi+4*rcx+16, rsp+64+16, zmm12, zmm14, rsi+4*rcx+24, rsp+64+24, zmm13, zmm15, rsi+4*rcx+24, rsp+64+24

    NTT_STORE16_R8

    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttfwd_r8_top_vec

.Lnttfwd_r8_top_done:
    mov  rdx, [rsp + 16]
    mov  r12, 8
    mov  r13, rdx
    shr  r13, 4
    sub  r15, 3

    // 1. In-register Radix-16 pass inside L1d while r15 >= 4 (s_bytes = 128 B on sub_n = 2048!)
.Lnttfwd_r16_check:
    cmp  r15, 4
    jb   .Lnttfwd_top_rem

    mov  r14, r13
    shr  r14, 3                         // s = m / 8
    mov  rbx, r14
    shl  rbx, 3                         // s_bytes = s * 8
    xor  r8d, r8d                       // j_local = 0 .. b_local - 1

.Lnttfwd_r16_block:
    mov  [rsp + 48], r8
    mov  rcx, [rsp + 40]
    imul rcx, r12
    add  rcx, r8                        // tw_idx0 = tw_root * b_local + j_local
    shl  rcx, 3                         // 8 * tw_idx0
    vbroadcastsd zmm28, [rsi + rcx]
    vmulpd       zmm31, zmm28, zmm30

    mov  rax, r8
    shl  rax, 4
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r14                       // i_rem = s
    lea  rax, [rbx + 2*rbx]             // 3 * s_bytes
    cmp  qword ptr [rsp + 56], 0
    je   .Lnttfwd_r16_prep_gen
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + rcx], r11
    jne  .Lnttfwd_r16_prep_gen
    cmp  qword ptr [rsi + 2*rcx], r11
    jne  .Lnttfwd_r16_prep_gen
    cmp  qword ptr [rsi + 4*rcx], r11
    jne  .Lnttfwd_r16_prep_gen
    vbroadcastsd zmm28, [rsi + 2*rcx + 8]
    vmulpd       zmm31, zmm28, zmm30
    vmovupd      ymm20, [rsi + 4*rcx]
    vmovupd      zmm21, [rsi + 8*rcx]
    vmulpd       ymm20, ymm20, ymm30
    vmulpd       zmm21, zmm21, zmm30
    vmovapd      [rsp + 96],  ymm20
    vmovapd      [rsp + 128], zmm21
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30

.p2align 6
.Lnttfwd_r16_vec_w1:
    NTT_R16_LOAD16

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2, zmm6,  zmm3, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3

    NTT_DIF4_SHOUP zmm8, zmm12, zmm28, zmm31, zmm9, zmm13, zmm28, zmm31, zmm10, zmm14, zmm28, zmm31, zmm11, zmm15, zmm28, zmm31

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIF2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+96+8, zmm5, zmm7, rsi+4*rcx+8, rsp+96+8
    NTT_DIF4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    NTT_DIF4_SHOUP_MEM zmm0, zmm1, rsi+8*rcx+0,  rsp+128+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+128+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+128+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+128+24
    NTT_DIF4_SHOUP_MEM zmm8, zmm9, rsi+8*rcx+32, rsp+128+32, zmm10, zmm11, rsi+8*rcx+40, rsp+128+40, zmm12, zmm13, rsi+8*rcx+48, rsp+128+48, zmm14, zmm15, rsi+8*rcx+56, rsp+128+56

    NTT_R16_STORE16

    lea  r9, [r9 + 64]
    sub  r10, 8
    jnz  .Lnttfwd_r16_vec_w1
    jmp  .Lnttfwd_r16_blk_next

.Lnttfwd_r16_prep_gen:
    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    vmovupd      ymm20, [rsi + 4*rcx]
    vmovupd      zmm21, [rsi + 8*rcx]
    vmulpd       ymm20, ymm20, ymm30
    vmulpd       zmm21, zmm21, zmm30
    vmovapd      [rsp + 96],  ymm20
    vmovapd      [rsp + 128], zmm21

.p2align 6
.Lnttfwd_r16_vec:
    NTT_R16_LOAD16

    NTT_DIF4_SHOUP zmm0, zmm8,  zmm28, zmm31, zmm1, zmm9,  zmm28, zmm31, zmm2, zmm10, zmm28, zmm31, zmm3, zmm11, zmm28, zmm31
    NTT_DIF4_SHOUP zmm4, zmm12, zmm28, zmm31, zmm5, zmm13, zmm28, zmm31, zmm6, zmm14, zmm28, zmm31, zmm7, zmm15, zmm28, zmm31

    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIF4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIF4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+96+0,   zmm1,  zmm3,  rsi+4*rcx+0,  rsp+96+0,   zmm4,  zmm6,  rsi+4*rcx+8,  rsp+96+8,   zmm5,  zmm7,  rsi+4*rcx+8,  rsp+96+8
    NTT_DIF4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+96+16,  zmm9,  zmm11, rsi+4*rcx+16, rsp+96+16,  zmm12, zmm14, rsi+4*rcx+24, rsp+96+24,  zmm13, zmm15, rsi+4*rcx+24, rsp+96+24

    NTT_DIF4_SHOUP_MEM zmm0, zmm1,  rsi+8*rcx+0,  rsp+128+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+128+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+128+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+128+24
    NTT_DIF4_SHOUP_MEM zmm8, zmm9,  rsi+8*rcx+32, rsp+128+32, zmm10, zmm11, rsi+8*rcx+40, rsp+128+40, zmm12, zmm13, rsi+8*rcx+48, rsp+128+48, zmm14, zmm15, rsi+8*rcx+56, rsp+128+56

    NTT_R16_STORE16

    lea  r9, [r9 + 64]
    sub  r10, 8
    jnz  .Lnttfwd_r16_vec

.Lnttfwd_r16_blk_next:
    mov  r8, [rsp + 48]
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_r16_block

    shl  r12, 4
    shr  r13, 4
    sub  r15, 4
    jmp  .Lnttfwd_r16_check

.macro NTT_FWD_BOT4_STAGES
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    add  rax, rax
    vbroadcastf64x2 zmm8,  [rsi + 8*rax + 0]
    vbroadcastf64x2 zmm9,  [rsi + 8*rax + 16]
    vbroadcastf64x2 zmm10, [rsi + 8*rax + 32]
    vbroadcastf64x2 zmm11, [rsi + 8*rax + 48]
    vshufpd zmm8,  zmm8,  zmm8,  0xF0
    vshufpd zmm9,  zmm9,  zmm9,  0xF0
    vshufpd zmm10, zmm10, zmm10, 0xF0
    vshufpd zmm11, zmm11, zmm11, 0xF0

    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23

    NTT_PREP_WP4 zmm8, zmm9, zmm10, zmm11
    vshuff64x2 zmm24, zmm0, zmm1, 0x44
    vshuff64x2 zmm1,  zmm0, zmm1, 0xEE
    vshuff64x2 zmm25, zmm2, zmm3, 0x44
    vshuff64x2 zmm3,  zmm2, zmm3, 0xEE
    vshuff64x2 zmm26, zmm4, zmm5, 0x44
    vshuff64x2 zmm5,  zmm4, zmm5, 0xEE
    vshuff64x2 zmm27, zmm6, zmm7, 0x44
    vshuff64x2 zmm7,  zmm6, zmm7, 0xEE

    add  rax, rax
    vbroadcastf64x4 zmm0, [rsi + 8*rax + 0]
    vbroadcastf64x4 zmm2, [rsi + 8*rax + 32]
    vbroadcastf64x4 zmm4, [rsi + 8*rax + 64]
    vbroadcastf64x4 zmm6, [rsi + 8*rax + 96]
    vshufpd zmm0, zmm0, zmm0, 0xF0
    vshufpd zmm2, zmm2, zmm2, 0xF0
    vshufpd zmm4, zmm4, zmm4, 0xF0
    vshufpd zmm6, zmm6, zmm6, 0xF0

    NTT_DIF4_SHOUP zmm24, zmm1, zmm8, zmm20, zmm25, zmm3, zmm9, zmm21, zmm26, zmm5, zmm10, zmm22, zmm27, zmm7, zmm11, zmm23

    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm8,  zmm24, zmm1, 0x88
    vshuff64x2 zmm1,  zmm24, zmm1, 0xDD
    vshuff64x2 zmm9,  zmm25, zmm3, 0x88
    vshuff64x2 zmm3,  zmm25, zmm3, 0xDD
    vshuff64x2 zmm10, zmm26, zmm5, 0x88
    vshuff64x2 zmm5,  zmm26, zmm5, 0xDD
    vshuff64x2 zmm11, zmm27, zmm7, 0x88
    vshuff64x2 zmm7,  zmm27, zmm7, 0xDD

    add  rax, rax
    vmovupd    zmm24, [rsi + 8*rax + 0]
    vmovupd    zmm25, [rsi + 8*rax + 64]
    vmovupd    zmm26, [rsi + 8*rax + 128]
    vmovupd    zmm27, [rsi + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8

    NTT_DIF4_SHOUP zmm8, zmm1, zmm0, zmm20, zmm9, zmm3, zmm2, zmm21, zmm10, zmm5, zmm4, zmm22, zmm11, zmm7, zmm6, zmm23

    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vunpcklpd zmm0, zmm8,  zmm1
    vunpckhpd zmm1, zmm8,  zmm1
    vunpcklpd zmm2, zmm9,  zmm3
    vunpckhpd zmm3, zmm9,  zmm3
    vunpcklpd zmm4, zmm10, zmm5
    vunpckhpd zmm5, zmm10, zmm5
    vunpcklpd zmm6, zmm11, zmm7
    vunpckhpd zmm7, zmm11, zmm7
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
.endm

// Permutes 64 elements of `pmul_b` from natural memory order into `(even, odd)` register order
// using `zmm12/zmm13 = .Lconst_idx_bot_inv_lo/hi`, and multiplies `zmm0..zmm7` (in [-0.501p, 0.501p])
// directly into `(zmm0, zmm8, zmm2, zmm9, zmm4, zmm10, zmm6, zmm11)` in [-0.501p, 0.501p] with 0 masks!
.macro ZMM_PMUL8_FUSED_INV_ORDER PB_BASE, PB_OFF
    cmp          r11, rdi
    jne          1f
    vmovapd      zmm16, zmm0
    vmovapd      zmm8,  zmm1
    vmovapd      zmm18, zmm2
    vmovapd      zmm9,  zmm3
    vmovapd      zmm20, zmm4
    vmovapd      zmm10, zmm5
    vmovapd      zmm22, zmm6
    vmovapd      zmm11, zmm7
    jmp          2f
1:
    vmovupd      zmm16, [\PB_BASE + \PB_OFF + 0]
    vmovupd      zmm17, [\PB_BASE + \PB_OFF + 64]
    vmovupd      zmm18, [\PB_BASE + \PB_OFF + 128]
    vmovupd      zmm19, [\PB_BASE + \PB_OFF + 192]
    vmovupd      zmm20, [\PB_BASE + \PB_OFF + 256]
    vmovupd      zmm21, [\PB_BASE + \PB_OFF + 320]
    vmovupd      zmm22, [\PB_BASE + \PB_OFF + 384]
    vmovupd      zmm23, [\PB_BASE + \PB_OFF + 448]

    vmovapd      zmm8,  zmm16
    vpermt2pd    zmm16, zmm12, zmm17
    vpermt2pd    zmm8,  zmm13, zmm17
    vmovapd      zmm9,  zmm18
    vpermt2pd    zmm18, zmm12, zmm19
    vpermt2pd    zmm9,  zmm13, zmm19
    vmovapd      zmm10, zmm20
    vpermt2pd    zmm20, zmm12, zmm21
    vpermt2pd    zmm10, zmm13, zmm21
    vmovapd      zmm11, zmm22
    vpermt2pd    zmm22, zmm12, zmm23
    vpermt2pd    zmm11, zmm13, zmm23
2:
    vmulpd       zmm14, zmm0, zmm16
    vmulpd       zmm17, zmm1, zmm8
    vmulpd       zmm15, zmm2, zmm18
    vmulpd       zmm19, zmm3, zmm9
    vmulpd       zmm24, zmm4, zmm20
    vmulpd       zmm21, zmm5, zmm10
    vmulpd       zmm25, zmm6, zmm22
    vmulpd       zmm23, zmm7, zmm11

    vfmsub213pd  zmm0,  zmm16, zmm14
    vfmsub213pd  zmm8,  zmm1,  zmm17
    vfmsub213pd  zmm2,  zmm18, zmm15
    vfmsub213pd  zmm9,  zmm3,  zmm19
    vfmsub213pd  zmm4,  zmm20, zmm24
    vfmsub213pd  zmm10, zmm5,  zmm21
    vfmsub213pd  zmm6,  zmm22, zmm25
    vfmsub213pd  zmm11, zmm7,  zmm23

    vmulpd       zmm16, zmm14, zmm30
    vmulpd       zmm1,  zmm17, zmm30
    vmulpd       zmm18, zmm15, zmm30
    vmulpd       zmm3,  zmm19, zmm30
    vmulpd       zmm20, zmm24, zmm30
    vmulpd       zmm5,  zmm21, zmm30
    vmulpd       zmm22, zmm25, zmm30
    vmulpd       zmm7,  zmm23, zmm30

    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm1,  zmm1,  8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm3,  zmm3,  8
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm5,  zmm5,  8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm7,  zmm7,  8

    vfnmadd231pd zmm14, zmm16, zmm29
    vfnmadd231pd zmm17, zmm1,  zmm29
    vfnmadd231pd zmm15, zmm18, zmm29
    vfnmadd231pd zmm19, zmm3,  zmm29
    vfnmadd231pd zmm24, zmm20, zmm29
    vfnmadd231pd zmm21, zmm5,  zmm29
    vfnmadd231pd zmm25, zmm22, zmm29
    vfnmadd231pd zmm23, zmm7,  zmm29

    vaddpd       zmm0,  zmm14, zmm0
    vaddpd       zmm8,  zmm17, zmm8
    vaddpd       zmm2,  zmm15, zmm2
    vaddpd       zmm9,  zmm19, zmm9
    vaddpd       zmm4,  zmm24, zmm4
    vaddpd       zmm10, zmm21, zmm10
    vaddpd       zmm6,  zmm25, zmm6
    vaddpd       zmm11, zmm23, zmm11
.endm

// In-register DIT stages m = 1, 2, 4, 8 consuming `(zmm0, zmm8, zmm2, zmm9, zmm4, zmm10, zmm6, zmm11)`
// with `inv_tw` in `\TW_REG` and `rax` = `m = 1` twiddle index, producing `zmm0..zmm7`.
.macro NTT_INV_BOT4_FROM_REGS TW_REG
    vmovupd    zmm24, [\TW_REG + 8*rax + 0]
    vmovupd    zmm25, [\TW_REG + 8*rax + 64]
    vmovupd    zmm26, [\TW_REG + 8*rax + 128]
    vmovupd    zmm27, [\TW_REG + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    shr  rax, 1
    vbroadcastf64x4 zmm1, [\TW_REG + 8*rax + 0]
    vbroadcastf64x4 zmm3, [\TW_REG + 8*rax + 32]
    vbroadcastf64x4 zmm5, [\TW_REG + 8*rax + 64]
    vbroadcastf64x4 zmm7, [\TW_REG + 8*rax + 96]
    vshufpd zmm1, zmm1, zmm1, 0xF0
    vshufpd zmm3, zmm3, zmm3, 0xF0
    vshufpd zmm5, zmm5, zmm5, 0xF0
    vshufpd zmm7, zmm7, zmm7, 0xF0

    NTT_DIT4_SHOUP zmm0, zmm8, zmm24, zmm20, zmm2, zmm9, zmm25, zmm21, zmm4, zmm10, zmm26, zmm22, zmm6, zmm11, zmm27, zmm23

    NTT_PREP_WP4 zmm1, zmm3, zmm5, zmm7
    vunpcklpd zmm24, zmm0, zmm8
    vunpckhpd zmm8,  zmm0, zmm8
    vunpcklpd zmm25, zmm2, zmm9
    vunpckhpd zmm9,  zmm2, zmm9
    vunpcklpd zmm26, zmm4, zmm10
    vunpckhpd zmm10, zmm4, zmm10
    vunpcklpd zmm27, zmm6, zmm11
    vunpckhpd zmm11, zmm6, zmm11

    shr  rax, 1
    vbroadcastf64x2 zmm0, [\TW_REG + 8*rax + 0]
    vbroadcastf64x2 zmm2, [\TW_REG + 8*rax + 16]
    vbroadcastf64x2 zmm4, [\TW_REG + 8*rax + 32]
    vbroadcastf64x2 zmm6, [\TW_REG + 8*rax + 48]
    vshufpd zmm0, zmm0, zmm0, 0xCC
    vshufpd zmm2, zmm2, zmm2, 0xCC
    vshufpd zmm4, zmm4, zmm4, 0xCC
    vshufpd zmm6, zmm6, zmm6, 0xCC

    NTT_DIT4_SHOUP zmm24, zmm8, zmm1, zmm20, zmm25, zmm9, zmm3, zmm21, zmm26, zmm10, zmm5, zmm22, zmm27, zmm11, zmm7, zmm23
    ZMM_RED4_SIGNED zmm24, zmm25, zmm26, zmm27

    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm1,  zmm24, zmm8,  0x44
    vshuff64x2 zmm8,  zmm24, zmm8,  0xEE
    vshuff64x2 zmm3,  zmm25, zmm9,  0x44
    vshuff64x2 zmm9,  zmm25, zmm9,  0xEE
    vshuff64x2 zmm5,  zmm26, zmm10, 0x44
    vshuff64x2 zmm10, zmm26, zmm10, 0xEE
    vshuff64x2 zmm7,  zmm27, zmm11, 0x44
    vshuff64x2 zmm11, zmm27, zmm11, 0xEE

    shr  rax, 1
    vbroadcastsd zmm24, [\TW_REG + 8*rax + 0]
    vbroadcastsd zmm25, [\TW_REG + 8*rax + 8]
    vbroadcastsd zmm26, [\TW_REG + 8*rax + 16]
    vbroadcastsd zmm27, [\TW_REG + 8*rax + 24]

    NTT_DIT4_SHOUP zmm1, zmm8, zmm0, zmm20, zmm3, zmm9, zmm2, zmm21, zmm5, zmm10, zmm4, zmm22, zmm7, zmm11, zmm6, zmm23

    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vshuff64x2 zmm0, zmm1, zmm8,  0x88
    vshuff64x2 zmm1, zmm1, zmm8,  0xDD
    vshuff64x2 zmm2, zmm3, zmm9,  0x88
    vshuff64x2 zmm3, zmm3, zmm9,  0xDD
    vshuff64x2 zmm4, zmm5, zmm10, 0x88
    vshuff64x2 zmm5, zmm5, zmm10, 0xDD
    vshuff64x2 zmm6, zmm7, zmm11, 0x88
    vshuff64x2 zmm7, zmm7, zmm11, 0xDD
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6
.endm

.macro NTT_FWD_BOT4_HALF OUT_OFF
    NTT_FWD_BOT4_STAGES

    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm12, zmm1
    vpermt2pd zmm8,  zmm13, zmm1
    vmovapd   zmm9,  zmm2
    vpermt2pd zmm2,  zmm12, zmm3
    vpermt2pd zmm9,  zmm13, zmm3
    vmovapd   zmm10, zmm4
    vpermt2pd zmm4,  zmm12, zmm5
    vpermt2pd zmm10, zmm13, zmm5
    vmovapd   zmm11, zmm6
    vpermt2pd zmm6,  zmm12, zmm7
    vpermt2pd zmm11, zmm13, zmm7

    ZMM_CANON4 zmm0, zmm8, zmm2, zmm9
    ZMM_CANON4 zmm4, zmm10, zmm6, zmm11

    vmovupd [r10 + \OUT_OFF + 0],   zmm0
    vmovupd [r10 + \OUT_OFF + 64],  zmm8
    vmovupd [r10 + \OUT_OFF + 128], zmm2
    vmovupd [r10 + \OUT_OFF + 192], zmm9
    vmovupd [r10 + \OUT_OFF + 256], zmm4
    vmovupd [r10 + \OUT_OFF + 320], zmm10
    vmovupd [r10 + \OUT_OFF + 384], zmm6
    vmovupd [r10 + \OUT_OFF + 448], zmm11
.endm

    // 2. Remaining 0..3 stages with m >= 16 inside L1d: in-register Radix-128 (r15==3 -> 7 stages!)
    //    or Radix-64 (r15==2 -> 6 stages!) or Radix-2 + Radix-16 (r15==1).
.Lnttfwd_top_rem:
    cmp  r15, 3
    jne  .Lnttfwd_top_r4
    cmp  qword ptr [rsp + 1144], 0
    jne  .Lnttfwd_bot7_fused
    vpxorq zmm31, zmm31, zmm31
    mov  rdx, [rsp + 16]
    mov  r12, rdx
    shr  r12, 7                         // b64_local = sub_n / 128 >= 1
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b64_base = tw_root * b64_local
    xor  r8d, r8d                       // b64 = 0 .. r12 - 1
.p2align 6
.Lnttfwd_bot7_loop:
    mov  rax, r8
    shl  rax, 10                        // b64 * 1024 bytes
    lea  r10, [rdi + rax]
    lea  rcx, [r13 + r8]
    shl  rcx, 3                         // 8 * k64

    vmovupd zmm0,  [r10 + 0]
    vmovupd zmm1,  [r10 + 64]
    vmovupd zmm2,  [r10 + 128]
    vmovupd zmm3,  [r10 + 192]
    vmovupd zmm4,  [r10 + 256]
    vmovupd zmm5,  [r10 + 320]
    vmovupd zmm6,  [r10 + 384]
    vmovupd zmm7,  [r10 + 448]
    vmovupd zmm8,  [r10 + 512]
    vmovupd zmm9,  [r10 + 576]
    vmovupd zmm10, [r10 + 640]
    vmovupd zmm11, [r10 + 704]
    vmovupd zmm12, [r10 + 768]
    vmovupd zmm13, [r10 + 832]
    vmovupd zmm14, [r10 + 896]
    vmovupd zmm15, [r10 + 960]

    vbroadcastsd zmm24, [rsi + rcx]
    vmulpd       zmm27, zmm24, zmm30
    NTT_DIF4_SHOUP zmm0, zmm8,  zmm24, zmm27, zmm1, zmm9,  zmm24, zmm27, zmm2, zmm10, zmm24, zmm27, zmm3, zmm11, zmm24, zmm27
    NTT_DIF4_SHOUP zmm4, zmm12, zmm24, zmm27, zmm5, zmm13, zmm24, zmm27, zmm6, zmm14, zmm24, zmm27, zmm7, zmm15, zmm24, zmm27

    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIF4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + 4*rcx + 0]
    vbroadcastsd zmm25, [rsi + 4*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIF4_SHOUP zmm0, zmm2,  zmm24, zmm26, zmm1, zmm3,  zmm24, zmm26, zmm4, zmm6,  zmm25, zmm27, zmm5, zmm7,  zmm25, zmm27
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIF4_SHOUP zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    vmovapd   [rsp + 128], zmm8
    vmovapd   [rsp + 192], zmm9
    vmovapd   [rsp + 256], zmm10
    vmovapd   [rsp + 320], zmm11
    vmovapd   [rsp + 384], zmm12
    vmovapd   [rsp + 448], zmm13
    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_fwd_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_fwd_hi]

    mov  rax, rcx                       // 8 * k64 (m = 8 element index for Half 0)
    NTT_FWD_BOT4_HALF 0

    vmovapd zmm0, [rsp + 128]
    vmovapd zmm1, [rsp + 192]
    vmovapd zmm2, [rsp + 256]
    vmovapd zmm3, [rsp + 320]
    vmovapd zmm4, [rsp + 384]
    vmovapd zmm5, [rsp + 448]
    vmovapd zmm6, zmm14
    vmovapd zmm7, zmm15
    lea  rax, [rcx + 4]                 // 8 * k64 + 4 (m = 8 element index for Half 1)
    NTT_FWD_BOT4_HALF 512

    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_bot7_loop
    jmp  .Lnttfwd_next_sub

.p2align 6
.Lntt_bot4_fused_core:
    NTT_FWD_BOT4_STAGES
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    ZMM_PMUL8_FUSED_INV_ORDER r11, r15
    NTT_INV_BOT4_FROM_REGS r9
    ret

.Lnttfwd_bot7_fused:
    mov  rax, [rsp + 1008]
    mov  [rsp + 48], rax                // restore need_scale
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq zmm31, zmm31, zmm31
    mov  rdx, [rsp + 16]                // sub_n (128 or 2048)
    mov  r12, rdx
    shr  r12, 7                         // b64_local = sub_n / 128 >= 1
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b64_base = tw_root * b64_local
    mov  r9,  [rsp + 1136]              // inv_tw
    mov  r11, [rsp + 1144]              // pmul_b
    mov  rax, rdi
    sub  rax, [rsp + 0]
    add  r11, rax                       // pb_sub
    xor  r8d, r8d                       // b64 = 0 .. r12 - 1

.p2align 6
.Lnttfwd_bot7_fused_loop:
    mov  r14, r8
    shl  r14, 10                        // b64 * 1024 bytes
    lea  r10, [rdi + r14]
    lea  rcx, [r13 + r8]
    shl  rcx, 3                         // 8 * k64

    vmovupd zmm0,  [r10 + 0]
    vmovupd zmm1,  [r10 + 64]
    vmovupd zmm2,  [r10 + 128]
    vmovupd zmm3,  [r10 + 192]
    vmovupd zmm4,  [r10 + 256]
    vmovupd zmm5,  [r10 + 320]
    vmovupd zmm6,  [r10 + 384]
    vmovupd zmm7,  [r10 + 448]
    vmovupd zmm8,  [r10 + 512]
    vmovupd zmm9,  [r10 + 576]
    vmovupd zmm10, [r10 + 640]
    vmovupd zmm11, [r10 + 704]
    vmovupd zmm12, [r10 + 768]
    vmovupd zmm13, [r10 + 832]
    vmovupd zmm14, [r10 + 896]
    vmovupd zmm15, [r10 + 960]

    vbroadcastsd zmm24, [rsi + rcx]
    vmulpd       zmm27, zmm24, zmm30
    NTT_DIF4_SHOUP zmm0, zmm8,  zmm24, zmm27, zmm1, zmm9,  zmm24, zmm27, zmm2, zmm10, zmm24, zmm27, zmm3, zmm11, zmm24, zmm27
    NTT_DIF4_SHOUP zmm4, zmm12, zmm24, zmm27, zmm5, zmm13, zmm24, zmm27, zmm6, zmm14, zmm24, zmm27, zmm7, zmm15, zmm24, zmm27

    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIF4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + 4*rcx + 0]
    vbroadcastsd zmm25, [rsi + 4*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIF4_SHOUP zmm0, zmm2,  zmm24, zmm26, zmm1, zmm3,  zmm24, zmm26, zmm4, zmm6,  zmm25, zmm27, zmm5, zmm7,  zmm25, zmm27
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIF4_SHOUP zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    vmovapd   [rsp + 128], zmm8
    vmovapd   [rsp + 192], zmm9
    vmovapd   [rsp + 256], zmm10
    vmovapd   [rsp + 320], zmm11
    vmovapd   [rsp + 384], zmm12
    vmovapd   [rsp + 448], zmm13
    vmovapd   [rsp + 512], zmm14
    vmovapd   [rsp + 576], zmm15
    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_inv_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_inv_hi]

    // Half 0: fwd m=8..1 -> signed pmul_b -> inv m=1..8 in registers!
    mov  rax, rcx                       // 8 * k64 -> ends at 64 * k64 -> back to 8 * k64
    mov  r15, r14
    call .Lntt_bot4_fused_core

    // Swap Half 0 inv output (zmm0..7) with Half 1 fwd input ([rsp + 128..576])!
    vmovapd zmm8,  [rsp + 128]
    vmovapd zmm9,  [rsp + 192]
    vmovapd zmm10, [rsp + 256]
    vmovapd zmm11, [rsp + 320]
    vmovapd [rsp + 128], zmm0
    vmovapd [rsp + 192], zmm1
    vmovapd [rsp + 256], zmm2
    vmovapd [rsp + 320], zmm3
    vmovapd zmm0,  zmm8
    vmovapd zmm1,  zmm9
    vmovapd zmm2,  zmm10
    vmovapd zmm3,  zmm11
    vmovapd zmm8,  [rsp + 384]
    vmovapd zmm9,  [rsp + 448]
    vmovapd zmm10, [rsp + 512]
    vmovapd zmm11, [rsp + 576]
    vmovapd [rsp + 384], zmm4
    vmovapd [rsp + 448], zmm5
    vmovapd [rsp + 512], zmm6
    vmovapd [rsp + 576], zmm7
    vmovapd zmm4,  zmm8
    vmovapd zmm5,  zmm9
    vmovapd zmm6,  zmm10
    vmovapd zmm7,  zmm11

    // Half 1: fwd m=8..1 -> signed pmul_b -> inv m=1..8 in registers!
    lea  rax, [rcx + 4]                 // 8 * k64 + 4
    lea  r15, [r14 + 512]
    call .Lntt_bot4_fused_core

    vmovapd zmm8,  zmm0
    vmovapd zmm9,  zmm1
    vmovapd zmm10, zmm2
    vmovapd zmm11, zmm3
    vmovapd zmm12, zmm4
    vmovapd zmm13, zmm5
    vmovapd zmm14, zmm6
    vmovapd zmm15, zmm7
    vmovapd zmm0,  [rsp + 128]
    vmovapd zmm1,  [rsp + 192]
    vmovapd zmm2,  [rsp + 256]
    vmovapd zmm3,  [rsp + 320]
    vmovapd zmm4,  [rsp + 384]
    vmovapd zmm5,  [rsp + 448]
    vmovapd zmm6,  [rsp + 512]
    vmovapd zmm7,  [rsp + 576]

    vbroadcastsd zmm24, [r9 + 4*rcx + 0]
    vbroadcastsd zmm25, [r9 + 4*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm24, zmm26, zmm1, zmm3,  zmm24, zmm26, zmm4, zmm6,  zmm25, zmm27, zmm5, zmm7,  zmm25, zmm27
    vbroadcastsd zmm24, [r9 + 4*rcx + 16]
    vbroadcastsd zmm25, [r9 + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIT4_SHOUP zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [r9 + 2*rcx + 0]
    vbroadcastsd zmm25, [r9 + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [r9 + rcx]
    vmulpd       zmm26, zmm24, zmm30
    NTT_DIT4_SHOUP zmm0, zmm8,  zmm24, zmm26, zmm1, zmm9,  zmm24, zmm26, zmm2, zmm10, zmm24, zmm26, zmm3, zmm11, zmm24, zmm26
    NTT_DIT4_SHOUP zmm4, zmm12, zmm24, zmm26, zmm5, zmm13, zmm24, zmm26, zmm6, zmm14, zmm24, zmm26, zmm7, zmm15, zmm24, zmm26

    cmp  rdx, 128
    jne  .Lnttfwd_bot7_fused_noscl
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttfwd_bot7_fused_noscl
    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_bot7_n128_canon
    ZMM_RED4_SIGNED  zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED  zmm4,  zmm5,  zmm6,  zmm7
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    vmovupd [r10 + 512], zmm8
    vmovupd [r10 + 576], zmm9
    vmovupd [r10 + 640], zmm10
    vmovupd [r10 + 704], zmm11
    vmovupd [r10 + 768], zmm12
    vmovupd [r10 + 832], zmm13
    vmovupd [r10 + 896], zmm14
    vmovupd [r10 + 960], zmm15
    jmp  .Lnttinv_done

.Lnttfwd_bot7_fused_noscl:
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    vmovupd [r10 + 512], zmm8
    vmovupd [r10 + 576], zmm9
    vmovupd [r10 + 640], zmm10
    vmovupd [r10 + 704], zmm11
    vmovupd [r10 + 768], zmm12
    vmovupd [r10 + 832], zmm13
    vmovupd [r10 + 896], zmm14
    vmovupd [r10 + 960], zmm15

    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_bot7_fused_loop

    mov  rsi, r9
    tzcnt r15, rdx
    sub  r15, 7
    jz   .Lnttinv_next_sub
    mov  r13, 128
    mov  r12, rdx
    shr  r12, 8
    jmp  .Lnttinv_r16_check

.Lnttfwd_top_r4:
    cmp  r15, 2
    je   .Lnttfwd_bottom_r64
    jmp  .Lnttfwd_top_r2
    mov  r14, r13
    shr  r14, 1                         // s = m / 2 >= 16 (multiple of 16)
    mov  rbx, r14
    shl  rbx, 3                         // s_bytes
    xor  r8d, r8d
.Lnttfwd_r4_block:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r14
    mov  rax, [rsp + 40]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm31, zmm26, zmm30
    cmp  r10, 32
    jb   .Lnttfwd_r4_vec
.p2align 4
.Lnttfwd_r4_vec32:
    NTT_LOAD16_R4
    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIF4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIF4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttfwd_r4_vec32
    jmp  .Lnttfwd_r4_next

.p2align 4
.Lnttfwd_r4_vec:
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + rbx + 0]
    vmovupd zmm3, [r9 + rbx + 64]
    vmovupd zmm4, [r11 + 0]
    vmovupd zmm5, [r11 + 64]
    vmovupd zmm6, [r11 + rbx + 0]
    vmovupd zmm7, [r11 + rbx + 64]
    NTT_DIF4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm2, zmm25, zmm28, zmm1, zmm3, zmm25, zmm28, zmm4, zmm6, zmm26, zmm31, zmm5, zmm7, zmm26, zmm31
    vmovupd [r9 + 0],        zmm0
    vmovupd [r9 + 64],       zmm1
    vmovupd [r9 + rbx + 0],  zmm2
    vmovupd [r9 + rbx + 64], zmm3
    vmovupd [r11 + 0],       zmm4
    vmovupd [r11 + 64],      zmm5
    vmovupd [r11 + rbx + 0], zmm6
    vmovupd [r11 + rbx + 64], zmm7
    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttfwd_r4_vec
.Lnttfwd_r4_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_r4_block
    shl  r12, 2
    shr  r13, 2
    sub  r15, 2

.Lnttfwd_top_r2:
    test r15, r15
    jz   .Lnttfwd_bottom_r16
    mov  rbx, r13
    shl  rbx, 3                         // m_bytes (m == 16 -> 128 B)
    xor  r8d, r8d
    cmp  r12, 2
    jb   .Lnttfwd_r2_block1
.p2align 4
.Lnttfwd_r2_block2:
    mov  rax, [rsp + 40]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    lea  r9, [rdi + rax]
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + 128]
    vmovupd zmm3, [r9 + 192]
    vmovupd zmm4, [r9 + 256]
    vmovupd zmm5, [r9 + 320]
    vmovupd zmm6, [r9 + 384]
    vmovupd zmm7, [r9 + 448]
    NTT_DIF4_SHOUP zmm0, zmm2, zmm24, zmm26, zmm1, zmm3, zmm24, zmm26, zmm4, zmm6, zmm25, zmm27, zmm5, zmm7, zmm25, zmm27
    vmovupd [r9 + 0],   zmm0
    vmovupd [r9 + 64],  zmm1
    vmovupd [r9 + 128], zmm2
    vmovupd [r9 + 192], zmm3
    vmovupd [r9 + 256], zmm4
    vmovupd [r9 + 320], zmm5
    vmovupd [r9 + 384], zmm6
    vmovupd [r9 + 448], zmm7
    add  r8, 2
    cmp  r8, r12
    jb   .Lnttfwd_r2_block2
    jmp  .Lnttfwd_bottom_r16

.Lnttfwd_r2_block1:
    mov  rax, [rsp + 40]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm26, zmm24, zmm30
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    lea  r9, [rdi + rax]
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + rbx + 0]
    vmovupd zmm3, [r9 + rbx + 64]
    NTT_DIF2_SHOUP zmm0, zmm2, zmm24, zmm26, zmm1, zmm3, zmm24, zmm26
    vmovupd [r9 + 0],  zmm0
    vmovupd [r9 + 64], zmm1
    vmovupd [r9 + rbx + 0],  zmm2
    vmovupd [r9 + rbx + 64], zmm3
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_r2_block1
    jmp  .Lnttfwd_bottom_r16

    // 3a. In-register Radix-64 bottom pass covering stages m = 32, 16, 8, 4, 2, 1 inside L1d!
.Lnttfwd_bottom_r64:
    cmp  qword ptr [rsp + 1144], 0
    jne  .Lnttfwd_bot6_fused
    vpxorq zmm31, zmm31, zmm31
    mov  rdx, [rsp + 16]
    mov  r12, rdx
    shr  r12, 6                         // b32_local = sub_n / 64 >= 1
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b32_base = tw_root * b32_local
    xor  r8d, r8d                       // b32 = 0 .. r12 - 1
    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_fwd_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_fwd_hi]

.p2align 6
.Lnttfwd_bot6_loop:
    mov  rax, r8
    shl  rax, 9                         // b32 * 512 bytes
    lea  r10, [rdi + rax]

    // Stage m = 32 & m = 16 twiddles + WP in zmm8..10:
    lea  rax, [r13 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm8,  zmm24, zmm30
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm9,  zmm25, zmm30
    vmulpd       zmm10, zmm26, zmm30

    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]
    vmovupd zmm2, [r10 + 128]
    vmovupd zmm3, [r10 + 192]
    vmovupd zmm4, [r10 + 256]
    vmovupd zmm5, [r10 + 320]
    vmovupd zmm6, [r10 + 384]
    vmovupd zmm7, [r10 + 448]

    NTT_DIF4_SHOUP zmm0, zmm4, zmm24, zmm8, zmm1, zmm5, zmm24, zmm8, zmm2, zmm6, zmm24, zmm8, zmm3, zmm7, zmm24, zmm8
    NTT_DIF4_SHOUP zmm0, zmm2, zmm25, zmm9, zmm1, zmm3, zmm25, zmm9, zmm4, zmm6, zmm26, zmm10, zmm5, zmm7, zmm26, zmm10
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7

    // Stage m = 8:
    add  rax, rax
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    add  rax, rax
    vbroadcastf64x2 zmm8,  [rsi + 8*rax + 0]
    vbroadcastf64x2 zmm9,  [rsi + 8*rax + 16]
    vbroadcastf64x2 zmm10, [rsi + 8*rax + 32]
    vbroadcastf64x2 zmm11, [rsi + 8*rax + 48]
    vshufpd zmm8,  zmm8,  zmm8,  0xF0
    vshufpd zmm9,  zmm9,  zmm9,  0xF0
    vshufpd zmm10, zmm10, zmm10, 0xF0
    vshufpd zmm11, zmm11, zmm11, 0xF0

    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23

    // Stage m = 4:
    NTT_PREP_WP4 zmm8, zmm9, zmm10, zmm11
    vshuff64x2 zmm24, zmm0, zmm1, 0x44
    vshuff64x2 zmm1,  zmm0, zmm1, 0xEE
    vshuff64x2 zmm25, zmm2, zmm3, 0x44
    vshuff64x2 zmm3,  zmm2, zmm3, 0xEE
    vshuff64x2 zmm26, zmm4, zmm5, 0x44
    vshuff64x2 zmm5,  zmm4, zmm5, 0xEE
    vshuff64x2 zmm27, zmm6, zmm7, 0x44
    vshuff64x2 zmm7,  zmm6, zmm7, 0xEE

    add  rax, rax
    vbroadcastf64x4 zmm0, [rsi + 8*rax + 0]
    vbroadcastf64x4 zmm2, [rsi + 8*rax + 32]
    vbroadcastf64x4 zmm4, [rsi + 8*rax + 64]
    vbroadcastf64x4 zmm6, [rsi + 8*rax + 96]
    vshufpd zmm0, zmm0, zmm0, 0xF0
    vshufpd zmm2, zmm2, zmm2, 0xF0
    vshufpd zmm4, zmm4, zmm4, 0xF0
    vshufpd zmm6, zmm6, zmm6, 0xF0

    NTT_DIF4_SHOUP zmm24, zmm1, zmm8, zmm20, zmm25, zmm3, zmm9, zmm21, zmm26, zmm5, zmm10, zmm22, zmm27, zmm7, zmm11, zmm23

    // Stage m = 2:
    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm8,  zmm24, zmm1, 0x88
    vshuff64x2 zmm1,  zmm24, zmm1, 0xDD
    vshuff64x2 zmm9,  zmm25, zmm3, 0x88
    vshuff64x2 zmm3,  zmm25, zmm3, 0xDD
    vshuff64x2 zmm10, zmm26, zmm5, 0x88
    vshuff64x2 zmm5,  zmm26, zmm5, 0xDD
    vshuff64x2 zmm11, zmm27, zmm7, 0x88
    vshuff64x2 zmm7,  zmm27, zmm7, 0xDD

    add  rax, rax
    vmovupd    zmm24, [rsi + 8*rax + 0]
    vmovupd    zmm25, [rsi + 8*rax + 64]
    vmovupd    zmm26, [rsi + 8*rax + 128]
    vmovupd    zmm27, [rsi + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8

    NTT_DIF4_SHOUP zmm8, zmm1, zmm0, zmm20, zmm9, zmm3, zmm2, zmm21, zmm10, zmm5, zmm4, zmm22, zmm11, zmm7, zmm6, zmm23

    // Stage m = 1:
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vunpcklpd zmm0, zmm8,  zmm1
    vunpckhpd zmm1, zmm8,  zmm1
    vunpcklpd zmm2, zmm9,  zmm3
    vunpckhpd zmm3, zmm9,  zmm3
    vunpcklpd zmm4, zmm10, zmm5
    vunpckhpd zmm5, zmm10, zmm5
    vunpcklpd zmm6, zmm11, zmm7
    vunpckhpd zmm7, zmm11, zmm7
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23

    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm12, zmm1
    vpermt2pd zmm8,  zmm13, zmm1
    vmovapd   zmm9,  zmm2
    vpermt2pd zmm2,  zmm12, zmm3
    vpermt2pd zmm9,  zmm13, zmm3
    vmovapd   zmm10, zmm4
    vpermt2pd zmm4,  zmm12, zmm5
    vpermt2pd zmm10, zmm13, zmm5
    vmovapd   zmm11, zmm6
    vpermt2pd zmm6,  zmm12, zmm7
    vpermt2pd zmm11, zmm13, zmm7

    ZMM_CANON4 zmm0, zmm8, zmm2, zmm9
    ZMM_CANON4 zmm4, zmm10, zmm6, zmm11

    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm8
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm9
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm10
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm11

    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_bot6_loop
    jmp  .Lnttfwd_next_sub

.Lnttfwd_bot6_fused:
    mov  rax, [rsp + 1008]
    mov  [rsp + 48], rax                // restore need_scale
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq zmm31, zmm31, zmm31
    mov  rdx, [rsp + 16]                // sub_n (64, 512, or 1024)
    mov  r12, rdx
    shr  r12, 6                         // b32_local = sub_n / 64 >= 1
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b32_base = tw_root * b32_local
    mov  r9,  [rsp + 1136]              // inv_tw
    mov  r11, [rsp + 1144]              // pmul_b
    mov  rax, rdi
    sub  rax, [rsp + 0]
    add  r11, rax                       // pb_sub
    xor  r8d, r8d                       // b32 = 0 .. r12 - 1
    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_inv_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_inv_hi]

.p2align 6
.Lnttfwd_bot6_fused_loop:
    mov  rcx, r8
    shl  rcx, 9                         // b32 * 512 bytes
    lea  r10, [rdi + rcx]

    lea  rax, [r13 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm8,  zmm24, zmm30
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm9,  zmm25, zmm30
    vmulpd       zmm10, zmm26, zmm30

    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]
    vmovupd zmm2, [r10 + 128]
    vmovupd zmm3, [r10 + 192]
    vmovupd zmm4, [r10 + 256]
    vmovupd zmm5, [r10 + 320]
    vmovupd zmm6, [r10 + 384]
    vmovupd zmm7, [r10 + 448]

    NTT_DIF4_SHOUP zmm0, zmm4, zmm24, zmm8, zmm1, zmm5, zmm24, zmm8, zmm2, zmm6, zmm24, zmm8, zmm3, zmm7, zmm24, zmm8
    NTT_DIF4_SHOUP zmm0, zmm2, zmm25, zmm9, zmm1, zmm3, zmm25, zmm9, zmm4, zmm6, zmm26, zmm10, zmm5, zmm7, zmm26, zmm10
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7

    add  rax, rax                       // 4 * (r13 + r8)
    mov  r15, rcx
    call .Lntt_bot4_fused_core

    shr  rax, 1
    vbroadcastsd zmm24, [r9 + 8*rax + 0]
    vbroadcastsd zmm25, [r9 + 8*rax + 8]
    vmulpd       zmm8,  zmm24, zmm30
    vmulpd       zmm9,  zmm25, zmm30
    shr  rax, 1
    vbroadcastsd zmm26, [r9 + 8*rax]
    vmulpd       zmm10, zmm26, zmm30
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm8,  zmm1, zmm3, zmm24, zmm8,  zmm4, zmm6, zmm25, zmm9,  zmm5, zmm7, zmm25, zmm9
    NTT_DIT4_SHOUP zmm0, zmm4, zmm26, zmm10, zmm1, zmm5, zmm26, zmm10, zmm2, zmm6, zmm26, zmm10, zmm3, zmm7, zmm26, zmm10

    cmp  rdx, 64
    jne  .Lnttfwd_bot6_fused_noscl
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttfwd_bot6_fused_noscl
    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_bot6_n64_canon
    ZMM_RED4_SIGNED  zmm0, zmm1, zmm2, zmm3
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 1120]{1to8}
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    jmp  .Lnttinv_done

.Lnttfwd_bot6_fused_noscl:
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7

    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_bot6_fused_loop

    mov  rsi, r9
    tzcnt r15, rdx
    sub  r15, 6
    jz   .Lnttinv_next_sub
    mov  r13, 64
    mov  r12, rdx
    shr  r12, 7
    jmp  .Lnttinv_r16_check

    // 3b. In-register Radix-16 bottom pass covering stages m = 8, 4, 2, 1 inside L1d!
.Lnttfwd_bottom_r16:
    vpxorq zmm31, zmm31, zmm31
    mov  rdx, [rsp + 16]
    mov  r12, rdx
    shr  r12, 4                         // b8_local = sub_n / 16
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b8_base = tw_root * b8_local
    xor  r8d, r8d                       // b8 = 0
    mov  r9,  r12
    and  r9,  -4                        // 4-block limit
    cmp  r9,  4
    jb   .Lnttfwd_bot1_check

    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_fwd_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_fwd_hi]

.p2align 4
.Lnttfwd_bot4_loop:
    mov  rax, r8
    shl  rax, 7                         // b8 * 128 bytes
    lea  r10, [rdi + rax]

    // Stage m = 8 twiddles + WP prepared ahead of data loads; preload Stage m = 4 twiddles into zmm8..11!
    lea  rax, [r13 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]
    vmovupd zmm2, [r10 + 128]
    vmovupd zmm3, [r10 + 192]
    vmovupd zmm4, [r10 + 256]
    vmovupd zmm5, [r10 + 320]
    vmovupd zmm6, [r10 + 384]
    vmovupd zmm7, [r10 + 448]

    add  rax, rax
    vbroadcastf64x2 zmm8,  [rsi + 8*rax + 0]
    vbroadcastf64x2 zmm9,  [rsi + 8*rax + 16]
    vbroadcastf64x2 zmm10, [rsi + 8*rax + 32]
    vbroadcastf64x2 zmm11, [rsi + 8*rax + 48]
    vshufpd zmm8,  zmm8,  zmm8,  0xF0
    vshufpd zmm9,  zmm9,  zmm9,  0xF0
    vshufpd zmm10, zmm10, zmm10, 0xF0
    vshufpd zmm11, zmm11, zmm11, 0xF0

    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23

    // Stage m = 4: prepare WP from preloaded zmm8..11 while shuffling data & preloading m = 2 into zmm0,2,4,6!
    NTT_PREP_WP4 zmm8, zmm9, zmm10, zmm11
    vshuff64x2 zmm24, zmm0, zmm1, 0x44
    vshuff64x2 zmm1,  zmm0, zmm1, 0xEE
    vshuff64x2 zmm25, zmm2, zmm3, 0x44
    vshuff64x2 zmm3,  zmm2, zmm3, 0xEE
    vshuff64x2 zmm26, zmm4, zmm5, 0x44
    vshuff64x2 zmm5,  zmm4, zmm5, 0xEE
    vshuff64x2 zmm27, zmm6, zmm7, 0x44
    vshuff64x2 zmm7,  zmm6, zmm7, 0xEE

    add  rax, rax
    vbroadcastf64x4 zmm0, [rsi + 8*rax + 0]
    vbroadcastf64x4 zmm2, [rsi + 8*rax + 32]
    vbroadcastf64x4 zmm4, [rsi + 8*rax + 64]
    vbroadcastf64x4 zmm6, [rsi + 8*rax + 96]
    vshufpd zmm0, zmm0, zmm0, 0xF0
    vshufpd zmm2, zmm2, zmm2, 0xF0
    vshufpd zmm4, zmm4, zmm4, 0xF0
    vshufpd zmm6, zmm6, zmm6, 0xF0

    NTT_DIF4_SHOUP zmm24, zmm1, zmm8, zmm20, zmm25, zmm3, zmm9, zmm21, zmm26, zmm5, zmm10, zmm22, zmm27, zmm7, zmm11, zmm23

    // Stage m = 2: prepare WP from preloaded zmm0,2,4,6 while shuffling data & preloading m = 1 into zmm24..27!
    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm8,  zmm24, zmm1, 0x88
    vshuff64x2 zmm1,  zmm24, zmm1, 0xDD
    vshuff64x2 zmm9,  zmm25, zmm3, 0x88
    vshuff64x2 zmm3,  zmm25, zmm3, 0xDD
    vshuff64x2 zmm10, zmm26, zmm5, 0x88
    vshuff64x2 zmm5,  zmm26, zmm5, 0xDD
    vshuff64x2 zmm11, zmm27, zmm7, 0x88
    vshuff64x2 zmm7,  zmm27, zmm7, 0xDD

    add  rax, rax
    vmovupd    zmm24, [rsi + 8*rax + 0]
    vmovupd    zmm25, [rsi + 8*rax + 64]
    vmovupd    zmm26, [rsi + 8*rax + 128]
    vmovupd    zmm27, [rsi + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8

    NTT_DIF4_SHOUP zmm8, zmm1, zmm0, zmm20, zmm9, zmm3, zmm2, zmm21, zmm10, zmm5, zmm4, zmm22, zmm11, zmm7, zmm6, zmm23

    // Stage m = 1: prepare WP from preloaded zmm24..27 while unpacking data!
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vunpcklpd zmm0, zmm8,  zmm1
    vunpckhpd zmm1, zmm8,  zmm1
    vunpcklpd zmm2, zmm9,  zmm3
    vunpckhpd zmm3, zmm9,  zmm3
    vunpcklpd zmm4, zmm10, zmm5
    vunpckhpd zmm5, zmm10, zmm5
    vunpcklpd zmm6, zmm11, zmm7
    vunpckhpd zmm7, zmm11, zmm7
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23

    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm12, zmm1
    vpermt2pd zmm8,  zmm13, zmm1
    vmovapd   zmm9,  zmm2
    vpermt2pd zmm2,  zmm12, zmm3
    vpermt2pd zmm9,  zmm13, zmm3
    vmovapd   zmm10, zmm4
    vpermt2pd zmm4,  zmm12, zmm5
    vpermt2pd zmm10, zmm13, zmm5
    vmovapd   zmm11, zmm6
    vpermt2pd zmm6,  zmm12, zmm7
    vpermt2pd zmm11, zmm13, zmm7

    ZMM_RED4_SIGNED zmm0, zmm8, zmm2, zmm9
    ZMM_RED4_SIGNED zmm4, zmm10, zmm6, zmm11
    cmp  qword ptr [rsp + 1144], 0
    jne  .Lnttfwd_bot4_store
    vcmppd k1, zmm0,  zmm31, 1
    vcmppd k2, zmm8,  zmm31, 1
    vcmppd k3, zmm2,  zmm31, 1
    vcmppd k4, zmm9,  zmm31, 1
    vaddpd zmm0  {k1}, zmm0,  zmm29
    vaddpd zmm8  {k2}, zmm8,  zmm29
    vaddpd zmm2  {k3}, zmm2,  zmm29
    vaddpd zmm9  {k4}, zmm9,  zmm29
    vcmppd k1, zmm4,  zmm31, 1
    vcmppd k2, zmm10, zmm31, 1
    vcmppd k3, zmm6,  zmm31, 1
    vcmppd k4, zmm11, zmm31, 1
    vaddpd zmm4  {k1}, zmm4,  zmm29
    vaddpd zmm10 {k2}, zmm10, zmm29
    vaddpd zmm6  {k3}, zmm6,  zmm29
    vaddpd zmm11 {k4}, zmm11, zmm29
.Lnttfwd_bot4_store:

    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm8
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm9
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm10
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm11

    add  r8, 4
    cmp  r8, r9
    jb   .Lnttfwd_bot4_loop

.Lnttfwd_bot1_check:
    cmp  r8, r12
    jae  .Lnttfwd_next_sub
    vmovdqa64 zmm12, [rip + .Lconst_idx_00001111]
    vmovdqa64 zmm13, [rip + .Lconst_idx_00112233]
    vmovdqa64 zmm14, [rip + .Lconst_idx_even]
    vmovdqa64 zmm15, [rip + .Lconst_idx_odd]
    vmovdqa64 zmm26, [rip + .Lconst_idx_interleave_lo]
    vmovdqa64 zmm27, [rip + .Lconst_idx_interleave_hi]
.Lnttfwd_bot1_loop:
    mov  rax, r8
    shl  rax, 7
    lea  r10, [rdi + rax]
    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]

    lea  rax, [r13 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    NTT_DIF1_LAZY zmm0, zmm1, zmm24

    add  rax, rax
    vmovupd xmm24, [rsi + 8*rax]
    vpermq  zmm24, zmm12, zmm24
    vshuff64x2 zmm8, zmm0, zmm1, 0x44
    vshuff64x2 zmm1, zmm0, zmm1, 0xEE
    NTT_DIF1_LAZY zmm8, zmm1, zmm24
    vshuff64x2 zmm0, zmm8, zmm1, 0x44
    vshuff64x2 zmm1, zmm8, zmm1, 0xEE

    add  rax, rax
    vmovupd ymm24, [rsi + 8*rax]
    vpermq  zmm24, zmm13, zmm24
    vshuff64x2 zmm8, zmm0, zmm1, 0x88
    vshuff64x2 zmm1, zmm0, zmm1, 0xDD
    NTT_DIF1_LAZY zmm8, zmm1, zmm24
    vshuff64x2 zmm0, zmm8, zmm1, 0x44
    vshuff64x2 zmm1, zmm8, zmm1, 0xEE
    vshuff64x2 zmm0, zmm0, zmm0, 0xD8
    vshuff64x2 zmm1, zmm1, zmm1, 0xD8

    add  rax, rax
    vmovupd   zmm24, [rsi + 8*rax]
    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm14, zmm1
    vpermt2pd zmm8,  zmm15, zmm1
    NTT_DIF1_LAZY zmm0, zmm8, zmm24
    vmovapd   zmm1,  zmm0
    vpermt2pd zmm0,  zmm26, zmm8
    vpermt2pd zmm1,  zmm27, zmm8
    ZMM_CANON2 zmm0, zmm1

    vmovupd [r10 + 0],  zmm0
    vmovupd [r10 + 64], zmm1
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwd_bot1_loop

.Lnttfwd_next_sub:
    cmp  qword ptr [rsp + 1128], 0
    jne  .Lntt_fused_l1_to_inv
    mov  rax, [rsp + 32]
    inc  rax
    cmp  rax, [rsp + 1056]
    jb   .Lnttfwd_cont_sub
    cmp  qword ptr [rsp + 1048], 0
    je   .Lnttfwd_done
    mov  rax, [rsp + 1040]
    inc  rax
    cmp  rax, [rsp + 1048]
    jae  .Lnttfwd_done
    mov  [rsp + 1040], rax
    jmp  .Lnttfwd_l2_blk_start
.Lnttfwd_cont_sub:
    mov  [rsp + 32], rax
    jmp  .Lnttfwd_sub_loop

    // Small power-of-two fallback for n in {2, 4, 8}
.Lnttfwd_small:
    mov  r8,  1                         // b_blocks
    mov  r9,  rdx
    shr  r9,  1                         // m
.Lnttfwd_sm_stage:
    xor  r10d, r10d                     // j = 0
.Lnttfwd_sm_block:
    lea  rax, [r8 + r10]
    vmovsd xmm6, [rsi + 8*rax]          // w
    mov  r11, r10
    imul r11, r9
    add  r11, r11                       // base = j * 2 * m
    xor  r12d, r12d                     // i = 0
.Lnttfwd_sm_bfy:
    lea  rax, [r11 + r12]
    lea  rbx, [rax + r9]
    vmovsd xmm0, [rdi + 8*rax]          // u
    vmovsd xmm1, [rdi + 8*rbx]          // x
    vmulsd xmm2, xmm1, xmm6
    vmulsd xmm3, xmm2, xmm30
    vfmsub213sd xmm1, xmm6, xmm2
    vrndscalesd xmm3, xmm3, xmm3, 8
    vfnmadd231sd xmm2, xmm3, xmm29
    vaddsd xmm1, xmm2, xmm1
    vcmpsd k1, xmm1, xmm31, 1
    vaddsd xmm1 {k1}, xmm1, xmm29       // v
    vsubsd xmm2, xmm0, xmm1
    vaddsd xmm0, xmm0, xmm1
    vcmpsd k1, xmm2, xmm31, 1
    vcmpsd k2, xmm0, xmm29, 13
    vaddsd xmm2 {k1}, xmm2, xmm29
    vsubsd xmm0 {k2}, xmm0, xmm29
    vmovsd [rdi + 8*rax], xmm0
    vmovsd [rdi + 8*rbx], xmm2
    inc  r12
    cmp  r12, r9
    jb   .Lnttfwd_sm_bfy
    inc  r10
    cmp  r10, r8
    jb   .Lnttfwd_sm_block
    shl  r8, 1
    shr  r9, 1
    jnz  .Lnttfwd_sm_stage

.Lnttfwd_done:
    VEC_LEAVE

.macro L1D_PMUL_SUB
    mov  r9,  rdi
    mov  r10, rdx
    cmp  r10, 64
    jb   2f
.p2align 4
1:
    vmovupd zmm0,  [r9 + 0]
    vmovupd zmm1,  [r9 + 64]
    vmovupd zmm2,  [r9 + 128]
    vmovupd zmm3,  [r9 + 192]
    vmovupd zmm4,  [r9 + 256]
    vmovupd zmm5,  [r9 + 320]
    vmovupd zmm6,  [r9 + 384]
    vmovupd zmm7,  [r9 + 448]
    vmovupd zmm8,  [r11 + 0]
    vmovupd zmm9,  [r11 + 64]
    vmovupd zmm10, [r11 + 128]
    vmovupd zmm11, [r11 + 192]
    vmovupd zmm12, [r11 + 256]
    vmovupd zmm13, [r11 + 320]
    vmovupd zmm14, [r11 + 384]
    vmovupd zmm15, [r11 + 448]

    vmulpd       zmm16, zmm0, zmm8
    vmulpd       zmm17, zmm1, zmm9
    vmulpd       zmm18, zmm2, zmm10
    vmulpd       zmm19, zmm3, zmm11
    vmulpd       zmm20, zmm4, zmm12
    vmulpd       zmm21, zmm5, zmm13
    vmulpd       zmm22, zmm6, zmm14
    vmulpd       zmm23, zmm7, zmm15

    vfmsub213pd  zmm0,  zmm8,  zmm16
    vfmsub213pd  zmm1,  zmm9,  zmm17
    vfmsub213pd  zmm2,  zmm10, zmm18
    vfmsub213pd  zmm3,  zmm11, zmm19
    vfmsub213pd  zmm4,  zmm12, zmm20
    vfmsub213pd  zmm5,  zmm13, zmm21
    vfmsub213pd  zmm6,  zmm14, zmm22
    vfmsub213pd  zmm7,  zmm15, zmm23

    vmulpd       zmm8,  zmm16, zmm30
    vmulpd       zmm9,  zmm17, zmm30
    vmulpd       zmm10, zmm18, zmm30
    vmulpd       zmm11, zmm19, zmm30
    vmulpd       zmm12, zmm20, zmm30
    vmulpd       zmm13, zmm21, zmm30
    vmulpd       zmm14, zmm22, zmm30
    vmulpd       zmm15, zmm23, zmm30

    vrndscalepd  zmm8,  zmm8,  8
    vrndscalepd  zmm9,  zmm9,  8
    vrndscalepd  zmm10, zmm10, 8
    vrndscalepd  zmm11, zmm11, 8
    vrndscalepd  zmm12, zmm12, 8
    vrndscalepd  zmm13, zmm13, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8

    vfnmadd231pd zmm16, zmm8,  zmm29
    vfnmadd231pd zmm17, zmm9,  zmm29
    vfnmadd231pd zmm18, zmm10, zmm29
    vfnmadd231pd zmm19, zmm11, zmm29
    vfnmadd231pd zmm20, zmm12, zmm29
    vfnmadd231pd zmm21, zmm13, zmm29
    vfnmadd231pd zmm22, zmm14, zmm29
    vfnmadd231pd zmm23, zmm15, zmm29

    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm6,  zmm22, zmm6
    vaddpd       zmm7,  zmm23, zmm7

    ZMM_CANON8_NEG

    vmovupd [r9 + 0],   zmm0
    vmovupd [r9 + 64],  zmm1
    vmovupd [r9 + 128], zmm2
    vmovupd [r9 + 192], zmm3
    vmovupd [r9 + 256], zmm4
    vmovupd [r9 + 320], zmm5
    vmovupd [r9 + 384], zmm6
    vmovupd [r9 + 448], zmm7

    add  r9,  512
    add  r11, 512
    sub  r10, 64
    jnz  1b
    jmp  4f
2:
3:
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r11 + 0]
    vmovupd zmm3, [r11 + 64]
    ZMM_MUL_MOD zmm0, zmm2, zmm16, zmm20, k1
    ZMM_MUL_MOD zmm1, zmm3, zmm17, zmm21, k2
    vmovupd [r9 + 0],  zmm0
    vmovupd [r9 + 64], zmm1
    add  r9,  128
    add  r11, 128
    sub  r10, 16
    jnz  3b
4:
.endm

// [14] ntt_inv(buf: rdi, inv_twiddles: rsi, n: rdx, prime: rcx)
// In-register Radix-16 bottom DIT pass (m = 1, 2, 4, 8), followed by
// in-register Radix-16 / Radix-4 / Radix-2 top DIT passes and scale multiply.
// Also supports depth-first L2 + L1d fused (fwd + pmul + inv) and (pmul + inv)
// via prime.fwd_tw ([rcx + 40]) and prime.pmul_b ([rcx + 48]).
LOCAL_FN supi_k_ntt_inv
    VEC_ENTER 1152
    test rdx, rdx
    jz   .Lnttinv_done

    vbroadcastsd zmm29, [rcx + 0]       // p
    vbroadcastsd zmm30, [rcx + 8]       // inv_p
    vbroadcastsd zmm28, [rcx + 16]      // scale
    vpxorq       zmm31, zmm31, zmm31    // 0.0
    vmulsd       xmm16, xmm28, xmm30
    vmovsd       [rsp + 1120], xmm16    // scale_wp = fl(scale * inv_p)
    mov  rax, [rcx + 16]
    mov  [rsp + 1064], rax              // save scalar scale for fast reload after Shoup r4 loops
    mov  rbx, 0x3FF0000000000000        // 1.0
    xor  r8d, r8d
    cmp  rax, rbx
    setne r8b
    mov  [rsp + 48],   r8               // need_scale (0 or 1)
    mov  [rsp + 1008], r8               // preserved across ntt_fwd R16 pass

    mov  r9,  [rcx + 40]                // fwd_tw (or null)
    mov  r10, [rcx + 48]                // pmul_b (or null)
    mov  [rsp + 1128], r9
    mov  [rsp + 1136], rsi              // inv_tw
    mov  [rsp + 1144], r10
    mov  rax, r9
    or   rax, r10
    jz   .Lnttinv_plain_entry

    cmp  rdx, 16
    jb   .Lnttinv_fused_lt16
    test r9,  r9
    jz   .Lnttinv_ge16_entry
    mov  rsi, r9
    jmp  .Lnttfwd_ge16_entry

.Lnttinv_fused_lt16:
    test r9,  r9
    jz   .Lnttinv_lt16_pmul
    cmp  rdx, 1
    jbe  .Lnttinv_lt16_pmul
    mov  r8,  1
    mov  r13, rdx
    shr  r13, 1
.Lnttinv_lt16_fwd_stg:
    xor  r10d, r10d
.Lnttinv_lt16_fwd_blk:
    lea  rax, [r8 + r10]
    vmovsd xmm6, [r9 + 8*rax]
    mov  r11, r10
    imul r11, r13
    add  r11, r11
    xor  r12d, r12d
.Lnttinv_lt16_fwd_bfy:
    lea  rax, [r11 + r12]
    lea  rbx, [rax + r13]
    vmovsd xmm0, [rdi + 8*rax]
    vmovsd xmm1, [rdi + 8*rbx]
    vmulsd xmm2, xmm1, xmm6
    vmulsd xmm3, xmm2, xmm30
    vfmsub213sd xmm1, xmm6, xmm2
    vrndscalesd xmm3, xmm3, xmm3, 8
    vfnmadd231sd xmm2, xmm3, xmm29
    vaddsd xmm1, xmm2, xmm1
    vcmpsd k1, xmm1, xmm31, 1
    vaddsd xmm1 {k1}, xmm1, xmm29
    vsubsd xmm2, xmm0, xmm1
    vaddsd xmm0, xmm0, xmm1
    vcmpsd k1, xmm2, xmm31, 1
    vcmpsd k2, xmm0, xmm29, 13
    vaddsd xmm2 {k1}, xmm2, xmm29
    vsubsd xmm0 {k2}, xmm0, xmm29
    vmovsd [rdi + 8*rax], xmm0
    vmovsd [rdi + 8*rbx], xmm2
    inc  r12
    cmp  r12, r13
    jb   .Lnttinv_lt16_fwd_bfy
    inc  r10
    cmp  r10, r8
    jb   .Lnttinv_lt16_fwd_blk
    shl  r8,  1
    shr  r13, 1
    jnz  .Lnttinv_lt16_fwd_stg
.Lnttinv_lt16_pmul:
    mov  r10, [rsp + 1144]
    test r10, r10
    jz   .Lnttinv_plain_entry
    mov  eax, 0xFF
    bzhi eax, eax, edx
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [rdi]
    vmovupd zmm1 {k5}{z}, [r10]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    vmovupd [rdi] {k5}, zmm0

.Lnttinv_plain_entry:
    cmp  rdx, 1
    je   .Lnttinv_scale_check
    cmp  rdx, 16
    jb   .Lnttinv_small

.Lnttinv_ge16_entry:
    mov  [rsp + 0], rdi                 // orig_buf
    mov  [rsp + 8], rdx                 // orig_n
    mov  rax, [rcx + 24]                // raw l1_sub
    mov  rbx, [rcx + 32]                // raw l2_sub
    cmp  rax, rdx
    jae  .Lnttinv_single_sub
    mov  r8d, 64
    cmp  rax, 64
    cmovb rax, r8
    lzcnt r9, rax
    mov  ecx, 63
    sub  ecx, r9d                       // k1 = log2(l1_sub) >= 6
    mov  eax, 1
    shl  rax, cl                        // l1_sub = 2^k1
    cmp  rdx, rax
    jbe  .Lnttinv_single_sub
    cmp  ecx, 6
    jbe  .Lnttinv_set_sub_l1
    tzcnt r8, rdx
    xor  r8d, ecx
    test r8d, 1
    jz   .Lnttinv_set_sub_l1
    dec  ecx
    shr  rax, 1                         // halve l1_sub when log2(orig_n) - k1 is odd (pure R4 above L1)
    jmp  .Lnttinv_set_sub_l1

.Lnttinv_single_sub:
    mov  [rsp + 16], rdx                // sub_n = orig_n
    mov  qword ptr [rsp + 24], 1        // num_subs = 1
    mov  qword ptr [rsp + 1048], 0      // num_l2 = 0
    mov  qword ptr [rsp + 1056], 1      // sub_end = 1
    jmp  .Lnttinv_sub_init

.Lnttinv_set_sub_l1:
    mov  [rsp + 1072], rax              // l1_sub
    mov  [rsp + 1080], rcx              // k1
    mov  [rsp + 16], rax                // sub_n = l1_sub
    mov  r10, rdx
    shr  r10, cl
    mov  [rsp + 24], r10                // num_subs = orig_n / l1_sub
    cmp  rbx, rdx
    jae  .Lnttinv_no_l2_mode
    lea  r8,  [rax + rax]               // min l2_sub = 2 * l1_sub
    cmp  rbx, r8
    cmovb rbx, r8
    lzcnt r9, rbx
    mov  ecx, 63
    sub  ecx, r9d                       // k2 = log2(l2_sub) > k1
    mov  eax, 1
    shl  rax, cl                        // l2_sub = 2^k2
    mov  r8d, ecx
    sub  r8d, [rsp + 1080]              // stages in L2 = k2 - k1
    cmp  r8d, 2
    jbe  .Lnttinv_keep_k2
    test r8d, 1
    jz   .Lnttinv_keep_k2
    dec  ecx
    shr  rax, 1                         // halve l2_sub when k2 - k1 is odd (pure R4 in L2 and L3)
.Lnttinv_keep_k2:
    cmp  rdx, rax
    ja   .Lnttinv_l2_mode

.Lnttinv_no_l2_mode:
    mov  qword ptr [rsp + 1048], 0      // num_l2 = 0
    mov  [rsp + 1056], r10              // sub_end = num_subs
    jmp  .Lnttinv_sub_init

.Lnttinv_l2_mode:
    mov  [rsp + 1088], rax              // l2_sub
    mov  [rsp + 1096], rcx              // k2
    mov  r8,  rcx
    sub  r8,  [rsp + 1080]              // k_diff = k2 - k1 >= 1
    mov  [rsp + 1104], r8
    mov  eax, 1
    mov  ecx, r8d
    shl  rax, cl                        // subs_per_l2 = 1 << (k2 - k1)
    mov  [rsp + 1112], rax
    mov  [rsp + 1056], rax              // sub_end = subs_per_l2
    mov  rcx, [rsp + 1096]
    mov  rax, rdx
    shr  rax, cl
    mov  [rsp + 1048], rax              // num_l2 = orig_n / l2_sub
    mov  qword ptr [rsp + 1040], 0      // l2_idx = 0

.Lnttinv_sub_init:
    xor  eax, eax
    mov  [rsp + 32], rax                // sub_idx = 0
    jmp  .Lnttinv_sub_loop

.Lntt_fused_l1_to_inv:
    mov  rsi, [rsp + 1136]              // inv_tw
    mov  rax, [rsp + 1008]
    mov  [rsp + 48], rax                // restore need_scale
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31

    // 1. Depth-first L1d sub-block loop (m = 1 .. sub_n / 2, <= 16 KiB in L1d!)
.Lnttinv_sub_loop:
    mov  rax, [rsp + 32]                // sub_idx
    mov  rcx, [rsp + 24]                // num_subs
    add  rcx, rax
    mov  [rsp + 40], rcx                // tw_root = num_subs + sub_idx
    mov  rdx, [rsp + 16]                // sub_n
    imul rax, rdx
    shl  rax, 3
    mov  rdi, [rsp + 0]
    add  rdi, rax                       // sub_buf
    mov  r11, [rsp + 1144]              // pmul_b
    test r11, r11
    jz   .Lnttinv_sub_after_pmul
    add  r11, rax                       // pb_sub
    cmp  rdx, 64
    jae  .Lnttinv_sub_after_pmul        // fused directly into bot7/bot6/bot4 loads!
    L1D_PMUL_SUB
    xor  r11d, r11d
.Lnttinv_sub_after_pmul:

.macro ZMM_PMUL8_MEM_SIGNED A_BASE, B_BASE
    vmovupd      zmm0,  [\A_BASE + 0]
    vmovupd      zmm1,  [\A_BASE + 64]
    vmovupd      zmm2,  [\A_BASE + 128]
    vmovupd      zmm3,  [\A_BASE + 192]
    vmovupd      zmm4,  [\A_BASE + 256]
    vmovupd      zmm5,  [\A_BASE + 320]
    vmovupd      zmm6,  [\A_BASE + 384]
    vmovupd      zmm7,  [\A_BASE + 448]
    vmovupd      zmm8,  [\B_BASE + 0]
    vmovupd      zmm9,  [\B_BASE + 64]
    vmovupd      zmm10, [\B_BASE + 128]
    vmovupd      zmm11, [\B_BASE + 192]
    vmovupd      zmm14, [\B_BASE + 256]
    vmovupd      zmm15, [\B_BASE + 320]
    vmovupd      zmm24, [\B_BASE + 384]
    vmovupd      zmm25, [\B_BASE + 448]

    vmulpd       zmm16, zmm0, zmm8
    vmulpd       zmm17, zmm1, zmm9
    vmulpd       zmm18, zmm2, zmm10
    vmulpd       zmm19, zmm3, zmm11
    vmulpd       zmm20, zmm4, zmm14
    vmulpd       zmm21, zmm5, zmm15
    vmulpd       zmm22, zmm6, zmm24
    vmulpd       zmm23, zmm7, zmm25

    vfmsub213pd  zmm0,  zmm8,  zmm16
    vfmsub213pd  zmm1,  zmm9,  zmm17
    vfmsub213pd  zmm2,  zmm10, zmm18
    vfmsub213pd  zmm3,  zmm11, zmm19
    vfmsub213pd  zmm4,  zmm14, zmm20
    vfmsub213pd  zmm5,  zmm15, zmm21
    vfmsub213pd  zmm6,  zmm24, zmm22
    vfmsub213pd  zmm7,  zmm25, zmm23

    vmulpd       zmm8,  zmm16, zmm30
    vmulpd       zmm9,  zmm17, zmm30
    vmulpd       zmm10, zmm18, zmm30
    vmulpd       zmm11, zmm19, zmm30
    vmulpd       zmm14, zmm20, zmm30
    vmulpd       zmm15, zmm21, zmm30
    vmulpd       zmm24, zmm22, zmm30
    vmulpd       zmm25, zmm23, zmm30

    vrndscalepd  zmm8,  zmm8,  8
    vrndscalepd  zmm9,  zmm9,  8
    vrndscalepd  zmm10, zmm10, 8
    vrndscalepd  zmm11, zmm11, 8
    vrndscalepd  zmm14, zmm14, 8
    vrndscalepd  zmm15, zmm15, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8

    vfnmadd231pd zmm16, zmm8,  zmm29
    vfnmadd231pd zmm17, zmm9,  zmm29
    vfnmadd231pd zmm18, zmm10, zmm29
    vfnmadd231pd zmm19, zmm11, zmm29
    vfnmadd231pd zmm20, zmm14, zmm29
    vfnmadd231pd zmm21, zmm15, zmm29
    vfnmadd231pd zmm22, zmm24, zmm29
    vfnmadd231pd zmm23, zmm25, zmm29

    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm6,  zmm22, zmm6
    vaddpd       zmm7,  zmm23, zmm7
.endm

.macro NTT_INV_BOT4_HALF IN_OFF, PB_OFF_REG
    test r11, r11
    jnz  1f
    vmovupd zmm0, [r10 + \IN_OFF + 0]
    vmovupd zmm1, [r10 + \IN_OFF + 64]
    vmovupd zmm2, [r10 + \IN_OFF + 128]
    vmovupd zmm3, [r10 + \IN_OFF + 192]
    vmovupd zmm4, [r10 + \IN_OFF + 256]
    vmovupd zmm5, [r10 + \IN_OFF + 320]
    vmovupd zmm6, [r10 + \IN_OFF + 384]
    vmovupd zmm7, [r10 + \IN_OFF + 448]
    jmp  2f
1:
    ZMM_PMUL8_MEM_SIGNED r10 + \IN_OFF, r11 + \PB_OFF_REG + \IN_OFF
2:
    vmovupd    zmm24, [rsi + 8*rax + 0]
    vmovupd    zmm25, [rsi + 8*rax + 64]
    vmovupd    zmm26, [rsi + 8*rax + 128]
    vmovupd    zmm27, [rsi + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm12, zmm1
    vpermt2pd zmm8,  zmm13, zmm1
    vmovapd   zmm9,  zmm2
    vpermt2pd zmm2,  zmm12, zmm3
    vpermt2pd zmm9,  zmm13, zmm3
    vmovapd   zmm10, zmm4
    vpermt2pd zmm4,  zmm12, zmm5
    vpermt2pd zmm10, zmm13, zmm5
    vmovapd   zmm11, zmm6
    vpermt2pd zmm6,  zmm12, zmm7
    vpermt2pd zmm11, zmm13, zmm7

    shr  rax, 1
    vbroadcastf64x4 zmm1, [rsi + 8*rax + 0]
    vbroadcastf64x4 zmm3, [rsi + 8*rax + 32]
    vbroadcastf64x4 zmm5, [rsi + 8*rax + 64]
    vbroadcastf64x4 zmm7, [rsi + 8*rax + 96]
    vshufpd zmm1, zmm1, zmm1, 0xF0
    vshufpd zmm3, zmm3, zmm3, 0xF0
    vshufpd zmm5, zmm5, zmm5, 0xF0
    vshufpd zmm7, zmm7, zmm7, 0xF0

    NTT_DIT4_SHOUP zmm0, zmm8, zmm24, zmm20, zmm2, zmm9, zmm25, zmm21, zmm4, zmm10, zmm26, zmm22, zmm6, zmm11, zmm27, zmm23

    NTT_PREP_WP4 zmm1, zmm3, zmm5, zmm7
    vunpcklpd zmm24, zmm0, zmm8
    vunpckhpd zmm8,  zmm0, zmm8
    vunpcklpd zmm25, zmm2, zmm9
    vunpckhpd zmm9,  zmm2, zmm9
    vunpcklpd zmm26, zmm4, zmm10
    vunpckhpd zmm10, zmm4, zmm10
    vunpcklpd zmm27, zmm6, zmm11
    vunpckhpd zmm11, zmm6, zmm11

    shr  rax, 1
    vbroadcastf64x2 zmm0, [rsi + 8*rax + 0]
    vbroadcastf64x2 zmm2, [rsi + 8*rax + 16]
    vbroadcastf64x2 zmm4, [rsi + 8*rax + 32]
    vbroadcastf64x2 zmm6, [rsi + 8*rax + 48]
    vshufpd zmm0, zmm0, zmm0, 0xCC
    vshufpd zmm2, zmm2, zmm2, 0xCC
    vshufpd zmm4, zmm4, zmm4, 0xCC
    vshufpd zmm6, zmm6, zmm6, 0xCC

    NTT_DIT4_SHOUP zmm24, zmm8, zmm1, zmm20, zmm25, zmm9, zmm3, zmm21, zmm26, zmm10, zmm5, zmm22, zmm27, zmm11, zmm7, zmm23
    ZMM_RED4_SIGNED zmm24, zmm25, zmm26, zmm27

    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm1,  zmm24, zmm8,  0x44
    vshuff64x2 zmm8,  zmm24, zmm8,  0xEE
    vshuff64x2 zmm3,  zmm25, zmm9,  0x44
    vshuff64x2 zmm9,  zmm25, zmm9,  0xEE
    vshuff64x2 zmm5,  zmm26, zmm10, 0x44
    vshuff64x2 zmm10, zmm26, zmm10, 0xEE
    vshuff64x2 zmm7,  zmm27, zmm11, 0x44
    vshuff64x2 zmm11, zmm27, zmm11, 0xEE

    shr  rax, 1
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]

    NTT_DIT4_SHOUP zmm1, zmm8, zmm0, zmm20, zmm3, zmm9, zmm2, zmm21, zmm5, zmm10, zmm4, zmm22, zmm7, zmm11, zmm6, zmm23

    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vshuff64x2 zmm0, zmm1, zmm8,  0x88
    vshuff64x2 zmm1, zmm1, zmm8,  0xDD
    vshuff64x2 zmm2, zmm3, zmm9,  0x88
    vshuff64x2 zmm3, zmm3, zmm9,  0xDD
    vshuff64x2 zmm4, zmm5, zmm10, 0x88
    vshuff64x2 zmm5, zmm5, zmm10, 0xDD
    vshuff64x2 zmm6, zmm7, zmm11, 0x88
    vshuff64x2 zmm7, zmm7, zmm11, 0xDD
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6
.endm

    // 1a. In-register Radix-128 (m = 1..64 for sub_n = 128, 2048), Radix-64 (m = 1..32 for sub_n = 64, 512, 1024),
    //     or Radix-16 (m = 1..8) bottom DIT pass
    tzcnt r15, rdx
    cmp  r15, 6
    jb   .Lnttinv_bot4_start
    cmp  r15, 9
    je   .Lnttinv_bot6_entry
    mov  eax, r15d
    and  eax, 3
    cmp  eax, 2
    je   .Lnttinv_bot6_entry
    cmp  eax, 3
    je   .Lnttinv_bot7_entry
    jmp  .Lnttinv_bot4_start

.Lnttinv_bot7_entry:
    mov  r12, rdx
    shr  r12, 7                         // b64_local = sub_n / 128 >= 1
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b64_base = tw_root * b64_local
    xor  r8d, r8d                       // b64 = 0 .. r12 - 1
    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_inv_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_inv_hi]

.p2align 6
.Lnttinv_bot7_loop:
    mov  r9,  r8
    shl  r9,  10                        // b64 * 1024 bytes
    lea  r10, [rdi + r9]
    lea  rcx, [r13 + r8]                // k64

    mov  rax, rcx
    shl  rax, 6                         // 64 * k64 (m = 1 element index for Half 0)
    NTT_INV_BOT4_HALF 0, r9
    vmovapd [rsp + 128], zmm0
    vmovapd [rsp + 192], zmm1
    vmovapd [rsp + 256], zmm2
    vmovapd [rsp + 320], zmm3
    vmovapd [rsp + 384], zmm4
    vmovapd [rsp + 448], zmm5
    vmovapd [rsp + 512], zmm6
    vmovapd [rsp + 576], zmm7

    mov  rax, rcx
    shl  rax, 6
    add  rax, 32                        // 64 * k64 + 32 (m = 1 element index for Half 1)
    NTT_INV_BOT4_HALF 512, r9

    vmovapd zmm8,  zmm0
    vmovapd zmm9,  zmm1
    vmovapd zmm10, zmm2
    vmovapd zmm11, zmm3
    vmovapd zmm12, zmm4
    vmovapd zmm13, zmm5
    vmovapd zmm14, zmm6
    vmovapd zmm15, zmm7
    vmovapd zmm0,  [rsp + 128]
    vmovapd zmm1,  [rsp + 192]
    vmovapd zmm2,  [rsp + 256]
    vmovapd zmm3,  [rsp + 320]
    vmovapd zmm4,  [rsp + 384]
    vmovapd zmm5,  [rsp + 448]
    vmovapd zmm6,  [rsp + 512]
    vmovapd zmm7,  [rsp + 576]

    shl  rcx, 3                         // 8 * k64 (byte offset into rsi)
    vbroadcastsd zmm24, [rsi + 4*rcx + 0]
    vbroadcastsd zmm25, [rsi + 4*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm24, zmm26, zmm1, zmm3,  zmm24, zmm26, zmm4, zmm6,  zmm25, zmm27, zmm5, zmm7,  zmm25, zmm27
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIT4_SHOUP zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + rcx]
    vmulpd       zmm26, zmm24, zmm30
    NTT_DIT4_SHOUP zmm0, zmm8,  zmm24, zmm26, zmm1, zmm9,  zmm24, zmm26, zmm2, zmm10, zmm24, zmm26, zmm3, zmm11, zmm24, zmm26
    NTT_DIT4_SHOUP zmm4, zmm12, zmm24, zmm26, zmm5, zmm13, zmm24, zmm26, zmm6, zmm14, zmm24, zmm26, zmm7, zmm15, zmm24, zmm26

    cmp  rdx, 128
    jne  .Lnttinv_bot7_noscl
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_bot7_noscl
    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_bot7_n128_canon
    ZMM_RED4_SIGNED  zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED  zmm4,  zmm5,  zmm6,  zmm7
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    vmovupd [r10 + 512], zmm8
    vmovupd [r10 + 576], zmm9
    vmovupd [r10 + 640], zmm10
    vmovupd [r10 + 704], zmm11
    vmovupd [r10 + 768], zmm12
    vmovupd [r10 + 832], zmm13
    vmovupd [r10 + 896], zmm14
    vmovupd [r10 + 960], zmm15
    jmp  .Lnttinv_done

.Lnttinv_bot7_n128_canon:
    ZMM_CANON4   zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4   zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4   zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4   zmm12, zmm13, zmm14, zmm15
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    vmovupd [r10 + 512], zmm8
    vmovupd [r10 + 576], zmm9
    vmovupd [r10 + 640], zmm10
    vmovupd [r10 + 704], zmm11
    vmovupd [r10 + 768], zmm12
    vmovupd [r10 + 832], zmm13
    vmovupd [r10 + 896], zmm14
    vmovupd [r10 + 960], zmm15
    jmp  .Lnttinv_done

.Lnttinv_bot7_noscl:
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    vmovupd [r10 + 512], zmm8
    vmovupd [r10 + 576], zmm9
    vmovupd [r10 + 640], zmm10
    vmovupd [r10 + 704], zmm11
    vmovupd [r10 + 768], zmm12
    vmovupd [r10 + 832], zmm13
    vmovupd [r10 + 896], zmm14
    vmovupd [r10 + 960], zmm15

    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_inv_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_inv_hi]
    inc  r8
    cmp  r8, r12
    jb   .Lnttinv_bot7_loop

    sub  r15, 7
    jz   .Lnttinv_next_sub
    mov  r13, 128
    mov  r12, rdx
    shr  r12, 8
    jmp  .Lnttinv_r16_check

.Lnttinv_bot6_entry:
    mov  r12, rdx
    shr  r12, 4                         // b8_local = sub_n / 16 (multiple of 4)
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b8_base = tw_root * b8_local
    xor  r8d, r8d                       // b8 = 0
    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_inv_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_inv_hi]

.p2align 6
.Lnttinv_bot6_loop:
    mov  rax, r8
    shl  rax, 7
    lea  r10, [rdi + rax]
    test r11, r11
    jnz  .Lnttinv_bot6_pmul
    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]
    vmovupd zmm2, [r10 + 128]
    vmovupd zmm3, [r10 + 192]
    vmovupd zmm4, [r10 + 256]
    vmovupd zmm5, [r10 + 320]
    vmovupd zmm6, [r10 + 384]
    vmovupd zmm7, [r10 + 448]
    jmp  .Lnttinv_bot6_tw
.Lnttinv_bot6_pmul:
    ZMM_PMUL8_MEM_SIGNED r10, r11 + rax
.Lnttinv_bot6_tw:
    lea  rax, [r13 + r8]
    shl  rax, 3
    vmovupd    zmm24, [rsi + 8*rax + 0]
    vmovupd    zmm25, [rsi + 8*rax + 64]
    vmovupd    zmm26, [rsi + 8*rax + 128]
    vmovupd    zmm27, [rsi + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm12, zmm1
    vpermt2pd zmm8,  zmm13, zmm1
    vmovapd   zmm9,  zmm2
    vpermt2pd zmm2,  zmm12, zmm3
    vpermt2pd zmm9,  zmm13, zmm3
    vmovapd   zmm10, zmm4
    vpermt2pd zmm4,  zmm12, zmm5
    vpermt2pd zmm10, zmm13, zmm5
    vmovapd   zmm11, zmm6
    vpermt2pd zmm6,  zmm12, zmm7
    vpermt2pd zmm11, zmm13, zmm7

    shr  rax, 1
    vbroadcastf64x4 zmm1, [rsi + 8*rax + 0]
    vbroadcastf64x4 zmm3, [rsi + 8*rax + 32]
    vbroadcastf64x4 zmm5, [rsi + 8*rax + 64]
    vbroadcastf64x4 zmm7, [rsi + 8*rax + 96]
    vshufpd zmm1, zmm1, zmm1, 0xF0
    vshufpd zmm3, zmm3, zmm3, 0xF0
    vshufpd zmm5, zmm5, zmm5, 0xF0
    vshufpd zmm7, zmm7, zmm7, 0xF0

    NTT_DIT4_SHOUP zmm0, zmm8, zmm24, zmm20, zmm2, zmm9, zmm25, zmm21, zmm4, zmm10, zmm26, zmm22, zmm6, zmm11, zmm27, zmm23

    NTT_PREP_WP4 zmm1, zmm3, zmm5, zmm7
    vunpcklpd zmm24, zmm0, zmm8
    vunpckhpd zmm8,  zmm0, zmm8
    vunpcklpd zmm25, zmm2, zmm9
    vunpckhpd zmm9,  zmm2, zmm9
    vunpcklpd zmm26, zmm4, zmm10
    vunpckhpd zmm10, zmm4, zmm10
    vunpcklpd zmm27, zmm6, zmm11
    vunpckhpd zmm11, zmm6, zmm11

    shr  rax, 1
    vbroadcastf64x2 zmm0, [rsi + 8*rax + 0]
    vbroadcastf64x2 zmm2, [rsi + 8*rax + 16]
    vbroadcastf64x2 zmm4, [rsi + 8*rax + 32]
    vbroadcastf64x2 zmm6, [rsi + 8*rax + 48]
    vshufpd zmm0, zmm0, zmm0, 0xCC
    vshufpd zmm2, zmm2, zmm2, 0xCC
    vshufpd zmm4, zmm4, zmm4, 0xCC
    vshufpd zmm6, zmm6, zmm6, 0xCC

    NTT_DIT4_SHOUP zmm24, zmm8, zmm1, zmm20, zmm25, zmm9, zmm3, zmm21, zmm26, zmm10, zmm5, zmm22, zmm27, zmm11, zmm7, zmm23
    ZMM_RED4_SIGNED zmm24, zmm25, zmm26, zmm27

    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm1,  zmm24, zmm8,  0x44
    vshuff64x2 zmm8,  zmm24, zmm8,  0xEE
    vshuff64x2 zmm3,  zmm25, zmm9,  0x44
    vshuff64x2 zmm9,  zmm25, zmm9,  0xEE
    vshuff64x2 zmm5,  zmm26, zmm10, 0x44
    vshuff64x2 zmm10, zmm26, zmm10, 0xEE
    vshuff64x2 zmm7,  zmm27, zmm11, 0x44
    vshuff64x2 zmm11, zmm27, zmm11, 0xEE

    shr  rax, 1
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]

    NTT_DIT4_SHOUP zmm1, zmm8, zmm0, zmm20, zmm3, zmm9, zmm2, zmm21, zmm5, zmm10, zmm4, zmm22, zmm7, zmm11, zmm6, zmm23

    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vshuff64x2 zmm0, zmm1, zmm8,  0x88
    vshuff64x2 zmm1, zmm1, zmm8,  0xDD
    vshuff64x2 zmm2, zmm3, zmm9,  0x88
    vshuff64x2 zmm3, zmm3, zmm9,  0xDD
    vshuff64x2 zmm4, zmm5, zmm10, 0x88
    vshuff64x2 zmm5, zmm5, zmm10, 0xDD
    vshuff64x2 zmm6, zmm7, zmm11, 0x88
    vshuff64x2 zmm7, zmm7, zmm11, 0xDD
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6

    // Stage m = 16 & Stage m = 32:
    shr  rax, 1
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vmulpd       zmm8,  zmm24, zmm30
    vmulpd       zmm9,  zmm25, zmm30
    shr  rax, 1
    vbroadcastsd zmm26, [rsi + 8*rax]
    vmulpd       zmm10, zmm26, zmm30
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm8,  zmm1, zmm3, zmm24, zmm8,  zmm4, zmm6, zmm25, zmm9,  zmm5, zmm7, zmm25, zmm9
    NTT_DIT4_SHOUP zmm0, zmm4, zmm26, zmm10, zmm1, zmm5, zmm26, zmm10, zmm2, zmm6, zmm26, zmm10, zmm3, zmm7, zmm26, zmm10

    cmp  rdx, 64
    jne  .Lnttinv_bot6_noscl
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_bot6_noscl
    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_bot6_n64_canon
    ZMM_RED4_SIGNED  zmm0, zmm1, zmm2, zmm3
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 1120]{1to8}
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    jmp  .Lnttinv_done

.Lnttinv_bot6_n64_canon:
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4 zmm4, zmm5, zmm6, zmm7
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7
    jmp  .Lnttinv_done

.Lnttinv_bot6_noscl:
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7

    add  r8, 4
    cmp  r8, r12
    jb   .Lnttinv_bot6_loop

    sub  r15, 6
    jz   .Lnttinv_next_sub
    mov  r13, 64
    mov  r12, rdx
    shr  r12, 7
    jmp  .Lnttinv_r16_check

.Lnttinv_bot4_start:
    mov  r12, rdx
    shr  r12, 4                         // b8_local = sub_n / 16
    mov  r13, [rsp + 40]
    imul r13, r12                       // tw_b8_base = tw_root * b8_local
    xor  r8d, r8d                       // b8 = 0
    mov  r9,  r12
    and  r9,  -4
    cmp  r9,  4
    jb   .Lnttinv_bot1_check

    vmovdqa64 zmm12, [rip + .Lconst_idx_bot_inv_lo]
    vmovdqa64 zmm13, [rip + .Lconst_idx_bot_inv_hi]

.p2align 4
.Lnttinv_bot4_loop:
    mov  rax, r8
    shl  rax, 7
    lea  r10, [rdi + rax]
    test r11, r11
    jnz  .Lnttinv_bot4_pmul
    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]
    vmovupd zmm2, [r10 + 128]
    vmovupd zmm3, [r10 + 192]
    vmovupd zmm4, [r10 + 256]
    vmovupd zmm5, [r10 + 320]
    vmovupd zmm6, [r10 + 384]
    vmovupd zmm7, [r10 + 448]
    jmp  .Lnttinv_bot4_tw
.Lnttinv_bot4_pmul:
    ZMM_PMUL8_MEM_SIGNED r10, r11 + rax
.Lnttinv_bot4_tw:
    // Stage m = 1 twiddles + WP prepared ahead of permutes!
    lea  rax, [r13 + r8]
    shl  rax, 3
    vmovupd    zmm24, [rsi + 8*rax + 0]
    vmovupd    zmm25, [rsi + 8*rax + 64]
    vmovupd    zmm26, [rsi + 8*rax + 128]
    vmovupd    zmm27, [rsi + 8*rax + 192]
    vshuff64x2 zmm24, zmm24, zmm24, 0xD8
    vshuff64x2 zmm25, zmm25, zmm25, 0xD8
    vshuff64x2 zmm26, zmm26, zmm26, 0xD8
    vshuff64x2 zmm27, zmm27, zmm27, 0xD8
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27

    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm12, zmm1
    vpermt2pd zmm8,  zmm13, zmm1
    vmovapd   zmm9,  zmm2
    vpermt2pd zmm2,  zmm12, zmm3
    vpermt2pd zmm9,  zmm13, zmm3
    vmovapd   zmm10, zmm4
    vpermt2pd zmm4,  zmm12, zmm5
    vpermt2pd zmm10, zmm13, zmm5
    vmovapd   zmm11, zmm6
    vpermt2pd zmm6,  zmm12, zmm7
    vpermt2pd zmm11, zmm13, zmm7

    // Preload Stage m = 2 twiddles into now-free zmm1,3,5,7 while m = 1 executes!
    shr  rax, 1
    vbroadcastf64x4 zmm1, [rsi + 8*rax + 0]
    vbroadcastf64x4 zmm3, [rsi + 8*rax + 32]
    vbroadcastf64x4 zmm5, [rsi + 8*rax + 64]
    vbroadcastf64x4 zmm7, [rsi + 8*rax + 96]
    vshufpd zmm1, zmm1, zmm1, 0xF0
    vshufpd zmm3, zmm3, zmm3, 0xF0
    vshufpd zmm5, zmm5, zmm5, 0xF0
    vshufpd zmm7, zmm7, zmm7, 0xF0

    NTT_DIT4_SHOUP zmm0, zmm8, zmm24, zmm20, zmm2, zmm9, zmm25, zmm21, zmm4, zmm10, zmm26, zmm22, zmm6, zmm11, zmm27, zmm23

    // Stage m = 2: prepare WP from zmm1,3,5,7 while unpacking data & preloading m = 4 into zmm0,2,4,6!
    NTT_PREP_WP4 zmm1, zmm3, zmm5, zmm7
    vunpcklpd zmm24, zmm0, zmm8
    vunpckhpd zmm8,  zmm0, zmm8
    vunpcklpd zmm25, zmm2, zmm9
    vunpckhpd zmm9,  zmm2, zmm9
    vunpcklpd zmm26, zmm4, zmm10
    vunpckhpd zmm10, zmm4, zmm10
    vunpcklpd zmm27, zmm6, zmm11
    vunpckhpd zmm11, zmm6, zmm11

    shr  rax, 1
    vbroadcastf64x2 zmm0, [rsi + 8*rax + 0]
    vbroadcastf64x2 zmm2, [rsi + 8*rax + 16]
    vbroadcastf64x2 zmm4, [rsi + 8*rax + 32]
    vbroadcastf64x2 zmm6, [rsi + 8*rax + 48]
    vshufpd zmm0, zmm0, zmm0, 0xCC
    vshufpd zmm2, zmm2, zmm2, 0xCC
    vshufpd zmm4, zmm4, zmm4, 0xCC
    vshufpd zmm6, zmm6, zmm6, 0xCC

    NTT_DIT4_SHOUP zmm24, zmm8, zmm1, zmm20, zmm25, zmm9, zmm3, zmm21, zmm26, zmm10, zmm5, zmm22, zmm27, zmm11, zmm7, zmm23
    ZMM_RED4_SIGNED zmm24, zmm25, zmm26, zmm27

    // Stage m = 4: prepare WP from zmm0,2,4,6 while shuffling data & preloading m = 8 into zmm24..27!
    NTT_PREP_WP4 zmm0, zmm2, zmm4, zmm6
    vshuff64x2 zmm1,  zmm24, zmm8,  0x44
    vshuff64x2 zmm8,  zmm24, zmm8,  0xEE
    vshuff64x2 zmm3,  zmm25, zmm9,  0x44
    vshuff64x2 zmm9,  zmm25, zmm9,  0xEE
    vshuff64x2 zmm5,  zmm26, zmm10, 0x44
    vshuff64x2 zmm10, zmm26, zmm10, 0xEE
    vshuff64x2 zmm7,  zmm27, zmm11, 0x44
    vshuff64x2 zmm11, zmm27, zmm11, 0xEE

    shr  rax, 1
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]

    NTT_DIT4_SHOUP zmm1, zmm8, zmm0, zmm20, zmm3, zmm9, zmm2, zmm21, zmm5, zmm10, zmm4, zmm22, zmm7, zmm11, zmm6, zmm23

    // Stage m = 8: prepare WP from zmm24..27 while shuffling data!
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vshuff64x2 zmm0, zmm1, zmm8,  0x88
    vshuff64x2 zmm1, zmm1, zmm8,  0xDD
    vshuff64x2 zmm2, zmm3, zmm9,  0x88
    vshuff64x2 zmm3, zmm3, zmm9,  0xDD
    vshuff64x2 zmm4, zmm5, zmm10, 0x88
    vshuff64x2 zmm5, zmm5, zmm10, 0xDD
    vshuff64x2 zmm6, zmm7, zmm11, 0x88
    vshuff64x2 zmm7, zmm7, zmm11, 0xDD
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6

    vmovupd [r10 + 0],   zmm0
    vmovupd [r10 + 64],  zmm1
    vmovupd [r10 + 128], zmm2
    vmovupd [r10 + 192], zmm3
    vmovupd [r10 + 256], zmm4
    vmovupd [r10 + 320], zmm5
    vmovupd [r10 + 384], zmm6
    vmovupd [r10 + 448], zmm7

    add  r8, 4
    cmp  r8, r9
    jb   .Lnttinv_bot4_loop

.Lnttinv_bot1_check:
    cmp  r8, r12
    jae  .Lnttinv_top_start
    vmovdqa64 zmm12, [rip + .Lconst_idx_00001111]
    vmovdqa64 zmm13, [rip + .Lconst_idx_00112233]
    vmovdqa64 zmm14, [rip + .Lconst_idx_even]
    vmovdqa64 zmm15, [rip + .Lconst_idx_odd]
    vmovdqa64 zmm26, [rip + .Lconst_idx_interleave_lo]
    vmovdqa64 zmm27, [rip + .Lconst_idx_interleave_hi]
.Lnttinv_bot1_loop:
    mov  rax, r8
    shl  rax, 7
    lea  r10, [rdi + rax]
    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]

    lea  rax, [r13 + r8]
    shl  rax, 3
    vmovupd   zmm24, [rsi + 8*rax]
    vmovapd   zmm8,  zmm0
    vpermt2pd zmm0,  zmm14, zmm1
    vpermt2pd zmm8,  zmm15, zmm1
    NTT_DIT1_LAZY zmm0, zmm8, zmm24
    vmovapd   zmm1,  zmm0
    vpermt2pd zmm0,  zmm26, zmm8
    vpermt2pd zmm1,  zmm27, zmm8

    lea  rax, [r13 + r8]
    shl  rax, 2
    vmovupd ymm24, [rsi + 8*rax]
    vpermq  zmm24, zmm13, zmm24
    vshuff64x2 zmm8, zmm0, zmm1, 0x88
    vshuff64x2 zmm1, zmm0, zmm1, 0xDD
    NTT_DIT1_LAZY zmm8, zmm1, zmm24
    ZMM_RED1_SIGNED zmm8
    vshuff64x2 zmm0, zmm8, zmm1, 0x44
    vshuff64x2 zmm1, zmm8, zmm1, 0xEE
    vshuff64x2 zmm0, zmm0, zmm0, 0xD8
    vshuff64x2 zmm1, zmm1, zmm1, 0xD8

    lea  rax, [r13 + r8]
    add  rax, rax
    vmovupd xmm24, [rsi + 8*rax]
    vpermq  zmm24, zmm12, zmm24
    vshuff64x2 zmm8, zmm0, zmm1, 0x44
    vshuff64x2 zmm1, zmm0, zmm1, 0xEE
    NTT_DIT1_LAZY zmm8, zmm1, zmm24
    vshuff64x2 zmm0, zmm8, zmm1, 0x44
    vshuff64x2 zmm1, zmm8, zmm1, 0xEE

    lea  rax, [r13 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    NTT_DIT1_LAZY zmm0, zmm1, zmm24
    ZMM_RED2_SIGNED zmm0, zmm1

    vmovupd [r10 + 0],  zmm0
    vmovupd [r10 + 64], zmm1
    inc  r8
    cmp  r8, r12
    jb   .Lnttinv_bot1_loop

    // 1b. Sub-block DIT passes starting at m = 16 inside L1d (s = 16 -> s_bytes = 128 B!)
.Lnttinv_top_start:
    tzcnt r15, rdx
    sub  r15, 4                         // rem_stages inside sub-block
    mov  r13, 16                        // s = m = 16
    mov  r12, rdx
    shr  r12, 5                         // b_local = sub_n / 32

.Lnttinv_r16_check:
    cmp  r15, 4
    jb   .Lnttinv_top_rem

    mov  r14, r12
    shr  r14, 3                         // b0_local
    mov  rbx, r13
    shl  rbx, 3                         // s_bytes = 128
    xor  r8d, r8d

.Lnttinv_r16_block:
    mov  [rsp + 56], r8
    mov  rcx, [rsp + 40]
    imul rcx, r14
    add  rcx, r8                        // tw_idx0 = tw_root * b0_local + j_local
    shl  rcx, 3                         // 8 * tw_idx0

    mov  rax, r8
    shl  rax, 4
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r13                       // i_rem = s
    lea  rax, [rbx + 2*rbx]             // 3 * s_bytes

    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + rcx], r11
    jne  .Lnttinv_r16_prep_gen
    cmp  qword ptr [rsi + 2*rcx], r11
    jne  .Lnttinv_r16_prep_gen
    cmp  qword ptr [rsi + 4*rcx], r11
    jne  .Lnttinv_r16_prep_gen
    vmovsd       xmm20, [rsi + 2*rcx + 8]
    vmovupd      ymm21, [rsi + 4*rcx]
    vmovupd      zmm22, [rsi + 8*rcx]
    vmulsd       xmm20, xmm20, xmm30
    vmulpd       ymm21, ymm21, ymm30
    vmulpd       zmm22, zmm22, zmm30
    vmovsd       [rsp + 88],  xmm20
    vmovapd      [rsp + 96],  ymm21
    vmovapd      [rsp + 128], zmm22
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30

.p2align 6
.Lnttinv_r16_vec_w1:
    NTT_R16_LOAD16

    NTT_DIT4_SHOUP_MEM zmm0, zmm1, rsi+8*rcx+0,  rsp+128+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+128+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+128+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+128+24
    NTT_DIT4_SHOUP_MEM zmm8, zmm9, rsi+8*rcx+32, rsp+128+32, zmm10, zmm11, rsi+8*rcx+40, rsp+128+40, zmm12, zmm13, rsi+8*rcx+48, rsp+128+48, zmm14, zmm15, rsi+8*rcx+56, rsp+128+56

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIT2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+96+8, zmm5, zmm7, rsi+4*rcx+8, rsp+96+8
    NTT_DIT4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27
    ZMM_RED4_SIGNED    zmm0, zmm4, zmm8, zmm12

    NTT_BFY4_W1        zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    NTT_DIT4_SHOUP_MEM zmm8, zmm12, rsi+2*rcx+8, rsp+88, zmm9, zmm13, rsi+2*rcx+8, rsp+88, zmm10, zmm14, rsi+2*rcx+8, rsp+88, zmm11, zmm15, rsi+2*rcx+8, rsp+88
    NTT_BFY4_W1        zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1        zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    cmp  r15, 4
    jne  .Lnttinv_r16_w1_store
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_r16_w1_store
    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_r16_w1_canon
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    jmp  .Lnttinv_r16_w1_store
.Lnttinv_r16_w1_canon:
    ZMM_CANON8_NEG
    vcmppd k1, zmm8,  zmm31, 1
    vcmppd k2, zmm9,  zmm31, 1
    vcmppd k3, zmm10, zmm31, 1
    vcmppd k4, zmm11, zmm31, 1
    vaddpd zmm8  {k1}, zmm8,  zmm29
    vaddpd zmm9  {k2}, zmm9,  zmm29
    vaddpd zmm10 {k3}, zmm10, zmm29
    vaddpd zmm11 {k4}, zmm11, zmm29
    vcmppd k1, zmm12, zmm31, 1
    vcmppd k2, zmm13, zmm31, 1
    vcmppd k3, zmm14, zmm31, 1
    vcmppd k4, zmm15, zmm31, 1
    vaddpd zmm12 {k1}, zmm12, zmm29
    vaddpd zmm13 {k2}, zmm13, zmm29
    vaddpd zmm14 {k3}, zmm14, zmm29
    vaddpd zmm15 {k4}, zmm15, zmm29

.Lnttinv_r16_w1_store:
    NTT_R16_STORE16

    lea  r9, [r9 + 64]
    sub  r10, 8
    jnz  .Lnttinv_r16_vec_w1
    jmp  .Lnttinv_r16_blk_next

.Lnttinv_r16_prep_gen:
    vmovsd       xmm20, [rsi + rcx]
    vmovupd      ymm21, [rsi + 4*rcx]
    vmovupd      zmm22, [rsi + 8*rcx]
    vmulsd       xmm20, xmm20, xmm30
    vmulpd       ymm21, ymm21, ymm30
    vmulpd       zmm22, zmm22, zmm30
    vmovsd       [rsp + 64],  xmm20
    vmovapd      [rsp + 96],  ymm21
    vmovapd      [rsp + 128], zmm22
    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30

.p2align 6
.Lnttinv_r16_vec:
    NTT_R16_LOAD16

    NTT_DIT4_SHOUP_MEM zmm0, zmm1,  rsi+8*rcx+0,  rsp+128+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+128+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+128+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+128+24
    NTT_DIT4_SHOUP_MEM zmm8, zmm9,  rsi+8*rcx+32, rsp+128+32, zmm10, zmm11, rsi+8*rcx+40, rsp+128+40, zmm12, zmm13, rsi+8*rcx+48, rsp+128+48, zmm14, zmm15, rsi+8*rcx+56, rsp+128+56

    NTT_DIT4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+96+0,   zmm1,  zmm3,  rsi+4*rcx+0,  rsp+96+0,   zmm4,  zmm6,  rsi+4*rcx+8,  rsp+96+8,   zmm5,  zmm7,  rsi+4*rcx+8,  rsp+96+8
    NTT_DIT4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+96+16,  zmm9,  zmm11, rsi+4*rcx+16, rsp+96+16,  zmm12, zmm14, rsi+4*rcx+24, rsp+96+24,  zmm13, zmm15, rsi+4*rcx+24, rsp+96+24
    ZMM_RED4_SIGNED    zmm0, zmm4, zmm8, zmm12

    NTT_DIT4_SHOUP     zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP     zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIT4_SHOUP_MEM zmm0, zmm8,  rsi+rcx, rsp+64, zmm1, zmm9,  rsi+rcx, rsp+64, zmm2, zmm10, rsi+rcx, rsp+64, zmm3, zmm11, rsi+rcx, rsp+64
    NTT_DIT4_SHOUP_MEM zmm4, zmm12, rsi+rcx, rsp+64, zmm5, zmm13, rsi+rcx, rsp+64, zmm6, zmm14, rsi+rcx, rsp+64, zmm7, zmm15, rsi+rcx, rsp+64

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7

    cmp  r15, 4
    jne  .Lnttinv_r16_store
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_r16_store
    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_r16_canon
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    jmp  .Lnttinv_r16_store
.Lnttinv_r16_canon:
    ZMM_FIX_NEG4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_FIX_NEG4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4   zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4   zmm12, zmm13, zmm14, zmm15

.Lnttinv_r16_store:
    NTT_R16_STORE16

    lea  r9, [r9 + 64]
    sub  r10, 8
    jnz  .Lnttinv_r16_vec

.Lnttinv_r16_blk_next:
    mov  r8, [rsp + 56]
    inc  r8
    cmp  r8, r14
    jb   .Lnttinv_r16_block

    shl  r13, 4
    shr  r12, 4
    sub  r15, 4
    jnz  .Lnttinv_r16_check
    cmp  qword ptr [rsp + 24], 1
    jbe  .Lnttinv_done
    jmp  .Lnttinv_next_sub

.Lnttinv_top_rem:
    cmp  r15, 3
    jne  .Lnttinv_top_r4
    mov  rbx, r13
    shl  rbx, 3                         // s_bytes (s >= 16, multiple of 16)
    lea  rax, [rbx + 2*rbx]             // 3 * s_bytes
    mov  rcx, [rsp + 40]
    shl  rcx, 3                         // 8 * tw_root (b0_local == 1)
    mov  r9,  rdi
    mov  r10, r13                       // i_rem = s

    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + rcx], r11
    jne  .Lnttinv_r8_gen
    cmp  qword ptr [rsi + 2*rcx], r11
    jne  .Lnttinv_r8_gen
    cmp  qword ptr [rsi + 4*rcx], r11
    jne  .Lnttinv_r8_gen

    cmp  qword ptr [rsp + 24], 1
    jbe  .Lnttinv_r8_w1_fin_prep

    vmovsd       xmm20, [rsi + 4*rcx + 8]
    vmulsd       xmm20, xmm20, xmm30
    vmovsd       [rsp + 64], xmm20
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    vbroadcastsd zmm28, [rsi + 2*rcx + 8]
    vmulpd       zmm31, zmm28, zmm30
.p2align 4
.Lnttinv_r8_w1_noscl:
    NTT_LOAD16_R8

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIT2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+64, zmm5, zmm7, rsi+4*rcx+8, rsp+64
    NTT_DIT4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    NTT_BFY4_W1    zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    NTT_DIT4_SHOUP zmm8, zmm12, zmm28, zmm31, zmm9, zmm13, zmm28, zmm31, zmm10, zmm14, zmm28, zmm31, zmm11, zmm15, zmm28, zmm31

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    NTT_STORE16_R8
    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r8_w1_noscl
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    jmp  .Lnttinv_next_sub

.Lnttinv_r8_w1_fin_prep:
    vmovsd       xmm20, [rsi + 4*rcx + 8]
    vmovsd       xmm21, [rsi + 2*rcx + 8]
    vmulsd       xmm20, xmm20, xmm30
    vmulsd       xmm21, xmm21, xmm30
    vmovsd       [rsp + 64], xmm20
    vmovsd       [rsp + 72], xmm21
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
.p2align 4
.Lnttinv_r8_w1:
    NTT_LOAD16_R8

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIT2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+64, zmm5, zmm7, rsi+4*rcx+8, rsp+64
    NTT_DIT4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    NTT_BFY4_W1        zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    NTT_DIT4_SHOUP_MEM zmm8, zmm12, rsi+2*rcx+8, rsp+72, zmm9, zmm13, rsi+2*rcx+8, rsp+72, zmm10, zmm14, rsi+2*rcx+8, rsp+72, zmm11, zmm15, rsi+2*rcx+8, rsp+72

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_r8_w1_canon
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    jmp  .Lnttinv_r8_w1_store
.Lnttinv_r8_w1_canon:
    ZMM_CANON8_NEG
    vcmppd k1, zmm8,  zmm31, 1
    vcmppd k2, zmm9,  zmm31, 1
    vcmppd k3, zmm10, zmm31, 1
    vcmppd k4, zmm11, zmm31, 1
    vaddpd zmm8  {k1}, zmm8,  zmm29
    vaddpd zmm9  {k2}, zmm9,  zmm29
    vaddpd zmm10 {k3}, zmm10, zmm29
    vaddpd zmm11 {k4}, zmm11, zmm29
    vcmppd k1, zmm12, zmm31, 1
    vcmppd k2, zmm13, zmm31, 1
    vcmppd k3, zmm14, zmm31, 1
    vcmppd k4, zmm15, zmm31, 1
    vaddpd zmm12 {k1}, zmm12, zmm29
    vaddpd zmm13 {k2}, zmm13, zmm29
    vaddpd zmm14 {k3}, zmm14, zmm29
    vaddpd zmm15 {k4}, zmm15, zmm29
.Lnttinv_r8_w1_store:
    NTT_STORE16_R8
    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r8_w1
    jmp  .Lnttinv_done

.Lnttinv_r8_gen:
    vmovupd      ymm20, [rsi + 4*rcx]
    vmulpd       ymm20, ymm20, ymm30
    vmovapd      [rsp + 64], ymm20
    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    cmp  qword ptr [rsp + 24], 1
    jbe  .Lnttinv_r8_gen_fin
    vbroadcastsd zmm28, [rsi + rcx]
    vmulpd       zmm31, zmm28, zmm30
.p2align 4
.Lnttinv_r8_vec_noscl:
    NTT_LOAD16_R8

    NTT_DIT4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+64+0,  zmm1, zmm3,  rsi+4*rcx+0,  rsp+64+0,  zmm4,  zmm6,  rsi+4*rcx+8,  rsp+64+8,  zmm5,  zmm7,  rsi+4*rcx+8,  rsp+64+8
    NTT_DIT4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+64+16, zmm9, zmm11, rsi+4*rcx+16, rsp+64+16, zmm12, zmm14, rsi+4*rcx+24, rsp+64+24, zmm13, zmm15, rsi+4*rcx+24, rsp+64+24

    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIT4_SHOUP zmm0, zmm8,  zmm28, zmm31, zmm1, zmm9,  zmm28, zmm31, zmm2, zmm10, zmm28, zmm31, zmm3, zmm11, zmm28, zmm31
    NTT_DIT4_SHOUP zmm4, zmm12, zmm28, zmm31, zmm5, zmm13, zmm28, zmm31, zmm6, zmm14, zmm28, zmm31, zmm7, zmm15, zmm28, zmm31

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7

    NTT_STORE16_R8

    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r8_vec_noscl
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    jmp  .Lnttinv_next_sub

.Lnttinv_r8_gen_fin:
    vmovsd  xmm21, [rsi + rcx]
    vmulsd  xmm21, xmm21, xmm30
    vmovsd  [rsp + 96], xmm21
.p2align 4
.Lnttinv_r8_vec:
    NTT_LOAD16_R8

    NTT_DIT4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+64+0,  zmm1, zmm3,  rsi+4*rcx+0,  rsp+64+0,  zmm4,  zmm6,  rsi+4*rcx+8,  rsp+64+8,  zmm5,  zmm7,  rsi+4*rcx+8,  rsp+64+8
    NTT_DIT4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+64+16, zmm9, zmm11, rsi+4*rcx+16, rsp+64+16, zmm12, zmm14, rsi+4*rcx+24, rsp+64+24, zmm13, zmm15, rsi+4*rcx+24, rsp+64+24

    NTT_DIT4_SHOUP     zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP     zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIT4_SHOUP_MEM zmm0, zmm8,  rsi+rcx, rsp+96, zmm1, zmm9,  rsi+rcx, rsp+96, zmm2, zmm10, rsi+rcx, rsp+96, zmm3, zmm11, rsi+rcx, rsp+96
    NTT_DIT4_SHOUP_MEM zmm4, zmm12, rsi+rcx, rsp+96, zmm5, zmm13, rsi+rcx, rsp+96, zmm6, zmm14, rsi+rcx, rsp+96, zmm7, zmm15, rsi+rcx, rsp+96

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7

    cmp  qword ptr [rsp + 48], 0
    je   .Lnttinv_r8_canon
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    jmp  .Lnttinv_r8_store
.Lnttinv_r8_canon:
    ZMM_FIX_NEG4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_FIX_NEG4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4   zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4   zmm12, zmm13, zmm14, zmm15

.Lnttinv_r8_store:
    NTT_STORE16_R8

    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r8_vec
    jmp  .Lnttinv_done

.Lnttinv_top_r4:
    cmp  r15, 2
    jb   .Lnttinv_top_r2
    mov  r14, r12
    shr  r14, 1                         // b0_local
    mov  rbx, r13
    shl  rbx, 3                         // s_bytes (s >= 16, multiple of 16)
    xor  r8d, r8d
.Lnttinv_r4_block:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r13
    mov  rax, [rsp + 40]
    imul rax, r14
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    cmp  r15, 2
    jne  .Lnttinv_r4_chk32
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_r4_chk32
    cmp  qword ptr [rsp + 48], 0
    jne  .Lnttinv_r4_sc_chk32
    cmp  r10, 32
    jb   .Lnttinv_r4_vec_canon
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm20, zmm26, zmm30
    vmovapd      [rsp + 64], zmm20
.p2align 4
.Lnttinv_r4_vec32_canon:
    NTT_LOAD16_R4
    vmovapd zmm31, [rsp + 64]
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    vpxorq  zmm31, zmm31, zmm31
    ZMM_CANON4   zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4   zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4   zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4   zmm12, zmm13, zmm14, zmm15
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_r4_vec32_canon
    vbroadcastsd zmm28, [rsp + 1064]
    jmp  .Lnttinv_r4_next

.Lnttinv_r4_chk32:
    cmp  r10, 32
    jb   .Lnttinv_r4_vec_prep
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm31, zmm26, zmm30
.p2align 4
.Lnttinv_r4_vec32:
    NTT_LOAD16_R4
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_r4_vec32
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    jmp  .Lnttinv_r4_next

.Lnttinv_r4_sc_chk32:
    cmp  r10, 32
    jb   .Lnttinv_r4_vec_sc_prep
    vmulpd       zmm20, zmm25, zmm30
    vmulpd       zmm21, zmm26, zmm30
    vmovapd      [rsp + 64],  zmm20
    vmovapd      [rsp + 128], zmm21
.p2align 4
.Lnttinv_r4_vec32_sc:
    NTT_LOAD16_R4
    vmovapd zmm28, [rsp + 64]
    vmovapd zmm31, [rsp + 128]
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_r4_vec32_sc
    jmp  .Lnttinv_r4_next

.Lnttinv_r4_vec_prep:
    vmulpd zmm14, zmm25, zmm30
    vmulpd zmm15, zmm26, zmm30
.p2align 4
.Lnttinv_r4_vec:
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + rbx + 0]
    vmovupd zmm3, [r9 + rbx + 64]
    vmovupd zmm4, [r11 + 0]
    vmovupd zmm5, [r11 + 64]
    vmovupd zmm6, [r11 + rbx + 0]
    vmovupd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm2, zmm25, zmm14, zmm1, zmm3, zmm25, zmm14, zmm4, zmm6, zmm26, zmm15, zmm5, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    vmovupd [r9 + 0],        zmm0
    vmovupd [r9 + 64],       zmm1
    vmovupd [r9 + rbx + 0],  zmm2
    vmovupd [r9 + rbx + 64], zmm3
    vmovupd [r11 + 0],       zmm4
    vmovupd [r11 + 64],      zmm5
    vmovupd [r11 + rbx + 0], zmm6
    vmovupd [r11 + rbx + 64], zmm7
    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r4_vec
    jmp  .Lnttinv_r4_next

.Lnttinv_r4_vec_canon:
    vmulpd zmm14, zmm25, zmm30
    vmulpd zmm15, zmm26, zmm30
.p2align 4
.Lnttinv_r4_vec_canon_lp:
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + rbx + 0]
    vmovupd zmm3, [r9 + rbx + 64]
    vmovupd zmm4, [r11 + 0]
    vmovupd zmm5, [r11 + 64]
    vmovupd zmm6, [r11 + rbx + 0]
    vmovupd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm2, zmm25, zmm14, zmm1, zmm3, zmm25, zmm14, zmm4, zmm6, zmm26, zmm15, zmm5, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4   zmm4, zmm5, zmm6, zmm7
    vmovupd [r9 + 0],        zmm0
    vmovupd [r9 + 64],       zmm1
    vmovupd [r9 + rbx + 0],  zmm2
    vmovupd [r9 + rbx + 64], zmm3
    vmovupd [r11 + 0],       zmm4
    vmovupd [r11 + 64],      zmm5
    vmovupd [r11 + rbx + 0], zmm6
    vmovupd [r11 + rbx + 64], zmm7
    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r4_vec_canon_lp
    jmp  .Lnttinv_r4_next

.Lnttinv_r4_vec_sc_prep:
    vmulpd zmm14, zmm25, zmm30
    vmulpd zmm15, zmm26, zmm30
.p2align 4
.Lnttinv_r4_vec_sc:
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm0, [r9 + 0]
    vmovupd zmm1, [r9 + 64]
    vmovupd zmm2, [r9 + rbx + 0]
    vmovupd zmm3, [r9 + rbx + 64]
    vmovupd zmm4, [r11 + 0]
    vmovupd zmm5, [r11 + 64]
    vmovupd zmm6, [r11 + rbx + 0]
    vmovupd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm2, zmm25, zmm14, zmm1, zmm3, zmm25, zmm14, zmm4, zmm6, zmm26, zmm15, zmm5, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 1120]{1to8}
    vmovupd [r9 + 0],        zmm0
    vmovupd [r9 + 64],       zmm1
    vmovupd [r9 + rbx + 0],  zmm2
    vmovupd [r9 + rbx + 64], zmm3
    vmovupd [r11 + 0],       zmm4
    vmovupd [r11 + 64],      zmm5
    vmovupd [r11 + rbx + 0], zmm6
    vmovupd [r11 + rbx + 64], zmm7
    lea  r9, [r9 + 128]
    sub  r10, 16
    jnz  .Lnttinv_r4_vec_sc

.Lnttinv_r4_next:
    inc  r8
    cmp  r8, r14
    jb   .Lnttinv_r4_block
    shl  r13, 2
    shr  r12, 2
    sub  r15, 2
    jnz  .Lnttinv_top_r2
    cmp  qword ptr [rsp + 24], 1
    jbe  .Lnttinv_done
    jmp  .Lnttinv_next_sub

.Lnttinv_top_r2:
    test r15, r15
    jz   .Lnttinv_next_sub
    mov  rbx, r13
    shl  rbx, 3
    xor  r8d, r8d
.Lnttinv_r2_block:
    mov  rax, [rsp + 40]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm27, zmm24, zmm30
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r13
    cmp  r10, 32
    jb   .Lnttinv_r2_vec8
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_r2_vec32
    cmp  qword ptr [rsp + 48], 0
    jne  .Lnttinv_r2_vec32_sc
    jmp  .Lnttinv_r2_vec32_canon

.p2align 4
.Lnttinv_r2_vec32:
    NTT_LOAD8_R2
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_r2_vec32
    jmp  .Lnttinv_r2_next

.p2align 4
.Lnttinv_r2_vec32_canon:
    NTT_LOAD8_R2
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4   zmm4, zmm5, zmm6, zmm7
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_r2_vec32_canon
    jmp  .Lnttinv_r2_next

.p2align 4
.Lnttinv_r2_vec32_sc:
    NTT_LOAD8_R2
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 1120]{1to8}
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_r2_vec32_sc
    jmp  .Lnttinv_r2_next

.Lnttinv_r2_vec8:
    vmovupd zmm0, [r9]
    vmovupd zmm1, [r9 + rbx]
    NTT_DIT1_LAZY zmm0, zmm1, zmm24
    ZMM_RED2_SIGNED zmm0, zmm1
    vmovupd [r9], zmm0
    vmovupd [r9 + rbx], zmm1
    lea  r9, [r9 + 64]
    sub  r10, 8
    jnz  .Lnttinv_r2_vec8

.Lnttinv_r2_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttinv_r2_block
    cmp  qword ptr [rsp + 24], 1
    ja   .Lnttinv_next_sub
    cmp  r13, 32
    jae  .Lnttinv_done

.Lnttinv_next_sub:
    mov  rax, [rsp + 32]
    inc  rax
    cmp  rax, [rsp + 1056]
    jb   .Lnttinv_cont_sub
    cmp  qword ptr [rsp + 1048], 0
    je   .Lnttinv_subs_done
    // L2-hot DIT passes on the l2_sub block just produced!
    mov  rax, [rsp + 1040]              // l2_idx
    mov  rcx, [rsp + 1048]              // num_l2
    add  rcx, rax
    mov  [rsp + 1024], rcx              // tw_root_blk = num_l2 + l2_idx
    mov  qword ptr [rsp + 1032], 1      // is_l2_local = 1
    mov  qword ptr [rsp + 40], 0        // need_scale = 0 during L2 local stages
    mov  rdi, rax
    imul rdi, [rsp + 1088]
    shl  rdi, 3                         // l2_idx * l2_sub * 8
    add  rdi, [rsp + 0]                 // l2_buf
    xor  ecx, ecx
    mov  r15, [rsp + 1104]              // stages_per_l2 = k2 - k1
    mov  r13, [rsp + 1072]              // s = l1_sub
    mov  r12, [rsp + 1112]
    shr  r12, 1                         // b_blocks = subs_per_l2 / 2
    jmp  .Lnttinv_above_r4
.Lnttinv_cont_sub:
    mov  [rsp + 32], rax
    mov  rcx, [rsp + 1128]
    test rcx, rcx
    jz   .Lnttinv_sub_loop
    mov  rsi, rcx
    vpxorq zmm31, zmm31, zmm31
    jmp  .Lnttfwd_sub_loop

.Lnttinv_subs_done:
    mov  rdi, [rsp + 0]                 // orig_buf
    mov  rdx, [rsp + 8]                 // orig_n
    cmp  qword ptr [rsp + 24], 1
    jbe  .Lnttinv_scale_check

    // 2. Top DIT passes above sub_n = l1_sub (4-stream Radix-4 / 2-stream Radix-2 + fused final scale!)
    mov  qword ptr [rsp + 1024], 1      // tw_root_blk = 1
    mov  qword ptr [rsp + 1032], 0      // is_l2_local = 0
    mov  rcx, [rsp + 48]
    mov  [rsp + 40], rcx                // need_scale

    tzcnt r15, rdx
    mov  rcx, [rsp + 1080]              // k1
    sub  r15, rcx                       // rem_stages above l1_sub
    mov  r13, [rsp + 1072]              // s = l1_sub (multiple of 32)
    inc  ecx
    mov  r12, rdx
    shr  r12, cl                        // b_blocks = orig_n / (2 * l1_sub)
    xor  ecx, ecx                       // ecx = 0 when inputs are <= 0.501p, 1 when <= 1.002p

    // Strictly 4-stream Radix-4 / 2-stream Radix-2 above s = 2048 (<= 8 ways across 2 SMT threads <= 12-way L1d)
.Lnttinv_above_r4:
    cmp  r15, 2
    jb   .Lnttinv_above_r4_done_chk
    mov  r14, r12
    shr  r14, 1                         // b0_local
    mov  rbx, r13
    shl  rbx, 3                         // s_bytes
    xor  r8d, r8d
.Lnttinv_above_r4_blk:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r13
    mov  rax, [rsp + 1024]
    imul rax, r14
    add  rax, r8
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttinv_above_r4_gen
    add  rax, rax
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttinv_above_r4_gen_from2
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm26, zmm30
    cmp  r15, 2
    jne  .Lnttinv_above_r4_w1_not_fin
    cmp  qword ptr [rsp + 1032], 0
    jne  .Lnttinv_above_r4_w1_not_fin
    cmp  qword ptr [rsp + 40], 0
    jne  .Lnttinv_above_r4_vec_w1_sc
    jmp  .Lnttinv_above_r4_vec_w1_canon
.Lnttinv_above_r4_w1_not_fin:
    test ecx, ecx
    jnz  .Lnttinv_above_r4_vec_w1
    cmp  r15, 3
    jne  .Lnttinv_above_r4_vec_w1_r1
    cmp  qword ptr [rsp + 1032], 0
    je   .Lnttinv_above_r4_vec_w1_r0
    jmp  .Lnttinv_above_r4_vec_w1_r1

.p2align 4
.Lnttinv_above_r4_vec_w1_r0:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIT4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_w1_r0
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_w1_r1:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIT4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm8,  zmm9
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm12, zmm13
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_w1_r1
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_w1:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIT4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_w1
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_w1_sc:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIT4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_w1_sc
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_w1_canon:
    NTT_LOAD16_R4
    NTT_BFY4_W1    zmm0, zmm2,  zmm1, zmm3,  zmm8,  zmm10, zmm9,  zmm11
    NTT_DIT4_SHOUP zmm4, zmm6,  zmm26, zmm27, zmm5, zmm7,  zmm26, zmm27, zmm12, zmm14, zmm26, zmm27, zmm13, zmm15, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2,  zmm6,  zmm3,  zmm7
    NTT_BFY4_W1    zmm8, zmm12, zmm9, zmm13, zmm10, zmm14, zmm11, zmm15
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15
    ZMM_CANON8_NEG
    vcmppd k1, zmm8,  zmm31, 1
    vcmppd k2, zmm9,  zmm31, 1
    vcmppd k3, zmm10, zmm31, 1
    vcmppd k4, zmm11, zmm31, 1
    vaddpd zmm8  {k1}, zmm8,  zmm29
    vaddpd zmm9  {k2}, zmm9,  zmm29
    vaddpd zmm10 {k3}, zmm10, zmm29
    vaddpd zmm11 {k4}, zmm11, zmm29
    vcmppd k1, zmm12, zmm31, 1
    vcmppd k2, zmm13, zmm31, 1
    vcmppd k3, zmm14, zmm31, 1
    vcmppd k4, zmm15, zmm31, 1
    vaddpd zmm12 {k1}, zmm12, zmm29
    vaddpd zmm13 {k2}, zmm13, zmm29
    vaddpd zmm14 {k3}, zmm14, zmm29
    vaddpd zmm15 {k4}, zmm15, zmm29
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_w1_canon
    jmp  .Lnttinv_above_r4_next

.Lnttinv_above_r4_gen_from2:
    shr  rax, 1
.Lnttinv_above_r4_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    cmp  r15, 2
    jne  .Lnttinv_above_r4_not_fin
    cmp  qword ptr [rsp + 1032], 0
    je   .Lnttinv_above_r4_final_chk
.Lnttinv_above_r4_not_fin:
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm31, zmm26, zmm30
    test ecx, ecx
    jnz  .Lnttinv_above_r4_vec
    cmp  r15, 3
    je   .Lnttinv_above_r4_vec_r0
    jmp  .Lnttinv_above_r4_vec_r1
.Lnttinv_above_r4_final_chk:
    cmp  qword ptr [rsp + 40], 0
    jne  .Lnttinv_above_r4_sc_prep
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm20, zmm26, zmm30
    vmovapd      [rsp + 64], zmm20
    jmp  .Lnttinv_above_r4_vec_canon
.Lnttinv_above_r4_sc_prep:
    vmulpd       zmm20, zmm25, zmm30
    vmulpd       zmm21, zmm26, zmm30
    vmovapd      [rsp + 64],  zmm20
    vmovapd      [rsp + 128], zmm21
    jmp  .Lnttinv_above_r4_vec_sc

.p2align 4
.Lnttinv_above_r4_vec_r0:
    NTT_LOAD16_R4
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_r0
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_r1:
    NTT_LOAD16_R4
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm8,  zmm9
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_r1
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec:
    NTT_LOAD16_R4
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_canon:
    NTT_LOAD16_R4
    vmovapd zmm31, [rsp + 64]
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    vpxorq  zmm31, zmm31, zmm31
    ZMM_CANON4   zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4   zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4   zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4   zmm12, zmm13, zmm14, zmm15
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_canon
    vbroadcastsd zmm28, [rsp + 1064]
    jmp  .Lnttinv_above_r4_next

.p2align 4
.Lnttinv_above_r4_vec_sc:
    NTT_LOAD16_R4
    vmovapd zmm28, [rsp + 64]
    vmovapd zmm31, [rsp + 128]
    NTT_DIT4_SHOUP zmm0, zmm2,  zmm25, zmm28, zmm1, zmm3,  zmm25, zmm28, zmm4,  zmm6,  zmm26, zmm31, zmm5,  zmm7,  zmm26, zmm31
    NTT_DIT4_SHOUP zmm8, zmm10, zmm25, zmm28, zmm9, zmm11, zmm25, zmm28, zmm12, zmm14, zmm26, zmm31, zmm13, zmm15, zmm26, zmm31
    NTT_DIT4_SHOUP zmm0, zmm4,  zmm24, zmm27, zmm1, zmm5,  zmm24, zmm27, zmm2,  zmm6,  zmm24, zmm27, zmm3,  zmm7,  zmm24, zmm27
    NTT_DIT4_SHOUP zmm8, zmm12, zmm24, zmm27, zmm9, zmm13, zmm24, zmm27, zmm10, zmm14, zmm24, zmm27, zmm11, zmm15, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    vbroadcastsd zmm28, [rsp + 1064]
    vpxorq       zmm31, zmm31, zmm31
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 1120]{1to8}
    NTT_STORE16_R4
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r4_vec_sc

.Lnttinv_above_r4_next:
    inc  r8
    cmp  r8, r14
    jb   .Lnttinv_above_r4_blk
    xor  ecx, 1
    shl  r13, 2
    shr  r12, 2
    sub  r15, 2
    jmp  .Lnttinv_above_r4

.Lnttinv_above_r4_done_chk:
    test r15, r15
    jnz  .Lnttinv_above_r2

.Lnttinv_above_l2_chk:
    cmp  qword ptr [rsp + 1032], 0
    je   .Lnttinv_done
    mov  rax, [rsp + 1040]
    inc  rax
    cmp  rax, [rsp + 1048]
    jae  .Lnttinv_l2_all_done
    mov  [rsp + 1040], rax
    mov  rcx, [rsp + 1128]
    test rcx, rcx
    jz   1f
    mov  rsi, rcx
    vpxorq zmm31, zmm31, zmm31
    jmp  .Lnttfwd_l2_blk_start
1:
    imul rax, [rsp + 1112]
    mov  [rsp + 32], rax                // sub_idx = l2_idx * subs_per_l2
    add  rax, [rsp + 1112]
    mov  [rsp + 1056], rax              // sub_end = (l2_idx + 1) * subs_per_l2
    jmp  .Lnttinv_sub_loop

.Lnttinv_l2_all_done:
    mov  qword ptr [rsp + 1032], 0      // is_l2_local = 0
    mov  qword ptr [rsp + 1024], 1      // tw_root_blk = 1
    mov  rdi, [rsp + 0]                 // orig_buf
    mov  rdx, [rsp + 8]                 // orig_n
    mov  rcx, [rsp + 48]
    mov  [rsp + 40], rcx                // need_scale
    tzcnt r15, rdx
    mov  rcx, [rsp + 1096]              // k2
    sub  r15, rcx                       // stages above l2_sub
    mov  r13, [rsp + 1088]              // s = l2_sub
    inc  ecx
    mov  r12, rdx
    shr  r12, cl                        // b_blocks = orig_n / (2 * l2_sub)
    xor  ecx, ecx
    test dword ptr [rsp + 1104], 3
    setnz cl                            // 0 only when k2-k1 is a multiple of 4 (<= 0.501p), else 1
    jmp  .Lnttinv_above_r4

.Lnttinv_above_r2:
    test r15, r15
    jz   .Lnttinv_above_l2_chk
    mov  rbx, r13
    shl  rbx, 3                         // s >= 64, multiple of 32
    xor  r8d, r8d
.Lnttinv_above_r2_blk:
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    lea  r9,  [rdi + rax]
    mov  r10, r13
    mov  rax, [rsp + 1024]
    imul rax, r12
    add  rax, r8
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttinv_above_r2_gen
    cmp  qword ptr [rsp + 40], 0
    jne  .Lnttinv_above_r2_vec_w1_sc
.p2align 4
.Lnttinv_above_r2_vec_w1:
    NTT_LOAD8_R2
    NTT_BFY4_W1 zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4 zmm4, zmm5, zmm6, zmm7
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r2_vec_w1
    jmp  .Lnttinv_above_r2_next

.p2align 4
.Lnttinv_above_r2_vec_w1_sc:
    NTT_LOAD8_R2
    NTT_BFY4_W1 zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 1120]{1to8}
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r2_vec_w1_sc
    jmp  .Lnttinv_above_r2_next

.Lnttinv_above_r2_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm27, zmm24, zmm30
    cmp  qword ptr [rsp + 40], 0
    jne  .Lnttinv_above_r2_vec_sc
.p2align 4
.Lnttinv_above_r2_vec:
    NTT_LOAD8_R2
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4   zmm4, zmm5, zmm6, zmm7
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r2_vec
    jmp  .Lnttinv_above_r2_next

.p2align 4
.Lnttinv_above_r2_vec_sc:
    NTT_LOAD8_R2
    NTT_DIT4_SHOUP zmm0, zmm4, zmm24, zmm27, zmm1, zmm5, zmm24, zmm27, zmm2, zmm6, zmm24, zmm27, zmm3, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 1120]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 1120]{1to8}
    NTT_STORE8_R2
    lea  r9, [r9 + 256]
    sub  r10, 32
    jnz  .Lnttinv_above_r2_vec_sc

.Lnttinv_above_r2_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttinv_above_r2_blk
    jmp  .Lnttinv_above_l2_chk

    // Small power-of-two fallback for n in {2, 4, 8}
.Lnttinv_small:
    mov  r9,  1                         // m = 1
.Lnttinv_sm_stage:
    mov  r8,  rdx
    tzcnt rcx, r9
    inc  ecx
    shr  r8,  cl                        // b_blocks = n / (2 * m)
    xor  r10d, r10d                     // j = 0
.Lnttinv_sm_block:
    lea  rax, [r8 + r10]
    vmovsd xmm6, [rsi + 8*rax]          // w_inv
    mov  r11, r10
    imul r11, r9
    add  r11, r11
    xor  r12d, r12d                     // i = 0
.Lnttinv_sm_bfy:
    lea  rax, [r11 + r12]
    lea  rbx, [rax + r9]
    vmovsd xmm0, [rdi + 8*rax]          // u
    vmovsd xmm1, [rdi + 8*rbx]          // v
    vaddsd xmm2, xmm0, xmm1
    vsubsd xmm1, xmm0, xmm1
    vcmpsd k1, xmm2, xmm29, 13
    vcmpsd k2, xmm1, xmm31, 1
    vsubsd xmm2 {k1}, xmm2, xmm29
    vaddsd xmm1 {k2}, xmm1, xmm29
    vmovsd [rdi + 8*rax], xmm2
    vmulsd xmm2, xmm1, xmm6
    vmulsd xmm3, xmm2, xmm30
    vfmsub213sd xmm1, xmm6, xmm2
    vrndscalesd xmm3, xmm3, xmm3, 8
    vfnmadd231sd xmm2, xmm3, xmm29
    vaddsd xmm1, xmm2, xmm1
    vcmpsd k1, xmm1, xmm31, 1
    vaddsd xmm1 {k1}, xmm1, xmm29
    vmovsd [rdi + 8*rbx], xmm1
    inc  r12
    cmp  r12, r9
    jb   .Lnttinv_sm_bfy
    inc  r10
    cmp  r10, r8
    jb   .Lnttinv_sm_block
    shl  r9, 1
    cmp  r9, rdx
    jb   .Lnttinv_sm_stage

.Lnttinv_scale_check:
    cmp  qword ptr [rsp + 48], 0
    jne  .Lnttinv_do_scale
    cmp  rdx, 16
    jb   .Lnttinv_done
    mov  rcx, rdx
.Lnttinv_canon16:
    vmovupd zmm0, [rdi + 0]
    vmovupd zmm1, [rdi + 64]
    vcmppd  k1, zmm0, zmm31, 1
    vcmppd  k2, zmm1, zmm31, 1
    vaddpd  zmm0 {k1}, zmm0, zmm29
    vaddpd  zmm1 {k2}, zmm1, zmm29
    vmovupd [rdi + 0],  zmm0
    vmovupd [rdi + 64], zmm1
    lea  rdi, [rdi + 128]
    sub  rcx, 16
    jnz  .Lnttinv_canon16
    jmp  .Lnttinv_done

.Lnttinv_do_scale:
    mov  rcx, rdx                       // n
    cmp  rcx, 32
    jb   .Lnttinv_scale8_check
    vbroadcastsd zmm15, [rsp + 1120]
.p2align 4
.Lnttinv_scale32:
    vmovupd zmm0, [rdi + 0]
    vmovupd zmm1, [rdi + 64]
    vmovupd zmm2, [rdi + 128]
    vmovupd zmm3, [rdi + 192]
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, zmm15
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    lea  rdi, [rdi + 256]
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lnttinv_scale32

.Lnttinv_scale8_check:
    cmp  rcx, 8
    jb   .Lnttinv_scale_tail
.Lnttinv_scale8:
    vmovupd zmm0, [rdi]
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [rdi], zmm0
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lnttinv_scale8

.Lnttinv_scale_tail:
    test rcx, rcx
    jz   .Lnttinv_done
    mov  eax, 0xFF
    bzhi eax, eax, ecx
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [rdi]
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [rdi] {k5}, zmm0

.Lnttinv_done:
    VEC_LEAVE

// [15] ntt_fwd_cols(buf: rdi, twiddles: rsi, cfg: rdx /* *const NttColsCfg */, prime: rcx)
// Full 8-column strips gather <= l2_sub_rows rows ONCE into contiguous 64B-aligned scratch buffer,
// running all top and l1_sub_rows sub-strip passes in-place and scattering ONCE!
LOCAL_FN supi_k_ntt_fwd_cols
    VEC_ENTER 320
    mov  r8,  [rdx + 0]                 // rows
    mov  r9,  [rdx + 8]                 // cols
    cmp  r8,  1
    jbe  .Lnttfwdcols_done
    test r9,  r9
    jz   .Lnttfwdcols_done
    cmp  r8,  16
    je   .Lnttfwdcols_r16_entry
    cmp  r9,  8
    jb   .Lnttfwdcols_stk_ok

    mov  r10, [rdx + 16]                // raw l1_sub_rows
    mov  r11, [rdx + 24]                // raw l2_sub_rows
    mov  rbx, [rdx + 32]                // scratch ptr (64B-aligned, or null for stack fallback)
    mov  r14, rcx                       // preserve prime ptr
    test rbx, rbx
    jnz  .Lnttfwdcols_norm_l1
    mov  eax, 4096
    cmp  r10, rax
    cmova r10, rax
    cmp  r11, rax
    cmova r11, rax
.Lnttfwdcols_norm_l1:
    cmp  r10, r8
    jb   .Lnttfwdcols_l1_lt_rows
    mov  r10, r8
    tzcnt r12, r8
    mov  r11, r8
    jmp  .Lnttfwdcols_choose_buf
.Lnttfwdcols_l1_lt_rows:
    mov  eax, 16
    cmp  r10, 16
    cmovb r10, rax
    lzcnt rax, r10
    mov  r12d, 63
    sub  r12d, eax                      // k1 = log2(l1_sub_rows) >= 4
    mov  eax, 1
    mov  ecx, r12d
    shl  rax, cl
    mov  r10, rax                       // l1_sub_rows = 2^k1
    // Align log2(rows) - k1 even for any k1 > 4 so above-L1 uses pure Radix-4 passes (no R2).
    cmp  r12d, 4
    jbe  .Lnttfwdcols_keep_k1
    tzcnt rax, r8
    xor  eax, r12d
    test eax, 1
    jz   .Lnttfwdcols_keep_k1
    dec  r12d
    shr  r10, 1
.Lnttfwdcols_keep_k1:
    cmp  r11, r8
    jb   .Lnttfwdcols_norm_l2
    mov  r11, r8
    jmp  .Lnttfwdcols_choose_buf
.Lnttfwdcols_norm_l2:
    cmp  r11, r10
    cmovb r11, r10
    lzcnt rax, r11
    mov  ecx, 63
    sub  ecx, eax
    mov  eax, 1
    shl  rax, cl
    mov  r11, rax                       // l2_sub_rows = 2^k2 >= l1_sub_rows
.Lnttfwdcols_choose_buf:
    mov  rcx, r14                       // restore prime ptr
    test rbx, rbx
    jnz  .Lnttfwdcols_save_cfg
    mov  rax, r8
    cmp  r8,  r11
    cmova rax, r10                      // strip_rows = (rows <= l2_sub_rows ? rows : l1_sub_rows)
    shl  rax, 6                         // strip_bytes = strip_rows * 64
.Lnttfwdcols_probe:
    cmp  rax, 4096
    jbe  .Lnttfwdcols_probe_tail
    sub  rsp, 4096
    mov  qword ptr [rsp], 0
    sub  rax, 4096
    jmp  .Lnttfwdcols_probe
.Lnttfwdcols_probe_tail:
    sub  rsp, rax
    and  rsp, -64
    mov  qword ptr [rsp], 0
    lea  rbx, [rsp + 320]
.Lnttfwdcols_save_cfg:
    mov  [rsp + 256], r10               // l1_sub_rows
    mov  [rsp + 264], r12               // k1
    mov  [rsp + 272], r11               // l2_sub_rows
    mov  [rsp + 280], rbx               // strip_buf_base
.Lnttfwdcols_stk_ok:

    vbroadcastsd zmm29, [rcx + 0]       // p
    vbroadcastsd zmm30, [rcx + 8]       // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0

    mov  [rsp + 0],  r8                 // rows
    mov  [rsp + 8],  r9                 // cols
    mov  rax, r9
    shl  rax, 3
    mov  [rsp + 16], rax                // row_stride_bytes = cols * 8
    xor  eax, eax
    mov  [rsp + 24], rax                // col_offset = 0

.Lnttfwdcols_strip_loop:
    mov  rcx, [rsp + 24]                // col_offset
    mov  r9,  [rsp + 8]                 // cols
    sub  r9,  rcx                       // rem_cols
    jz   .Lnttfwdcols_done
    lea  r15, [rdi + 8*rcx]             // strip_base_ptr = &buf[col_offset]
    mov  [rsp + 32], r15
    cmp  r9,  8
    jb   .Lnttfwdcols_masked_strip

    // Full 8-column unmasked strip
    mov  r8,  [rsp + 0]                 // rows
    cmp  r8,  [rsp + 256]
    ja   .Lnttfwdcols_above_l1
    mov  qword ptr [rsp + 112], 0       // full_buf_mode = 0
    mov  [rsp + 64], r8                 // sub_rows = rows
    mov  qword ptr [rsp + 72], 1        // num_subs = 1
    jmp  .Lnttfwdcols_sub_init

.Lnttfwdcols_above_l1:
    cmp  r8,  [rsp + 272]
    ja   .Lnttfwdcols_above_strided
    mov  qword ptr [rsp + 112], 1       // full_buf_mode = 1 (first ab pass gathers tile -> scratch!)
    mov  rax, [rsp + 32]
    mov  [rsp + 128], rax               // ab_src_base = strip_base_ptr
    mov  rax, [rsp + 16]
    mov  [rsp + 136], rax               // ab_src_stride = row_stride_bytes
    mov  r9,  [rsp + 280]
    mov  [rsp + 120], r9                // ab_dst_base = strip_buf_base
    mov  qword ptr [rsp + 56], 64       // ab_dst_stride = 64
    jmp  .Lnttfwdcols_ab_start

.Lnttfwdcols_above_strided:
    mov  qword ptr [rsp + 112], 0       // full_buf_mode = 0
    mov  rax, [rsp + 32]
    mov  [rsp + 128], rax               // ab_src_base = strip_base_ptr
    mov  [rsp + 120], rax               // ab_dst_base = strip_base_ptr
    mov  rax, [rsp + 16]
    mov  [rsp + 136], rax               // ab_src_stride = row_stride_bytes
    mov  [rsp + 56],  rax               // ab_dst_stride = row_stride_bytes

.Lnttfwdcols_ab_start:
    tzcnt r14, r8
    sub  r14, [rsp + 264]               // stages above l1_sub_rows
    mov  qword ptr [rsp + 288], 0       // lazy_stages = 0
    mov  r12, 1                         // b_blocks = 1
    mov  r13, r8
    shr  r13, 1                         // m_rows = rows / 2

.Lnttfwdcols_ab_r4:
    cmp  r14, 2
    jb   .Lnttfwdcols_ab_r2
    mov  rax, [rsp + 288]               // lazy_stages since last reduction
    add  rax, 2
    mov  ecx, 1
    lea  rdx, [r14 - 2]
    test rdx, rdx
    jz   .Lnttfwdcols_ab_r4_chk4
    mov  r9d, 2
    cmp  rdx, 2
    cmova rdx, r9
    add  rdx, rax
    cmp  rdx, 4
    ja   .Lnttfwdcols_ab_r4_set_red
    xor  ecx, ecx
    mov  [rsp + 288], rax
    jmp  .Lnttfwdcols_ab_r4_save_red
.Lnttfwdcols_ab_r4_chk4:
    cmp  rax, 4
    ja   .Lnttfwdcols_ab_r4_set_red
    xor  ecx, ecx
    mov  [rsp + 288], rax
    jmp  .Lnttfwdcols_ab_r4_save_red
.Lnttfwdcols_ab_r4_set_red:
    mov  qword ptr [rsp + 288], 0
.Lnttfwdcols_ab_r4_save_red:
    mov  [rsp + 296], rcx               // do_reduce (0 or 1)
    mov  rdx, [rsp + 136]               // ab_src_stride
    mov  rbx, r13
    shr  rbx, 1                         // s_rows = m_rows / 2 (>= 256, even)
    mov  [rsp + 40], rbx
    mov  rax, rbx
    imul rax, [rsp + 56]                // dst_sub_stride = s_rows * ab_dst_stride
    mov  [rsp + 48], rax
    imul rbx, rdx                       // src_sub_stride = s_rows * ab_src_stride
    xor  r8d, r8d
.Lnttfwdcols_ab_r4_blk:
    mov  rax, r8
    shl  rax, 2
    mov  rcx, rax
    imul rax, rbx
    mov  r9,  [rsp + 128]
    add  r9,  rax                       // src_ptr
    imul rcx, [rsp + 48]
    mov  r15, [rsp + 120]
    add  r15, rcx                       // dst_ptr
    mov  r10, [rsp + 40]
    lea  rax, [r12 + r8]
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttfwdcols_ab_r4_gen
    add  rax, rax
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttfwdcols_ab_r4_gen_from2
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm26, zmm30
.p2align 4
.Lnttfwdcols_ab_r4_row_w1:
    NTT_COLS_R4_LOAD8
    NTT_BFY4_W1    zmm0, zmm2, zmm1, zmm3, zmm4, zmm6, zmm5, zmm7
    NTT_BFY2_W1    zmm0, zmm1, zmm4, zmm5
    NTT_DIF2_SHOUP zmm2, zmm3, zmm26, zmm27, zmm6, zmm7, zmm26, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    NTT_COLS_R4_STORE8
    sub  r10, 2
    jnz  .Lnttfwdcols_ab_r4_row_w1
    jmp  .Lnttfwdcols_ab_r4_next

.Lnttfwdcols_ab_r4_gen_from2:
    shr  rax, 1
.Lnttfwdcols_ab_r4_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm28, zmm25, zmm30
    vmulpd       zmm31, zmm26, zmm30
.p2align 4
.Lnttfwdcols_ab_r4_row:
    NTT_COLS_R4_LOAD8
    NTT_DIF4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm1, zmm25, zmm28, zmm2, zmm3, zmm26, zmm31, zmm4, zmm5, zmm25, zmm28, zmm6, zmm7, zmm26, zmm31
    cmp  qword ptr [rsp + 296], 0
    je   .Lnttfwdcols_ab_r4_store
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
.Lnttfwdcols_ab_r4_store:
    NTT_COLS_R4_STORE8
    sub  r10, 2
    jnz  .Lnttfwdcols_ab_r4_row
.Lnttfwdcols_ab_r4_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_ab_r4_blk
    mov  rax, [rsp + 120]
    mov  [rsp + 128], rax               // subsequent ab passes run in-place on dst
    mov  rax, [rsp + 56]
    mov  [rsp + 136], rax
    shl  r12, 2
    shr  r13, 2
    sub  r14, 2
    jmp  .Lnttfwdcols_ab_r4

.Lnttfwdcols_ab_r2:
    test r14, r14
    jz   .Lnttfwdcols_ab_done
    mov  rdx, [rsp + 136]               // ab_src_stride
    mov  rbx, r13                       // r13 == 256 (multiple of 4)
    mov  rax, rbx
    imul rax, [rsp + 56]
    mov  [rsp + 48], rax                // dst_sub_stride
    imul rbx, rdx                       // src_sub_stride
    xor  r8d, r8d
.Lnttfwdcols_ab_r2_blk:
    mov  rax, r8
    add  rax, rax
    mov  rcx, rax
    imul rax, rbx
    mov  r9,  [rsp + 128]
    add  r9,  rax                       // src_ptr
    imul rcx, [rsp + 48]
    mov  r15, [rsp + 120]
    add  r15, rcx                       // dst_ptr
    mov  r10, r13
    lea  rax, [r12 + r8]
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttfwdcols_ab_r2_gen
.p2align 4
.Lnttfwdcols_ab_r2_row_w1:
    NTT_COLS_R2_LOAD8
    NTT_BFY4_W1 zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    NTT_COLS_R2_STORE8
    sub  r10, 4
    jnz  .Lnttfwdcols_ab_r2_row_w1
    jmp  .Lnttfwdcols_ab_r2_next

.Lnttfwdcols_ab_r2_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm27, zmm24, zmm30
.p2align 4
.Lnttfwdcols_ab_r2_row:
    NTT_COLS_R2_LOAD8
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm27, zmm2, zmm3, zmm24, zmm27, zmm4, zmm5, zmm24, zmm27, zmm6, zmm7, zmm24, zmm27
    cmp  qword ptr [rsp + 288], 3
    jbe  .Lnttfwdcols_ab_r2_store
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
.Lnttfwdcols_ab_r2_store:
    NTT_COLS_R2_STORE8
    sub  r10, 4
    jnz  .Lnttfwdcols_ab_r2_row
.Lnttfwdcols_ab_r2_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_ab_r2_blk

.Lnttfwdcols_ab_done:
    mov  rcx, [rsp + 256]
    mov  [rsp + 64], rcx                // sub_rows = l1_sub_rows
    mov  rcx, [rsp + 264]               // k1
    mov  rax, [rsp + 0]
    shr  rax, cl
    mov  [rsp + 72], rax                // num_subs = rows / l1_sub_rows

.Lnttfwdcols_sub_init:
    xor  eax, eax
    mov  [rsp + 80], rax                // sub_idx = 0

.Lnttfwdcols_sub_loop:
    mov  rax, [rsp + 80]                // sub_idx
    mov  rcx, [rsp + 72]                // num_subs
    add  rcx, rax
    mov  [rsp + 88], rcx                // tw_root = num_subs + sub_idx
    mov  r8,  [rsp + 64]                // sub_rows
    mov  rdx, [rsp + 16]                // row_stride_bytes
    mov  rcx, rax
    imul rcx, r8
    imul rcx, rdx
    add  rcx, [rsp + 32]
    mov  [rsp + 104], rcx               // sub_strip_ptr (scattered directly from hot L1d!)
    mov  qword ptr [rsp + 96], 0        // fuse_gath16 = 0
    cmp  qword ptr [rsp + 112], 0
    je   .Lnttfwdcols_sub_gath
    imul rax, r8                        // sub_idx * sub_rows
    shl  rax, 6                         // * 64
    add  rax, [rsp + 280]
    mov  [rsp + 120], rax               // sub_stk_base
    jmp  .Lnttfwdcols_gath_done

.Lnttfwdcols_sub_gath:
    mov  r11, rcx                       // sub_strip_ptr
    mov  r9,  [rsp + 280]               // strip_buf_base
    mov  [rsp + 120], r9                // sub_stk_base
    cmp  r8,  32
    jb   .Lnttfwdcols_do_gath
    mov  rax, r8
    shr  rax, 4                         // s_rows = sub_rows / 16
    imul rax, rdx                       // src_sub_stride = s_rows * row_stride_bytes
    test eax, 4095
    jz   .Lnttfwdcols_do_gath           // keep gath4 when 16 legs alias one 4 KiB L1d set (R=256, C=32)
    mov  qword ptr [rsp + 96], 1        // Pass 1 l1_r16 gathers directly from tile -> stk!
    mov  [rsp + 128], rax               // src_sub_stride
    mov  [rsp + 136], r11               // cur_src_ptr
    jmp  .Lnttfwdcols_gath_done

.Lnttfwdcols_do_gath:
    mov  rcx, r8
    cmp  rcx, 4
    jb   .Lnttfwdcols_gath2
.p2align 4
.Lnttfwdcols_gath4:
    vmovupd zmm0, [r11]
    vmovupd zmm1, [r11 + rdx]
    lea  r11, [r11 + 2*rdx]
    vmovupd zmm2, [r11]
    vmovupd zmm3, [r11 + rdx]
    lea  r11, [r11 + 2*rdx]
    vmovapd [r9 + 0],   zmm0
    vmovapd [r9 + 64],  zmm1
    vmovapd [r9 + 128], zmm2
    vmovapd [r9 + 192], zmm3
    add  r9,  256
    sub  rcx, 4
    jnz  .Lnttfwdcols_gath4
    jmp  .Lnttfwdcols_gath_done
.Lnttfwdcols_gath2:
    vmovupd zmm0, [r11]
    vmovupd zmm1, [r11 + rdx]
    vmovapd [r9 + 0],  zmm0
    vmovapd [r9 + 64], zmm1

.Lnttfwdcols_gath_done:
    tzcnt r14, r8                       // rem_stages = log2(sub_rows)
    mov  r12, 1                         // b_local = 1
    mov  r13, r8
    shr  r13, 1                         // m_rows = sub_rows / 2

.Lnttfwdcols_l1_r16_chk:
    test r14, r14
    jz   .Lnttfwdcols_next_sub
    cmp  r14, 4
    jb   .Lnttfwdcols_l1_rem
    mov  rbx, r13
    shr  rbx, 3                         // s_rows = m_rows / 8
    mov  [rsp + 40], rbx
    shl  rbx, 6                         // sub_stride_bytes = s_rows * 64
    xor  r8d, r8d
.Lnttfwdcols_l1_r16_blk:
    mov  [rsp + 48], r8
    mov  rcx, [rsp + 88]
    imul rcx, r12
    add  rcx, r8                        // tw_idx0 = tw_root * b_local + j_local
    shl  rcx, 3                         // 8 * tw_idx0
    vbroadcastsd zmm28, [rsi + rcx]
    vmulpd       zmm31, zmm28, zmm30

    mov  rax, r8
    shl  rax, 4
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, [rsp + 40]
    lea  rax, [rbx + 2*rbx]             // 3 * sub_stride_bytes
    cmp  rcx, 8
    jne  .Lnttfwdcols_l1_r16_prep_gen
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + rcx], r11
    jne  .Lnttfwdcols_l1_r16_prep_gen
    cmp  qword ptr [rsi + 2*rcx], r11
    jne  .Lnttfwdcols_l1_r16_prep_gen
    cmp  qword ptr [rsi + 4*rcx], r11
    jne  .Lnttfwdcols_l1_r16_prep_gen
    vbroadcastsd zmm28, [rsi + 2*rcx + 8]
    vmulpd       zmm31, zmm28, zmm30
    vmovupd      ymm20, [rsi + 4*rcx]
    vmovupd      zmm21, [rsi + 8*rcx]
    vmulpd       ymm20, ymm20, ymm30
    vmulpd       zmm21, zmm21, zmm30
    vmovapd      [rsp + 160], ymm20
    vmovapd      [rsp + 192], zmm21
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30

.p2align 4
.Lnttfwdcols_l1_r16_row_w1:
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttfwdcols_l1_r16_w1_gld
    vmovapd zmm0,  [r9]
    vmovapd zmm1,  [r9 + rbx]
    vmovapd zmm2,  [r9 + 2*rbx]
    vmovapd zmm3,  [r9 + rax]
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd zmm4,  [r11]
    vmovapd zmm5,  [r11 + rbx]
    vmovapd zmm6,  [r11 + 2*rbx]
    vmovapd zmm7,  [r11 + rax]
    vmovapd zmm8,  [r8]
    vmovapd zmm9,  [r8 + rbx]
    vmovapd zmm10, [r8 + 2*rbx]
    vmovapd zmm11, [r8 + rax]
    lea  r11, [r8 + 4*rbx]
    vmovapd zmm12, [r11]
    vmovapd zmm13, [r11 + rbx]
    vmovapd zmm14, [r11 + 2*rbx]
    vmovapd zmm15, [r11 + rax]
    jmp  .Lnttfwdcols_l1_r16_w1_bfy
.Lnttfwdcols_l1_r16_w1_gld:
    mov  r11, [rsp + 136]
    mov  rdx, [rsp + 128]
    lea  r8,  [rdx + 2*rdx]
    vmovupd zmm0,  [r11]
    vmovupd zmm1,  [r11 + rdx]
    vmovupd zmm2,  [r11 + 2*rdx]
    vmovupd zmm3,  [r11 + r8]
    lea  r11, [r11 + 4*rdx]
    vmovupd zmm4,  [r11]
    vmovupd zmm5,  [r11 + rdx]
    vmovupd zmm6,  [r11 + 2*rdx]
    vmovupd zmm7,  [r11 + r8]
    lea  r11, [r11 + 4*rdx]
    vmovupd zmm8,  [r11]
    vmovupd zmm9,  [r11 + rdx]
    vmovupd zmm10, [r11 + 2*rdx]
    vmovupd zmm11, [r11 + r8]
    lea  r11, [r11 + 4*rdx]
    vmovupd zmm12, [r11]
    vmovupd zmm13, [r11 + rdx]
    vmovupd zmm14, [r11 + 2*rdx]
    vmovupd zmm15, [r11 + r8]
    mov  r11, [rsp + 136]
    add  r11, [rsp + 16]
    mov  [rsp + 136], r11
.Lnttfwdcols_l1_r16_w1_bfy:

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2, zmm6,  zmm3, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3

    NTT_DIF4_SHOUP zmm8, zmm12, zmm28, zmm31, zmm9, zmm13, zmm28, zmm31, zmm10, zmm14, zmm28, zmm31, zmm11, zmm15, zmm28, zmm31

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIF2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+160+8, zmm5, zmm7, rsi+4*rcx+8, rsp+160+8
    NTT_DIF4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    NTT_DIF4_SHOUP_MEM zmm0, zmm1, rsi+8*rcx+0,  rsp+192+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+192+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+192+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+192+24
    NTT_DIF4_SHOUP_MEM zmm8, zmm9, rsi+8*rcx+32, rsp+192+32, zmm10, zmm11, rsi+8*rcx+40, rsp+192+40, zmm12, zmm13, rsi+8*rcx+48, rsp+192+48, zmm14, zmm15, rsi+8*rcx+56, rsp+192+56

    cmp  r14, 4
    je   .Lnttfwdcols_l1_r16_scat_out
    vmovapd [r9],         zmm0
    vmovapd [r9 + rbx],   zmm1
    vmovapd [r9 + 2*rbx], zmm2
    vmovapd [r9 + rax],   zmm3
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd [r11],         zmm4
    vmovapd [r11 + rbx],   zmm5
    vmovapd [r11 + 2*rbx], zmm6
    vmovapd [r11 + rax],   zmm7
    vmovapd [r8],          zmm8
    vmovapd [r8 + rbx],    zmm9
    vmovapd [r8 + 2*rbx],  zmm10
    vmovapd [r8 + rax],    zmm11
    lea  r11, [r8 + 4*rbx]
    vmovapd [r11],         zmm12
    vmovapd [r11 + rbx],   zmm13
    vmovapd [r11 + 2*rbx], zmm14
    vmovapd [r11 + rax],   zmm15

    add  r9, 64
    dec  r10
    jnz  .Lnttfwdcols_l1_r16_row_w1
    jmp  .Lnttfwdcols_l1_r16_blk_next

.Lnttfwdcols_l1_r16_prep_gen:
    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30
    vmovupd      ymm20, [rsi + 4*rcx]
    vmovupd      zmm21, [rsi + 8*rcx]
    vmulpd       ymm20, ymm20, ymm30
    vmulpd       zmm21, zmm21, zmm30
    vmovapd      [rsp + 160], ymm20
    vmovapd      [rsp + 192], zmm21

.p2align 4
.Lnttfwdcols_l1_r16_row:
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttfwdcols_l1_r16_gen_gld
    vmovapd zmm0,  [r9]
    vmovapd zmm1,  [r9 + rbx]
    vmovapd zmm2,  [r9 + 2*rbx]
    vmovapd zmm3,  [r9 + rax]
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd zmm4,  [r11]
    vmovapd zmm5,  [r11 + rbx]
    vmovapd zmm6,  [r11 + 2*rbx]
    vmovapd zmm7,  [r11 + rax]
    vmovapd zmm8,  [r8]
    vmovapd zmm9,  [r8 + rbx]
    vmovapd zmm10, [r8 + 2*rbx]
    vmovapd zmm11, [r8 + rax]
    lea  r11, [r8 + 4*rbx]
    vmovapd zmm12, [r11]
    vmovapd zmm13, [r11 + rbx]
    vmovapd zmm14, [r11 + 2*rbx]
    vmovapd zmm15, [r11 + rax]
    jmp  .Lnttfwdcols_l1_r16_gen_bfy
.Lnttfwdcols_l1_r16_gen_gld:
    mov  r11, [rsp + 136]
    mov  rdx, [rsp + 128]
    lea  r8,  [rdx + 2*rdx]
    vmovupd zmm0,  [r11]
    vmovupd zmm1,  [r11 + rdx]
    vmovupd zmm2,  [r11 + 2*rdx]
    vmovupd zmm3,  [r11 + r8]
    lea  r11, [r11 + 4*rdx]
    vmovupd zmm4,  [r11]
    vmovupd zmm5,  [r11 + rdx]
    vmovupd zmm6,  [r11 + 2*rdx]
    vmovupd zmm7,  [r11 + r8]
    lea  r11, [r11 + 4*rdx]
    vmovupd zmm8,  [r11]
    vmovupd zmm9,  [r11 + rdx]
    vmovupd zmm10, [r11 + 2*rdx]
    vmovupd zmm11, [r11 + r8]
    lea  r11, [r11 + 4*rdx]
    vmovupd zmm12, [r11]
    vmovupd zmm13, [r11 + rdx]
    vmovupd zmm14, [r11 + 2*rdx]
    vmovupd zmm15, [r11 + r8]
    mov  r11, [rsp + 136]
    add  r11, [rsp + 16]
    mov  [rsp + 136], r11
.Lnttfwdcols_l1_r16_gen_bfy:

    NTT_DIF4_SHOUP zmm0, zmm8,  zmm28, zmm31, zmm1, zmm9,  zmm28, zmm31, zmm2, zmm10, zmm28, zmm31, zmm3, zmm11, zmm28, zmm31
    NTT_DIF4_SHOUP zmm4, zmm12, zmm28, zmm31, zmm5, zmm13, zmm28, zmm31, zmm6, zmm14, zmm28, zmm31, zmm7, zmm15, zmm28, zmm31

    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIF4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIF4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+160+0,  zmm1,  zmm3,  rsi+4*rcx+0,  rsp+160+0,  zmm4,  zmm6,  rsi+4*rcx+8,  rsp+160+8,  zmm5,  zmm7,  rsi+4*rcx+8,  rsp+160+8
    NTT_DIF4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+160+16, zmm9,  zmm11, rsi+4*rcx+16, rsp+160+16, zmm12, zmm14, rsi+4*rcx+24, rsp+160+24, zmm13, zmm15, rsi+4*rcx+24, rsp+160+24

    NTT_DIF4_SHOUP_MEM zmm0, zmm1,  rsi+8*rcx+0,  rsp+192+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+192+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+192+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+192+24
    NTT_DIF4_SHOUP_MEM zmm8, zmm9,  rsi+8*rcx+32, rsp+192+32, zmm10, zmm11, rsi+8*rcx+40, rsp+192+40, zmm12, zmm13, rsi+8*rcx+48, rsp+192+48, zmm14, zmm15, rsi+8*rcx+56, rsp+192+56

    cmp  r14, 4
    je   .Lnttfwdcols_l1_r16_scat_out
    vmovapd [r9],         zmm0
    vmovapd [r9 + rbx],   zmm1
    vmovapd [r9 + 2*rbx], zmm2
    vmovapd [r9 + rax],   zmm3
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd [r11],         zmm4
    vmovapd [r11 + rbx],   zmm5
    vmovapd [r11 + 2*rbx], zmm6
    vmovapd [r11 + rax],   zmm7
    vmovapd [r8],          zmm8
    vmovapd [r8 + rbx],    zmm9
    vmovapd [r8 + 2*rbx],  zmm10
    vmovapd [r8 + rax],    zmm11
    lea  r11, [r8 + 4*rbx]
    vmovapd [r11],         zmm12
    vmovapd [r11 + rbx],   zmm13
    vmovapd [r11 + 2*rbx], zmm14
    vmovapd [r11 + rax],   zmm15

    add  r9, 64
    dec  r10
    jnz  .Lnttfwdcols_l1_r16_row
    jmp  .Lnttfwdcols_l1_r16_blk_next

.Lnttfwdcols_l1_r16_scat_out:
    vpxorq zmm31, zmm31, zmm31
    ZMM_CANON4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4 zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4 zmm12, zmm13, zmm14, zmm15
    mov  r8,  [rsp + 48]
    shl  r8,  4
    mov  rdx, [rsp + 16]
    imul r8,  rdx
    add  r8,  [rsp + 104]
    lea  rax, [rdx + 2*rdx]
    lea  r11, [4*rdx]
    vmovupd [r8],         zmm0
    vmovupd [r8 + rdx],   zmm1
    vmovupd [r8 + 2*rdx], zmm2
    vmovupd [r8 + rax],   zmm3
    add  r8,  r11
    vmovupd [r8],         zmm4
    vmovupd [r8 + rdx],   zmm5
    vmovupd [r8 + 2*rdx], zmm6
    vmovupd [r8 + rax],   zmm7
    add  r8,  r11
    vmovupd [r8],         zmm8
    vmovupd [r8 + rdx],   zmm9
    vmovupd [r8 + 2*rdx], zmm10
    vmovupd [r8 + rax],   zmm11
    add  r8,  r11
    vmovupd [r8],         zmm12
    vmovupd [r8 + rdx],   zmm13
    vmovupd [r8 + 2*rdx], zmm14
    vmovupd [r8 + rax],   zmm15

.Lnttfwdcols_l1_r16_blk_next:
    mov  r8, [rsp + 48]
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_l1_r16_blk
    mov  qword ptr [rsp + 96], 0
    shl  r12, 4
    shr  r13, 4
    sub  r14, 4
    jmp  .Lnttfwdcols_l1_r16_chk

.Lnttfwdcols_l1_rem:
    cmp  r14, 2
    jb   .Lnttfwdcols_l1_r2
    mov  rbx, r13
    shr  rbx, 1
    mov  [rsp + 40], rbx
    shl  rbx, 6
    xor  r8d, r8d
    cmp  qword ptr [rsp + 40], 1
    ja   .Lnttfwdcols_l1_r4_blk_s2
    cmp  r12, 2
    jb   .Lnttfwdcols_l1_r4_blk
    vpxorq zmm31, zmm31, zmm31
    mov  r9,  [rsp + 120]
    mov  r11, [rsp + 104]
    mov  rdx, [rsp + 16]
    lea  rbx, [rdx + 2*rdx]
    lea  r10, [4*rdx]
    mov  rcx, [rsp + 88]
    imul rcx, r12
.p2align 4
.Lnttfwdcols_l1_r4_blk2:
    vbroadcastsd zmm24, [rsi + 8*rcx + 0]
    vbroadcastsd zmm27, [rsi + 8*rcx + 8]
    lea  rax, [rcx + rcx]
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm20, zmm24, zmm30
    vmulpd       zmm22, zmm27, zmm30
    vmovapd      zmm21, zmm20
    vmovapd      zmm23, zmm22
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    vmovapd zmm2, [r9 + 128]
    vmovapd zmm3, [r9 + 192]
    vmovapd zmm4, [r9 + 256]
    vmovapd zmm5, [r9 + 320]
    vmovapd zmm6, [r9 + 384]
    vmovapd zmm7, [r9 + 448]
    NTT_DIF4_SHOUP zmm0, zmm2, zmm24, zmm20, zmm1, zmm3, zmm24, zmm21, zmm4, zmm6, zmm27, zmm22, zmm5, zmm7, zmm27, zmm23
    vbroadcastsd zmm24, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_PREP_WP4 zmm25, zmm26, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm1, zmm25, zmm20, zmm2, zmm3, zmm26, zmm21, zmm4, zmm5, zmm24, zmm22, zmm6, zmm7, zmm27, zmm23
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4 zmm4, zmm5, zmm6, zmm7
    vmovupd [r11],         zmm0
    vmovupd [r11 + rdx],   zmm1
    vmovupd [r11 + 2*rdx], zmm2
    vmovupd [r11 + rbx],   zmm3
    add  r11, r10
    vmovupd [r11],         zmm4
    vmovupd [r11 + rdx],   zmm5
    vmovupd [r11 + 2*rdx], zmm6
    vmovupd [r11 + rbx],   zmm7
    add  r11, r10
    add  r9,  512
    add  rcx, 2
    add  r8,  2
    cmp  r8,  r12
    jb   .Lnttfwdcols_l1_r4_blk2
    jmp  .Lnttfwdcols_next_sub

.p2align 4
.Lnttfwdcols_l1_r4_blk_s2:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, [rsp + 40]
    mov  rax, [rsp + 88]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm14, zmm25, zmm30
    vmulpd       zmm15, zmm26, zmm30
.Lnttfwdcols_l1_r4_row2:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm4, [r9 + 64]
    vmovapd zmm1, [r9 + rbx]
    vmovapd zmm5, [r9 + rbx + 64]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11 + 0]
    vmovapd zmm6, [r11 + 64]
    vmovapd zmm3, [r11 + rbx]
    vmovapd zmm7, [r11 + rbx + 64]
    NTT_DIF4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    NTT_DIF4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    vmovapd [r9 + 0],        zmm0
    vmovapd [r9 + 64],       zmm4
    vmovapd [r9 + rbx],      zmm1
    vmovapd [r9 + rbx + 64], zmm5
    vmovapd [r11 + 0],       zmm2
    vmovapd [r11 + 64],      zmm6
    vmovapd [r11 + rbx],     zmm3
    vmovapd [r11 + rbx + 64], zmm7
    add  r9,  128
    sub  r10, 2
    jnz  .Lnttfwdcols_l1_r4_row2
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_l1_r4_blk_s2
    jmp  .Lnttfwdcols_l1_r4_done

.Lnttfwdcols_l1_r4_blk:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, [rsp + 40]
    mov  rax, [rsp + 88]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm14, zmm25, zmm30
    vmulpd       zmm15, zmm26, zmm30
.Lnttfwdcols_l1_r4_row:
    vmovapd zmm0, [r9]
    vmovapd zmm1, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11]
    vmovapd zmm3, [r11 + rbx]
    NTT_DIF2_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27
    NTT_DIF2_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15
    vmovapd [r9],        zmm0
    vmovapd [r9 + rbx],  zmm1
    vmovapd [r11],       zmm2
    vmovapd [r11 + rbx], zmm3
    add  r9, 64
    dec  r10
    jnz  .Lnttfwdcols_l1_r4_row
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_l1_r4_blk

.Lnttfwdcols_l1_r4_done:
    shl  r12, 2
    shr  r13, 2
    sub  r14, 2

.Lnttfwdcols_l1_r2:
    test r14, r14
    jz   .Lnttfwdcols_scat_start
    // Loop invariant at r14 == 1: r13 == 1 (sub_stride = 64 B), r12 in {1, 4, 16, 64, 256}.
    cmp  r12, 4
    jb   .Lnttfwdcols_l1_r2_small
    vpxorq zmm31, zmm31, zmm31
    mov  r9,  [rsp + 120]
    mov  r11, [rsp + 104]
    mov  rdx, [rsp + 16]
    lea  rbx, [rdx + 2*rdx]
    lea  r10, [4*rdx]
    mov  rax, [rsp + 88]
    imul rax, r12
    mov  rcx, r12
.p2align 4
.Lnttfwdcols_l1_r2_blk4:
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_PREP_WP4 zmm24, zmm25, zmm26, zmm27
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    vmovapd zmm2, [r9 + 128]
    vmovapd zmm3, [r9 + 192]
    vmovapd zmm4, [r9 + 256]
    vmovapd zmm5, [r9 + 320]
    vmovapd zmm6, [r9 + 384]
    vmovapd zmm7, [r9 + 448]
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4 zmm4, zmm5, zmm6, zmm7
    vmovupd [r11],         zmm0
    vmovupd [r11 + rdx],   zmm1
    vmovupd [r11 + 2*rdx], zmm2
    vmovupd [r11 + rbx],   zmm3
    add  r11, r10
    vmovupd [r11],         zmm4
    vmovupd [r11 + rdx],   zmm5
    vmovupd [r11 + 2*rdx], zmm6
    vmovupd [r11 + rbx],   zmm7
    add  r11, r10
    add  r9,  512
    add  rax, 4
    sub  rcx, 4
    jnz  .Lnttfwdcols_l1_r2_blk4
    jmp  .Lnttfwdcols_next_sub

.Lnttfwdcols_l1_r2_small:
    mov  rbx, r13
    shl  rbx, 6
    xor  r8d, r8d
.Lnttfwdcols_l1_r2_blk:
    mov  rax, [rsp + 88]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, r13
.Lnttfwdcols_l1_r2_row:
    vmovapd zmm0, [r9]
    vmovapd zmm1, [r9 + rbx]
    NTT_DIF1_LAZY zmm0, zmm1, zmm24
    vmovapd [r9],       zmm0
    vmovapd [r9 + rbx], zmm1
    add  r9, 64
    dec  r10
    jnz  .Lnttfwdcols_l1_r2_row
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_l1_r2_blk

.Lnttfwdcols_scat_start:
    vpxorq zmm31, zmm31, zmm31
    mov  r11, [rsp + 104]               // sub_strip_ptr
    mov  rdx, [rsp + 16]                // row_stride_bytes
    mov  r9,  [rsp + 120]               // sub_stk_base
    mov  rcx, [rsp + 64]                // sub_rows
    cmp  rcx, 4
    jb   .Lnttfwdcols_scat2
.p2align 4
.Lnttfwdcols_scat4:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    vmovapd zmm2, [r9 + 128]
    vmovapd zmm3, [r9 + 192]
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    vmovupd [r11],       zmm0
    vmovupd [r11 + rdx], zmm1
    lea  r11, [r11 + 2*rdx]
    vmovupd [r11],       zmm2
    vmovupd [r11 + rdx], zmm3
    lea  r11, [r11 + 2*rdx]
    add  r9,  256
    sub  rcx, 4
    jnz  .Lnttfwdcols_scat4
    jmp  .Lnttfwdcols_next_sub
.Lnttfwdcols_scat2:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    ZMM_CANON2 zmm0, zmm1
    vmovupd [r11],       zmm0
    vmovupd [r11 + rdx], zmm1

.Lnttfwdcols_next_sub:
    mov  rax, [rsp + 80]
    inc  rax
    cmp  rax, [rsp + 72]
    jae  .Lnttfwdcols_next_strip
    mov  [rsp + 80], rax
    jmp  .Lnttfwdcols_sub_loop

    // Masked tail strip when rem_cols < 8
.Lnttfwdcols_masked_strip:
    vpxorq zmm31, zmm31, zmm31
    mov  edx, 0xFF
    bzhi edx, edx, r9d
    kmovw k7, edx                       // strip load/store mask k7

    mov  r8,  [rsp + 0]                 // rows
    tzcnt r14, r8                       // rem_stages = log2(rows)
    mov  r12, 1                         // b_blocks = 1
    mov  r13, r8
    shr  r13, 1                         // m_rows = rows / 2

.Lnttfwdcols_r16_check:
    cmp  r14, 4
    jb   .Lnttfwdcols_rem_stages

    mov  rbx, r13
    shr  rbx, 3                         // s_rows = m_rows / 8
    mov  [rsp + 40], rbx
    imul rbx, [rsp + 16]                // sub_stride_bytes = s_rows * row_stride_bytes
    xor  r8d, r8d                       // j = 0 .. b_blocks - 1

.Lnttfwdcols_r16_block:
    mov  [rsp + 48], r8
    mov  rax, r8
    shl  rax, 4
    imul rax, rbx                       // j * 16 * sub_stride_bytes
    mov  r9,  [rsp + 32]
    add  r9,  rax                       // &strip[j * 16 * s_rows]
    mov  r10, [rsp + 40]                // r_rem = s_rows

.p2align 4
.Lnttfwdcols_r16_row:
    mov  r11, r9
    vmovupd zmm0  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm1  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm2  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm3  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm4  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm5  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm6  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm7  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm8  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm9  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm10 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm11 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm12 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm13 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm14 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm15 {k7}{z}, [r11]

    lea  rax, [r12 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    NTT_DIF4_LAZY zmm0, zmm8,  zmm24, zmm1, zmm9,  zmm24, zmm2, zmm10, zmm24, zmm3, zmm11, zmm24
    NTT_DIF4_LAZY zmm4, zmm12, zmm24, zmm5, zmm13, zmm24, zmm6, zmm14, zmm24, zmm7, zmm15, zmm24

    lea  rax, [r12 + r8]
    add  rax, rax
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    NTT_DIF4_LAZY zmm0, zmm4,  zmm24, zmm1, zmm5,  zmm24, zmm2, zmm6,  zmm24, zmm3, zmm7,  zmm24
    NTT_DIF4_LAZY zmm8, zmm12, zmm25, zmm9, zmm13, zmm25, zmm10, zmm14, zmm25, zmm11, zmm15, zmm25

    lea  rax, [r12 + r8]
    shl  rax, 2
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_DIF4_LAZY zmm0, zmm2,  zmm24, zmm1, zmm3,  zmm24, zmm4, zmm6,  zmm25, zmm5, zmm7,  zmm25
    NTT_DIF4_LAZY zmm8, zmm10, zmm26, zmm9, zmm11, zmm26, zmm12, zmm14, zmm27, zmm13, zmm15, zmm27

    lea  rax, [r12 + r8]
    shl  rax, 3
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_DIF4_LAZY zmm0, zmm1, zmm24, zmm2, zmm3, zmm25, zmm4, zmm5, zmm26, zmm6, zmm7, zmm27
    vbroadcastsd zmm24, [rsi + 8*rax + 32]
    vbroadcastsd zmm25, [rsi + 8*rax + 40]
    vbroadcastsd zmm26, [rsi + 8*rax + 48]
    vbroadcastsd zmm27, [rsi + 8*rax + 56]
    NTT_DIF4_LAZY zmm8, zmm9, zmm24, zmm10, zmm11, zmm25, zmm12, zmm13, zmm26, zmm14, zmm15, zmm27

    ZMM_CANON4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4 zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4 zmm12, zmm13, zmm14, zmm15

    mov  r11, r9
    vmovupd [r11] {k7}, zmm0
    add  r11, rbx
    vmovupd [r11] {k7}, zmm1
    add  r11, rbx
    vmovupd [r11] {k7}, zmm2
    add  r11, rbx
    vmovupd [r11] {k7}, zmm3
    add  r11, rbx
    vmovupd [r11] {k7}, zmm4
    add  r11, rbx
    vmovupd [r11] {k7}, zmm5
    add  r11, rbx
    vmovupd [r11] {k7}, zmm6
    add  r11, rbx
    vmovupd [r11] {k7}, zmm7
    add  r11, rbx
    vmovupd [r11] {k7}, zmm8
    add  r11, rbx
    vmovupd [r11] {k7}, zmm9
    add  r11, rbx
    vmovupd [r11] {k7}, zmm10
    add  r11, rbx
    vmovupd [r11] {k7}, zmm11
    add  r11, rbx
    vmovupd [r11] {k7}, zmm12
    add  r11, rbx
    vmovupd [r11] {k7}, zmm13
    add  r11, rbx
    vmovupd [r11] {k7}, zmm14
    add  r11, rbx
    vmovupd [r11] {k7}, zmm15

    add  r9, [rsp + 16]                 // next row in s_rows
    dec  r10
    jnz  .Lnttfwdcols_r16_row

    mov  r8, [rsp + 48]
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_r16_block

    shl  r12, 4
    shr  r13, 4
    sub  r14, 4
    jmp  .Lnttfwdcols_r16_check

.Lnttfwdcols_rem_stages:
    cmp  r14, 2
    jb   .Lnttfwdcols_r2
    mov  rbx, r13
    shr  rbx, 1                         // s_rows = m_rows / 2
    mov  [rsp + 40], rbx
    imul rbx, [rsp + 16]
    xor  r8d, r8d
.Lnttfwdcols_r4_block:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    mov  r9,  [rsp + 32]
    add  r9,  rax
    mov  r10, [rsp + 40]
    lea  rax, [r12 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
.Lnttfwdcols_r4_row:
    vmovupd zmm0 {k7}{z}, [r9]
    vmovupd zmm1 {k7}{z}, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm2 {k7}{z}, [r11]
    vmovupd zmm3 {k7}{z}, [r11 + rbx]
    NTT_DIF1 zmm0, zmm2, zmm24
    NTT_DIF1 zmm1, zmm3, zmm24
    NTT_DIF1 zmm0, zmm1, zmm25
    NTT_DIF1 zmm2, zmm3, zmm26
    vmovupd [r9]        {k7}, zmm0
    vmovupd [r9 + rbx]  {k7}, zmm1
    vmovupd [r11]       {k7}, zmm2
    vmovupd [r11 + rbx] {k7}, zmm3
    add  r9, [rsp + 16]
    dec  r10
    jnz  .Lnttfwdcols_r4_row
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_r4_block
    shl  r12, 2
    shr  r13, 2
    sub  r14, 2

.Lnttfwdcols_r2:
    test r14, r14
    jz   .Lnttfwdcols_next_strip
    mov  rbx, r13
    imul rbx, [rsp + 16]
    xor  r8d, r8d
.Lnttfwdcols_r2_block:
    lea  rax, [r12 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    mov  r9,  [rsp + 32]
    add  r9,  rax
    mov  r10, r13
.Lnttfwdcols_r2_row:
    vmovupd zmm0 {k7}{z}, [r9]
    vmovupd zmm1 {k7}{z}, [r9 + rbx]
    NTT_DIF1 zmm0, zmm1, zmm24
    vmovupd [r9]       {k7}, zmm0
    vmovupd [r9 + rbx] {k7}, zmm1
    add  r9, [rsp + 16]
    dec  r10
    jnz  .Lnttfwdcols_r2_row
    inc  r8
    cmp  r8, r12
    jb   .Lnttfwdcols_r2_block

.Lnttfwdcols_next_strip:
    mov  rcx, [rsp + 24]
    add  rcx, 8
    cmp  rcx, [rsp + 8]
    jae  .Lnttfwdcols_done
    mov  [rsp + 24], rcx
    jmp  .Lnttfwdcols_strip_loop

.p2align 4
.Lnttfwdcols_r16_entry:
    vbroadcastsd zmm29, [rcx + 0]       // p
    vbroadcastsd zmm30, [rcx + 8]       // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0
    mov  rdx, r9
    shl  rdx, 3                         // row_stride_bytes = cols * 8
    cmp  r9,  8
    jb   .Lnttfwdcols_r16_tail
    vmovupd      zmm24, [rsi + 0]
    vmovupd      zmm25, [rsi + 64]
    vmulpd       zmm24, zmm24, zmm30
    vmulpd       zmm25, zmm25, zmm30
    vmovapd      [rsp + 0],  zmm24
    vmovapd      [rsp + 64], zmm25
    vbroadcastsd zmm28, [rsi + 8]       // tw[1]
    lea  rax, [rdx + 2*rdx]             // 3 * row_stride_bytes
    mov  rbx, rdx
    shl  rbx, 2                         // 4 * row_stride_bytes
    mov  r14, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8],  r14
    jne  .Lnttfwdcols_r16_loop
    cmp  qword ptr [rsi + 16], r14
    jne  .Lnttfwdcols_r16_loop
    cmp  qword ptr [rsi + 32], r14
    jne  .Lnttfwdcols_r16_loop
    vbroadcastsd zmm28, [rsi + 24]
    jmp  .Lnttfwdcols_r16_loop_w1

.p2align 4
.Lnttfwdcols_r16_loop_w1:
    vmovupd zmm0,  [rdi]
    vmovupd zmm1,  [rdi + rdx]
    vmovupd zmm2,  [rdi + 2*rdx]
    vmovupd zmm3,  [rdi + rax]
    lea  r10, [rdi + rbx]
    lea  r11, [rdi + 2*rbx]
    vmovupd zmm4,  [r10]
    vmovupd zmm5,  [r10 + rdx]
    vmovupd zmm6,  [r10 + 2*rdx]
    vmovupd zmm7,  [r10 + rax]
    vmovupd zmm8,  [r11]
    vmovupd zmm9,  [r11 + rdx]
    vmovupd zmm10, [r11 + 2*rdx]
    vmovupd zmm11, [r11 + rax]
    lea  r12, [r11 + rbx]
    vmovupd zmm12, [r12]
    vmovupd zmm13, [r12 + rdx]
    vmovupd zmm14, [r12 + 2*rdx]
    vmovupd zmm15, [r12 + rax]

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15
    NTT_BFY4_W1    zmm0, zmm4,  zmm1, zmm5,  zmm2, zmm6,  zmm3, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3

    vbroadcastsd   zmm27, [rsp + 24]
    NTT_DIF4_SHOUP zmm8, zmm12, zmm28, zmm27, zmm9, zmm13, zmm28, zmm27, zmm10, zmm14, zmm28, zmm27, zmm11, zmm15, zmm28, zmm27

    NTT_BFY2_W1    zmm0, zmm2, zmm1, zmm3
    vbroadcastsd zmm25, [rsi + 40]
    vbroadcastsd zmm27, [rsp + 40]
    NTT_DIF2_SHOUP zmm4, zmm6, zmm25, zmm27, zmm5, zmm7, zmm25, zmm27
    vbroadcastsd zmm24, [rsi + 48]
    vbroadcastsd zmm25, [rsi + 56]
    vbroadcastsd zmm26, [rsp + 48]
    vbroadcastsd zmm27, [rsp + 56]
    NTT_DIF4_SHOUP zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + 64]
    vbroadcastsd zmm25, [rsi + 72]
    vbroadcastsd zmm26, [rsi + 80]
    vbroadcastsd zmm27, [rsi + 88]
    vbroadcastsd zmm20, [rsp + 64]
    vbroadcastsd zmm21, [rsp + 72]
    vbroadcastsd zmm22, [rsp + 80]
    vbroadcastsd zmm23, [rsp + 88]
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    vbroadcastsd zmm24, [rsi + 96]
    vbroadcastsd zmm25, [rsi + 104]
    vbroadcastsd zmm26, [rsi + 112]
    vbroadcastsd zmm27, [rsi + 120]
    vbroadcastsd zmm20, [rsp + 96]
    vbroadcastsd zmm21, [rsp + 104]
    vbroadcastsd zmm22, [rsp + 112]
    vbroadcastsd zmm23, [rsp + 120]
    NTT_DIF4_SHOUP zmm8, zmm9, zmm24, zmm20, zmm10, zmm11, zmm25, zmm21, zmm12, zmm13, zmm26, zmm22, zmm14, zmm15, zmm27, zmm23

    ZMM_CANON4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4 zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4 zmm12, zmm13, zmm14, zmm15

    vmovupd [rdi],         zmm0
    vmovupd [rdi + rdx],   zmm1
    vmovupd [rdi + 2*rdx], zmm2
    vmovupd [rdi + rax],   zmm3
    vmovupd [r10],         zmm4
    vmovupd [r10 + rdx],   zmm5
    vmovupd [r10 + 2*rdx], zmm6
    vmovupd [r10 + rax],   zmm7
    vmovupd [r11],         zmm8
    vmovupd [r11 + rdx],   zmm9
    vmovupd [r11 + 2*rdx], zmm10
    vmovupd [r11 + rax],   zmm11
    vmovupd [r12],         zmm12
    vmovupd [r12 + rdx],   zmm13
    vmovupd [r12 + 2*rdx], zmm14
    vmovupd [r12 + rax],   zmm15

    add  rdi, 64
    sub  r9,  8
    cmp  r9,  8
    jae  .Lnttfwdcols_r16_loop_w1
    jmp  .Lnttfwdcols_r16_tail

.p2align 4
.Lnttfwdcols_r16_loop:
    vmovupd zmm0,  [rdi]
    vmovupd zmm1,  [rdi + rdx]
    vmovupd zmm2,  [rdi + 2*rdx]
    vmovupd zmm3,  [rdi + rax]
    lea  r10, [rdi + rbx]
    lea  r11, [rdi + 2*rbx]
    vmovupd zmm4,  [r10]
    vmovupd zmm5,  [r10 + rdx]
    vmovupd zmm6,  [r10 + 2*rdx]
    vmovupd zmm7,  [r10 + rax]
    vmovupd zmm8,  [r11]
    vmovupd zmm9,  [r11 + rdx]
    vmovupd zmm10, [r11 + 2*rdx]
    vmovupd zmm11, [r11 + rax]
    lea  r12, [r11 + rbx]
    vmovupd zmm12, [r12]
    vmovupd zmm13, [r12 + rdx]
    vmovupd zmm14, [r12 + 2*rdx]
    vmovupd zmm15, [r12 + rax]

    vbroadcastsd   zmm27, [rsp + 8]
    NTT_DIF4_SHOUP zmm0, zmm8,  zmm28, zmm27, zmm1, zmm9,  zmm28, zmm27, zmm2, zmm10, zmm28, zmm27, zmm3, zmm11, zmm28, zmm27
    NTT_DIF4_SHOUP zmm4, zmm12, zmm28, zmm27, zmm5, zmm13, zmm28, zmm27, zmm6, zmm14, zmm28, zmm27, zmm7, zmm15, zmm28, zmm27

    vbroadcastsd zmm24, [rsi + 16]
    vbroadcastsd zmm25, [rsi + 24]
    vbroadcastsd zmm26, [rsp + 16]
    vbroadcastsd zmm27, [rsp + 24]
    NTT_DIF4_SHOUP zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIF4_SHOUP zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + 32]
    vbroadcastsd zmm25, [rsi + 40]
    vbroadcastsd zmm26, [rsp + 32]
    vbroadcastsd zmm27, [rsp + 40]
    NTT_DIF4_SHOUP zmm0, zmm2,  zmm24, zmm26, zmm1, zmm3,  zmm24, zmm26, zmm4, zmm6,  zmm25, zmm27, zmm5, zmm7,  zmm25, zmm27
    vbroadcastsd zmm24, [rsi + 48]
    vbroadcastsd zmm25, [rsi + 56]
    vbroadcastsd zmm26, [rsp + 48]
    vbroadcastsd zmm27, [rsp + 56]
    NTT_DIF4_SHOUP zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27

    vbroadcastsd zmm24, [rsi + 64]
    vbroadcastsd zmm25, [rsi + 72]
    vbroadcastsd zmm26, [rsi + 80]
    vbroadcastsd zmm27, [rsi + 88]
    vbroadcastsd zmm20, [rsp + 64]
    vbroadcastsd zmm21, [rsp + 72]
    vbroadcastsd zmm22, [rsp + 80]
    vbroadcastsd zmm23, [rsp + 88]
    NTT_DIF4_SHOUP zmm0, zmm1, zmm24, zmm20, zmm2, zmm3, zmm25, zmm21, zmm4, zmm5, zmm26, zmm22, zmm6, zmm7, zmm27, zmm23
    vbroadcastsd zmm24, [rsi + 96]
    vbroadcastsd zmm25, [rsi + 104]
    vbroadcastsd zmm26, [rsi + 112]
    vbroadcastsd zmm27, [rsi + 120]
    vbroadcastsd zmm20, [rsp + 96]
    vbroadcastsd zmm21, [rsp + 104]
    vbroadcastsd zmm22, [rsp + 112]
    vbroadcastsd zmm23, [rsp + 120]
    NTT_DIF4_SHOUP zmm8, zmm9, zmm24, zmm20, zmm10, zmm11, zmm25, zmm21, zmm12, zmm13, zmm26, zmm22, zmm14, zmm15, zmm27, zmm23

    ZMM_CANON4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4 zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4 zmm12, zmm13, zmm14, zmm15

    vmovupd [rdi],         zmm0
    vmovupd [rdi + rdx],   zmm1
    vmovupd [rdi + 2*rdx], zmm2
    vmovupd [rdi + rax],   zmm3
    vmovupd [r10],         zmm4
    vmovupd [r10 + rdx],   zmm5
    vmovupd [r10 + 2*rdx], zmm6
    vmovupd [r10 + rax],   zmm7
    vmovupd [r11],         zmm8
    vmovupd [r11 + rdx],   zmm9
    vmovupd [r11 + 2*rdx], zmm10
    vmovupd [r11 + rax],   zmm11
    vmovupd [r12],         zmm12
    vmovupd [r12 + rdx],   zmm13
    vmovupd [r12 + 2*rdx], zmm14
    vmovupd [r12 + rax],   zmm15

    add  rdi, 64
    sub  r9,  8
    cmp  r9,  8
    jae  .Lnttfwdcols_r16_loop

.Lnttfwdcols_r16_tail:
    test r9,  r9
    jz   .Lnttfwdcols_done
    mov  qword ptr [rsp + 0], 16
    mov  [rsp + 8],  r9
    mov  [rsp + 16], rdx
    mov  qword ptr [rsp + 24], 0
    mov  [rsp + 32], rdi
    jmp  .Lnttfwdcols_masked_strip

.Lnttfwdcols_done:
    VEC_LEAVE

// [16] ntt_inv_cols(buf: rdi, inv_twiddles: rsi, cfg: rdx /* *const NttColsCfg */, prime: rcx)
// Full 8-column strips gather <= l2_sub_rows rows ONCE into 64B-aligned scratch buffer,
// executing unmasked aligned vmovapd DIT stages in-place and fusing final scale on single scatter!
LOCAL_FN supi_k_ntt_inv_cols
    VEC_ENTER 320
    mov  r8,  [rdx + 0]                 // rows
    mov  r9,  [rdx + 8]                 // cols
    test r8,  r8
    jz   .Lnttinvcols_done
    test r9,  r9
    jz   .Lnttinvcols_done
    cmp  r8,  1
    jbe  .Lnttinvcols_stk_ok
    cmp  r8,  16
    je   .Lnttinvcols_r16_entry
    cmp  r9,  8
    jb   .Lnttinvcols_stk_ok

    mov  r10, [rdx + 16]                // raw l1_sub_rows
    mov  r11, [rdx + 24]                // raw l2_sub_rows
    mov  rbx, [rdx + 32]                // scratch ptr (64B-aligned, or null for stack fallback)
    mov  r14, rcx                       // preserve prime ptr
    test rbx, rbx
    jnz  .Lnttinvcols_norm_l1
    mov  eax, 4096
    cmp  r10, rax
    cmova r10, rax
    cmp  r11, rax
    cmova r11, rax
.Lnttinvcols_norm_l1:
    cmp  r10, r8
    jb   .Lnttinvcols_l1_lt_rows
    mov  r10, r8
    tzcnt r12, r8
    mov  r11, r8
    jmp  .Lnttinvcols_choose_buf
.Lnttinvcols_l1_lt_rows:
    mov  eax, 16
    cmp  r10, 16
    cmovb r10, rax
    lzcnt rax, r10
    mov  r12d, 63
    sub  r12d, eax                      // k1 = log2(l1_sub_rows) >= 4
    mov  eax, 1
    mov  ecx, r12d
    shl  rax, cl
    mov  r10, rax                       // l1_sub_rows = 2^k1
    // Align log2(rows) - k1 even for any k1 > 4 so above-L1 uses pure Radix-4 passes (no R2).
    cmp  r12d, 4
    jbe  .Lnttinvcols_keep_k1
    tzcnt rax, r8
    xor  eax, r12d
    test eax, 1
    jz   .Lnttinvcols_keep_k1
    dec  r12d
    shr  r10, 1
.Lnttinvcols_keep_k1:
    cmp  r11, r8
    jb   .Lnttinvcols_norm_l2
    mov  r11, r8
    jmp  .Lnttinvcols_choose_buf
.Lnttinvcols_norm_l2:
    cmp  r11, r10
    cmovb r11, r10
    lzcnt rax, r11
    mov  ecx, 63
    sub  ecx, eax
    mov  eax, 1
    shl  rax, cl
    mov  r11, rax                       // l2_sub_rows = 2^k2 >= l1_sub_rows
.Lnttinvcols_choose_buf:
    mov  rcx, r14                       // restore prime ptr
    test rbx, rbx
    jnz  .Lnttinvcols_save_cfg
    mov  rax, r8
    cmp  r8,  r11
    cmova rax, r10                      // strip_rows = (rows <= l2_sub_rows ? rows : l1_sub_rows)
    shl  rax, 6                         // strip_bytes = strip_rows * 64
.Lnttinvcols_probe:
    cmp  rax, 4096
    jbe  .Lnttinvcols_probe_tail
    sub  rsp, 4096
    mov  qword ptr [rsp], 0
    sub  rax, 4096
    jmp  .Lnttinvcols_probe
.Lnttinvcols_probe_tail:
    sub  rsp, rax
    and  rsp, -64
    mov  qword ptr [rsp], 0
    lea  rbx, [rsp + 320]
.Lnttinvcols_save_cfg:
    mov  [rsp + 256], r10               // l1_sub_rows
    mov  [rsp + 264], r12               // k1
    mov  [rsp + 272], r11               // l2_sub_rows
    mov  [rsp + 280], rbx               // strip_buf_base
.Lnttinvcols_stk_ok:

    vbroadcastsd zmm29, [rcx + 0]       // p
    vbroadcastsd zmm30, [rcx + 8]       // inv_p
    vbroadcastsd zmm28, [rcx + 16]      // scale
    vpxorq       zmm31, zmm31, zmm31    // 0.0
    vmulsd       xmm16, xmm28, xmm30
    vmovsd       [rsp + 288], xmm16     // scale_wp = fl(scale * inv_p)
    mov  [rsp + 56], rcx                // prime ptr

    cmp  r8,  1
    je   .Lnttinvcols_scale

    mov  rax, [rcx + 16]
    mov  rbx, 0x3FF0000000000000        // 1.0
    xor  edx, edx
    cmp  rax, rbx
    setne dl
    mov  [rsp + 96], rdx                // need_scale

    mov  [rsp + 0],  r8                 // rows
    mov  [rsp + 8],  r9                 // cols
    mov  rax, r9
    shl  rax, 3
    mov  [rsp + 16], rax                // row_stride_bytes
    xor  eax, eax
    mov  [rsp + 24], rax                // col_offset = 0

.Lnttinvcols_strip_loop:
    mov  rcx, [rsp + 24]
    mov  r9,  [rsp + 8]
    sub  r9,  rcx
    jz   .Lnttinvcols_done
    lea  r15, [rdi + 8*rcx]
    mov  [rsp + 32], r15
    cmp  r9,  8
    jb   .Lnttinvcols_masked_strip

    // Full 8-column unmasked strip
    mov  r8,  [rsp + 0]                 // rows
    cmp  r8,  [rsp + 256]
    ja   .Lnttinvcols_above_l1
    mov  qword ptr [rsp + 112], 0       // full_buf_mode = 0
    mov  [rsp + 64], r8                 // sub_rows = rows
    mov  qword ptr [rsp + 72], 1        // num_subs = 1
    jmp  .Lnttinvcols_sub_init

.Lnttinvcols_above_l1:
    mov  rcx, [rsp + 256]
    mov  [rsp + 64], rcx                // sub_rows = l1_sub_rows
    mov  rcx, [rsp + 264]               // k1
    mov  rax, r8
    shr  rax, cl
    mov  [rsp + 72], rax                // num_subs = rows / l1_sub_rows
    xor  eax, eax
    cmp  r8,  [rsp + 272]
    setbe al
    mov  [rsp + 112], rax               // full_buf_mode = (rows <= l2_sub_rows ? 1 : 0)

.Lnttinvcols_sub_init:
    xor  eax, eax
    mov  [rsp + 80], rax                // sub_idx = 0

.Lnttinvcols_sub_loop:
    mov  rax, [rsp + 80]                // sub_idx
    mov  rcx, [rsp + 72]                // num_subs
    add  rcx, rax
    mov  [rsp + 88], rcx                // tw_root = num_subs + sub_idx
    mov  r8,  [rsp + 64]                // sub_rows
    mov  rdx, [rsp + 16]                // row_stride_bytes
    mov  rcx, rax
    imul rcx, r8
    imul rcx, rdx
    add  rcx, [rsp + 32]
    mov  [rsp + 104], rcx               // sub_strip_ptr
    mov  r11, rcx
    mov  r9,  [rsp + 280]               // strip_buf_base
    cmp  qword ptr [rsp + 112], 0
    je   .Lnttinvcols_do_gath
    imul rax, r8                        // sub_idx * sub_rows
    shl  rax, 6                         // * 64
    add  r9,  rax
.Lnttinvcols_do_gath:
    mov  [rsp + 120], r9                // sub_stk_base
    cmp  r8,  16
    jae  .Lnttinvcols_gath_done         // sub_rows >= 16 gathers directly in Pass 1 (s_rows == 1)!
    mov  rcx, r8
    cmp  rcx, 4
    jb   .Lnttinvcols_gath2
.p2align 4
.Lnttinvcols_gath4:
    vmovupd zmm0, [r11]
    vmovupd zmm1, [r11 + rdx]
    lea  r11, [r11 + 2*rdx]
    vmovupd zmm2, [r11]
    vmovupd zmm3, [r11 + rdx]
    lea  r11, [r11 + 2*rdx]
    vmovapd [r9 + 0],   zmm0
    vmovapd [r9 + 64],  zmm1
    vmovapd [r9 + 128], zmm2
    vmovapd [r9 + 192], zmm3
    add  r9,  256
    sub  rcx, 4
    jnz  .Lnttinvcols_gath4
    jmp  .Lnttinvcols_gath_done
.Lnttinvcols_gath2:
    vmovupd zmm0, [r11]
    vmovupd zmm1, [r11 + rdx]
    vmovapd [r9 + 0],  zmm0
    vmovapd [r9 + 64], zmm1

.Lnttinvcols_gath_done:
    tzcnt r14, r8                       // rem_stages = log2(sub_rows)
    mov  r13, 1                         // s_rows = 1
    mov  r12, r8
    shr  r12, 1                         // b_local = sub_rows / 2

.Lnttinvcols_l1_r16_chk:
    cmp  r14, 4
    jb   .Lnttinvcols_l1_rem
    mov  rax, r12
    shr  rax, 3                         // b0_local = sub_rows / (16 * s_rows)
    mov  [rsp + 40], rax
    mov  rbx, r13
    shl  rbx, 6                         // sub_stride_bytes = s_rows * 64
    xor  r8d, r8d
.Lnttinvcols_l1_r16_blk:
    mov  [rsp + 48], r8
    mov  rcx, [rsp + 88]
    imul rcx, [rsp + 40]
    add  rcx, r8                        // tw_idx0 = tw_root * b0_local + j_local
    shl  rcx, 3                         // 8 * tw_idx0
    mov  rax, r8
    shl  rax, 4
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, r13
    lea  rax, [rbx + 2*rbx]             // 3 * sub_stride_bytes
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + rcx], r11
    jne  .Lnttinvcols_l1_r16_prep_gen
    cmp  qword ptr [rsi + 2*rcx], r11
    jne  .Lnttinvcols_l1_r16_prep_gen
    cmp  qword ptr [rsi + 4*rcx], r11
    jne  .Lnttinvcols_l1_r16_prep_gen
    vmovsd       xmm20, [rsi + 2*rcx + 8]
    vmovupd      ymm21, [rsi + 4*rcx]
    vmovupd      zmm22, [rsi + 8*rcx]
    vmulsd       xmm20, xmm20, xmm30
    vmulpd       ymm21, ymm21, ymm30
    vmulpd       zmm22, zmm22, zmm30
    vmovsd       [rsp + 152], xmm20
    vmovapd      [rsp + 160], ymm21
    vmovapd      [rsp + 192], zmm22
    vbroadcastsd zmm24, [rsi + 4*rcx + 16]
    vbroadcastsd zmm25, [rsi + 4*rcx + 24]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30

.p2align 4
.Lnttinvcols_l1_r16_row_w1:
    cmp  r13, 1
    je   .Lnttinvcols_l1_r16_w1_gld
    vmovapd zmm0,  [r9]
    vmovapd zmm1,  [r9 + rbx]
    vmovapd zmm2,  [r9 + 2*rbx]
    vmovapd zmm3,  [r9 + rax]
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd zmm4,  [r11]
    vmovapd zmm5,  [r11 + rbx]
    vmovapd zmm6,  [r11 + 2*rbx]
    vmovapd zmm7,  [r11 + rax]
    vmovapd zmm8,  [r8]
    vmovapd zmm9,  [r8 + rbx]
    vmovapd zmm10, [r8 + 2*rbx]
    vmovapd zmm11, [r8 + rax]
    lea  r11, [r8 + 4*rbx]
    vmovapd zmm12, [r11]
    vmovapd zmm13, [r11 + rbx]
    vmovapd zmm14, [r11 + 2*rbx]
    vmovapd zmm15, [r11 + rax]
    jmp  .Lnttinvcols_l1_r16_w1_bfy
.Lnttinvcols_l1_r16_w1_gld:
    mov  r8,  [rsp + 48]
    shl  r8,  4
    mov  rdx, [rsp + 16]
    imul r8,  rdx
    add  r8,  [rsp + 104]
    lea  r11, [rdx + 2*rdx]
    vmovupd zmm0,  [r8]
    vmovupd zmm1,  [r8 + rdx]
    vmovupd zmm2,  [r8 + 2*rdx]
    vmovupd zmm3,  [r8 + r11]
    lea  r8,  [r8 + 4*rdx]
    vmovupd zmm4,  [r8]
    vmovupd zmm5,  [r8 + rdx]
    vmovupd zmm6,  [r8 + 2*rdx]
    vmovupd zmm7,  [r8 + r11]
    lea  r8,  [r8 + 4*rdx]
    vmovupd zmm8,  [r8]
    vmovupd zmm9,  [r8 + rdx]
    vmovupd zmm10, [r8 + 2*rdx]
    vmovupd zmm11, [r8 + r11]
    lea  r8,  [r8 + 4*rdx]
    vmovupd zmm12, [r8]
    vmovupd zmm13, [r8 + rdx]
    vmovupd zmm14, [r8 + 2*rdx]
    vmovupd zmm15, [r8 + r11]
.Lnttinvcols_l1_r16_w1_bfy:

    NTT_DIT4_SHOUP_MEM zmm0, zmm1, rsi+8*rcx+0,  rsp+192+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+192+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+192+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+192+24
    NTT_DIT4_SHOUP_MEM zmm8, zmm9, rsi+8*rcx+32, rsp+192+32, zmm10, zmm11, rsi+8*rcx+40, rsp+192+40, zmm12, zmm13, rsi+8*rcx+48, rsp+192+48, zmm14, zmm15, rsi+8*rcx+56, rsp+192+56

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIT2_SHOUP_MEM zmm4, zmm6, rsi+4*rcx+8, rsp+160+8, zmm5, zmm7, rsi+4*rcx+8, rsp+160+8
    NTT_DIT4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27
    ZMM_RED4_SIGNED    zmm0, zmm4, zmm8, zmm12

    NTT_BFY4_W1        zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    NTT_DIT4_SHOUP_MEM zmm8, zmm12, rsi+2*rcx+8, rsp+152, zmm9, zmm13, rsi+2*rcx+8, rsp+152, zmm10, zmm14, rsi+2*rcx+8, rsp+152, zmm11, zmm15, rsi+2*rcx+8, rsp+152

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    vmovapd [r9],         zmm0
    vmovapd [r9 + rbx],   zmm1
    vmovapd [r9 + 2*rbx], zmm2
    vmovapd [r9 + rax],   zmm3
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd [r11],         zmm4
    vmovapd [r11 + rbx],   zmm5
    vmovapd [r11 + 2*rbx], zmm6
    vmovapd [r11 + rax],   zmm7
    vmovapd [r8],          zmm8
    vmovapd [r8 + rbx],    zmm9
    vmovapd [r8 + 2*rbx],  zmm10
    vmovapd [r8 + rax],    zmm11
    lea  r11, [r8 + 4*rbx]
    vmovapd [r11],         zmm12
    vmovapd [r11 + rbx],   zmm13
    vmovapd [r11 + 2*rbx], zmm14
    vmovapd [r11 + rax],   zmm15

    add  r9, 64
    dec  r10
    jnz  .Lnttinvcols_l1_r16_row_w1
    jmp  .Lnttinvcols_l1_r16_blk_next

.Lnttinvcols_l1_r16_prep_gen:
    vmovsd       xmm20, [rsi + rcx]
    vmovupd      ymm21, [rsi + 4*rcx]
    vmovupd      zmm22, [rsi + 8*rcx]
    vmulsd       xmm20, xmm20, xmm30
    vmulpd       ymm21, ymm21, ymm30
    vmulpd       zmm22, zmm22, zmm30
    vmovsd       [rsp + 128], xmm20
    vmovapd      [rsp + 160], ymm21
    vmovapd      [rsp + 192], zmm22
    vbroadcastsd zmm24, [rsi + 2*rcx + 0]
    vbroadcastsd zmm25, [rsi + 2*rcx + 8]
    vmulpd       zmm26, zmm24, zmm30
    vmulpd       zmm27, zmm25, zmm30

.p2align 4
.Lnttinvcols_l1_r16_row:
    cmp  r13, 1
    je   .Lnttinvcols_l1_r16_gen_gld
    vmovapd zmm0,  [r9]
    vmovapd zmm1,  [r9 + rbx]
    vmovapd zmm2,  [r9 + 2*rbx]
    vmovapd zmm3,  [r9 + rax]
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd zmm4,  [r11]
    vmovapd zmm5,  [r11 + rbx]
    vmovapd zmm6,  [r11 + 2*rbx]
    vmovapd zmm7,  [r11 + rax]
    vmovapd zmm8,  [r8]
    vmovapd zmm9,  [r8 + rbx]
    vmovapd zmm10, [r8 + 2*rbx]
    vmovapd zmm11, [r8 + rax]
    lea  r11, [r8 + 4*rbx]
    vmovapd zmm12, [r11]
    vmovapd zmm13, [r11 + rbx]
    vmovapd zmm14, [r11 + 2*rbx]
    vmovapd zmm15, [r11 + rax]
    jmp  .Lnttinvcols_l1_r16_gen_bfy
.Lnttinvcols_l1_r16_gen_gld:
    mov  r8,  [rsp + 48]
    shl  r8,  4
    mov  rdx, [rsp + 16]
    imul r8,  rdx
    add  r8,  [rsp + 104]
    lea  r11, [rdx + 2*rdx]
    vmovupd zmm0,  [r8]
    vmovupd zmm1,  [r8 + rdx]
    vmovupd zmm2,  [r8 + 2*rdx]
    vmovupd zmm3,  [r8 + r11]
    lea  r8,  [r8 + 4*rdx]
    vmovupd zmm4,  [r8]
    vmovupd zmm5,  [r8 + rdx]
    vmovupd zmm6,  [r8 + 2*rdx]
    vmovupd zmm7,  [r8 + r11]
    lea  r8,  [r8 + 4*rdx]
    vmovupd zmm8,  [r8]
    vmovupd zmm9,  [r8 + rdx]
    vmovupd zmm10, [r8 + 2*rdx]
    vmovupd zmm11, [r8 + r11]
    lea  r8,  [r8 + 4*rdx]
    vmovupd zmm12, [r8]
    vmovupd zmm13, [r8 + rdx]
    vmovupd zmm14, [r8 + 2*rdx]
    vmovupd zmm15, [r8 + r11]
.Lnttinvcols_l1_r16_gen_bfy:

    NTT_DIT4_SHOUP_MEM zmm0, zmm1,  rsi+8*rcx+0,  rsp+192+0,  zmm2,  zmm3,  rsi+8*rcx+8,  rsp+192+8,  zmm4,  zmm5,  rsi+8*rcx+16, rsp+192+16, zmm6,  zmm7,  rsi+8*rcx+24, rsp+192+24
    NTT_DIT4_SHOUP_MEM zmm8, zmm9,  rsi+8*rcx+32, rsp+192+32, zmm10, zmm11, rsi+8*rcx+40, rsp+192+40, zmm12, zmm13, rsi+8*rcx+48, rsp+192+48, zmm14, zmm15, rsi+8*rcx+56, rsp+192+56

    NTT_DIT4_SHOUP_MEM zmm0, zmm2,  rsi+4*rcx+0,  rsp+160+0,  zmm1,  zmm3,  rsi+4*rcx+0,  rsp+160+0,  zmm4,  zmm6,  rsi+4*rcx+8,  rsp+160+8,  zmm5,  zmm7,  rsi+4*rcx+8,  rsp+160+8
    NTT_DIT4_SHOUP_MEM zmm8, zmm10, rsi+4*rcx+16, rsp+160+16, zmm9,  zmm11, rsi+4*rcx+16, rsp+160+16, zmm12, zmm14, rsi+4*rcx+24, rsp+160+24, zmm13, zmm15, rsi+4*rcx+24, rsp+160+24
    ZMM_RED4_SIGNED    zmm0, zmm4, zmm8, zmm12

    NTT_DIT4_SHOUP     zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP     zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIT4_SHOUP_MEM zmm0, zmm8,  rsi+rcx, rsp+128, zmm1, zmm9,  rsi+rcx, rsp+128, zmm2, zmm10, rsi+rcx, rsp+128, zmm3, zmm11, rsi+rcx, rsp+128
    NTT_DIT4_SHOUP_MEM zmm4, zmm12, rsi+rcx, rsp+128, zmm5, zmm13, rsi+rcx, rsp+128, zmm6, zmm14, rsi+rcx, rsp+128, zmm7, zmm15, rsi+rcx, rsp+128

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7

    vmovapd [r9],         zmm0
    vmovapd [r9 + rbx],   zmm1
    vmovapd [r9 + 2*rbx], zmm2
    vmovapd [r9 + rax],   zmm3
    lea  r11, [r9 + 4*rbx]
    lea  r8,  [r9 + 8*rbx]
    vmovapd [r11],         zmm4
    vmovapd [r11 + rbx],   zmm5
    vmovapd [r11 + 2*rbx], zmm6
    vmovapd [r11 + rax],   zmm7
    vmovapd [r8],          zmm8
    vmovapd [r8 + rbx],    zmm9
    vmovapd [r8 + 2*rbx],  zmm10
    vmovapd [r8 + rax],    zmm11
    lea  r11, [r8 + 4*rbx]
    vmovapd [r11],         zmm12
    vmovapd [r11 + rbx],   zmm13
    vmovapd [r11 + 2*rbx], zmm14
    vmovapd [r11 + rax],   zmm15

    add  r9, 64
    dec  r10
    jnz  .Lnttinvcols_l1_r16_row

.Lnttinvcols_l1_r16_blk_next:
    mov  r8, [rsp + 48]
    inc  r8
    cmp  r8, [rsp + 40]
    jb   .Lnttinvcols_l1_r16_blk
    shl  r13, 4
    shr  r12, 4
    sub  r14, 4
    jmp  .Lnttinvcols_l1_r16_chk

.Lnttinvcols_l1_rem:
    cmp  r14, 2
    jb   .Lnttinvcols_l1_r2
    mov  rcx, r12
    shr  rcx, 1
    mov  [rsp + 40], rcx
    mov  rbx, r13
    shl  rbx, 6
    xor  r8d, r8d
.Lnttinvcols_l1_r4_blk:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, r13
    mov  rax, [rsp + 88]
    imul rax, [rsp + 40]
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm14, zmm25, zmm30
    vmulpd       zmm15, zmm26, zmm30
    cmp  r10, 2
    jb   .Lnttinvcols_l1_r4_row
    cmp  r14, 2
    jne  .Lnttinvcols_l1_r4_row2
    cmp  qword ptr [rsp + 72], 1
    je   .Lnttinvcols_l1_r4_scat2
.p2align 4
.Lnttinvcols_l1_r4_row2:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm4, [r9 + 64]
    vmovapd zmm1, [r9 + rbx]
    vmovapd zmm5, [r9 + rbx + 64]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11 + 0]
    vmovapd zmm6, [r11 + 64]
    vmovapd zmm3, [r11 + rbx]
    vmovapd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm4, zmm5
    vmovapd [r9 + 0],        zmm0
    vmovapd [r9 + 64],       zmm4
    vmovapd [r9 + rbx],      zmm1
    vmovapd [r9 + rbx + 64], zmm5
    vmovapd [r11 + 0],       zmm2
    vmovapd [r11 + 64],      zmm6
    vmovapd [r11 + rbx],     zmm3
    vmovapd [r11 + rbx + 64], zmm7
    add  r9,  128
    sub  r10, 2
    jnz  .Lnttinvcols_l1_r4_row2
    jmp  .Lnttinvcols_l1_r4_next

.Lnttinvcols_l1_r4_scat2:
    mov  r15, [rsp + 104]
    mov  rdx, [rsp + 16]
    mov  rax, r13
    imul rax, rdx
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_l1_r4_scat2_sc
.p2align 4
.Lnttinvcols_l1_r4_scat2_lp:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm4, [r9 + 64]
    vmovapd zmm1, [r9 + rbx]
    vmovapd zmm5, [r9 + rbx + 64]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11 + 0]
    vmovapd zmm6, [r11 + 64]
    vmovapd zmm3, [r11 + rbx]
    vmovapd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm1, zmm4, zmm5
    ZMM_CANON4   zmm2, zmm3, zmm6, zmm7
    lea  rcx, [r15 + 2*rax]
    vmovupd [r15],       zmm0
    vmovupd [r15 + rax], zmm1
    vmovupd [rcx],       zmm2
    vmovupd [rcx + rax], zmm3
    add  r15, rdx
    lea  rcx, [r15 + 2*rax]
    vmovupd [r15],       zmm4
    vmovupd [r15 + rax], zmm5
    vmovupd [rcx],       zmm6
    vmovupd [rcx + rax], zmm7
    add  r15, rdx
    add  r9,  128
    sub  r10, 2
    jnz  .Lnttinvcols_l1_r4_scat2_lp
    jmp  .Lnttinvcols_next_strip

.p2align 4
.Lnttinvcols_l1_r4_scat2_sc:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm4, [r9 + 64]
    vmovapd zmm1, [r9 + rbx]
    vmovapd zmm5, [r9 + rbx + 64]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11 + 0]
    vmovapd zmm6, [r11 + 64]
    vmovapd zmm3, [r11 + rbx]
    vmovapd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm4, zmm5
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 288]{1to8}
    lea  rcx, [r15 + 2*rax]
    vmovupd [r15],       zmm0
    vmovupd [r15 + rax], zmm1
    vmovupd [rcx],       zmm2
    vmovupd [rcx + rax], zmm3
    add  r15, rdx
    lea  rcx, [r15 + 2*rax]
    vmovupd [r15],       zmm4
    vmovupd [r15 + rax], zmm5
    vmovupd [rcx],       zmm6
    vmovupd [rcx + rax], zmm7
    add  r15, rdx
    add  r9,  128
    sub  r10, 2
    jnz  .Lnttinvcols_l1_r4_scat2_sc
    jmp  .Lnttinvcols_next_strip

.Lnttinvcols_l1_r4_row:
    vmovapd zmm0, [r9]
    vmovapd zmm1, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11]
    vmovapd zmm3, [r11 + rbx]
    NTT_DIT2_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15
    NTT_DIT2_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27
    ZMM_RED2_SIGNED zmm0, zmm1
    vmovapd [r9],        zmm0
    vmovapd [r9 + rbx],  zmm1
    vmovapd [r11],       zmm2
    vmovapd [r11 + rbx], zmm3
    add  r9, 64
    dec  r10
    jnz  .Lnttinvcols_l1_r4_row
.Lnttinvcols_l1_r4_next:
    inc  r8
    cmp  r8, [rsp + 40]
    jb   .Lnttinvcols_l1_r4_blk
    shl  r13, 2
    shr  r12, 2
    sub  r14, 2

.Lnttinvcols_l1_r2:
    test r14, r14
    jz   .Lnttinvcols_scat_start
    mov  rbx, r13
    shl  rbx, 6
    xor  r8d, r8d
.Lnttinvcols_l1_r2_blk:
    mov  rax, [rsp + 88]
    imul rax, r12
    add  rax, r8
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm27, zmm24, zmm30
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    mov  r9,  [rsp + 120]
    add  r9,  rax
    mov  r10, r13
    cmp  r10, 4
    jb   .Lnttinvcols_l1_r2_row
    lea  r11, [r9 + rbx]
    cmp  qword ptr [rsp + 72], 1
    jbe  .Lnttinvcols_l1_r2_scat4
.p2align 4
.Lnttinvcols_l1_r2_row4:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r11 + 0]
    vmovapd zmm2, [r9 + 64]
    vmovapd zmm3, [r11 + 64]
    vmovapd zmm4, [r9 + 128]
    vmovapd zmm5, [r11 + 128]
    vmovapd zmm6, [r9 + 192]
    vmovapd zmm7, [r11 + 192]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm27, zmm2, zmm3, zmm24, zmm27, zmm4, zmm5, zmm24, zmm27, zmm6, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6
    vmovapd [r9 + 0],    zmm0
    vmovapd [r11 + 0],   zmm1
    vmovapd [r9 + 64],   zmm2
    vmovapd [r11 + 64],  zmm3
    vmovapd [r9 + 128],  zmm4
    vmovapd [r11 + 128], zmm5
    vmovapd [r9 + 192],  zmm6
    vmovapd [r11 + 192], zmm7
    add  r9,  256
    add  r11, 256
    sub  r10, 4
    jnz  .Lnttinvcols_l1_r2_row4
    jmp  .Lnttinvcols_l1_r2_next

.Lnttinvcols_l1_r2_scat4:
    mov  r15, [rsp + 104]
    mov  rdx, [rsp + 16]
    mov  rax, r13
    imul rax, rdx
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_l1_r2_scat4_sc
.p2align 4
.Lnttinvcols_l1_r2_scat4_lp:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r11 + 0]
    vmovapd zmm2, [r9 + 64]
    vmovapd zmm3, [r11 + 64]
    vmovapd zmm4, [r9 + 128]
    vmovapd zmm5, [r11 + 128]
    vmovapd zmm6, [r9 + 192]
    vmovapd zmm7, [r11 + 192]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm27, zmm2, zmm3, zmm24, zmm27, zmm4, zmm5, zmm24, zmm27, zmm6, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm2, zmm4, zmm6
    ZMM_CANON4   zmm1, zmm3, zmm5, zmm7
    vmovupd [r15],       zmm0
    vmovupd [r15 + rax], zmm1
    add  r15, rdx
    vmovupd [r15],       zmm2
    vmovupd [r15 + rax], zmm3
    add  r15, rdx
    vmovupd [r15],       zmm4
    vmovupd [r15 + rax], zmm5
    add  r15, rdx
    vmovupd [r15],       zmm6
    vmovupd [r15 + rax], zmm7
    add  r15, rdx
    add  r9,  256
    add  r11, 256
    sub  r10, 4
    jnz  .Lnttinvcols_l1_r2_scat4_lp
    jmp  .Lnttinvcols_next_strip

.p2align 4
.Lnttinvcols_l1_r2_scat4_sc:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r11 + 0]
    vmovapd zmm2, [r9 + 64]
    vmovapd zmm3, [r11 + 64]
    vmovapd zmm4, [r9 + 128]
    vmovapd zmm5, [r11 + 128]
    vmovapd zmm6, [r9 + 192]
    vmovapd zmm7, [r11 + 192]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm27, zmm2, zmm3, zmm24, zmm27, zmm4, zmm5, zmm24, zmm27, zmm6, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 288]{1to8}
    vmovupd [r15],       zmm0
    vmovupd [r15 + rax], zmm1
    add  r15, rdx
    vmovupd [r15],       zmm2
    vmovupd [r15 + rax], zmm3
    add  r15, rdx
    vmovupd [r15],       zmm4
    vmovupd [r15 + rax], zmm5
    add  r15, rdx
    vmovupd [r15],       zmm6
    vmovupd [r15 + rax], zmm7
    add  r15, rdx
    add  r9,  256
    add  r11, 256
    sub  r10, 4
    jnz  .Lnttinvcols_l1_r2_scat4_sc
    jmp  .Lnttinvcols_next_strip

.Lnttinvcols_l1_r2_row:
    vmovapd zmm0, [r9]
    vmovapd zmm1, [r9 + rbx]
    NTT_DIT1_LAZY zmm0, zmm1, zmm24
    ZMM_RED2_SIGNED zmm0, zmm1
    vmovapd [r9],       zmm0
    vmovapd [r9 + rbx], zmm1
    add  r9, 64
    dec  r10
    jnz  .Lnttinvcols_l1_r2_row
.Lnttinvcols_l1_r2_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttinvcols_l1_r2_blk

.Lnttinvcols_scat_start:
    cmp  qword ptr [rsp + 112], 1
    je   .Lnttinvcols_next_sub
    mov  r11, [rsp + 104]               // sub_strip_ptr
    mov  rdx, [rsp + 16]                // row_stride_bytes
    mov  r9,  [rsp + 120]               // sub_stk_base
    mov  rcx, [rsp + 64]                // sub_rows
    cmp  qword ptr [rsp + 72], 1
    ja   .Lnttinvcols_scat_plain
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_scat_scaled

.Lnttinvcols_scat_plain:
    cmp  rcx, 4
    jb   .Lnttinvcols_scat2
.p2align 4
.Lnttinvcols_scat4:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    vmovapd zmm2, [r9 + 128]
    vmovapd zmm3, [r9 + 192]
    vcmppd  k1, zmm0, zmm31, 1
    vcmppd  k2, zmm1, zmm31, 1
    vcmppd  k3, zmm2, zmm31, 1
    vcmppd  k4, zmm3, zmm31, 1
    vaddpd  zmm0 {k1}, zmm0, zmm29
    vaddpd  zmm1 {k2}, zmm1, zmm29
    vaddpd  zmm2 {k3}, zmm2, zmm29
    vaddpd  zmm3 {k4}, zmm3, zmm29
    vmovupd [r11],       zmm0
    vmovupd [r11 + rdx], zmm1
    lea  r11, [r11 + 2*rdx]
    vmovupd [r11],       zmm2
    vmovupd [r11 + rdx], zmm3
    lea  r11, [r11 + 2*rdx]
    add  r9,  256
    sub  rcx, 4
    jnz  .Lnttinvcols_scat4
    cmp  qword ptr [rsp + 112], 2
    je   .Lnttinvcols_next_strip
    jmp  .Lnttinvcols_next_sub
.Lnttinvcols_scat2:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    vcmppd  k1, zmm0, zmm31, 1
    vcmppd  k2, zmm1, zmm31, 1
    vaddpd  zmm0 {k1}, zmm0, zmm29
    vaddpd  zmm1 {k2}, zmm1, zmm29
    vmovupd [r11],       zmm0
    vmovupd [r11 + rdx], zmm1
    jmp  .Lnttinvcols_next_sub

.Lnttinvcols_scat_scaled:
    cmp  rcx, 4
    jb   .Lnttinvcols_scat2_sc
.p2align 4
.Lnttinvcols_scat4_sc:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    vmovapd zmm2, [r9 + 128]
    vmovapd zmm3, [r9 + 192]
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    vmovupd [r11],       zmm0
    vmovupd [r11 + rdx], zmm1
    lea  r11, [r11 + 2*rdx]
    vmovupd [r11],       zmm2
    vmovupd [r11 + rdx], zmm3
    lea  r11, [r11 + 2*rdx]
    add  r9,  256
    sub  rcx, 4
    jnz  .Lnttinvcols_scat4_sc
    cmp  qword ptr [rsp + 112], 2
    je   .Lnttinvcols_next_strip
    jmp  .Lnttinvcols_next_sub
.Lnttinvcols_scat2_sc:
    vmovapd zmm0, [r9 + 0]
    vmovapd zmm1, [r9 + 64]
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    ZMM_MUL_MOD zmm1, zmm28, zmm17, zmm21, k2
    vmovupd [r11],       zmm0
    vmovupd [r11 + rdx], zmm1

.Lnttinvcols_next_sub:
    mov  rax, [rsp + 80]
    inc  rax
    cmp  rax, [rsp + 72]
    jae  .Lnttinvcols_subs_done
    mov  [rsp + 80], rax
    jmp  .Lnttinvcols_sub_loop

.Lnttinvcols_subs_done:
    mov  r8,  [rsp + 0]                 // rows
    cmp  qword ptr [rsp + 72], 1
    jbe  .Lnttinvcols_next_strip
    mov  rax, [rsp + 32]
    mov  [rsp + 120], rax               // final ab_dst_base = strip_base_ptr
    mov  rcx, [rsp + 16]
    mov  [rsp + 56],  rcx               // final ab_dst_stride = row_stride_bytes
    cmp  qword ptr [rsp + 112], 1
    jne  .Lnttinvcols_ab_set_strided
    mov  rax, [rsp + 280]               // strip_buf_base
    mov  [rsp + 128], rax               // ab_src_base
    mov  qword ptr [rsp + 136], 64      // ab_src_stride = 64
    jmp  .Lnttinvcols_ab_init
.Lnttinvcols_ab_set_strided:
    mov  [rsp + 128], rax               // ab_src_base = strip_base_ptr
    mov  [rsp + 136], rcx               // ab_src_stride = row_stride_bytes

.Lnttinvcols_ab_init:
    // Top DIT stages above sub_rows = l1_sub_rows (final stage scatters + scales/canons directly to tile!)
    tzcnt r14, r8
    mov  rcx, [rsp + 264]               // k1
    sub  r14, rcx                       // stages above l1_sub_rows
    mov  r13, [rsp + 256]               // s_rows = l1_sub_rows
    inc  ecx
    mov  r12, r8
    shr  r12, cl                        // b_blocks = rows / (2 * l1_sub_rows)

.Lnttinvcols_ab_r4:
    cmp  r14, 2
    jb   .Lnttinvcols_ab_r2
    mov  rdx, [rsp + 136]               // ab_src_stride
    mov  rcx, r12
    shr  rcx, 1                         // b0 = rows / (4 * s_rows)
    mov  [rsp + 40], rcx
    mov  rax, r13
    imul rax, [rsp + 56]
    mov  [rsp + 48], rax                // dst_sub_stride
    mov  rbx, r13
    imul rbx, rdx                       // src_sub_stride
    xor  r8d, r8d
.Lnttinvcols_ab_r4_blk:
    mov  rax, r8
    shl  rax, 2
    mov  rcx, rax
    imul rax, rbx
    mov  r9,  [rsp + 128]
    add  r9,  rax                       // src_ptr
    imul rcx, [rsp + 48]
    mov  r15, [rsp + 120]
    add  r15, rcx                       // dst_ptr
    mov  r10, r13                       // >= 256, even
    mov  rcx, [rsp + 40]
    lea  rax, [rcx + r8]
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttinvcols_ab_r4_gen
    add  rax, rax
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttinvcols_ab_r4_gen_from2
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm26, zmm30
    cmp  r14, 2
    je   .Lnttinvcols_ab_r4_w1_fin
    cmp  qword ptr [rsp + 112], 1
    je   .Lnttinvcols_ab_r4_row_w1_red
    jmp  .Lnttinvcols_ab_r4_row_w1
.Lnttinvcols_ab_r4_w1_fin:
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_ab_r4_row_w1_sc
.p2align 4
.Lnttinvcols_ab_r4_row_w1:
    NTT_COLS_R4_LOAD8
    NTT_BFY2_W1    zmm0, zmm1, zmm4, zmm5
    NTT_DIT2_SHOUP zmm2, zmm3, zmm26, zmm27, zmm6, zmm7, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm2, zmm1, zmm3, zmm4, zmm6, zmm5, zmm7
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4 zmm4, zmm5, zmm6, zmm7
    NTT_COLS_R4_STORE8
    sub  r10, 2
    jnz  .Lnttinvcols_ab_r4_row_w1
    jmp  .Lnttinvcols_ab_r4_next

.p2align 4
.Lnttinvcols_ab_r4_row_w1_red:
    vmovapd zmm0, [r9]
    vmovapd zmm1, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11]
    vmovapd zmm3, [r11 + rbx]
    vmovapd zmm4, [r9 + 64]
    vmovapd zmm5, [r9 + rbx + 64]
    vmovapd zmm6, [r11 + 64]
    vmovapd zmm7, [r11 + rbx + 64]
    NTT_BFY2_W1    zmm0, zmm1, zmm4, zmm5
    NTT_DIT2_SHOUP zmm2, zmm3, zmm26, zmm27, zmm6, zmm7, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm2, zmm1, zmm3, zmm4, zmm6, zmm5, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    vmovapd [r9],           zmm0
    vmovapd [r9 + rbx],     zmm1
    vmovapd [r11],          zmm2
    vmovapd [r11 + rbx],    zmm3
    vmovapd [r9 + 64],      zmm4
    vmovapd [r9 + rbx + 64], zmm5
    vmovapd [r11 + 64],     zmm6
    vmovapd [r11 + rbx + 64], zmm7
    add  r9,  128
    sub  r10, 2
    jnz  .Lnttinvcols_ab_r4_row_w1_red
    jmp  .Lnttinvcols_ab_r4_next

.p2align 4
.Lnttinvcols_ab_r4_row_w1_sc:
    NTT_COLS_R4_LOAD8
    NTT_BFY2_W1    zmm0, zmm1, zmm4, zmm5
    NTT_DIT2_SHOUP zmm2, zmm3, zmm26, zmm27, zmm6, zmm7, zmm26, zmm27
    NTT_BFY4_W1    zmm0, zmm2, zmm1, zmm3, zmm4, zmm6, zmm5, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 288]{1to8}
    NTT_COLS_R4_STORE8
    sub  r10, 2
    jnz  .Lnttinvcols_ab_r4_row_w1_sc
    jmp  .Lnttinvcols_ab_r4_next

.Lnttinvcols_ab_r4_gen_from2:
    shr  rax, 1
.Lnttinvcols_ab_r4_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
    vmulpd       zmm27, zmm24, zmm30
    vmulpd       zmm14, zmm25, zmm30
    vmulpd       zmm15, zmm26, zmm30
    cmp  r14, 2
    je   .Lnttinvcols_ab_r4_gen_fin
    cmp  qword ptr [rsp + 112], 1
    je   .Lnttinvcols_ab_r4_row_red
    jmp  .Lnttinvcols_ab_r4_row
.Lnttinvcols_ab_r4_gen_fin:
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_ab_r4_row_sc
.p2align 4
.Lnttinvcols_ab_r4_row:
    NTT_COLS_R4_LOAD8
    NTT_DIT4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm1, zmm4, zmm5
    ZMM_CANON4   zmm2, zmm3, zmm6, zmm7
    NTT_COLS_R4_STORE8
    sub  r10, 2
    jnz  .Lnttinvcols_ab_r4_row
    jmp  .Lnttinvcols_ab_r4_next

.p2align 4
.Lnttinvcols_ab_r4_row_red:
    vmovapd zmm0, [r9]
    vmovapd zmm1, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovapd zmm2, [r11]
    vmovapd zmm3, [r11 + rbx]
    vmovapd zmm4, [r9 + 64]
    vmovapd zmm5, [r9 + rbx + 64]
    vmovapd zmm6, [r11 + 64]
    vmovapd zmm7, [r11 + rbx + 64]
    NTT_DIT4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm4, zmm5
    vmovapd [r9],            zmm0
    vmovapd [r9 + rbx],      zmm1
    vmovapd [r11],           zmm2
    vmovapd [r11 + rbx],     zmm3
    vmovapd [r9 + 64],       zmm4
    vmovapd [r9 + rbx + 64], zmm5
    vmovapd [r11 + 64],      zmm6
    vmovapd [r11 + rbx + 64], zmm7
    add  r9,  128
    sub  r10, 2
    jnz  .Lnttinvcols_ab_r4_row_red
    jmp  .Lnttinvcols_ab_r4_next

.p2align 4
.Lnttinvcols_ab_r4_row_sc:
    NTT_COLS_R4_LOAD8
    NTT_DIT4_SHOUP zmm0, zmm1, zmm25, zmm14, zmm2, zmm3, zmm26, zmm15, zmm4, zmm5, zmm25, zmm14, zmm6, zmm7, zmm26, zmm15
    NTT_DIT4_SHOUP zmm0, zmm2, zmm24, zmm27, zmm1, zmm3, zmm24, zmm27, zmm4, zmm6, zmm24, zmm27, zmm5, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm1, zmm4, zmm5
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 288]{1to8}
    NTT_COLS_R4_STORE8
    sub  r10, 2
    jnz  .Lnttinvcols_ab_r4_row_sc

.Lnttinvcols_ab_r4_next:
    inc  r8
    cmp  r8, [rsp + 40]
    jb   .Lnttinvcols_ab_r4_blk
    shl  r13, 2
    shr  r12, 2
    sub  r14, 2
    jmp  .Lnttinvcols_ab_r4

.Lnttinvcols_ab_r2:
    test r14, r14
    jz   .Lnttinvcols_next_strip
    mov  rdx, [rsp + 136]               // ab_src_stride
    mov  rax, r13
    imul rax, [rsp + 56]
    mov  [rsp + 48], rax                // dst_sub_stride
    mov  rbx, r13                       // >= 256, multiple of 4
    imul rbx, rdx                       // src_sub_stride
    xor  r8d, r8d
.Lnttinvcols_ab_r2_blk:
    mov  rax, r8
    add  rax, rax
    mov  rcx, rax
    imul rax, rbx
    mov  r9,  [rsp + 128]
    add  r9,  rax                       // src_ptr
    imul rcx, [rsp + 48]
    mov  r15, [rsp + 120]
    add  r15, rcx                       // dst_ptr
    mov  r10, r13
    lea  rax, [r12 + r8]
    mov  r11, 0x3FF0000000000000
    cmp  qword ptr [rsi + 8*rax], r11
    jne  .Lnttinvcols_ab_r2_gen
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_ab_r2_row_w1_sc
.p2align 4
.Lnttinvcols_ab_r2_row_w1:
    NTT_COLS_R2_LOAD8
    NTT_BFY4_W1 zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7
    ZMM_CANON4 zmm0, zmm1, zmm2, zmm3
    ZMM_CANON4 zmm4, zmm5, zmm6, zmm7
    NTT_COLS_R2_STORE8
    sub  r10, 4
    jnz  .Lnttinvcols_ab_r2_row_w1
    jmp  .Lnttinvcols_ab_r2_next

.p2align 4
.Lnttinvcols_ab_r2_row_w1_sc:
    NTT_COLS_R2_LOAD8
    NTT_BFY4_W1 zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7
    ZMM_RED4_SIGNED zmm0, zmm1, zmm2, zmm3
    ZMM_RED4_SIGNED zmm4, zmm5, zmm6, zmm7
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 288]{1to8}
    NTT_COLS_R2_STORE8
    sub  r10, 4
    jnz  .Lnttinvcols_ab_r2_row_w1_sc
    jmp  .Lnttinvcols_ab_r2_next

.Lnttinvcols_ab_r2_gen:
    vbroadcastsd zmm24, [rsi + 8*rax]
    vmulpd       zmm27, zmm24, zmm30
    cmp  qword ptr [rsp + 96], 0
    jne  .Lnttinvcols_ab_r2_row_sc
.p2align 4
.Lnttinvcols_ab_r2_row:
    NTT_COLS_R2_LOAD8
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm27, zmm2, zmm3, zmm24, zmm27, zmm4, zmm5, zmm24, zmm27, zmm6, zmm7, zmm24, zmm27
    ZMM_CANON4   zmm0, zmm2, zmm4, zmm6
    ZMM_CANON4   zmm1, zmm3, zmm5, zmm7
    NTT_COLS_R2_STORE8
    sub  r10, 4
    jnz  .Lnttinvcols_ab_r2_row
    jmp  .Lnttinvcols_ab_r2_next

.p2align 4
.Lnttinvcols_ab_r2_row_sc:
    NTT_COLS_R2_LOAD8
    NTT_DIT4_SHOUP zmm0, zmm1, zmm24, zmm27, zmm2, zmm3, zmm24, zmm27, zmm4, zmm5, zmm24, zmm27, zmm6, zmm7, zmm24, zmm27
    ZMM_RED4_SIGNED zmm0, zmm2, zmm4, zmm6
    ZMM_SCALE4_SHOUP zmm0, zmm1, zmm2, zmm3, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4, zmm5, zmm6, zmm7, qword ptr [rsp + 288]{1to8}
    NTT_COLS_R2_STORE8
    sub  r10, 4
    jnz  .Lnttinvcols_ab_r2_row_sc

.Lnttinvcols_ab_r2_next:
    inc  r8
    cmp  r8, r12
    jb   .Lnttinvcols_ab_r2_blk
    jmp  .Lnttinvcols_next_strip

    // Masked tail strip when rem_cols < 8
.Lnttinvcols_masked_strip:
    mov  edx, 0xFF
    bzhi edx, edx, r9d
    kmovw k7, edx

    mov  r8,  [rsp + 0]                 // rows
    tzcnt r14, r8                       // rem_stages
    mov  r13, 1                         // s_rows = 1
    mov  r12, r8
    shr  r12, 1                         // b_blocks_for_s = rows / 2

.Lnttinvcols_r16_check:
    cmp  r14, 4
    jb   .Lnttinvcols_rem_stages

    mov  rax, r12
    shr  rax, 3                         // b0 = rows / (16 * s_rows)
    mov  [rsp + 40], rax
    mov  rbx, r13
    imul rbx, [rsp + 16]                // sub_stride_bytes = s_rows * row_stride_bytes
    xor  r8d, r8d                       // j = 0 .. b0 - 1

.Lnttinvcols_r16_block:
    mov  [rsp + 48], r8
    mov  rax, r8
    shl  rax, 4
    imul rax, rbx
    mov  r9,  [rsp + 32]
    add  r9,  rax
    mov  r10, r13                       // r_rem = s_rows

.p2align 4
.Lnttinvcols_r16_row:
    mov  r11, r9
    vmovupd zmm0  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm1  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm2  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm3  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm4  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm5  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm6  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm7  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm8  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm9  {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm10 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm11 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm12 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm13 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm14 {k7}{z}, [r11]
    add  r11, rbx
    vmovupd zmm15 {k7}{z}, [r11]

    mov  rcx, [rsp + 40]                // b0
    lea  rax, [rcx + r8]
    shl  rax, 3
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_DIT4_LAZY zmm0, zmm1, zmm24, zmm2, zmm3, zmm25, zmm4, zmm5, zmm26, zmm6, zmm7, zmm27
    vbroadcastsd zmm24, [rsi + 8*rax + 32]
    vbroadcastsd zmm25, [rsi + 8*rax + 40]
    vbroadcastsd zmm26, [rsi + 8*rax + 48]
    vbroadcastsd zmm27, [rsi + 8*rax + 56]
    NTT_DIT4_LAZY zmm8, zmm9, zmm24, zmm10, zmm11, zmm25, zmm12, zmm13, zmm26, zmm14, zmm15, zmm27

    lea  rax, [rcx + r8]
    shl  rax, 2
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    vbroadcastsd zmm26, [rsi + 8*rax + 16]
    vbroadcastsd zmm27, [rsi + 8*rax + 24]
    NTT_DIT4_LAZY zmm0, zmm2,  zmm24, zmm1, zmm3,  zmm24, zmm4, zmm6,  zmm25, zmm5, zmm7,  zmm25
    NTT_DIT4_LAZY zmm8, zmm10, zmm26, zmm9, zmm11, zmm26, zmm12, zmm14, zmm27, zmm13, zmm15, zmm27
    ZMM_RED4_SIGNED zmm0, zmm4, zmm8, zmm12

    lea  rax, [rcx + r8]
    add  rax, rax
    vbroadcastsd zmm24, [rsi + 8*rax + 0]
    vbroadcastsd zmm25, [rsi + 8*rax + 8]
    NTT_DIT4_LAZY zmm0, zmm4,  zmm24, zmm1, zmm5,  zmm24, zmm2, zmm6,  zmm24, zmm3, zmm7,  zmm24
    NTT_DIT4_LAZY zmm8, zmm12, zmm25, zmm9, zmm13, zmm25, zmm10, zmm14, zmm25, zmm11, zmm15, zmm25

    lea  rax, [rcx + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    NTT_DIT4_LAZY zmm0, zmm8,  zmm24, zmm1, zmm9,  zmm24, zmm2, zmm10, zmm24, zmm3, zmm11, zmm24
    NTT_DIT4_LAZY zmm4, zmm12, zmm24, zmm5, zmm13, zmm24, zmm6, zmm14, zmm24, zmm7, zmm15, zmm24

    ZMM_CANON4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_CANON4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4 zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4 zmm12, zmm13, zmm14, zmm15

    mov  r11, r9
    vmovupd [r11] {k7}, zmm0
    add  r11, rbx
    vmovupd [r11] {k7}, zmm1
    add  r11, rbx
    vmovupd [r11] {k7}, zmm2
    add  r11, rbx
    vmovupd [r11] {k7}, zmm3
    add  r11, rbx
    vmovupd [r11] {k7}, zmm4
    add  r11, rbx
    vmovupd [r11] {k7}, zmm5
    add  r11, rbx
    vmovupd [r11] {k7}, zmm6
    add  r11, rbx
    vmovupd [r11] {k7}, zmm7
    add  r11, rbx
    vmovupd [r11] {k7}, zmm8
    add  r11, rbx
    vmovupd [r11] {k7}, zmm9
    add  r11, rbx
    vmovupd [r11] {k7}, zmm10
    add  r11, rbx
    vmovupd [r11] {k7}, zmm11
    add  r11, rbx
    vmovupd [r11] {k7}, zmm12
    add  r11, rbx
    vmovupd [r11] {k7}, zmm13
    add  r11, rbx
    vmovupd [r11] {k7}, zmm14
    add  r11, rbx
    vmovupd [r11] {k7}, zmm15

    add  r9, [rsp + 16]
    dec  r10
    jnz  .Lnttinvcols_r16_row

    mov  r8, [rsp + 48]
    inc  r8
    cmp  r8, [rsp + 40]
    jb   .Lnttinvcols_r16_block

    shl  r13, 4
    shr  r12, 4
    sub  r14, 4
    jmp  .Lnttinvcols_r16_check

.Lnttinvcols_rem_stages:
    cmp  r14, 2
    jb   .Lnttinvcols_r2
    mov  rcx, r12
    shr  rcx, 1                         // b0 = rows / (4 * s_rows)
    mov  [rsp + 40], rcx
    mov  rbx, r13
    imul rbx, [rsp + 16]
    xor  r8d, r8d
.Lnttinvcols_r4_block:
    mov  rax, r8
    shl  rax, 2
    imul rax, rbx
    mov  r9,  [rsp + 32]
    add  r9,  rax
    mov  r10, r13
    mov  rcx, [rsp + 40]
    lea  rax, [rcx + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    add  rax, rax
    vbroadcastsd zmm25, [rsi + 8*rax + 0]
    vbroadcastsd zmm26, [rsi + 8*rax + 8]
.Lnttinvcols_r4_row:
    vmovupd zmm0 {k7}{z}, [r9]
    vmovupd zmm1 {k7}{z}, [r9 + rbx]
    lea  r11, [r9 + 2*rbx]
    vmovupd zmm2 {k7}{z}, [r11]
    vmovupd zmm3 {k7}{z}, [r11 + rbx]
    NTT_DIT1 zmm0, zmm1, zmm25
    NTT_DIT1 zmm2, zmm3, zmm26
    NTT_DIT1 zmm0, zmm2, zmm24
    NTT_DIT1 zmm1, zmm3, zmm24
    vmovupd [r9]        {k7}, zmm0
    vmovupd [r9 + rbx]  {k7}, zmm1
    vmovupd [r11]       {k7}, zmm2
    vmovupd [r11 + rbx] {k7}, zmm3
    add  r9, [rsp + 16]
    dec  r10
    jnz  .Lnttinvcols_r4_row
    inc  r8
    cmp  r8, [rsp + 40]
    jb   .Lnttinvcols_r4_block
    shl  r13, 2
    shr  r12, 2
    sub  r14, 2

.Lnttinvcols_r2:
    test r14, r14
    jz   .Lnttinvcols_masked_scale
    mov  rbx, r13
    imul rbx, [rsp + 16]
    xor  r8d, r8d
.Lnttinvcols_r2_block:
    lea  rax, [r12 + r8]
    vbroadcastsd zmm24, [rsi + 8*rax]
    mov  rax, r8
    add  rax, rax
    imul rax, rbx
    mov  r9,  [rsp + 32]
    add  r9,  rax
    mov  r10, r13
.Lnttinvcols_r2_row:
    vmovupd zmm0 {k7}{z}, [r9]
    vmovupd zmm1 {k7}{z}, [r9 + rbx]
    NTT_DIT1 zmm0, zmm1, zmm24
    vmovupd [r9]       {k7}, zmm0
    vmovupd [r9 + rbx] {k7}, zmm1
    add  r9, [rsp + 16]
    dec  r10
    jnz  .Lnttinvcols_r2_row
    inc  r8
    cmp  r8, r12
    jb   .Lnttinvcols_r2_block

.Lnttinvcols_masked_scale:
    cmp  qword ptr [rsp + 96], 0
    je   .Lnttinvcols_next_strip
    mov  r11, [rsp + 32]
    mov  rdx, [rsp + 16]
    mov  rcx, [rsp + 0]
.Lnttinvcols_masked_sc_row:
    vmovupd zmm0 {k7}{z}, [r11]
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [r11] {k7}, zmm0
    add  r11, rdx
    dec  rcx
    jnz  .Lnttinvcols_masked_sc_row

.Lnttinvcols_next_strip:
    mov  rcx, [rsp + 24]
    add  rcx, 8
    cmp  rcx, [rsp + 8]
    jae  .Lnttinvcols_done
    mov  [rsp + 24], rcx
    jmp  .Lnttinvcols_strip_loop

.p2align 4
.Lnttinvcols_r16_entry:
    vbroadcastsd zmm29, [rcx + 0]       // p
    vbroadcastsd zmm30, [rcx + 8]       // inv_p
    vbroadcastsd zmm28, [rcx + 16]      // scale
    vpxorq       zmm31, zmm31, zmm31    // 0.0
    vmulsd       xmm16, xmm28, xmm30
    vmovsd       [rsp + 288], xmm16     // scale_wp = fl(scale * inv_p)
    mov  rax, [rcx + 16]
    mov  r15, 0x3FF0000000000000        // 1.0
    xor  r14d, r14d
    cmp  rax, r15
    setne r14b                          // need_scale
    mov  rdx, r9
    shl  rdx, 3                         // row_stride_bytes = cols * 8
    cmp  r9,  8
    jb   .Lnttinvcols_r16_tail
    vmovupd zmm20, [rsi + 0]
    vmovupd zmm21, [rsi + 64]
    vmulpd  zmm20, zmm20, zmm30
    vmulpd  zmm21, zmm21, zmm30
    vmovapd [rsp + 0],  zmm20
    vmovapd [rsp + 64], zmm21
    lea  rax, [rdx + 2*rdx]             // 3 * row_stride_bytes
    mov  rbx, rdx
    shl  rbx, 2                         // 4 * row_stride_bytes
    cmp  qword ptr [rsi + 8],  r15
    jne  .Lnttinvcols_r16_gen
    cmp  qword ptr [rsi + 16], r15
    jne  .Lnttinvcols_r16_gen
    cmp  qword ptr [rsi + 32], r15
    jne  .Lnttinvcols_r16_gen
    vbroadcastsd zmm24, [rsi + 48]
    vbroadcastsd zmm25, [rsi + 56]
    vbroadcastsd zmm26, [rsp + 48]
    vbroadcastsd zmm27, [rsp + 56]

.p2align 4
.Lnttinvcols_r16_loop_w1:
    vmovupd zmm0,  [rdi]
    vmovupd zmm1,  [rdi + rdx]
    vmovupd zmm2,  [rdi + 2*rdx]
    vmovupd zmm3,  [rdi + rax]
    lea  r10, [rdi + rbx]
    lea  r11, [rdi + 2*rbx]
    vmovupd zmm4,  [r10]
    vmovupd zmm5,  [r10 + rdx]
    vmovupd zmm6,  [r10 + 2*rdx]
    vmovupd zmm7,  [r10 + rax]
    vmovupd zmm8,  [r11]
    vmovupd zmm9,  [r11 + rdx]
    vmovupd zmm10, [r11 + 2*rdx]
    vmovupd zmm11, [r11 + rax]
    lea  r12, [r11 + rbx]
    vmovupd zmm12, [r12]
    vmovupd zmm13, [r12 + rdx]
    vmovupd zmm14, [r12 + 2*rdx]
    vmovupd zmm15, [r12 + rax]

    NTT_DIT4_SHOUP_MEM zmm0, zmm1, rsi+64, rsp+64, zmm2,  zmm3,  rsi+72,  rsp+72,  zmm4,  zmm5,  rsi+80,  rsp+80,  zmm6,  zmm7,  rsi+88,  rsp+88
    NTT_DIT4_SHOUP_MEM zmm8, zmm9, rsi+96, rsp+96, zmm10, zmm11, rsi+104, rsp+104, zmm12, zmm13, rsi+112, rsp+112, zmm14, zmm15, rsi+120, rsp+120

    NTT_BFY2_W1        zmm0, zmm2, zmm1, zmm3
    NTT_DIT2_SHOUP_MEM zmm4, zmm6, rsi+40, rsp+40, zmm5, zmm7, rsi+40, rsp+40
    NTT_DIT4_SHOUP     zmm8, zmm10, zmm24, zmm26, zmm9, zmm11, zmm24, zmm26, zmm12, zmm14, zmm25, zmm27, zmm13, zmm15, zmm25, zmm27
    ZMM_RED4_SIGNED    zmm0, zmm4, zmm8, zmm12

    NTT_BFY4_W1        zmm0, zmm4, zmm1, zmm5, zmm2, zmm6, zmm3, zmm7
    NTT_DIT4_SHOUP_MEM zmm8, zmm12, rsi+24, rsp+24, zmm9, zmm13, rsi+24, rsp+24, zmm10, zmm14, rsi+24, rsp+24, zmm11, zmm15, rsi+24, rsp+24

    NTT_BFY4_W1    zmm0, zmm8,  zmm1, zmm9,  zmm2, zmm10, zmm3, zmm11
    NTT_BFY4_W1    zmm4, zmm12, zmm5, zmm13, zmm6, zmm14, zmm7, zmm15

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7
    ZMM_RED4_SIGNED zmm8,  zmm9,  zmm10, zmm11
    ZMM_RED4_SIGNED zmm12, zmm13, zmm14, zmm15

    test r14, r14
    jz   .Lnttinvcols_r16_w1_noscl
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 288]{1to8}
    jmp  .Lnttinvcols_r16_w1_store

.Lnttinvcols_r16_w1_noscl:
    ZMM_FIX_NEG4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_FIX_NEG4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_FIX_NEG4 zmm8,  zmm9,  zmm10, zmm11
    ZMM_FIX_NEG4 zmm12, zmm13, zmm14, zmm15

.Lnttinvcols_r16_w1_store:
    vmovupd [rdi],         zmm0
    vmovupd [rdi + rdx],   zmm1
    vmovupd [rdi + 2*rdx], zmm2
    vmovupd [rdi + rax],   zmm3
    vmovupd [r10],         zmm4
    vmovupd [r10 + rdx],   zmm5
    vmovupd [r10 + 2*rdx], zmm6
    vmovupd [r10 + rax],   zmm7
    vmovupd [r11],         zmm8
    vmovupd [r11 + rdx],   zmm9
    vmovupd [r11 + 2*rdx], zmm10
    vmovupd [r11 + rax],   zmm11
    vmovupd [r12],         zmm12
    vmovupd [r12 + rdx],   zmm13
    vmovupd [r12 + 2*rdx], zmm14
    vmovupd [r12 + rax],   zmm15

    add  rdi, 64
    sub  r9,  8
    cmp  r9,  8
    jae  .Lnttinvcols_r16_loop_w1
    jmp  .Lnttinvcols_r16_tail

.Lnttinvcols_r16_gen:
    vbroadcastsd zmm24, [rsi + 16]
    vbroadcastsd zmm25, [rsi + 24]
    vbroadcastsd zmm26, [rsp + 16]
    vbroadcastsd zmm27, [rsp + 24]

.p2align 4
.Lnttinvcols_r16_loop:
    vmovupd zmm0,  [rdi]
    vmovupd zmm1,  [rdi + rdx]
    vmovupd zmm2,  [rdi + 2*rdx]
    vmovupd zmm3,  [rdi + rax]
    lea  r10, [rdi + rbx]
    lea  r11, [rdi + 2*rbx]
    vmovupd zmm4,  [r10]
    vmovupd zmm5,  [r10 + rdx]
    vmovupd zmm6,  [r10 + 2*rdx]
    vmovupd zmm7,  [r10 + rax]
    vmovupd zmm8,  [r11]
    vmovupd zmm9,  [r11 + rdx]
    vmovupd zmm10, [r11 + 2*rdx]
    vmovupd zmm11, [r11 + rax]
    lea  r12, [r11 + rbx]
    vmovupd zmm12, [r12]
    vmovupd zmm13, [r12 + rdx]
    vmovupd zmm14, [r12 + 2*rdx]
    vmovupd zmm15, [r12 + rax]

    NTT_DIT4_SHOUP_MEM zmm0, zmm1,  rsi+64, rsp+64, zmm2,  zmm3,  rsi+72,  rsp+72,  zmm4,  zmm5,  rsi+80,  rsp+80,  zmm6,  zmm7,  rsi+88,  rsp+88
    NTT_DIT4_SHOUP_MEM zmm8, zmm9,  rsi+96, rsp+96, zmm10, zmm11, rsi+104, rsp+104, zmm12, zmm13, rsi+112, rsp+112, zmm14, zmm15, rsi+120, rsp+120

    NTT_DIT4_SHOUP_MEM zmm0, zmm2,  rsi+32, rsp+32, zmm1,  zmm3,  rsi+32,  rsp+32,  zmm4,  zmm6,  rsi+40,  rsp+40,  zmm5,  zmm7,  rsi+40,  rsp+40
    NTT_DIT4_SHOUP_MEM zmm8, zmm10, rsi+48, rsp+48, zmm9,  zmm11, rsi+48,  rsp+48,  zmm12, zmm14, rsi+56,  rsp+56,  zmm13, zmm15, rsi+56,  rsp+56
    ZMM_RED4_SIGNED    zmm0, zmm4, zmm8, zmm12

    NTT_DIT4_SHOUP     zmm0, zmm4,  zmm24, zmm26, zmm1, zmm5,  zmm24, zmm26, zmm2, zmm6,  zmm24, zmm26, zmm3, zmm7,  zmm24, zmm26
    NTT_DIT4_SHOUP     zmm8, zmm12, zmm25, zmm27, zmm9, zmm13, zmm25, zmm27, zmm10, zmm14, zmm25, zmm27, zmm11, zmm15, zmm25, zmm27

    NTT_DIT4_SHOUP_MEM zmm0, zmm8,  rsi+8, rsp+8, zmm1, zmm9,  rsi+8, rsp+8, zmm2, zmm10, rsi+8, rsp+8, zmm3, zmm11, rsi+8, rsp+8
    NTT_DIT4_SHOUP_MEM zmm4, zmm12, rsi+8, rsp+8, zmm5, zmm13, rsi+8, rsp+8, zmm6, zmm14, rsi+8, rsp+8, zmm7, zmm15, rsi+8, rsp+8

    ZMM_RED4_SIGNED zmm0,  zmm1,  zmm2,  zmm3
    ZMM_RED4_SIGNED zmm4,  zmm5,  zmm6,  zmm7

    test r14, r14
    jz   .Lnttinvcols_r16_noscl
    ZMM_SCALE4_SHOUP zmm0,  zmm1,  zmm2,  zmm3,  qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm4,  zmm5,  zmm6,  zmm7,  qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm8,  zmm9,  zmm10, zmm11, qword ptr [rsp + 288]{1to8}
    ZMM_SCALE4_SHOUP zmm12, zmm13, zmm14, zmm15, qword ptr [rsp + 288]{1to8}
    jmp  .Lnttinvcols_r16_store

.Lnttinvcols_r16_noscl:
    ZMM_FIX_NEG4 zmm0,  zmm1,  zmm2,  zmm3
    ZMM_FIX_NEG4 zmm4,  zmm5,  zmm6,  zmm7
    ZMM_CANON4   zmm8,  zmm9,  zmm10, zmm11
    ZMM_CANON4   zmm12, zmm13, zmm14, zmm15

.Lnttinvcols_r16_store:
    vmovupd [rdi],         zmm0
    vmovupd [rdi + rdx],   zmm1
    vmovupd [rdi + 2*rdx], zmm2
    vmovupd [rdi + rax],   zmm3
    vmovupd [r10],         zmm4
    vmovupd [r10 + rdx],   zmm5
    vmovupd [r10 + 2*rdx], zmm6
    vmovupd [r10 + rax],   zmm7
    vmovupd [r11],         zmm8
    vmovupd [r11 + rdx],   zmm9
    vmovupd [r11 + 2*rdx], zmm10
    vmovupd [r11 + rax],   zmm11
    vmovupd [r12],         zmm12
    vmovupd [r12 + rdx],   zmm13
    vmovupd [r12 + 2*rdx], zmm14
    vmovupd [r12 + rax],   zmm15

    add  rdi, 64
    sub  r9,  8
    cmp  r9,  8
    jae  .Lnttinvcols_r16_loop

.Lnttinvcols_r16_tail:
    test r9,  r9
    jz   .Lnttinvcols_done
    mov  qword ptr [rsp + 0], 16
    mov  [rsp + 8],  r9
    mov  [rsp + 16], rdx
    mov  qword ptr [rsp + 24], 0
    mov  [rsp + 32], rdi
    mov  [rsp + 96], r14
    jmp  .Lnttinvcols_masked_strip

.Lnttinvcols_scale:
    mov  rcx, [rsp + 56]
    mov  rax, [rcx + 16]
    mov  rbx, 0x3FF0000000000000        // 1.0
    cmp  rax, rbx
    je   .Lnttinvcols_done

    mov  rcx, r8
    imul rcx, r9                        // total = rows * cols
    vmulpd zmm15, zmm28, zmm30          // scale_wp
    cmp  rcx, 32
    jb   .Lnttinvcols_scale8_check
.p2align 4
.Lnttinvcols_scale32:
    vmovupd zmm0, [rdi + 0]
    vmovupd zmm1, [rdi + 64]
    vmovupd zmm2, [rdi + 128]
    vmovupd zmm3, [rdi + 192]
    vmulpd       zmm16, zmm0, zmm28
    vmulpd       zmm17, zmm1, zmm28
    vmulpd       zmm18, zmm2, zmm28
    vmulpd       zmm19, zmm3, zmm28
    vmulpd       zmm20, zmm0, zmm15
    vmulpd       zmm21, zmm1, zmm15
    vmulpd       zmm22, zmm2, zmm15
    vmulpd       zmm23, zmm3, zmm15
    vfmsub213pd  zmm0,  zmm28, zmm16
    vfmsub213pd  zmm1,  zmm28, zmm17
    vfmsub213pd  zmm2,  zmm28, zmm18
    vfmsub213pd  zmm3,  zmm28, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    lea  rdi, [rdi + 256]
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lnttinvcols_scale32

.Lnttinvcols_scale8_check:
    cmp  rcx, 8
    jb   .Lnttinvcols_scale_tail
.Lnttinvcols_scale8:
    vmovupd zmm0, [rdi]
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [rdi], zmm0
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lnttinvcols_scale8

.Lnttinvcols_scale_tail:
    test rcx, rcx
    jz   .Lnttinvcols_done
    mov  eax, 0xFF
    bzhi eax, eax, ecx
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [rdi]
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [rdi] {k5}, zmm0

.Lnttinvcols_done:
    VEC_LEAVE

// [17] ntt_pmul(dst: rdi, a: rsi, b: rdx, cfg: rcx)
// NttVecCfg: n@0, p@8, inv_p@16, sub_second@24
// When sub_second != 0: cols = sub_second, dst[r*cols+c] = ((dst[r*cols+c] * a[r*cols+c]) mod p * b[r]) mod p
LOCAL_FN supi_k_ntt_pmul
    VEC_ENTER_PMUL
    mov  r8,  [rcx + 0]                 // n
    test r8,  r8
    jz   .Lnttpmul_ret

    vbroadcastsd zmm29, [rcx + 8]       // p
    vbroadcastsd zmm30, [rcx + 16]      // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0

    mov  r9,  [rcx + 24]                // sub_second (cols for row-twist mode)
    test r9,  r9
    jnz  .Lnttpmul_row_twist

    cmp  r8,  64
    jb   .Lnttpmul_check32
.p2align 4
.Lnttpmul_loop64:
    vmovupd zmm0,  [rsi + 0]
    vmovupd zmm1,  [rsi + 64]
    vmovupd zmm2,  [rsi + 128]
    vmovupd zmm3,  [rsi + 192]
    vmovupd zmm4,  [rsi + 256]
    vmovupd zmm5,  [rsi + 320]
    vmovupd zmm24, [rsi + 384]
    vmovupd zmm25, [rsi + 448]

    vmulpd       zmm16, zmm0,  [rdx + 0]
    vmulpd       zmm17, zmm1,  [rdx + 64]
    vmulpd       zmm18, zmm2,  [rdx + 128]
    vmulpd       zmm19, zmm3,  [rdx + 192]
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub132pd  zmm0,  zmm16, [rdx + 0]
    vfmsub132pd  zmm1,  zmm17, [rdx + 64]
    vfmsub132pd  zmm2,  zmm18, [rdx + 128]
    vfmsub132pd  zmm3,  zmm19, [rdx + 192]
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  [rdx + 256]
    vmulpd       zmm21, zmm5,  [rdx + 320]
    vmulpd       zmm22, zmm24, [rdx + 384]
    vmulpd       zmm23, zmm25, [rdx + 448]
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm20, zmm30
    vmulpd       zmm17, zmm21, zmm30
    vmulpd       zmm18, zmm22, zmm30
    vmulpd       zmm19, zmm23, zmm30
    vfmsub132pd  zmm4,  zmm20, [rdx + 256]
    vfmsub132pd  zmm5,  zmm21, [rdx + 320]
    vfmsub132pd  zmm24, zmm22, [rdx + 384]
    vfmsub132pd  zmm25, zmm23, [rdx + 448]
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vcmppd       k1, zmm4,  zmm31, 1
    vcmppd       k2, zmm5,  zmm31, 1
    vcmppd       k3, zmm24, zmm31, 1
    vcmppd       k4, zmm25, zmm31, 1
    vaddpd       zmm4  {k1}, zmm4,  zmm29
    vaddpd       zmm5  {k2}, zmm5,  zmm29
    vaddpd       zmm24 {k3}, zmm24, zmm29
    vaddpd       zmm25 {k4}, zmm25, zmm29

    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    vmovupd [rdi + 256], zmm4
    vmovupd [rdi + 320], zmm5
    vmovupd [rdi + 384], zmm24
    vmovupd [rdi + 448], zmm25

    lea  rsi, [rsi + 512]
    lea  rdx, [rdx + 512]
    lea  rdi, [rdi + 512]
    sub  r8,  64
    cmp  r8,  64
    jae  .Lnttpmul_loop64

.Lnttpmul_check32:
    cmp  r8,  32
    jb   .Lnttpmul_check8
.p2align 4
.Lnttpmul_loop32:
    vmovupd zmm0,  [rsi + 0]
    vmovupd zmm1,  [rsi + 64]
    vmovupd zmm2,  [rsi + 128]
    vmovupd zmm3,  [rsi + 192]
    vmovupd zmm4,  [rdx + 0]
    vmovupd zmm5,  [rdx + 64]
    vmovupd zmm24, [rdx + 128]
    vmovupd zmm25, [rdx + 192]

    vmulpd       zmm16, zmm0, zmm4
    vmulpd       zmm17, zmm1, zmm5
    vmulpd       zmm18, zmm2, zmm24
    vmulpd       zmm19, zmm3, zmm25
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub213pd  zmm0,  zmm4,  zmm16
    vfmsub213pd  zmm1,  zmm5,  zmm17
    vfmsub213pd  zmm2,  zmm24, zmm18
    vfmsub213pd  zmm3,  zmm25, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    lea  rsi, [rsi + 256]
    lea  rdx, [rdx + 256]
    lea  rdi, [rdi + 256]
    sub  r8,  32
    cmp  r8,  32
    jae  .Lnttpmul_loop32

.Lnttpmul_check8:
    cmp  r8,  8
    jb   .Lnttpmul_tail
.Lnttpmul_loop8:
    vmovupd zmm0, [rsi]
    vmovupd zmm1, [rdx]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    vmovupd [rdi], zmm0
    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 64]
    lea  rdi, [rdi + 64]
    sub  r8,  8
    cmp  r8,  8
    jae  .Lnttpmul_loop8

.Lnttpmul_tail:
    test r8,  r8
    jz   .Lnttpmul_done
    mov  eax, 0xFF
    bzhi eax, eax, r8d
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [rsi]
    vmovupd zmm1 {k5}{z}, [rdx]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    vmovupd [rdi] {k5}, zmm0
    jmp  .Lnttpmul_done

.Lnttpmul_row_twist:
    cmp  r8,  r9
    jb   .Lnttpmul_done
    cmp  r9,  64
    je   .Lnttpmul_tw64_row
    cmp  r9,  32
    jne  .Lnttpmul_tw_row
    cmp  r8,  64
    jb   .Lnttpmul_tw_row
.p2align 4
.Lnttpmul_tw32_pair:
    vbroadcastsd zmm26, [rdx + 0]
    vbroadcastsd zmm27, [rdx + 8]
    vmulpd       zmm28, zmm26, zmm30
    add  rdx, 16
    sub  r8,  64

    vmovupd zmm0,  [rdi + 0]
    vmovupd zmm1,  [rdi + 64]
    vmovupd zmm2,  [rdi + 128]
    vmovupd zmm3,  [rdi + 192]
    vmovupd zmm4,  [rdi + 256]
    vmovupd zmm5,  [rdi + 320]
    vmovupd zmm24, [rdi + 384]
    vmovupd zmm25, [rdi + 448]

    // Multiply 1 (tile * tw_tile0) overlapped across Row 0 (zmm0..3) and Row 1 (zmm4,5,24,25)
    vmulpd       zmm16, zmm0, [rsi + 0]
    vmulpd       zmm17, zmm1, [rsi + 64]
    vmulpd       zmm18, zmm2, [rsi + 128]
    vmulpd       zmm19, zmm3, [rsi + 192]
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub132pd  zmm0,  zmm16, [rsi + 0]
    vfmsub132pd  zmm1,  zmm17, [rsi + 64]
    vfmsub132pd  zmm2,  zmm18, [rsi + 128]
    vfmsub132pd  zmm3,  zmm19, [rsi + 192]
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  [rsi + 256]
    vmulpd       zmm21, zmm5,  [rsi + 320]
    vmulpd       zmm22, zmm24, [rsi + 384]
    vmulpd       zmm23, zmm25, [rsi + 448]
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm20, zmm30
    vmulpd       zmm17, zmm21, zmm30
    vmulpd       zmm18, zmm22, zmm30
    vmulpd       zmm19, zmm23, zmm30
    vfmsub132pd  zmm4,  zmm20, [rsi + 256]
    vfmsub132pd  zmm5,  zmm21, [rsi + 320]
    vfmsub132pd  zmm24, zmm22, [rsi + 384]
    vfmsub132pd  zmm25, zmm23, [rsi + 448]
    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29

    // Multiply 2 (* row_scale[0] and * row_scale[1]) overlapped across Row 0 and Row 1
    vmulpd       zmm16, zmm0, zmm26
    vmulpd       zmm17, zmm1, zmm26
    vmulpd       zmm18, zmm2, zmm26
    vmulpd       zmm19, zmm3, zmm26
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vmulpd       zmm20, zmm0, zmm28
    vmulpd       zmm21, zmm1, zmm28
    vmulpd       zmm22, zmm2, zmm28
    vmulpd       zmm23, zmm3, zmm28
    vmulpd       zmm28, zmm27, zmm30
    vfmsub213pd  zmm0,  zmm26, zmm16
    vfmsub213pd  zmm1,  zmm26, zmm17
    vfmsub213pd  zmm2,  zmm26, zmm18
    vfmsub213pd  zmm3,  zmm26, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  zmm27
    vmulpd       zmm21, zmm5,  zmm27
    vmulpd       zmm22, zmm24, zmm27
    vmulpd       zmm23, zmm25, zmm27
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm4,  zmm28
    vmulpd       zmm17, zmm5,  zmm28
    vmulpd       zmm18, zmm24, zmm28
    vmulpd       zmm19, zmm25, zmm28
    vfmsub213pd  zmm4,  zmm27, zmm20
    vfmsub213pd  zmm5,  zmm27, zmm21
    vfmsub213pd  zmm24, zmm27, zmm22
    vfmsub213pd  zmm25, zmm27, zmm23
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3

    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vcmppd       k1, zmm4,  zmm31, 1
    vcmppd       k2, zmm5,  zmm31, 1
    vcmppd       k3, zmm24, zmm31, 1
    vcmppd       k4, zmm25, zmm31, 1
    vaddpd       zmm4  {k1}, zmm4,  zmm29
    vaddpd       zmm5  {k2}, zmm5,  zmm29
    vaddpd       zmm24 {k3}, zmm24, zmm29
    vaddpd       zmm25 {k4}, zmm25, zmm29
    vmovupd [rdi + 256], zmm4
    vmovupd [rdi + 320], zmm5
    vmovupd [rdi + 384], zmm24
    vmovupd [rdi + 448], zmm25

    lea  rsi, [rsi + 512]
    lea  rdi, [rdi + 512]
    cmp  r8,  64
    jae  .Lnttpmul_tw32_pair
    cmp  r8,  32
    jb   .Lnttpmul_done
    jmp  .Lnttpmul_tw_row

.p2align 4
.Lnttpmul_tw64_row:
    vbroadcastsd zmm28, [rdx]
    vmulpd       zmm27, zmm28, zmm30
    add  rdx, 8
    sub  r8,  64

    vmovupd zmm0,  [rdi + 0]
    vmovupd zmm1,  [rdi + 64]
    vmovupd zmm2,  [rdi + 128]
    vmovupd zmm3,  [rdi + 192]
    vmovupd zmm4,  [rdi + 256]
    vmovupd zmm5,  [rdi + 320]
    vmovupd zmm24, [rdi + 384]
    vmovupd zmm25, [rdi + 448]

    vmulpd       zmm16, zmm0,  [rsi + 0]
    vmulpd       zmm17, zmm1,  [rsi + 64]
    vmulpd       zmm18, zmm2,  [rsi + 128]
    vmulpd       zmm19, zmm3,  [rsi + 192]
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub132pd  zmm0,  zmm16, [rsi + 0]
    vfmsub132pd  zmm1,  zmm17, [rsi + 64]
    vfmsub132pd  zmm2,  zmm18, [rsi + 128]
    vfmsub132pd  zmm3,  zmm19, [rsi + 192]
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  [rsi + 256]
    vmulpd       zmm21, zmm5,  [rsi + 320]
    vmulpd       zmm22, zmm24, [rsi + 384]
    vmulpd       zmm23, zmm25, [rsi + 448]
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm20, zmm30
    vmulpd       zmm17, zmm21, zmm30
    vmulpd       zmm18, zmm22, zmm30
    vmulpd       zmm19, zmm23, zmm30
    vfmsub132pd  zmm4,  zmm20, [rsi + 256]
    vfmsub132pd  zmm5,  zmm21, [rsi + 320]
    vfmsub132pd  zmm24, zmm22, [rsi + 384]
    vfmsub132pd  zmm25, zmm23, [rsi + 448]
    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29

    vmulpd       zmm16, zmm0,  zmm28
    vmulpd       zmm17, zmm1,  zmm28
    vmulpd       zmm18, zmm2,  zmm28
    vmulpd       zmm19, zmm3,  zmm28
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vmulpd       zmm20, zmm0,  zmm27
    vmulpd       zmm21, zmm1,  zmm27
    vmulpd       zmm22, zmm2,  zmm27
    vmulpd       zmm23, zmm3,  zmm27
    vfmsub213pd  zmm0,  zmm28, zmm16
    vfmsub213pd  zmm1,  zmm28, zmm17
    vfmsub213pd  zmm2,  zmm28, zmm18
    vfmsub213pd  zmm3,  zmm28, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  zmm28
    vmulpd       zmm21, zmm5,  zmm28
    vmulpd       zmm22, zmm24, zmm28
    vmulpd       zmm23, zmm25, zmm28
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm4,  zmm27
    vmulpd       zmm17, zmm5,  zmm27
    vmulpd       zmm18, zmm24, zmm27
    vmulpd       zmm19, zmm25, zmm27
    vfmsub213pd  zmm4,  zmm28, zmm20
    vfmsub213pd  zmm5,  zmm28, zmm21
    vfmsub213pd  zmm24, zmm28, zmm22
    vfmsub213pd  zmm25, zmm28, zmm23
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vcmppd       k1, zmm4,  zmm31, 1
    vcmppd       k2, zmm5,  zmm31, 1
    vcmppd       k3, zmm24, zmm31, 1
    vcmppd       k4, zmm25, zmm31, 1
    vaddpd       zmm4  {k1}, zmm4,  zmm29
    vaddpd       zmm5  {k2}, zmm5,  zmm29
    vaddpd       zmm24 {k3}, zmm24, zmm29
    vaddpd       zmm25 {k4}, zmm25, zmm29

    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    vmovupd [rdi + 256], zmm4
    vmovupd [rdi + 320], zmm5
    vmovupd [rdi + 384], zmm24
    vmovupd [rdi + 448], zmm25

    lea  rsi, [rsi + 512]
    lea  rdi, [rdi + 512]
    cmp  r8,  64
    jae  .Lnttpmul_tw64_row
    jmp  .Lnttpmul_done

.Lnttpmul_tw_row:
    vbroadcastsd zmm28, [rdx]
    vmulpd       zmm27, zmm28, zmm30
    add  rdx, 8
    sub  r8,  r9
    mov  r10, r9
    cmp  r10, 64
    jb   .Lnttpmul_tw_check32
.p2align 4
.Lnttpmul_tw_loop64:
    vmovupd zmm0,  [rdi + 0]
    vmovupd zmm1,  [rdi + 64]
    vmovupd zmm2,  [rdi + 128]
    vmovupd zmm3,  [rdi + 192]
    vmovupd zmm4,  [rdi + 256]
    vmovupd zmm5,  [rdi + 320]
    vmovupd zmm24, [rdi + 384]
    vmovupd zmm25, [rdi + 448]

    vmulpd       zmm16, zmm0,  [rsi + 0]
    vmulpd       zmm17, zmm1,  [rsi + 64]
    vmulpd       zmm18, zmm2,  [rsi + 128]
    vmulpd       zmm19, zmm3,  [rsi + 192]
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub132pd  zmm0,  zmm16, [rsi + 0]
    vfmsub132pd  zmm1,  zmm17, [rsi + 64]
    vfmsub132pd  zmm2,  zmm18, [rsi + 128]
    vfmsub132pd  zmm3,  zmm19, [rsi + 192]
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  [rsi + 256]
    vmulpd       zmm21, zmm5,  [rsi + 320]
    vmulpd       zmm22, zmm24, [rsi + 384]
    vmulpd       zmm23, zmm25, [rsi + 448]
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm20, zmm30
    vmulpd       zmm17, zmm21, zmm30
    vmulpd       zmm18, zmm22, zmm30
    vmulpd       zmm19, zmm23, zmm30
    vfmsub132pd  zmm4,  zmm20, [rsi + 256]
    vfmsub132pd  zmm5,  zmm21, [rsi + 320]
    vfmsub132pd  zmm24, zmm22, [rsi + 384]
    vfmsub132pd  zmm25, zmm23, [rsi + 448]
    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29

    vmulpd       zmm16, zmm0,  zmm28
    vmulpd       zmm17, zmm1,  zmm28
    vmulpd       zmm18, zmm2,  zmm28
    vmulpd       zmm19, zmm3,  zmm28
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vmulpd       zmm20, zmm0,  zmm27
    vmulpd       zmm21, zmm1,  zmm27
    vmulpd       zmm22, zmm2,  zmm27
    vmulpd       zmm23, zmm3,  zmm27
    vfmsub213pd  zmm0,  zmm28, zmm16
    vfmsub213pd  zmm1,  zmm28, zmm17
    vfmsub213pd  zmm2,  zmm28, zmm18
    vfmsub213pd  zmm3,  zmm28, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29

    vmulpd       zmm20, zmm4,  zmm28
    vmulpd       zmm21, zmm5,  zmm28
    vmulpd       zmm22, zmm24, zmm28
    vmulpd       zmm23, zmm25, zmm28
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vmulpd       zmm16, zmm4,  zmm27
    vmulpd       zmm17, zmm5,  zmm27
    vmulpd       zmm18, zmm24, zmm27
    vmulpd       zmm19, zmm25, zmm27
    vfmsub213pd  zmm4,  zmm28, zmm20
    vfmsub213pd  zmm5,  zmm28, zmm21
    vfmsub213pd  zmm24, zmm28, zmm22
    vfmsub213pd  zmm25, zmm28, zmm23
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    vrndscalepd  zmm16, zmm16, 8
    vrndscalepd  zmm17, zmm17, 8
    vrndscalepd  zmm18, zmm18, 8
    vrndscalepd  zmm19, zmm19, 8
    vfnmadd231pd zmm20, zmm16, zmm29
    vfnmadd231pd zmm21, zmm17, zmm29
    vfnmadd231pd zmm22, zmm18, zmm29
    vfnmadd231pd zmm23, zmm19, zmm29
    vaddpd       zmm4,  zmm20, zmm4
    vaddpd       zmm5,  zmm21, zmm5
    vaddpd       zmm24, zmm22, zmm24
    vaddpd       zmm25, zmm23, zmm25
    vcmppd       k1, zmm4,  zmm31, 1
    vcmppd       k2, zmm5,  zmm31, 1
    vcmppd       k3, zmm24, zmm31, 1
    vcmppd       k4, zmm25, zmm31, 1
    vaddpd       zmm4  {k1}, zmm4,  zmm29
    vaddpd       zmm5  {k2}, zmm5,  zmm29
    vaddpd       zmm24 {k3}, zmm24, zmm29
    vaddpd       zmm25 {k4}, zmm25, zmm29

    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    vmovupd [rdi + 256], zmm4
    vmovupd [rdi + 320], zmm5
    vmovupd [rdi + 384], zmm24
    vmovupd [rdi + 448], zmm25

    lea  rsi, [rsi + 512]
    lea  rdi, [rdi + 512]
    sub  r10, 64
    cmp  r10, 64
    jae  .Lnttpmul_tw_loop64

.Lnttpmul_tw_check32:
    cmp  r10, 32
    jb   .Lnttpmul_tw_check8
.p2align 4
.Lnttpmul_tw_loop32:
    vmovupd zmm0,  [rdi + 0]
    vmovupd zmm1,  [rdi + 64]
    vmovupd zmm2,  [rdi + 128]
    vmovupd zmm3,  [rdi + 192]
    vmovupd zmm4,  [rsi + 0]
    vmovupd zmm5,  [rsi + 64]
    vmovupd zmm24, [rsi + 128]
    vmovupd zmm25, [rsi + 192]

    vmulpd       zmm16, zmm0, zmm4
    vmulpd       zmm17, zmm1, zmm5
    vmulpd       zmm18, zmm2, zmm24
    vmulpd       zmm19, zmm3, zmm25
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub213pd  zmm0,  zmm4,  zmm16
    vfmsub213pd  zmm1,  zmm5,  zmm17
    vfmsub213pd  zmm2,  zmm24, zmm18
    vfmsub213pd  zmm3,  zmm25, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3

    vmulpd       zmm16, zmm0, zmm28
    vmulpd       zmm17, zmm1, zmm28
    vmulpd       zmm18, zmm2, zmm28
    vmulpd       zmm19, zmm3, zmm28
    vmulpd       zmm20, zmm0, zmm27
    vmulpd       zmm21, zmm1, zmm27
    vmulpd       zmm22, zmm2, zmm27
    vmulpd       zmm23, zmm3, zmm27
    vfmsub213pd  zmm0,  zmm28, zmm16
    vfmsub213pd  zmm1,  zmm28, zmm17
    vfmsub213pd  zmm2,  zmm28, zmm18
    vfmsub213pd  zmm3,  zmm28, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    lea  rsi, [rsi + 256]
    lea  rdi, [rdi + 256]
    sub  r10, 32
    cmp  r10, 32
    jae  .Lnttpmul_tw_loop32

.Lnttpmul_tw_check8:
    cmp  r10, 8
    jb   .Lnttpmul_tw_tail
.Lnttpmul_tw_loop8:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [rdi], zmm0
    lea  rsi, [rsi + 64]
    lea  rdi, [rdi + 64]
    sub  r10, 8
    cmp  r10, 8
    jae  .Lnttpmul_tw_loop8

.Lnttpmul_tw_tail:
    test r10, r10
    jz   .Lnttpmul_tw_next
    mov  eax, 0xFF
    bzhi eax, eax, r10d
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [rdi]
    vmovupd zmm1 {k5}{z}, [rsi]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    vmovupd [rdi] {k5}, zmm0
    lea  rsi, [rsi + 8*r10]
    lea  rdi, [rdi + 8*r10]
.Lnttpmul_tw_next:
    cmp  r8,  r9
    jae  .Lnttpmul_tw_row

.Lnttpmul_done:
.Lnttpmul_ret:
    VEC_LEAVE_PMUL

// [18] ntt_pmuladd(dst: rdi, ptrs: rsi /* &[a1,b1,a2,b2] */, cfg: rdx)
// When b1 == null: dst[i] = (a1[i] +/- (a2[i] * b2[i]) mod p) mod p
LOCAL_FN supi_k_ntt_pmuladd
    VEC_ENTER 0
    mov  rcx, [rdx + 0]                 // n
    test rcx, rcx
    jz   .Lnttpmuladd_done

    mov  r8,  [rsi + 0]                 // a1
    mov  r9,  [rsi + 8]                 // b1
    mov  r10, [rsi + 16]                // a2
    mov  r11, [rsi + 24]                // b2
    mov  r12, [rdx + 24]                // sub_second

    vbroadcastsd zmm29, [rdx + 8]       // p
    vbroadcastsd zmm30, [rdx + 16]      // inv_p
    vpxorq       zmm31, zmm31, zmm31    // 0.0

    test r9,  r9
    jz   .Lnttpmuladd_acc

    cmp  rcx, 32
    jb   .Lnttpmuladd_check16
    test r12, r12
    jnz  .Lnttpmuladd_loop32_sub

.p2align 4
.Lnttpmuladd_loop32_add:
    vmovupd zmm0,  [r8 + 0]
    vmovupd zmm1,  [r8 + 64]
    vmovupd zmm2,  [r8 + 128]
    vmovupd zmm3,  [r8 + 192]
    vmovupd zmm4,  [r10 + 0]
    vmovupd zmm5,  [r10 + 64]
    vmovupd zmm6,  [r10 + 128]
    vmovupd zmm7,  [r10 + 192]
    vmovupd zmm8,  [r9 + 0]
    vmovupd zmm9,  [r9 + 64]
    vmovupd zmm10, [r9 + 128]
    vmovupd zmm11, [r9 + 192]
    vmovupd zmm12, [r11 + 0]
    vmovupd zmm13, [r11 + 64]
    vmovupd zmm14, [r11 + 128]
    vmovupd zmm15, [r11 + 192]

    vmulpd       zmm16, zmm0, zmm8
    vmulpd       zmm17, zmm1, zmm9
    vmulpd       zmm18, zmm2, zmm10
    vmulpd       zmm19, zmm3, zmm11
    vmulpd       zmm24, zmm4, zmm12
    vmulpd       zmm25, zmm5, zmm13
    vmulpd       zmm26, zmm6, zmm14
    vmulpd       zmm27, zmm7, zmm15

    vfmsub213pd  zmm0,  zmm8,  zmm16
    vfmsub213pd  zmm1,  zmm9,  zmm17
    vfmsub213pd  zmm2,  zmm10, zmm18
    vfmsub213pd  zmm3,  zmm11, zmm19
    vfmsub213pd  zmm4,  zmm12, zmm24
    vfmsub213pd  zmm5,  zmm13, zmm25
    vfmsub213pd  zmm6,  zmm14, zmm26
    vfmsub213pd  zmm7,  zmm15, zmm27

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vmulpd       zmm8,  zmm24, zmm30
    vmulpd       zmm9,  zmm25, zmm30
    vmulpd       zmm10, zmm26, zmm30
    vmulpd       zmm11, zmm27, zmm30

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm8,  zmm8,  8
    vrndscalepd  zmm9,  zmm9,  8
    vrndscalepd  zmm10, zmm10, 8
    vrndscalepd  zmm11, zmm11, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vfnmadd231pd zmm24, zmm8,  zmm29
    vfnmadd231pd zmm25, zmm9,  zmm29
    vfnmadd231pd zmm26, zmm10, zmm29
    vfnmadd231pd zmm27, zmm11, zmm29

    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vaddpd       zmm4,  zmm24, zmm4
    vaddpd       zmm5,  zmm25, zmm5
    vaddpd       zmm6,  zmm26, zmm6
    vaddpd       zmm7,  zmm27, zmm7

    ZMM_CANON8_NEG

    ZMM_ADD_MOD zmm0, zmm0, zmm4, k1
    ZMM_ADD_MOD zmm1, zmm1, zmm5, k2
    ZMM_ADD_MOD zmm2, zmm2, zmm6, k3
    ZMM_ADD_MOD zmm3, zmm3, zmm7, k4
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    lea  r8,  [r8 + 256]
    lea  r9,  [r9 + 256]
    lea  r10, [r10 + 256]
    lea  r11, [r11 + 256]
    lea  rdi, [rdi + 256]
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lnttpmuladd_loop32_add
    jmp  .Lnttpmuladd_check16

.p2align 4
.Lnttpmuladd_loop32_sub:
    vmovupd zmm0,  [r8 + 0]
    vmovupd zmm1,  [r8 + 64]
    vmovupd zmm2,  [r8 + 128]
    vmovupd zmm3,  [r8 + 192]
    vmovupd zmm4,  [r10 + 0]
    vmovupd zmm5,  [r10 + 64]
    vmovupd zmm6,  [r10 + 128]
    vmovupd zmm7,  [r10 + 192]
    vmovupd zmm8,  [r9 + 0]
    vmovupd zmm9,  [r9 + 64]
    vmovupd zmm10, [r9 + 128]
    vmovupd zmm11, [r9 + 192]
    vmovupd zmm12, [r11 + 0]
    vmovupd zmm13, [r11 + 64]
    vmovupd zmm14, [r11 + 128]
    vmovupd zmm15, [r11 + 192]

    vmulpd       zmm16, zmm0, zmm8
    vmulpd       zmm17, zmm1, zmm9
    vmulpd       zmm18, zmm2, zmm10
    vmulpd       zmm19, zmm3, zmm11
    vmulpd       zmm24, zmm4, zmm12
    vmulpd       zmm25, zmm5, zmm13
    vmulpd       zmm26, zmm6, zmm14
    vmulpd       zmm27, zmm7, zmm15

    vfmsub213pd  zmm0,  zmm8,  zmm16
    vfmsub213pd  zmm1,  zmm9,  zmm17
    vfmsub213pd  zmm2,  zmm10, zmm18
    vfmsub213pd  zmm3,  zmm11, zmm19
    vfmsub213pd  zmm4,  zmm12, zmm24
    vfmsub213pd  zmm5,  zmm13, zmm25
    vfmsub213pd  zmm6,  zmm14, zmm26
    vfmsub213pd  zmm7,  zmm15, zmm27

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vmulpd       zmm8,  zmm24, zmm30
    vmulpd       zmm9,  zmm25, zmm30
    vmulpd       zmm10, zmm26, zmm30
    vmulpd       zmm11, zmm27, zmm30

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm8,  zmm8,  8
    vrndscalepd  zmm9,  zmm9,  8
    vrndscalepd  zmm10, zmm10, 8
    vrndscalepd  zmm11, zmm11, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vfnmadd231pd zmm24, zmm8,  zmm29
    vfnmadd231pd zmm25, zmm9,  zmm29
    vfnmadd231pd zmm26, zmm10, zmm29
    vfnmadd231pd zmm27, zmm11, zmm29

    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vaddpd       zmm4,  zmm24, zmm4
    vaddpd       zmm5,  zmm25, zmm5
    vaddpd       zmm6,  zmm26, zmm6
    vaddpd       zmm7,  zmm27, zmm7

    ZMM_CANON8_NEG

    ZMM_SUB_MOD zmm0, zmm0, zmm4, k1
    ZMM_SUB_MOD zmm1, zmm1, zmm5, k2
    ZMM_SUB_MOD zmm2, zmm2, zmm6, k3
    ZMM_SUB_MOD zmm3, zmm3, zmm7, k4
    vmovupd [rdi + 0],   zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    lea  r8,  [r8 + 256]
    lea  r9,  [r9 + 256]
    lea  r10, [r10 + 256]
    lea  r11, [r11 + 256]
    lea  rdi, [rdi + 256]
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lnttpmuladd_loop32_sub

.Lnttpmuladd_check16:
    cmp  rcx, 16
    jb   .Lnttpmuladd_check8
    test r12, r12
    jnz  .Lnttpmuladd_loop16_sub

.p2align 4
.Lnttpmuladd_loop16_add:
    vmovupd zmm0, [r8 + 0]
    vmovupd zmm1, [r8 + 64]
    vmovupd zmm2, [r10 + 0]
    vmovupd zmm3, [r10 + 64]
    vmovupd zmm4, [r9 + 0]
    vmovupd zmm5, [r9 + 64]
    vmovupd zmm6, [r11 + 0]
    vmovupd zmm7, [r11 + 64]

    vmulpd       zmm16, zmm0, zmm4
    vmulpd       zmm17, zmm1, zmm5
    vmulpd       zmm18, zmm2, zmm6
    vmulpd       zmm19, zmm3, zmm7
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub213pd  zmm0,  zmm4, zmm16
    vfmsub213pd  zmm1,  zmm5, zmm17
    vfmsub213pd  zmm2,  zmm6, zmm18
    vfmsub213pd  zmm3,  zmm7, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    ZMM_ADD_MOD zmm0, zmm0, zmm2, k1
    ZMM_ADD_MOD zmm1, zmm1, zmm3, k2
    vmovupd [rdi + 0],  zmm0
    vmovupd [rdi + 64], zmm1
    lea  r8,  [r8 + 128]
    lea  r9,  [r9 + 128]
    lea  r10, [r10 + 128]
    lea  r11, [r11 + 128]
    lea  rdi, [rdi + 128]
    sub  rcx, 16
    cmp  rcx, 16
    jae  .Lnttpmuladd_loop16_add
    jmp  .Lnttpmuladd_check8

.p2align 4
.Lnttpmuladd_loop16_sub:
    vmovupd zmm0, [r8 + 0]
    vmovupd zmm1, [r8 + 64]
    vmovupd zmm2, [r10 + 0]
    vmovupd zmm3, [r10 + 64]
    vmovupd zmm4, [r9 + 0]
    vmovupd zmm5, [r9 + 64]
    vmovupd zmm6, [r11 + 0]
    vmovupd zmm7, [r11 + 64]

    vmulpd       zmm16, zmm0, zmm4
    vmulpd       zmm17, zmm1, zmm5
    vmulpd       zmm18, zmm2, zmm6
    vmulpd       zmm19, zmm3, zmm7
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub213pd  zmm0,  zmm4, zmm16
    vfmsub213pd  zmm1,  zmm5, zmm17
    vfmsub213pd  zmm2,  zmm6, zmm18
    vfmsub213pd  zmm3,  zmm7, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    ZMM_SUB_MOD zmm0, zmm0, zmm2, k1
    ZMM_SUB_MOD zmm1, zmm1, zmm3, k2
    vmovupd [rdi + 0],  zmm0
    vmovupd [rdi + 64], zmm1
    lea  r8,  [r8 + 128]
    lea  r9,  [r9 + 128]
    lea  r10, [r10 + 128]
    lea  r11, [r11 + 128]
    lea  rdi, [rdi + 128]
    sub  rcx, 16
    cmp  rcx, 16
    jae  .Lnttpmuladd_loop16_sub

.Lnttpmuladd_check8:
    cmp  rcx, 8
    jb   .Lnttpmuladd_tail
    vmovupd zmm0, [r8]
    vmovupd zmm1, [r9]
    vmovupd zmm2, [r10]
    vmovupd zmm3, [r11]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    ZMM_MUL_MOD zmm2, zmm3, zmm17, zmm21, k2
    test r12, r12
    jnz  .Lnttpmuladd_sub8
    ZMM_ADD_MOD zmm0, zmm0, zmm2, k1
    jmp  .Lnttpmuladd_store8
.Lnttpmuladd_sub8:
    ZMM_SUB_MOD zmm0, zmm0, zmm2, k1
.Lnttpmuladd_store8:
    vmovupd [rdi], zmm0
    lea  r8,  [r8 + 64]
    lea  r9,  [r9 + 64]
    lea  r10, [r10 + 64]
    lea  r11, [r11 + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 8

.Lnttpmuladd_tail:
    test rcx, rcx
    jz   .Lnttpmuladd_done
    mov  eax, 0xFF
    bzhi eax, eax, ecx
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [r8]
    vmovupd zmm1 {k5}{z}, [r9]
    vmovupd zmm2 {k5}{z}, [r10]
    vmovupd zmm3 {k5}{z}, [r11]
    ZMM_MUL_MOD zmm0, zmm1, zmm16, zmm20, k1
    ZMM_MUL_MOD zmm2, zmm3, zmm17, zmm21, k2
    test r12, r12
    jnz  .Lnttpmuladd_sub_t
    ZMM_ADD_MOD zmm0, zmm0, zmm2, k1
    jmp  .Lnttpmuladd_store_t
.Lnttpmuladd_sub_t:
    ZMM_SUB_MOD zmm0, zmm0, zmm2, k1
.Lnttpmuladd_store_t:
    vmovupd [rdi] {k5}, zmm0
    jmp  .Lnttpmuladd_done

.Lnttpmuladd_acc:
    cmp  rcx, 64
    jb   .Lnttpmuladd_acc_check32
    test r12, r12
    jnz  .Lnttpmuladd_acc_loop64_sub

.p2align 4
.Lnttpmuladd_acc_loop64_add:
    vmovupd zmm0,  [r10 + 0]
    vmovupd zmm1,  [r10 + 64]
    vmovupd zmm2,  [r10 + 128]
    vmovupd zmm3,  [r10 + 192]
    vmovupd zmm4,  [r10 + 256]
    vmovupd zmm5,  [r10 + 320]
    vmovupd zmm6,  [r10 + 384]
    vmovupd zmm7,  [r10 + 448]
    vmovupd zmm8,  [r11 + 0]
    vmovupd zmm9,  [r11 + 64]
    vmovupd zmm10, [r11 + 128]
    vmovupd zmm11, [r11 + 192]
    vmovupd zmm12, [r11 + 256]
    vmovupd zmm13, [r11 + 320]
    vmovupd zmm14, [r11 + 384]
    vmovupd zmm15, [r11 + 448]

    vmulpd       zmm16, zmm0, zmm8
    vmulpd       zmm17, zmm1, zmm9
    vmulpd       zmm18, zmm2, zmm10
    vmulpd       zmm19, zmm3, zmm11
    vmulpd       zmm24, zmm4, zmm12
    vmulpd       zmm25, zmm5, zmm13
    vmulpd       zmm26, zmm6, zmm14
    vmulpd       zmm27, zmm7, zmm15

    vfmsub213pd  zmm0,  zmm8,  zmm16
    vfmsub213pd  zmm1,  zmm9,  zmm17
    vfmsub213pd  zmm2,  zmm10, zmm18
    vfmsub213pd  zmm3,  zmm11, zmm19
    vfmsub213pd  zmm4,  zmm12, zmm24
    vfmsub213pd  zmm5,  zmm13, zmm25
    vfmsub213pd  zmm6,  zmm14, zmm26
    vfmsub213pd  zmm7,  zmm15, zmm27

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vmulpd       zmm8,  zmm24, zmm30
    vmulpd       zmm9,  zmm25, zmm30
    vmulpd       zmm10, zmm26, zmm30
    vmulpd       zmm11, zmm27, zmm30

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm8,  zmm8,  8
    vrndscalepd  zmm9,  zmm9,  8
    vrndscalepd  zmm10, zmm10, 8
    vrndscalepd  zmm11, zmm11, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vfnmadd231pd zmm24, zmm8,  zmm29
    vfnmadd231pd zmm25, zmm9,  zmm29
    vfnmadd231pd zmm26, zmm10, zmm29
    vfnmadd231pd zmm27, zmm11, zmm29

    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vaddpd       zmm4,  zmm24, zmm4
    vaddpd       zmm5,  zmm25, zmm5
    vaddpd       zmm6,  zmm26, zmm6
    vaddpd       zmm7,  zmm27, zmm7

    ZMM_CANON8_NEG

    vmovupd zmm8,  [r8 + 0]
    vmovupd zmm9,  [r8 + 64]
    vmovupd zmm10, [r8 + 128]
    vmovupd zmm11, [r8 + 192]
    vmovupd zmm12, [r8 + 256]
    vmovupd zmm13, [r8 + 320]
    vmovupd zmm14, [r8 + 384]
    vmovupd zmm15, [r8 + 448]
    ZMM_ADD_MOD zmm8,  zmm8,  zmm0, k1
    ZMM_ADD_MOD zmm9,  zmm9,  zmm1, k2
    ZMM_ADD_MOD zmm10, zmm10, zmm2, k3
    ZMM_ADD_MOD zmm11, zmm11, zmm3, k4
    ZMM_ADD_MOD zmm12, zmm12, zmm4, k1
    ZMM_ADD_MOD zmm13, zmm13, zmm5, k2
    ZMM_ADD_MOD zmm14, zmm14, zmm6, k3
    ZMM_ADD_MOD zmm15, zmm15, zmm7, k4
    vmovupd [rdi + 0],   zmm8
    vmovupd [rdi + 64],  zmm9
    vmovupd [rdi + 128], zmm10
    vmovupd [rdi + 192], zmm11
    vmovupd [rdi + 256], zmm12
    vmovupd [rdi + 320], zmm13
    vmovupd [rdi + 384], zmm14
    vmovupd [rdi + 448], zmm15
    lea  r8,  [r8 + 512]
    lea  r10, [r10 + 512]
    lea  r11, [r11 + 512]
    lea  rdi, [rdi + 512]
    sub  rcx, 64
    cmp  rcx, 64
    jae  .Lnttpmuladd_acc_loop64_add
    jmp  .Lnttpmuladd_acc_check32

.p2align 4
.Lnttpmuladd_acc_loop64_sub:
    vmovupd zmm0,  [r10 + 0]
    vmovupd zmm1,  [r10 + 64]
    vmovupd zmm2,  [r10 + 128]
    vmovupd zmm3,  [r10 + 192]
    vmovupd zmm4,  [r10 + 256]
    vmovupd zmm5,  [r10 + 320]
    vmovupd zmm6,  [r10 + 384]
    vmovupd zmm7,  [r10 + 448]
    vmovupd zmm8,  [r11 + 0]
    vmovupd zmm9,  [r11 + 64]
    vmovupd zmm10, [r11 + 128]
    vmovupd zmm11, [r11 + 192]
    vmovupd zmm12, [r11 + 256]
    vmovupd zmm13, [r11 + 320]
    vmovupd zmm14, [r11 + 384]
    vmovupd zmm15, [r11 + 448]

    vmulpd       zmm16, zmm0, zmm8
    vmulpd       zmm17, zmm1, zmm9
    vmulpd       zmm18, zmm2, zmm10
    vmulpd       zmm19, zmm3, zmm11
    vmulpd       zmm24, zmm4, zmm12
    vmulpd       zmm25, zmm5, zmm13
    vmulpd       zmm26, zmm6, zmm14
    vmulpd       zmm27, zmm7, zmm15

    vfmsub213pd  zmm0,  zmm8,  zmm16
    vfmsub213pd  zmm1,  zmm9,  zmm17
    vfmsub213pd  zmm2,  zmm10, zmm18
    vfmsub213pd  zmm3,  zmm11, zmm19
    vfmsub213pd  zmm4,  zmm12, zmm24
    vfmsub213pd  zmm5,  zmm13, zmm25
    vfmsub213pd  zmm6,  zmm14, zmm26
    vfmsub213pd  zmm7,  zmm15, zmm27

    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vmulpd       zmm8,  zmm24, zmm30
    vmulpd       zmm9,  zmm25, zmm30
    vmulpd       zmm10, zmm26, zmm30
    vmulpd       zmm11, zmm27, zmm30

    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm8,  zmm8,  8
    vrndscalepd  zmm9,  zmm9,  8
    vrndscalepd  zmm10, zmm10, 8
    vrndscalepd  zmm11, zmm11, 8

    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vfnmadd231pd zmm24, zmm8,  zmm29
    vfnmadd231pd zmm25, zmm9,  zmm29
    vfnmadd231pd zmm26, zmm10, zmm29
    vfnmadd231pd zmm27, zmm11, zmm29

    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vaddpd       zmm4,  zmm24, zmm4
    vaddpd       zmm5,  zmm25, zmm5
    vaddpd       zmm6,  zmm26, zmm6
    vaddpd       zmm7,  zmm27, zmm7

    ZMM_CANON8_NEG

    vmovupd zmm8,  [r8 + 0]
    vmovupd zmm9,  [r8 + 64]
    vmovupd zmm10, [r8 + 128]
    vmovupd zmm11, [r8 + 192]
    vmovupd zmm12, [r8 + 256]
    vmovupd zmm13, [r8 + 320]
    vmovupd zmm14, [r8 + 384]
    vmovupd zmm15, [r8 + 448]
    ZMM_SUB_MOD zmm8,  zmm8,  zmm0, k1
    ZMM_SUB_MOD zmm9,  zmm9,  zmm1, k2
    ZMM_SUB_MOD zmm10, zmm10, zmm2, k3
    ZMM_SUB_MOD zmm11, zmm11, zmm3, k4
    ZMM_SUB_MOD zmm12, zmm12, zmm4, k1
    ZMM_SUB_MOD zmm13, zmm13, zmm5, k2
    ZMM_SUB_MOD zmm14, zmm14, zmm6, k3
    ZMM_SUB_MOD zmm15, zmm15, zmm7, k4
    vmovupd [rdi + 0],   zmm8
    vmovupd [rdi + 64],  zmm9
    vmovupd [rdi + 128], zmm10
    vmovupd [rdi + 192], zmm11
    vmovupd [rdi + 256], zmm12
    vmovupd [rdi + 320], zmm13
    vmovupd [rdi + 384], zmm14
    vmovupd [rdi + 448], zmm15
    lea  r8,  [r8 + 512]
    lea  r10, [r10 + 512]
    lea  r11, [r11 + 512]
    lea  rdi, [rdi + 512]
    sub  rcx, 64
    cmp  rcx, 64
    jae  .Lnttpmuladd_acc_loop64_sub

.Lnttpmuladd_acc_check32:
    cmp  rcx, 32
    jb   .Lnttpmuladd_acc_check8
.p2align 4
.Lnttpmuladd_acc_loop32:
    vmovupd zmm0, [r10 + 0]
    vmovupd zmm1, [r10 + 64]
    vmovupd zmm2, [r10 + 128]
    vmovupd zmm3, [r10 + 192]
    vmovupd zmm4, [r11 + 0]
    vmovupd zmm5, [r11 + 64]
    vmovupd zmm6, [r11 + 128]
    vmovupd zmm7, [r11 + 192]

    vmulpd       zmm16, zmm0, zmm4
    vmulpd       zmm17, zmm1, zmm5
    vmulpd       zmm18, zmm2, zmm6
    vmulpd       zmm19, zmm3, zmm7
    vmulpd       zmm20, zmm16, zmm30
    vmulpd       zmm21, zmm17, zmm30
    vmulpd       zmm22, zmm18, zmm30
    vmulpd       zmm23, zmm19, zmm30
    vfmsub213pd  zmm0,  zmm4, zmm16
    vfmsub213pd  zmm1,  zmm5, zmm17
    vfmsub213pd  zmm2,  zmm6, zmm18
    vfmsub213pd  zmm3,  zmm7, zmm19
    vrndscalepd  zmm20, zmm20, 8
    vrndscalepd  zmm21, zmm21, 8
    vrndscalepd  zmm22, zmm22, 8
    vrndscalepd  zmm23, zmm23, 8
    vfnmadd231pd zmm16, zmm20, zmm29
    vfnmadd231pd zmm17, zmm21, zmm29
    vfnmadd231pd zmm18, zmm22, zmm29
    vfnmadd231pd zmm19, zmm23, zmm29
    vaddpd       zmm0,  zmm16, zmm0
    vaddpd       zmm1,  zmm17, zmm1
    vaddpd       zmm2,  zmm18, zmm2
    vaddpd       zmm3,  zmm19, zmm3
    vcmppd       k1, zmm0, zmm31, 1
    vcmppd       k2, zmm1, zmm31, 1
    vcmppd       k3, zmm2, zmm31, 1
    vcmppd       k4, zmm3, zmm31, 1
    vaddpd       zmm0 {k1}, zmm0, zmm29
    vaddpd       zmm1 {k2}, zmm1, zmm29
    vaddpd       zmm2 {k3}, zmm2, zmm29
    vaddpd       zmm3 {k4}, zmm3, zmm29

    vmovupd zmm4, [r8 + 0]
    vmovupd zmm5, [r8 + 64]
    vmovupd zmm6, [r8 + 128]
    vmovupd zmm7, [r8 + 192]
    test r12, r12
    jnz  .Lnttpmuladd_acc32_sub
    ZMM_ADD_MOD zmm4, zmm4, zmm0, k1
    ZMM_ADD_MOD zmm5, zmm5, zmm1, k2
    ZMM_ADD_MOD zmm6, zmm6, zmm2, k3
    ZMM_ADD_MOD zmm7, zmm7, zmm3, k4
    jmp  .Lnttpmuladd_acc32_store
.Lnttpmuladd_acc32_sub:
    ZMM_SUB_MOD zmm4, zmm4, zmm0, k1
    ZMM_SUB_MOD zmm5, zmm5, zmm1, k2
    ZMM_SUB_MOD zmm6, zmm6, zmm2, k3
    ZMM_SUB_MOD zmm7, zmm7, zmm3, k4
.Lnttpmuladd_acc32_store:
    vmovupd [rdi + 0],   zmm4
    vmovupd [rdi + 64],  zmm5
    vmovupd [rdi + 128], zmm6
    vmovupd [rdi + 192], zmm7
    lea  r8,  [r8 + 256]
    lea  r10, [r10 + 256]
    lea  r11, [r11 + 256]
    lea  rdi, [rdi + 256]
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lnttpmuladd_acc_loop32

.Lnttpmuladd_acc_check8:
    cmp  rcx, 8
    jb   .Lnttpmuladd_acc_tail
.Lnttpmuladd_acc_loop8:
    vmovupd zmm0, [r8]
    vmovupd zmm2, [r10]
    vmovupd zmm3, [r11]
    ZMM_MUL_MOD zmm2, zmm3, zmm17, zmm21, k2
    test r12, r12
    jnz  .Lnttpmuladd_acc_sub8
    ZMM_ADD_MOD zmm0, zmm0, zmm2, k1
    jmp  .Lnttpmuladd_acc_store8
.Lnttpmuladd_acc_sub8:
    ZMM_SUB_MOD zmm0, zmm0, zmm2, k1
.Lnttpmuladd_acc_store8:
    vmovupd [rdi], zmm0
    lea  r8,  [r8 + 64]
    lea  r10, [r10 + 64]
    lea  r11, [r11 + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lnttpmuladd_acc_loop8

.Lnttpmuladd_acc_tail:
    test rcx, rcx
    jz   .Lnttpmuladd_done
    mov  eax, 0xFF
    bzhi eax, eax, ecx
    kmovw k5, eax
    vmovupd zmm0 {k5}{z}, [r8]
    vmovupd zmm2 {k5}{z}, [r10]
    vmovupd zmm3 {k5}{z}, [r11]
    ZMM_MUL_MOD zmm2, zmm3, zmm17, zmm21, k2
    test r12, r12
    jnz  .Lnttpmuladd_acc_sub_t
    ZMM_ADD_MOD zmm0, zmm0, zmm2, k1
    jmp  .Lnttpmuladd_acc_store_t
.Lnttpmuladd_acc_sub_t:
    ZMM_SUB_MOD zmm0, zmm0, zmm2, k1
.Lnttpmuladd_acc_store_t:
    vmovupd [rdi] {k5}, zmm0

.Lnttpmuladd_done:
    VEC_LEAVE

.macro ZMM_RED_P4 A0, A1, A2, A3
    vcmppd k1, \A0, zmm29, 13
    vcmppd k2, \A1, zmm29, 13
    vcmppd k3, \A2, zmm29, 13
    vcmppd k4, \A3, zmm29, 13
    vsubpd \A0 {k1}, \A0, zmm29
    vsubpd \A1 {k2}, \A1, zmm29
    vsubpd \A2 {k3}, \A2, zmm29
    vsubpd \A3 {k4}, \A3, zmm29
.endm

.macro ZMM_ADD_MOD4 A0, A1, A2, A3, B0, B1, B2, B3
    vaddpd \A0, \A0, \B0
    vaddpd \A1, \A1, \B1
    vaddpd \A2, \A2, \B2
    vaddpd \A3, \A3, \B3
    ZMM_RED_P4 \A0, \A1, \A2, \A3
.endm

.macro ZMM_SUB_MOD4 D0, D1, D2, D3, R0, R1, R2, R3, A0, A1, A2, A3
    vsubpd \D0, \R0, \A0
    vsubpd \D1, \R1, \A1
    vsubpd \D2, \R2, \A2
    vsubpd \D3, \R3, \A3
    vcmppd k1, \D0, zmm31, 1
    vcmppd k2, \D1, zmm31, 1
    vcmppd k3, \D2, zmm31, 1
    vcmppd k4, \D3, zmm31, 1
    vaddpd \D0 {k1}, \D0, zmm29
    vaddpd \D1 {k2}, \D1, zmm29
    vaddpd \D2 {k3}, \D2, zmm29
    vaddpd \D3 {k4}, \D3, zmm29
.endm

// Lazy 4-ZMM Horner step: A0..3 = (A0..3 * Y (mod p_i)) + [MEM_BASE + MEM_OFF + 0..192].
// Zero mask instructions; uses ONLY zmm16..19 and zmm23..26 (preserving zmm6..15, zmm20..22).
.macro ZMM_HORNER_LAZY4 A0, A1, A2, A3, Y, MEM_BASE, MEM_OFF
    vmulpd       zmm16, \A0, \Y
    vmulpd       zmm17, \A1, \Y
    vmulpd       zmm18, \A2, \Y
    vmulpd       zmm19, \A3, \Y
    vmulpd       zmm23, zmm16, zmm30
    vmulpd       zmm24, zmm17, zmm30
    vmulpd       zmm25, zmm18, zmm30
    vmulpd       zmm26, zmm19, zmm30
    vfmsub213pd  \A0, \Y, zmm16
    vfmsub213pd  \A1, \Y, zmm17
    vfmsub213pd  \A2, \Y, zmm18
    vfmsub213pd  \A3, \Y, zmm19
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8
    vrndscalepd  zmm26, zmm26, 8
    vfnmadd231pd zmm16, zmm23, zmm29
    vfnmadd231pd zmm17, zmm24, zmm29
    vfnmadd231pd zmm18, zmm25, zmm29
    vfnmadd231pd zmm19, zmm26, zmm29
    vaddpd       \A0, zmm16, \A0
    vaddpd       \A1, zmm17, \A1
    vaddpd       \A2, zmm18, \A2
    vaddpd       \A3, zmm19, \A3
    vaddpd       \A0, \A0, [\MEM_BASE + \MEM_OFF + 0]
    vaddpd       \A1, \A1, [\MEM_BASE + \MEM_OFF + 64]
    vaddpd       \A2, \A2, [\MEM_BASE + \MEM_OFF + 128]
    vaddpd       \A3, \A3, [\MEM_BASE + \MEM_OFF + 192]
.endm

// Shoup-FMA 4-ZMM lazy Horner step & canonical modular multiply reading sequential (w, wp) from [r9]:
// Breaks the serial H -> Q_raw dependency chain (-4 cycles latency per step!).
// Scratch: zmm4, zmm5, zmm16..19, zmm23..26 (preserving zmm6..15, zmm20..22, zmm29..31).
.macro ZMM_HORNER_SHOUP4 A0, A1, A2, A3, MEM_BASE, MEM_OFF
    vbroadcastsd zmm4,  [r9 + 0]
    vbroadcastsd zmm5,  [r9 + 8]
    add          r9,    16
    vmulpd       zmm16, \A0, zmm4
    vmulpd       zmm17, \A1, zmm4
    vmulpd       zmm18, \A2, zmm4
    vmulpd       zmm19, \A3, zmm4
    vmulpd       zmm23, \A0, zmm5
    vmulpd       zmm24, \A1, zmm5
    vmulpd       zmm25, \A2, zmm5
    vmulpd       zmm26, \A3, zmm5
    vfmsub213pd  \A0,   zmm4, zmm16
    vfmsub213pd  \A1,   zmm4, zmm17
    vfmsub213pd  \A2,   zmm4, zmm18
    vfmsub213pd  \A3,   zmm4, zmm19
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8
    vrndscalepd  zmm26, zmm26, 8
    vfnmadd231pd zmm16, zmm23, zmm29
    vfnmadd231pd zmm17, zmm24, zmm29
    vfnmadd231pd zmm18, zmm25, zmm29
    vfnmadd231pd zmm19, zmm26, zmm29
    vaddpd       \A0,   zmm16, \A0
    vaddpd       \A1,   zmm17, \A1
    vaddpd       \A2,   zmm18, \A2
    vaddpd       \A3,   zmm19, \A3
    vaddpd       \A0,   \A0, [\MEM_BASE + \MEM_OFF + 0]
    vaddpd       \A1,   \A1, [\MEM_BASE + \MEM_OFF + 64]
    vaddpd       \A2,   \A2, [\MEM_BASE + \MEM_OFF + 128]
    vaddpd       \A3,   \A3, [\MEM_BASE + \MEM_OFF + 192]
.endm

.macro ZMM_MUL_MOD_SHOUP4 A0, A1, A2, A3
    vbroadcastsd zmm4,  [r9 + 0]
    vbroadcastsd zmm5,  [r9 + 8]
    add          r9,    16
    vmulpd       zmm16, \A0, zmm4
    vmulpd       zmm17, \A1, zmm4
    vmulpd       zmm18, \A2, zmm4
    vmulpd       zmm19, \A3, zmm4
    vmulpd       zmm23, \A0, zmm5
    vmulpd       zmm24, \A1, zmm5
    vmulpd       zmm25, \A2, zmm5
    vmulpd       zmm26, \A3, zmm5
    vfmsub213pd  \A0,   zmm4, zmm16
    vfmsub213pd  \A1,   zmm4, zmm17
    vfmsub213pd  \A2,   zmm4, zmm18
    vfmsub213pd  \A3,   zmm4, zmm19
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8
    vrndscalepd  zmm26, zmm26, 8
    vfnmadd231pd zmm16, zmm23, zmm29
    vfnmadd231pd zmm17, zmm24, zmm29
    vfnmadd231pd zmm18, zmm25, zmm29
    vfnmadd231pd zmm19, zmm26, zmm29
    vaddpd       \A0,   zmm16, \A0
    vaddpd       \A1,   zmm17, \A1
    vaddpd       \A2,   zmm18, \A2
    vaddpd       \A3,   zmm19, \A3
    vcmppd       k1,    \A0, zmm31, 1
    vcmppd       k2,    \A1, zmm31, 1
    vcmppd       k3,    \A2, zmm31, 1
    vcmppd       k4,    \A3, zmm31, 1
    vaddpd       \A0 {k1}, \A0, zmm29
    vaddpd       \A1 {k2}, \A1, zmm29
    vaddpd       \A2 {k3}, \A2, zmm29
    vaddpd       \A3 {k4}, \A3, zmm29
.endm


// Lazy 4-ZMM difference & signed FMA reduction: A0..3 = ([R_BASE + 0..192] - A0..3) mod p_i in [-0.501p, 0.501p].
// Uses ONLY zmm4, zmm5, zmm27, zmm28 and zmm23..26 (preserving zmm6..15, zmm20..22).
.macro ZMM_SUB_RED4 A0, A1, A2, A3, R_BASE
    vmovupd      zmm4,  [\R_BASE + 0]
    vmovupd      zmm5,  [\R_BASE + 64]
    vmovupd      zmm27, [\R_BASE + 128]
    vmovupd      zmm28, [\R_BASE + 192]
    vsubpd       \A0, zmm4,  \A0
    vsubpd       \A1, zmm5,  \A1
    vsubpd       \A2, zmm27, \A2
    vsubpd       \A3, zmm28, \A3
    vmulpd       zmm23, \A0, zmm30
    vmulpd       zmm24, \A1, zmm30
    vmulpd       zmm25, \A2, zmm30
    vmulpd       zmm26, \A3, zmm30
    vrndscalepd  zmm23, zmm23, 8
    vrndscalepd  zmm24, zmm24, 8
    vrndscalepd  zmm25, zmm25, 8
    vrndscalepd  zmm26, zmm26, 8
    vfnmadd231pd \A0, zmm23, zmm29
    vfnmadd231pd \A1, zmm24, zmm29
    vfnmadd231pd \A2, zmm25, zmm29
    vfnmadd231pd \A3, zmm26, zmm29
.endm

// [19] ntt_crt(out_limbs: rdi, residues: rsi, cfg: rdx) -> rax (w0)
// NttCrtCfg: k_primes@0, count@8, coeff_bits@16, out_limbs@24, signed@32,
//            wrap_cyclic@40, primes@48, inv_primes@56, garner_inv@64,
//            prefix_prods@72, k_words@80, carry_limbs@88,
//            segments@96, seg_res_stride@104, seg_out_stride@112, seg_carry_stride@120,
//            seg_w0@128, seg_w0_stride@136
// With segments >= 2 the call is `segments` streams of `count` coefficients: stream s reads
// residues[i] + s*seg_res_stride, writes out_limbs limbs at out + s*seg_out_stride, starts with
// a zero carry and leaves its carry at carry_limbs + s*seg_carry_stride and its check word at
// seg_w0[s*seg_w0_stride]; rax is 0.
// Stack layout (2496 bytes, 64-byte aligned):
//   [rsp +    0 .. 1152): v_buf[18][8] (or v_buf32[0..4][32] on 32-lane fast path)
//   [rsp + 1152 .. 1312): carry[20]
//   [rsp + 1312 .. 1472): coeff_val[20] ([rsp + 1344 .. 1600): W0..W3[8] on 32-lane fast path)
//   [rsp + 1472 .. 1632): mag[20]
//   [rsp + 1632 .. 2112): saved scalars, preloaded prefix_prods, radix-2^30 limbs, res_ptrs
//   [rsp + 2112 .. 2368): v4_buf32[32] on 32-lane k=5 fast path
//   [rsp + 2368 .. 2496): P4 radix-2^30 limbs [0..7] and saved p4 Garner scalars
//   [rsp + 1936]: base of the block area; [rsp + 1944]: 0 = the paths below emit coefficient by
//   coefficient, 1 = one stream through the block path, 2 = many segments through it
// Block area, 16576 bytes above whichever frame is in use; offsets from its base:
//   [0 .. 8192): words of up to 8 vectors of 8 coefficients, vector v plane w at v*1024 + w*64
//   [8192 .. 10368): field planes; [10368 .. 10624), [10624 .. 10752), [10752 .. 10816):
//   B (4 planes), C (2 planes) and E of the vector before; [10816 .. 10944): carry out;
//   [10944 .. 11200): carry parts of the segments ending in a block; [11200 .. 15808): mixed-radix
//   digits of 8 vectors per prime; [15808 .. 16296): tables of the block and of one segment;
//   [16296 .. 16576): scalars
LOCAL_FN supi_k_ntt_crt
    VEC_ENTER 19712
    lea  r11, [rsp + 2560]              // the block area lies above the base frame
    cmp  qword ptr [rdx + 0], 5
    jbe  .Lcrt_frame_ready
    sub  rsp, 3456
    mov  qword ptr [rsp], 0
    cmp  qword ptr [rdx + 0], 9
    ja   .Lcrt_alloc_wide
    cmp  qword ptr [rdx + 16], 240
    ja   .Lcrt_alloc_wide
    mov  rax, [rdx + 80]
    inc  rax
    cmp  rax, [rdx + 0]
    je   .Lcrt_frame_ready
.Lcrt_alloc_wide:
    .rept 5
        sub  rsp, 4096
        mov  qword ptr [rsp], 0
    .endr
.Lcrt_frame_ready:
    mov  [rsp + 1936], r11
    mov  [rsp + 1632], rdi              // out_limbs ptr
    mov  [rsp + 1640], rsi              // residues **
    mov  [rsp + 1648], rdx              // cfg *

    mov  rax, [rdx + 0]
    mov  [rsp + 1808], rax              // k_primes
    mov  rax, [rdx + 8]
    mov  [rsp + 1816], rax              // count
    mov  rax, [rdx + 16]
    mov  [rsp + 1824], rax              // b = coeff_bits
    mov  r12, [rdx + 24]
    mov  [rsp + 1832], r12              // out_len
    mov  rax, [rdx + 32]
    mov  [rsp + 1840], rax              // signed
    mov  r13, [rdx + 80]
    mov  [rsp + 1848], r13              // k_words

    // Unsigned single-stream non-wrapping calls with carry_limbs == NULL never depend on
    // coefficients past ceil(out_len * 64 / b): cap count to the 32-lane multiple covering out_len!
    test rax, rax
    jnz  .Lcrt_cap_count_done
    cmp  qword ptr [rdx + 96], 2
    jae  .Lcrt_cap_count_done
    mov  rcx, [rdx + 40]                // wrap_cyclic
    or   rcx, [rdx + 88]                // | carry_limbs
    jnz  .Lcrt_cap_count_done
    mov  rcx, [rsp + 1824]              // b
    test rcx, rcx
    jz   .Lcrt_cap_count_done
    mov  rax, r12
    shr  rax, 57
    jnz  .Lcrt_cap_count_done
    mov  rax, r12
    shl  rax, 6                         // out_len * 64
    lea  rax, [rax + rcx - 1]
    xor  edx, edx
    div  rcx                            // ceil(out_len * 64 / b)
    mov  rdx, [rsp + 1648]              // restore cfg *
    add  rax, 31
    and  rax, -32                       // 32-lane aligned cap
    cmp  rax, [rsp + 1816]
    jae  .Lcrt_cap_count_done
    mov  [rsp + 1816], rax
.Lcrt_cap_count_done:

    // Check register-resident 4-word streaming bit-buffer eligibility:
    //   k_words <= 4 && k_primes <= 5 && k_words >= k_primes - 1 && 1 <= b <= 128
    xor  eax, eax
    cmp  r13, 4
    ja   .Lcrt_set_fast_flag
    mov  rcx, [rsp + 1808]              // k_primes
    cmp  rcx, 5
    ja   .Lcrt_set_fast_flag
    lea  rbx, [rcx - 1]
    cmp  r13, rbx
    jb   .Lcrt_set_fast_flag
    mov  rcx, [rsp + 1824]              // b = coeff_bits
    test rcx, rcx
    jz   .Lcrt_set_fast_flag
    cmp  rcx, 128
    ja   .Lcrt_set_fast_flag
    mov  eax, 1
.Lcrt_set_fast_flag:
    mov  [rsp + 1888], rax              // is_fast4

    // Check 6..9-prime 32-lane vectorized CRT + streaming bit-buffer eligibility:
    //   k_primes in 6..9 && k_words == k_primes - 1 && 1 <= b <= 240
    xor  ebx, ebx
    mov  rcx, [rsp + 1824]              // b = coeff_bits
    sub  rcx, 1
    cmp  rcx, 239
    ja   .Lcrt_set_fast67_flag
    mov  rcx, [rsp + 1808]              // k_primes
    sub  rcx, 6
    cmp  rcx, 3
    ja   .Lcrt_set_fast67_flag
    mov  rcx, [rsp + 1808]
    dec  rcx
    cmp  r13, rcx
    jne  .Lcrt_set_fast67_flag
    mov  ebx, 1
.Lcrt_set_fast67_flag:
    mov  [rsp + 2496], rbx              // is_fast_k69
    or   rax, rbx

    // Check general 6..18-prime 32-lane vectorized CRT + streaming bit-buffer eligibility:
    //   !(is_fast4 || is_fast_k69) && k_primes in 6..18 && k_words in 5..16 && 1 <= b <= 448 && b <= 64*k_words
    xor  edx, edx
    test rax, rax
    jnz  .Lcrt_set_wide_flag
    mov  rcx, [rsp + 1808]              // k_primes
    sub  rcx, 6
    cmp  rcx, 12
    ja   .Lcrt_set_wide_flag
    mov  rcx, r13                       // k_words
    sub  rcx, 5
    cmp  rcx, 11
    ja   .Lcrt_set_wide_flag
    mov  rcx, [rsp + 1824]              // b
    sub  rcx, 1
    cmp  rcx, 447
    ja   .Lcrt_set_wide_flag
    mov  rcx, r13
    shl  rcx, 6
    cmp  [rsp + 1824], rcx
    ja   .Lcrt_set_wide_flag
    mov  edx, 1
.Lcrt_set_wide_flag:
    mov  [rsp + 2536], rdx              // is_fast_k_wide
    or   rax, rdx
    jnz  .Lcrt_init_fast_stream

    // Generic path: pre-zero out_limbs[0 .. out_len]
    vpxorq zmm0, zmm0, zmm0
    mov  rax, rdi
    mov  rcx, r12
    cmp  rcx, 8
    jb   .Lcrt_zero_tail
.Lcrt_zero8:
    vmovdqu64 [rax], zmm0
    lea  rax, [rax + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lcrt_zero8
.Lcrt_zero_tail:
    test rcx, rcx
    jz   .Lcrt_zero_done
    xor  ebx, ebx
.Lcrt_zero1:
    mov  [rax], rbx
    lea  rax, [rax + 8]
    dec  rcx
    jnz  .Lcrt_zero1
    jmp  .Lcrt_zero_done

.Lcrt_init_fast_stream:
    mov  [rsp + 1896], rdi              // out_cur = out_limbs
    lea  rax, [rdi + 8*r12]
    mov  [rsp + 1920], rax              // out_end = out_limbs + 8 * out_len
    xor  eax, eax
    mov  [rsp + 1904], rax              // acc_word = 0
    mov  [rsp + 1912], rax              // acc_bits = 0
.Lcrt_zero_done:

    mov  rdx, [rsp + 1648]
    mov  r13, [rsp + 1848]              // k_words
    // Initialize carry[0 .. k_words] from cfg.carry_limbs or zero
    mov  rax, [rdx + 88]                // carry_limbs
    xor  ecx, ecx
    test rax, rax
    jz   .Lcrt_init_carry_zero
.Lcrt_init_carry_copy:
    mov  rbx, [rax + 8*rcx]
    mov  [rsp + 1152 + 8*rcx], rbx
    inc  rcx
    cmp  rcx, r13
    jb   .Lcrt_init_carry_copy
    jmp  .Lcrt_init_carry_done
.Lcrt_init_carry_zero:
    xor  ebx, ebx
.Lcrt_init_carry_zloop:
    mov  [rsp + 1152 + 8*rcx], rbx
    inc  rcx
    cmp  rcx, r13
    jb   .Lcrt_init_carry_zloop
.Lcrt_init_carry_done:

    // Precompute top_p >> 1 and p_tot only when signed != 0
    mov  r14, [rsp + 1808]              // k_primes
    cmp  qword ptr [rsp + 1840], 0
    jne  .Lcrt_init_signed_ptot
    cmp  qword ptr [rsp + 2496], 0
    jne  .Lcrt_do_preload_p14
    jmp  .Lcrt_ptot67_done
.Lcrt_init_signed_ptot:
    mov  rax, [rdx + 48]                // primes *
    vcvttsd2usi rbx, [rax + 8*r14 - 8]
    shr  rbx, 1
    mov  [rsp + 1680], rbx              // top_p >> 1

    // Preload zero-extended p_tot[0..4] into [rsp + 1696 .. 1728) when k_words <= 4
    cmp  r13, 4
    ja   .Lcrt_ptot_done
    mov  rax, r14
    imul rax, r13
    mov  rcx, [rdx + 72]                // prefix_prods *
    lea  rcx, [rcx + 8*rax]             // &prefix_prods[k_primes * k_words]
    xor  eax, eax
    mov  [rsp + 1712], rax
    mov  [rsp + 1720], rax
    mov  rbx, [rcx + 0]
    mov  [rsp + 1696], rbx
    mov  rbx, [rcx + 8]
    mov  [rsp + 1704], rbx
    cmp  r13, 3
    jb   .Lcrt_ptot_done
    mov  rbx, [rcx + 16]
    mov  [rsp + 1712], rbx
    cmp  r13, 4
    jb   .Lcrt_ptot_done
    mov  rbx, [rcx + 24]
    mov  [rsp + 1720], rbx
.Lcrt_ptot_done:
    // Precompute radix-2^30 limbs PT67_0..PT67_10 of p_tot when is_fast_k67 == 1
    cmp  qword ptr [rsp + 2496], 0
    je   .Lcrt_ptot67_done
    mov  rax, r14
    imul rax, r13
    mov  rcx, [rdx + 72]                // prefix_prods *
    lea  rcx, [rcx + 8*rax]             // &prefix_prods[k_primes * k_words]
    mov  r8,  [rcx + 0]
    mov  r9,  [rcx + 8]
    mov  r10, [rcx + 16]
    mov  r11, [rcx + 24]
    mov  rsi, [rcx + 32]
    xor  edi, edi
    cmp  r13, 6
    jb   .Lcrt_ptot67_split
    mov  rdi, [rcx + 40]
.Lcrt_ptot67_split:
    mov  rax, r8
    and  eax, 0x3FFFFFFF
    mov  [rsp + 3456], rax              // PT67_0
    mov  rax, r8
    shr  rax, 30
    and  eax, 0x3FFFFFFF
    mov  [rsp + 3464], rax              // PT67_1
    shr  r8,  60
    mov  rax, r9
    shl  rax, 4
    or   r8,  rax
    and  r8d, 0x3FFFFFFF
    mov  [rsp + 3472], r8               // PT67_2
    mov  rax, r9
    shr  rax, 26
    and  eax, 0x3FFFFFFF
    mov  [rsp + 3480], rax              // PT67_3
    shr  r9,  56
    mov  rax, r10
    shl  rax, 8
    or   r9,  rax
    and  r9d, 0x3FFFFFFF
    mov  [rsp + 3488], r9               // PT67_4
    mov  rax, r10
    shr  rax, 22
    and  eax, 0x3FFFFFFF
    mov  [rsp + 3496], rax              // PT67_5
    shr  r10, 52
    mov  rax, r11
    shl  rax, 12
    or   r10, rax
    and  r10d, 0x3FFFFFFF
    mov  [rsp + 3504], r10              // PT67_6
    mov  rax, r11
    shr  rax, 18
    and  eax, 0x3FFFFFFF
    mov  [rsp + 3512], rax              // PT67_7
    shr  r11, 48
    mov  rax, rsi
    shl  rax, 16
    or   r11, rax
    and  r11d, 0x3FFFFFFF
    mov  [rsp + 3808], r11              // PT67_8
    mov  rax, rsi
    shr  rax, 14
    and  eax, 0x3FFFFFFF
    mov  [rsp + 3816], rax              // PT67_9
    shr  rsi, 44
    mov  rax, rdi
    shl  rax, 20
    or   rsi, rax
    cmp  r14, 8
    jb   .Lcrt_ptot_store10
    and  esi, 0x3FFFFFFF
    mov  [rsp + 3824], rsi              // PT_10 (30 bits)
    mov  r8,  [rcx + 48]                // W6
    xor  r9d, r9d
    cmp  r13, 8
    jb   .Lcrt_ptot89_split
    mov  r9,  [rcx + 56]                // W7
.Lcrt_ptot89_split:
    mov  rax, rdi
    shr  rax, 10
    and  eax, 0x3FFFFFFF
    mov  [rsp + 5824], rax              // PT_11
    shr  rdi, 40
    mov  rax, r8
    shl  rax, 24
    or   rdi, rax
    and  edi, 0x3FFFFFFF
    mov  [rsp + 5832], rdi              // PT_12
    mov  rax, r8
    shr  rax, 6
    and  eax, 0x3FFFFFFF
    mov  [rsp + 5840], rax              // PT_13
    shr  r8,  36
    shl  r9,  28
    or   r8,  r9
    mov  [rsp + 5848], r8               // PT_14 (< 2^30)
    jmp  .Lcrt_do_preload_p14
.Lcrt_ptot_store10:
    mov  [rsp + 3824], rsi              // PT67_10 (< 2^50)
    jmp  .Lcrt_do_preload_p14
.Lcrt_ptot67_done:

    // Preload P1..P4 into [rsp + 1728 .. 1808) when fast 4-word lane path applies
    cmp  r13, 4
    ja   .Lcrt_p14_done
    cmp  r14, 5
    ja   .Lcrt_p14_done
    lea  rcx, [r14 - 1]
    cmp  r13, rcx
    jb   .Lcrt_p14_done
    cmp  r14, 2
    jb   .Lcrt_p14_done
.Lcrt_do_preload_p14:
    mov  rcx, [rdx + 72]                // prefix_prods *
    lea  rsi, [rcx + 8*r13]             // &prefix_prods[1 * k_words]
    mov  rbx, [rsi + 0]
    mov  [rsp + 1728], rbx              // P1[0]
    cmp  r14, 3
    jb   .Lcrt_p14_done
    lea  rsi, [rsi + 8*r13]             // &prefix_prods[2 * k_words]
    mov  rbx, [rsi + 0]
    mov  [rsp + 1736], rbx              // P2[0]
    mov  rbx, [rsi + 8]
    mov  [rsp + 1744], rbx              // P2[1]
    cmp  r14, 4
    jb   .Lcrt_p14_done
    lea  rsi, [rsi + 8*r13]             // &prefix_prods[3 * k_words]
    mov  rbx, [rsi + 0]
    mov  [rsp + 1752], rbx              // P3[0]
    mov  rbx, [rsi + 8]
    mov  [rsp + 1760], rbx              // P3[1]
    mov  rbx, [rsi + 16]
    mov  [rsp + 1768], rbx              // P3[2]
    cmp  r14, 5
    jb   .Lcrt_p14_done
    lea  rsi, [rsi + 8*r13]             // &prefix_prods[4 * k_words]
    mov  rbx, [rsi + 0]
    mov  [rsp + 1776], rbx              // P4[0]
    mov  rbx, [rsi + 8]
    mov  [rsp + 1784], rbx              // P4[1]
    mov  rbx, [rsi + 16]
    mov  [rsp + 1792], rbx              // P4[2]
    mov  rbx, [rsi + 24]
    mov  [rsp + 1800], rbx              // P4[3]

.Lcrt_p14_done:
    // Precompute radix-2^30 limbs of P1..P8 (and PT3/PT4 for signed k=3/4) for AVX512F vpmuludq 8-lane reconstruction
    mov  rax, [rsp + 1888]
    or   rax, [rsp + 2496]
    jz   .Lcrt_r30_done
    cmp  r14, 3
    jb   .Lcrt_r30_done
    cmp  r14, 9
    ja   .Lcrt_r30_done

    // Precompute sequential Shoup (w, wp) pairs for 32/64-lane Garner at [r15 + 16576 .. 17152):
    // Uses only xmm0..xmm2 so preloaded zmm6..zmm15, zmm21..zmm28 remain untouched for 8-lane tails!
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r8,  [rdx + 48]                // primes *
    mov  r9,  [rdx + 56]                // inv_primes *
    mov  r10, [rdx + 64]                // garner_inv *
    mov  rdi, [rsp + 1936]
    add  rdi, 16576
    mov  ecx, 1                         // i = 1
.Lcrt_shoup_i:
    vmovsd xmm0, [r8 + 8*rcx]           // p_i
    vmovsd xmm1, [r9 + 8*rcx]           // inv_p_i
    lea  rbx, [rcx - 2]                 // j = i - 2
    test rbx, rbx
    js   .Lcrt_shoup_ginv
.Lcrt_shoup_j:
    vmovsd xmm2, [r8 + 8*rbx]           // p_j
    vcmpsd k1, xmm2, xmm0, 13
    vsubsd xmm2 {k1}, xmm2, xmm0        // w = p_j mod p_i
    vmovsd [rdi + 0], xmm2
    vmulsd xmm2, xmm2, xmm1             // wp = w * inv_p_i
    vmovsd [rdi + 8], xmm2
    add  rdi, 16
    dec  rbx
    jns  .Lcrt_shoup_j
.Lcrt_shoup_ginv:
    vmovsd xmm2, [r10 + 8*rcx]          // ginv_i
    vmovsd [rdi + 0], xmm2
    vmulsd xmm2, xmm2, xmm1             // ginv_wp_i = ginv_i * inv_p_i
    vmovsd [rdi + 8], xmm2
    add  rdi, 16
    inc  rcx
    cmp  rcx, r14
    jb   .Lcrt_shoup_i

    mov  eax, 0x3FFFFFFF
    mov  [rsp + 2072], rax              // MASK30
    mov  rbx, [rsp + 1728]              // P1[0]
    mov  rcx, rbx
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 1984], rcx              // P1_0
    shr  rbx, 30
    mov  [rsp + 1992], rbx              // P1_1

    mov  rbx, [rsp + 1736]              // P2[0]
    mov  rdx, [rsp + 1744]              // P2[1]
    mov  rcx, rbx
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 2000], rcx              // P2_0
    mov  rcx, rbx
    shr  rcx, 30
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 2008], rcx              // P2_1
    shr  rbx, 60
    mov  rcx, rdx
    shl  rcx, 4
    or   rbx, rcx
    and  ebx, 0x3FFFFFFF
    mov  [rsp + 2016], rbx              // P2_2
    shr  rdx, 26
    mov  [rsp + 2024], rdx              // P2_3

    cmp  r14, 4
    jae  .Lcrt_r30_p3
    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt_r30_done
    mov  rbx, [rsp + 1696]              // p_tot[0] for k == 3
    mov  rdx, [rsp + 1704]              // p_tot[1] for k == 3
    mov  rsi, [rsp + 1712]              // p_tot[2] for k == 3
    jmp  .Lcrt_r30_split_2032
.Lcrt_r30_p3:
    mov  rbx, [rsp + 1752]              // P3[0]
    mov  rdx, [rsp + 1760]              // P3[1]
    mov  rsi, [rsp + 1768]              // P3[2]
.Lcrt_r30_split_2032:
    mov  rcx, rbx
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 2032], rcx              // P3_0 (or PT3_0)
    mov  rcx, rbx
    shr  rcx, 30
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 2040], rcx              // P3_1 (or PT3_1)
    shr  rbx, 60
    mov  rcx, rdx
    shl  rcx, 4
    or   rbx, rcx
    and  ebx, 0x3FFFFFFF
    mov  [rsp + 2048], rbx              // P3_2 (or PT3_2)
    mov  rcx, rdx
    shr  rcx, 26
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 2056], rcx              // P3_3 (or PT3_3)
    shr  rdx, 56
    shl  rsi, 8
    or   rdx, rsi
    and  edx, 0x3FFFFFFF
    mov  [rsp + 2064], rdx              // P3_4 (or PT3_4)
    cmp  r14, 4
    jb   .Lcrt_r30_done

    cmp  r14, 5
    jae  .Lcrt_r30_p4
    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt_r30_done
    mov  rbx, [rsp + 1696]              // p_tot[0] for k == 4
    mov  rdx, [rsp + 1704]              // p_tot[1] for k == 4
    mov  rsi, [rsp + 1712]              // p_tot[2] for k == 4
    mov  rdi, [rsp + 1720]              // p_tot[3] for k == 4
    jmp  .Lcrt_r30_split_2368
.Lcrt_r30_p4:
    mov  rbx, [rsp + 1776]              // P4[0]
    mov  rdx, [rsp + 1784]              // P4[1]
    mov  rsi, [rsp + 1792]              // P4[2]
    mov  rdi, [rsp + 1800]              // P4[3]
.Lcrt_r30_split_2368:
    CRT_R30_SPLIT_6 2368
    shr  rsi, 52
    shl  rdi, 12
    or   rsi, rdi
    and  esi, 0x3FFFFFFF
    mov  [rsp + 2416], rsi              // P4_6 (or PT4_6)

    cmp  r14, 6
    jb   .Lcrt_r30_done
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r13, [rsp + 1848]              // k_words
    mov  rax, [rdx + 72]                // prefix_prods *
    imul r13, 5
    lea  rax, [rax + 8*r13]             // &prefix_prods[5 * k_words]
    mov  rbx, [rax + 0]                 // P5[0]
    mov  rdx, [rax + 8]                 // P5[1]
    mov  rsi, [rax + 16]                // P5[2]
    mov  rdi, [rax + 24]                // P5[3]
    CRT_R30_SPLIT_6 3520
    shr  rsi, 52
    mov  rcx, rdi
    shl  rcx, 12
    or   rsi, rcx
    and  esi, 0x3FFFFFFF
    mov  [rsp + 3568], rsi              // P5_6
    mov  rcx, rdi
    shr  rcx, 18
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 3576], rcx              // P5_7
    shr  rdi, 48
    mov  [rsp + 3584], rdi              // P5_8 (< 2^10)

    cmp  r14, 7
    jb   .Lcrt_r30_done
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r13, [rsp + 1848]              // k_words
    mov  rax, [rdx + 72]                // prefix_prods *
    imul r13, 6
    lea  rax, [rax + 8*r13]             // &prefix_prods[6 * k_words]
    mov  rbx, [rax + 0]                 // P6[0]
    mov  rdx, [rax + 8]                 // P6[1]
    mov  rsi, [rax + 16]                // P6[2]
    mov  rdi, [rax + 24]                // P6[3]
    mov  r8,  [rax + 32]                // P6[4]
    CRT_R30_SPLIT_6 3600
    shr  rsi, 52
    mov  rcx, rdi
    shl  rcx, 12
    or   rsi, rcx
    and  esi, 0x3FFFFFFF
    mov  [rsp + 3648], rsi              // P6_6
    mov  rcx, rdi
    shr  rcx, 18
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 3656], rcx              // P6_7
    shr  rdi, 48
    mov  rcx, r8
    shl  rcx, 16
    or   rdi, rcx
    and  edi, 0x3FFFFFFF
    mov  [rsp + 3664], rdi              // P6_8
    shr  r8,  14
    and  r8d, 0x3FFFFFFF
    mov  [rsp + 3672], r8               // P6_9 (< 2^30)

    cmp  r14, 8
    jb   .Lcrt_r30_done
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r13, [rsp + 1848]              // k_words
    mov  rax, [rdx + 72]                // prefix_prods *
    imul r13, 7
    lea  rax, [rax + 8*r13]             // &prefix_prods[7 * k_words]
    mov  rbx, [rax + 0]                 // P7[0]
    mov  rdx, [rax + 8]                 // P7[1]
    mov  rsi, [rax + 16]                // P7[2]
    mov  rdi, [rax + 24]                // P7[3]
    mov  r8,  [rax + 32]                // P7[4]
    mov  r9,  [rax + 40]                // P7[5]
    mov  rcx, rbx
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5616], rcx              // P7_0
    mov  rcx, rbx
    shr  rcx, 30
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5624], rcx              // P7_1
    shr  rbx, 60
    mov  rcx, rdx
    shl  rcx, 4
    or   rbx, rcx
    and  ebx, 0x3FFFFFFF
    mov  [rsp + 5632], rbx              // P7_2
    mov  rcx, rdx
    shr  rcx, 26
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5640], rcx              // P7_3
    shr  rdx, 56
    mov  rcx, rsi
    shl  rcx, 8
    or   rdx, rcx
    and  edx, 0x3FFFFFFF
    mov  [rsp + 5648], rdx              // P7_4
    mov  rcx, rsi
    shr  rcx, 22
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5656], rcx              // P7_5
    shr  rsi, 52
    mov  rcx, rdi
    shl  rcx, 12
    or   rsi, rcx
    and  esi, 0x3FFFFFFF
    mov  [rsp + 5664], rsi              // P7_6
    mov  rcx, rdi
    shr  rcx, 18
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5672], rcx              // P7_7
    shr  rdi, 48
    mov  rcx, r8
    shl  rcx, 16
    or   rdi, rcx
    and  edi, 0x3FFFFFFF
    mov  [rsp + 5680], rdi              // P7_8
    mov  rcx, r8
    shr  rcx, 14
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5688], rcx              // P7_9
    shr  r8,  44
    mov  rcx, r9
    shl  rcx, 20
    or   r8,  rcx
    and  r8d, 0x3FFFFFFF
    mov  [rsp + 5696], r8               // P7_10
    shr  r9,  10
    and  r9d, 0x3FFFFFFF
    mov  [rsp + 5704], r9               // P7_11 (< 2^20)

    cmp  r14, 9
    jb   .Lcrt_r30_done
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r13, [rsp + 1848]              // k_words
    mov  rax, [rdx + 72]                // prefix_prods *
    imul r13, 8
    lea  rax, [rax + 8*r13]             // &prefix_prods[8 * k_words]
    mov  rbx, [rax + 0]                 // P8[0]
    mov  rdx, [rax + 8]                 // P8[1]
    mov  rsi, [rax + 16]                // P8[2]
    mov  rdi, [rax + 24]                // P8[3]
    mov  r8,  [rax + 32]                // P8[4]
    mov  r9,  [rax + 40]                // P8[5]
    mov  r10, [rax + 48]                // P8[6]
    mov  rcx, rbx
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5712], rcx              // P8_0
    mov  rcx, rbx
    shr  rcx, 30
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5720], rcx              // P8_1
    shr  rbx, 60
    mov  rcx, rdx
    shl  rcx, 4
    or   rbx, rcx
    and  ebx, 0x3FFFFFFF
    mov  [rsp + 5728], rbx              // P8_2
    mov  rcx, rdx
    shr  rcx, 26
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5736], rcx              // P8_3
    shr  rdx, 56
    mov  rcx, rsi
    shl  rcx, 8
    or   rdx, rcx
    and  edx, 0x3FFFFFFF
    mov  [rsp + 5744], rdx              // P8_4
    mov  rcx, rsi
    shr  rcx, 22
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5752], rcx              // P8_5
    shr  rsi, 52
    mov  rcx, rdi
    shl  rcx, 12
    or   rsi, rcx
    and  esi, 0x3FFFFFFF
    mov  [rsp + 5760], rsi              // P8_6
    mov  rcx, rdi
    shr  rcx, 18
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5768], rcx              // P8_7
    shr  rdi, 48
    mov  rcx, r8
    shl  rcx, 16
    or   rdi, rcx
    and  edi, 0x3FFFFFFF
    mov  [rsp + 5776], rdi              // P8_8
    mov  rcx, r8
    shr  rcx, 14
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5784], rcx              // P8_9
    shr  r8,  44
    mov  rcx, r9
    shl  rcx, 20
    or   r8,  rcx
    and  r8d, 0x3FFFFFFF
    mov  [rsp + 5792], r8               // P8_10
    mov  rcx, r9
    shr  rcx, 10
    and  ecx, 0x3FFFFFFF
    mov  [rsp + 5800], rcx              // P8_11
    shr  r9,  40
    mov  rcx, r10
    shl  rcx, 24
    or   r9,  rcx
    and  r9d, 0x3FFFFFFF
    mov  [rsp + 5808], r9               // P8_12
    shr  r10, 6
    and  r10d, 0x3FFFFFFF
    mov  [rsp + 5816], r10              // P8_13 (< 2^10)

.Lcrt_r30_done:
    cmp  qword ptr [rsp + 2536], 0
    je   .Lcrt_wide_init_done
    mov  eax, 0x3FFFFFFF
    mov  [rsp + 2072], rax              // MASK30
    mov  rax, [rsp + 1848]              // k_words
    shl  rax, 6
    add  rax, 29
    xor  edx, edx
    mov  ecx, 30
    div  rcx
    mov  [rsp + 2544], rax              // n_r30 = (64 * k_words + 29) / 30

    // Precompute pj_mod_pi[18][18] at [rsp + 10624]
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r9,  [rdx + 48]                // primes *
    mov  r14, [rsp + 1808]              // k_primes
    lea  rdi, [rsp + 10624 + 144]       // &pj_mod_pi[1][0]
    mov  ecx, 1
.Lcrt_wide_pj_i:
    vmovsd xmm0, [r9 + 8*rcx]           // p_i
    xor  ebx, ebx
.Lcrt_wide_pj_j:
    vmovsd xmm1, [r9 + 8*rbx]           // p_j
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rdi + 8*rbx], xmm1
    inc  rbx
    cmp  rbx, rcx
    jb   .Lcrt_wide_pj_j
    add  rdi, 144
    inc  rcx
    cmp  rcx, r14
    jb   .Lcrt_wide_pj_i

    // Precompute radix-2^30 limbs r30_prods[1..=k_primes][0..39] at [rsp + 13248] and len_r30[1..=k_primes]
    vpxorq zmm0, zmm0, zmm0
    mov  rdx, [rsp + 1648]
    mov  r13, [rsp + 1848]              // k_words
    mov  rsi, [rdx + 72]                // prefix_prods *
    lea  rsi, [rsi + 8*r13]             // &prefix_prods[1 * k_words]
    lea  rdi, [rsp + 13248 + 320]       // &r30_prods[1][0]
    mov  r15, [rsp + 2544]              // n_r30
    mov  r8d, 1                         // i = 1
.Lcrt_wide_split_i:
    vmovdqa64 [rdi + 0],   zmm0
    vmovdqa64 [rdi + 64],  zmm0
    vmovdqa64 [rdi + 128], zmm0
    vmovdqa64 [rdi + 192], zmm0
    vmovdqa64 [rdi + 256], zmm0
    mov  r11d, 1                        // len_r30 = 1
    xor  r10d, r10d                     // bit_pos = 0
    xor  ecx, ecx                       // m = 0
.Lcrt_wide_split_m:
    mov  rax, r10
    shr  rax, 6                         // w_idx
    xor  ebx, ebx
    cmp  rax, r13
    jae  .Lcrt_wide_split_st
    mov  r9d, r10d
    and  r9d, 63                        // b_off
    shrx rbx, [rsi + 8*rax], r9
    cmp  r9d, 34
    jbe  .Lcrt_wide_split_m30
    inc  rax
    cmp  rax, r13
    jae  .Lcrt_wide_split_m30
    mov  edx, 64
    sub  edx, r9d
    shlx rax, [rsi + 8*rax], rdx
    or   rbx, rax
.Lcrt_wide_split_m30:
    and  ebx, 0x3FFFFFFF
.Lcrt_wide_split_st:
    mov  [rdi + 8*rcx], rbx
    inc  rcx
    test rbx, rbx
    cmovnz r11, rcx
    add  r10, 30
    cmp  rcx, r15
    jb   .Lcrt_wide_split_m
    mov  [rsp + 23360 + 8*r8], r11
    lea  rsi, [rsi + 8*r13]
    add  rdi, 320
    inc  r8
    cmp  r8, r14
    jbe  .Lcrt_wide_split_i

.Lcrt_wide_init_done:
    vpxorq zmm31, zmm31, zmm31          // 0.0
    xor  eax, eax
    mov  [rsp + 1656], rax              // idx = 0
    mov  [rsp + 1672], rax              // bit_pos = 0

    // ---- Block path (see .Lcrtv_emit and .Lcrtd_enter): unsigned, whole 32-lane batches, a
    // product of the primes below 2^(3b) whose third b-bit digit has at most 126 bits. One
    // stream also needs a zero carry in and room for every digit; a call of many segments
    // needs every segment to hold exactly its digits, 32 or a multiple of 64 of them.
    mov  qword ptr [rsp + 1944], 0
    mov  r15, [rsp + 1936]
    mov  rdx, [rsp + 1648]
    mov  rax, [rdx + 96]
    mov  [r15 + 16424], rax
    cmp  qword ptr [rsp + 1840], 0      // signed
    jne  .Lcrtv_init_no
    mov  rcx, [rsp + 1816]              // count
    test rcx, rcx
    jz   .Lcrtv_init_no
    test rcx, 31
    jnz  .Lcrtv_init_no
    cmp  qword ptr [rsp + 2536], 0      // the general 6..18-prime path keeps its own emit
    jne  .Lcrtv_init_no
    mov  r8,  [rsp + 1808]              // k_primes
    mov  r9,  [rsp + 1848]              // k_words
    mov  r10, [rsp + 1824]              // b
    cmp  qword ptr [rsp + 2496], 0
    jne  .Lcrtv_init_k69
    cmp  qword ptr [rsp + 1888], 0
    je   .Lcrtv_init_no
    cmp  r10, 127
    ja   .Lcrtv_init_no
    mov  r11d, 3                        // planes the path makes per coefficient
    cmp  r8,  3
    jne  .Lcrtv_init_k45
    cmp  r9,  3
    jne  .Lcrtv_init_no
    jmp  .Lcrtv_init_path
.Lcrtv_init_k45:
    cmp  r8,  4
    jb   .Lcrtv_init_no
    cmp  r9,  4
    jne  .Lcrtv_init_no
    mov  r11d, 4
    jmp  .Lcrtv_init_path
.Lcrtv_init_k69:
    mov  r11d, 6
    cmp  r8,  8
    jb   .Lcrtv_init_path
    mov  r11d, 8
.Lcrtv_init_path:
    mov  rdx, [rdx + 72]                // prefix_prods
    mov  rcx, r8
    imul rcx, r9
    lea  rdx, [rdx + 8*rcx]             // the product of all primes, k_words words
    mov  rcx, r9
.Lcrtv_init_pb:
    mov  rbx, [rdx + 8*rcx - 8]
    test rbx, rbx
    jnz  .Lcrtv_init_pb_got
    dec  rcx
    jnz  .Lcrtv_init_pb
    jmp  .Lcrtv_init_no
.Lcrtv_init_pb_got:
    lzcnt rbx, rbx
    shl  rcx, 6
    sub  rcx, rbx                       // bit length of the product
    lea  rbx, [r10 + 2*r10]
    cmp  rcx, rbx
    ja   .Lcrtv_init_no                 // needs more than three digits of b bits
    lea  rbx, [r10 + r10]
    sub  rcx, rbx                       // bits of the third digit (may be below zero)
    mov  esi, 1
    cmp  rcx, 64
    jle  .Lcrtv_init_nc
    mov  esi, 2
    cmp  rcx, 126
    jg   .Lcrtv_init_no
.Lcrtv_init_nc:
    mov  edi, 1                         // mode: one stream
    cmp  qword ptr [r15 + 16424], 2
    jae  .Lcrtv_init_many
    xor  ecx, ecx                       // carry in must be zero
    xor  edx, edx
.Lcrtv_init_cz:
    or   rdx, [rsp + 1152 + 8*rcx]
    inc  rcx
    cmp  rcx, r9
    jb   .Lcrtv_init_cz
    test rdx, rdx
    jnz  .Lcrtv_init_no
    mov  rcx, [rsp + 1816]
    cmp  rcx, 32
    je   1f
    test rcx, 63
    jnz  .Lcrtv_init_no
1:
    imul rcx, r10
    mov  rbx, [rsp + 1832]
    shl  rbx, 6
    cmp  rbx, rcx
    jb   .Lcrtv_init_no
    mov  edx, 1
    jmp  .Lcrtv_init_set
.Lcrtv_init_many:
    mov  rcx, [rsp + 1816]
    imul rcx, r10                       // bits of all digits of a stream
    mov  rbx, [rsp + 1832]
    shl  rbx, 6                         // bits of its output
    cmp  rbx, rcx
    jne  .Lcrtv_init_no
    mov  edi, 2
    mov  edx, 1
    mov  rcx, [rsp + 1816]
    cmp  rcx, 32
    je   .Lcrtv_init_set
    test rcx, 63
    jnz  .Lcrtv_init_no
.Lcrtv_init_set:
    mov  [rsp + 1944], rdi
    mov  [r15 + 16432], rdx
    mov  [r15 + 16384], rsi
    mov  [r15 + 16392], r10
    mov  rax, r10
    shr  rax, 6
    mov  [r15 + 16320], rax              // q = b / 64
    mov  rcx, r10
    and  ecx, 63
    mov  [r15 + 16328], rcx              // r = b % 64
    mov  edx, 64
    sub  edx, ecx
    mov  [r15 + 16360], rdx
    mov  rdx, -1
    bzhi rdx, rdx, rcx
    mov  [r15 + 16336], rdx          // 2^r - 1
    cmp  rcx, 1
    mov  rbx, rax
    sbb  rbx, -1                        // q + 1, or q when r == 0
    mov  [r15 + 16376], rbx            // planes of a digit; also 64-byte groups of a lane
    lea  rdx, [8*rbx + 1]
    mov  [r15 + 16416], rdx            // field planes to clear
    lea  rdx, [r10 + r10]
    mov  rcx, rdx
    shr  rdx, 6
    mov  [r15 + 16344], rdx             // 2b / 64
    and  ecx, 63
    mov  [r15 + 16352], rcx             // 2b % 64
    mov  ebx, 64
    sub  ebx, ecx
    mov  [r15 + 16368], rbx
    // planes the path does not make but the rounds read: zero them once
    add  rdx, rsi                       // highest plane C reads
    lea  rax, [rax + rax + 1]           // highest plane B reads
    cmp  rax, rdx
    cmovb rax, rdx
    vpxorq zmm0, zmm0, zmm0
    mov  rdi, r15
    mov  ecx, 8
.Lcrtv_init_zv:
    mov  rdx, r11
.Lcrtv_init_zp:
    cmp  rdx, rax
    ja   .Lcrtv_init_zn
    mov  rbx, rdx
    shl  rbx, 6
    vmovdqa64 [rdi + rbx], zmm0
    inc  rdx
    jmp  .Lcrtv_init_zp
.Lcrtv_init_zn:
    add  rdi, 1024
    dec  ecx
    jnz  .Lcrtv_init_zv
    xor  eax, eax
    mov  [r15 + 16296], rax
    mov  [r15 + 16304], rax
    mov  [r15 + 16312], rax
    mov  [r15 + 16440], rax
    mov  [r15 + 16488], rax
    mov  [r15 + 16496], rax
    mov  [r15 + 16480], rax
    mov  [r15 + 16528], rax              // pending deferred w0 count = 0
    mov  qword ptr [r15 + 16400], 1
    mov  qword ptr [r15 + 16464], 8
    mov  qword ptr [r15 + 16472], 3
    mov  rax, [rsp + 1632]
    mov  [r15 + 16504], rax
    mov  qword ptr [r15 + 15936], 0
    mov  qword ptr [r15 + 15944], 256
    mov  qword ptr [r15 + 15952], 512
    mov  qword ptr [r15 + 15960], 768
    mov  qword ptr [r15 + 15968], 2112
    mov  qword ptr [r15 + 15976], 3072
    mov  qword ptr [r15 + 15984], 2560
    mov  qword ptr [r15 + 15992], 4672
    mov  qword ptr [r15 + 16000], 5184
    vmovdqa64 [r15 + 10368], zmm0
    vmovdqa64 [r15 + 10432], zmm0
    vmovdqa64 [r15 + 10496], zmm0
    vmovdqa64 [r15 + 10560], zmm0
    vmovdqa64 [r15 + 10624], zmm0
    vmovdqa64 [r15 + 10688], zmm0
    vmovdqa64 [r15 + 10752], zmm0
    vmovdqu64 [r15 + 16016], zmm0
    vmovdqu64 [r15 + 16080], zmm0
    vmovdqu64 [r15 + 16144], zmm0
    vmovdqu64 [r15 + 16208], zmm0
    mov  rdx, r10
    xor  ecx, ecx
.Lcrtv_init_pk:
    mov  rax, rdx
    and  rax, -64
    mov  [r15 + 16240 + 4*rcx], rax
    mov  esi, edx
    and  esi, 63
    mov  [r15 + 16016 + 8*rcx], rsi
    mov  edi, 64
    sub  edi, esi
    mov  [r15 + 16128 + 8*rcx], rdi
    add  rdx, r10
    add  ecx, 2
    cmp  ecx, 14
    jb   .Lcrtv_init_pk
    jmp  .Lcrtv_init_done
.Lcrtv_init_no:
    cmp  qword ptr [r15 + 16424], 2
    jae  .Lcrtm_slow                    // many segments, not for the block path: one by one
    // Preload ZMM Garner constants and res_ptrs[0..8] only when non-block batch loop runs
    mov  r14, [rsp + 1808]              // k_primes
    cmp  qword ptr [rsp + 2496], 0
    jne  .Lcrt_do_preload_k345
    cmp  r14, 3
    jb   .Lcrtv_init_done
    cmp  r14, 5
    ja   .Lcrtv_init_done
.Lcrt_do_preload_k345:
    mov  rdx, [rsp + 1648]              // cfg *
    mov  rsi, [rsp + 1640]              // residues **
    mov  rax, [rsi + 0]
    mov  [rsp + 1856], rax              // res_ptrs[0]
    mov  rax, [rsi + 8]
    mov  [rsp + 1864], rax              // res_ptrs[1]
    mov  rax, [rsi + 16]
    mov  [rsp + 1872], rax              // res_ptrs[2]

    mov  r9,  [rdx + 48]                // primes *
    mov  r10, [rdx + 56]                // inv_primes *
    mov  r11, [rdx + 64]                // garner_inv *
    vbroadcastsd zmm6,  [r9 + 8]        // p1
    vbroadcastsd zmm7,  [r10 + 8]       // inv_p1
    vbroadcastsd zmm8,  [r11 + 8]       // ginv1
    vbroadcastsd zmm9,  [r9 + 16]       // p2
    vbroadcastsd zmm10, [r10 + 16]      // inv_p2
    vbroadcastsd zmm11, [r11 + 16]      // ginv2
    vbroadcastsd zmm12, [r9 + 0]        // p0
    vcmppd       k1, zmm12, zmm9, 13
    vsubpd       zmm12 {k1}, zmm12, zmm9 // p0_mod_p2

    cmp  r14, 4
    jb   .Lcrtv_init_done
    mov  rax, [rsi + 24]
    mov  [rsp + 1880], rax              // res_ptrs[3]
    vbroadcastsd zmm13, [r9 + 24]       // p3
    vbroadcastsd zmm14, [r10 + 24]      // inv_p3
    vbroadcastsd zmm15, [r11 + 24]      // ginv3
    vbroadcastsd zmm21, [r9 + 8]        // p1
    vcmppd       k1, zmm21, zmm13, 13
    vsubpd       zmm21 {k1}, zmm21, zmm13 // p1_mod_p3
    vbroadcastsd zmm22, [r9 + 0]        // p0
    vcmppd       k1, zmm22, zmm13, 13
    vsubpd       zmm22 {k1}, zmm22, zmm13 // p0_mod_p3

    cmp  r14, 5
    jb   .Lcrtv_init_done
    mov  rax, [rsi + 32]
    mov  [rsp + 1928], rax              // res_ptrs[4]
    vbroadcastsd zmm23, [r9 + 32]       // p4
    vbroadcastsd zmm24, [r10 + 32]      // inv_p4
    vbroadcastsd zmm25, [r11 + 32]      // ginv4
    vbroadcastsd zmm26, [r9 + 16]       // p2
    vcmppd       k1, zmm26, zmm23, 13
    vsubpd       zmm26 {k1}, zmm26, zmm23 // p2_mod_p4
    vbroadcastsd zmm27, [r9 + 8]        // p1
    vcmppd       k1, zmm27, zmm23, 13
    vsubpd       zmm27 {k1}, zmm27, zmm23 // p1_mod_p4
    vbroadcastsd zmm28, [r9 + 0]        // p0
    vcmppd       k1, zmm28, zmm23, 13
    vsubpd       zmm28 {k1}, zmm28, zmm23 // p0_mod_p4
    vmovsd       [rsp + 2432], xmm23    // save p4
    vmovsd       [rsp + 2440], xmm24    // save inv_p4
    vmovsd       [rsp + 2448], xmm25    // save ginv4
    vmovsd       [rsp + 2456], xmm26    // save p2_mod_p4
    vmovsd       [rsp + 2464], xmm27    // save p1_mod_p4
    vmovsd       [rsp + 2472], xmm28    // save p0_mod_p4

    cmp  r14, 6
    jb   .Lcrtv_init_done
    mov  rax, [rsi + 40]
    mov  [rsp + 2520], rax              // res_ptrs[5]
    vmovsd xmm0, [r9 + 40]              // p5
    vmovsd [rsp + 3680], xmm0
    vmovsd xmm1, [r10 + 40]             // inv_p5
    vmovsd [rsp + 3688], xmm1
    vmovsd xmm1, [r11 + 40]             // ginv5
    vmovsd [rsp + 3696], xmm1
    vmovsd xmm1, [r9 + 24]              // p3
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3704], xmm1           // p3_mod_p5
    vmovsd xmm1, [r9 + 16]              // p2
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3712], xmm1           // p2_mod_p5
    vmovsd xmm1, [r9 + 8]               // p1
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3720], xmm1           // p1_mod_p5
    vmovsd xmm1, [r9 + 0]               // p0
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3728], xmm1           // p0_mod_p5

    cmp  r14, 7
    jb   .Lcrtv_init_done
    mov  rax, [rsi + 48]
    mov  [rsp + 2528], rax              // res_ptrs[6]
    vmovsd xmm0, [r9 + 48]              // p6
    vmovsd [rsp + 3744], xmm0
    vmovsd xmm1, [r10 + 48]             // inv_p6
    vmovsd [rsp + 3752], xmm1
    vmovsd xmm1, [r11 + 48]             // ginv6
    vmovsd [rsp + 3760], xmm1
    vmovsd xmm1, [r9 + 32]              // p4
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3768], xmm1           // p4_mod_p6
    vmovsd xmm1, [r9 + 24]              // p3
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3776], xmm1           // p3_mod_p6
    vmovsd xmm1, [r9 + 16]              // p2
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3784], xmm1           // p2_mod_p6
    vmovsd xmm1, [r9 + 8]               // p1
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3792], xmm1           // p1_mod_p6
    vmovsd xmm1, [r9 + 0]               // p0
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 3800], xmm1           // p0_mod_p6

    cmp  r14, 8
    jb   .Lcrtv_init_done
    mov  rax, [rsi + 56]
    mov  [rsp + 5440], rax              // res_ptrs[7]
    vmovsd xmm0, [r9 + 56]              // p7
    vmovsd [rsp + 5456], xmm0
    vmovsd xmm1, [r10 + 56]             // inv_p7
    vmovsd [rsp + 5464], xmm1
    vmovsd xmm1, [r11 + 56]             // ginv7
    vmovsd [rsp + 5472], xmm1
    vmovsd xmm1, [r9 + 40]              // p5
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5480], xmm1           // p5_mod_p7
    vmovsd xmm1, [r9 + 32]              // p4
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5488], xmm1           // p4_mod_p7
    vmovsd xmm1, [r9 + 24]              // p3
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5496], xmm1           // p3_mod_p7
    vmovsd xmm1, [r9 + 16]              // p2
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5504], xmm1           // p2_mod_p7
    vmovsd xmm1, [r9 + 8]               // p1
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5512], xmm1           // p1_mod_p7
    vmovsd xmm1, [r9 + 0]               // p0
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5520], xmm1           // p0_mod_p7

    cmp  r14, 9
    jb   .Lcrtv_init_done
    mov  rax, [rsi + 64]
    mov  [rsp + 5448], rax              // res_ptrs[8]
    vmovsd xmm0, [r9 + 64]              // p8
    vmovsd [rsp + 5536], xmm0
    vmovsd xmm1, [r10 + 64]             // inv_p8
    vmovsd [rsp + 5544], xmm1
    vmovsd xmm1, [r11 + 64]             // ginv8
    vmovsd [rsp + 5552], xmm1
    vmovsd xmm1, [r9 + 48]              // p6
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5560], xmm1           // p6_mod_p8
    vmovsd xmm1, [r9 + 40]              // p5
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5568], xmm1           // p5_mod_p8
    vmovsd xmm1, [r9 + 32]              // p4
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5576], xmm1           // p4_mod_p8
    vmovsd xmm1, [r9 + 24]              // p3
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5584], xmm1           // p3_mod_p8
    vmovsd xmm1, [r9 + 16]              // p2
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5592], xmm1           // p2_mod_p8
    vmovsd xmm1, [r9 + 8]               // p1
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5600], xmm1           // p1_mod_p8
    vmovsd xmm1, [r9 + 0]               // p0
    vcmpsd k1, xmm1, xmm0, 13
    vsubsd xmm1 {k1}, xmm1, xmm0
    vmovsd [rsp + 5608], xmm1           // p0_mod_p8
.Lcrtv_init_done:

.p2align 4
.Lcrt_batch_loop:
    cmp  qword ptr [rsp + 1944], 0
    je   .Lcrt_batch_loop_go
    mov  rax, [rsp + 1936]
    cmp  qword ptr [rax + 16432], 0
    jne  .Lcrtd_enter                   // the block driver runs the whole call
    cmp  qword ptr [rax + 16296], 8
    jb   .Lcrt_batch_loop_go
    mov  qword ptr [rax + 16408], 0
    jmp  .Lcrtv_emit                    // 64 coefficients are waiting: place them
.Lcrt_batch_loop_go:
    mov  rcx, [rsp + 1816]              // count
    mov  rax, [rsp + 1656]              // idx
    sub  rcx, rax                       // rem = count - idx
    jz   .Lcrt_batches_done

    // 32-lane (4-ZMM) dual-pipe Garner + AVX512F vpmuludq fast path:
    cmp  rcx, 32
    jb   .Lcrt_batch8_entry
    cmp  qword ptr [rsp + 2536], 0
    je   .Lcrt_chk32_k69
    mov  r14, [rsp + 1808]
    mov  qword ptr [rsp + 1664], 32
    jmp  .Lcrt_batch32_wide
.Lcrt_chk32_k69:
    cmp  qword ptr [rsp + 2496], 0
    je   .Lcrt_chk32_f4
    mov  r14, [rsp + 1808]
    mov  qword ptr [rsp + 1664], 32
    jmp  .Lcrt_batch32_k34
.Lcrt_chk32_f4:
    cmp  qword ptr [rsp + 1888], 0
    je   .Lcrt_batch8_entry
    mov  r14, [rsp + 1808]              // k_primes
    cmp  r14, 4
    je   .Lcrt_chk32_k45
    cmp  r14, 5
    je   .Lcrt_chk32_k45
    cmp  r14, 3
    jne  .Lcrt_batch8_entry
    cmp  qword ptr [rsp + 1848], 3
    jne  .Lcrt_batch8_entry
    mov  rbx, [rsp + 1824]
    sub  rbx, 1
    cmp  rbx, 126                       // 1 <= b <= 127 -> (b - 1) in 0..126
    ja   .Lcrt_batch8_entry
    mov  qword ptr [rsp + 1664], 32
    jmp  .Lcrt_batch32_k34
.Lcrt_chk32_k45:
    cmp  qword ptr [rsp + 1848], 4
    jne  .Lcrt_batch8_entry
    mov  rbx, [rsp + 1824]
    sub  rbx, 1
    cmp  rbx, 126                       // 1 <= b <= 127 -> (b - 1) in 0..126
    ja   .Lcrt_batch8_entry
    mov  qword ptr [rsp + 1664], 32
    jmp  .Lcrt_batch32_k34

.Lcrt_batch8_entry:
    mov  ebx, 8
    cmp  rcx, 8
    cmovb rbx, rcx                      // batch_len = min(8, rem)
    mov  [rsp + 1664], rbx
    mov  ecx, 0xFF
    bzhi ecx, ecx, ebx
    kmovw k7, ecx                       // batch mask k7

    mov  r14, [rsp + 1808]              // k_primes
    cmp  r14, 3
    je   .Lcrt_garner_fast_k345
    cmp  r14, 4
    je   .Lcrt_garner_fast_k345
    cmp  r14, 5
    jne  .Lcrt_garner_generic_entry
    vbroadcastsd zmm23, [rsp + 2432]    // restore p4..p0_mod_p4 for 8-lane tail
    vbroadcastsd zmm24, [rsp + 2440]
    vbroadcastsd zmm25, [rsp + 2448]
    vbroadcastsd zmm26, [rsp + 2456]
    vbroadcastsd zmm27, [rsp + 2464]
    vbroadcastsd zmm28, [rsp + 2472]
    jmp  .Lcrt_garner_fast_k345

.Lcrt_garner_generic_entry:

    // Generic 8-wide Garner stage: for i = 1 .. k_primes - 1
    mov  rsi, [rsp + 1640]              // residues **
    mov  r8,  [rsi + 0]                 // res_ptrs[0]
    vmovupd zmm0 {k7}{z}, [r8 + 8*rax]
    vmovapd [rsp + 0], zmm0
    cmp  r14, 2
    jb   .Lcrt_convert_u64

    mov  rdx, [rsp + 1648]
    mov  r9,  [rdx + 48]                // primes *
    mov  r10, [rdx + 56]                // inv_primes *
    mov  r11, [rdx + 64]                // garner_inv *
    mov  ecx, 1                         // i = 1

.Lcrt_garner_i:
    vbroadcastsd zmm29, [r9 + 8*rcx]    // pi
    vbroadcastsd zmm30, [r10 + 8*rcx]   // inv_pi

    // acc = v[i - 1]; if acc >= pi: acc -= pi
    lea  rbx, [rcx - 1]
    shl  rbx, 6
    vmovapd zmm0, [rsp + rbx]
    vcmppd  k1, zmm0, zmm29, 13
    vsubpd  zmm0 {k1}, zmm0, zmm29

    // Inner Horner loop: for j = i - 2 down to 0
    cmp  rcx, 2
    jb   .Lcrt_garner_sub_ri
    lea  r15, [rcx - 2]                 // j = i - 2
.Lcrt_garner_j:
    vbroadcastsd zmm2, [r9 + 8*r15]     // pj
    vcmppd  k1, zmm2, zmm29, 13
    vsubpd  zmm2 {k1}, zmm2, zmm29      // pj_mod

    mov  rbx, r15
    shl  rbx, 6
    vmovapd zmm3, [rsp + rbx]           // v[j]
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29      // vj_mod

    ZMM_MUL_MOD zmm0, zmm2, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1

    sub  r15, 1
    jnc  .Lcrt_garner_j

.Lcrt_garner_sub_ri:
    mov  r8,  [rsi + 8*rcx]             // res_ptrs[i]
    vmovupd zmm1 {k7}{z}, [r8 + 8*rax]  // ri
    ZMM_SUB_MOD zmm0, zmm1, zmm0, k1    // diff = (ri - acc) mod pi
    vbroadcastsd zmm2, [r11 + 8*rcx]    // garner_inv[i]
    ZMM_MUL_MOD zmm0, zmm2, zmm16, zmm20, k1
    mov  rbx, rcx
    shl  rbx, 6
    vmovapd [rsp + rbx], zmm0           // v[i]

    inc  rcx
    cmp  rcx, r14
    jb   .Lcrt_garner_i

.Lcrt_convert_u64:
    // Convert v_buf[0 .. k_primes] in place from f64 -> u64 (8 lanes at a time)
    xor  ecx, ecx
.Lcrt_cvt_loop:
    mov  rbx, rcx
    shl  rbx, 6
    vcvttpd2uqq zmm0, [rsp + rbx]
    vmovdqa64   [rsp + rbx], zmm0
    inc  rcx
    cmp  rcx, r14
    jb   .Lcrt_cvt_loop
    jmp  .Lcrt_reconstruct

    // Register-resident unrolled 8-wide Garner + u64 conversion for k_primes == 3, 4, or 5
.p2align 4
.Lcrt_garner_fast_k345:
    mov  r8,  [rsp + 1856]              // res_ptrs[0]
    vmovupd zmm0 {k7}{z}, [r8 + 8*rax]
    vmovapd zmm4, zmm0                  // v0 (f64)

    // i = 1: v1 = ((r1 - (v0 mod p1)) * ginv1) mod p1
    vmovapd zmm29, zmm6                 // p1
    vmovapd zmm30, zmm7                 // inv_p1
    vcmppd  k1, zmm0, zmm29, 13
    vsubpd  zmm0 {k1}, zmm0, zmm29
    mov  r8,  [rsp + 1864]              // res_ptrs[1]
    vmovupd zmm1 {k7}{z}, [r8 + 8*rax]
    ZMM_SUB_MOD zmm0, zmm1, zmm0, k1
    ZMM_MUL_MOD zmm0, zmm8, zmm16, zmm20, k1
    vmovapd zmm5, zmm0                  // v1 (f64)

    // i = 2: acc = ((v1 mod p2) * p0_mod_p2 + (v0 mod p2)) mod p2
    vmovapd zmm29, zmm9                 // p2
    vmovapd zmm30, zmm10                // inv_p2
    vcmppd  k1, zmm0, zmm29, 13
    vsubpd  zmm0 {k1}, zmm0, zmm29
    vmovapd zmm3, zmm4
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29
    ZMM_MUL_MOD zmm0, zmm12, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1
    mov  r8,  [rsp + 1872]              // res_ptrs[2]
    vmovupd zmm1 {k7}{z}, [r8 + 8*rax]
    ZMM_SUB_MOD zmm0, zmm1, zmm0, k1
    ZMM_MUL_MOD zmm0, zmm11, zmm16, zmm20, k1
    vmovapd zmm2, zmm0                  // v2 (f64)

    cmp  r14, 4
    jb   .Lcrt_garner_fast_cvt

    // i = 3: Horner acc over j = 1, 0 modulo p3
    vmovapd zmm29, zmm13                // p3
    vmovapd zmm30, zmm14                // inv_p3
    vcmppd  k1, zmm0, zmm29, 13
    vsubpd  zmm0 {k1}, zmm0, zmm29
    vmovapd zmm3, zmm5                  // v1
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29
    ZMM_MUL_MOD zmm0, zmm21, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1
    vmovapd zmm3, zmm4                  // v0
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29
    ZMM_MUL_MOD zmm0, zmm22, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1
    mov  r8,  [rsp + 1880]              // res_ptrs[3]
    vmovupd zmm1 {k7}{z}, [r8 + 8*rax]
    ZMM_SUB_MOD zmm0, zmm1, zmm0, k1
    ZMM_MUL_MOD zmm0, zmm15, zmm16, zmm20, k1
    vmovapd     zmm19, zmm0             // v3 (f64)
    vcvttpd2uqq zmm0, zmm0
    vmovdqa64   [rsp + 192], zmm0

    cmp  r14, 5
    jb   .Lcrt_garner_fast_cvt

    // i = 4: Horner acc over j = 2, 1, 0 modulo p4
    vmovapd zmm0,  zmm19                // v3
    vmovapd zmm29, zmm23                // p4
    vmovapd zmm30, zmm24                // inv_p4
    vcmppd  k1, zmm0, zmm29, 13
    vsubpd  zmm0 {k1}, zmm0, zmm29
    vmovapd zmm3, zmm2                  // v2
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29
    ZMM_MUL_MOD zmm0, zmm26, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1
    vmovapd zmm3, zmm5                  // v1
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29
    ZMM_MUL_MOD zmm0, zmm27, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1
    vmovapd zmm3, zmm4                  // v0
    vcmppd  k2, zmm3, zmm29, 13
    vsubpd  zmm3 {k2}, zmm3, zmm29
    ZMM_MUL_MOD zmm0, zmm28, zmm16, zmm20, k1
    ZMM_ADD_MOD zmm0, zmm0, zmm3, k1
    mov  r8,  [rsp + 1928]              // res_ptrs[4]
    vmovupd zmm1 {k7}{z}, [r8 + 8*rax]
    ZMM_SUB_MOD zmm0, zmm1, zmm0, k1
    ZMM_MUL_MOD zmm0, zmm25, zmm16, zmm20, k1
    vcvttpd2uqq zmm0, zmm0
    vmovdqa64   [rsp + 256], zmm0

.Lcrt_garner_fast_cvt:
    vcvttpd2uqq zmm4, zmm4
    vcvttpd2uqq zmm5, zmm5
    vcvttpd2uqq zmm2, zmm2
    vmovdqa64   [rsp + 0],   zmm4
    vmovdqa64   [rsp + 64],  zmm5
    vmovdqa64   [rsp + 128], zmm2

.Lcrt_reconstruct:
    // Reconstruct multi-word integer and propagate carry for each lane in batch_len.
    cmp  qword ptr [rsp + 2536], 0
    jne  .Lcrt_wide_entry8
    cmp  qword ptr [rsp + 2496], 0
    jne  .Lcrt_k67_entry8
    // Register-resident streaming bit-accumulator fast path when is_fast4 == 1:
    cmp  qword ptr [rsp + 1888], 0
    je   .Lcrt_generic_lanes
    mov  r13, [rsp + 1848]              // k_words

    // Dedicated register-resident 3-prime fast path (k_primes == 3, k_words == 3, 1 <= b <= 127):
    // Keeps 192-bit carry in r14:r13:r12 AND out_cur/out_end in r15/r11 across all 8 lanes!
    cmp  qword ptr [rsp + 1808], 3
    jne  .Lcrt_f4_general_entry
    cmp  r13, 3
    jne  .Lcrt_f4_general_entry
    mov  rbx, [rsp + 1824]
    sub  rbx, 1
    cmp  rbx, 126                       // 1 <= b <= 127 -> (b - 1) in 0..126
    ja   .Lcrt_f4_general_entry

    mov  r12, [rsp + 1152 + 0]
    mov  r13, [rsp + 1152 + 8]
    mov  r14, [rsp + 1152 + 16]
    mov  r15, [rsp + 1896]              // out_cur (register-resident)
    mov  r11, [rsp + 1920]              // out_end (register-resident)
    mov  rbx, [rsp + 1904]              // acc_word
    mov  rsi, [rsp + 1912]              // acc_bits in 0..63
    xor  edi, edi                       // lane = 0

.p2align 4
.Lcrt_k3_loop:
    mov  r8,  [rsp + 8*rdi]             // v0
    xor  r9d, r9d
    xor  r10d, r10d
    mov  rdx, [rsp + 64 + 8*rdi]        // v1
    mulx rcx, rax, [rsp + 1728]         // v1 * P1[0]
    add  r8,  rax
    adc  r9,  rcx
    mov  rdx, [rsp + 128 + 8*rdi]       // v2 (stays in rdx for signed check)
    mulx rcx, rax, [rsp + 1736]         // v2 * P2[0]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    mulx rcx, rax, [rsp + 1744]         // v2 * P2[1]
    add  r9,  rax
    adc  r10, rcx

    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt_k3_add_c
    cmp  rdx, [rsp + 1680]
    jbe  .Lcrt_k3_add_c
    sub  r8,  [rsp + 1696]
    sbb  r9,  [rsp + 1704]
    sbb  r10, [rsp + 1712]
.Lcrt_k3_add_c:
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14

    // Compute next carry (r14:r13:r12) immediately via BMI2 shifts (zero microcoded shrd cl!)
    mov  eax, dword ptr [rsp + 1824]    // b in 1..127
    cmp  eax, 64
    je   .Lcrt_k3_b64
    ja   .Lcrt_k3_gt64
    mov  edx, 64
    sub  edx, eax                       // 64 - b in 1..63
    shrx r12, r8,  rax
    shlx rcx, r9,  rdx
    or   r12, rcx
    shrx r13, r9,  rax
    shlx rcx, r10, rdx
    or   r13, rcx
    sarx r14, r10, rax
    bzhi rcx, r8,  rax
    jmp  .Lcrt_k3_pack
.Lcrt_k3_gt64:
    sub  eax, 64                        // b_hi in 1..63
    mov  edx, 64
    sub  edx, eax                       // 64 - b_hi in 1..63
    shrx r12, r9,  rax
    shlx rcx, r10, rdx
    or   r12, rcx
    sarx r13, r10, rax
    mov  r14, r10
    sar  r14, 63
    shlx r10, r8,  rsi
    or   rbx, r10
    cmp  r15, r11
    jae  .Lcrt_k3_gt64_skip_lo
    mov  [r15], rbx
    add  r15, 8
.Lcrt_k3_gt64_skip_lo:
    mov  edx, 63
    sub  edx, esi
    shr  r8,  1
    shrx rbx, r8,  rdx
    bzhi rcx, r9,  rax
    jmp  .Lcrt_k3_pack
.Lcrt_k3_b64:
    mov  r12, r9
    mov  r13, r10
    mov  r14, r10
    sar  r14, 63
    mov  rcx, r8
.Lcrt_k3_pack:
    shlx r8,  rcx, rsi
    or   rbx, r8
    mov  edx, esi                       // old_acc_bits
    add  esi, eax                       // new_acc_bits
    cmp  esi, 64
    jb   .Lcrt_k3_next
    cmp  r15, r11
    jae  .Lcrt_k3_skip_st
    mov  [r15], rbx
    add  r15, 8
.Lcrt_k3_skip_st:
    sub  esi, 64
    mov  eax, 63
    sub  eax, edx                       // 63 - old_acc_bits
    shr  rcx, 1
    shrx rbx, rcx, rax
.Lcrt_k3_next:
    inc  rdi
    cmp  rdi, [rsp + 1664]
    jb   .Lcrt_k3_loop

    mov  [rsp + 1896], r15
    mov  [rsp + 1904], rbx
    mov  [rsp + 1912], rsi
    mov  [rsp + 1152 + 0],  r12
    mov  [rsp + 1152 + 8],  r13
    mov  [rsp + 1152 + 16], r14
    jmp  .Lcrt_next_batch

.Lcrt_f4_general_entry:
    // Dedicated register-resident 4-prime fast path (k_primes == 4, k_words == 4, 65 <= b <= 127):
    // Keeps 256-bit carry in r15:r14:r13:r12, acc_word/acc_bits in rbx/rsi, and out_cur/out_end
    // in k3/k4 across all 8 lanes (eliminating stack forwarding stalls and per-lane branches).
    cmp  qword ptr [rsp + 1808], 4
    jne  .Lcrt_f4_general_body
    cmp  r13, 4
    jne  .Lcrt_f4_general_body
    mov  rax, [rsp + 1824]              // b
    sub  rax, 65
    cmp  rax, 62                        // b in 65..127 -> (b - 65) in 0..62
    ja   .Lcrt_f4_general_body

    mov  r12, [rsp + 1152 + 0]
    mov  r13, [rsp + 1152 + 8]
    mov  r14, [rsp + 1152 + 16]
    mov  r15, [rsp + 1152 + 24]
    kmovq k3, qword ptr [rsp + 1896]    // out_cur
    kmovq k4, qword ptr [rsp + 1920]    // out_end
    inc  eax                            // b_hi = b - 64 in 1..63
    kmovd k5, eax
    mov  rbx, [rsp + 1904]              // acc_word
    mov  rsi, [rsp + 1912]              // acc_bits in 0..63
    xor  edi, edi                       // lane = 0

.p2align 4
.Lcrt_k4_gt64_loop:
    mov  r8,  [rsp + 8*rdi]             // v0
    xor  r9d, r9d
    xor  r10d, r10d
    xor  r11d, r11d
    mov  rdx, [rsp + 64 + 8*rdi]        // v1
    mulx rcx, rax, [rsp + 1728]
    add  r8,  rax
    adc  r9,  rcx
    mov  rdx, [rsp + 128 + 8*rdi]       // v2
    mulx rcx, rax, [rsp + 1736]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    mulx rcx, rax, [rsp + 1744]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mov  rdx, [rsp + 192 + 8*rdi]       // v3 (kept in rdx for signed check)
    mulx rcx, rax, [rsp + 1752]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    adc  r11, 0
    mulx rcx, rax, [rsp + 1760]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mulx rcx, rax, [rsp + 1768]
    add  r10, rax
    adc  r11, rcx

    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt_k4_add_c
    cmp  rdx, [rsp + 1680]
    jbe  .Lcrt_k4_add_c
    sub  r8,  [rsp + 1696]
    sbb  r9,  [rsp + 1704]
    sbb  r10, [rsp + 1712]
    sbb  r11, [rsp + 1720]

.Lcrt_k4_add_c:
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15

    kmovd eax, k5                       // b_hi (1..63)
    mov  ecx, 64
    sub  ecx, eax                       // 64 - b_hi (1..63)
    shrx r12, r9,  rax
    shlx r13, r10, rcx
    or   r12, r13
    shrx r13, r10, rax
    shlx r14, r11, rcx
    or   r13, r14
    sarx r14, r11, rax
    mov  r15, r11
    sar  r15, 63

    kmovq rdx, k3                       // out_cur
    kmovq r11, k4                       // out_end
    shlx r10, r8, rsi
    or   rbx, r10
    cmp  rdx, r11
    jae  .Lcrt_k4_skip_st_lo
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt_k4_skip_st_lo:
    mov  ecx, 63
    sub  ecx, esi                       // 63 - acc_bits (0..63)
    mov  rbx, r8
    shr  rbx, 1
    shrx rbx, rbx, rcx                  // (r8 >> 1) >> (63 - acc_bits)
    bzhi rcx, r9, rax                   // low b_hi bits of r9
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi                      // old_acc_bits
    add  esi, eax                       // new_acc_bits
    cmp  esi, 64
    jb   .Lcrt_k4_next_lane
    cmp  rdx, r11
    jae  .Lcrt_k4_skip_st_hi
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt_k4_skip_st_hi:
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d                     // 63 - old_acc_bits
    shr  rcx, 1
    shrx rbx, rcx, r11
.Lcrt_k4_next_lane:
    kmovq k3, rdx
    inc  rdi
    cmp  rdi, [rsp + 1664]
    jb   .Lcrt_k4_gt64_loop

    mov  [rsp + 1896], rdx              // save out_cur
    mov  [rsp + 1904], rbx              // save acc_word
    mov  [rsp + 1912], rsi              // save acc_bits
    mov  [rsp + 1152 + 0],  r12
    mov  [rsp + 1152 + 8],  r13
    mov  [rsp + 1152 + 16], r14
    mov  [rsp + 1152 + 24], r15
    jmp  .Lcrt_next_batch

    // ========================================================================
    // 32-lane (4-ZMM) dual-pipe Garner + AVX512F vpmuludq radix-2^30 CRT
    // ========================================================================
.p2align 4
.Lcrt_batch32_k34:
    mov  r9,  [rsp + 1936]
    add  r9,  16576                     // sequential Shoup (w, wp) table

    // i = 0: load 32 f64 residues r0[0..31]
    mov  r8,  [rsp + 1856]              // res_ptrs[0]
    lea  r8,  [r8 + 8*rax]
    vmovupd zmm0, [r8 + 0]
    vmovupd zmm1, [r8 + 64]
    vmovupd zmm2, [r8 + 128]
    vmovupd zmm3, [r8 + 192]
    vmovapd [rsp + 0],   zmm0
    vmovapd [rsp + 64],  zmm1
    vmovapd [rsp + 128], zmm2
    vmovapd [rsp + 192], zmm3

    // i = 1: v1 = ((r1 - v0) * ginv1) mod p1
    vmovapd zmm29, zmm6                 // p1
    vmovapd zmm30, zmm7                 // inv_p1
    mov  r8,  [rsp + 1864]              // res_ptrs[1]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    vmovapd [rsp + 256], zmm0
    vmovapd [rsp + 320], zmm1
    vmovapd [rsp + 384], zmm2
    vmovapd [rsp + 448], zmm3

    // i = 2: lazy Horner acc = v1 * p0_mod_p2 + v0; v2 = ((r2 - acc) * ginv2) mod p2
    vmovapd zmm29, zmm9                 // p2
    vmovapd zmm30, zmm10                // inv_p2
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 1872]              // res_ptrs[2]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    vmovapd [rsp + 512], zmm0
    vmovapd [rsp + 576], zmm1
    vmovapd [rsp + 640], zmm2
    vmovapd [rsp + 704], zmm3

    cmp  r14, 4
    jb   .Lcrt32_cvt_v01

    // i = 3: lazy Horner acc over j = 1, 0 modulo p3
    vmovapd zmm29, zmm13                // p3
    vmovapd zmm30, zmm14                // inv_p3
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 256
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 1880]              // res_ptrs[3]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    cmp  r14, 6
    jb   .Lcrt32_v3_cvt
    vmovapd [rsp + 2560], zmm0
    vmovapd [rsp + 2624], zmm1
    vmovapd [rsp + 2688], zmm2
    vmovapd [rsp + 2752], zmm3
.Lcrt32_v3_cvt:
    vcvttpd2uqq zmm4,  zmm0
    vcvttpd2uqq zmm5,  zmm1
    vcvttpd2uqq zmm27, zmm2
    vcvttpd2uqq zmm28, zmm3
    vmovdqa64 [rsp + 768], zmm4
    vmovdqa64 [rsp + 832], zmm5
    vmovdqa64 [rsp + 896], zmm27
    vmovdqa64 [rsp + 960], zmm28

    cmp  r14, 5
    jb   .Lcrt32_cvt_v01

    // i = 4: lazy Horner acc over j = 2, 1, 0 modulo p4
    vbroadcastsd zmm29, [rsp + 2432]    // p4
    vbroadcastsd zmm30, [rsp + 2440]    // inv_p4
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 512
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 256
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 1928]              // res_ptrs[4]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    vcvttpd2uqq zmm4,  zmm0
    vcvttpd2uqq zmm5,  zmm1
    vcvttpd2uqq zmm27, zmm2
    vcvttpd2uqq zmm28, zmm3
    vmovdqa64 [rsp + 2112], zmm4
    vmovdqa64 [rsp + 2176], zmm5
    vmovdqa64 [rsp + 2240], zmm27
    vmovdqa64 [rsp + 2304], zmm28

    cmp  r14, 6
    jb   .Lcrt32_cvt_v01
    cmp  r14, 7
    jb   .Lcrt32_garner_i5
    vmovapd [rsp + 2816], zmm0
    vmovapd [rsp + 2880], zmm1
    vmovapd [rsp + 2944], zmm2
    vmovapd [rsp + 3008], zmm3

.Lcrt32_garner_i5:
    // i = 5: lazy Horner acc over j = 3, 2, 1, 0 modulo p5
    vbroadcastsd zmm29, [rsp + 3680]    // p5
    vbroadcastsd zmm30, [rsp + 3688]    // inv_p5
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2560
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 512
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 256
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 2520]              // res_ptrs[5]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    vcvttpd2uqq zmm4,  zmm0
    vcvttpd2uqq zmm5,  zmm1
    vcvttpd2uqq zmm27, zmm2
    vcvttpd2uqq zmm28, zmm3
    vmovdqa64 [rsp + 3072], zmm4
    vmovdqa64 [rsp + 3136], zmm5
    vmovdqa64 [rsp + 3200], zmm27
    vmovdqa64 [rsp + 3264], zmm28

    cmp  r14, 7
    jb   .Lcrt32_cvt_v01
    cmp  r14, 8
    jb   .Lcrt32_garner_i6
    vmovapd [rsp + 4160], zmm0
    vmovapd [rsp + 4224], zmm1
    vmovapd [rsp + 4288], zmm2
    vmovapd [rsp + 4352], zmm3

.Lcrt32_garner_i6:
    // i = 6: lazy Horner acc over j = 4, 3, 2, 1, 0 modulo p6
    vbroadcastsd zmm29, [rsp + 3744]    // p6
    vbroadcastsd zmm30, [rsp + 3752]    // inv_p6
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2816
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2560
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 512
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 256
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 2528]              // res_ptrs[6]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    cmp  r14, 8
    jae  .Lcrt32_garner_i7
    vcvttpd2uqq zmm0, zmm0
    vcvttpd2uqq zmm1, zmm1
    vcvttpd2uqq zmm2, zmm2
    vcvttpd2uqq zmm3, zmm3
    vmovdqa64 [rsp + 2560], zmm0
    vmovdqa64 [rsp + 2624], zmm1
    vmovdqa64 [rsp + 2688], zmm2
    vmovdqa64 [rsp + 2752], zmm3
    jmp  .Lcrt32_cvt_v01

.Lcrt32_garner_i7:
    // Keep [rsp + 2560..2816) (v3_f64) intact for i = 7, 8; save v6_f64 at [rsp + 4416..4672)!
    vmovapd [rsp + 4416], zmm0
    vmovapd [rsp + 4480], zmm1
    vmovapd [rsp + 4544], zmm2
    vmovapd [rsp + 4608], zmm3

    // i = 7: lazy Horner acc over j = 5, 4, 3, 2, 1, 0 modulo p7
    vbroadcastsd zmm29, [rsp + 5456]    // p7
    vbroadcastsd zmm30, [rsp + 5464]    // inv_p7
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 4160
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2816
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2560
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 512
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 256
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 5440]              // res_ptrs[7]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    vcvttpd2uqq zmm4,  zmm0
    vcvttpd2uqq zmm5,  zmm1
    vcvttpd2uqq zmm27, zmm2
    vcvttpd2uqq zmm28, zmm3
    vmovdqa64 [rsp + 4672], zmm4
    vmovdqa64 [rsp + 4736], zmm5
    vmovdqa64 [rsp + 4800], zmm27
    vmovdqa64 [rsp + 4864], zmm28

    cmp  r14, 9
    jb   .Lcrt32_cvt_v6

    // i = 8: lazy Horner acc over j = 6, 5, 4, 3, 2, 1, 0 modulo p8
    vbroadcastsd zmm29, [rsp + 5536]    // p8
    vbroadcastsd zmm30, [rsp + 5544]    // inv_p8
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 4416
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 4160
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2816
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 2560
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 512
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 256
    ZMM_HORNER_SHOUP4 zmm0, zmm1, zmm2, zmm3, rsp, 0
    mov  r8,  [rsp + 5448]              // res_ptrs[8]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    ZMM_MUL_MOD_SHOUP4 zmm0, zmm1, zmm2, zmm3
    vcvttpd2uqq zmm0, zmm0
    vcvttpd2uqq zmm1, zmm1
    vcvttpd2uqq zmm2, zmm2
    vcvttpd2uqq zmm3, zmm3
    vmovdqa64 [rsp + 5184], zmm0
    vmovdqa64 [rsp + 5248], zmm1
    vmovdqa64 [rsp + 5312], zmm2
    vmovdqa64 [rsp + 5376], zmm3

.Lcrt32_cvt_v6:
    vcvttpd2uqq zmm0, [rsp + 4416]
    vcvttpd2uqq zmm1, [rsp + 4480]
    vcvttpd2uqq zmm2, [rsp + 4544]
    vcvttpd2uqq zmm3, [rsp + 4608]
    vmovdqa64 [rsp + 2560], zmm0
    vmovdqa64 [rsp + 2624], zmm1
    vmovdqa64 [rsp + 2688], zmm2
    vmovdqa64 [rsp + 2752], zmm3

.Lcrt32_cvt_v01:
    vcvttpd2uqq zmm0, [rsp + 0]
    vcvttpd2uqq zmm1, [rsp + 64]
    vcvttpd2uqq zmm2, [rsp + 128]
    vcvttpd2uqq zmm3, [rsp + 192]
    vmovdqa64 [rsp + 0],   zmm0
    vmovdqa64 [rsp + 64],  zmm1
    vmovdqa64 [rsp + 128], zmm2
    vmovdqa64 [rsp + 192], zmm3
    vcvttpd2uqq zmm0, [rsp + 256]
    vcvttpd2uqq zmm1, [rsp + 320]
    vcvttpd2uqq zmm2, [rsp + 384]
    vcvttpd2uqq zmm3, [rsp + 448]
    vmovdqa64 [rsp + 256], zmm0
    vmovdqa64 [rsp + 320], zmm1
    vmovdqa64 [rsp + 384], zmm2
    vmovdqa64 [rsp + 448], zmm3
    vcvttpd2uqq zmm0, [rsp + 512]
    vcvttpd2uqq zmm1, [rsp + 576]
    vcvttpd2uqq zmm2, [rsp + 640]
    vcvttpd2uqq zmm3, [rsp + 704]
    vmovdqa64 [rsp + 512], zmm0
    vmovdqa64 [rsp + 576], zmm1
    vmovdqa64 [rsp + 640], zmm2
    vmovdqa64 [rsp + 704], zmm3

    vpbroadcastq zmm30, [rsp + 2072]    // MASK30 = 0x3FFFFFFF
    cmp  r14, 3
    je   .Lcrt32_k3_reconstruct
    cmp  r14, 6
    jae  .Lcrt32_k67_entry32

    // k_primes == 4 or 5, k_words == 4, 1 <= b <= 127 across 32 lanes (4 x 8-lane sub-vectors)
    mov  r12, [rsp + 1152 + 0]
    mov  r13, [rsp + 1152 + 8]
    mov  r14, [rsp + 1152 + 16]
    mov  r15, [rsp + 1152 + 24]
    kmovq k3, qword ptr [rsp + 1896]    // out_cur
    kmovq k4, qword ptr [rsp + 1920]    // out_end
    mov  eax, dword ptr [rsp + 1824]
    cmp  eax, 64
    jbe  .Lcrt32_k4_set_k5
    sub  eax, 64                        // b_hi in 1..63 when b >= 65
.Lcrt32_k4_set_k5:
    kmovd k5, eax
    mov  rcx, 768
    mov  rdx, 2112
    cmp  qword ptr [rsp + 1808], 5
    cmove rcx, rdx
    add  rcx, rsp
    mov  [rsp + 2088], rcx              // &v_top[0]
    mov  rbx, [rsp + 1904]              // acc_word
    mov  rsi, [rsp + 1912]              // acc_bits
    xor  eax, eax
    mov  [rsp + 2080], rax              // sub_off = 0, 64, 128, 192

.p2align 4
.Lcrt32_k4_subvec:
    mov  rax, [rsp + 2080]
    mov  rdx, [rsp + 2088]
    add  rdx, rax
    mov  [rsp + 2096], rdx              // &v_top[sub_off]
    vmovdqa64 zmm0, [rsp + rax + 0]     // v0
    vmovdqa64 zmm1, [rsp + rax + 256]   // v1
    vmovdqa64 zmm2, [rsp + rax + 512]   // v2
    vmovdqa64 zmm3, [rsp + rax + 768]   // v3

    vpandq zmm16, zmm0, zmm30           // C0 = v0_0
    vpsrlq zmm17, zmm0, 30              // C1 = v0_1

    vpandq zmm0,  zmm1, zmm30           // v1_0
    vpsrlq zmm1,  zmm1, 30              // v1_1
    vpbroadcastq zmm28, [rsp + 1984]
    vpbroadcastq zmm29, [rsp + 1992]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm18, zmm1, zmm29         // C2 = v1_1 * P1_1
    vpaddq   zmm17, zmm17, zmm4

    vpandq zmm0,  zmm2, zmm30           // v2_0
    vpsrlq zmm1,  zmm2, 30              // v2_1
    vpbroadcastq zmm26, [rsp + 2000]
    vpbroadcastq zmm27, [rsp + 2008]
    vpbroadcastq zmm28, [rsp + 2016]
    vpbroadcastq zmm29, [rsp + 2024]
    vpmuludq zmm4,  zmm0, zmm26
    vpmuludq zmm5,  zmm0, zmm27
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm26
    vpmuludq zmm5,  zmm0, zmm28
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm1, zmm27
    vpmuludq zmm19, zmm0, zmm29         // C3 = v2_0 * P2_3
    vpaddq   zmm18, zmm18, zmm4
    vpmuludq zmm5,  zmm1, zmm28
    vpmuludq zmm20, zmm1, zmm29         // C4 = v2_1 * P2_3
    vpaddq   zmm19, zmm19, zmm5

    vpandq zmm0,  zmm3, zmm30           // v3_0
    vpsrlq zmm1,  zmm3, 30              // v3_1
    vpbroadcastq zmm25, [rsp + 2032]
    vpbroadcastq zmm26, [rsp + 2040]
    vpbroadcastq zmm27, [rsp + 2048]
    vpbroadcastq zmm28, [rsp + 2056]
    vpbroadcastq zmm29, [rsp + 2064]
    vpmuludq zmm4,  zmm0, zmm25
    vpmuludq zmm5,  zmm0, zmm26
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm25
    vpmuludq zmm5,  zmm0, zmm27
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm1, zmm26
    vpmuludq zmm5,  zmm0, zmm28
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm27
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm23, zmm1, zmm29         // C5 = v3_1 * P3_4
    vpaddq   zmm20, zmm20, zmm4

    cmp  qword ptr [rsp + 1808], 5
    jb   .Lcrt32_k4_only_carry

    vmovdqa64 zmm4, [rsp + rax + 2112]  // v4
    vpandq zmm0,  zmm4, zmm30           // v4_0
    vpsrlq zmm1,  zmm4, 30              // v4_1
    vpbroadcastq zmm28, [rsp + 2368]
    vpbroadcastq zmm29, [rsp + 2376]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpbroadcastq zmm28, [rsp + 2384]
    vpmuludq zmm5,  zmm0, zmm28
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm1, zmm29
    vpbroadcastq zmm29, [rsp + 2392]
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpbroadcastq zmm28, [rsp + 2400]
    vpmuludq zmm5,  zmm0, zmm28
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm1, zmm29
    vpmuludq zmm5,  zmm1, zmm28
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpbroadcastq zmm28, [rsp + 2408]
    vpbroadcastq zmm29, [rsp + 2416]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm24, zmm0, zmm29         // C6 = v4_0 * P4_6
    vpaddq   zmm23, zmm23, zmm4
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm2,  zmm1, zmm29         // C7 = v4_1 * P4_6
    vpaddq   zmm24, zmm24, zmm4

    // 2-way parallel unsigned carry propagation across C0..C7 -> .Lcrt32_k5_pack
    vpsrlq zmm4,  zmm16, 30
    vpsrlq zmm5,  zmm19, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm20, zmm20, zmm5
    vpsrlq zmm4,  zmm17, 30
    vpsrlq zmm5,  zmm20, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm23, zmm23, zmm5
    vpsrlq zmm4,  zmm18, 30
    vpsrlq zmm5,  zmm23, 30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpaddq zmm24, zmm24, zmm5
    vpsrlq zmm4,  zmm19, 30
    vpsrlq zmm5,  zmm24, 30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm20, zmm20, zmm4
    vpaddq zmm2,  zmm2,  zmm5
    vpsrlq zmm4,  zmm20, 30
    vptestmq k1,  zmm4,  zmm4
    kortestb k1,  k1
    jnz    .Lcrt32_k5_prop_fixup
.Lcrt32_k5_pack:

    CRT_R30_PACK_W01
    vpsrlq zmm3, zmm24, 12
    vpsllq zmm4, zmm2,  18
    vporq  zmm3, zmm3,  zmm4            // W3
    vpsrlq zmm2, zmm20, 8
    vpsllq zmm4, zmm23, 22
    vporq  zmm2, zmm2,  zmm4
    vpsllq zmm5, zmm24, 52
    vporq  zmm2, zmm2,  zmm5            // W2
    jmp    .Lcrt32_k4_store_w

.Lcrt32_k4_only_carry:
    vpxorq       zmm24, zmm24, zmm24    // C6 = 0
    cmp          qword ptr [rsp + 1840], 0
    je           .Lcrt32_k4_prop
    vpbroadcastq zmm28, [rsp + 1680]    // top_p >> 1
    vpcmpuq      k1, zmm3, zmm28, 6     // v3 > (top_p >> 1)
    kmovw        ecx, k1
    test         ecx, ecx
    jz           .Lcrt32_k4_prop
    vpbroadcastq zmm25, [rsp + 2368]    // PT4_0
    vpbroadcastq zmm26, [rsp + 2376]    // PT4_1
    vpbroadcastq zmm27, [rsp + 2384]    // PT4_2
    vpbroadcastq zmm28, [rsp + 2392]    // PT4_3
    vpbroadcastq zmm29, [rsp + 2400]    // PT4_4
    vpsubq       zmm16 {k1}, zmm16, zmm25
    vpsubq       zmm17 {k1}, zmm17, zmm26
    vpsubq       zmm18 {k1}, zmm18, zmm27
    vpsubq       zmm19 {k1}, zmm19, zmm28
    vpsubq       zmm20 {k1}, zmm20, zmm29
    vpbroadcastq zmm28, [rsp + 2408]    // PT4_5
    vpbroadcastq zmm29, [rsp + 2416]    // PT4_6
    vpsubq       zmm23 {k1}, zmm23, zmm28
    vpsubq       zmm24 {k1}, zmm24, zmm29

.Lcrt32_k4_prop:
    // 2-way parallel signed carry propagation across C0..C6
    vpsraq zmm4,  zmm16, 30
    vpsraq zmm5,  zmm19, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm20, zmm20, zmm5
    vpsraq zmm4,  zmm17, 30
    vpsraq zmm5,  zmm20, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm23, zmm23, zmm5
    vpsraq zmm4,  zmm18, 30
    vpsraq zmm5,  zmm23, 30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpaddq zmm24, zmm24, zmm5
    vpsraq zmm4,  zmm19, 30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm20, zmm20, zmm4
    vpandnq  zmm4, zmm30, zmm20
    vptestmq k1,   zmm4,  zmm4
    kortestb k1,   k1
    jnz    .Lcrt32_k4_prop_fixup
.Lcrt32_k4_pack:

    CRT_R30_PACK_W01
    vpsrlq zmm2, zmm20, 8
    vpsllq zmm4, zmm23, 22
    vporq  zmm2, zmm2,  zmm4
    vpsllq zmm5, zmm24, 52
    vporq  zmm2, zmm2,  zmm5            // W2
    vpsraq zmm3, zmm24, 12              // W3

.Lcrt32_k4_store_w:
    cmp  qword ptr [rsp + 1944], 0
    jne  .Lcrtv_take4
    vmovdqa64 [rsp + 1344], zmm0
    vmovdqa64 [rsp + 1408], zmm1
    vmovdqa64 [rsp + 1472], zmm2
    vmovdqa64 [rsp + 1536], zmm3

    xor  edi, edi
    kmovd eax, k5
    kmovq rdx, k3
    cmp  qword ptr [rsp + 1824], 64
    jbe  .Lcrt32_k4_lane_le64

    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt32_k4_chk_end
    cmp  qword ptr [rsp + 1808], 4
    jne  .Lcrt32_k4_lane
.Lcrt32_k4_chk_end:
    kmovq r11, k4
    lea  r8,  [rdx + 128]
    cmp  r8,  r11
    ja   .Lcrt32_k4_lane

.p2align 4
.Lcrt32_k4_fast_u:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    mov  r11, [rsp + 1536 + 8*rdi]
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15

    mov  ecx, 64
    sub  ecx, eax
    shrx r12, r9,  rax
    shlx r13, r10, rcx
    or   r12, r13
    shrx r13, r10, rax
    shlx r14, r11, rcx
    or   r13, r14
    sarx r14, r11, rax
    mov  r15, r11
    sar  r15, 63

    shlx r10, r8, rsi
    or   rbx, r10
    mov  [rdx], rbx
    add  rdx, 8

    mov  ecx, 63
    sub  ecx, esi
    mov  rbx, r8
    shr  rbx, 1
    shrx rbx, rbx, rcx
    bzhi rcx, r9, rax
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k4_fast_u_next
    mov  [rdx], rbx
    add  rdx, 8
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d
    shr  rcx, 1
    shrx rbx, rcx, r11
.Lcrt32_k4_fast_u_next:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k4_fast_u
    kmovq k3, rdx
    jmp  .Lcrt32_k4_subvec_next

.p2align 4
.Lcrt32_k4_lane:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    mov  r11, [rsp + 1536 + 8*rdi]

    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt32_k4_add_c
    cmp  qword ptr [rsp + 1808], 4
    je   .Lcrt32_k4_add_c
    mov  rcx, [rsp + 2096]
    mov  rcx, [rcx + 8*rdi]             // v_top[lane]
    cmp  rcx, [rsp + 1680]
    jbe  .Lcrt32_k4_add_c
    sub  r8,  [rsp + 1696]
    sbb  r9,  [rsp + 1704]
    sbb  r10, [rsp + 1712]
    sbb  r11, [rsp + 1720]

.Lcrt32_k4_add_c:
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15

    mov  ecx, 64
    sub  ecx, eax
    shrx r12, r9,  rax
    shlx r13, r10, rcx
    or   r12, r13
    shrx r13, r10, rax
    shlx r14, r11, rcx
    or   r13, r14
    sarx r14, r11, rax
    mov  r15, r11
    sar  r15, 63

    kmovq r11, k4
    shlx r10, r8, rsi
    or   rbx, r10
    cmp  rdx, r11
    jae  .Lcrt32_k4_skip_lo
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k4_skip_lo:
    mov  ecx, 63
    sub  ecx, esi
    mov  rbx, r8
    shr  rbx, 1
    shrx rbx, rbx, rcx
    bzhi rcx, r9, rax
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k4_next_lane
    cmp  rdx, r11
    jae  .Lcrt32_k4_skip_hi
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k4_skip_hi:
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d
    shr  rcx, 1
    shrx rbx, rcx, r11
.Lcrt32_k4_next_lane:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k4_lane
    kmovq k3, rdx
    jmp  .Lcrt32_k4_subvec_next

.p2align 4
.Lcrt32_k4_lane_le64:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    mov  r11, [rsp + 1536 + 8*rdi]

    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt32_k4_le64_add_c
    cmp  qword ptr [rsp + 1808], 4
    je   .Lcrt32_k4_le64_add_c
    mov  rcx, [rsp + 2096]
    mov  rcx, [rcx + 8*rdi]             // v_top[lane]
    cmp  rcx, [rsp + 1680]
    jbe  .Lcrt32_k4_le64_add_c
    sub  r8,  [rsp + 1696]
    sbb  r9,  [rsp + 1704]
    sbb  r10, [rsp + 1712]
    sbb  r11, [rsp + 1720]

.Lcrt32_k4_le64_add_c:
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15

    cmp  eax, 64
    je   .Lcrt32_k4_eq64
    mov  ecx, 64
    sub  ecx, eax
    shrx r12, r8,  rax
    shlx rdx, r9,  rcx
    or   r12, rdx
    shrx r13, r9,  rax
    shlx rdx, r10, rcx
    or   r13, rdx
    shrx r14, r10, rax
    shlx rdx, r11, rcx
    or   r14, rdx
    sarx r15, r11, rax
    bzhi rcx, r8,  rax
    jmp  .Lcrt32_k4_le64_pack
.Lcrt32_k4_eq64:
    mov  r12, r9
    mov  r13, r10
    mov  r14, r11
    mov  r15, r11
    sar  r15, 63
    mov  rcx, r8
.Lcrt32_k4_le64_pack:
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k4_le64_next
    kmovq rdx, k3
    kmovq r11, k4
    cmp  rdx, r11
    jae  .Lcrt32_k4_le64_skip
    mov  [rdx], rbx
    add  rdx, 8
    kmovq k3, rdx
.Lcrt32_k4_le64_skip:
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d
    shr  rcx, 1
    shrx rbx, rcx, r11
.Lcrt32_k4_le64_next:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k4_lane_le64

.Lcrt32_k4_subvec_next:
    mov  rax, [rsp + 2080]
    add  rax, 64
    mov  [rsp + 2080], rax
    cmp  rax, 256
    jb   .Lcrt32_k4_subvec

    kmovq rdx, k3
    mov  [rsp + 1896], rdx
    mov  [rsp + 1904], rbx
    mov  [rsp + 1912], rsi
    mov  [rsp + 1152 + 0],  r12
    mov  [rsp + 1152 + 8],  r13
    mov  [rsp + 1152 + 16], r14
    mov  [rsp + 1152 + 24], r15
    jmp  .Lcrt_next_batch

    // k_primes == 3, k_words == 3, 1 <= b <= 64 across 32 lanes (4 x 8-lane sub-vectors)
.p2align 4
.Lcrt32_k3_reconstruct:
    mov  r12, [rsp + 1152 + 0]
    mov  r13, [rsp + 1152 + 8]
    mov  r14, [rsp + 1152 + 16]
    mov  r15, [rsp + 1896]              // out_cur
    mov  r11, [rsp + 1920]              // out_end
    mov  rbx, [rsp + 1904]              // acc_word
    mov  rsi, [rsp + 1912]              // acc_bits
    xor  eax, eax
    mov  [rsp + 2080], rax

.p2align 4
.Lcrt32_k3_subvec:
    mov  rax, [rsp + 2080]
    vmovdqa64 zmm0, [rsp + rax + 0]     // v0
    vmovdqa64 zmm1, [rsp + rax + 256]   // v1
    vmovdqa64 zmm2, [rsp + rax + 512]   // v2

    vpandq zmm16, zmm0, zmm30           // C0
    vpsrlq zmm17, zmm0, 30              // C1

    vpandq zmm0,  zmm1, zmm30           // v1_0
    vpsrlq zmm1,  zmm1, 30              // v1_1
    vpbroadcastq zmm28, [rsp + 1984]
    vpbroadcastq zmm29, [rsp + 1992]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm18, zmm1, zmm29         // C2
    vpaddq   zmm17, zmm17, zmm4

    vpandq zmm0,  zmm2, zmm30           // v2_0
    vpsrlq zmm1,  zmm2, 30              // v2_1
    vpbroadcastq zmm26, [rsp + 2000]
    vpbroadcastq zmm27, [rsp + 2008]
    vpbroadcastq zmm28, [rsp + 2016]
    vpbroadcastq zmm29, [rsp + 2024]
    vpmuludq zmm4,  zmm0, zmm26
    vpmuludq zmm5,  zmm0, zmm27
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm26
    vpmuludq zmm5,  zmm0, zmm28
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm1, zmm27
    vpmuludq zmm19, zmm0, zmm29         // C3
    vpaddq   zmm18, zmm18, zmm4
    vpmuludq zmm5,  zmm1, zmm28
    vpmuludq zmm20, zmm1, zmm29         // C4
    vpaddq   zmm19, zmm19, zmm5

    cmp          qword ptr [rsp + 1840], 0
    je           .Lcrt32_k3_prop
    vpbroadcastq zmm28, [rsp + 1680]    // top_p >> 1
    vpcmpuq      k1, zmm2, zmm28, 6     // v2 > (top_p >> 1)
    kmovw        ecx, k1
    test         ecx, ecx
    jz           .Lcrt32_k3_prop
    vpbroadcastq zmm25, [rsp + 2032]    // PT3_0
    vpbroadcastq zmm26, [rsp + 2040]    // PT3_1
    vpbroadcastq zmm27, [rsp + 2048]    // PT3_2
    vpbroadcastq zmm28, [rsp + 2056]    // PT3_3
    vpbroadcastq zmm29, [rsp + 2064]    // PT3_4
    vpsubq       zmm16 {k1}, zmm16, zmm25
    vpsubq       zmm17 {k1}, zmm17, zmm26
    vpsubq       zmm18 {k1}, zmm18, zmm27
    vpsubq       zmm19 {k1}, zmm19, zmm28
    vpsubq       zmm20 {k1}, zmm20, zmm29

.Lcrt32_k3_prop:
    vpsraq zmm4,  zmm16, 30
    vpandq zmm16, zmm16, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpsraq zmm4,  zmm17, 30
    vpandq zmm17, zmm17, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpsraq zmm4,  zmm18, 30
    vpandq zmm18, zmm18, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpsraq zmm4,  zmm19, 30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm20, zmm20, zmm4

    CRT_R30_PACK_W01
    vpsraq zmm2, zmm20, 8               // W2
    cmp  qword ptr [rsp + 1944], 0
    jne  .Lcrtv_take3
    vmovdqa64 [rsp + 1344], zmm0
    vmovdqa64 [rsp + 1408], zmm1
    vmovdqa64 [rsp + 1472], zmm2

    xor  edi, edi
    cmp  qword ptr [rsp + 1824], 64
    je   .Lcrt32_k3_lane
    jb   .Lcrt32_k3_chk_fast_le64

    // 65 <= b <= 127: unbranched fast path when out_cur + 128 <= out_end
    lea  rax, [r15 + 128]
    cmp  rax, r11
    ja   .Lcrt32_k3_lane_gt64

.p2align 4
.Lcrt32_k3_fast_u_gt64:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14

    mov  eax, dword ptr [rsp + 1824]
    sub  eax, 64                        // b_hi in 1..63
    mov  edx, 64
    sub  edx, eax                       // 64 - b_hi in 1..63
    shrx r12, r9,  rax
    shlx rcx, r10, rdx
    or   r12, rcx
    sarx r13, r10, rax
    mov  r14, r10
    sar  r14, 63

    shlx r10, r8, rsi
    or   rbx, r10
    mov  [r15], rbx
    add  r15, 8

    mov  edx, 63
    sub  edx, esi
    shr  r8,  1
    shrx rbx, r8, rdx
    bzhi rcx, r9, rax
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  edx, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k3_fast_u_gt64_next
    mov  [r15], rbx
    add  r15, 8
    sub  esi, 64
    mov  eax, 63
    sub  eax, edx
    shr  rcx, 1
    shrx rbx, rcx, rax
.Lcrt32_k3_fast_u_gt64_next:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k3_fast_u_gt64
    jmp  .Lcrt32_k3_subvec_next

.p2align 4
.Lcrt32_k3_lane_gt64:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14

    mov  eax, dword ptr [rsp + 1824]
    sub  eax, 64                        // b_hi in 1..63
    mov  edx, 64
    sub  edx, eax                       // 64 - b_hi in 1..63
    shrx r12, r9,  rax
    shlx rcx, r10, rdx
    or   r12, rcx
    sarx r13, r10, rax
    mov  r14, r10
    sar  r14, 63

    shlx r10, r8, rsi
    or   rbx, r10
    cmp  r15, r11
    jae  .Lcrt32_k3_gt64_skip_lo
    mov  [r15], rbx
    add  r15, 8
.Lcrt32_k3_gt64_skip_lo:
    mov  edx, 63
    sub  edx, esi
    shr  r8,  1
    shrx rbx, r8, rdx
    bzhi rcx, r9, rax
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  edx, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k3_gt64_next
    cmp  r15, r11
    jae  .Lcrt32_k3_gt64_skip_hi
    mov  [r15], rbx
    add  r15, 8
.Lcrt32_k3_gt64_skip_hi:
    sub  esi, 64
    mov  eax, 63
    sub  eax, edx
    shr  rcx, 1
    shrx rbx, rcx, rax
.Lcrt32_k3_gt64_next:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k3_lane_gt64
    jmp  .Lcrt32_k3_subvec_next

.Lcrt32_k3_chk_fast_le64:
    // 1 <= b <= 63: unbranched fast path when out_cur + 64 <= out_end
    lea  rax, [r15 + 64]
    cmp  rax, r11
    ja   .Lcrt32_k3_lane

.p2align 4
.Lcrt32_k3_fast_le64:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14

    mov  eax, dword ptr [rsp + 1824]    // b in 1..63
    mov  edx, 64
    sub  edx, eax                       // 64 - b in 1..63
    shrx r12, r8,  rax
    shlx rcx, r9,  rdx
    or   r12, rcx
    shrx r13, r9,  rax
    shlx rcx, r10, rdx
    or   r13, rcx
    sarx r14, r10, rax
    bzhi rcx, r8,  rax

    shlx r8,  rcx, rsi
    or   rbx, r8
    mov  edx, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k3_fast_le64_next
    mov  [r15], rbx
    add  r15, 8
    sub  esi, 64
    mov  eax, 63
    sub  eax, edx
    shr  rcx, 1
    shrx rbx, rcx, rax
.Lcrt32_k3_fast_le64_next:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k3_fast_le64
    jmp  .Lcrt32_k3_subvec_next

.p2align 4
.Lcrt32_k3_lane:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14

    mov  eax, dword ptr [rsp + 1824]
    cmp  eax, 64
    je   .Lcrt32_k3_b64
    mov  edx, 64
    sub  edx, eax
    shrx r12, r8,  rax
    shlx rcx, r9,  rdx
    or   r12, rcx
    shrx r13, r9,  rax
    shlx rcx, r10, rdx
    or   r13, rcx
    sarx r14, r10, rax
    bzhi rcx, r8,  rax
    jmp  .Lcrt32_k3_pack
.Lcrt32_k3_b64:
    mov  r12, r9
    mov  r13, r10
    mov  r14, r10
    sar  r14, 63
    mov  rcx, r8
.Lcrt32_k3_pack:
    shlx r8,  rcx, rsi
    or   rbx, r8
    mov  edx, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k3_next_lane
    cmp  r15, r11
    jae  .Lcrt32_k3_skip_st
    mov  [r15], rbx
    add  r15, 8
.Lcrt32_k3_skip_st:
    sub  esi, 64
    mov  eax, 63
    sub  eax, edx
    shr  rcx, 1
    shrx rbx, rcx, rax
.Lcrt32_k3_next_lane:
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k3_lane

.Lcrt32_k3_subvec_next:
    mov  rax, [rsp + 2080]
    add  rax, 64
    mov  [rsp + 2080], rax
    cmp  rax, 256
    jb   .Lcrt32_k3_subvec

    mov  [rsp + 1896], r15
    mov  [rsp + 1904], rbx
    mov  [rsp + 1912], rsi
    mov  [rsp + 1152 + 0],  r12
    mov  [rsp + 1152 + 8],  r13
    mov  [rsp + 1152 + 16], r14
    jmp  .Lcrt_next_batch

    // ========================================================================
    // k_primes == 6..9 (k_words == k_primes - 1), 1 <= b <= 208
    // Shared by 32-lane batches (4 subvecs) and 1..8-lane tail (1 subvec)!
    // NOTE: Preserves zmm6..zmm15, zmm21, zmm22, and zmm31 across batches!
    // ========================================================================
.p2align 4
.Lcrt_k67_entry8:
    cmp  qword ptr [rsp + 1808], 9
    jb   .Lcrt_k67_e8_v7
    vmovdqa64 zmm0, [rsp + 512]
    vmovdqa64 [rsp + 5184], zmm0
.Lcrt_k67_e8_v7:
    cmp  qword ptr [rsp + 1808], 8
    jb   .Lcrt_k67_e8_v6
    vmovdqa64 zmm0, [rsp + 448]
    vmovdqa64 [rsp + 4672], zmm0
.Lcrt_k67_e8_v6:
    cmp  qword ptr [rsp + 1808], 7
    jb   .Lcrt_k67_e8_v5
    vmovdqa64 zmm0, [rsp + 384]
    vmovdqa64 [rsp + 2560], zmm0
.Lcrt_k67_e8_v5:
    vmovdqa64 zmm0, [rsp + 320]
    vmovdqa64 zmm1, [rsp + 256]
    vmovdqa64 zmm2, [rsp + 192]
    vmovdqa64 zmm3, [rsp + 128]
    vmovdqa64 zmm4, [rsp + 64]
    vmovdqa64 [rsp + 3072], zmm0
    vmovdqa64 [rsp + 2112], zmm1
    vmovdqa64 [rsp + 768],  zmm2
    vmovdqa64 [rsp + 512],  zmm3
    vmovdqa64 [rsp + 256],  zmm4
    vpbroadcastq zmm30, [rsp + 2072]    // MASK30
    mov  qword ptr [rsp + 2504], 64
    mov  rax, [rsp + 1664]
    mov  [rsp + 2512], rax
    jmp  .Lcrt32_k67_go

.p2align 4
.Lcrt32_k67_entry32:
    mov  qword ptr [rsp + 2504], 256
    mov  qword ptr [rsp + 2512], 8

.Lcrt32_k67_go:
    mov  rcx, [rsp + 1848]              // k_words in 5..8
    cmp  rcx, 8
    jae  .Lcrt32_k69_c_ok
    mov  rax, [rsp + 1152 + 8*rcx - 8]
    sar  rax, 63                        // sign-extend carry[k_words .. 8]
.Lcrt32_k69_c_sext:
    mov  [rsp + 1152 + 8*rcx], rax
    inc  rcx
    cmp  rcx, 8
    jb   .Lcrt32_k69_c_sext
.Lcrt32_k69_c_ok:
    mov  r12, [rsp + 1152 + 0]
    mov  r13, [rsp + 1152 + 8]
    mov  r14, [rsp + 1152 + 16]
    mov  r15, [rsp + 1152 + 24]
    mov  rax, [rsp + 1152 + 32]
    kmovq k5, rax
    mov  rax, [rsp + 1152 + 40]
    kmovq k6, rax
    kmovq k3, qword ptr [rsp + 1896]    // out_cur
    kmovq k4, qword ptr [rsp + 1920]    // out_end
    mov  rax, [rsp + 1808]
    mov  rcx, 3072
    mov  rdx, 2560
    cmp  rax, 7
    cmove rcx, rdx
    mov  rdx, 4672
    cmp  rax, 8
    cmove rcx, rdx
    mov  rdx, 5184
    cmp  rax, 9
    cmove rcx, rdx
    add  rcx, rsp
    mov  [rsp + 2088], rcx              // &v_top[0]
    mov  rbx, [rsp + 1904]              // acc_word
    mov  rsi, [rsp + 1912]              // acc_bits
    xor  eax, eax
    mov  [rsp + 2080], rax              // sub_off = 0

.p2align 4
.Lcrt32_k67_subvec:
    mov  rax, [rsp + 2080]
    mov  rdx, [rsp + 2088]
    add  rdx, rax
    mov  [rsp + 2096], rdx              // &v_top[sub_off]

    vmovdqa64 zmm0, [rsp + rax + 0]     // v0
    vpandq zmm16, zmm0, zmm30           // C0
    vpsrlq zmm17, zmm0, 30              // C1

    vmovdqa64 zmm1, [rsp + rax + 256]   // v1
    vpandq zmm0,  zmm1, zmm30           // v1_0
    vpsrlq zmm1,  zmm1, 30              // v1_1
    vpbroadcastq zmm28, [rsp + 1984]
    vpbroadcastq zmm29, [rsp + 1992]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm18, zmm1, zmm29         // C2
    vpaddq   zmm17, zmm17, zmm4

    vmovdqa64 zmm1, [rsp + rax + 512]   // v2
    vpandq zmm0,  zmm1, zmm30           // v2_0
    vpsrlq zmm1,  zmm1, 30              // v2_1
    vpbroadcastq zmm28, [rsp + 2000]
    vpbroadcastq zmm29, [rsp + 2008]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 2016]
    vpbroadcastq zmm29, [rsp + 2024]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm19, zmm0, zmm29         // C3
    vpaddq   zmm18, zmm18, zmm4
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm20, zmm1, zmm29         // C4
    vpaddq   zmm19, zmm19, zmm4

    vmovdqa64 zmm1, [rsp + rax + 768]   // v3
    vpandq zmm0,  zmm1, zmm30           // v3_0
    vpsrlq zmm1,  zmm1, 30              // v3_1
    vpbroadcastq zmm28, [rsp + 2032]
    vpbroadcastq zmm29, [rsp + 2040]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 2048]
    vpbroadcastq zmm29, [rsp + 2056]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpbroadcastq zmm28, [rsp + 2064]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm23, zmm1, zmm28         // C5
    vpaddq   zmm20, zmm20, zmm4

    vmovdqa64 zmm1, [rsp + rax + 2112]  // v4
    vpandq zmm0,  zmm1, zmm30           // v4_0
    vpsrlq zmm1,  zmm1, 30              // v4_1
    vpbroadcastq zmm28, [rsp + 2368]
    vpbroadcastq zmm29, [rsp + 2376]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 2384]
    vpbroadcastq zmm29, [rsp + 2392]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpbroadcastq zmm28, [rsp + 2400]
    vpbroadcastq zmm29, [rsp + 2408]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm24, zmm1, zmm29         // C6
    vpaddq   zmm23, zmm23, zmm4
    vpbroadcastq zmm28, [rsp + 2416]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm25, zmm1, zmm28         // C7
    vpaddq   zmm24, zmm24, zmm4

    vmovdqa64 zmm1, [rsp + rax + 3072]  // v5
    vpandq zmm0,  zmm1, zmm30           // v5_0
    vpsrlq zmm1,  zmm1, 30              // v5_1
    vpbroadcastq zmm28, [rsp + 3520]
    vpbroadcastq zmm29, [rsp + 3528]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 3536]
    vpbroadcastq zmm29, [rsp + 3544]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpbroadcastq zmm28, [rsp + 3552]
    vpbroadcastq zmm29, [rsp + 3560]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpbroadcastq zmm28, [rsp + 3568]
    vpbroadcastq zmm29, [rsp + 3576]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm26, zmm1, zmm29         // C8
    vpaddq   zmm25, zmm25, zmm4
    vpbroadcastq zmm28, [rsp + 3584]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm27, zmm1, zmm28         // C9
    vpaddq   zmm26, zmm26, zmm4

    vpxorq zmm2, zmm2, zmm2             // C10 = 0 (for k == 6)
    cmp  qword ptr [rsp + 1808], 7
    jb   .Lcrt32_k67_chk_sign

    vmovdqa64 zmm1, [rsp + rax + 2560]  // v6
    vpandq zmm0,  zmm1, zmm30           // v6_0
    vpsrlq zmm1,  zmm1, 30              // v6_1
    vpbroadcastq zmm28, [rsp + 3600]
    vpbroadcastq zmm29, [rsp + 3608]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 3616]
    vpbroadcastq zmm29, [rsp + 3624]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpbroadcastq zmm28, [rsp + 3632]
    vpbroadcastq zmm29, [rsp + 3640]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpbroadcastq zmm28, [rsp + 3648]
    vpbroadcastq zmm29, [rsp + 3656]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm25, zmm25, zmm4
    vpaddq   zmm26, zmm26, zmm5
    vpbroadcastq zmm28, [rsp + 3664]
    vpbroadcastq zmm29, [rsp + 3672]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm26, zmm26, zmm4
    vpaddq   zmm27, zmm27, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm2,  zmm1, zmm29         // C10
    vpaddq   zmm27, zmm27, zmm4

    cmp  qword ptr [rsp + 1808], 8
    jae  .Lcrt32_k89_accum

.Lcrt32_k67_chk_sign:
    cmp          qword ptr [rsp + 1840], 0
    je           .Lcrt32_k67_prop
    mov          rdx, [rsp + 2096]      // &v_top[sub_off]
    vmovdqa64    zmm0, [rdx]
    vpbroadcastq zmm28, [rsp + 1680]    // top_p >> 1
    vpcmpuq      k1, zmm0, zmm28, 6     // v_top > (top_p >> 1)
    kmovw        ecx, k1
    test         ecx, ecx
    jz           .Lcrt32_k67_prop
    vpbroadcastq zmm28, [rsp + 3456]    // PT67_0
    vpbroadcastq zmm29, [rsp + 3464]    // PT67_1
    vpsubq       zmm16 {k1}, zmm16, zmm28
    vpsubq       zmm17 {k1}, zmm17, zmm29
    vpbroadcastq zmm28, [rsp + 3472]    // PT67_2
    vpbroadcastq zmm29, [rsp + 3480]    // PT67_3
    vpsubq       zmm18 {k1}, zmm18, zmm28
    vpsubq       zmm19 {k1}, zmm19, zmm29
    vpbroadcastq zmm28, [rsp + 3488]    // PT67_4
    vpbroadcastq zmm29, [rsp + 3496]    // PT67_5
    vpsubq       zmm20 {k1}, zmm20, zmm28
    vpsubq       zmm23 {k1}, zmm23, zmm29
    vpbroadcastq zmm28, [rsp + 3504]    // PT67_6
    vpbroadcastq zmm29, [rsp + 3512]    // PT67_7
    vpsubq       zmm24 {k1}, zmm24, zmm28
    vpsubq       zmm25 {k1}, zmm25, zmm29
    vpbroadcastq zmm28, [rsp + 3808]    // PT67_8
    vpbroadcastq zmm29, [rsp + 3816]    // PT67_9
    vpsubq       zmm26 {k1}, zmm26, zmm28
    vpsubq       zmm27 {k1}, zmm27, zmm29
    vpbroadcastq zmm28, [rsp + 3824]    // PT67_10
    vpsubq       zmm2  {k1}, zmm2,  zmm28

.Lcrt32_k67_prop:
    // 3-way parallel signed carry propagation across C0..C10
    vpsraq zmm4,  zmm16, 30
    vpsraq zmm5,  zmm19, 30
    vpsraq zmm28, zmm24, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm20, zmm20, zmm5
    vpaddq zmm25, zmm25, zmm28
    vpsraq zmm4,  zmm17, 30
    vpsraq zmm5,  zmm20, 30
    vpsraq zmm28, zmm25, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm23, zmm23, zmm5
    vpaddq zmm26, zmm26, zmm28
    vpsraq zmm4,  zmm18, 30
    vpsraq zmm5,  zmm23, 30
    vpsraq zmm28, zmm26, 30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm23, zmm23, zmm30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpaddq zmm24, zmm24, zmm5
    vpaddq zmm27, zmm27, zmm28
    vpsraq zmm4,  zmm19, 30
    vpsraq zmm5,  zmm24, 30
    vpsraq zmm28, zmm27, 30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm24, zmm24, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm20, zmm20, zmm4
    vpaddq zmm25, zmm25, zmm5
    vpaddq zmm2,  zmm2,  zmm28          // C10 (signed, in [-2^50, 2^50))
    vporq    zmm4, zmm20, zmm25
    vpandnq  zmm4, zmm30, zmm4
    vptestmq k1,   zmm4,  zmm4
    kortestb k1,   k1
    jnz      .Lcrt32_k67_prop_fixup
.Lcrt32_k67_pack:

    CRT_R30_PACK_W01
    vpsrlq zmm3, zmm20, 8
    vpsllq zmm4, zmm23, 22
    vporq  zmm3, zmm3,  zmm4
    vpsllq zmm5, zmm24, 52
    vporq  zmm3, zmm3,  zmm5            // W2
    vpsrlq zmm16, zmm24, 12
    vpsllq zmm4,  zmm25, 18
    vporq  zmm16, zmm16, zmm4
    vpsllq zmm5,  zmm26, 48
    vporq  zmm16, zmm16, zmm5           // W3
    vpsrlq zmm17, zmm26, 16
    vpsllq zmm4,  zmm27, 14
    vporq  zmm17, zmm17, zmm4
    vpsllq zmm5,  zmm2,  44
    vporq  zmm17, zmm17, zmm5           // W4
    vpsraq zmm18, zmm2,  20             // W5 (sign-extended)

    cmp  qword ptr [rsp + 1944], 0
    jne  .Lcrtv_take6
    vmovdqa64 [rsp + 1344], zmm0
    vmovdqa64 [rsp + 1408], zmm1
    vmovdqa64 [rsp + 1472], zmm3
    vmovdqa64 [rsp + 1536], zmm16
    vmovdqa64 [rsp + 3328], zmm17
    vmovdqa64 [rsp + 3392], zmm18

    cmp  qword ptr [rsp + 1824], 160
    jbe  .Lcrt32_k67_b_le160
    vpsraq    zmm4, zmm18, 63
    vmovdqa64 [rsp + 4032], zmm4
    vmovdqa64 [rsp + 4096], zmm4
    jmp       .Lcrt32_k89_lanes

.Lcrt32_k67_b_le160:
    xor  edi, edi
    // Fast unbranched interior 8-lane loop when b in 129..160 and out_cur + 256 <= out_end!
    cmp  qword ptr [rsp + 2512], 8
    jne  .Lcrt32_k67_lane
    mov  ecx, dword ptr [rsp + 1824]
    cmp  ecx, 128
    jbe  .Lcrt32_k67_lane
    kmovq rdx, k3
    kmovq r11, k4
    lea  rax, [rdx + 256]
    cmp  rax, r11
    ja   .Lcrt32_k67_lane

.p2align 4
.Lcrt32_k67_fast_gt128:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    mov  r11, [rsp + 1536 + 8*rdi]
    mov  rax, [rsp + 3328 + 8*rdi]
    mov  rcx, [rsp + 3392 + 8*rdi]
    kmovq rdx, k5
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15
    adc  rax, rdx
    kmovq rdx, k6
    adc  rcx, rdx
    mov  rdx, rcx                       // S5

    mov  ecx, dword ptr [rsp + 1824]
    sub  ecx, 128                       // s = b - 128 in 1..32
    shrx r12, r10, rcx
    shrx r13, r11, rcx
    shrx r14, rax, rcx
    sarx r15, rdx, rcx                  // new_c3
    neg  ecx
    add  ecx, 64                        // 64 - s in 32..63
    shlx r11, r11, rcx
    or   r12, r11                       // new_c0
    shlx rax, rax, rcx
    or   r13, rax                       // new_c1
    shlx rcx, rdx, rcx
    or   r14, rcx                       // new_c2
    sar  rdx, 63
    kmovq k5, rdx
    kmovq k6, rdx

    kmovq rdx, k3
    shlx rax, r8, rsi
    or   rbx, rax
    mov  [rdx], rbx
    mov  ecx, 63
    sub  ecx, esi
    shr  r8,  1
    shrx rbx, r8, rcx
    shlx rax, r9, rsi
    or   rbx, rax
    mov  [rdx + 8], rbx
    add  rdx, 16
    shr  r9,  1
    shrx rbx, r9, rcx
    mov  eax, dword ptr [rsp + 1824]
    sub  eax, 128                       // s in 1..32
    bzhi rcx, r10, rax
    shlx r8,  rcx, rsi
    or   rbx, r8
    mov  r8d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k67_fgt_next
    mov  [rdx], rbx
    add  rdx, 8
    sub  esi, 64
    mov  r9d, 63
    sub  r9d, r8d
    shr  rcx, 1
    shrx rbx, rcx, r9
.Lcrt32_k67_fgt_next:
    kmovq k3, rdx
    inc  edi
    cmp  edi, 8
    jb   .Lcrt32_k67_fast_gt128
    jmp  .Lcrt32_k67_subvec_done

.p2align 4
.Lcrt32_k67_lane:
    mov  r8,  [rsp + 1344 + 8*rdi]
    mov  r9,  [rsp + 1408 + 8*rdi]
    mov  r10, [rsp + 1472 + 8*rdi]
    mov  r11, [rsp + 1536 + 8*rdi]
    mov  rax, [rsp + 3328 + 8*rdi]
    mov  rdx, [rsp + 3392 + 8*rdi]

    kmovq rcx, k5
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15
    adc  rax, rcx
    kmovq rcx, k6
    adc  rdx, rcx

    mov  ecx, dword ptr [rsp + 1824]    // b in 1..160
    cmp  ecx, 128
    ja   .Lcrt32_k67_gt128
    je   .Lcrt32_k67_eq128
    cmp  ecx, 64
    ja   .Lcrt32_k67_65_127
    je   .Lcrt32_k67_eq64

    // 1 <= b <= 63:
    sarx r12, rdx, rcx                  // new_c5 = S5 >>_arith b
    kmovq k6, r12
    shrx r12, rax, rcx                  // S4 >> b
    neg  ecx
    add  ecx, 64                        // 64 - b
    shlx rdx, rdx, rcx                  // S5 << (64 - b)
    or   r12, rdx                       // new_c4
    kmovq k5, r12
    mov  edx, dword ptr [rsp + 1824]    // b
    shrx r12, r8,  rdx
    shrx r13, r9,  rdx
    shrx r14, r10, rdx
    shrx r15, r11, rdx
    shlx r9,  r9,  rcx
    or   r12, r9
    shlx r10, r10, rcx
    or   r13, r10
    shlx r11, r11, rcx
    or   r14, r11
    shlx rax, rax, rcx
    or   r15, rax
    bzhi rcx, r8,  rdx
    mov  eax, edx
    jmp  .Lcrt32_k67_le64_pack

.Lcrt32_k67_eq64:
    mov  r12, r9
    mov  r13, r10
    mov  r14, r11
    mov  r15, rax
    kmovq k5, rdx
    sar  rdx, 63
    kmovq k6, rdx
    mov  rcx, r8
    mov  eax, 64
.Lcrt32_k67_le64_pack:
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k67_lane_next
    kmovq rdx, k3
    kmovq r11, k4
    cmp  rdx, r11
    jae  .Lcrt32_k67_le64_sk
    mov  [rdx], rbx
    add  rdx, 8
    kmovq k3, rdx
.Lcrt32_k67_le64_sk:
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d
    shr  rcx, 1
    shrx rbx, rcx, r11
    jmp  .Lcrt32_k67_lane_next

.Lcrt32_k67_eq128:
    mov  r12, r10
    mov  r13, r11
    mov  r14, rax
    mov  r15, rdx
    sar  rdx, 63
    kmovq k5, rdx
    kmovq k6, rdx
    kmovq rdx, k3
    kmovq r11, k4
    test esi, esi
    jnz  .Lcrt32_k67_b_pack_gen
    lea  rax, [rdx + 16]
    cmp  rax, r11
    ja   .Lcrt32_k67_b_pack_gen
    mov  [rdx],     r8
    mov  [rdx + 8], r9
    mov  rdx, rax
    kmovq k3, rdx
    jmp  .Lcrt32_k67_lane_next

.Lcrt32_k67_65_127:
    sub  ecx, 64                        // s = b - 64 in 1..63
    sarx r12, rdx, rcx                  // new_c4 = S5 >>_arith s
    kmovq k5, r12
    shrx r12, r9,  rcx                  // S1 >> s
    shrx r13, r10, rcx                  // S2 >> s
    shrx r14, r11, rcx                  // S3 >> s
    shrx r15, rax, rcx                  // S4 >> s
    neg  ecx
    add  ecx, 64                        // 64 - s in 1..63
    shlx r10, r10, rcx
    or   r12, r10                       // new_c0
    shlx r11, r11, rcx
    or   r13, r11                       // new_c1
    shlx rax, rax, rcx
    or   r14, rax                       // new_c2
    shlx rcx, rdx, rcx
    or   r15, rcx                       // new_c3
    sar  rdx, 63
    kmovq k6, rdx
    kmovq rdx, k3
    kmovq r11, k4

.Lcrt32_k67_b_pack_gen:
    shlx rax, r8, rsi
    or   rbx, rax
    cmp  rdx, r11
    jae  .Lcrt32_k67_b_sk0
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k67_b_sk0:
    mov  ecx, 63
    sub  ecx, esi
    shr  r8,  1
    shrx rbx, r8, rcx
    mov  eax, dword ptr [rsp + 1824]
    sub  eax, 64                        // s = b - 64 in 1..64
    mov  rcx, r9
    cmp  eax, 64
    je   .Lcrt32_k67_b_nobzhi
    bzhi rcx, rcx, rax
.Lcrt32_k67_b_nobzhi:
    shlx r8,  rcx, rsi
    or   rbx, r8
    mov  r8d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k67_b_done
    cmp  rdx, r11
    jae  .Lcrt32_k67_b_sk1
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k67_b_sk1:
    sub  esi, 64
    mov  r9d, 63
    sub  r9d, r8d
    shr  rcx, 1
    shrx rbx, rcx, r9
.Lcrt32_k67_b_done:
    kmovq k3, rdx
    jmp  .Lcrt32_k67_lane_next

.Lcrt32_k67_gt128:
    sub  ecx, 128                       // s = b - 128 in 1..32
    shrx r12, r10, rcx
    shrx r13, r11, rcx
    shrx r14, rax, rcx
    sarx r15, rdx, rcx                  // new_c3
    neg  ecx
    add  ecx, 64                        // 64 - s in 32..63
    shlx r11, r11, rcx
    or   r12, r11                       // new_c0
    shlx rax, rax, rcx
    or   r13, rax                       // new_c1
    shlx rcx, rdx, rcx
    or   r14, rcx                       // new_c2
    sar  rdx, 63
    kmovq k5, rdx
    kmovq k6, rdx

    kmovq rdx, k3
    kmovq r11, k4
    shlx rax, r8, rsi
    or   rbx, rax
    cmp  rdx, r11
    jae  .Lcrt32_k67_c_sk0
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k67_c_sk0:
    mov  ecx, 63
    sub  ecx, esi
    shr  r8,  1
    shrx rbx, r8, rcx
    shlx rax, r9, rsi
    or   rbx, rax
    cmp  rdx, r11
    jae  .Lcrt32_k67_c_sk1
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k67_c_sk1:
    shr  r9,  1
    shrx rbx, r9, rcx
    mov  eax, dword ptr [rsp + 1824]
    sub  eax, 128                       // s in 1..32
    bzhi rcx, r10, rax
    shlx r8,  rcx, rsi
    or   rbx, r8
    mov  r8d, esi
    add  esi, eax
    cmp  esi, 64
    jb   .Lcrt32_k67_c_done
    cmp  rdx, r11
    jae  .Lcrt32_k67_c_sk2
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k67_c_sk2:
    sub  esi, 64
    mov  r9d, 63
    sub  r9d, r8d
    shr  rcx, 1
    shrx rbx, rcx, r9
.Lcrt32_k67_c_done:
    kmovq k3, rdx

.Lcrt32_k67_lane_next:
    inc  rdi
    cmp  rdi, [rsp + 2512]
    jb   .Lcrt32_k67_lane

.Lcrt32_k67_subvec_done:
    mov  rax, [rsp + 2080]
    add  rax, 64
    mov  [rsp + 2080], rax
    cmp  rax, [rsp + 2504]
    jb   .Lcrt32_k67_subvec

    kmovq rdx, k3
    mov  [rsp + 1896], rdx
    mov  [rsp + 1904], rbx
    mov  [rsp + 1912], rsi
    mov  [rsp + 1152 + 0],  r12
    mov  [rsp + 1152 + 8],  r13
    mov  [rsp + 1152 + 16], r14
    mov  [rsp + 1152 + 24], r15
    kmovq rax, k5
    mov  [rsp + 1152 + 32], rax
    cmp  qword ptr [rsp + 1848], 6
    jb   .Lcrt_next_batch
    kmovq rax, k6
    mov  [rsp + 1152 + 40], rax
    jmp  .Lcrt_next_batch

    // k_primes == 8 or 9 radix-2^30 accumulation (C0..C14 -> W0..W7) + 8-word bit-packer
.p2align 4
.Lcrt32_k89_accum:
    vmovdqa64 zmm1, [rsp + rax + 4672]  // v7
    vpandq zmm0,  zmm1, zmm30           // v7_0
    vpsrlq zmm1,  zmm1, 30              // v7_1
    vpbroadcastq zmm28, [rsp + 5616]
    vpbroadcastq zmm29, [rsp + 5624]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 5632]
    vpbroadcastq zmm29, [rsp + 5640]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpbroadcastq zmm28, [rsp + 5648]
    vpbroadcastq zmm29, [rsp + 5656]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpbroadcastq zmm28, [rsp + 5664]
    vpbroadcastq zmm29, [rsp + 5672]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm25, zmm25, zmm4
    vpaddq   zmm26, zmm26, zmm5
    vpbroadcastq zmm28, [rsp + 5680]
    vpbroadcastq zmm29, [rsp + 5688]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm26, zmm26, zmm4
    vpaddq   zmm27, zmm27, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm27, zmm27, zmm4
    vpaddq   zmm2,  zmm2,  zmm5
    vpbroadcastq zmm28, [rsp + 5696]
    vpbroadcastq zmm29, [rsp + 5704]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm3,  zmm0, zmm29         // C11
    vpaddq   zmm2,  zmm2,  zmm4
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29         // C12
    vpaddq   zmm3,  zmm3,  zmm4

    cmp  qword ptr [rsp + 1808], 9
    jae  .Lcrt32_k9_accum
    vmovdqa64 zmm0, zmm5                // C12
    vpxorq    zmm1, zmm1, zmm1          // C13 = 0
    vpxorq    zmm4, zmm4, zmm4          // C14 = 0
    jmp  .Lcrt32_k89_chk_sign

.Lcrt32_k9_accum:
    // 3-way parallel unsigned carry pass across C0..C12 -> C13 before adding v8 * P8
    vpsrlq zmm4,  zmm16, 30
    vpsrlq zmm28, zmm20, 30
    vpsrlq zmm29, zmm26, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm23, zmm23, zmm28
    vpaddq zmm27, zmm27, zmm29
    vpsrlq zmm4,  zmm17, 30
    vpsrlq zmm28, zmm23, 30
    vpsrlq zmm29, zmm27, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm23, zmm23, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm24, zmm24, zmm28
    vpaddq zmm2,  zmm2,  zmm29
    vpsrlq zmm4,  zmm18, 30
    vpsrlq zmm28, zmm24, 30
    vpsrlq zmm29, zmm2,  30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm24, zmm24, zmm30
    vpandq zmm2,  zmm2,  zmm30
    vpaddq zmm19, zmm19, zmm4
    vpaddq zmm25, zmm25, zmm28
    vpaddq zmm3,  zmm3,  zmm29
    vpsrlq zmm4,  zmm19, 30
    vpsrlq zmm28, zmm25, 30
    vpsrlq zmm29, zmm3,  30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm25, zmm25, zmm30
    vpandq zmm3,  zmm3,  zmm30
    vpaddq zmm20, zmm20, zmm4
    vpaddq zmm26, zmm26, zmm28
    vpaddq zmm5,  zmm5,  zmm29          // C12
    vpsrlq zmm4,  zmm20, 30
    vpsrlq zmm28, zmm26, 30
    vpsrlq zmm29, zmm5,  30             // C13
    vpandq zmm20, zmm20, zmm30
    vpandq zmm26, zmm26, zmm30
    vpandq zmm5,  zmm5,  zmm30
    vpaddq zmm23, zmm23, zmm4
    vpaddq zmm27, zmm27, zmm28
    vporq    zmm4, zmm23, zmm27
    vpsrlq   zmm4, zmm4,  30
    vptestmq k1,   zmm4,  zmm4
    kortestb k1,   k1
    jnz      .Lcrt32_k9_accum_fixup
.Lcrt32_k9_accum_done:
    vmovdqa64 [rsp + 3840], zmm5
    vmovdqa64 [rsp + 3904], zmm29

    vmovdqa64 zmm1, [rsp + rax + 5184]  // v8
    vpandq zmm0,  zmm1, zmm30           // v8_0
    vpsrlq zmm1,  zmm1, 30              // v8_1
    vpbroadcastq zmm28, [rsp + 5712]
    vpbroadcastq zmm29, [rsp + 5720]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpbroadcastq zmm28, [rsp + 5728]
    vpbroadcastq zmm29, [rsp + 5736]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpbroadcastq zmm28, [rsp + 5744]
    vpbroadcastq zmm29, [rsp + 5752]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpbroadcastq zmm28, [rsp + 5760]
    vpbroadcastq zmm29, [rsp + 5768]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm25, zmm25, zmm4
    vpaddq   zmm26, zmm26, zmm5
    vpbroadcastq zmm28, [rsp + 5776]
    vpbroadcastq zmm29, [rsp + 5784]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm26, zmm26, zmm4
    vpaddq   zmm27, zmm27, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm27, zmm27, zmm4
    vpaddq   zmm2,  zmm2,  zmm5
    vpbroadcastq zmm28, [rsp + 5792]
    vpbroadcastq zmm29, [rsp + 5800]
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm2,  zmm2,  zmm4
    vpaddq   zmm3,  zmm3,  zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm3,  zmm3,  zmm4
    vpaddq   zmm5,  zmm5,  [rsp + 3840] // C12
    vpbroadcastq zmm28, [rsp + 5808]
    vpbroadcastq zmm29, [rsp + 5816]
    vpmuludq zmm4,  zmm0, zmm28
    vpaddq   zmm5,  zmm5,  zmm4         // C12
    vpmuludq zmm4,  zmm0, zmm29
    vpaddq   zmm4,  zmm4,  [rsp + 3904] // C13
    vpmuludq zmm28, zmm1, zmm28
    vpmuludq zmm29, zmm1, zmm29         // C14
    vpaddq   zmm1,  zmm4,  zmm28        // C13 in zmm1
    vmovdqa64 zmm0, zmm5                // C12 in zmm0
    vmovdqa64 zmm4, zmm29               // C14 in zmm4

.Lcrt32_k89_chk_sign:
    // Here C0..C9 = zmm16..20,23..27, C10 = zmm2, C11 = zmm3, C12 = zmm0, C13 = zmm1, C14 = zmm4
    cmp          qword ptr [rsp + 1840], 0
    je           .Lcrt32_k89_prop
    mov          rdx, [rsp + 2096]      // &v_top[sub_off]
    vmovdqa64    zmm5, [rdx]
    vpbroadcastq zmm28, [rsp + 1680]    // top_p >> 1
    vpcmpuq      k1, zmm5, zmm28, 6     // v_top > (top_p >> 1)
    kmovw        ecx, k1
    test         ecx, ecx
    jz           .Lcrt32_k89_prop
    vpbroadcastq zmm28, [rsp + 3456]    // PT_0
    vpbroadcastq zmm29, [rsp + 3464]    // PT_1
    vpsubq       zmm16 {k1}, zmm16, zmm28
    vpsubq       zmm17 {k1}, zmm17, zmm29
    vpbroadcastq zmm28, [rsp + 3472]    // PT_2
    vpbroadcastq zmm29, [rsp + 3480]    // PT_3
    vpsubq       zmm18 {k1}, zmm18, zmm28
    vpsubq       zmm19 {k1}, zmm19, zmm29
    vpbroadcastq zmm28, [rsp + 3488]    // PT_4
    vpbroadcastq zmm29, [rsp + 3496]    // PT_5
    vpsubq       zmm20 {k1}, zmm20, zmm28
    vpsubq       zmm23 {k1}, zmm23, zmm29
    vpbroadcastq zmm28, [rsp + 3504]    // PT_6
    vpbroadcastq zmm29, [rsp + 3512]    // PT_7
    vpsubq       zmm24 {k1}, zmm24, zmm28
    vpsubq       zmm25 {k1}, zmm25, zmm29
    vpbroadcastq zmm28, [rsp + 3808]    // PT_8
    vpbroadcastq zmm29, [rsp + 3816]    // PT_9
    vpsubq       zmm26 {k1}, zmm26, zmm28
    vpsubq       zmm27 {k1}, zmm27, zmm29
    vpbroadcastq zmm28, [rsp + 3824]    // PT_10
    vpbroadcastq zmm29, [rsp + 5824]    // PT_11
    vpsubq       zmm2  {k1}, zmm2,  zmm28
    vpsubq       zmm3  {k1}, zmm3,  zmm29
    vpbroadcastq zmm28, [rsp + 5832]    // PT_12
    vpbroadcastq zmm29, [rsp + 5840]    // PT_13
    vpsubq       zmm0  {k1}, zmm0,  zmm28
    vpsubq       zmm1  {k1}, zmm1,  zmm29
    vpbroadcastq zmm28, [rsp + 5848]    // PT_14
    vpsubq       zmm4  {k1}, zmm4,  zmm28

.Lcrt32_k89_prop:
    // 3-way parallel signed carry propagation across C0..C14
    vpsraq zmm5,  zmm16, 30
    vpsraq zmm28, zmm20, 30
    vpsraq zmm29, zmm27, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm17, zmm17, zmm5
    vpaddq zmm23, zmm23, zmm28
    vpaddq zmm2,  zmm2,  zmm29
    vpsraq zmm5,  zmm17, 30
    vpsraq zmm28, zmm23, 30
    vpsraq zmm29, zmm2,  30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm23, zmm23, zmm30
    vpandq zmm2,  zmm2,  zmm30
    vpaddq zmm18, zmm18, zmm5
    vpaddq zmm24, zmm24, zmm28
    vpaddq zmm3,  zmm3,  zmm29
    vpsraq zmm5,  zmm18, 30
    vpsraq zmm28, zmm24, 30
    vpsraq zmm29, zmm3,  30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm24, zmm24, zmm30
    vpandq zmm3,  zmm3,  zmm30
    vpaddq zmm19, zmm19, zmm5
    vpaddq zmm25, zmm25, zmm28
    vpaddq zmm0,  zmm0,  zmm29
    vpsraq zmm5,  zmm19, 30
    vpsraq zmm28, zmm25, 30
    vpsraq zmm29, zmm0,  30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm25, zmm25, zmm30
    vpandq zmm0,  zmm0,  zmm30
    vpaddq zmm20, zmm20, zmm5
    vpaddq zmm26, zmm26, zmm28
    vpaddq zmm1,  zmm1,  zmm29
    vpsraq zmm28, zmm26, 30
    vpsraq zmm29, zmm1,  30
    vpandq zmm26, zmm26, zmm30
    vpandq zmm1,  zmm1,  zmm30
    vpaddq zmm27, zmm27, zmm28
    vpaddq zmm4,  zmm4,  zmm29          // C14 (signed)
    vpsraq zmm5,  zmm20, 30
    vpsraq zmm28, zmm27, 30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm23, zmm23, zmm5
    vpaddq zmm2,  zmm2,  zmm28
    vporq    zmm5, zmm23, zmm2
    vpandnq  zmm5, zmm30, zmm5
    vptestmq k1,   zmm5,  zmm5
    kortestb k1,   k1
    jnz      .Lcrt32_k89_prop_fixup

.Lcrt32_k89_pack:
    // Pack C0..C14 -> W0..W7 in zmm16..20,23..25 (zero stack stores on block path!)
    vpsllq zmm28, zmm17, 30
    vporq  zmm16, zmm16, zmm28
    vpsllq zmm29, zmm18, 60
    vporq  zmm16, zmm16, zmm29          // W0

    vpsrlq zmm17, zmm18, 4
    vpsllq zmm28, zmm19, 26
    vporq  zmm17, zmm17, zmm28
    vpsllq zmm29, zmm20, 56
    vporq  zmm17, zmm17, zmm29          // W1

    vpsrlq zmm18, zmm20, 8
    vpsllq zmm28, zmm23, 22
    vporq  zmm18, zmm18, zmm28
    vpsllq zmm29, zmm24, 52
    vporq  zmm18, zmm18, zmm29          // W2

    vpsrlq zmm19, zmm24, 12
    vpsllq zmm28, zmm25, 18
    vporq  zmm19, zmm19, zmm28
    vpsllq zmm29, zmm26, 48
    vporq  zmm19, zmm19, zmm29          // W3

    vpsrlq zmm20, zmm26, 16
    vpsllq zmm28, zmm27, 14
    vporq  zmm20, zmm20, zmm28
    vpsllq zmm29, zmm2,  44
    vporq  zmm20, zmm20, zmm29          // W4

    vpsrlq zmm23, zmm2,  20
    vpsllq zmm28, zmm3,  10
    vporq  zmm23, zmm23, zmm28
    vpsllq zmm29, zmm0,  40
    vporq  zmm23, zmm23, zmm29          // W5

    vpsrlq zmm24, zmm0,  24
    vpsllq zmm28, zmm1,  6
    vporq  zmm24, zmm24, zmm28
    vpsllq zmm29, zmm4,  36
    vporq  zmm24, zmm24, zmm29          // W6

    vpsraq zmm25, zmm4,  28             // W7 (sign-extended)

    cmp  qword ptr [rsp + 1944], 0
    jne  .Lcrtv_take8
    vmovdqa64 [rsp + 1344], zmm16
    vmovdqa64 [rsp + 1408], zmm17
    vmovdqa64 [rsp + 1472], zmm18
    vmovdqa64 [rsp + 1536], zmm19
    vmovdqa64 [rsp + 3328], zmm20
    vmovdqa64 [rsp + 3392], zmm23
    vmovdqa64 [rsp + 4032], zmm24
    vmovdqa64 [rsp + 4096], zmm25

.Lcrt32_k89_lanes:
    kmovq rdx, k3                       // out_cur
    kmovq r11, k4                       // out_end
    xor   edi, edi
    // Fast unbranched 8-lane GPR path when 129 <= b <= 191 (ws == 2) and out_cur + 256 <= out_end
    // (zero [rsp + 5856] stores and zero ZMM-over-GPR STLF stalls):
    cmp   qword ptr [rsp + 2512], 8
    jne   .Lcrt32_k89_gen_init
    lea   rcx, [rdx + 256]
    cmp   rcx, r11
    ja    .Lcrt32_k89_gen_init
    mov   eax, dword ptr [rsp + 1824]
    sub   eax, 129
    cmp   eax, 63
    jb    .Lcrt32_k89_fast_ws2
    mov   eax, dword ptr [rsp + 1824]
    sub   eax, 193
    cmp   eax, 63
    jae   .Lcrt32_k89_gen_init

.p2align 4
.Lcrt32_k89_fast_ws3:
    mov   r8,  [rsp + 1344 + 8*rdi]
    add   r8,  [rsp + 1152 + 0]
    mov   r9,  [rsp + 1408 + 8*rdi]
    adc   r9,  [rsp + 1152 + 8]
    mov   r10, [rsp + 1472 + 8*rdi]
    adc   r10, [rsp + 1152 + 16]
    mov   r12, [rsp + 1536 + 8*rdi]
    adc   r12, [rsp + 1152 + 24]
    mov   r13, [rsp + 3328 + 8*rdi]
    adc   r13, [rsp + 1152 + 32]
    mov   r14, [rsp + 3392 + 8*rdi]
    adc   r14, [rsp + 1152 + 40]
    mov   r15, [rsp + 4032 + 8*rdi]
    adc   r15, [rsp + 1152 + 48]
    mov   rax, [rsp + 4096 + 8*rdi]
    adc   rax, [rsp + 1152 + 56]
    kmovq k5,  rax

    // Emit full words S0 (r8), S1 (r9), and S2 (r10)
    shlx  rax, r8, rsi
    or    rbx, rax
    mov   [rdx], rbx
    mov   ecx, 63
    sub   ecx, esi
    shr   r8,  1
    shrx  rbx, r8, rcx
    shlx  rax, r9, rsi
    or    rbx, rax
    mov   [rdx + 8], rbx
    shr   r9,  1
    shrx  rbx, r9, rcx
    shlx  rax, r10, rsi
    or    rbx, rax
    mov   [rdx + 16], rbx
    add   rdx, 24
    shr   r10, 1
    shrx  rbx, r10, rcx

    // Emit low s = b - 192 (1..63) bits of S3 (r12)
    mov   eax, dword ptr [rsp + 1824]
    sub   eax, 192
    bzhi  r8,  r12, rax
    shlx  r9,  r8,  rsi
    or    rbx, r9
    mov   r9d, esi
    add   esi, eax
    cmp   esi, 64
    jb    .Lcrt32_k89_f3_nocarry
    mov   [rdx], rbx
    add   rdx, 8
    sub   esi, 64
    mov   ecx, 63
    sub   ecx, r9d
    shr   r8,  1
    shrx  rbx, r8, rcx
.Lcrt32_k89_f3_nocarry:

    // 8-word arithmetic carry shift S >>_arith (192 + s) purely in GPRs
    mov   ecx, dword ptr [rsp + 1824]
    sub   ecx, 192                      // s in 1..63
    kmovq rax, k5                       // S7 (signed)
    shrx  r12, r12, rcx                 // S3 >> s
    shrx  r8,  r13, rcx                 // S4 >> s
    shrx  r9,  r14, rcx                 // S5 >> s
    shrx  r10, r15, rcx                 // S6 >> s
    neg   ecx
    add   ecx, 64                       // 64 - s in 1..63
    shlx  r13, r13, rcx
    or    r12, r13
    mov   [rsp + 1152 + 0], r12
    shlx  r14, r14, rcx
    or    r8,  r14
    mov   [rsp + 1152 + 8], r8
    shlx  r15, r15, rcx
    or    r9,  r15
    mov   [rsp + 1152 + 16], r9
    shlx  r12, rax, rcx
    or    r10, r12
    mov   [rsp + 1152 + 24], r10

    mov   r8d, 64
    sub   r8d, ecx                      // s in 1..63
    sarx  r9,  rax, r8                  // c4 = S7 >>_arith s
    mov   [rsp + 1152 + 32], r9
    sar   rax, 63
    mov   [rsp + 1152 + 40], rax
    mov   [rsp + 1152 + 48], rax
    mov   [rsp + 1152 + 56], rax

    inc   rdi
    cmp   rdi, 8
    jb    .Lcrt32_k89_fast_ws3
    jmp   .Lcrt32_k89_subvec_done

.p2align 4
.Lcrt32_k89_fast_ws2:
    mov   r8,  [rsp + 1344 + 8*rdi]
    add   r8,  [rsp + 1152 + 0]
    mov   r9,  [rsp + 1408 + 8*rdi]
    adc   r9,  [rsp + 1152 + 8]
    mov   r10, [rsp + 1472 + 8*rdi]
    adc   r10, [rsp + 1152 + 16]
    mov   r12, [rsp + 1536 + 8*rdi]
    adc   r12, [rsp + 1152 + 24]
    mov   r13, [rsp + 3328 + 8*rdi]
    adc   r13, [rsp + 1152 + 32]
    mov   r14, [rsp + 3392 + 8*rdi]
    adc   r14, [rsp + 1152 + 40]
    mov   r15, [rsp + 4032 + 8*rdi]
    adc   r15, [rsp + 1152 + 48]
    mov   rax, [rsp + 4096 + 8*rdi]
    adc   rax, [rsp + 1152 + 56]
    kmovq k5,  rax

    // Emit full words S0 (r8) and S1 (r9)
    shlx  rax, r8, rsi
    or    rbx, rax
    mov   [rdx], rbx
    mov   ecx, 63
    sub   ecx, esi
    shr   r8,  1
    shrx  rbx, r8, rcx
    shlx  rax, r9, rsi
    or    rbx, rax
    mov   [rdx + 8], rbx
    add   rdx, 16
    shr   r9,  1
    shrx  rbx, r9, rcx

    // Emit low s = b - 128 (1..63) bits of S2 (r10)
    mov   eax, dword ptr [rsp + 1824]
    sub   eax, 128
    bzhi  r8,  r10, rax
    shlx  r9,  r8,  rsi
    or    rbx, r9
    mov   r9d, esi
    add   esi, eax
    cmp   esi, 64
    jb    .Lcrt32_k89_f_nocarry
    mov   [rdx], rbx
    add   rdx, 8
    sub   esi, 64
    mov   ecx, 63
    sub   ecx, r9d
    shr   r8,  1
    shrx  rbx, r8, rcx
.Lcrt32_k89_f_nocarry:

    // 8-word arithmetic carry shift S >>_arith (128 + s) purely in GPRs
    mov   ecx, dword ptr [rsp + 1824]
    sub   ecx, 128                      // s in 1..63
    kmovq rax, k5                       // S7 (signed)
    shrx  r10, r10, rcx                 // S2 >> s
    shrx  r8,  r12, rcx                 // S3 >> s
    shrx  r9,  r13, rcx                 // S4 >> s
    neg   ecx
    add   ecx, 64                       // 64 - s in 1..63
    shlx  r12, r12, rcx
    or    r10, r12
    mov   [rsp + 1152 + 0], r10
    shlx  r13, r13, rcx
    or    r8,  r13
    mov   [rsp + 1152 + 8], r8
    shlx  r10, r14, rcx
    or    r9,  r10
    mov   [rsp + 1152 + 16], r9

    mov   r8d, 64
    sub   r8d, ecx                      // s in 1..63
    shrx  r14, r14, r8                  // S5 >> s
    shrx  r9,  r15, r8                  // S6 >> s
    sarx  r10, rax, r8                  // c5 = S7 >>_arith s
    shlx  r15, r15, rcx
    or    r14, r15
    mov   [rsp + 1152 + 24], r14
    shlx  r12, rax, rcx
    or    r9,  r12
    mov   [rsp + 1152 + 32], r9
    mov   [rsp + 1152 + 40], r10
    sar   rax, 63
    mov   [rsp + 1152 + 48], rax
    mov   [rsp + 1152 + 56], rax

    inc   rdi
    cmp   rdi, 8
    jb    .Lcrt32_k89_fast_ws2
    jmp   .Lcrt32_k89_subvec_done

.Lcrt32_k89_gen_init:
    mov  rax, [rsp + 1824]              // b in 1..208
    mov  r12, rax
    shr  r12, 6                         // ws = b >> 6 in 0..3
    mov  r13, rax
    and  r13d, 63                       // bs = b & 63 in 0..63

.p2align 4
.Lcrt32_k89_lane_loop:
    mov  rax, [rsp + 1344 + 8*rdi]
    add  rax, [rsp + 1152 + 0]
    mov  [rsp + 5856 + 0], rax
    mov  rax, [rsp + 1408 + 8*rdi]
    adc  rax, [rsp + 1152 + 8]
    mov  [rsp + 5856 + 8], rax
    mov  rax, [rsp + 1472 + 8*rdi]
    adc  rax, [rsp + 1152 + 16]
    mov  [rsp + 5856 + 16], rax
    mov  rax, [rsp + 1536 + 8*rdi]
    adc  rax, [rsp + 1152 + 24]
    mov  [rsp + 5856 + 24], rax
    mov  rax, [rsp + 3328 + 8*rdi]
    adc  rax, [rsp + 1152 + 32]
    mov  [rsp + 5856 + 32], rax
    mov  rax, [rsp + 3392 + 8*rdi]
    adc  rax, [rsp + 1152 + 40]
    mov  [rsp + 5856 + 40], rax
    mov  rax, [rsp + 4032 + 8*rdi]
    adc  rax, [rsp + 1152 + 48]
    mov  [rsp + 5856 + 48], rax
    mov  rax, [rsp + 4096 + 8*rdi]
    adc  rax, [rsp + 1152 + 56]
    mov  [rsp + 5856 + 56], rax
    sar  rax, 63
    mov  [rsp + 5856 + 64], rax
    mov  [rsp + 5856 + 72], rax
    mov  [rsp + 5856 + 80], rax
    mov  [rsp + 5856 + 88], rax

    // 8-word arithmetic shift carry[0..7] = S >>_arith b purely in GPRs (no ZMM STLF stall)
    lea  r9, [rsp + 5856 + 8*r12]
    test r13d, r13d
    jnz  .Lcrt32_k89_gen_sh
    xor  r14d, r14d
.Lcrt32_k89_gen_cp:
    mov  rax, [r9 + 8*r14]
    mov  [rsp + 1152 + 8*r14], rax
    inc  r14
    cmp  r14, 8
    jb   .Lcrt32_k89_gen_cp
    jmp  .Lcrt32_k89_gen_emit
.Lcrt32_k89_gen_sh:
    mov  ecx, 64
    sub  ecx, r13d
    xor  r14d, r14d
.Lcrt32_k89_gen_sh_lp:
    mov  rax, [r9 + 8*r14]
    mov  r8,  [r9 + 8*r14 + 8]
    shrx rax, rax, r13
    shlx r8,  r8,  rcx
    or   rax, r8
    mov  [rsp + 1152 + 8*r14], rax
    inc  r14
    cmp  r14, 8
    jb   .Lcrt32_k89_gen_sh_lp

.Lcrt32_k89_gen_emit:
    // Emit ws full 64-bit words S[0 .. ws - 1]
    test r12, r12
    jz   .Lcrt32_k89_emit_bs
    xor  r14d, r14d
.Lcrt32_k89_emit_w:
    mov  r8,  [rsp + 5856 + 8*r14]
    shlx rax, r8, rsi
    or   rbx, rax
    cmp  rdx, r11
    jae  .Lcrt32_k89_skip_w
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k89_skip_w:
    mov  ecx, 63
    sub  ecx, esi
    shr  r8,  1
    shrx rbx, r8, rcx
    inc  r14
    cmp  r14, r12
    jb   .Lcrt32_k89_emit_w

.Lcrt32_k89_emit_bs:
    test r13d, r13d
    jz   .Lcrt32_k89_lane_next
    mov  rcx, [rsp + 5856 + 8*r12]
    bzhi rcx, rcx, r13
    shlx rax, rcx, rsi
    or   rbx, rax
    mov  r10d, esi
    add  esi, r13d
    cmp  esi, 64
    jb   .Lcrt32_k89_lane_next
    cmp  rdx, r11
    jae  .Lcrt32_k89_skip_rem
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt32_k89_skip_rem:
    sub  esi, 64
    mov  eax, 63
    sub  eax, r10d
    shr  rcx, 1
    shrx rbx, rcx, rax

.Lcrt32_k89_lane_next:
    inc  rdi
    cmp  rdi, [rsp + 2512]
    jb   .Lcrt32_k89_lane_loop

.Lcrt32_k89_subvec_done:
    kmovq k3, rdx
    mov  rax, [rsp + 2080]
    add  rax, 64
    mov  [rsp + 2080], rax
    cmp  rax, [rsp + 2504]
    jb   .Lcrt32_k67_subvec

    mov  [rsp + 1896], rdx
    mov  [rsp + 1904], rbx
    mov  [rsp + 1912], rsi
    jmp  .Lcrt_next_batch

    // ========================================================================
    // General 6..18-prime 32-lane Garner + radix-2^30 vpmuludq + 16-word CRT
    // ========================================================================
.p2align 4
.Lcrt_batch32_wide:
    mov  rsi, [rsp + 1640]              // residues **
    mov  rdx, [rsp + 1648]              // cfg *
    mov  r9,  [rdx + 48]                // primes *
    mov  r10, [rdx + 56]                // inv_primes *
    mov  r11, [rdx + 64]                // garner_inv *
    mov  r8,  [rsi + 0]
    lea  r8,  [r8 + 8*rax]
    vmovupd zmm0, [r8 + 0]
    vmovupd zmm1, [r8 + 64]
    vmovupd zmm2, [r8 + 128]
    vmovupd zmm3, [r8 + 192]
    vmovapd [rsp + 6016 + 0],   zmm0
    vmovapd [rsp + 6016 + 64],  zmm1
    vmovapd [rsp + 6016 + 128], zmm2
    vmovapd [rsp + 6016 + 192], zmm3

    lea  rdi, [rsp + 6016 + 256]        // &v_buf32[1][0]
    lea  r12, [rsp + 10624 + 144]       // &pj_mod_pi[1][0]
    mov  ecx, 1                         // i = 1
.p2align 4
.Lcrt_wide32_i_loop:
    vbroadcastsd zmm29, [r9 + 8*rcx]
    vbroadcastsd zmm30, [r10 + 8*rcx]
    vmovapd zmm0, [rdi - 256]
    vmovapd zmm1, [rdi - 192]
    vmovapd zmm2, [rdi - 128]
    vmovapd zmm3, [rdi - 64]
    cmp  rcx, 2
    jb   .Lcrt_wide32_sub_ri
    lea  r15, [rcx - 2]                 // j = i - 2
    lea  rbx, [rdi - 512]               // &v_buf32[i - 2][0]
.Lcrt_wide32_j_loop:
    vbroadcastsd zmm20, [r12 + 8*r15]
    ZMM_HORNER_LAZY4 zmm0, zmm1, zmm2, zmm3, zmm20, rbx, 0
    sub  rbx, 256
    sub  r15, 1
    jnc  .Lcrt_wide32_j_loop
.Lcrt_wide32_sub_ri:
    mov  r8,  [rsi + 8*rcx]
    lea  r8,  [r8 + 8*rax]
    ZMM_SUB_RED4 zmm0, zmm1, zmm2, zmm3, r8
    vbroadcastsd zmm20, [r11 + 8*rcx]
    ZMM_MUL_MOD4 zmm0, zmm1, zmm2, zmm3, zmm20
    vmovapd [rdi + 0],   zmm0
    vmovapd [rdi + 64],  zmm1
    vmovapd [rdi + 128], zmm2
    vmovapd [rdi + 192], zmm3
    add  rdi, 256
    add  r12, 144
    inc  rcx
    cmp  rcx, r14
    jb   .Lcrt_wide32_i_loop

    lea  rdi, [rsp + 6016]
    mov  rcx, r14
.Lcrt_wide32_cvt:
    vcvttpd2uqq zmm0, [rdi + 0]
    vcvttpd2uqq zmm1, [rdi + 64]
    vcvttpd2uqq zmm2, [rdi + 128]
    vcvttpd2uqq zmm3, [rdi + 192]
    vmovdqa64 [rdi + 0],   zmm0
    vmovdqa64 [rdi + 64],  zmm1
    vmovdqa64 [rdi + 128], zmm2
    vmovdqa64 [rdi + 192], zmm3
    add  rdi, 256
    dec  rcx
    jnz  .Lcrt_wide32_cvt
    mov  qword ptr [rsp + 2504], 256
    mov  qword ptr [rsp + 2512], 8
    jmp  .Lcrt_wide_go

.p2align 4
.Lcrt_wide_entry8:
    mov  rcx, [rsp + 1808]
    lea  rsi, [rsp + 0]
    lea  rdi, [rsp + 6016]
.Lcrt_wide_copy8:
    vmovdqa64 zmm0, [rsi]
    vmovdqa64 [rdi], zmm0
    add  rsi, 64
    add  rdi, 256
    dec  rcx
    jnz  .Lcrt_wide_copy8
    mov  qword ptr [rsp + 2504], 64
    mov  rax, [rsp + 1664]
    mov  [rsp + 2512], rax

.Lcrt_wide_go:
    mov  rcx, [rsp + 1848]              // k_words in 5..16
    cmp  rcx, 16
    jae  .Lcrt_wide_c_ok
    mov  rax, [rsp + 1152 + 8*rcx - 8]
    sar  rax, 63
.Lcrt_wide_c_sext:
    mov  [rsp + 1152 + 8*rcx], rax
    inc  rcx
    cmp  rcx, 16
    jb   .Lcrt_wide_c_sext
.Lcrt_wide_c_ok:
    kmovq k3, qword ptr [rsp + 1896]    // out_cur
    kmovq k4, qword ptr [rsp + 1920]    // out_end
    mov  rbx, [rsp + 1904]              // acc_word
    mov  rsi, [rsp + 1912]              // acc_bits
    vpbroadcastq zmm30, [rsp + 2072]    // MASK30
    xor  eax, eax
    mov  [rsp + 2080], rax              // sub_off = 0

.p2align 4
.Lcrt_wide_subvec:
    mov  rax, [rsp + 2080]
    vmovdqa64 zmm0, [rsp + rax + 6016]
    vpandq    zmm1, zmm0, zmm30
    vpsrlq    zmm2, zmm0, 30
    vmovdqa64 [rsp + 19328 + 0],  zmm1
    vmovdqa64 [rsp + 19328 + 64], zmm2
    lea  rdi, [rsp + 19328 + 128]
    mov  rcx, [rsp + 2544]              // n_r30 in 11..35
.Lcrt_wide_zero_c:
    vmovdqa64 [rdi], zmm31
    add  rdi, 64
    dec  rcx
    jnz  .Lcrt_wide_zero_c

    mov  r14, [rsp + 1808]              // k_primes
    lea  r9,  [rsp + rax + 6016 + 256]  // &v_u64[1][sub_off]
    lea  r10, [rsp + 13248 + 320]       // &r30_prods[1][0]
    mov  r8d, 1                         // i = 1
.p2align 4
.Lcrt_wide_mul_i:
    vmovdqa64 zmm0, [r9]
    vpandq    zmm1, zmm0, zmm30         // v_lo
    vpsrlq    zmm2, zmm0, 30            // v_hi
    mov  r11, [rsp + 23360 + 8*r8]      // len_r30[i]
    lea  rdi, [rsp + 19328]
    vmovdqa64 zmm6, [rdi]
    xor  ecx, ecx
.Lcrt_wide_mul_m:
    vpbroadcastq zmm3, [r10 + 8*rcx]
    vpmuludq     zmm4, zmm1, zmm3
    vpmuludq     zmm5, zmm2, zmm3
    vpaddq       zmm6, zmm6, zmm4
    vmovdqa64    [rdi], zmm6
    vpaddq       zmm6, zmm5, [rdi + 64]
    add  rdi, 64
    inc  rcx
    cmp  rcx, r11
    jb   .Lcrt_wide_mul_m
    vmovdqa64 [rdi], zmm6

    cmp  r8, 9
    jne  .Lcrt_wide_mul_next_i
    cmp  r14, 10
    jbe  .Lcrt_wide_mul_next_i
    lea  rdi, [rsp + 19328]
    vpxorq zmm5, zmm5, zmm5
    mov  ecx, 19
.Lcrt_wide_mid_carry:
    vpaddq    zmm0, zmm5, [rdi]
    vpsrlq    zmm5, zmm0, 30
    vpandq    zmm0, zmm0, zmm30
    vmovdqa64 [rdi], zmm0
    add  rdi, 64
    dec  ecx
    jnz  .Lcrt_wide_mid_carry

.Lcrt_wide_mul_next_i:
    add  r9,  256
    add  r10, 320
    inc  r8
    cmp  r8, r14
    jb   .Lcrt_wide_mul_i

    lea  rdi, [rsp + 19328]
    vpxorq zmm5, zmm5, zmm5
    mov  rcx, [rsp + 2544]
    inc  rcx
.Lcrt_wide_ucarry:
    vpaddq    zmm0, zmm5, [rdi]
    vpsrlq    zmm5, zmm0, 30
    vpandq    zmm0, zmm0, zmm30
    vmovdqa64 [rdi], zmm0
    add  rdi, 64
    dec  rcx
    jnz  .Lcrt_wide_ucarry

    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt_wide_pack_words
    vmovdqa64    zmm0, [r9 - 256]
    vpbroadcastq zmm1, [rsp + 1680]     // top_p >> 1
    vpcmpgtq     k1, zmm0, zmm1
    mov  r11, [rsp + 23360 + 8*r14]     // len_r30[k_primes]
    lea  rdi, [rsp + 19328]
    xor  ecx, ecx
.Lcrt_wide_sub_pt:
    vmovdqa64    zmm0, [rdi]
    vpbroadcastq zmm2, [r10 + 8*rcx]
    vpsubq       zmm0 {k1}, zmm0, zmm2
    vmovdqa64    [rdi], zmm0
    add  rdi, 64
    inc  rcx
    cmp  rcx, r11
    jb   .Lcrt_wide_sub_pt

    lea  rdi, [rsp + 19328]
    vpxorq zmm5, zmm5, zmm5
    mov  rcx, [rsp + 2544]
    inc  rcx
.Lcrt_wide_scarry:
    vpaddq    zmm0, zmm5, [rdi]
    vpsraq    zmm5, zmm0, 30
    vpandq    zmm0, zmm0, zmm30
    vmovdqa64 [rdi], zmm0
    add  rdi, 64
    dec  rcx
    jnz  .Lcrt_wide_scarry

.Lcrt_wide_pack_words:
    mov  r13, [rsp + 1848]              // k_words
    lea  rdi, [rsp + 21888]             // &W_wide[0]
    lea  r8,  [rsp + 19328]             // &C_acc[0]
    xor  eax, eax                       // sh = 0
    xor  r9d, r9d                       // w = 0
.Lcrt_wide_pack_w:
    vmovq      xmm6, rax
    mov        ecx, 30
    sub        ecx, eax
    vmovq      xmm7, rcx
    add        ecx, 30
    vmovq      xmm8, rcx
    vmovdqa64  zmm0, [r8 + 0]
    vmovdqa64  zmm1, [r8 + 64]
    vmovdqa64  zmm2, [r8 + 128]
    vpsrlq     zmm0, zmm0, xmm6
    vpsllq     zmm1, zmm1, xmm7
    vpsllq     zmm2, zmm2, xmm8
    vpternlogq zmm0, zmm1, zmm2, 0xFE
    cmp        eax, 26
    jbe        .Lcrt_wide_pack_st
    mov        ecx, 90
    sub        ecx, eax
    vmovq      xmm9, rcx
    vmovdqa64  zmm3, [r8 + 192]
    vpsllq     zmm3, zmm3, xmm9
    vporq      zmm0, zmm0, zmm3
.Lcrt_wide_pack_st:
    vmovdqa64  [rdi], zmm0
    add  rdi, 64
    add  r8,  128
    add  eax, 4
    cmp  eax, 30
    jb   .Lcrt_wide_pack_w_next
    sub  eax, 30
    add  r8,  64
.Lcrt_wide_pack_w_next:
    inc  r9
    cmp  r9, r13
    jb   .Lcrt_wide_pack_w

    // Per-lane carry add + GPR carry shift + streaming bit-pack (zero ZMM-over-GPR STLF stalls)
    mov  rax, [rsp + 1824]              // b in 1..384
    mov  r12, rax
    shr  r12, 6                         // ws = b >> 6 in 0..6
    mov  r13, rax
    and  r13d, 63                       // bs = b & 63 in 0..63
    kmovq rdx, k3                       // out_cur
    kmovq r11, k4                       // out_end
    xor  edi, edi

.p2align 4
.Lcrt_wide_lane_loop:
    lea  r8,  [rsp + 21888 + 8*rdi]
    lea  r9,  [rsp + 1152]
    lea  r10, [rsp + 23040]
    mov  rcx, [rsp + 1848]
    clc
.Lcrt_wide_adc_loop:
    mov  rax, [r8]
    adc  rax, [r9]
    mov  [r10], rax
    lea  r8,  [r8 + 64]
    lea  r9,  [r9 + 8]
    lea  r10, [r10 + 8]
    dec  rcx
    jnz  .Lcrt_wide_adc_loop
    sar  rax, 63
    mov  [r10 + 0],  rax
    mov  [r10 + 8],  rax
    mov  [r10 + 16], rax
    mov  [r10 + 24], rax
    mov  [r10 + 32], rax
    mov  [r10 + 40], rax
    mov  [r10 + 48], rax

    lea  r9,  [rsp + 23040 + 8*r12]
    mov  r15, [rsp + 1848]
    test r13d, r13d
    jnz  .Lcrt_wide_sh
    xor  r14d, r14d
.Lcrt_wide_cp_lp:
    mov  rax, [r9 + 8*r14]
    mov  [rsp + 1152 + 8*r14], rax
    inc  r14
    cmp  r14, r15
    jb   .Lcrt_wide_cp_lp
    jmp  .Lcrt_wide_emit_start
.Lcrt_wide_sh:
    mov  ecx, 64
    sub  ecx, r13d
    xor  r14d, r14d
.Lcrt_wide_sh_lp:
    mov  rax, [r9 + 8*r14]
    mov  r8,  [r9 + 8*r14 + 8]
    shrx rax, rax, r13
    shlx r8,  r8,  rcx
    or   rax, r8
    mov  [rsp + 1152 + 8*r14], rax
    inc  r14
    cmp  r14, r15
    jb   .Lcrt_wide_sh_lp

.Lcrt_wide_emit_start:
    test r12, r12
    jz   .Lcrt_wide_emit_bs
    xor  r14d, r14d
.Lcrt_wide_emit_w:
    mov  r8,  [rsp + 23040 + 8*r14]
    shlx rax, r8, rsi
    or   rbx, rax
    cmp  rdx, r11
    jae  .Lcrt_wide_skip_w
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt_wide_skip_w:
    mov  ecx, 63
    sub  ecx, esi
    shr  r8,  1
    shrx rbx, r8, rcx
    inc  r14
    cmp  r14, r12
    jb   .Lcrt_wide_emit_w

.Lcrt_wide_emit_bs:
    test r13d, r13d
    jz   .Lcrt_wide_lane_next
    mov  rcx, [rsp + 23040 + 8*r12]
    bzhi rcx, rcx, r13
    shlx rax, rcx, rsi
    or   rbx, rax
    mov  r10d, esi
    add  esi, r13d
    cmp  esi, 64
    jb   .Lcrt_wide_lane_next
    cmp  rdx, r11
    jae  .Lcrt_wide_skip_rem
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt_wide_skip_rem:
    sub  esi, 64
    mov  eax, 63
    sub  eax, r10d
    shr  rcx, 1
    shrx rbx, rcx, rax

.Lcrt_wide_lane_next:
    inc  rdi
    cmp  rdi, [rsp + 2512]
    jb   .Lcrt_wide_lane_loop

    kmovq k3, rdx
    mov  rax, [rsp + 2080]
    add  rax, 64
    mov  [rsp + 2080], rax
    cmp  rax, [rsp + 2504]
    jb   .Lcrt_wide_subvec

    mov  [rsp + 1896], rdx
    mov  [rsp + 1904], rbx
    mov  [rsp + 1912], rsi
    jmp  .Lcrt_next_batch

.Lcrt_f4_general_body:
    // Load 256-bit sign-extended carry into r15:r14:r13:r12
    mov  rax, [rsp + 1152 + 8*r13 - 8]
    sar  rax, 63
    mov  rcx, r13                       // k_words
    mov  r12, [rsp + 1152 + 0]
    mov  r13, [rsp + 1152 + 8]
    mov  r14, rax
    mov  r15, rax
    cmp  rcx, 3
    jb   .Lcrt_f4_c_ready
    mov  r14, [rsp + 1152 + 16]
    cmp  rcx, 4
    jb   .Lcrt_f4_c_ready
    mov  r15, [rsp + 1152 + 24]
.Lcrt_f4_c_ready:
    mov  rbx, [rsp + 1904]              // acc_word (kept in rbx across all lanes)
    mov  rsi, [rsp + 1912]              // acc_bits in 0..63 (kept in rsi across all lanes)
    xor  edi, edi                       // lane = 0

.p2align 4
.Lcrt_f4_lane_loop:
    mov  r8,  [rsp + 8*rdi]             // v_u64[0][lane]
    xor  r9d, r9d
    xor  r10d, r10d
    xor  r11d, r11d

    mov  rax, [rsp + 1808]              // k_primes
    cmp  rax, 4
    je   .Lcrt_f4_k4_mul
    cmp  rax, 5
    je   .Lcrt_f4_k5_mul
    cmp  rax, 2
    jb   .Lcrt_f4_signed

    // i = 1 (1 word: p_0 < 2^50)
    mov  rdx, [rsp + 64 + 8*rdi]
    mulx rcx, rax, [rsp + 1728]
    add  r8,  rax
    adc  r9,  rcx

    cmp  qword ptr [rsp + 1808], 3
    jb   .Lcrt_f4_signed
    // i = 2 (2 words: p_0 * p_1 < 2^100)
    mov  rdx, [rsp + 128 + 8*rdi]
    mulx rcx, rax, [rsp + 1736]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    mulx rcx, rax, [rsp + 1744]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0

    cmp  qword ptr [rsp + 1808], 4
    jb   .Lcrt_f4_signed
    // i = 3 (3 words: p_0 * p_1 * p_2 < 2^150)
    mov  rdx, [rsp + 192 + 8*rdi]
    mulx rcx, rax, [rsp + 1752]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    adc  r11, 0
    mulx rcx, rax, [rsp + 1760]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mulx rcx, rax, [rsp + 1768]
    add  r10, rax
    adc  r11, rcx

    cmp  qword ptr [rsp + 1808], 5
    jb   .Lcrt_f4_signed
    // i = 4 (4 words: p_0 * p_1 * p_2 * p_3 < 2^200)
    mov  rdx, [rsp + 256 + 8*rdi]
    mulx rcx, rax, [rsp + 1776]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    adc  r11, 0
    mulx rcx, rax, [rsp + 1784]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mulx rcx, rax, [rsp + 1792]
    add  r10, rax
    adc  r11, rcx
    mulx rcx, rax, [rsp + 1800]
    add  r11, rax
    jmp  .Lcrt_f4_signed

.Lcrt_f4_k5_mul:
    mov  rdx, [rsp + 64 + 8*rdi]
    mulx rcx, rax, [rsp + 1728]
    add  r8,  rax
    adc  r9,  rcx
    mov  rdx, [rsp + 128 + 8*rdi]
    mulx rcx, rax, [rsp + 1736]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    mulx rcx, rax, [rsp + 1744]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mov  rdx, [rsp + 192 + 8*rdi]
    mulx rcx, rax, [rsp + 1752]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    adc  r11, 0
    mulx rcx, rax, [rsp + 1760]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mulx rcx, rax, [rsp + 1768]
    add  r10, rax
    adc  r11, rcx
    mov  rdx, [rsp + 256 + 8*rdi]
    mulx rcx, rax, [rsp + 1776]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    adc  r11, 0
    mulx rcx, rax, [rsp + 1784]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mulx rcx, rax, [rsp + 1792]
    add  r10, rax
    adc  r11, rcx
    mulx rcx, rax, [rsp + 1800]
    add  r11, rax
    jmp  .Lcrt_f4_signed

.Lcrt_f4_k4_mul:
    mov  rdx, [rsp + 64 + 8*rdi]
    mulx rcx, rax, [rsp + 1728]
    add  r8,  rax
    adc  r9,  rcx
    mov  rdx, [rsp + 128 + 8*rdi]
    mulx rcx, rax, [rsp + 1736]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    mulx rcx, rax, [rsp + 1744]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mov  rdx, [rsp + 192 + 8*rdi]
    mulx rcx, rax, [rsp + 1752]
    add  r8,  rax
    adc  r9,  rcx
    adc  r10, 0
    adc  r11, 0
    mulx rcx, rax, [rsp + 1760]
    add  r9,  rax
    adc  r10, rcx
    adc  r11, 0
    mulx rcx, rax, [rsp + 1768]
    add  r10, rax
    adc  r11, rcx

.Lcrt_f4_signed:
    cmp  qword ptr [rsp + 1840], 0
    je   .Lcrt_f4_add_carry
    mov  rax, [rsp + 1808]
    dec  rax
    shl  rax, 6
    lea  rax, [rax + 8*rdi]
    mov  rax, [rsp + rax]
    cmp  rax, [rsp + 1680]
    jbe  .Lcrt_f4_add_carry
    sub  r8,  [rsp + 1696]
    sbb  r9,  [rsp + 1704]
    sbb  r10, [rsp + 1712]
    sbb  r11, [rsp + 1720]

.Lcrt_f4_add_carry:
    add  r8,  r12
    adc  r9,  r13
    adc  r10, r14
    adc  r11, r15

    // Compute next carry (r15:r14:r13:r12) = (r11:r10:r9:r8) >> b FIRST using BMI2 shifts
    // while keeping r8 and r9 intact for bit-packing and freeing r10, r11 as scratch!
    mov  eax, dword ptr [rsp + 1824]    // b (1..128)
    cmp  eax, 64
    jae  .Lcrt_f4_ashr_ge64
    mov  edx, 64
    sub  edx, eax                       // 64 - b (1..63)
    shrx r12, r8,  rax
    shlx rcx, r9,  rdx
    or   r12, rcx
    shrx r13, r9,  rax
    shlx rcx, r10, rdx
    or   r13, rcx
    shrx r14, r10, rax
    shlx rcx, r11, rdx
    or   r14, rcx
    sarx r15, r11, rax
    bzhi rcx, r8,  rax
    jmp  .Lcrt_f4_no_bzhi

.Lcrt_f4_ashr_ge64:
    je   .Lcrt_f4_ashr_eq64
    cmp  eax, 128
    jae  .Lcrt_f4_ashr_128
    lea  edx, [eax - 64]                // b_hi (1..63)
    mov  ecx, 64
    sub  ecx, edx                       // 64 - b_hi (1..63)
    shrx r12, r9,  rdx
    shlx r13, r10, rcx
    or   r12, r13
    shrx r13, r10, rdx
    shlx r14, r11, rcx
    or   r13, r14
    sarx r14, r11, rdx
    mov  r15, r11
    sar  r15, 63
    jmp  .Lcrt_f4_pack_gt64

.Lcrt_f4_ashr_eq64:
    mov  r12, r9
    mov  r13, r10
    mov  r14, r11
    mov  r15, r11
    sar  r15, 63
    mov  rcx, r8
    jmp  .Lcrt_f4_no_bzhi

.Lcrt_f4_ashr_128:
    mov  r12, r10
    mov  r13, r11
    mov  r14, r11
    sar  r14, 63
    mov  r15, r14

.Lcrt_f4_pack_gt64:
    // b in 65..128: append low 64 bits (r8) first, then low (b - 64) bits of r9
    mov  rdx, [rsp + 1896]              // out_cur
    mov  r11, [rsp + 1920]              // out_end
    shlx r10, r8, rsi
    or   rbx, r10
    cmp  rdx, r11
    jae  .Lcrt_f4_skip_st_lo
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt_f4_skip_st_lo:
    mov  ecx, 63
    sub  ecx, esi                       // 63 - acc_bits (0..63)
    mov  rbx, r8
    shr  rbx, 1
    shrx rbx, rbx, rcx                  // (r8 >> 1) >> (63 - acc_bits)
    mov  rcx, r9
    sub  eax, 64                        // b_hi = b - 64 (1..64)
    cmp  eax, 64
    je   .Lcrt_f4_hi_no_bzhi
    bzhi rcx, rcx, rax
.Lcrt_f4_hi_no_bzhi:
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi                      // old_acc_bits
    add  esi, eax                       // new_acc_bits
    cmp  esi, 64
    jb   .Lcrt_f4_save_cur
    cmp  rdx, r11
    jae  .Lcrt_f4_hi_skip_st
    mov  [rdx], rbx
    add  rdx, 8
.Lcrt_f4_hi_skip_st:
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d                     // 63 - old_acc_bits
    shr  rcx, 1
    shrx rbx, rcx, r11
.Lcrt_f4_save_cur:
    mov  [rsp + 1896], rdx
    jmp  .Lcrt_f4_lane_next

.Lcrt_f4_no_bzhi:
    // b in 1..64: rcx holds masked low b bits, eax holds b; never touches out_cur unless emitting!
    shlx r10, rcx, rsi
    or   rbx, r10
    mov  r10d, esi                      // old_acc_bits (0..63)
    add  esi, eax                       // new_acc_bits (1..127)
    cmp  esi, 64
    jb   .Lcrt_f4_lane_next
    mov  rdx, [rsp + 1896]              // out_cur
    cmp  rdx, [rsp + 1920]              // out_end
    jae  .Lcrt_f4_skip_st_hi
    mov  [rdx], rbx
    add  rdx, 8
    mov  [rsp + 1896], rdx
.Lcrt_f4_skip_st_hi:
    sub  esi, 64
    mov  r11d, 63
    sub  r11d, r10d                     // 63 - old_acc_bits (0..63)
    shr  rcx, 1
    shrx rbx, rcx, r11                  // (rcx >> 1) >> (63 - old_acc_bits)

.Lcrt_f4_lane_next:
    inc  rdi
    cmp  rdi, [rsp + 1664]
    jb   .Lcrt_f4_lane_loop

    mov  [rsp + 1904], rbx              // save acc_word
    mov  [rsp + 1912], rsi              // save acc_bits

    // Store low k_words of carry back to [rsp + 1152]
    mov  rcx, [rsp + 1848]
    mov  [rsp + 1152 + 0], r12
    mov  [rsp + 1152 + 8], r13
    cmp  rcx, 3
    jb   .Lcrt_next_batch
    mov  [rsp + 1152 + 16], r14
    cmp  rcx, 4
    jb   .Lcrt_next_batch
    mov  [rsp + 1152 + 24], r15
    jmp  .Lcrt_next_batch

.Lcrt_generic_lanes:
    xor  eax, eax
    mov  [rsp + 1688], rax              // lane = 0

.Lcrt_lane_loop:
    mov  r8,  [rsp + 1688]              // lane
    mov  rdx, [rsp + 1648]              // cfg
    mov  r13, [rdx + 80]                // k_words
    mov  r14, [rdx + 0]                 // k_primes

    // coeff_val[0] = v_u64[0][lane], coeff_val[1..k_words] = 0
    mov  rax, [rsp + 8*r8]
    mov  [rsp + 1312], rax
    mov  ecx, 1
    xor  ebx, ebx
.Lcrt_zcoeff:
    mov  [rsp + 1312 + 8*rcx], rbx
    inc  rcx
    cmp  rcx, r13
    jb   .Lcrt_zcoeff

    // For i = 1 .. k_primes - 1: coeff_val += prefix_prods[i * k_words ..] * v_u64[i][lane]
    cmp  r14, 2
    jb   .Lcrt_check_signed
    mov  r9,  [rdx + 72]                // prefix_prods *
    mov  ecx, 1                         // i = 1
.Lcrt_addmul_i:
    mov  rbx, rcx
    shl  rbx, 6
    lea  rbx, [rbx + 8*r8]
    mov  rdx, [rsp + rbx]               // mul = v_u64[i][lane] (in rdx for MULX)
    test rdx, rdx
    jz   .Lcrt_addmul_next_i

    mov  rax, rcx
    imul rax, r13
    lea  rsi, [r9 + 8*rax]              // &prefix_prods[i * k_words]
    xor  eax, eax                       // carry = 0
    xor  edi, edi                       // w = 0
.Lcrt_addmul_w:
    xor  ebx, ebx
    mulx r11, r10, [rsi + 8*rdi]
    adcx r10, rax
    adox r10, [rsp + 1312 + 8*rdi]
    mov  [rsp + 1312 + 8*rdi], r10
    adcx r11, rbx
    adox r11, rbx
    mov  rax, r11
    inc  rdi
    cmp  rdi, r13
    jb   .Lcrt_addmul_w

.Lcrt_addmul_next_i:
    inc  rcx
    cmp  rcx, r14
    jb   .Lcrt_addmul_i

.Lcrt_check_signed:
    mov  rdx, [rsp + 1648]              // cfg
    mov  rax, [rdx + 32]                // signed
    test rax, rax
    jz   .Lcrt_add_carry
    lea  rbx, [r14 - 1]
    shl  rbx, 6
    lea  rbx, [rbx + 8*r8]
    mov  rax, [rsp + rbx]               // v_u64[k_primes - 1][lane]
    cmp  rax, [rsp + 1680]              // > (top_p >> 1) ?
    jbe  .Lcrt_add_carry

    // coeff_val -= prefix_prods[k_primes * k_words ..]
    mov  r9,  [rdx + 72]
    mov  rax, r14
    imul rax, r13
    lea  rsi, [r9 + 8*rax]
    xor  eax, eax                       // CF = 0
    xor  edi, edi
.Lcrt_sub_ptot:
    bt   eax, 0
    mov  r10, [rsp + 1312 + 8*rdi]
    sbb  r10, [rsi + 8*rdi]
    mov  [rsp + 1312 + 8*rdi], r10
    setc al
    inc  rdi
    cmp  rdi, r13
    jb   .Lcrt_sub_ptot

.Lcrt_add_carry:
    // coeff_val += carry
    xor  eax, eax
    xor  edi, edi
.Lcrt_add_c_loop:
    bt   eax, 0
    mov  r10, [rsp + 1312 + 8*rdi]
    adcx r10, [rsp + 1152 + 8*rdi]
    mov  [rsp + 1312 + 8*rdi], r10
    setc al
    inc  rdi
    cmp  rdi, r13
    jb   .Lcrt_add_c_loop

    // Write low `b` bits of coeff_val into out_limbs at bit_pos
    mov  rdx, [rsp + 1648]
    mov  r15, [rdx + 16]                // b = coeff_bits
    mov  r12, [rdx + 24]                // out_len
    mov  r9,  [rsp + 1632]              // out_limbs
    mov  r10, [rsp + 1672]              // bit_pos
    xor  edi, edi                       // written = 0
.Lcrt_write_bits:
    cmp  rdi, r15
    jae  .Lcrt_write_done
    lea  rax, [r10 + rdi]               // dst_bit = bit_pos + written
    mov  rbx, rax
    shr  rbx, 6                         // dst_limb
    cmp  rbx, r12
    jae  .Lcrt_write_done
    and  eax, 63                        // dst_off
    mov  ecx, 64
    sub  ecx, eax                       // 64 - dst_off
    mov  r11, r15
    sub  r11, rdi                       // b - written
    cmp  r11, rcx
    cmova r11, rcx                      // chunk = min(b - written, 64 - dst_off)

    mov  rcx, rdi
    shr  rcx, 6                         // src_word
    mov  edx, edi
    and  edx, 63                        // src_off
    shrx rsi, [rsp + 1312 + 8*rcx], rdx
    lea  r8,  [rdx + r11]               // src_off + chunk
    cmp  r8,  64
    jbe  .Lcrt_wb_mask
    lea  r8,  [rcx + 1]
    cmp  r8,  r13
    jae  .Lcrt_wb_mask
    neg  edx
    add  edx, 64                        // 64 - src_off
    shlx r8,  [rsp + 1312 + 8*rcx + 8], rdx
    or   rsi, r8
.Lcrt_wb_mask:
    cmp  r11, 64
    jae  .Lcrt_wb_or
    bzhi rsi, rsi, r11
.Lcrt_wb_or:
    shlx rsi, rsi, rax                  // bits << dst_off
    or   [r9 + 8*rbx], rsi
    add  rdi, r11
    jmp  .Lcrt_write_bits

.Lcrt_write_done:
    add  r10, r15
    mov  [rsp + 1672], r10              // bit_pos += b

    // Arithmetic right shift carry = coeff_val >> b (sign-extended across k_words)
    mov  rax, [rsp + 1312 + 8*r13 - 8]
    sar  rax, 63                        // sign_fill (0 or -1)
    mov  r8,  r15
    shr  r8,  6                         // word_shift = b >> 6
    mov  ecx, r15d
    and  ecx, 63                        // bit_shift = b & 63
    xor  edi, edi                       // w = 0
.Lcrt_ashr_loop:
    lea  rbx, [rdi + r8]
    mov  r10, rax                       // default sign_fill
    cmp  rbx, r13
    jae  .Lcrt_ashr_got_lo
    mov  r10, [rsp + 1312 + 8*rbx]
.Lcrt_ashr_got_lo:
    test ecx, ecx
    jz   .Lcrt_ashr_store
    shrx r10, r10, rcx
    inc  rbx
    mov  r11, rax
    cmp  rbx, r13
    jae  .Lcrt_ashr_got_hi
    mov  r11, [rsp + 1312 + 8*rbx]
.Lcrt_ashr_got_hi:
    mov  edx, 64
    sub  edx, ecx
    shlx r11, r11, rdx
    or   r10, r11
.Lcrt_ashr_store:
    mov  [rsp + 1152 + 8*rdi], r10
    inc  rdi
    cmp  rdi, r13
    jb   .Lcrt_ashr_loop

    mov  r8,  [rsp + 1688]
    inc  r8
    cmp  r8,  [rsp + 1664]
    jae  .Lcrt_next_batch
    mov  [rsp + 1688], r8
    jmp  .Lcrt_lane_loop

.Lcrt_next_batch:
    mov  rax, [rsp + 1656]
    add  rax, [rsp + 1664]
    mov  [rsp + 1656], rax
    jmp  .Lcrt_batch_loop


    // ========================================================================
    // Block path. The paths above leave the words of up to 64 coefficients in the block area;
    // their digits are then placed with no carry that runs from one coefficient to the next.
    // A value x splits at b bits into A + B*2^b + C*2^(2b). Output digit m is
    // S = A_m + B_(m-1) + C_(m-2), below 3*2^b, which splits again into D + E*2^b with E <= 2,
    // and D_m + E_(m-1) is the digit unless it reaches 2^b, which a scalar pass resolves (rare).
    // The digits are then transposed, so that a lane holds eight coefficients in a row, merged
    // with shifts that are the same in every lane, and stored as b bytes per lane.
    // The emit uses zmm0-5, zmm16-20, zmm23-30: zmm6-15, zmm21, zmm22, zmm31 hold the constants of
    // the paths' own Garner. The driver (.Lcrtd_enter) replaces that Garner and uses all but zmm31.
    // ========================================================================
.p2align 4
.Lcrtv_take3:
    mov  rax, [rsp + 1936]
    mov  rcx, [rax + 16296]
    lea  rdx, [rcx + 1]
    mov  [rax + 16296], rdx
    shl  rcx, 10
    vmovdqa64 [rax + rcx + 0],   zmm0
    vmovdqa64 [rax + rcx + 64],  zmm1
    vmovdqa64 [rax + rcx + 128], zmm2
    jmp  .Lcrt32_k3_subvec_next

.p2align 4
.Lcrtv_take4:
    mov  rax, [rsp + 1936]
    mov  rcx, [rax + 16296]
    lea  rdx, [rcx + 1]
    mov  [rax + 16296], rdx
    shl  rcx, 10
    vmovdqa64 [rax + rcx + 0],   zmm0
    vmovdqa64 [rax + rcx + 64],  zmm1
    vmovdqa64 [rax + rcx + 128], zmm2
    vmovdqa64 [rax + rcx + 192], zmm3
    jmp  .Lcrt32_k4_subvec_next

.p2align 4
.Lcrtv_take6:
    mov  rax, [rsp + 1936]
    mov  rcx, [rax + 16296]
    lea  rdx, [rcx + 1]
    mov  [rax + 16296], rdx
    shl  rcx, 10
    vmovdqa64 [rax + rcx + 0],   zmm0
    vmovdqa64 [rax + rcx + 64],  zmm1
    vmovdqa64 [rax + rcx + 128], zmm3
    vmovdqa64 [rax + rcx + 192], zmm16
    vmovdqa64 [rax + rcx + 256], zmm17
    vmovdqa64 [rax + rcx + 320], zmm18
    jmp  .Lcrt32_k67_subvec_done

.p2align 4
.Lcrtv_take8:
    mov  rax, [rsp + 1936]
    mov  rcx, [rax + 16296]
    lea  rdx, [rcx + 1]
    mov  [rax + 16296], rdx
    shl  rcx, 10
    vmovdqa64 [rax + rcx + 0],   zmm16
    vmovdqa64 [rax + rcx + 64],  zmm17
    vmovdqa64 [rax + rcx + 128], zmm18
    vmovdqa64 [rax + rcx + 192], zmm19
    vmovdqa64 [rax + rcx + 256], zmm20
    vmovdqa64 [rax + rcx + 320], zmm23
    vmovdqa64 [rax + rcx + 384], zmm24
    vmovdqa64 [rax + rcx + 448], zmm25
    jmp  .Lcrt32_k89_subvec_done

    // Cold exact carry-ripple fixups for parallel radix-2^30 chains (< 1 in 60M subvectors)
.Lcrt32_k5_prop_fixup:
    vpsrlq zmm4,  zmm20, 30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm23, zmm23, zmm4
    vpsrlq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    vpsrlq zmm4,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm2,  zmm2,  zmm4
    jmp    .Lcrt32_k5_pack

.Lcrt32_k4_prop_fixup:
    vpsraq zmm4,  zmm20, 30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm23, zmm23, zmm4
    vpsraq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    jmp    .Lcrt32_k4_pack

.Lcrt32_k67_prop_fixup:
    vpsraq zmm4,  zmm20, 30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm23, zmm23, zmm4
    vpsraq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    vpsraq zmm4,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm25, zmm25, zmm4
    vpsraq zmm4,  zmm25, 30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm26, zmm26, zmm4
    vpsraq zmm4,  zmm26, 30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm27, zmm27, zmm4
    vpsraq zmm4,  zmm27, 30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm2,  zmm2,  zmm4
    jmp    .Lcrt32_k67_pack

.Lcrt32_k9_accum_fixup:
    vpsrlq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    vpsrlq zmm4,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm25, zmm25, zmm4
    vpsrlq zmm4,  zmm25, 30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm26, zmm26, zmm4
    vpsrlq zmm4,  zmm26, 30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm27, zmm27, zmm4
    vpsrlq zmm4,  zmm27, 30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm2,  zmm2,  zmm4
    vpsrlq zmm4,  zmm2,  30
    vpandq zmm2,  zmm2,  zmm30
    vpaddq zmm3,  zmm3,  zmm4
    vpsrlq zmm4,  zmm3,  30
    vpandq zmm3,  zmm3,  zmm30
    vpaddq zmm5,  zmm5,  zmm4
    vpsrlq zmm4,  zmm5,  30
    vpandq zmm5,  zmm5,  zmm30
    vpaddq zmm29, zmm29, zmm4
    jmp    .Lcrt32_k9_accum_done

.Lcrt32_k89_prop_fixup:
    vpsraq zmm5,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm5
    vpsraq zmm5,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm25, zmm25, zmm5
    vpsraq zmm5,  zmm25, 30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm26, zmm26, zmm5
    vpsraq zmm5,  zmm26, 30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm27, zmm27, zmm5
    vpsraq zmm5,  zmm27, 30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm2,  zmm2,  zmm5
    vpsraq zmm5,  zmm2,  30
    vpandq zmm2,  zmm2,  zmm30
    vpaddq zmm3,  zmm3,  zmm5
    vpsraq zmm5,  zmm3,  30
    vpandq zmm3,  zmm3,  zmm30
    vpaddq zmm0,  zmm0,  zmm5
    vpsraq zmm5,  zmm0,  30
    vpandq zmm0,  zmm0,  zmm30
    vpaddq zmm1,  zmm1,  zmm5
    vpsraq zmm5,  zmm1,  30
    vpandq zmm1,  zmm1,  zmm30
    vpaddq zmm4,  zmm4,  zmm5
    jmp    .Lcrt32_k89_pack

    // ---- Driver: a block is 64 coefficients of one segment, or two segments of 32 ----
.p2align 4
.Lcrtd_enter:
    mov  r15, [rsp + 1936]
.Lcrtd_block:
    mov  rdx, [rsp + 1648]
    mov  r8,  [r15 + 16488]
    mov  r9,  [r15 + 16496]           // coefficients of the segment already done
    xor  eax, eax
    xor  ebx, ebx
    cmp  qword ptr [r15 + 16424], 2
    jb   .Lcrtd_one_stream
    mov  rax, [rdx + 104]               // seg_res_stride
    imul rax, r8
    mov  rbx, [rdx + 112]               // seg_out_stride
    imul rbx, r8
.Lcrtd_one_stream:
    add  rax, r9
    shl  rax, 3                         // byte offset of the block in every residue array
    mov  rdi, [r15 + 16504]
    lea  rdi, [rdi + 8*rbx]
    mov  r11, [r15 + 16392]              // bytes of output per lane
    mov  rbx, r9
    imul rbx, r11
    shr  rbx, 3
    add  rdi, rbx                       // first output byte of the block
    xor  ecx, ecx
    mov  qword ptr [r15 + 16528], 0
    cmp  qword ptr [rsp + 1944], 2
    jne  .Lcrtd_tab4
    cmp  qword ptr [rsp + 1816], 64
    ja   .Lcrtd_tab4
    mov  qword ptr [r15 + 16528], 1
    mov  [r15 + 16536], rdi
    mov  [r15 + 16544], rdi
    lea  rdi, [r15 + 11200]
.Lcrtd_tab4:
    mov  [r15 + 15808 + 8*rcx], rax
    mov  [r15 + 15872 + 8*rcx], rdi
    mov  [r15 + 15840 + 8*rcx], rax       // a block of 4 vectors: the Garner repeats them
    add  rax, 64
    add  rdi, r11
    inc  ecx
    cmp  ecx, 4
    jb   .Lcrtd_tab4
    cmp  qword ptr [rsp + 1816], 32
    je   .Lcrtd_pair
    // vectors 4..7 follow in the same segment
.Lcrtd_tab8:
    mov  [r15 + 15808 + 8*rcx], rax
    mov  [r15 + 15872 + 8*rcx], rdi
    add  rax, 64
    add  rdi, r11
    inc  ecx
    cmp  ecx, 8
    jb   .Lcrtd_tab8
    mov  qword ptr [r15 + 16456], 8
    mov  qword ptr [r15 + 16464], 8
    mov  qword ptr [r15 + 16472], 3
    xor  eax, eax
    test r9,  r9
    setz al
    mov  [r15 + 16480], rax         // a segment starts: nothing comes in from before
    jmp  .Lcrtd_garner
.Lcrtd_pair:
    mov  qword ptr [r15 + 16456], 4
    mov  qword ptr [r15 + 16464], 4
    mov  qword ptr [r15 + 16472], 2
    mov  qword ptr [r15 + 16480], 1
    lea  rax, [r8 + 1]
    cmp  rax, [r15 + 16424]
    jae  .Lcrtd_garner                  // the last segment stands alone
    mov  rax, [rdx + 104]
    shl  rax, 3
    add  rax, [r15 + 15808]                 // the next segment's residues
    mov  rdi, [rdx + 112]
    shl  rdi, 3
    cmp  qword ptr [r15 + 16528], 0
    jne  .Lcrtd_pair_l1
    add  rdi, [r15 + 15872]                 // and its output
    jmp  .Lcrtd_tabp
.Lcrtd_pair_l1:
    add  rdi, [r15 + 16536]
    mov  [r15 + 16544], rdi
    lea  rdi, [r15 + 12224]
.Lcrtd_tabp:
    mov  [r15 + 15808 + 8*rcx], rax
    mov  [r15 + 15872 + 8*rcx], rdi
    add  rax, 64
    add  rdi, r11
    inc  ecx
    cmp  ecx, 8
    jb   .Lcrtd_tabp
    mov  qword ptr [r15 + 16456], 8
.Lcrtd_garner:
    // the output lines of the block are fetched while its digits are computed
    mov  r11, [r15 + 16392]
    mov  rcx, [r15 + 16464]
    imul r11, rcx                       // output bytes of a segment in this block
    xor  edx, edx
    cmp  qword ptr [r15 + 16528], 0
    jne  .Lcrtd_pf_l1
.Lcrtd_pf_s:
    mov  rdi, [r15 + 15872 + 8*rdx]
    lea  rax, [rdi + r11 - 1]
.Lcrtd_pf_l:
    prefetcht0 [rdi]
    add  rdi, 64
    cmp  rdi, rax
    jb   .Lcrtd_pf_l
    prefetcht0 [rax]
    add  rdx, rcx
    cmp  rdx, [r15 + 16456]
    jb   .Lcrtd_pf_s
    jmp  .Lcrtd_pf_done
.Lcrtd_pf_l1:
    mov  rdi, [r15 + 16536 + 8*rdx]
    lea  rax, [rdi + r11 - 1]
.Lcrtd_pf_l1_lp:
    prefetcht0 [rdi]
    add  rdi, 64
    cmp  rdi, rax
    jb   .Lcrtd_pf_l1_lp
    prefetcht0 [rax]
    inc  rdx
    mov  rax, rdx
    imul rax, rcx
    cmp  rax, [r15 + 16456]
    jb   .Lcrtd_pf_l1
.Lcrtd_pf_done:
    // ---- Garner for the 8 vectors of the block, each step on all of them at once: the chain of
    // multiplications from one mixed-radix digit to the next is long, and eight vectors side by
    // side keep both multipliers busy while it runs. Same steps as the reference: for prime i,
    // acc = v[i-1]; for j = i-2 .. 0: acc = acc * p_j + v[j]; v[i] = (r_i - acc) * ginv_i.
    mov  rsi, [rsp + 1640]              // residues **
    mov  rdx, [rsp + 1648]
    mov  r9,  [rdx + 48]                // primes
    lea  r13, [r15 + 16576]             // sequential Shoup (w, wp) table
    mov  r14, [rsp + 1808]              // k
    mov  r8,  [rsi]
    mov  rax, [r15 + 15808]
    vmovupd      zmm0, [r8 + rax]
    vmovapd      [r15 + 11200], zmm0
    mov  rax, [r15 + 15816]
    vmovupd      zmm1, [r8 + rax]
    vmovapd      [r15 + 11264], zmm1
    mov  rax, [r15 + 15824]
    vmovupd      zmm2, [r8 + rax]
    vmovapd      [r15 + 11328], zmm2
    mov  rax, [r15 + 15832]
    vmovupd      zmm3, [r8 + rax]
    vmovapd      [r15 + 11392], zmm3
    mov  rax, [r15 + 15840]
    vmovupd      zmm4, [r8 + rax]
    vmovapd      [r15 + 11456], zmm4
    mov  rax, [r15 + 15848]
    vmovupd      zmm5, [r8 + rax]
    vmovapd      [r15 + 11520], zmm5
    mov  rax, [r15 + 15856]
    vmovupd      zmm6, [r8 + rax]
    vmovapd      [r15 + 11584], zmm6
    mov  rax, [r15 + 15864]
    vmovupd      zmm7, [r8 + rax]
    vmovapd      [r15 + 11648], zmm7
    mov  ecx, 1
.Lcrtd_g_i:
    vbroadcastsd zmm29, [r9 + 8*rcx]
    lea  r12, [rcx - 2]                 // j
    test r12, r12
    js   .Lcrtd_g_sub
    mov  rbx, r12
    shl  rbx, 9
    lea  rbx, [r15 + rbx + 11200]
.p2align 6
.Lcrtd_g_j:
    vbroadcastsd zmm24, [r13 + 0]       // w = p_j mod p_i
    vbroadcastsd zmm25, [r13 + 8]       // wp = w * inv_p_i
    add          r13,   16
    CRT_GARNER8_SHP_PRE
    vaddpd       zmm0, zmm0, [rbx + 0]
    vaddpd       zmm1, zmm1, [rbx + 64]
    vaddpd       zmm2, zmm2, [rbx + 128]
    vaddpd       zmm3, zmm3, [rbx + 192]
    vaddpd       zmm4, zmm4, [rbx + 256]
    vaddpd       zmm5, zmm5, [rbx + 320]
    vaddpd       zmm6, zmm6, [rbx + 384]
    vaddpd       zmm7, zmm7, [rbx + 448]
    lea          rbx,  [rbx - 512]
    CRT_GARNER8_SHP_POST
    dec  r12
    jns  .Lcrtd_g_j
.Lcrtd_g_sub:
    mov  r8,  [rsi + 8*rcx]
    mov  rax, [r15 + 15808]
    vmovupd      zmm25, [r8 + rax]
    mov  rax, [r15 + 15816]
    vmovupd      zmm26, [r8 + rax]
    mov  rax, [r15 + 15824]
    vmovupd      zmm27, [r8 + rax]
    mov  rax, [r15 + 15832]
    vmovupd      zmm28, [r8 + rax]
    vsubpd       zmm0, zmm25, zmm0
    vsubpd       zmm1, zmm26, zmm1
    vsubpd       zmm2, zmm27, zmm2
    vsubpd       zmm3, zmm28, zmm3
    mov  rax, [r15 + 15840]
    vmovupd      zmm25, [r8 + rax]
    mov  rax, [r15 + 15848]
    vmovupd      zmm26, [r8 + rax]
    mov  rax, [r15 + 15856]
    vmovupd      zmm27, [r8 + rax]
    mov  rax, [r15 + 15864]
    vmovupd      zmm28, [r8 + rax]
    vsubpd       zmm4, zmm25, zmm4
    vsubpd       zmm5, zmm26, zmm5
    vsubpd       zmm6, zmm27, zmm6
    vsubpd       zmm7, zmm28, zmm7
    vbroadcastsd zmm24, [r13 + 0]       // ginv_i
    vbroadcastsd zmm25, [r13 + 8]       // ginv_wp_i
    add          r13,   16
    CRT_GARNER8_SHP_PRE
    CRT_GARNER8_SHP_POST
    ZMM_CANON8_NEG
    mov  rbx, rcx
    shl  rbx, 9
    lea  rbx, [r15 + rbx + 11200]
    vmovapd      [rbx + 0], zmm0
    vmovapd      [rbx + 64], zmm1
    vmovapd      [rbx + 128], zmm2
    vmovapd      [rbx + 192], zmm3
    vmovapd      [rbx + 256], zmm4
    vmovapd      [rbx + 320], zmm5
    vmovapd      [rbx + 384], zmm6
    vmovapd      [rbx + 448], zmm7
    inc  rcx
    cmp  rcx, r14
    jb   .Lcrtd_g_i
    cmp  qword ptr [rsp + 2496], 0
    jne  .Lcrtd_k69_conv

    // Direct 8-vector unsigned Garner -> Radix-2^30 -> W-planes for k_primes in 3..5:
    // Reads [r15 + 11200] directly via vcvttpd2uqq with ALL P1..P4 limbs in ZMM registers!
    vpbroadcastq zmm30, [rsp + 2072]    // MASK30
    vpbroadcastq zmm6,  [rsp + 1984]    // P1_0
    vpbroadcastq zmm7,  [rsp + 1992]    // P1_1
    vpbroadcastq zmm8,  [rsp + 2000]    // P2_0
    vpbroadcastq zmm9,  [rsp + 2008]    // P2_1
    vpbroadcastq zmm10, [rsp + 2016]    // P2_2
    vpbroadcastq zmm11, [rsp + 2024]    // P2_3
    mov  r14, [rsp + 1808]              // k_primes in 3..5
    mov  r12, [r15 + 16456]             // n_vecs (4 or 8)
    lea  rbx, [r15 + 11200]
    mov  rdi, r15
    xor  ecx, ecx
    cmp  r14, 3
    je   .Lcrtd_k3_vec
    vpbroadcastq zmm12, [rsp + 2032]    // P3_0
    vpbroadcastq zmm13, [rsp + 2040]    // P3_1
    vpbroadcastq zmm14, [rsp + 2048]    // P3_2
    vpbroadcastq zmm15, [rsp + 2056]    // P3_3
    vpbroadcastq zmm21, [rsp + 2064]    // P3_4
    cmp  r14, 4
    je   .Lcrtd_k4_vec
    vpbroadcastq zmm22, [rsp + 2368]    // P4_0
    vpbroadcastq zmm25, [rsp + 2376]    // P4_1
    vpbroadcastq zmm26, [rsp + 2384]    // P4_2
    vpbroadcastq zmm27, [rsp + 2392]    // P4_3
    vpbroadcastq zmm28, [rsp + 2400]    // P4_4
    vpbroadcastq zmm29, [rsp + 2408]    // P4_5
    vpbroadcastq zmm31, [rsp + 2416]    // P4_6

.p2align 6
.Lcrtd_k5_vec:
    CRT_R30_ACC_V0123

    vcvttpd2uqq zmm1, [rbx + 2048]      // v4
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm22
    vpmuludq zmm5,  zmm0, zmm25
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm22
    vpmuludq zmm5,  zmm1, zmm25
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, zmm26
    vpmuludq zmm5,  zmm0, zmm27
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm26
    vpmuludq zmm5,  zmm1, zmm27
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, zmm28
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, zmm28
    vpmuludq zmm24, zmm1, zmm29
    vpaddq   zmm23, zmm23, zmm4
    vpmuludq zmm4,  zmm0, zmm31
    vpmuludq zmm2,  zmm1, zmm31
    vpaddq   zmm24, zmm24, zmm4

    vpsrlq zmm4,  zmm16, 30
    vpsrlq zmm5,  zmm19, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm20, zmm20, zmm5
    vpsrlq zmm4,  zmm17, 30
    vpsrlq zmm5,  zmm20, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm23, zmm23, zmm5
    vpsrlq zmm4,  zmm18, 30
    vpsrlq zmm5,  zmm23, 30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpaddq zmm24, zmm24, zmm5
    vpsrlq zmm4,  zmm19, 30
    vpsrlq zmm5,  zmm24, 30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm20, zmm20, zmm4
    vpaddq zmm2,  zmm2,  zmm5
    vpsrlq zmm4,  zmm20, 30
    vptestmq k1,  zmm4,  zmm4
    kortestb k1,  k1
    jnz    .Lcrtd_k5_fix
.Lcrtd_k5_pk:
    CRT_R30_PACK_W01
    vpsrlq zmm3, zmm24, 12
    vpsllq zmm4, zmm2,  18
    vporq  zmm3, zmm3,  zmm4
    vpsrlq zmm2, zmm20, 8
    vpsllq zmm4, zmm23, 22
    vporq  zmm2, zmm2,  zmm4
    vpsllq zmm5, zmm24, 52
    vporq  zmm2, zmm2,  zmm5
    vmovdqa64 [rdi + 0],   zmm0
    vmovdqa64 [rdi + 64],  zmm1
    vmovdqa64 [rdi + 128], zmm2
    vmovdqa64 [rdi + 192], zmm3
    add  rbx, 64
    add  rdi, 1024
    inc  rcx
    cmp  rcx, r12
    jb   .Lcrtd_k5_vec
    jmp  .Lcrtd_conv_done

.p2align 6
.Lcrtd_k4_vec:
    CRT_R30_ACC_V0123

    vpsrlq zmm4,  zmm16, 30
    vpsrlq zmm5,  zmm19, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm20, zmm20, zmm5
    vpsrlq zmm4,  zmm17, 30
    vpsrlq zmm5,  zmm20, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm23, zmm23, zmm5
    vpsrlq zmm4,  zmm18, 30
    vpsrlq zmm24, zmm23, 30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpsrlq zmm4,  zmm19, 30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm20, zmm20, zmm4
    vpsrlq zmm4,  zmm20, 30
    vptestmq k1,  zmm4,  zmm4
    kortestb k1,  k1
    jnz    .Lcrtd_k4_fix
.Lcrtd_k4_pk:
    CRT_R30_PACK_W01
    vpsrlq zmm2, zmm20, 8
    vpsllq zmm4, zmm23, 22
    vporq  zmm2, zmm2,  zmm4
    vpsllq zmm5, zmm24, 52
    vporq  zmm2, zmm2,  zmm5
    vpsrlq zmm3, zmm24, 12
    vmovdqa64 [rdi + 0],   zmm0
    vmovdqa64 [rdi + 64],  zmm1
    vmovdqa64 [rdi + 128], zmm2
    vmovdqa64 [rdi + 192], zmm3
    add  rbx, 64
    add  rdi, 1024
    inc  rcx
    cmp  rcx, r12
    jb   .Lcrtd_k4_vec
    jmp  .Lcrtd_conv_done

.p2align 6
.Lcrtd_k3_vec:
    vcvttpd2uqq zmm0, [rbx + 0]         // v0
    vpandq zmm16, zmm0, zmm30
    vpsrlq zmm17, zmm0, 30

    vcvttpd2uqq zmm1, [rbx + 512]       // v1
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm6
    vpmuludq zmm5,  zmm0, zmm7
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm6
    vpmuludq zmm18, zmm1, zmm7
    vpaddq   zmm17, zmm17, zmm4

    vcvttpd2uqq zmm1, [rbx + 1024]      // v2
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm8
    vpmuludq zmm5,  zmm0, zmm9
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm8
    vpmuludq zmm5,  zmm1, zmm9
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, zmm10
    vpmuludq zmm19, zmm0, zmm11
    vpaddq   zmm18, zmm18, zmm4
    vpmuludq zmm4,  zmm1, zmm10
    vpmuludq zmm20, zmm1, zmm11
    vpaddq   zmm19, zmm19, zmm4

    vpsrlq zmm4,  zmm16, 30
    vpandq zmm16, zmm16, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpsrlq zmm4,  zmm17, 30
    vpandq zmm17, zmm17, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpsrlq zmm4,  zmm18, 30
    vpandq zmm18, zmm18, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpsrlq zmm4,  zmm19, 30
    vpandq zmm19, zmm19, zmm30
    vpaddq zmm20, zmm20, zmm4

    CRT_R30_PACK_W01
    vpsrlq zmm2, zmm20, 8
    vmovdqa64 [rdi + 0],   zmm0
    vmovdqa64 [rdi + 64],  zmm1
    vmovdqa64 [rdi + 128], zmm2
    add  rbx, 64
    add  rdi, 1024
    inc  rcx
    cmp  rcx, r12
    jb   .Lcrtd_k3_vec

.Lcrtd_conv_done:
    mov  [r15 + 16296], r12
    mov  qword ptr [r15 + 16408], 2
    vpxorq zmm31, zmm31, zmm31
    jmp  .Lcrtv_emit

.Lcrtd_k5_fix:
    vpsrlq zmm4,  zmm20, 30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm23, zmm23, zmm4
    vpsrlq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    vpsrlq zmm4,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm2,  zmm2,  zmm4
    jmp    .Lcrtd_k5_pk

.Lcrtd_k4_fix:
    vpsrlq zmm4,  zmm20, 30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm23, zmm23, zmm4
    vpsrlq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    jmp    .Lcrtd_k4_pk

    // Direct 8-vector unsigned Garner -> Radix-2^30 -> W-planes for k_primes in 6..9:
    // Reads [r15 + 11200] directly via vcvttpd2uqq (zero [rsp] staging) with P1..P4_0 in registers!
.p2align 4
.Lcrtd_k69_conv:
    vpbroadcastq zmm30, [rsp + 2072]    // MASK30
    vpbroadcastq zmm6,  [rsp + 1984]    // P1_0
    vpbroadcastq zmm7,  [rsp + 1992]    // P1_1
    vpbroadcastq zmm8,  [rsp + 2000]    // P2_0
    vpbroadcastq zmm9,  [rsp + 2008]    // P2_1
    vpbroadcastq zmm10, [rsp + 2016]    // P2_2
    vpbroadcastq zmm11, [rsp + 2024]    // P2_3
    vpbroadcastq zmm12, [rsp + 2032]    // P3_0
    vpbroadcastq zmm13, [rsp + 2040]    // P3_1
    vpbroadcastq zmm14, [rsp + 2048]    // P3_2
    vpbroadcastq zmm15, [rsp + 2056]    // P3_3
    vpbroadcastq zmm21, [rsp + 2064]    // P3_4
    vpbroadcastq zmm22, [rsp + 2368]    // P4_0
    vpbroadcastq zmm31, [rsp + 2376]    // P4_1
    vpbroadcastq zmm3,  [rsp + 2384]    // P4_2
    vpbroadcastq zmm29, [rsp + 2392]    // P4_3
    mov  r14, [rsp + 1808]              // k_primes in 6..9
    mov  r12, [r15 + 16456]             // n_vecs (4 or 8)
    lea  rbx, [r15 + 11200]
    mov  rdi, r15
    xor  ecx, ecx
.p2align 6
.Lcrtd_k69_vec:
    CRT_R30_ACC_V0123

    vcvttpd2uqq zmm1, [rbx + 2048]      // v4
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, zmm22
    vpmuludq zmm5,  zmm0, zmm31
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, zmm22
    vpmuludq zmm5,  zmm1, zmm31
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, zmm3
    vpmuludq zmm5,  zmm0, zmm29
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, zmm3
    vpmuludq zmm5,  zmm1, zmm29
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 2400]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 2408]{1to8}
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 2400]{1to8}
    vpmuludq zmm24, zmm1, qword ptr [rsp + 2408]{1to8}
    vpaddq   zmm23, zmm23, zmm4
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 2416]{1to8}
    vpmuludq zmm25, zmm1, qword ptr [rsp + 2416]{1to8}
    vpaddq   zmm24, zmm24, zmm4

    vcvttpd2uqq zmm1, [rbx + 2560]      // v5
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3520]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3528]{1to8}
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3520]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3528]{1to8}
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3536]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3544]{1to8}
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3536]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3544]{1to8}
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3552]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3560]{1to8}
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3552]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3560]{1to8}
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3568]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3576]{1to8}
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3568]{1to8}
    vpmuludq zmm26, zmm1, qword ptr [rsp + 3576]{1to8}
    vpaddq   zmm25, zmm25, zmm4
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3584]{1to8}
    vpmuludq zmm27, zmm1, qword ptr [rsp + 3584]{1to8}
    vpaddq   zmm26, zmm26, zmm4

    vpxorq zmm2, zmm2, zmm2
    cmp  r14, 7
    jb   .Lcrtd_k67_prop

    vcvttpd2uqq zmm1, [rbx + 3072]      // v6
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3600]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3608]{1to8}
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3600]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3608]{1to8}
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3616]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3624]{1to8}
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3616]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3624]{1to8}
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3632]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3640]{1to8}
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3632]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3640]{1to8}
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3648]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3656]{1to8}
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3648]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 3656]{1to8}
    vpaddq   zmm25, zmm25, zmm4
    vpaddq   zmm26, zmm26, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 3664]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 3672]{1to8}
    vpaddq   zmm26, zmm26, zmm4
    vpaddq   zmm27, zmm27, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 3664]{1to8}
    vpmuludq zmm2,  zmm1, qword ptr [rsp + 3672]{1to8}
    vpaddq   zmm27, zmm27, zmm4

    cmp  r14, 8
    jae  .Lcrtd_k89_acc

.Lcrtd_k67_prop:
    vpsrlq zmm4,  zmm16, 30
    vpsrlq zmm5,  zmm19, 30
    vpsrlq zmm28, zmm24, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm17, zmm17, zmm4
    vpaddq zmm20, zmm20, zmm5
    vpaddq zmm25, zmm25, zmm28
    vpsrlq zmm4,  zmm17, 30
    vpsrlq zmm5,  zmm20, 30
    vpsrlq zmm28, zmm25, 30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm18, zmm18, zmm4
    vpaddq zmm23, zmm23, zmm5
    vpaddq zmm26, zmm26, zmm28
    vpsrlq zmm4,  zmm18, 30
    vpsrlq zmm5,  zmm23, 30
    vpsrlq zmm28, zmm26, 30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm23, zmm23, zmm30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm19, zmm19, zmm4
    vpaddq zmm24, zmm24, zmm5
    vpaddq zmm27, zmm27, zmm28
    vpsrlq zmm4,  zmm19, 30
    vpsrlq zmm5,  zmm24, 30
    vpsrlq zmm28, zmm27, 30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm24, zmm24, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm20, zmm20, zmm4
    vpaddq zmm25, zmm25, zmm5
    vpaddq zmm2,  zmm2,  zmm28
    vporq    zmm4, zmm20, zmm25
    vpsrlq   zmm4, zmm4,  30
    vptestmq k1,   zmm4,  zmm4
    kortestb k1,   k1
    jnz      .Lcrtd_k67_fix
.Lcrtd_k67_pk:
    CRT_R30_PACK_W01
    vpsrlq zmm28, zmm20, 8
    vpsllq zmm4,  zmm23, 22
    vporq  zmm28, zmm28, zmm4
    vpsllq zmm5,  zmm24, 52
    vporq  zmm28, zmm28, zmm5
    vpsrlq zmm16, zmm24, 12
    vpsllq zmm4,  zmm25, 18
    vporq  zmm16, zmm16, zmm4
    vpsllq zmm5,  zmm26, 48
    vporq  zmm16, zmm16, zmm5
    vpsrlq zmm17, zmm26, 16
    vpsllq zmm4,  zmm27, 14
    vporq  zmm17, zmm17, zmm4
    vpsllq zmm5,  zmm2,  44
    vporq  zmm17, zmm17, zmm5
    vpsrlq zmm18, zmm2,  20
    vmovdqa64 [rdi + 0],   zmm0
    vmovdqa64 [rdi + 64],  zmm1
    vmovdqa64 [rdi + 128], zmm28
    vmovdqa64 [rdi + 192], zmm16
    vmovdqa64 [rdi + 256], zmm17
    vmovdqa64 [rdi + 320], zmm18
    jmp  .Lcrtd_k69_next

.Lcrtd_k89_acc:
    vcvttpd2uqq zmm1, [rbx + 3584]      // v7
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5616]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5624]{1to8}
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5616]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5624]{1to8}
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5632]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5640]{1to8}
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5632]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5640]{1to8}
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5648]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5656]{1to8}
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5648]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5656]{1to8}
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5664]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5672]{1to8}
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5664]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5672]{1to8}
    vpaddq   zmm25, zmm25, zmm4
    vpaddq   zmm26, zmm26, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5680]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5688]{1to8}
    vpaddq   zmm26, zmm26, zmm4
    vpaddq   zmm27, zmm27, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5680]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5688]{1to8}
    vpaddq   zmm27, zmm27, zmm4
    vpaddq   zmm2,  zmm2,  zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5696]{1to8}
    vpmuludq zmm3,  zmm0, qword ptr [rsp + 5704]{1to8}
    vpaddq   zmm2,  zmm2,  zmm4
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5696]{1to8}
    vpmuludq zmm28, zmm1, qword ptr [rsp + 5704]{1to8}
    vpaddq   zmm3,  zmm3,  zmm4

    cmp  r14, 9
    jae  .Lcrtd_k9_acc
    vmovdqa64 zmm0, zmm28
    vpxorq    zmm1, zmm1, zmm1
    vpxorq    zmm4, zmm4, zmm4
    jmp  .Lcrtd_k89_prop

.Lcrtd_k9_acc:
    // Unsigned u64 accumulators across all 9 primes (< 2^50 each) satisfy
    // sum <= 8 * (2^60 + 2^50) + 2^30 = 2^63 + 2^53 + 2^30 < 2^64, so no mid-loop
    // carry propagation or stack spills are needed before v8!
    vcvttpd2uqq zmm1, [rbx + 4096]      // v8
    vpandq zmm0,  zmm1, zmm30
    vpsrlq zmm1,  zmm1, 30
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5712]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5720]{1to8}
    vpaddq   zmm16, zmm16, zmm4
    vpaddq   zmm17, zmm17, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5712]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5720]{1to8}
    vpaddq   zmm17, zmm17, zmm4
    vpaddq   zmm18, zmm18, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5728]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5736]{1to8}
    vpaddq   zmm18, zmm18, zmm4
    vpaddq   zmm19, zmm19, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5728]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5736]{1to8}
    vpaddq   zmm19, zmm19, zmm4
    vpaddq   zmm20, zmm20, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5744]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5752]{1to8}
    vpaddq   zmm20, zmm20, zmm4
    vpaddq   zmm23, zmm23, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5744]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5752]{1to8}
    vpaddq   zmm23, zmm23, zmm4
    vpaddq   zmm24, zmm24, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5760]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5768]{1to8}
    vpaddq   zmm24, zmm24, zmm4
    vpaddq   zmm25, zmm25, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5760]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5768]{1to8}
    vpaddq   zmm25, zmm25, zmm4
    vpaddq   zmm26, zmm26, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5776]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5784]{1to8}
    vpaddq   zmm26, zmm26, zmm4
    vpaddq   zmm27, zmm27, zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5776]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5784]{1to8}
    vpaddq   zmm27, zmm27, zmm4
    vpaddq   zmm2,  zmm2,  zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5792]{1to8}
    vpmuludq zmm5,  zmm0, qword ptr [rsp + 5800]{1to8}
    vpaddq   zmm2,  zmm2,  zmm4
    vpaddq   zmm3,  zmm3,  zmm5
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5792]{1to8}
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5800]{1to8}
    vpaddq   zmm3,  zmm3,  zmm4
    vpaddq   zmm28, zmm28, zmm5
    vpmuludq zmm4,  zmm0, qword ptr [rsp + 5808]{1to8}
    vpmuludq zmm29, zmm0, qword ptr [rsp + 5816]{1to8}
    vpaddq   zmm0,  zmm28, zmm4
    vpmuludq zmm5,  zmm1, qword ptr [rsp + 5808]{1to8}
    vpmuludq zmm4,  zmm1, qword ptr [rsp + 5816]{1to8}
    vpaddq   zmm1,  zmm29, zmm5

.Lcrtd_k89_prop:
    vpsrlq zmm5,  zmm16, 30
    vpsrlq zmm28, zmm20, 30
    vpsrlq zmm29, zmm27, 30
    vpandq zmm16, zmm16, zmm30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm17, zmm17, zmm5
    vpaddq zmm23, zmm23, zmm28
    vpaddq zmm2,  zmm2,  zmm29
    vpsrlq zmm5,  zmm17, 30
    vpsrlq zmm28, zmm23, 30
    vpsrlq zmm29, zmm2,  30
    vpandq zmm17, zmm17, zmm30
    vpandq zmm23, zmm23, zmm30
    vpandq zmm2,  zmm2,  zmm30
    vpaddq zmm18, zmm18, zmm5
    vpaddq zmm24, zmm24, zmm28
    vpaddq zmm3,  zmm3,  zmm29
    vpsrlq zmm5,  zmm18, 30
    vpsrlq zmm28, zmm24, 30
    vpsrlq zmm29, zmm3,  30
    vpandq zmm18, zmm18, zmm30
    vpandq zmm24, zmm24, zmm30
    vpandq zmm3,  zmm3,  zmm30
    vpaddq zmm19, zmm19, zmm5
    vpaddq zmm25, zmm25, zmm28
    vpaddq zmm0,  zmm0,  zmm29
    vpsrlq zmm5,  zmm19, 30
    vpsrlq zmm28, zmm25, 30
    vpsrlq zmm29, zmm0,  30
    vpandq zmm19, zmm19, zmm30
    vpandq zmm25, zmm25, zmm30
    vpandq zmm0,  zmm0,  zmm30
    vpaddq zmm20, zmm20, zmm5
    vpaddq zmm26, zmm26, zmm28
    vpaddq zmm1,  zmm1,  zmm29
    vpsrlq zmm28, zmm26, 30
    vpsrlq zmm29, zmm1,  30
    vpandq zmm26, zmm26, zmm30
    vpandq zmm1,  zmm1,  zmm30
    vpaddq zmm27, zmm27, zmm28
    vpaddq zmm4,  zmm4,  zmm29
    vpsrlq zmm5,  zmm20, 30
    vpsrlq zmm28, zmm27, 30
    vpandq zmm20, zmm20, zmm30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm23, zmm23, zmm5
    vpaddq zmm2,  zmm2,  zmm28
    vporq    zmm5, zmm23, zmm2
    vpsrlq   zmm5, zmm5,  30
    vptestmq k1,   zmm5,  zmm5
    kortestb k1,   k1
    jnz      .Lcrtd_k89_fix
.Lcrtd_k89_pk:
    vpsllq zmm28, zmm17, 30
    vporq  zmm16, zmm16, zmm28
    vpsllq zmm29, zmm18, 60
    vporq  zmm16, zmm16, zmm29
    vpsrlq zmm17, zmm18, 4
    vpsllq zmm28, zmm19, 26
    vporq  zmm17, zmm17, zmm28
    vpsllq zmm29, zmm20, 56
    vporq  zmm17, zmm17, zmm29
    vpsrlq zmm18, zmm20, 8
    vpsllq zmm28, zmm23, 22
    vporq  zmm18, zmm18, zmm28
    vpsllq zmm29, zmm24, 52
    vporq  zmm18, zmm18, zmm29
    vpsrlq zmm19, zmm24, 12
    vpsllq zmm28, zmm25, 18
    vporq  zmm19, zmm19, zmm28
    vpsllq zmm29, zmm26, 48
    vporq  zmm19, zmm19, zmm29
    vpsrlq zmm20, zmm26, 16
    vpsllq zmm28, zmm27, 14
    vporq  zmm20, zmm20, zmm28
    vpsllq zmm29, zmm2,  44
    vporq  zmm20, zmm20, zmm29
    vpsrlq zmm23, zmm2,  20
    vpsllq zmm28, zmm3,  10
    vporq  zmm23, zmm23, zmm28
    vpsllq zmm29, zmm0,  40
    vporq  zmm23, zmm23, zmm29
    vpsrlq zmm24, zmm0,  24
    vpsllq zmm28, zmm1,  6
    vporq  zmm24, zmm24, zmm28
    vpsllq zmm29, zmm4,  36
    vporq  zmm24, zmm24, zmm29
    vpsrlq zmm25, zmm4,  28
    vmovdqa64 [rdi + 0],   zmm16
    vmovdqa64 [rdi + 64],  zmm17
    vmovdqa64 [rdi + 128], zmm18
    vmovdqa64 [rdi + 192], zmm19
    vmovdqa64 [rdi + 256], zmm20
    vmovdqa64 [rdi + 320], zmm23
    vmovdqa64 [rdi + 384], zmm24
    vmovdqa64 [rdi + 448], zmm25
    vpbroadcastq zmm3,  [rsp + 2384]
    vpbroadcastq zmm29, [rsp + 2392]

.Lcrtd_k69_next:
    add  rbx, 64
    add  rdi, 1024
    inc  rcx
    cmp  rcx, r12
    jb   .Lcrtd_k69_vec
    mov  [r15 + 16296], r12
    mov  qword ptr [r15 + 16408], 2
    vpxorq zmm31, zmm31, zmm31
    jmp  .Lcrtv_emit

.Lcrtd_k67_fix:
    vpsrlq zmm4,  zmm20, 30
    vpandq zmm20, zmm20, zmm30
    vpaddq zmm23, zmm23, zmm4
    vpsrlq zmm4,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm4
    vpsrlq zmm4,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm25, zmm25, zmm4
    vpsrlq zmm4,  zmm25, 30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm26, zmm26, zmm4
    vpsrlq zmm4,  zmm26, 30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm27, zmm27, zmm4
    vpsrlq zmm4,  zmm27, 30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm2,  zmm2,  zmm4
    jmp    .Lcrtd_k67_pk

.Lcrtd_k89_fix:
    vpsrlq zmm5,  zmm23, 30
    vpandq zmm23, zmm23, zmm30
    vpaddq zmm24, zmm24, zmm5
    vpsrlq zmm5,  zmm24, 30
    vpandq zmm24, zmm24, zmm30
    vpaddq zmm25, zmm25, zmm5
    vpsrlq zmm5,  zmm25, 30
    vpandq zmm25, zmm25, zmm30
    vpaddq zmm26, zmm26, zmm5
    vpsrlq zmm5,  zmm26, 30
    vpandq zmm26, zmm26, zmm30
    vpaddq zmm27, zmm27, zmm5
    vpsrlq zmm5,  zmm27, 30
    vpandq zmm27, zmm27, zmm30
    vpaddq zmm2,  zmm2,  zmm5
    vpsrlq zmm5,  zmm2,  30
    vpandq zmm2,  zmm2,  zmm30
    vpaddq zmm3,  zmm3,  zmm5
    vpsrlq zmm5,  zmm3,  30
    vpandq zmm3,  zmm3,  zmm30
    vpaddq zmm0,  zmm0,  zmm5
    vpsrlq zmm5,  zmm0,  30
    vpandq zmm0,  zmm0,  zmm30
    vpaddq zmm1,  zmm1,  zmm5
    vpsrlq zmm5,  zmm1,  30
    vpandq zmm1,  zmm1,  zmm30
    vpaddq zmm4,  zmm4,  zmm5
    jmp    .Lcrtd_k89_pk

.Lcrtd_after_emit:
    mov  qword ptr [r15 + 16440], 0
    cmp  qword ptr [rsp + 1944], 2
    je   .Lcrtd_many
    // one stream: on to the next 64, or out
    mov  rax, [r15 + 16496]
    add  rax, 64
    mov  [r15 + 16496], rax
    cmp  rax, [rsp + 1816]
    jb   .Lcrtd_block
    jmp  .Lcrtv_finish
.Lcrtd_many:
    // which segments ended in this block
    mov  rax, [r15 + 16456]
    shr  rax, 2                         // two segments of 32, or the one alone
    cmp  qword ptr [rsp + 1816], 32
    je   .Lcrtd_nend
    mov  rcx, [r15 + 16496]
    add  rcx, 64
    mov  [r15 + 16496], rcx
    xor  eax, eax
    cmp  rcx, [rsp + 1816]
    jb   .Lcrtd_nend
    mov  qword ptr [r15 + 16496], 0
    mov  eax, 1
.Lcrtd_nend:
    mov  [r15 + 16520], rax
    mov  qword ptr [r15 + 16512], 0
.Lcrtd_seg_end:
    mov  rax, [r15 + 16512]
    cmp  rax, [r15 + 16520]
    jae  .Lcrtd_next
    // carry of the segment, from its parts
    mov  r8,  [r15 + 16320]
    shl  rax, 7
    lea  r10, [r15 + rax + 10944]
    lea  rdi, [r15 + 10816]
    xor  eax, eax
    mov  ecx, 16
.Lcrtv_cz_m:
    mov  [rdi + 8*rcx - 8], rax
    dec  ecx
    jnz  .Lcrtv_cz_m
    xor  ecx, ecx
.Lcrtv_cb_m:
    mov  rax, [r10 + 8*rcx]             // B of the last coefficient
    mov  [rdi + 8*rcx], rax
    inc  rcx
    cmp  rcx, r8
    jbe  .Lcrtv_cb_m
    mov  rax, [r10 + 32]                // + C of the coefficient before the last
    mov  rdx, [r10 + 40]
    add  [rdi + 0],  rax
    adc  [rdi + 8],  rdx
    adc  qword ptr [rdi + 16], 0
    adc  qword ptr [rdi + 24], 0
    adc  qword ptr [rdi + 32], 0
    adc  qword ptr [rdi + 40], 0
    adc  qword ptr [rdi + 48], 0
    mov  rax, [r10 + 64]                // + E of the last + the pending carry
    add  rax, [r10 + 72]
    add  [rdi + 0],  rax
    adc  qword ptr [rdi + 8],  0
    adc  qword ptr [rdi + 16], 0
    adc  qword ptr [rdi + 24], 0
    adc  qword ptr [rdi + 32], 0
    adc  qword ptr [rdi + 40], 0
    adc  qword ptr [rdi + 48], 0
    mov  rax, [r10 + 48]                // + (C of the last) << b
    mov  rdx, [r10 + 56]
    mov  rcx, [r15 + 16328]
    xor  r9d, r9d
    test rcx, rcx
    jz   .Lcrtv_cs_m
    shld r9,  rdx, cl
    shld rdx, rax, cl
    shl  rax, cl
.Lcrtv_cs_m:
    lea  rsi, [rdi + 8*r8]
    add  [rsi + 0],  rax
    adc  [rsi + 8],  rdx
    adc  [rsi + 16], r9
    adc  qword ptr [rsi + 24], 0
    adc  qword ptr [rsi + 32], 0
    mov  rdx, [rsp + 1648]
    mov  r11, [r15 + 16488]
    mov  rax, [rdx + 120]               // seg_carry_stride
    imul rax, r11
    mov  rsi, [rdx + 88]
    lea  rsi, [rsi + 8*rax]
    mov  rcx, [rsp + 1848]
    xor  eax, eax
.Lcrtd_cc:
    mov  rbx, [rdi + 8*rax]
    mov  [rsi + 8*rax], rbx
    inc  rax
    cmp  rax, rcx
    jb   .Lcrtd_cc

    mov  rcx, [rdx + 136]               // seg_w0_stride
    imul rcx, r11
    mov  rdi, [rdx + 128]               // seg_w0
    lea  rdi, [rdi + 8*rcx]
    cmp  qword ptr [r15 + 16528], 0
    jne  .Lcrtd_l1_copy_w0
    mov  rax, [rdx + 112]
    imul rax, r11
    mov  rsi, [r15 + 16504]
    lea  rsi, [rsi + 8*rax]
    mov  [rsp + 1632], rsi
    mov  [r15 + 16552], rdi
    jmp  .Lcrt_compute_w0

.Lcrtd_l1_copy_w0:
    mov  rcx, [r15 + 16512]             // seg_sub_idx in {0, 1}
    mov  r14, [r15 + 16536 + 8*rcx]     // dram_dst
    shl  rcx, 10
    lea  r12, [r15 + rcx + 11200]       // 64B-aligned l1_src
    mov  r13, [rsp + 1832]              // out_len
    mov  r9,  0x1FFFFFFFFFFFFFFF        // MOD_W0 = 2^61 - 1
    mov  r10, 0x03FFFFFFFFFFFFFF        // (1 << 58) - 1
    xor  eax, eax
    test r13, r13
    jz   .Lcrtd_l1_w0_done
    mov  rcx, r13
    and  rcx, 7
    mov  rbx, r13
    and  rbx, -8                        // vec_n = out_len & !7
    jz   .Lcrtd_l1_peel
    test rcx, rcx
    jz   .Lcrtd_l1_vec_init
.Lcrtd_l1_peel:
    mov  r8,  r13
.Lcrtd_l1_peel_lp:
    cmp  r8,  rbx
    jbe  .Lcrtd_l1_vec_chk
    dec  r8
    mov  rdx, [r12 + 8*r8]
    mov  [r14 + 8*r8], rdx
    mov  rsi, rdx
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx
    MOD61_SCALAR_STEP
    jmp  .Lcrtd_l1_peel_lp
.Lcrtd_l1_vec_chk:
    test rbx, rbx
    jz   .Lcrtd_l1_w0_done
.Lcrtd_l1_vec_init:
    vmovq        xmm0, rax
    vpbroadcastq zmm16, r9
    mov  rdx, 0x0000001FFFFFFFFF
    vpbroadcastq zmm17, rdx
    lea  rsi, [r12 + 8*rbx - 64]
    lea  r8,  [r14 + 8*rbx - 64]
    mov  rcx, rbx
    shr  rcx, 3
    test cl,  1
    jz   .Lcrtd_l1_vec_pairs
    vmovdqa64 zmm1, [rsi]
    vmovdqu64 [r8], zmm1
    MOD61_VEC_ODD_BODY
    sub  rsi, 64
    sub  r8,  64
    dec  rcx
    jz   .Lcrtd_l1_vec_done
.Lcrtd_l1_vec_pairs:
    vpxorq    zmm18, zmm18, zmm18
    mov  edx, 0x1FFF
    vpbroadcastq zmm19, rdx
.p2align 6
.Lcrtd_l1_vec_lp:
    vmovdqa64 zmm4, [rsi]
    vmovdqa64 zmm1, [rsi - 64]
    vmovdqu64 [r8], zmm4
    vmovdqu64 [r8 - 64], zmm1
    MOD61_VEC_PAIR_BODY
    sub  rsi, 128
    sub  r8,  128
    sub  rcx, 2
    jnz  .Lcrtd_l1_vec_lp
    vpandq    zmm2,  zmm18, zmm17
    vpsllq    zmm2,  zmm2,  24
    vpsrlq    zmm18, zmm18, 37
    vpaddq    zmm18, zmm18, zmm2
    vpaddq    zmm0,  zmm0,  zmm18
.Lcrtd_l1_vec_done:
    vmovdqa64 [rsp + 0], zmm0
    xor  eax, eax
    mov  ecx, 7
.Lcrtd_l1_hfold:
    mov  rsi, [rsp + 8*rcx]
    mov  rdx, rsi
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx
    MOD61_SCALAR_STEP
    sub  ecx, 1
    jnc  .Lcrtd_l1_hfold
.Lcrtd_l1_w0_done:
    mov  [rdi], rax
    inc  qword ptr [r15 + 16488]
    inc  qword ptr [r15 + 16512]
    jmp  .Lcrtd_seg_end

.Lcrtd_after_w0:
    mov  r15, [rsp + 1936]
    mov  rdi, [r15 + 16552]
    mov  [rdi], rax
    inc  qword ptr [r15 + 16488]
    inc  qword ptr [r15 + 16512]
    jmp  .Lcrtd_seg_end

.Lcrtd_next:
    mov  rax, [r15 + 16488]
    cmp  rax, [r15 + 16424]
    jb   .Lcrtd_block
    mov  qword ptr [rsp + 1944], 0
    xor  eax, eax
    jmp  .Lcrt_w0_done

    // ---- Many segments that the block path does not take: one call of this kernel each ----
.Lcrtm_slow:
    mov  rdx, [rsp + 1648]
    xor  ecx, ecx
.Lcrtm_sl_cp:
    mov  rax, [rdx + 8*rcx]
    mov  [r15 + 16152 + 8*rcx], rax
    inc  ecx
    cmp  ecx, 18
    jb   .Lcrtm_sl_cp
    mov  qword ptr [r15 + 16248], 0
    xor  r12d, r12d                     // segment
.Lcrtm_sl_seg:
    mov  rdx, [rsp + 1648]
    mov  rsi, [rsp + 1640]
    mov  r8,  [rdx + 104]
    imul r8,  r12
    shl  r8,  3
    mov  r9,  [rsp + 1808]
    xor  ecx, ecx
.Lcrtm_sl_rp:
    mov  rax, [rsi + 8*rcx]
    add  rax, r8
    mov  [r15 + 16008 + 8*rcx], rax
    inc  rcx
    cmp  rcx, r9
    jb   .Lcrtm_sl_rp
    mov  rax, [rdx + 120]
    imul rax, r12
    mov  r10, [rdx + 88]
    lea  r10, [r10 + 8*rax]
    mov  [r15 + 16240], r10
    mov  r9,  [rdx + 80]
    xor  ecx, ecx
    xor  eax, eax
.Lcrtm_sl_cz:
    mov  [r10 + 8*rcx], rax             // every segment starts with a zero carry
    inc  rcx
    cmp  rcx, r9
    jb   .Lcrtm_sl_cz
    mov  rax, [rdx + 112]
    imul rax, r12
    mov  rdi, [rsp + 1632]
    lea  rdi, [rdi + 8*rax]
    lea  rsi, [r15 + 16008]
    lea  rdx, [r15 + 16152]
.if SUPI_OS == 1
    mov  rcx, rdi
    mov  r8,  rdx
    mov  rdx, rsi
    sub  rsp, 64
    call supi_k_ntt_crt
    add  rsp, 64
.else
    call supi_k_ntt_crt
.endif
    mov  rdx, [rsp + 1648]
    mov  r10, [rdx + 128]
    mov  rcx, [rdx + 136]
    imul rcx, r12
    mov  [r10 + 8*rcx], rax
    inc  r12
    cmp  r12, [rdx + 96]
    jb   .Lcrtm_sl_seg
    mov  qword ptr [rsp + 1944], 0
    xor  eax, eax
    jmp  .Lcrt_w0_done

    // ---- Place the digits of the vectors waiting in the block area ----
.p2align 4
.Lcrtv_emit:
    mov  r15, [rsp + 1936]
    mov  r14, [r15 + 16296]         // vectors in the block: 4 or 8
    mov  r8,  [r15 + 16320]
    cmp  qword ptr [r15 + 16432], 0
    jne  .Lcrtv_emit_go
    // without the driver the block is the next b*8 bytes per vector of the one stream
    mov  rdi, [r15 + 16504]
    add  rdi, [r15 + 16312]
    mov  r11, [r15 + 16392]
    xor  ecx, ecx
.Lcrtv_dst:
    mov  [r15 + 15872 + 8*rcx], rdi
    add  rdi, r11
    inc  ecx
    cmp  ecx, 8
    jb   .Lcrtv_dst
.Lcrtv_emit_go:
    vpbroadcastq zmm16, [r15 + 16400]
    vpbroadcastq zmm17, [r15 + 16336]
    vmovq xmm18, qword ptr [r15 + 16328]
    vmovq xmm19, qword ptr [r15 + 16360]
    vmovq xmm20, qword ptr [r15 + 16352]
    vmovq xmm23, qword ptr [r15 + 16368]
    xor  r13d, r13d                     // vector
    xor  r12d, r12d                     // set when a digit reaches 2^b
.p2align 6
.Lcrtv_vec:
    // the first vector of a segment takes nothing from the coefficients before it
    mov  rax, [r15 + 16464]
    dec  rax
    test r13, rax
    jnz  .Lcrtv_vec_go
    test r13, r13
    jnz  .Lcrtv_vec_reset
    cmp  qword ptr [r15 + 16480], 0
    je   .Lcrtv_vec_go
.Lcrtv_vec_reset:
    vpxorq zmm0, zmm0, zmm0
    vmovdqa64 [r15 + 10368], zmm0
    vmovdqa64 [r15 + 10432], zmm0
    vmovdqa64 [r15 + 10496], zmm0
    vmovdqa64 [r15 + 10560], zmm0
    vmovdqa64 [r15 + 10624], zmm0
    vmovdqa64 [r15 + 10688], zmm0
    vmovdqa64 [r15 + 10752], zmm0
    test r13, r13
    jnz  .Lcrtv_vec_go
    mov  qword ptr [r15 + 16304], 0
.Lcrtv_vec_go:
    mov  rbx, r13
    shl  rbx, 10
    add  rbx, r15                       // plane w of this vector at [rbx + 64*w]

    // C = x >> 2b, one or two planes, moved up by two coefficients
    mov  rsi, [r15 + 16344]
    shl  rsi, 6
    add  rsi, rbx
    vmovdqa64 zmm0, [rsi]
    vmovdqa64 zmm1, [rsi + 64]
    vpsrlq zmm0, zmm0, xmm20
    vpsllq zmm2, zmm1, xmm23
    vporq  zmm0, zmm0, zmm2
    vmovdqa64 zmm2, [r15 + 10624]
    vmovdqa64 [r15 + 10624], zmm0
    valignq zmm24, zmm0, zmm2, 6
    vpxorq zmm25, zmm25, zmm25
    cmp  qword ptr [r15 + 16384], 2
    jb   .Lcrtv_c_done
    vmovdqa64 zmm0, [rsi + 128]
    vpsrlq zmm1, zmm1, xmm20
    vpsllq zmm0, zmm0, xmm23
    vporq  zmm0, zmm0, zmm1
    vmovdqa64 zmm2, [r15 + 10688]
    vmovdqa64 [r15 + 10688], zmm0
    valignq zmm25, zmm0, zmm2, 6
.Lcrtv_c_done:

    // S = A + B' + C', plane by plane, written over the words; zmm26 counts the carries into
    // the next plane (0..2), zmm24 is the plane of C' that is due
    vpxorq zmm26, zmm26, zmm26
    mov  rsi, rbx
    mov  rdi, r8
    shl  rdi, 6
    add  rdi, rbx
    lea  rdx, [r15 + 10368]
    xor  ecx, ecx
.Lcrtv_r1:
    vmovdqa64 zmm0, [rsi]               // A
    vmovdqa64 zmm1, [rdi]
    vmovdqa64 zmm2, [rdi + 64]
    vpsrlq zmm1, zmm1, xmm18
    vpsllq zmm2, zmm2, xmm19
    vporq  zmm1, zmm1, zmm2             // B
    cmp  rcx, r8
    jne  .Lcrtv_r1_low
    vpandq zmm0, zmm0, zmm17            // the top plane of a digit has r bits
    vpandq zmm1, zmm1, zmm17
.Lcrtv_r1_low:
    vmovdqa64 zmm2, [rdx]
    vmovdqa64 [rdx], zmm1
    valignq zmm1, zmm1, zmm2, 7         // B of the coefficient before
    vpaddq  zmm3, zmm0, zmm1
    vpcmpuq k1, zmm3, zmm0, 1
    vpaddq  zmm4, zmm3, zmm24
    vpcmpuq k2, zmm4, zmm3, 1
    vpaddq  zmm5, zmm4, zmm26
    vpcmpuq k3, zmm5, zmm4, 1
    vmovdqa64 [rsi], zmm5
    vmovdqa64 zmm26 {k1}{z}, zmm16
    vmovdqa64 zmm2  {k2}{z}, zmm16
    vpaddq    zmm26, zmm26, zmm2
    vpaddq    zmm26 {k3}, zmm26, zmm16
    vmovdqa64 zmm24, zmm25
    vpxorq  zmm25, zmm25, zmm25
    add  rsi, 64
    add  rdi, 64
    add  rdx, 64
    inc  rcx
    cmp  rcx, r8
    jbe  .Lcrtv_r1
    vpaddq  zmm5, zmm26, zmm24
    vmovdqa64 [rsi], zmm5               // plane q + 1: what was carried there

    // E = S >> b; digit = (S mod 2^b) + E of the coefficient before, the carry running up the
    // planes of the digit
    mov  rsi, r8
    shl  rsi, 6
    add  rsi, rbx
    vmovdqa64 zmm0, [rsi]
    vmovdqa64 zmm1, [rsi + 64]
    vpsrlq zmm2, zmm0, xmm18
    vpsllq zmm1, zmm1, xmm19
    vporq  zmm2, zmm2, zmm1
    vmovdqa64 zmm1, [r15 + 10752]
    vmovdqa64 [r15 + 10752], zmm2
    valignq zmm2, zmm2, zmm1, 7
    vpandq zmm0, zmm0, zmm17
    vmovdqa64 [rsi], zmm0
    vmovdqa64 zmm0, [rbx]
    vpaddq  zmm3, zmm0, zmm2
    vpcmpuq k1, zmm3, zmm0, 1
    vmovdqa64 [rbx], zmm3
    mov  rsi, rbx
    mov  rcx, r8
    test rcx, rcx
    jz   .Lcrtv_r2_done
.Lcrtv_r2:
    add  rsi, 64
    vmovdqa64 zmm3, [rsi]
    vpaddq  zmm3 {k1}, zmm3, zmm16
    vptestnmq k1 {k1}, zmm3, zmm3
    vmovdqa64 [rsi], zmm3
    dec  rcx
    jnz  .Lcrtv_r2
.Lcrtv_r2_done:
    vpsrlq  zmm3, zmm3, xmm18           // bit b of the digit: it reached 2^b
    vptestmq k2, zmm3, zmm16
    kmovb eax, k2
    or   r12d, eax

    // the last vector of a segment or of the block: keep what its carry is made of
    lea  rax, [r13 + 1]
    mov  rcx, [r15 + 16464]
    dec  rcx
    test rax, rcx
    jz   .Lcrtv_parts
    cmp  rax, r14
    jne  .Lcrtv_noparts
.Lcrtv_parts:
    mov  rax, r13
    mov  rcx, [r15 + 16472]
    shr  rax, cl
    shl  rax, 7
    lea  rdi, [r15 + rax + 10944]
    mov  rax, [r15 + 10424]
    mov  rcx, [r15 + 10488]
    mov  [rdi + 0],  rax
    mov  [rdi + 8],  rcx
    mov  rax, [r15 + 10552]
    mov  rcx, [r15 + 10616]
    mov  [rdi + 16], rax
    mov  [rdi + 24], rcx
    mov  rax, [r15 + 10672]
    mov  rcx, [r15 + 10736]
    mov  [rdi + 32], rax
    mov  [rdi + 40], rcx
    mov  rax, [r15 + 10680]
    mov  rcx, [r15 + 10744]
    mov  [rdi + 48], rax
    mov  [rdi + 56], rcx
    mov  rax, [r15 + 10808]
    mov  [rdi + 64], rax
    mov  qword ptr [rdi + 72], 0        // the pending carry, if the scalar pass runs
.Lcrtv_noparts:
    inc  r13
    cmp  r13, r14
    jb   .Lcrtv_vec

    or   r12, [r15 + 16304]
    jz   .Lcrtv_pack

    // Rare: a digit reached 2^b, or a carry is pending from the block before. One scalar pass
    // over the digits in order settles them; a carry does not cross from a segment to the next.
    mov  r9,  [r15 + 16304]
    mov  r10, [r15 + 16328]
    mov  r11, [r15 + 16336]
    xor  r13d, r13d
.Lcrtv_rp_v:
    mov  rbx, r13
    shl  rbx, 10
    add  rbx, r15
    xor  edi, edi
.Lcrtv_rp_l:
    lea  rsi, [rbx + 8*rdi]
    mov  rcx, r8
    test rcx, rcx
    jz   .Lcrtv_rp_top
.Lcrtv_rp_w:
    add  [rsi], r9
    mov  r9d, 0
    adc  r9,  0
    add  rsi, 64
    dec  rcx
    jnz  .Lcrtv_rp_w
.Lcrtv_rp_top:
    mov  rax, [rsi]
    add  rax, r9
    shrx r9,  rax, r10                  // carry into the next digit
    and  rax, r11
    mov  [rsi], rax
    inc  rdi
    cmp  rdi, 8
    jb   .Lcrtv_rp_l
    lea  rax, [r13 + 1]
    mov  rcx, [r15 + 16464]
    dec  rcx
    test rax, rcx
    jz   .Lcrtv_rp_end
    cmp  rax, r14
    jne  .Lcrtv_rp_next
.Lcrtv_rp_end:
    mov  rdx, r13
    mov  rcx, [r15 + 16472]
    shr  rdx, cl
    shl  rdx, 7
    mov  [r15 + rdx + 11016], r9      // the carry left at the end of the segment
    cmp  rax, r14
    je   .Lcrtv_rp_next
    xor  r9d, r9d                       // the next segment starts clean
.Lcrtv_rp_next:
    inc  r13
    cmp  r13, r14
    jb   .Lcrtv_rp_v
    mov  [r15 + 16304], r9

.Lcrtv_pack:
    mov  rcx, [r15 + 16416]
    lea  rdi, [r15 + 8192]
    vpxorq zmm0, zmm0, zmm0
.Lcrtv_fz:
    vmovdqa64 [rdi], zmm0
    add  rdi, 64
    dec  rcx
    jnz  .Lcrtv_fz
    mov  r10, [r15 + 16392]
    mov  rbx, [r15 + 16240]
    mov  rcx, [r15 + 16248]
    mov  rdx, [r15 + 16256]
    mov  rsi, [r15 + 16264]
    mov  r9,  [r15 + 16272]
    mov  r11, [r15 + 16280]
    mov  r12, [r15 + 16288]
    vmovq xmm6,  qword ptr [r15 + 16016]
    vmovq xmm7,  qword ptr [r15 + 16128]
    vmovq xmm8,  qword ptr [r15 + 16032]
    vmovq xmm9,  qword ptr [r15 + 16144]
    vmovq xmm10, qword ptr [r15 + 16048]
    vmovq xmm11, qword ptr [r15 + 16160]
    vmovq xmm12, qword ptr [r15 + 16064]
    vmovq xmm13, qword ptr [r15 + 16176]
    vmovq xmm14, qword ptr [r15 + 16080]
    vmovq xmm15, qword ptr [r15 + 16192]
    vmovq xmm16, qword ptr [r15 + 16096]
    vmovq xmm17, qword ptr [r15 + 16208]
    vmovq xmm20, qword ptr [r15 + 16112]
    vmovq xmm23, qword ptr [r15 + 16224]
    mov  rax, r15
    xor  r13d, r13d                     // plane of the digits
.p2align 6
.Lcrtv_pk_plane:
    vmovdqa64 zmm0, [rax + 0]
    vmovdqa64 zmm1, [rax + 1024]
    vmovdqa64 zmm2, [rax + 2048]
    vmovdqa64 zmm3, [rax + 3072]
    vpxorq zmm4,  zmm4,  zmm4
    vpxorq zmm5,  zmm5,  zmm5
    vpxorq zmm27, zmm27, zmm27
    vpxorq zmm28, zmm28, zmm28
    cmp  r14, 4
    jbe  .Lcrtv_pk_tr
    vmovdqa64 zmm4,  [rax + 4096]
    vmovdqa64 zmm5,  [rax + 5120]
    vmovdqa64 zmm27, [rax + 6144]
    vmovdqa64 zmm28, [rax + 7168]
.Lcrtv_pk_tr:
    vpunpcklqdq zmm29, zmm0,  zmm1
    vpunpckhqdq zmm30, zmm0,  zmm1
    vpunpcklqdq zmm0,  zmm2,  zmm3
    vpunpckhqdq zmm1,  zmm2,  zmm3
    vpunpcklqdq zmm2,  zmm4,  zmm5
    vpunpckhqdq zmm3,  zmm4,  zmm5
    vpunpcklqdq zmm4,  zmm27, zmm28
    vpunpckhqdq zmm5,  zmm27, zmm28
    vshufi64x2  zmm27, zmm29, zmm0, 0x88
    vshufi64x2  zmm28, zmm29, zmm0, 0xDD
    vshufi64x2  zmm29, zmm30, zmm1, 0x88
    vshufi64x2  zmm30, zmm30, zmm1, 0xDD
    vshufi64x2  zmm0,  zmm2,  zmm4, 0x88
    vshufi64x2  zmm1,  zmm2,  zmm4, 0xDD
    vshufi64x2  zmm2,  zmm3,  zmm5, 0x88
    vshufi64x2  zmm3,  zmm3,  zmm5, 0xDD
    // column p holds, in lane L, coefficient p of vector L: it lands p*b bits into the field.
    // Emit in bit-reversed column order (0, 4, 2, 6, 1, 5, 3, 7) so adjacent columns sharing a
    // 64-byte stack word are separated by 3..5 columns, avoiding store-to-load forwarding stalls.
    vshufi64x2 zmm4, zmm27, zmm0, 0x88
    vporq      zmm18, zmm4, [rax + 8192]
    vmovdqa64  [rax + 8192], zmm18
    vshufi64x2 zmm4, zmm27, zmm0, 0xDD
    vpsllq     zmm18, zmm4, xmm12
    vpsrlq     zmm19, zmm4, xmm13
    vporq      zmm18, zmm18, [rax + rsi + 8192]
    vporq      zmm19, zmm19, [rax + rsi + 8256]
    vmovdqa64  [rax + rsi + 8192], zmm18
    vmovdqa64  [rax + rsi + 8256], zmm19
    vshufi64x2 zmm4, zmm28, zmm1, 0x88
    vpsllq     zmm18, zmm4, xmm8
    vpsrlq     zmm19, zmm4, xmm9
    vporq      zmm18, zmm18, [rax + rcx + 8192]
    vporq      zmm19, zmm19, [rax + rcx + 8256]
    vmovdqa64  [rax + rcx + 8192], zmm18
    vmovdqa64  [rax + rcx + 8256], zmm19
    vshufi64x2 zmm4, zmm28, zmm1, 0xDD
    vpsllq     zmm18, zmm4, xmm16
    vpsrlq     zmm19, zmm4, xmm17
    vporq      zmm18, zmm18, [rax + r11 + 8192]
    vporq      zmm19, zmm19, [rax + r11 + 8256]
    vmovdqa64  [rax + r11 + 8192], zmm18
    vmovdqa64  [rax + r11 + 8256], zmm19
    vshufi64x2 zmm4, zmm29, zmm2, 0x88
    vpsllq     zmm18, zmm4, xmm6
    vpsrlq     zmm19, zmm4, xmm7
    vporq      zmm18, zmm18, [rax + rbx + 8192]
    vporq      zmm19, zmm19, [rax + rbx + 8256]
    vmovdqa64  [rax + rbx + 8192], zmm18
    vmovdqa64  [rax + rbx + 8256], zmm19
    vshufi64x2 zmm4, zmm29, zmm2, 0xDD
    vpsllq     zmm18, zmm4, xmm14
    vpsrlq     zmm19, zmm4, xmm15
    vporq      zmm18, zmm18, [rax + r9 + 8192]
    vporq      zmm19, zmm19, [rax + r9 + 8256]
    vmovdqa64  [rax + r9 + 8192], zmm18
    vmovdqa64  [rax + r9 + 8256], zmm19
    vshufi64x2 zmm4, zmm30, zmm3, 0x88
    vpsllq     zmm18, zmm4, xmm10
    vpsrlq     zmm19, zmm4, xmm11
    vporq      zmm18, zmm18, [rax + rdx + 8192]
    vporq      zmm19, zmm19, [rax + rdx + 8256]
    vmovdqa64  [rax + rdx + 8192], zmm18
    vmovdqa64  [rax + rdx + 8256], zmm19
    vshufi64x2 zmm4, zmm30, zmm3, 0xDD
    vpsllq     zmm18, zmm4, xmm20
    vpsrlq     zmm19, zmm4, xmm23
    vporq      zmm18, zmm18, [rax + r12 + 8192]
    vporq      zmm19, zmm19, [rax + r12 + 8256]
    vmovdqa64  [rax + r12 + 8192], zmm18
    vmovdqa64  [rax + r12 + 8256], zmm19
    add  rax, 64
    inc  r13
    cmp  r13, [r15 + 16376]
    jb   .Lcrtv_pk_plane

    // The field planes hold, per lane, b bytes of output in a row. Transpose them eight planes
    // at a time and store 64 bytes per lane, the last group cut to the bytes that are left.
    mov  rax, [r15 + 16336]
    kmovq k1, rax
    lea  rsi, [r15 + 8192]
    xor  edi, edi                       // 64 * group
    xor  r13d, r13d
.Lcrtv_cp_group:
    vmovdqa64 zmm0,  [rsi + 0]
    vmovdqa64 zmm1,  [rsi + 64]
    vmovdqa64 zmm2,  [rsi + 128]
    vmovdqa64 zmm3,  [rsi + 192]
    vmovdqa64 zmm4,  [rsi + 256]
    vmovdqa64 zmm5,  [rsi + 320]
    vmovdqa64 zmm27, [rsi + 384]
    vmovdqa64 zmm28, [rsi + 448]
    vpunpcklqdq zmm29, zmm0,  zmm1
    vpunpckhqdq zmm30, zmm0,  zmm1
    vpunpcklqdq zmm0,  zmm2,  zmm3
    vpunpckhqdq zmm1,  zmm2,  zmm3
    vpunpcklqdq zmm2,  zmm4,  zmm5
    vpunpckhqdq zmm3,  zmm4,  zmm5
    vpunpcklqdq zmm4,  zmm27, zmm28
    vpunpckhqdq zmm5,  zmm27, zmm28
    vshufi64x2  zmm27, zmm29, zmm0, 0x88
    vshufi64x2  zmm28, zmm29, zmm0, 0xDD
    vshufi64x2  zmm29, zmm30, zmm1, 0x88
    vshufi64x2  zmm30, zmm30, zmm1, 0xDD
    vshufi64x2  zmm0,  zmm2,  zmm4, 0x88
    vshufi64x2  zmm1,  zmm2,  zmm4, 0xDD
    vshufi64x2  zmm2,  zmm3,  zmm5, 0x88
    vshufi64x2  zmm3,  zmm3,  zmm5, 0xDD
    cmp  r13, r8
    jae  .Lcrtv_cp_part
    vshufi64x2 zmm4, zmm27, zmm0, 0x88
    mov  rdx, [r15 + 15872]
    vmovdqu64 [rdx + rdi], zmm4
    vshufi64x2 zmm4, zmm29, zmm2, 0x88
    mov  rdx, [r15 + 15880]
    vmovdqu64 [rdx + rdi], zmm4
    vshufi64x2 zmm4, zmm28, zmm1, 0x88
    mov  rdx, [r15 + 15888]
    vmovdqu64 [rdx + rdi], zmm4
    vshufi64x2 zmm4, zmm30, zmm3, 0x88
    mov  rdx, [r15 + 15896]
    vmovdqu64 [rdx + rdi], zmm4
    cmp  r14, 4
    jbe  .Lcrtv_cp_next
    vshufi64x2 zmm4, zmm27, zmm0, 0xDD
    mov  rdx, [r15 + 15904]
    vmovdqu64 [rdx + rdi], zmm4
    vshufi64x2 zmm4, zmm29, zmm2, 0xDD
    mov  rdx, [r15 + 15912]
    vmovdqu64 [rdx + rdi], zmm4
    vshufi64x2 zmm4, zmm28, zmm1, 0xDD
    mov  rdx, [r15 + 15920]
    vmovdqu64 [rdx + rdi], zmm4
    vshufi64x2 zmm4, zmm30, zmm3, 0xDD
    mov  rdx, [r15 + 15928]
    vmovdqu64 [rdx + rdi], zmm4
    jmp  .Lcrtv_cp_next
.Lcrtv_cp_part:
    vshufi64x2 zmm4, zmm27, zmm0, 0x88
    mov  rdx, [r15 + 15872]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    vshufi64x2 zmm4, zmm29, zmm2, 0x88
    mov  rdx, [r15 + 15880]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    vshufi64x2 zmm4, zmm28, zmm1, 0x88
    mov  rdx, [r15 + 15888]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    vshufi64x2 zmm4, zmm30, zmm3, 0x88
    mov  rdx, [r15 + 15896]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    cmp  r14, 4
    jbe  .Lcrtv_cp_next
    vshufi64x2 zmm4, zmm27, zmm0, 0xDD
    mov  rdx, [r15 + 15904]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    vshufi64x2 zmm4, zmm29, zmm2, 0xDD
    mov  rdx, [r15 + 15912]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    vshufi64x2 zmm4, zmm28, zmm1, 0xDD
    mov  rdx, [r15 + 15920]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
    vshufi64x2 zmm4, zmm30, zmm3, 0xDD
    mov  rdx, [r15 + 15928]
    vmovdqu8 [rdx + rdi] {k1}, zmm4
.Lcrtv_cp_next:
    add  rdi, 64
    add  rsi, 512
    inc  r13
    cmp  r13, [r15 + 16376]
    jb   .Lcrtv_cp_group

    mov  qword ptr [r15 + 16296], 0
    cmp  qword ptr [r15 + 16432], 0
    jne  .Lcrtd_after_emit
    mov  rax, r10
    imul rax, r14
    add  [r15 + 16312], rax            // b bytes per lane were written
    cmp  qword ptr [r15 + 16408], 0
    je   .Lcrt_batch_loop_go

    // One stream, all digits out: its carry, then the stream as the old emit leaves it (the
    // word in progress and its bit count) for the common end of the kernel.
.Lcrtv_finish:
    mov  r15, [rsp + 1936]
    mov  r8,  [r15 + 16320]
    lea  r10, [r15 + 10944]
    lea  rdi, [r15 + 10816]
    xor  eax, eax
    mov  ecx, 16
.Lcrtv_cz_s:
    mov  [rdi + 8*rcx - 8], rax
    dec  ecx
    jnz  .Lcrtv_cz_s
    xor  ecx, ecx
.Lcrtv_cb_s:
    mov  rax, [r10 + 8*rcx]             // B of the last coefficient
    mov  [rdi + 8*rcx], rax
    inc  rcx
    cmp  rcx, r8
    jbe  .Lcrtv_cb_s
    mov  rax, [r10 + 32]                // + C of the coefficient before the last
    mov  rdx, [r10 + 40]
    add  [rdi + 0],  rax
    adc  [rdi + 8],  rdx
    adc  qword ptr [rdi + 16], 0
    adc  qword ptr [rdi + 24], 0
    adc  qword ptr [rdi + 32], 0
    adc  qword ptr [rdi + 40], 0
    adc  qword ptr [rdi + 48], 0
    mov  rax, [r10 + 64]                // + E of the last + the pending carry
    add  rax, [r10 + 72]
    add  [rdi + 0],  rax
    adc  qword ptr [rdi + 8],  0
    adc  qword ptr [rdi + 16], 0
    adc  qword ptr [rdi + 24], 0
    adc  qword ptr [rdi + 32], 0
    adc  qword ptr [rdi + 40], 0
    adc  qword ptr [rdi + 48], 0
    mov  rax, [r10 + 48]                // + (C of the last) << b
    mov  rdx, [r10 + 56]
    mov  rcx, [r15 + 16328]
    xor  r9d, r9d
    test rcx, rcx
    jz   .Lcrtv_cs_s
    shld r9,  rdx, cl
    shld rdx, rax, cl
    shl  rax, cl
.Lcrtv_cs_s:
    lea  rsi, [rdi + 8*r8]
    add  [rsi + 0],  rax
    adc  [rsi + 8],  rdx
    adc  [rsi + 16], r9
    adc  qword ptr [rsi + 24], 0
    adc  qword ptr [rsi + 32], 0
    mov  rcx, [rsp + 1848]              // k_words
    xor  eax, eax
.Lcrtv_fin_c:
    mov  rdx, [rdi + 8*rax]
    mov  [rsp + 1152 + 8*rax], rdx
    inc  rax
    cmp  rax, rcx
    jb   .Lcrtv_fin_c
    mov  rax, [rsp + 1816]
    imul rax, [r15 + 16392]
    mov  rcx, rax
    and  ecx, 63
    shr  rax, 6
    mov  rdx, [rsp + 1632]
    lea  rdx, [rdx + 8*rax]
    xor  eax, eax
    test ecx, ecx
    jz   .Lcrtv_fin_acc
    mov  rax, [rdx]
    bzhi rax, rax, rcx
.Lcrtv_fin_acc:
    mov  [rsp + 1896], rdx
    mov  [rsp + 1904], rax
    mov  [rsp + 1912], rcx
    mov  qword ptr [rsp + 1944], 0
    jmp  .Lcrt_batches_done_go

.Lcrt_batches_done:
    cmp  qword ptr [rsp + 1944], 0
    je   .Lcrt_batches_done_go
    mov  rax, [rsp + 1936]
    cmp  qword ptr [rax + 16296], 0
    je   .Lcrtv_finish
    mov  qword ptr [rax + 16408], 1
    jmp  .Lcrtv_emit
.Lcrt_batches_done_go:
    mov  rax, [rsp + 1888]
    or   rax, [rsp + 2496]
    or   rax, [rsp + 2536]
    jz   .Lcrt_after_fast_finalize

    mov  rax, [rsp + 1816]              // count
    imul rax, [rsp + 1824]              // count * b
    mov  [rsp + 1672], rax              // bit_pos

    mov  rdx, [rsp + 1896]              // out_cur
    mov  rdi, [rsp + 1632]              // out_limbs
    mov  rcx, [rsp + 1832]              // out_len
    lea  r8,  [rdi + 8*rcx]             // out_end
    cmp  qword ptr [rsp + 1912], 0      // acc_bits == 0 ?
    je   .Lcrt_fast_zero_rem
    cmp  rdx, r8
    jae  .Lcrt_after_fast_finalize
    mov  rax, [rsp + 1904]              // acc_word
    mov  [rdx], rax
    add  rdx, 8

.Lcrt_fast_zero_rem:
    mov  rcx, r8
    sub  rcx, rdx
    jbe  .Lcrt_after_fast_finalize
    shr  rcx, 3                         // rem_limbs
    vpxorq zmm0, zmm0, zmm0
    cmp  rcx, 8
    jb   .Lcrt_fast_z1_check
.Lcrt_fast_z8:
    vmovdqu64 [rdx], zmm0
    add  rdx, 64
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lcrt_fast_z8
.Lcrt_fast_z1_check:
    test rcx, rcx
    jz   .Lcrt_after_fast_finalize
    xor  eax, eax
.Lcrt_fast_z1:
    mov  [rdx], rax
    add  rdx, 8
    dec  rcx
    jnz  .Lcrt_fast_z1

.Lcrt_after_fast_finalize:
    mov  rdx, [rsp + 1648]              // cfg
    mov  r13, [rdx + 80]                // k_words
    mov  r12, [rdx + 24]                // out_len
    mov  rax, [rdx + 88]                // carry_limbs
    test rax, rax
    jz   .Lcrt_check_wrap

    // Write out carry[0 .. k_words] to carry_limbs
    xor  ecx, ecx
.Lcrt_out_carry:
    mov  rbx, [rsp + 1152 + 8*rcx]
    mov  [rax + 8*rcx], rbx
    inc  rcx
    cmp  rcx, r13
    jb   .Lcrt_out_carry
    jmp  .Lcrt_compute_w0

.Lcrt_check_wrap:
    mov  rax, [rdx + 40]                // wrap_cyclic
    test rax, rax
    jz   .Lcrt_flush_pos_carry

    // fold_cyclic_carry(out_limbs, out_len, total_bits = bit_pos, carry)
    test r12, r12
    jz   .Lcrt_compute_w0
    mov  r10, [rsp + 1672]              // total_bits = bit_pos
    test r10, r10
    jz   .Lcrt_compute_w0

    mov  rax, [rsp + 1152 + 8*r13 - 8]
    test rax, rax
    sets r15b                           // r15b = 1 if neg else 0
    movzx r15d, r15b

    // Copy carry -> mag (and negate if neg), checking if all zero
    xor  ecx, ecx
    xor  eax, eax                       // borrow = 0
    xor  r8d, r8d                       // nonzero_or = 0
.Lcrt_mag_loop:
    mov  rbx, [rsp + 1152 + 8*rcx]
    test r15d, r15d
    jz   .Lcrt_mag_store
    bt   eax, 0
    mov  r9,  0
    sbb  r9,  rbx
    setc al
    mov  rbx, r9
.Lcrt_mag_store:
    mov  [rsp + 1472 + 8*rcx], rbx
    or   r8,  rbx
    inc  rcx
    cmp  rcx, r13
    jb   .Lcrt_mag_loop

    test r8,  r8
    jz   .Lcrt_compute_w0

    // top_limb = (total_bits - 1) >> 6; top_bits = total_bits - top_limb * 64
    lea  r14, [r10 - 1]
    shr  r14, 6                         // top_limb
    mov  rax, r14
    shl  rax, 6
    mov  r11, r10
    sub  r11, rax                       // top_bits (1..64)
    mov  rbx, -1
    cmp  r11, 64
    je   .Lcrt_got_topmask
    bzhi rbx, rbx, r11
.Lcrt_got_topmask:
    // rbx = top_mask; r9 = limit_limb = min(top_limb, out_len - 1)
    lea  r9,  [r12 - 1]
    cmp  r14, r9
    cmovb r9, r14
    mov  rdi, [rsp + 1632]              // out_limbs

    test r15d, r15d
    jnz  .Lcrt_fold_neg

    // Positive cyclic fold
    xor  eax, eax                       // c = 0
    xor  ecx, ecx                       // i = 0
.Lcrt_fold_pos_loop:
    xor  edx, edx
    cmp  rcx, r13
    jae  .Lcrt_fp_got_add
    mov  rdx, [rsp + 1472 + 8*rcx]
.Lcrt_fp_got_add:
    mov  rsi, [rdi + 8*rcx]
    xor  r8d, r8d
    add  rsi, rdx
    adc  r8,  0
    add  rsi, rax
    adc  r8,  0                         // r8 = c1 + c2
    cmp  rcx, r14                       // i == top_limb ?
    jne  .Lcrt_fp_not_top
    mov  rdx, rsi
    and  rdx, rbx
    mov  [rdi + 8*rcx], rdx
    mov  rax, r8
    cmp  r11, 64
    je   .Lcrt_fp_next
    shrx rsi, rsi, r11
    mov  edx, 64
    sub  edx, r11d
    shlx rax, r8, rdx
    add  rax, rsi
    jmp  .Lcrt_fp_next
.Lcrt_fp_not_top:
    mov  [rdi + 8*rcx], rsi
    mov  rax, r8
.Lcrt_fp_next:
    inc  rcx
    cmp  rcx, r9
    jbe  .Lcrt_fold_pos_loop

.Lcrt_fp_while_c:
    test rax, rax
    jz   .Lcrt_canonicalize
    mov  rdx, rax                       // cc = c
    xor  eax, eax                       // c = 0
    xor  ecx, ecx                       // i = 0
.Lcrt_fp_prop:
    mov  rsi, [rdi + 8*rcx]
    xor  r8d, r8d
    add  rsi, rdx
    adc  r8,  0                         // ov
    cmp  rcx, r14
    jne  .Lcrt_fp_prop_nottop
    mov  rax, r8
    cmp  r11, 64
    je   .Lcrt_fp_prop_mask
    shrx rax, rsi, r11
.Lcrt_fp_prop_mask:
    and  rsi, rbx
    mov  [rdi + 8*rcx], rsi
    jmp  .Lcrt_fp_prop_next
.Lcrt_fp_prop_nottop:
    mov  [rdi + 8*rcx], rsi
    mov  rdx, r8
    test rdx, rdx
    jz   .Lcrt_fp_while_c
.Lcrt_fp_prop_next:
    inc  rcx
    cmp  rcx, r9
    jbe  .Lcrt_fp_prop
    jmp  .Lcrt_fp_while_c

    // Negative cyclic fold
.Lcrt_fold_neg:
    xor  eax, eax                       // b = 0
    xor  ecx, ecx                       // i = 0
.Lcrt_fold_neg_loop:
    xor  edx, edx
    cmp  rcx, r13
    jae  .Lcrt_fn_got_sub
    mov  rdx, [rsp + 1472 + 8*rcx]
.Lcrt_fn_got_sub:
    mov  rsi, [rdi + 8*rcx]
    xor  r8d, r8d
    sub  rsi, rdx
    adc  r8,  0
    sub  rsi, rax
    adc  r8,  0                         // r8 = b1 + b2
    cmp  rcx, r14
    jne  .Lcrt_fn_not_top
    mov  rdx, rsi
    and  rdx, rbx
    mov  [rdi + 8*rcx], rdx
    xor  eax, eax
    test r8,  r8
    jnz  .Lcrt_fn_set_b1
    cmp  r11, 64
    je   .Lcrt_fn_next
    shrx rsi, rsi, r11
    test rsi, rsi
    jz   .Lcrt_fn_next
.Lcrt_fn_set_b1:
    mov  eax, 1
    jmp  .Lcrt_fn_next
.Lcrt_fn_not_top:
    mov  [rdi + 8*rcx], rsi
    mov  rax, r8
.Lcrt_fn_next:
    inc  rcx
    cmp  rcx, r9
    jbe  .Lcrt_fold_neg_loop

    test rax, rax
    jz   .Lcrt_canonicalize
    mov  edx, 1                         // bb = 1
    xor  ecx, ecx
.Lcrt_fn_sub1:
    mov  rsi, [rdi + 8*rcx]
    xor  r8d, r8d
    sub  rsi, rdx
    adc  r8,  0
    cmp  rcx, r14
    jne  .Lcrt_fn_sub1_store
    and  rsi, rbx
.Lcrt_fn_sub1_store:
    mov  [rdi + 8*rcx], rsi
    mov  rdx, r8
    test rdx, rdx
    jz   .Lcrt_canonicalize
    inc  rcx
    cmp  rcx, r9
    jbe  .Lcrt_fn_sub1

.Lcrt_canonicalize:
    cmp  r14, r12
    jae  .Lcrt_compute_w0
    xor  ecx, ecx
.Lcrt_canon_check:
    mov  rax, -1
    cmp  rcx, r14
    cmove rax, rbx                      // top_mask on top_limb else u64::MAX
    cmp  [rdi + 8*rcx], rax
    jne  .Lcrt_compute_w0
    inc  rcx
    cmp  rcx, r14
    jbe  .Lcrt_canon_check
    xor  ecx, ecx
    xor  eax, eax
.Lcrt_canon_zero:
    mov  [rdi + 8*rcx], rax
    inc  rcx
    cmp  rcx, r14
    jbe  .Lcrt_canon_zero
    jmp  .Lcrt_compute_w0

.Lcrt_flush_pos_carry:
    // Flush positive carry into remaining bits of out_limbs above bit_pos
    mov  r10, [rsp + 1672]              // bit_pos
    mov  rax, r12
    shl  rax, 6                         // out_len * 64
    cmp  r10, rax
    jae  .Lcrt_compute_w0
    sub  rax, r10                       // out_len * 64 - bit_pos
    mov  rcx, r13
    shl  rcx, 6                         // k_words * 64
    cmp  rax, rcx
    cmova rax, rcx                      // width = min(out_len*64 - bit_pos, k_words*64)
    mov  r15, rax                       // width
    mov  r9,  [rsp + 1632]              // out_limbs
    xor  edi, edi                       // written = 0
.Lcrt_flush_wb:
    cmp  rdi, r15
    jae  .Lcrt_compute_w0
    lea  rax, [r10 + rdi]
    mov  rbx, rax
    shr  rbx, 6
    cmp  rbx, r12
    jae  .Lcrt_compute_w0
    and  eax, 63
    mov  ecx, 64
    sub  ecx, eax
    mov  r11, r15
    sub  r11, rdi
    cmp  r11, rcx
    cmova r11, rcx

    mov  rcx, rdi
    shr  rcx, 6
    mov  edx, edi
    and  edx, 63
    shrx rsi, [rsp + 1152 + 8*rcx], rdx
    lea  r8,  [rdx + r11]
    cmp  r8,  64
    jbe  .Lcrt_fwb_mask
    lea  r8,  [rcx + 1]
    cmp  r8,  r13
    jae  .Lcrt_fwb_mask
    neg  edx
    add  edx, 64
    shlx r8,  [rsp + 1152 + 8*rcx + 8], rdx
    or   rsi, r8
.Lcrt_fwb_mask:
    cmp  r11, 64
    jae  .Lcrt_fwb_or
    bzhi rsi, rsi, r11
.Lcrt_fwb_or:
    shlx rsi, rsi, rax
    or   [r9 + 8*rbx], rsi
    add  rdi, r11
    jmp  .Lcrt_flush_wb

.Lcrt_compute_w0:
    mov  r12, [rsp + 1632]              // limbs = out_limbs
    mov  r13, [rsp + 1832]              // n = out_len
    mov  r9,  0x1FFFFFFFFFFFFFFF        // MOD_W0 = 2^61 - 1
    mov  r10, 0x03FFFFFFFFFFFFFF        // (1 << 58) - 1
    xor  eax, eax                       // w0 = 0
    test r13, r13
    jz   .Lcrt_w0_done

    mov  rcx, r13
    and  rcx, 7
    mov  rbx, r13
    and  rbx, -8                        // vec_n = n & !7
    jz   .Lcrt_w0_peel_only
    test rcx, rcx
    jz   .Lcrt_w0_vec_init

.Lcrt_w0_peel_only:
    mov  r8,  r13
.Lcrt_w0_peel_loop:
    cmp  r8,  rbx
    jbe  .Lcrt_w0_vec_check
    dec  r8
    mov  rdx, [r12 + 8*r8]
    mov  rsi, rdx
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx

    MOD61_SCALAR_STEP
    jmp  .Lcrt_w0_peel_loop

.Lcrt_w0_vec_check:
    test rbx, rbx
    jz   .Lcrt_w0_done

.Lcrt_w0_vec_init:
    vmovq        xmm0, rax
    vpbroadcastq zmm16, r9
    mov  rdx, 0x0000001FFFFFFFFF
    vpbroadcastq zmm17, rdx

    lea  rsi, [r12 + 8*rbx - 64]
    mov  rcx, rbx
    shr  rcx, 3
    test cl,  1
    jz   .Lcrt_w0_vec_pairs
    vmovdqu64 zmm1, [rsi]
    MOD61_VEC_ODD_BODY
    sub  rsi, 64
    dec  rcx
    jz   .Lcrt_w0_vec_done
.Lcrt_w0_vec_pairs:
    vpxorq    zmm18, zmm18, zmm18
    mov  edx, 0x1FFF
    vpbroadcastq zmm19, rdx
.p2align 4
.Lcrt_w0_vec_loop:
    vmovdqu64 zmm4, [rsi]
    vmovdqu64 zmm1, [rsi - 64]
    MOD61_VEC_PAIR_BODY

    sub  rsi, 128
    sub  rcx, 2
    jnz  .Lcrt_w0_vec_loop

    vpandq    zmm2,  zmm18, zmm17
    vpsllq    zmm2,  zmm2,  24
    vpsrlq    zmm18, zmm18, 37
    vpaddq    zmm18, zmm18, zmm2
    vpaddq    zmm0,  zmm0,  zmm18
.Lcrt_w0_vec_done:

    vmovdqa64 [rsp + 0], zmm0
    xor  eax, eax
    mov  ecx, 7
.Lcrt_w0_hfold:
    mov  rsi, [rsp + 8*rcx]
    mov  rdx, rsi
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx

    MOD61_SCALAR_STEP
    sub  ecx, 1
    jnc  .Lcrt_w0_hfold

.Lcrt_w0_done:
    cmp  qword ptr [rsp + 1944], 2
    je   .Lcrtd_after_w0                // the check word of one segment of many
    VEC_LEAVE

// ============================================================================
// 6. Family 4, Movement Kernels (2): Strided & 50-bit Packed Gather/Scatter
// ============================================================================

// [20] gather(tile_dst: rdi, outer_src: rsi, cfg: rdx)
// MoveCfg: rows@0, cols@8, outer_stride_bytes@16, packed@24, use_nt@32
LOCAL_FN supi_k_gather
    VEC_ENTER_FAST
    mov  r8,  [rdx + 0]                 // rows
    mov  r9,  [rdx + 8]                 // cols
    mov  r10, [rdx + 16]                // stride_bytes
    mov  r11, [rdx + 24]                // packed
    mov  r12, [rdx + 32]                // use_nt

    test r8,  r8
    jz   .Lgather_done
    test r9,  r9
    jz   .Lgather_done

    test r11, r11
    jnz  .Lgather_packed

    // Unpacked strided gather (only zmm0..zmm3)
    xor  r13d, r13d                     // r = 0
.Lgather_unp_row:
    mov  rcx, r9                        // cols_rem = cols
    mov  rax, rsi                       // src_row
    test r12, r12
    jz   .Lgather_unp_no_nt_row
    cmp  r9,  64
    ja   .Lgather_unp_nt4_chk
    lea  r11, [r13 + 8]
    cmp  r11, r8
    jae  .Lgather_unp_nt4_chk
    lea  rbx, [rsi + 8*r10]             // 8 rows ahead for narrow strided DRAM/dTLB hiding
    jmp  .Lgather_unp_nt_go
.Lgather_unp_nt4_chk:
    lea  r11, [r13 + 4]
    cmp  r11, r8
    jae  .Lgather_unp_nt1_chk
    lea  rbx, [rsi + 4*r10]             // 4 rows ahead for DRAM/dTLB latency hiding
    jmp  .Lgather_unp_nt_go
.Lgather_unp_nt1_chk:
    lea  r11, [r13 + 1]
    cmp  r11, r8
    jae  .Lgather_unp_no_nt_row
    lea  rbx, [rsi + r10]               // next_row for prefetchnta
.Lgather_unp_nt_go:
    cmp  rcx, 32
    jb   .Lgather_unp_nt_rem8
.p2align 4
.Lgather_unp_nt_vec32:
    prefetchnta [rbx]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 255]
    lea  rbx, [rbx + 256]
    vmovupd zmm0, [rax]
    vmovupd zmm1, [rax + 64]
    vmovupd zmm2, [rax + 128]
    vmovupd zmm3, [rax + 192]
    vmovupd [rdi],       zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rax, 256
    add  rdi, 256
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lgather_unp_nt_vec32

.Lgather_unp_nt_rem8:
    cmp  rcx, 8
    jb   .Lgather_unp_tail
.Lgather_unp_nt_vec8:
    prefetchnta [rbx]
    lea  rbx, [rbx + 64]
    vmovupd zmm0, [rax]
    vmovupd [rdi], zmm0
    lea  rax, [rax + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lgather_unp_nt_vec8
    jmp  .Lgather_unp_tail

.Lgather_unp_no_nt_row:
    cmp  rcx, 32
    jb   .Lgather_unp_rem8
.p2align 4
.Lgather_unp_vec32:
    vmovupd zmm0, [rax]
    vmovupd zmm1, [rax + 64]
    vmovupd zmm2, [rax + 128]
    vmovupd zmm3, [rax + 192]
    vmovupd [rdi],       zmm0
    vmovupd [rdi + 64],  zmm1
    vmovupd [rdi + 128], zmm2
    vmovupd [rdi + 192], zmm3
    add  rax, 256
    add  rdi, 256
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lgather_unp_vec32

.Lgather_unp_rem8:
    cmp  rcx, 8
    jb   .Lgather_unp_tail
.Lgather_unp_vec8:
    vmovupd zmm0, [rax]
    vmovupd [rdi], zmm0
    lea  rax, [rax + 64]
    lea  rdi, [rdi + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lgather_unp_vec8

.Lgather_unp_tail:
    test rcx, rcx
    jz   .Lgather_unp_next_row
    mov  edx, 0xFF
    bzhi edx, edx, ecx
    kmovw k1, edx
    vmovupd zmm0 {k1}{z}, [rax]
    vmovupd [rdi] {k1}, zmm0
    lea  rdi, [rdi + 8*rcx]

.Lgather_unp_next_row:
    add  rsi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lgather_unp_row
    jmp  .Lgather_done

    // Packed 50-bit gather (50 bytes -> 8 f64s via vpermw + vpsrlvq + vcvtuqq2pd)
.macro UNPACK4_DIRECT_STEP g, nt
.if \g == 0
.if \nt != 0
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
.endif
    vmovdqa64  zmm29, [rax + 0]
    vmovdqa64  zmm30, [rax + 64]
    vmovdqa64  zmm31, [rax + 128]
    vmovdqa64  zmm21, [rax + 192]
    vmovdqa64  zmm0,  zmm29
    valignq    zmm1,  zmm30, zmm29, 6
    valignq    zmm2,  zmm31, zmm30, 4
    valignq    zmm3,  zmm21, zmm31, 2
    vmovdqa64  zmm29, zmm21
.elseif \g == 1
.if \nt != 0
    prefetchnta [rbx + 256]
    prefetchnta [rbx + 320]
    prefetchnta [rbx + 384]
.endif
    vmovdqa64  zmm30, [rax + 256]
    vmovdqa64  zmm31, [rax + 320]
    vmovdqa64  zmm21, [rax + 384]
    valignq    zmm0,  zmm30, zmm29, 1
    valignq    zmm1,  zmm30, zmm29, 7
    valignq    zmm2,  zmm31, zmm30, 5
    valignq    zmm3,  zmm21, zmm31, 3
    vmovdqa64  zmm29, zmm21
.elseif \g == 2
.if \nt != 0
    prefetchnta [rbx + 448]
    prefetchnta [rbx + 512]
    prefetchnta [rbx + 576]
.endif
    vmovdqa64  zmm30, [rax + 448]
    vmovdqa64  zmm31, [rax + 512]
    vmovdqa64  zmm21, [rax + 576]
    valignq    zmm0,  zmm30, zmm29, 2
    vmovdqa64  zmm1,  zmm30
    valignq    zmm2,  zmm31, zmm30, 6
    valignq    zmm3,  zmm21, zmm31, 4
    vmovdqa64  zmm29, zmm21
.elseif \g == 3
.if \nt != 0
    prefetchnta [rbx + 640]
    prefetchnta [rbx + 704]
    prefetchnta [rbx + 768]
.endif
    vmovdqa64  zmm30, [rax + 640]
    vmovdqa64  zmm31, [rax + 704]
    vmovdqa64  zmm21, [rax + 768]
    valignq    zmm0,  zmm30, zmm29, 3
    valignq    zmm1,  zmm31, zmm30, 1
    valignq    zmm2,  zmm31, zmm30, 7
    valignq    zmm3,  zmm21, zmm31, 5
    vmovdqa64  zmm29, zmm21
.elseif \g == 4
.if \nt != 0
    prefetchnta [rbx + 832]
    prefetchnta [rbx + 896]
    prefetchnta [rbx + 960]
.endif
    vmovdqa64  zmm30, [rax + 832]
    vmovdqa64  zmm31, [rax + 896]
    vmovdqa64  zmm21, [rax + 960]
    valignq    zmm0,  zmm30, zmm29, 4
    valignq    zmm1,  zmm31, zmm30, 2
    vmovdqa64  zmm2,  zmm31
    valignq    zmm3,  zmm21, zmm31, 6
    vmovdqa64  zmm29, zmm21
.elseif \g == 5
.if \nt != 0
    prefetchnta [rbx + 1024]
    prefetchnta [rbx + 1088]
    prefetchnta [rbx + 1152]
.endif
    vmovdqa64  zmm30, [rax + 1024]
    vmovdqa64  zmm31, [rax + 1088]
    vmovdqa64  zmm21, [rax + 1152]
    valignq    zmm0,  zmm30, zmm29, 5
    valignq    zmm1,  zmm31, zmm30, 3
    valignq    zmm2,  zmm21, zmm31, 1
    valignq    zmm3,  zmm21, zmm31, 7
    vmovdqa64  zmm29, zmm21
.elseif \g == 6
.if \nt != 0
    prefetchnta [rbx + 1216]
    prefetchnta [rbx + 1280]
    prefetchnta [rbx + 1344]
.endif
    vmovdqa64  zmm30, [rax + 1216]
    vmovdqa64  zmm31, [rax + 1280]
    vmovdqa64  zmm21, [rax + 1344]
    valignq    zmm0,  zmm30, zmm29, 6
    valignq    zmm1,  zmm31, zmm30, 4
    valignq    zmm2,  zmm21, zmm31, 2
    vmovdqa64  zmm3,  zmm21
    vmovdqa64  zmm29, zmm21
.else
.if \nt != 0
    prefetchnta [rbx + 1408]
    prefetchnta [rbx + 1472]
    prefetchnta [rbx + 1536]
.endif
    vmovdqa64  zmm30, [rax + 1408]
    vmovdqa64  zmm31, [rax + 1472]
    vmovdqa64  zmm21, [rax + 1536]
    valignq    zmm0,  zmm30, zmm29, 7
    valignq    zmm1,  zmm31, zmm30, 5
    valignq    zmm2,  zmm21, zmm31, 3
    valignq    zmm3,  zmm21, zmm21, 1
.endif
    vpermw     zmm0, zmm4,  zmm0
    vpermw     zmm1, zmm26, zmm1
    vpermw     zmm2, zmm27, zmm2
    vpermw     zmm3, zmm28, zmm3
    vpsrlvq    zmm0, zmm0,  zmm5
    vpsrlvq    zmm1, zmm1,  zmm5
    vpsrlvq    zmm2, zmm2,  zmm5
    vpsrlvq    zmm3, zmm3,  zmm5
    vpandq     zmm0, zmm0,  zmm16
    vpandq     zmm1, zmm1,  zmm16
    vpandq     zmm2, zmm2,  zmm16
    vpandq     zmm3, zmm3,  zmm16
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vcvtuqq2pd zmm2, zmm2
    vcvtuqq2pd zmm3, zmm3
    vmovupd    [rdi + 256 * \g + 0],   zmm0
    vmovupd    [rdi + 256 * \g + 64],  zmm1
    vmovupd    [rdi + 256 * \g + 128], zmm2
    vmovupd    [rdi + 256 * \g + 192], zmm3
.endm

.Lgather_packed:
    vmovdqa64 zmm4, [rip + .Lconst_unpack50_permw]
    vmovdqa64 zmm5, [rip + .Lconst_pack50_shifts]
    mov  rax, 0x0003FFFFFFFFFFFF
    vpbroadcastq zmm16, rax             // 50-bit mask (volatile zmm16)
    mov  eax, 0x01FFFFFF                // 25 16-bit words = 50 bytes
    kmovd k2, eax

    shr  r9,  3                         // blocks = cols / 8
    cmp  r9,  32
    jb   .Lgather_pk_rows_start
    test r9,  31
    jnz  .Lgather_pk_rows_start
    test sil, 63
    jnz  .Lgather_pk_rows_start
    cmp  r8,  1
    je   .Lgather_pk_direct32_entry
    test r10b, 63
    jnz  .Lgather_pk_rows_start

.Lgather_pk_direct32_entry:
    vmovdqa64 zmm26, [rip + .Lconst_unpack50_permw1]
    vmovdqa64 zmm27, [rip + .Lconst_unpack50_permw2]
    vmovdqa64 zmm28, [rip + .Lconst_unpack50_permw3]
    xor  r13d, r13d
    test r12, r12
    jnz  .Lgather_pk_direct32_nt_row
.p2align 4
.Lgather_pk_direct32_row:
    mov  rax, rsi
    mov  rcx, r9
.p2align 4
.Lgather_pk_direct32_blk:
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7
        UNPACK4_DIRECT_STEP \g, 0
    .endr
    add  rax, 1600
    add  rdi, 2048
    sub  rcx, 32
    jnz  .Lgather_pk_direct32_blk
    add  rsi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lgather_pk_direct32_row
    jmp  .Lgather_done

.p2align 4
.Lgather_pk_direct32_nt_row:
    mov  rax, rsi
    mov  rcx, r9
    cmp  r9,  32
    ja   .Lgather_pk_direct32_nt_wide_chk
    lea  r11, [r13 + 4]
    cmp  r11, r8
    jb   .Lgather_pk_direct32_nt_pf4
    lea  r11, [r13 + 1]
    cmp  r11, r8
    jae  .Lgather_pk_direct32_nt_last
    lea  rbx, [rsi + r10]
    jmp  .Lgather_pk_direct32_nt_xrow_blk
.Lgather_pk_direct32_nt_pf4:
    lea  rbx, [rsi + 4*r10]
    jmp  .Lgather_pk_direct32_nt_xrow_blk
.Lgather_pk_direct32_nt_wide_chk:
    lea  r11, [r13 + 1]
    cmp  r11, r8
    jae  .Lgather_pk_direct32_nt_lastrow
    lea  rbx, [rsi + r10]
.p2align 4
.Lgather_pk_direct32_nt_xrow_blk:
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7
        UNPACK4_DIRECT_STEP \g, 1
    .endr
    add  rax, 1600
    add  rbx, 1600
    add  rdi, 2048
    sub  rcx, 32
    jnz  .Lgather_pk_direct32_nt_xrow_blk
    add  rsi, r10
    inc  r13
    jmp  .Lgather_pk_direct32_nt_row

.Lgather_pk_direct32_nt_lastrow:
    cmp  rcx, 64
    jb   .Lgather_pk_direct32_nt_last
    lea  rbx, [rax + 1600]
.p2align 4
.Lgather_pk_direct32_nt_blk:
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7
        UNPACK4_DIRECT_STEP \g, 1
    .endr
    add  rax, 1600
    add  rbx, 1600
    add  rdi, 2048
    sub  rcx, 32
    cmp  rcx, 64
    jae  .Lgather_pk_direct32_nt_blk
.Lgather_pk_direct32_nt_last:
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7
        UNPACK4_DIRECT_STEP \g, 0
    .endr
    add  rdi, 2048
    jmp  .Lgather_done

.Lgather_pk_rows_start:
    cmp  r9,  2
    je   .Lgather_pk_fast2_entry
    cmp  r9,  4
    je   .Lgather_pk_fast4_entry
    cmp  r9,  8
    je   .Lgather_pk_fast8_entry
    xor  r13d, r13d                     // r = 0
    jmp  .Lgather_pk_row

.Lgather_pk_fast2_entry:
    test r12, r12
    jz   .Lgather_pk_fast2_row2_chk
    cmp  r8,  10
    jb   .Lgather_pk_fast2_row2_chk
    lea  rcx, [r8 - 8]
    and  rcx, -2
    sub  r8,  rcx
    lea  rbx, [rsi + 8*r10]
.p2align 4
.Lgather_pk_fast2_nt8_row2:
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 99]
    add  rbx, r10
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 99]
    add  rbx, r10
    lea  rax, [rsi + r10]
    vmovdqu64  zmm0, [rsi + 0]
    vmovdqu16  zmm1 {k2}{z}, [rsi + 50]
    vmovdqu64  zmm2, [rax + 0]
    vmovdqu16  zmm3 {k2}{z}, [rax + 50]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi + 0],   zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    lea  rsi, [rax + r10]
    add  rdi, 256
    sub  rcx, 2
    jnz  .Lgather_pk_fast2_nt8_row2
.Lgather_pk_fast2_row2_chk:
    cmp  r8,  2
    jb   .Lgather_pk_fast2_tail
.p2align 4
.Lgather_pk_fast2_row2:
    lea  rax, [rsi + r10]
    vmovdqu64  zmm0, [rsi + 0]
    vmovdqu16  zmm1 {k2}{z}, [rsi + 50]
    vmovdqu64  zmm2, [rax + 0]
    vmovdqu16  zmm3 {k2}{z}, [rax + 50]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi + 0],   zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    lea  rsi, [rax + r10]
    add  rdi, 256
    sub  r8,  2
    cmp  r8,  2
    jae  .Lgather_pk_fast2_row2
.Lgather_pk_fast2_tail:
    test r8,  r8
    jz   .Lgather_done
    vmovdqu64  zmm0, [rsi + 0]
    vmovdqu16  zmm1 {k2}{z}, [rsi + 50]
    vpermw     zmm0, zmm4, zmm0
    vpermw     zmm1, zmm4, zmm1
    vpsrlvq    zmm0, zmm0, zmm5
    vpsrlvq    zmm1, zmm1, zmm5
    vpandq     zmm0, zmm0, zmm16
    vpandq     zmm1, zmm1, zmm16
    vcvtuqq2pd zmm0, zmm0
    vcvtuqq2pd zmm1, zmm1
    vmovupd    [rdi + 0],  zmm0
    vmovupd    [rdi + 64], zmm1
    jmp  .Lgather_done

.Lgather_pk_fast4_entry:
    test r12, r12
    jz   .Lgather_pk_fast4_row
    cmp  r8,  8
    jbe  .Lgather_pk_fast4_nt1_chk
    lea  rcx, [r8 - 8]
    mov  r8d, 8
    lea  rbx, [rsi + 8*r10]
.p2align 4
.Lgather_pk_fast4_nt8_row:
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 199]
    vmovdqu64  zmm0, [rsi + 0]
    vmovdqu64  zmm1, [rsi + 50]
    vmovdqu64  zmm2, [rsi + 100]
    vmovdqu16  zmm3 {k2}{z}, [rsi + 150]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi + 0],   zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    add  rsi, r10
    add  rbx, r10
    add  rdi, 256
    dec  rcx
    jnz  .Lgather_pk_fast4_nt8_row
.Lgather_pk_fast4_nt1_chk:
    cmp  r8,  1
    jbe  .Lgather_pk_fast4_row
    lea  rcx, [r8 - 1]
    mov  r8d, 1
    lea  rbx, [rsi + r10]
.p2align 4
.Lgather_pk_fast4_nt1_row:
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 199]
    vmovdqu64  zmm0, [rsi + 0]
    vmovdqu64  zmm1, [rsi + 50]
    vmovdqu64  zmm2, [rsi + 100]
    vmovdqu16  zmm3 {k2}{z}, [rsi + 150]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi + 0],   zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    add  rsi, r10
    add  rbx, r10
    add  rdi, 256
    dec  rcx
    jnz  .Lgather_pk_fast4_nt1_row
.p2align 4
.Lgather_pk_fast4_row:
    vmovdqu64  zmm0, [rsi + 0]
    vmovdqu64  zmm1, [rsi + 50]
    vmovdqu64  zmm2, [rsi + 100]
    vmovdqu16  zmm3 {k2}{z}, [rsi + 150]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi + 0],   zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    add  rsi, r10
    add  rdi, 256
    dec  r8
    jnz  .Lgather_pk_fast4_row
    jmp  .Lgather_done

.Lgather_pk_fast8_entry:
    test r12, r12
    jz   .Lgather_pk_fast8_row
    cmp  r8,  8
    jbe  .Lgather_pk_fast8_nt1_chk
    lea  rcx, [r8 - 8]
    mov  r8d, 8
    lea  rbx, [rsi + 8*r10]
.p2align 4
.Lgather_pk_fast8_nt8_row:
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 256]
    prefetchnta [rbx + 320]
    prefetchnta [rbx + 384]
    prefetchnta [rbx + 399]
    vmovdqu64  zmm0,  [rsi + 0]
    vmovdqu64  zmm1,  [rsi + 50]
    vmovdqu64  zmm2,  [rsi + 100]
    vmovdqu64  zmm3,  [rsi + 150]
    vmovdqu64  zmm17, [rsi + 200]
    vmovdqu64  zmm18, [rsi + 250]
    vmovdqu64  zmm19, [rsi + 300]
    vmovdqu16  zmm20 {k2}{z}, [rsi + 350]
    GATHER_UNPACK8_CORE
    GATHER_STORE8_CORE
    add  rsi, r10
    add  rbx, r10
    add  rdi, 512
    dec  rcx
    jnz  .Lgather_pk_fast8_nt8_row
.Lgather_pk_fast8_nt1_chk:
    cmp  r8,  1
    jbe  .Lgather_pk_fast8_row
    lea  rcx, [r8 - 1]
    mov  r8d, 1
    lea  rbx, [rsi + r10]
.p2align 4
.Lgather_pk_fast8_nt1_row:
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 256]
    prefetchnta [rbx + 320]
    prefetchnta [rbx + 384]
    prefetchnta [rbx + 399]
    vmovdqu64  zmm0,  [rsi + 0]
    vmovdqu64  zmm1,  [rsi + 50]
    vmovdqu64  zmm2,  [rsi + 100]
    vmovdqu64  zmm3,  [rsi + 150]
    vmovdqu64  zmm17, [rsi + 200]
    vmovdqu64  zmm18, [rsi + 250]
    vmovdqu64  zmm19, [rsi + 300]
    vmovdqu16  zmm20 {k2}{z}, [rsi + 350]
    GATHER_UNPACK8_CORE
    GATHER_STORE8_CORE
    add  rsi, r10
    add  rbx, r10
    add  rdi, 512
    dec  rcx
    jnz  .Lgather_pk_fast8_nt1_row
.p2align 4
.Lgather_pk_fast8_row:
    vmovdqu64  zmm0,  [rsi + 0]
    vmovdqu64  zmm1,  [rsi + 50]
    vmovdqu64  zmm2,  [rsi + 100]
    vmovdqu64  zmm3,  [rsi + 150]
    vmovdqu64  zmm17, [rsi + 200]
    vmovdqu64  zmm18, [rsi + 250]
    vmovdqu64  zmm19, [rsi + 300]
    vmovdqu16  zmm20 {k2}{z}, [rsi + 350]
    GATHER_UNPACK8_CORE
    GATHER_STORE8_CORE
    add  rsi, r10
    add  rdi, 512
    dec  r8
    jnz  .Lgather_pk_fast8_row
    jmp  .Lgather_done

.Lgather_pk_row:
    mov  rax, rsi                       // src_row
    mov  rcx, r9                        // blocks_rem
    test r12, r12
    jz   .Lgather_pk_no_nt_row
    cmp  r10, 14
    jb   .Lgather_pk_nt_inrow_chk
    cmp  r9,  8
    ja   .Lgather_pk_nt4_chk
    lea  r11, [r13 + 8]
    cmp  r11, r8
    jae  .Lgather_pk_nt4_chk
    lea  rbx, [rsi + 8*r10]             // 8 rows ahead for narrow Sweep-3 DRAM/dTLB hiding
    jmp  .Lgather_pk_nt_go
.Lgather_pk_nt4_chk:
    lea  r11, [r13 + 4]
    cmp  r11, r8
    jae  .Lgather_pk_nt1_chk
    lea  rbx, [rsi + 4*r10]             // 4 rows ahead for DRAM/dTLB latency hiding
    jmp  .Lgather_pk_nt_go
.Lgather_pk_nt1_chk:
    lea  r11, [r13 + 1]
    cmp  r11, r8
    jae  .Lgather_pk_nt_inrow_chk
    lea  rbx, [rsi + r10]               // next_row (in bounds: r13 + 1 < r8)
    jmp  .Lgather_pk_nt_go
.Lgather_pk_nt_inrow_chk:
    cmp  rcx, 24
    jb   .Lgather_pk_no_nt_row
    lea  rbx, [rax + 800]               // 800B (16 blocks) ahead in-row so DRAM reads stream as NTA!
.p2align 4
.Lgather_pk_nt_inrow64:
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 256]
    prefetchnta [rbx + 320]
    prefetchnta [rbx + 384]
    prefetchnta [rbx + 399]
    lea  rbx, [rbx + 400]
    vmovdqu64  zmm0,  [rax + 0]
    vmovdqu64  zmm1,  [rax + 50]
    vmovdqu64  zmm2,  [rax + 100]
    vmovdqu64  zmm3,  [rax + 150]
    vmovdqu64  zmm17, [rax + 200]
    vmovdqu64  zmm18, [rax + 250]
    vmovdqu64  zmm19, [rax + 300]
    vmovdqu64  zmm20, [rax + 350]
    GATHER_UNPACK8_CORE
    GATHER_STORE8_CORE
    add  rax, 400
    add  rdi, 512
    sub  rcx, 8
    cmp  rcx, 24
    jae  .Lgather_pk_nt_inrow64
    jmp  .Lgather_pk_no_nt_row
.Lgather_pk_nt_go:
    cmp  rcx, 8
    jb   .Lgather_pk_nt_chk4
.p2align 4
.Lgather_pk_nt_vec64:
    prefetchnta [rbx + 0]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 256]
    prefetchnta [rbx + 320]
    prefetchnta [rbx + 384]
    prefetchnta [rbx + 399]
    lea  rbx, [rbx + 400]
    vmovdqu64  zmm0,  [rax + 0]
    vmovdqu64  zmm1,  [rax + 50]
    vmovdqu64  zmm2,  [rax + 100]
    vmovdqu64  zmm3,  [rax + 150]
    vmovdqu64  zmm17, [rax + 200]
    vmovdqu64  zmm18, [rax + 250]
    vmovdqu64  zmm19, [rax + 300]
    vmovdqu64  zmm20, [rax + 350]
    GATHER_UNPACK8_CORE
    GATHER_STORE8_CORE
    add  rax, 400
    add  rdi, 512
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lgather_pk_nt_vec64

.Lgather_pk_nt_chk4:
    cmp  rcx, 4
    jb   .Lgather_pk_nt_tail
.p2align 4
.Lgather_pk_nt_vec32:
    prefetchnta [rbx]
    prefetchnta [rbx + 64]
    prefetchnta [rbx + 128]
    prefetchnta [rbx + 192]
    prefetchnta [rbx + 199]
    lea  rbx, [rbx + 200]
    vmovdqu64  zmm0, [rax]
    vmovdqu64  zmm1, [rax + 50]
    vmovdqu64  zmm2, [rax + 100]
    vmovdqu64  zmm3, [rax + 150]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi],       zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    add  rax, 200
    add  rdi, 256
    sub  rcx, 4
    cmp  rcx, 4
    jae  .Lgather_pk_nt_vec32

.Lgather_pk_nt_tail:
    test rcx, rcx
    jz   .Lgather_pk_next_row
.Lgather_pk_nt_blk:
    prefetchnta [rbx]
    lea  rbx, [rbx + 50]
    vmovdqu16  zmm0 {k2}{z}, [rax]
    vpermw     zmm0, zmm4, zmm0
    vpsrlvq    zmm0, zmm0, zmm5
    vpandq     zmm0, zmm0, zmm16
    vcvtuqq2pd zmm0, zmm0
    vmovupd    [rdi], zmm0
    lea  rax, [rax + 50]
    lea  rdi, [rdi + 64]
    dec  rcx
    jnz  .Lgather_pk_nt_blk
    jmp  .Lgather_pk_next_row

.Lgather_pk_no_nt_row:
    mov  r11d, 9
    cmp  r10, 14
    jb   .Lgather_pk_chk8
    lea  rbx, [r13 + 1]
    cmp  rbx, r8
    jae  .Lgather_pk_chk8
    mov  r11d, 8
.Lgather_pk_chk8:
    cmp  rcx, r11
    jb   .Lgather_pk_chk4
.p2align 4
.Lgather_pk_vec64:
    vmovdqu64  zmm0,  [rax + 0]
    vmovdqu64  zmm1,  [rax + 50]
    vmovdqu64  zmm2,  [rax + 100]
    vmovdqu64  zmm3,  [rax + 150]
    vmovdqu64  zmm17, [rax + 200]
    vmovdqu64  zmm18, [rax + 250]
    vmovdqu64  zmm19, [rax + 300]
    vmovdqu64  zmm20, [rax + 350]
    GATHER_UNPACK8_CORE
    GATHER_STORE8_CORE
    add  rax, 400
    add  rdi, 512
    sub  rcx, 8
    cmp  rcx, r11
    jae  .Lgather_pk_vec64

.Lgather_pk_chk4:
    sub  r11, 4
    cmp  rcx, r11
    jb   .Lgather_pk_tail
.p2align 4
.Lgather_pk_vec32:
    vmovdqu64  zmm0, [rax]
    vmovdqu64  zmm1, [rax + 50]
    vmovdqu64  zmm2, [rax + 100]
    vmovdqu64  zmm3, [rax + 150]
    GATHER_UNPACK4_CORE
    vmovupd    [rdi],       zmm0
    vmovupd    [rdi + 64],  zmm1
    vmovupd    [rdi + 128], zmm2
    vmovupd    [rdi + 192], zmm3
    add  rax, 200
    add  rdi, 256
    sub  rcx, 4
    cmp  rcx, r11
    jae  .Lgather_pk_vec32

.Lgather_pk_tail:
    test rcx, rcx
    jz   .Lgather_pk_next_row
.Lgather_pk_blk:
    vmovdqu16  zmm0 {k2}{z}, [rax]
    vpermw     zmm0, zmm4, zmm0
    vpsrlvq    zmm0, zmm0, zmm5
    vpandq     zmm0, zmm0, zmm16
    vcvtuqq2pd zmm0, zmm0
    vmovupd    [rdi], zmm0
    lea  rax, [rax + 50]
    lea  rdi, [rdi + 64]
    dec  rcx
    jnz  .Lgather_pk_blk

.Lgather_pk_next_row:
    add  rsi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lgather_pk_row

.Lgather_done:
    VEC_LEAVE_FAST

// [21] scatter(outer_dst: rdi, tile_src: rsi, cfg: rdx)
LOCAL_FN supi_k_scatter
    VEC_ENTER_FAST
    mov  r8,  [rdx + 0]                 // rows
    mov  r9,  [rdx + 8]                 // cols
    mov  r10, [rdx + 16]                // stride_bytes
    mov  r11, [rdx + 24]                // packed
    mov  r12, [rdx + 32]                // use_nt

    test r8,  r8
    jz   .Lscatter_done
    test r9,  r9
    jz   .Lscatter_done

    test r11b, 1
    jnz  .Lscatter_packed

    // Unpacked strided scatter: explicit src_stride_bytes@40 (0 => cols * 8).
    mov  r11, [rdx + 40]
    test r11, r11
    jnz  1f
    lea  r11, [8*r9]
1:
    xor  r14d, r14d                     // issued_nt = 0
    xor  r13d, r13d                     // r = 0
    mov  r15, rsi                       // src_row_base = tile_src
.Lscatter_unp_row:
    mov  rsi, r15                       // src_row
    mov  rax, rdi                       // dst_row
    mov  rcx, r9                        // cols_rem
    test r12, r12
    jz   .Lscatter_unp_reg_check8

    // Check 8-byte alignment for peeling to 64-byte boundary
    test al, 7
    jnz  .Lscatter_unp_reg_check8
    mov  edx, eax
    and  edx, 63
    jz   .Lscatter_unp_nt_check8
    mov  ebx, 64
    sub  ebx, edx
    shr  ebx, 3                         // peel_elems = (64 - (dst & 63)) / 8
    cmp  rcx, rbx
    jb   .Lscatter_unp_reg_check8
    mov  edx, 0xFF
    bzhi edx, edx, ebx
    kmovw k1, edx
    vmovupd zmm0 {k1}{z}, [rsi]
    vmovupd [rax] {k1}, zmm0
    lea  rsi, [rsi + 8*rbx]
    lea  rax, [rax + 8*rbx]
    sub  rcx, rbx

.Lscatter_unp_nt_check8:
    cmp  rcx, 8
    jb   .Lscatter_unp_tail
    mov  r14d, 1
    cmp  rcx, 32
    jb   .Lscatter_unp_nt8
.p2align 4
.Lscatter_unp_nt32:
    vmovupd  zmm0, [rsi]
    vmovupd  zmm1, [rsi + 64]
    vmovupd  zmm2, [rsi + 128]
    vmovupd  zmm3, [rsi + 192]
    vmovntpd [rax],       zmm0
    vmovntpd [rax + 64],  zmm1
    vmovntpd [rax + 128], zmm2
    vmovntpd [rax + 192], zmm3
    add  rsi, 256
    add  rax, 256
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lscatter_unp_nt32
    cmp  rcx, 8
    jb   .Lscatter_unp_tail
.Lscatter_unp_nt8:
    vmovupd  zmm0, [rsi]
    vmovntpd [rax], zmm0
    lea  rsi, [rsi + 64]
    lea  rax, [rax + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lscatter_unp_nt8
    jmp  .Lscatter_unp_tail

.Lscatter_unp_reg_check8:
    cmp  rcx, 32
    jb   .Lscatter_unp_reg_rem8
.p2align 4
.Lscatter_unp_reg32:
    vmovupd zmm0, [rsi]
    vmovupd zmm1, [rsi + 64]
    vmovupd zmm2, [rsi + 128]
    vmovupd zmm3, [rsi + 192]
    vmovupd [rax],       zmm0
    vmovupd [rax + 64],  zmm1
    vmovupd [rax + 128], zmm2
    vmovupd [rax + 192], zmm3
    add  rsi, 256
    add  rax, 256
    sub  rcx, 32
    cmp  rcx, 32
    jae  .Lscatter_unp_reg32
.Lscatter_unp_reg_rem8:
    cmp  rcx, 8
    jb   .Lscatter_unp_tail
.Lscatter_unp_reg8:
    vmovupd zmm0, [rsi]
    vmovupd [rax], zmm0
    lea  rsi, [rsi + 64]
    lea  rax, [rax + 64]
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lscatter_unp_reg8

.Lscatter_unp_tail:
    test rcx, rcx
    jz   .Lscatter_unp_next_row
    mov  edx, 0xFF
    bzhi edx, edx, ecx
    kmovw k1, edx
    vmovupd zmm0 {k1}{z}, [rsi]
    vmovupd [rax] {k1}, zmm0
    lea  rsi, [rsi + 8*rcx]

.Lscatter_unp_next_row:
    add  r15, r11
    add  rdi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lscatter_unp_row
    test r14d, r14d
    jz   .Lscatter_done
    sfence
    jmp  .Lscatter_done

    // Packed 50-bit scatter: 4-block unmasked helper + 2-slot L1d ping-pong staging for both
    // Sweep-1 tiles (rows >= 2, blocks = 4 or 8) and Sweep-2 wide rows (blocks >= 64), using ONLY
    // volatile zmm0..zmm5 and zmm16..zmm24 (zero vpermt2w shuffles, zero STLF stalls, zero XMM saves!).
.macro PACK2_UNMASKED dst_reg, off0, off1
    vmovupd     zmm0,  [rsi + 0]
    vmovupd     zmm1,  [rsi + 64]
    vcvttpd2uqq zmm0,  zmm0
    vcvttpd2uqq zmm1,  zmm1
    vpsllvq     zmm0,  zmm0,  zmm4
    vpsllvq     zmm1,  zmm1,  zmm4
    vpermw      zmm17, zmm5,  zmm0
    vpermw      zmm18, zmm5,  zmm1
    vpermw      zmm21 {k2}{z}, zmm16, zmm0
    vpermw      zmm22 {k2}{z}, zmm16, zmm1
    vporq       zmm17, zmm17, zmm21
    vporq       zmm18, zmm18, zmm22
    vmovdqu64   [\dst_reg + \off0], zmm17
    vmovdqu64   [\dst_reg + \off1], zmm18
    add  rsi, 128
.endm

.macro PACK4_UNMASKED dst_reg, off0, off1, off2, off3
    vmovupd     zmm0,  [rsi + 0]
    vmovupd     zmm1,  [rsi + 64]
    vmovupd     zmm2,  [rsi + 128]
    vmovupd     zmm3,  [rsi + 192]
    vcvttpd2uqq zmm0,  zmm0
    vcvttpd2uqq zmm1,  zmm1
    vcvttpd2uqq zmm2,  zmm2
    vcvttpd2uqq zmm3,  zmm3
    vpsllvq     zmm0,  zmm0,  zmm4
    vpsllvq     zmm1,  zmm1,  zmm4
    vpsllvq     zmm2,  zmm2,  zmm4
    vpsllvq     zmm3,  zmm3,  zmm4
    vpermw      zmm17, zmm5,  zmm0
    vpermw      zmm18, zmm5,  zmm1
    vpermw      zmm19, zmm5,  zmm2
    vpermw      zmm20, zmm5,  zmm3
    vpermw      zmm21 {k2}{z}, zmm16, zmm0
    vpermw      zmm22 {k2}{z}, zmm16, zmm1
    vpermw      zmm23 {k2}{z}, zmm16, zmm2
    vpermw      zmm24 {k2}{z}, zmm16, zmm3
    vporq       zmm17, zmm17, zmm21
    vporq       zmm18, zmm18, zmm22
    vporq       zmm19, zmm19, zmm23
    vporq       zmm20, zmm20, zmm24
    vmovdqu64   [\dst_reg + \off0], zmm17
    vmovdqu64   [\dst_reg + \off1], zmm18
    vmovdqu64   [\dst_reg + \off2], zmm19
    vmovdqu64   [\dst_reg + \off3], zmm20
    add  rsi, 256
.endm

.macro PACK4_EXACT dst_reg, off0, off1, off2, off3
    vmovupd     zmm0,  [rsi + 0]
    vmovupd     zmm1,  [rsi + 64]
    vmovupd     zmm2,  [rsi + 128]
    vmovupd     zmm3,  [rsi + 192]
    vcvttpd2uqq zmm0,  zmm0
    vcvttpd2uqq zmm1,  zmm1
    vcvttpd2uqq zmm2,  zmm2
    vcvttpd2uqq zmm3,  zmm3
    vpsllvq     zmm0,  zmm0,  zmm4
    vpsllvq     zmm1,  zmm1,  zmm4
    vpsllvq     zmm2,  zmm2,  zmm4
    vpsllvq     zmm3,  zmm3,  zmm4
    vpermw      zmm17, zmm5,  zmm0
    vpermw      zmm18, zmm5,  zmm1
    vpermw      zmm19, zmm5,  zmm2
    vpermw      zmm20, zmm5,  zmm3
    vpermw      zmm21 {k2}{z}, zmm16, zmm0
    vpermw      zmm22 {k2}{z}, zmm16, zmm1
    vpermw      zmm23 {k2}{z}, zmm16, zmm2
    vpermw      zmm24 {k2}{z}, zmm16, zmm3
    vporq       zmm17, zmm17, zmm21
    vporq       zmm18, zmm18, zmm22
    vporq       zmm19, zmm19, zmm23
    vporq       zmm20, zmm20, zmm24
    vmovdqu64   [\dst_reg + \off0], zmm17
    vmovdqu64   [\dst_reg + \off1], zmm18
    vmovdqu64   [\dst_reg + \off2], zmm19
    vmovdqu16   [\dst_reg + \off3] {k3}, zmm20
    add  rsi, 256
.endm

// Zero-stack register-direct 4-block (200B = 25 qwords) emitter step g in 0..7:
// Uses modulo-32 word-rotated perm_a0..3 / perm_b0..3 + 3 x vpblendmw (zero shuffle-port uops
// to stitch 4 x 50B blocks into 200B!) and emits 25 whole-cache-line 64B stores per 32 blocks
// directly from volatile ZMMs with zero L1d stack roundtrips and zero cache-line-splitting stores!
.macro PACK4_DIRECT_STEP g, use_nt
    vmovupd     zmm0,  [rsi + 0]
    vmovupd     zmm1,  [rsi + 64]
    vmovupd     zmm2,  [rsi + 128]
    vmovupd     zmm3,  [rsi + 192]
    add         rsi,   256
    vcvttpd2uqq zmm0,  zmm0
    vcvttpd2uqq zmm1,  zmm1
    vcvttpd2uqq zmm2,  zmm2
    vcvttpd2uqq zmm3,  zmm3
    vpsllvq     zmm0,  zmm0,  zmm4
    vpsllvq     zmm1,  zmm1,  zmm4
    vpsllvq     zmm2,  zmm2,  zmm4
    vpsllvq     zmm3,  zmm3,  zmm4
    vpermw      zmm17, zmm5,  zmm0
    vpermw      zmm18, zmm26, zmm1
    vpermw      zmm19, zmm27, zmm2
    vpermw      zmm20, zmm28, zmm3
    vpermw      zmm21 {k2}{z}, zmm29, zmm0
    vpermw      zmm22 {k6}{z}, zmm30, zmm1
    vpermw      zmm23 {k3}{z}, zmm31, zmm2
    vpermw      zmm0  {k4}{z}, zmm24, zmm3
    vporq       zmm17, zmm17, zmm21
    vporq       zmm18, zmm18, zmm22
    vporq       zmm19, zmm19, zmm23
    vporq       zmm20, zmm20, zmm0

    vpblendmw   zmm0 {k1}, zmm18, zmm17
    vpblendmw   zmm1 {k5}, zmm19, zmm18
    vpblendmw   zmm2 {k7}, zmm20, zmm19
.if \g == 0
    .if \use_nt
        vmovntdq  [rax + 0],   zmm0
        vmovntdq  [rax + 64],  zmm1
        vmovntdq  [rax + 128], zmm2
    .else
        vmovdqu64 [rax + 0],   zmm0
        vmovdqu64 [rax + 64],  zmm1
        vmovdqu64 [rax + 128], zmm2
    .endif
    valignq     zmm25, zmm20, zmm2, 1
.elseif \g < 7
    valignq     zmm21, zmm0, zmm25, (8 - \g)
    valignq     zmm22, zmm1, zmm0,  (8 - \g)
    valignq     zmm23, zmm2, zmm1,  (8 - \g)
    .if \use_nt
        vmovntdq  [rax + 192 * \g + 0],   zmm21
        vmovntdq  [rax + 192 * \g + 64],  zmm22
        vmovntdq  [rax + 192 * \g + 128], zmm23
    .else
        vmovdqu64 [rax + 192 * \g + 0],   zmm21
        vmovdqu64 [rax + 192 * \g + 64],  zmm22
        vmovdqu64 [rax + 192 * \g + 128], zmm23
    .endif
    valignq     zmm25, zmm20, zmm2, 1
.else
    valignq     zmm21, zmm0,  zmm25, 1
    valignq     zmm22, zmm1,  zmm0,  1
    valignq     zmm23, zmm2,  zmm1,  1
    valignq     zmm25, zmm20, zmm2,  1
    .if \use_nt
        vmovntdq  [rax + 1344], zmm21
        vmovntdq  [rax + 1408], zmm22
        vmovntdq  [rax + 1472], zmm23
        vmovntdq  [rax + 1536], zmm25
    .else
        vmovdqu64 [rax + 1344], zmm21
        vmovdqu64 [rax + 1408], zmm22
        vmovdqu64 [rax + 1472], zmm23
        vmovdqu64 [rax + 1536], zmm25
    .endif
.endif
.endm

.Lscatter_packed:
    vmovdqa64 zmm4,  [rip + .Lconst_pack50_shifts]
    vmovdqa64 zmm5,  [rip + .Lconst_pack50_perm_a]
    vmovdqa64 zmm16, [rip + .Lconst_pack50_perm_b]
    mov  eax, 0x00249248                // overlap word mask (words 3,6,9,12,15,18,21)
    kmovd k2, eax
    mov  eax, 0x01FFFFFF                // 25 16-bit words = 50 bytes
    kmovd k3, eax

    shr  r9,  3                         // blocks = cols / 8
    test r12, r12
    jnz  .Lscatter_pk_chk_nt32
    cmp  r9,  32
    jb   .Lscatter_pk_reg_rows
    test r9,  31
    jz   .Lscatter_pk_direct32_entry
    jmp  .Lscatter_pk_reg_rows
.Lscatter_pk_chk_nt32:
    cmp  r9,  32
    jb   .Lscatter_pk_chk_nt4
    test r9,  31
    jnz  .Lscatter_pk_nt_rows
    test dil, 63
    jnz  .Lscatter_pk_nt_rows
    cmp  r8,  1
    je   .Lscatter_pk_direct32_entry
    test r10b, 63
    jz   .Lscatter_pk_direct32_entry
    jmp  .Lscatter_pk_nt_rows
.Lscatter_pk_chk_nt4:
    cmp  r9,  4
    jae  .Lscatter_pk_nt_rows
    cmp  r9,  2
    jne  .Lscatter_pk_reg_rows
    cmp  r8,  2
    jae  .Lscatter_pk_nt_rows

.Lscatter_pk_reg_rows:
    xor  r13d, r13d                     // r = 0
.Lscatter_pk_row:
    mov  rax, rdi                       // dst_row
    mov  rcx, r9                        // blocks_rem
    cmp  rcx, 9
    jb   .Lscatter_pk_chk8_exact
.p2align 4
.Lscatter_pk_blk8:
    PACK4_UNMASKED rax, 0, 50, 100, 150
    PACK4_UNMASKED rax, 200, 250, 300, 350
    add  rax, 400
    sub  rcx, 8
    cmp  rcx, 9
    jae  .Lscatter_pk_blk8

.Lscatter_pk_chk8_exact:
    cmp  rcx, 8
    jb   .Lscatter_pk_chk4_exact
    PACK4_UNMASKED rax, 0, 50, 100, 150
    PACK4_EXACT    rax, 200, 250, 300, 350
    jmp  .Lscatter_pk_row_next

.Lscatter_pk_chk4_exact:
    cmp  rcx, 4
    jb   .Lscatter_pk_chk1
    PACK4_EXACT rax, 0, 50, 100, 150
    add  rax, 200
    sub  rcx, 4

.Lscatter_pk_chk1:
    test rcx, rcx
    jz   .Lscatter_pk_row_next
.Lscatter_pk_blk:
    vmovupd     zmm0, [rsi]
    vcvttpd2uqq zmm0, zmm0
    vpsllvq     zmm0, zmm0, zmm4
    vpermw      zmm1, zmm5, zmm0
    vpermw      zmm2 {k2}{z}, zmm16, zmm0
    vporq       zmm1, zmm1, zmm2
    vmovdqu16   [rax] {k3}, zmm1
    lea  rsi, [rsi + 64]
    lea  rax, [rax + 50]
    dec  rcx
    jnz  .Lscatter_pk_blk

.Lscatter_pk_row_next:
    add  rdi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lscatter_pk_row
    jmp  .Lscatter_done

    // Zero-stack register-direct 32-block (1600B -> 25 x 64B stores) fast path for
    // Sweep-2 rows (cols = 256..32768) and Sweep-1 tile_cols = 32 tiles!
.p2align 4
.Lscatter_pk_direct32_entry:
    vmovdqa64 zmm29, zmm16
    vmovdqa64 zmm26, [rip + .Lconst_pack50_perm_a1]
    vmovdqa64 zmm27, [rip + .Lconst_pack50_perm_a2]
    vmovdqa64 zmm28, [rip + .Lconst_pack50_perm_a3]
    vmovdqa64 zmm30, [rip + .Lconst_pack50_perm_b1]
    vmovdqa64 zmm31, [rip + .Lconst_pack50_perm_b2]
    vmovdqa64 zmm24, [rip + .Lconst_pack50_perm_b3]
    kmovd     k1, eax                   // 0x01FFFFFF (still in eax!)
    mov       eax, 0x90004924
    kmovd     k6, eax
    mov       eax, 0x49200092
    kmovd     k3, eax
    mov       eax, 0x24924001
    kmovd     k4, eax
    mov       eax, 0x0003FFFF
    kmovd     k5, eax
    mov       eax, 0x000007FF
    kmovd     k7, eax
    xor       r13d, r13d
    test      r12,  r12
    jz        .Lscatter_pk_direct32_reg_row
.p2align 4
.Lscatter_pk_direct32_row:
    mov  rax, rdi
    mov  rcx, r9
.p2align 4
.Lscatter_pk_direct32_blk:
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7
        PACK4_DIRECT_STEP \g, 1
    .endr
    add  rax, 1600
    sub  rcx, 32
    jnz  .Lscatter_pk_direct32_blk
    add  rdi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lscatter_pk_direct32_row
    jmp  .Lscatter_pk_nt_sfence

.p2align 4
.Lscatter_pk_direct32_reg_row:
    mov  rax, rdi
    mov  rcx, r9
.p2align 4
.Lscatter_pk_direct32_reg_blk:
    .irp g, 0, 1, 2, 3, 4, 5, 6, 7
        PACK4_DIRECT_STEP \g, 0
    .endr
    add  rax, 1600
    sub  rcx, 32
    jnz  .Lscatter_pk_direct32_reg_blk
    add  rdi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lscatter_pk_direct32_reg_row
    jmp  .Lscatter_done

    // Non-temporal packed scatter: 2-slot L1d ping-pong staging (< 4 KiB stack frame).
.Lscatter_pk_nt_rows:
    sub  rsp, 3392
    and  rsp, -64
    mov  qword ptr [rsp], 0
    mov  qword ptr [rsp + 3328], 0

    // Fast Path A: Multi-row Sweep-1 tiles (rows >= 2, blocks == 2, 4, 8, or 32):
    // Row r packs into slot (r & 1) while Row (r - 1) retires and flushes from slot ((r - 1) & 1).
    cmp  r8,  2
    jb   .Lscatter_pk_nt_gen
    cmp  r9,  32
    je   .Lscatter_pk_tile32_chk
    cmp  r9,  2
    je   .Lscatter_pk_tile2
    cmp  r9,  4
    je   .Lscatter_pk_tile4
    cmp  r9,  8
    jne  .Lscatter_pk_nt_gen

    mov  r14d, 400
    PACK4_UNMASKED rsp, 0, 50, 100, 150
    PACK4_UNMASKED rsp, 200, 250, 300, 350
    jmp  .Lscatter_pk_tile_init

.Lscatter_pk_tile2:
    mov  r14d, 100
    PACK2_UNMASKED rsp, 0, 50
    jmp  .Lscatter_pk_tile_init

.Lscatter_pk_tile4:
    mov  r14d, 200
    PACK4_UNMASKED rsp, 0, 50, 100, 150

.Lscatter_pk_tile_init:
    mov  r13d, 1                        // next row to pack
    mov  r15d, 512                      // cur_slot offset (0 or 512)
.p2align 4
.Lscatter_pk_tile_step:
    cmp  r13, r8
    jae  .Lscatter_pk_tile_flush_prev
    lea  rdx, [rsp + r15]
    cmp  r14d, 200
    jb   .Lscatter_pk_tile2_pack
    PACK4_UNMASKED rdx, 0, 50, 100, 150
    cmp  r14d, 400
    jb   .Lscatter_pk_tile_flush_prev
    PACK4_UNMASKED rdx, 200, 250, 300, 350
    jmp  .Lscatter_pk_tile_flush_prev
.Lscatter_pk_tile2_pack:
    PACK2_UNMASKED rdx, 0, 50

.Lscatter_pk_tile_flush_prev:
    mov  edx, r15d
    xor  edx, 512
    lea  rdx, [rsp + rdx]               // retired L1d slot of previous row
    mov  rax, rdi                       // dst_prev
    mov  ecx, r14d                      // bytes_rem (200 or 400)
    test al,  63
    jz   .Lscatter_pk_tile_nt
    mov  ebx, eax
    and  ebx, 63
    neg  ebx
    add  ebx, 64                        // peel = 64 - (dst & 63) (1..63)
    mov  r11, -1
    bzhi r11, r11, rbx
    kmovq k1, r11
    vmovdqa64 zmm0, [rdx]
    vmovdqu8  [rax] {k1}, zmm0
    add  rax, rbx
    add  rdx, rbx
    sub  rcx, rbx

.Lscatter_pk_tile_nt:
    cmp  rcx, 128
    jb   .Lscatter_pk_tile_nt64
.Lscatter_pk_tile_nt128:
    vmovdqu8  zmm0, [rdx]
    vmovdqu8  zmm1, [rdx + 64]
    vmovntdq  [rax],      zmm0
    vmovntdq  [rax + 64], zmm1
    add  rdx, 128
    add  rax, 128
    sub  rcx, 128
    cmp  rcx, 128
    jae  .Lscatter_pk_tile_nt128

.Lscatter_pk_tile_nt64:
    cmp  rcx, 64
    jb   .Lscatter_pk_tile_tail
    vmovdqu8  zmm0, [rdx]
    vmovntdq  [rax], zmm0
    add  rdx, 64
    add  rax, 64
    sub  rcx, 64

.Lscatter_pk_tile_tail:
    test rcx, rcx
    jz   .Lscatter_pk_tile_next
    mov  r11, -1
    bzhi r11, r11, rcx
    kmovq k1, r11
    vmovdqu8  zmm0, [rdx]
    vmovdqu8  [rax] {k1}, zmm0

.Lscatter_pk_tile_next:
    cmp  r13, r8
    jae  .Lscatter_pk_nt_sfence
    add  rdi, r10
    xor  r15d, 512
    inc  r13
    jmp  .Lscatter_pk_tile_step

.Lscatter_pk_tile32_chk:
    mov  rax, rdi
    or   rax, r10
    test al,  63
    jnz  .Lscatter_pk_nt_gen
    mov  rdx, rsp
    mov  r11d, 4
.Lscatter_pk_tile32_pro:
    PACK4_UNMASKED rdx, 0, 50, 100, 150
    PACK4_UNMASKED rdx, 200, 250, 300, 350
    add  rdx, 400
    dec  r11d
    jnz  .Lscatter_pk_tile32_pro
    mov  r13d, 1                        // next row to pack
    mov  ebx, 1664                      // cur_slot offset (0 or 1664)
.p2align 4
.Lscatter_pk_tile32_step:
    cmp  r13, r8
    jae  .Lscatter_pk_tile32_flush
    lea  rdx, [rsp + rbx]
    mov  r11d, 4
.Lscatter_pk_tile32_pack:
    PACK4_UNMASKED rdx, 0, 50, 100, 150
    PACK4_UNMASKED rdx, 200, 250, 300, 350
    add  rdx, 400
    dec  r11d
    jnz  .Lscatter_pk_tile32_pack

.Lscatter_pk_tile32_flush:
    mov  edx, ebx
    xor  edx, 1664
    lea  rdx, [rsp + rdx]
    vmovdqa64 zmm0, [rdx + 0]
    vmovdqa64 zmm1, [rdx + 64]
    vmovdqa64 zmm2, [rdx + 128]
    vmovdqa64 zmm3, [rdx + 192]
    vmovntdq  [rdi + 0],   zmm0
    vmovntdq  [rdi + 64],  zmm1
    vmovntdq  [rdi + 128], zmm2
    vmovntdq  [rdi + 192], zmm3
    vmovdqa64 zmm0, [rdx + 256]
    vmovdqa64 zmm1, [rdx + 320]
    vmovdqa64 zmm2, [rdx + 384]
    vmovdqa64 zmm3, [rdx + 448]
    vmovntdq  [rdi + 256], zmm0
    vmovntdq  [rdi + 320], zmm1
    vmovntdq  [rdi + 384], zmm2
    vmovntdq  [rdi + 448], zmm3
    vmovdqa64 zmm0, [rdx + 512]
    vmovdqa64 zmm1, [rdx + 576]
    vmovdqa64 zmm2, [rdx + 640]
    vmovdqa64 zmm3, [rdx + 704]
    vmovntdq  [rdi + 512], zmm0
    vmovntdq  [rdi + 576], zmm1
    vmovntdq  [rdi + 640], zmm2
    vmovntdq  [rdi + 704], zmm3
    vmovdqa64 zmm0, [rdx + 768]
    vmovdqa64 zmm1, [rdx + 832]
    vmovdqa64 zmm2, [rdx + 896]
    vmovdqa64 zmm3, [rdx + 960]
    vmovntdq  [rdi + 768], zmm0
    vmovntdq  [rdi + 832], zmm1
    vmovntdq  [rdi + 896], zmm2
    vmovntdq  [rdi + 960], zmm3
    vmovdqa64 zmm0, [rdx + 1024]
    vmovdqa64 zmm1, [rdx + 1088]
    vmovdqa64 zmm2, [rdx + 1152]
    vmovdqa64 zmm3, [rdx + 1216]
    vmovntdq  [rdi + 1024], zmm0
    vmovntdq  [rdi + 1088], zmm1
    vmovntdq  [rdi + 1152], zmm2
    vmovntdq  [rdi + 1216], zmm3
    vmovdqa64 zmm0, [rdx + 1280]
    vmovdqa64 zmm1, [rdx + 1344]
    vmovdqa64 zmm2, [rdx + 1408]
    vmovdqa64 zmm3, [rdx + 1472]
    vmovdqa64 zmm17, [rdx + 1536]
    vmovntdq  [rdi + 1280], zmm0
    vmovntdq  [rdi + 1344], zmm1
    vmovntdq  [rdi + 1408], zmm2
    vmovntdq  [rdi + 1472], zmm3
    vmovntdq  [rdi + 1536], zmm17
    cmp  r13, r8
    jae  .Lscatter_pk_nt_sfence
    add  rdi, r10
    xor  ebx, 1664
    inc  r13
    jmp  .Lscatter_pk_tile32_step

.Lscatter_pk_nt_gen:
    xor  r13d, r13d                     // r = 0
.Lscatter_pk_nt_row:
    mov  rax, rdi                       // dst_row
    mov  rcx, r9                        // blocks_rem (>= 4)
    xor  r15d, r15d                     // buf_len = 0 bytes pending at [rsp]

    test al,  63
    jnz  .Lscatter_pk_peel

    // Fast Path B: 2-slot 32-block (1600B = 25 * 64B) ping-pong for wide Sweep-2/Sweep-1 rows (rcx >= 32).
    cmp  rcx, 32
    jb   .Lscatter_pk_nt_check8
    mov  rdx, rsp
    mov  r11d, 4
.Lscatter_pk_nt_pp_pro:
    PACK4_UNMASKED rdx, 0, 50, 100, 150
    PACK4_UNMASKED rdx, 200, 250, 300, 350
    add  rdx, 400
    dec  r11d
    jnz  .Lscatter_pk_nt_pp_pro
    sub  rcx, 32
    mov  ebx, 1664                      // cur_slot = 1664

.p2align 4
.Lscatter_pk_nt_pp_step:
    cmp  rcx, 32
    jb   .Lscatter_pk_nt_pp_flush_only
    lea  rdx, [rsp + rbx]
    mov  r11d, 4
.Lscatter_pk_nt_pp_pack:
    PACK4_UNMASKED rdx, 0, 50, 100, 150
    PACK4_UNMASKED rdx, 200, 250, 300, 350
    add  rdx, 400
    dec  r11d
    jnz  .Lscatter_pk_nt_pp_pack
    sub  rcx, 32
    mov  r14d, 1
    jmp  .Lscatter_pk_nt_pp_flush

.Lscatter_pk_nt_pp_flush_only:
    xor  r14d, r14d

.Lscatter_pk_nt_pp_flush:
    mov  edx, ebx
    xor  edx, 1664
    lea  rdx, [rsp + rdx]
    vmovdqa64 zmm0, [rdx + 0]
    vmovdqa64 zmm1, [rdx + 64]
    vmovdqa64 zmm2, [rdx + 128]
    vmovdqa64 zmm3, [rdx + 192]
    vmovntdq  [rax + 0],   zmm0
    vmovntdq  [rax + 64],  zmm1
    vmovntdq  [rax + 128], zmm2
    vmovntdq  [rax + 192], zmm3
    vmovdqa64 zmm0, [rdx + 256]
    vmovdqa64 zmm1, [rdx + 320]
    vmovdqa64 zmm2, [rdx + 384]
    vmovdqa64 zmm3, [rdx + 448]
    vmovntdq  [rax + 256], zmm0
    vmovntdq  [rax + 320], zmm1
    vmovntdq  [rax + 384], zmm2
    vmovntdq  [rax + 448], zmm3
    vmovdqa64 zmm0, [rdx + 512]
    vmovdqa64 zmm1, [rdx + 576]
    vmovdqa64 zmm2, [rdx + 640]
    vmovdqa64 zmm3, [rdx + 704]
    vmovntdq  [rax + 512], zmm0
    vmovntdq  [rax + 576], zmm1
    vmovntdq  [rax + 640], zmm2
    vmovntdq  [rax + 704], zmm3
    vmovdqa64 zmm0, [rdx + 768]
    vmovdqa64 zmm1, [rdx + 832]
    vmovdqa64 zmm2, [rdx + 896]
    vmovdqa64 zmm3, [rdx + 960]
    vmovntdq  [rax + 768], zmm0
    vmovntdq  [rax + 832], zmm1
    vmovntdq  [rax + 896], zmm2
    vmovntdq  [rax + 960], zmm3
    vmovdqa64 zmm0, [rdx + 1024]
    vmovdqa64 zmm1, [rdx + 1088]
    vmovdqa64 zmm2, [rdx + 1152]
    vmovdqa64 zmm3, [rdx + 1216]
    vmovntdq  [rax + 1024], zmm0
    vmovntdq  [rax + 1088], zmm1
    vmovntdq  [rax + 1152], zmm2
    vmovntdq  [rax + 1216], zmm3
    vmovdqa64 zmm0, [rdx + 1280]
    vmovdqa64 zmm1, [rdx + 1344]
    vmovdqa64 zmm2, [rdx + 1408]
    vmovdqa64 zmm3, [rdx + 1472]
    vmovdqa64 zmm17, [rdx + 1536]
    vmovntdq  [rax + 1280], zmm0
    vmovntdq  [rax + 1344], zmm1
    vmovntdq  [rax + 1408], zmm2
    vmovntdq  [rax + 1472], zmm3
    vmovntdq  [rax + 1536], zmm17
    add  rax, 1600
    test r14d, r14d
    jz   .Lscatter_pk_nt_check8
    xor  ebx, 1664
    jmp  .Lscatter_pk_nt_pp_step

.Lscatter_pk_peel:
    // Peel misaligned head using first 4 blocks (200B) staged at [rsp + 0..200]
    mov  rdx, rsp
    mov  r11d, 4
.Lscatter_pk_peel_pack:
    vmovupd     zmm0, [rsi]
    vcvttpd2uqq zmm0, zmm0
    vpsllvq     zmm0, zmm0, zmm4
    vpermw      zmm1, zmm5, zmm0
    vpermw      zmm2 {k2}{z}, zmm16, zmm0
    vporq       zmm1, zmm1, zmm2
    vmovdqu16   [rdx] {k3}, zmm1
    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 50]
    dec  r11d
    jnz  .Lscatter_pk_peel_pack
    sub  rcx, 4

    mov  edx, eax
    and  edx, 63                        // mis (1..63)
    mov  ebx, 64
    sub  ebx, edx                       // peel = 64 - mis (1..63)
    mov  rdx, -1
    bzhi rdx, rdx, rbx
    kmovq k1, rdx
    vmovdqa64 zmm0, [rsp]
    vmovdqu8  [rax] {k1}, zmm0
    add  rax, rbx                       // rax is now 64-byte aligned!

    mov  r15d, 200
    sub  r15, rbx                       // rem = 200 - peel (137..199)
    lea  rdx, [rsp + rbx]
    vmovdqu8  zmm0, [rdx + 0]
    vmovntdq  [rax + 0], zmm0
    vmovdqu8  zmm1, [rdx + 64]
    vmovntdq  [rax + 64], zmm1
    add  rax, 128
    add  rdx, 128
    sub  r15, 128                       // rem is now 9..71
    cmp  r15, 64
    jb   .Lscatter_pk_peel_save
    vmovdqu8  zmm0, [rdx]
    vmovntdq  [rax], zmm0
    add  rax, 64
    add  rdx, 64
    sub  r15, 64
.Lscatter_pk_peel_save:
    vmovdqu8  zmm0, [rdx]
    vmovdqa64 [rsp], zmm0

.Lscatter_pk_nt_check8:
    cmp  rcx, 8
    jb   .Lscatter_pk_nt_check4

.p2align 4
.Lscatter_pk_nt_loop8:
    lea  rdx, [rsp + r15]
    mov  r11d, 8
.Lscatter_pk_nt_pack1:
    vmovupd     zmm0, [rsi]
    vcvttpd2uqq zmm0, zmm0
    vpsllvq     zmm0, zmm0, zmm4
    vpermw      zmm1, zmm5, zmm0
    vpermw      zmm2 {k2}{z}, zmm16, zmm0
    vporq       zmm1, zmm1, zmm2
    vmovdqu16   [rdx] {k3}, zmm1
    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 50]
    dec  r11d
    jnz  .Lscatter_pk_nt_pack1

    vmovdqa64 zmm0, [rsp + 0]
    vmovntdq  [rax + 0], zmm0
    vmovdqa64 zmm1, [rsp + 64]
    vmovntdq  [rax + 64], zmm1
    vmovdqa64 zmm0, [rsp + 128]
    vmovntdq  [rax + 128], zmm0
    vmovdqa64 zmm1, [rsp + 192]
    vmovntdq  [rax + 192], zmm1
    vmovdqa64 zmm0, [rsp + 256]
    vmovntdq  [rax + 256], zmm0
    vmovdqa64 zmm1, [rsp + 320]
    vmovntdq  [rax + 320], zmm1
    add  rax, 384
    add  r15, 16                        // new buf_len = r15 + 400 - 384 (16..79)
    cmp  r15, 64
    jb   .Lscatter_pk_nt_no7th
    vmovdqa64 zmm0, [rsp + 384]
    vmovntdq  [rax], zmm0
    add  rax, 64
    sub  r15, 64
    vmovdqa64 zmm0, [rsp + 448]
    vmovdqa64 [rsp], zmm0
    jmp  .Lscatter_pk_nt_next8
.Lscatter_pk_nt_no7th:
    vmovdqa64 zmm0, [rsp + 384]
    vmovdqa64 [rsp], zmm0
.Lscatter_pk_nt_next8:
    sub  rcx, 8
    cmp  rcx, 8
    jae  .Lscatter_pk_nt_loop8

.Lscatter_pk_nt_check4:
    cmp  rcx, 4
    jb   .Lscatter_pk_nt_flush
    lea  rdx, [rsp + r15]
    mov  r11d, 4
.Lscatter_pk_nt_pack4:
    vmovupd     zmm0, [rsi]
    vcvttpd2uqq zmm0, zmm0
    vpsllvq     zmm0, zmm0, zmm4
    vpermw      zmm1, zmm5, zmm0
    vpermw      zmm2 {k2}{z}, zmm16, zmm0
    vporq       zmm1, zmm1, zmm2
    vmovdqu16   [rdx] {k3}, zmm1
    lea  rsi, [rsi + 64]
    lea  rdx, [rdx + 50]
    dec  r11d
    jnz  .Lscatter_pk_nt_pack4

    vmovdqa64 zmm0, [rsp + 0]
    vmovntdq  [rax + 0], zmm0
    vmovdqa64 zmm1, [rsp + 64]
    vmovntdq  [rax + 64], zmm1
    vmovdqa64 zmm0, [rsp + 128]
    vmovntdq  [rax + 128], zmm0
    add  rax, 192
    add  r15, 8                         // new buf_len = r15 + 200 - 192 (8..71)
    cmp  r15, 64
    jb   .Lscatter_pk_nt_no4th_4
    vmovdqa64 zmm0, [rsp + 192]
    vmovntdq  [rax], zmm0
    add  rax, 64
    sub  r15, 64
    vmovdqa64 zmm0, [rsp + 256]
    vmovdqa64 [rsp], zmm0
    jmp  .Lscatter_pk_nt_done4
.Lscatter_pk_nt_no4th_4:
    vmovdqa64 zmm0, [rsp + 192]
    vmovdqa64 [rsp], zmm0
.Lscatter_pk_nt_done4:
    sub  rcx, 4

.Lscatter_pk_nt_flush:
    test r15, r15
    jz   .Lscatter_pk_nt_rem_blks
    mov  rdx, -1
    bzhi rdx, rdx, r15
    kmovq k1, rdx
    vmovdqa64 zmm0, [rsp]
    vmovdqu8  [rax] {k1}, zmm0
    add  rax, r15

.Lscatter_pk_nt_rem_blks:
    test rcx, rcx
    jz   .Lscatter_pk_nt_next_row
.Lscatter_pk_nt_tail_blk:
    vmovupd     zmm0, [rsi]
    vcvttpd2uqq zmm0, zmm0
    vpsllvq     zmm0, zmm0, zmm4
    vpermw      zmm1, zmm5, zmm0
    vpermw      zmm2 {k2}{z}, zmm16, zmm0
    vporq       zmm1, zmm1, zmm2
    vmovdqu16   [rax] {k3}, zmm1
    lea  rsi, [rsi + 64]
    lea  rax, [rax + 50]
    dec  rcx
    jnz  .Lscatter_pk_nt_tail_blk

.Lscatter_pk_nt_next_row:
    add  rdi, r10
    inc  r13
    cmp  r13, r8
    jb   .Lscatter_pk_nt_row
.Lscatter_pk_nt_sfence:
    sfence

.Lscatter_done:
    VEC_LEAVE_FAST

// ============================================================================
// 7. Family 5, Digits and Check-Word Kernels (2): to_digits, check_n
// ============================================================================

// [22] to_digits(out_buf: rdi, words_19dig: rsi, n_words: rdx, format_text: rcx) -> rax (w0)
LOCAL_FN supi_k_to_digits
    VEC_ENTER_FAST
    sub  rsp, 128
    and  rsp, -64
    xor  r8d, r8d                       // r8 = w0 = 0
    test rdx, rdx
    jz   .Ltodig_ret

    mov  r9,  0x1FFFFFFFFFFFFFFF        // MOD_W0 = 2^61 - 1
    mov  r10, 0x0AC7230489E80004        // POW10_19_MOD_W0 = 10^19 % (2^61 - 1)
    mov  r11, rdx                       // remaining words

    test rcx, rcx
    jnz  .Ltodig_text

    // Binary packed19 format: copy 8-byte LE words while accumulating w0
.Ltodig_bin_loop:
    mov  rax, [rsi]
    mov  [rdi], rax
    // v_mod = (rax & r9) + (rax >> 61); if >= r9: -= r9
    mov  rcx, rax
    and  rcx, r9
    shr  rax, 61
    add  rcx, rax
    lea  rax, [rcx - 1]                 // dummy
    mov  rax, rcx
    sub  rax, r9
    cmovae rcx, rax

    // w0 = (w0 * POW10_19_MOD_W0 + v_mod) mod (2^61 - 1)
    mov  rdx, r8
    mulx r12, rax, r10                  // r12:rax = w0 * POW10_19_MOD_W0 (< 2^122)
    shld r12, rax, 3                    // hi = prod >> 61 (< 2^61)
    and  rax, r9                        // lo = prod & MOD_W0
    add  rax, r12
    mov  rdx, rax
    sub  rdx, r9
    cmovae rax, rdx
    add  rax, rcx
    mov  rdx, rax
    sub  rdx, r9
    cmovae rax, rdx
    mov  r8,  rax

    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 8]
    dec  r11
    jnz  .Ltodig_bin_loop
    jmp  .Ltodig_ret

    // ASCII text format: 4 words (76 ASCII bytes) per iteration via ZMM SIMD BCD
.Ltodig_text:
    mov  eax, 109951163
    vpbroadcastq zmm20, rax             // magic 10^4 (ceil(2^40 / 10000))
    mov  eax, 10000
    vpbroadcastq zmm21, rax             // 10000 u64
    mov  ax,  5243
    vpbroadcastw ymm22, eax             // magic 100 (>> 19)
    mov  ax,  100
    vpbroadcastw ymm23, eax             // 100 u16
    mov  ax,  205
    vpbroadcastw zmm24, eax             // magic 10 (>> 11)
    mov  ax,  10
    vpbroadcastw zmm25, eax             // 10 u16
    mov  eax, 0x30303030
    vpbroadcastd zmm26, eax             // '0' bytes

    mov  r13, 0x39A5652FB1137857        // magic 5^16 (s = 35)
    mov  r14, 0xABCC77118461CEFD        // magic 5^8  (s = 18)
    mov  r15, 10000000000000000         // 10^16

    cmp  r11, 4
    jb   .Ltodig_text_tail

.p2align 4
.Ltodig_text_loop4:
    xor  ebx, ebx                       // k = 0..3
.Ltodig_prep4:
    mov  rax, [rsi + 8*rbx]             // val
    // Accumulate w0 = (w0 * POW10_19_MOD_W0 + val_mod) mod MOD_W0
    mov  rcx, rax
    and  rcx, r9
    mov  rdx, rax
    shr  rdx, 61
    add  rcx, rdx
    mov  rdx, rcx
    sub  rdx, r9
    cmovae rcx, rdx

    mov  rdx, r8
    mulx r12, r8, r10
    shld r12, r8, 3
    and  r8,  r9
    add  r8,  r12
    mov  rdx, r8
    sub  rdx, r9
    cmovae r8, rdx
    add  r8,  rcx
    mov  rdx, r8
    sub  rdx, r9
    cmovae r8, rdx

    // Split val into top3 = val / 10^16 and lo16 = val % 10^16
    mov  rdx, rax
    shr  rdx, 16
    mulx r12, rcx, r13
    shr  r12, 35                        // top3 (0..999)
    mov  [rsp + 64 + 8*rbx], r12

    mov  rcx, r12
    imul rcx, r15                       // top3 * 10^16
    sub  rax, rcx                       // lo16 (0 .. 10^16 - 1)

    // Split lo16 into q8 = lo16 / 10^8 and r8_lo = lo16 % 10^8
    mov  rdx, rax
    shr  rdx, 8
    mulx r12, rcx, r14
    shr  r12, 18                        // q8
    imul rcx, r12, 100000000
    sub  rax, rcx                       // r8_lo
    mov  rcx, rbx
    shl  rcx, 4
    mov  [rsp + rcx + 0], r12
    mov  [rsp + rcx + 8], rax

    inc  ebx
    cmp  ebx, 4
    jb   .Ltodig_prep4

    // Convert 8 u64s (< 10^8) in [rsp + 0..64] -> 64 ASCII bytes in ZMM0!
    vmovdqa64 zmm0, [rsp + 0]
    vpmuludq  zmm1, zmm0, zmm20
    vpsrlq    zmm1, zmm1, 40            // a = x / 10000
    vpmullq   zmm2, zmm1, zmm21         // a * 10000 (AVX512DQ)
    vpsubq    zmm0, zmm0, zmm2          // b = x % 10000
    vpsllq    zmm0, zmm0, 16
    vporq     zmm0, zmm1, zmm0          // (b << 16) | a
    vpmovqd   ymm0, zmm0                // 16 u16s < 10000

    vpmulhuw  ymm1, ymm0, ymm22
    vpsrlw    ymm1, ymm1, 3             // hi = w / 100
    vpmullw   ymm2, ymm1, ymm23
    vpsubw    ymm0, ymm0, ymm2          // lo = w % 100
    vpsllw    ymm0, ymm0, 8
    vpor      ymm0, ymm1, ymm0          // 32 u8s < 100

    vpmovzxbw zmm0, ymm0                // 32 u16s < 100
    vpmullw   zmm1, zmm0, zmm24
    vpsrlw    zmm1, zmm1, 11            // d_hi = b / 10
    vpmullw   zmm2, zmm1, zmm25
    vpsubw    zmm0, zmm0, zmm2          // d_lo = b % 10
    vpsllw    zmm0, zmm0, 8
    vporq     zmm0, zmm1, zmm0
    vpaddb    zmm0, zmm0, zmm26         // 64 ASCII bytes across 4 XMM lanes!

    // Write 4 x (3 top ASCII bytes + 16 lower ASCII bytes) = 76 bytes
    vmovdqu   [rdi + 3],  xmm0
    vextracti32x4 [rdi + 22], zmm0, 1
    vextracti32x4 [rdi + 41], zmm0, 2
    vextracti32x4 [rdi + 60], zmm0, 3

    xor  ebx, ebx
    mov  rcx, rdi
.Ltodig_top3_loop:
    mov  eax, dword ptr [rsp + 64 + 8*rbx]
    imul edx, eax, 41
    shr  edx, 12                        // d0 = top3 / 100
    imul r12d, edx, 100
    sub  eax, r12d                      // rem (0..99)
    add  dl,  48
    mov  [rcx + 0], dl
    imul edx, eax, 205
    shr  edx, 11                        // d1 = rem / 10
    imul r12d, edx, 10
    sub  eax, r12d                      // d2 = rem % 10
    add  dl,  48
    add  al,  48
    mov  [rcx + 1], dl
    mov  [rcx + 2], al
    lea  rcx, [rcx + 19]
    inc  ebx
    cmp  ebx, 4
    jb   .Ltodig_top3_loop

    lea  rsi, [rsi + 32]
    lea  rdi, [rdi + 76]
    sub  r11, 4
    cmp  r11, 4
    jae  .Ltodig_text_loop4

.Ltodig_text_tail:
    test r11, r11
    jz   .Ltodig_ret
.Ltodig_text_loop1:
    mov  rax, [rsi]
    // w0 update
    mov  rcx, rax
    and  rcx, r9
    mov  rdx, rax
    shr  rdx, 61
    add  rcx, rdx
    mov  rdx, rcx
    sub  rdx, r9
    cmovae rcx, rdx

    mov  rdx, r8
    mulx r12, r8, r10
    shld r12, r8, 3
    and  r8,  r9
    add  r8,  r12
    mov  rdx, r8
    sub  rdx, r9
    cmovae r8, rdx
    add  r8,  rcx
    mov  rdx, r8
    sub  rdx, r9
    cmovae r8, rdx

    // Render 19 ASCII digits via XMM SIMD + 3 top digits
    mov  rdx, rax
    shr  rdx, 16
    mulx r12, rcx, r13
    shr  r12, 35                        // top3
    mov  rcx, r12
    imul rcx, r15
    sub  rax, rcx                       // lo16

    mov  ecx, r12d
    imul edx, ecx, 41
    shr  edx, 12
    imul r12d, edx, 100
    sub  ecx, r12d
    add  dl,  48
    mov  [rdi + 0], dl
    imul edx, ecx, 205
    shr  edx, 11
    imul r12d, edx, 10
    sub  ecx, r12d
    add  dl,  48
    add  cl,  48
    mov  [rdi + 1], dl
    mov  [rdi + 2], cl

    mov  rdx, rax
    shr  rdx, 8
    mulx r12, rcx, r14
    shr  r12, 18                        // q8
    imul rcx, r12, 100000000
    sub  rax, rcx                       // r8_lo
    mov  [rsp + 0], r12
    mov  [rsp + 8], rax
    vmovdqu   xmm0, [rsp + 0]
    vpmuludq  xmm1, xmm0, xmm20
    vpsrlq    xmm1, xmm1, 40
    vpmullq   xmm2, xmm1, xmm21
    vpsubq    xmm0, xmm0, xmm2
    vpsllq    xmm0, xmm0, 16
    vpor      xmm0, xmm1, xmm0
    vpmovqd   xmm0, xmm0                // 4 u16s in low 64 bits of xmm0
    vpmulhuw  xmm1, xmm0, xmm22
    vpsrlw    xmm1, xmm1, 3
    vpmullw   xmm2, xmm1, xmm23
    vpsubw    xmm0, xmm0, xmm2
    vpsllw    xmm0, xmm0, 8
    vpor      xmm0, xmm1, xmm0          // 8 u8s in low 64 bits
    vpmovzxbw xmm0, xmm0                // 8 u16s in 128 bits
    vpmullw   xmm1, xmm0, xmm24
    vpsrlw    xmm1, xmm1, 11
    vpmullw   xmm2, xmm1, xmm25
    vpsubw    xmm0, xmm0, xmm2
    vpsllw    xmm0, xmm0, 8
    vpor      xmm0, xmm1, xmm0
    vpaddb    xmm0, xmm0, xmm26
    vmovdqu   [rdi + 3], xmm0

    lea  rsi, [rsi + 8]
    lea  rdi, [rdi + 19]
    dec  r11
    jnz  .Ltodig_text_loop1

.Ltodig_ret:
    mov  rax, r8
    VEC_LEAVE_FAST

// [23] check_n(limbs: rdi, n: rsi, out_words: rdx, all_three: rcx) -> rax (w0)
// Computes w0 mod (2^61 - 1) 8 limbs/step in ZMM via shifts & additions
// (2^512 == 2^24 mod 2^61 - 1), and w1, w2 mod PRIME_LOC1, PRIME_LOC2 8 limbs/step
// in ZMM via NTT modular multiply on the two 32-bit halves of each limb.
LOCAL_FN supi_k_check_n
    VEC_ENTER_FAST
    sub  rsp, 192
    and  rsp, -64
    mov  r12, rdi                       // limbs
    mov  r13, rsi                       // n
    mov  r14, rdx                       // out_words
    mov  r15, rcx                       // all_three

    mov  r9,  0x1FFFFFFFFFFFFFFF        // MOD_W0 = 2^61 - 1
    mov  r10, 0x03FFFFFFFFFFFFFF        // (1 << 58) - 1
    xor  eax, eax                       // w0 = 0
    test r13, r13
    jz   .Lcheckn_zero_n
    test r15, r15
    jnz  .Lcheckn_all3

    // ---- Fast path: all_three == 0 (w0 only) ----
    mov  rcx, r13
    and  rcx, 7
    mov  rbx, r13
    and  rbx, -8                        // vec_n = n & !7
    jz   .Lcheckn_w0_peel_only
    test rcx, rcx
    jz   .Lcheckn_w0_vec_init

.Lcheckn_w0_peel_only:
    mov  r8,  r13
.Lcheckn_w0_peel_loop:
    cmp  r8,  rbx
    jbe  .Lcheckn_w0_vec_check
    dec  r8
    mov  rdx, [r12 + 8*r8]              // limb
    mov  rsi, rdx
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx                     // l_mod

    MOD61_SCALAR_STEP
    jmp  .Lcheckn_w0_peel_loop

.Lcheckn_w0_vec_check:
    test rbx, rbx
    jz   .Lcheckn_w0_only_done

.Lcheckn_w0_vec_init:
    vmovq        xmm0, rax
    vpbroadcastq zmm16, r9              // MOD_W0 = (1 << 61) - 1
    mov  rdx, 0x0000001FFFFFFFFF        // MASK37 = (1 << 37) - 1
    vpbroadcastq zmm17, rdx

    lea  rsi, [r12 + 8*rbx - 64]        // &limbs[vec_n - 8]
    mov  rcx, rbx
    shr  rcx, 3                         // blocks = vec_n / 8
    test cl, 1
    jz   .Lcheckn_w0_pairs
    vmovdqu64 zmm1, [rsi]
    MOD61_VEC_ODD_BODY
    sub  rsi, 64
    dec  rcx
    jz   .Lcheckn_w0_vec_done
.Lcheckn_w0_pairs:
    vpxorq    zmm18, zmm18, zmm18
    mov  edx, 0x1FFF                    // 2^13 - 1
    vpbroadcastq zmm19, rdx
.p2align 4
.Lcheckn_w0_vec_loop:
    vmovdqu64 zmm4, [rsi]
    vmovdqu64 zmm1, [rsi - 64]
    MOD61_VEC_PAIR_BODY

    sub  rsi, 128
    sub  rcx, 2
    jnz  .Lcheckn_w0_vec_loop

    vpandq    zmm2,  zmm18, zmm17
    vpsllq    zmm2,  zmm2,  24
    vpsrlq    zmm18, zmm18, 37
    vpaddq    zmm18, zmm18, zmm2
    vpaddq    zmm0,  zmm0,  zmm18
.Lcheckn_w0_vec_done:

    vmovdqa64 [rsp + 0], zmm0
    xor  eax, eax
    mov  ecx, 7
.Lcheckn_w0_hfold:
    mov  rsi, [rsp + 8*rcx]
    mov  rdx, rsi
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx

    MOD61_SCALAR_STEP
    sub  ecx, 1
    jnc  .Lcheckn_w0_hfold

.Lcheckn_w0_only_done:
    test r14, r14
    jz   .Lcheckn_ret
    mov  [r14 + 0], rax
    jmp  .Lcheckn_ret

.Lcheckn_zero_n:
    test r14, r14
    jz   .Lcheckn_ret
    mov  [r14 + 0], rax
    test r15, r15
    jz   .Lcheckn_ret
    mov  [r14 + 8], rax
    mov  [r14 + 16], rax
    jmp  .Lcheckn_ret

    // ---- Fused 1-pass w0 + w1 + w2 (all_three != 0) ----
.Lcheckn_all3:
    vxorpd xmm0, xmm0, xmm0             // acc1_top = 0.0
    vxorpd xmm1, xmm1, xmm1             // acc2_top = 0.0
    vbroadcastsd zmm24, [rip + .Lconst_p1_f64]
    vbroadcastsd zmm25, [rip + .Lconst_inv_p1_f64]
    vbroadcastsd zmm26, [rip + .Lconst_p2_f64]
    vbroadcastsd zmm27, [rip + .Lconst_inv_p2_f64]
    vbroadcastsd zmm28, [rip + .Lconst_two32_f64]
    vpxorq       zmm31, zmm31, zmm31

    mov  rbx, r13
    and  rbx, -8                        // vec_n
    mov  r8,  r13
    cmp  r8,  rbx
    je   .Lcheckn_all3_vec_check

    vmovsd xmm17, [rip + .Lconst_two64_1_f64]
    vmovsd xmm18, [rip + .Lconst_two64_2_f64]
.Lcheckn_all3_peel:
    dec  r8
    mov  r11, [r12 + 8*r8]              // limb
    // w0 scalar step
    mov  rsi, r11
    mov  rdx, r11
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx
    MOD61_SCALAR_STEP

    // w1, w2 scalar step
    mov  edx, r11d                      // lo32
    shr  r11, 32                        // hi32
    vcvtusi2sd xmm2, xmm2, rdx          // lo
    vcvtusi2sd xmm3, xmm3, r11          // hi

    vmulsd xmm4, xmm3, xmm28
    vmulsd xmm5, xmm4, xmm25
    vfmsub213sd xmm3, xmm28, xmm4
    vrndscalesd xmm5, xmm5, xmm5, 8
    vfnmadd231sd xmm4, xmm5, xmm24
    vaddsd xmm4, xmm4, xmm3
    vcmpsd k1, xmm4, xmm31, 1
    vaddsd xmm4 {k1}, xmm4, xmm24
    vaddsd xmm4, xmm4, xmm2
    vcmpsd k1, xmm4, xmm24, 13
    vsubsd xmm4 {k1}, xmm4, xmm24       // v1

    vmulsd xmm19, xmm0, xmm17
    vmulsd xmm21, xmm19, xmm25
    vfmsub213sd xmm0, xmm17, xmm19
    vrndscalesd xmm21, xmm21, xmm21, 8
    vfnmadd231sd xmm19, xmm21, xmm24
    vaddsd xmm0, xmm19, xmm0
    vcmpsd k1, xmm0, xmm31, 1
    vaddsd xmm0 {k1}, xmm0, xmm24
    vaddsd xmm0, xmm0, xmm4
    vcmpsd k1, xmm0, xmm24, 13
    vsubsd xmm0 {k1}, xmm0, xmm24

    vcvtusi2sd xmm3, xmm3, r11          // hi
    vmulsd xmm4, xmm3, xmm28
    vmulsd xmm5, xmm4, xmm27
    vfmsub213sd xmm3, xmm28, xmm4
    vrndscalesd xmm5, xmm5, xmm5, 8
    vfnmadd231sd xmm4, xmm5, xmm26
    vaddsd xmm4, xmm4, xmm3
    vcmpsd k1, xmm4, xmm31, 1
    vaddsd xmm4 {k1}, xmm4, xmm26
    vaddsd xmm4, xmm4, xmm2
    vcmpsd k1, xmm4, xmm26, 13
    vsubsd xmm4 {k1}, xmm4, xmm26       // v2

    vmulsd xmm19, xmm1, xmm18
    vmulsd xmm21, xmm19, xmm27
    vfmsub213sd xmm1, xmm18, xmm19
    vrndscalesd xmm21, xmm21, xmm21, 8
    vfnmadd231sd xmm19, xmm21, xmm26
    vaddsd xmm1, xmm19, xmm1
    vcmpsd k1, xmm1, xmm31, 1
    vaddsd xmm1 {k1}, xmm1, xmm26
    vaddsd xmm1, xmm1, xmm4
    vcmpsd k1, xmm1, xmm26, 13
    vsubsd xmm1 {k1}, xmm1, xmm26

    cmp  r8,  rbx
    ja   .Lcheckn_all3_peel

.Lcheckn_all3_vec_check:
    mov  r11, rax                       // save peel w0 in r11
    test rbx, rbx
    jz   .Lcheckn_loc_store

    // Save Windows callee-saved xmm6..xmm9 only on this all3 vector path
.if SUPI_OS == 1
    vmovdqa [rsp + 128], xmm6
    vmovdqa [rsp + 144], xmm7
    vmovdqa [rsp + 160], xmm8
    vmovdqa [rsp + 176], xmm9
.endif

    // Initialize vector accumulators: lane 0 gets peel top, lanes 1..7 zeroed
    vmovq xmm6, xmm0                    // a1_lo = acc1_top in lane 0
    vmovq xmm8, xmm1                    // a2_lo = acc2_top in lane 0
    vmovq xmm0, r11                     // w0_lo = peel w0 in lane 0

    vpbroadcastq zmm16, r9              // MOD_W0 = (1 << 61) - 1
    mov  rdx, 0x0000001FFFFFFFFF        // MASK37 = (1 << 37) - 1
    vpbroadcastq zmm17, rdx
    mov  eax, 0xFFFFFFFF
    vpbroadcastq zmm23, rax             // low 32-bit mask
    vbroadcastsd zmm29, [rip + .Lconst_p1_hi_f64]
    vbroadcastsd zmm30, [rip + .Lconst_p2_hi_f64]

    lea  rsi, [r12 + 8*rbx - 64]
    mov  rcx, rbx
    shr  rcx, 3                         // blocks = vec_n / 8
    test cl, 1
    jz   .Lcheckn_all3_pairs_init

    // Odd leading block (8 limbs) using centered w512_1, w512_2
    vbroadcastsd zmm21, [rip + .Lconst_w512_1_f64]
    vbroadcastsd zmm22, [rip + .Lconst_w512_2_f64]
    vmovdqu64  zmm1, [rsi]
    vpandq     zmm2, zmm1, zmm23
    vpsrlq     zmm3, zmm1, 32
    vcvtuqq2pd zmm2, zmm2               // lo32
    vcvtuqq2pd zmm3, zmm3               // hi32
    vmulpd     zmm3, zmm3, zmm28        // h = hi32 * 2^32 (exact)

    // w1 odd: v1 = (h - q1*p1_hi) + (lo - q1); a1_lo = lazy_mul_add(a1_lo, w512_1, v1)
    vmulpd       zmm4, zmm3, zmm25
    vrndscalepd  zmm4, zmm4, 8          // q1
    vmovapd      zmm5, zmm3
    vfnmadd231pd zmm5, zmm4, zmm29      // h - q1 * p1_hi
    vsubpd       zmm4, zmm2, zmm4       // lo - q1
    vaddpd       zmm5, zmm5, zmm4       // v1
    vmulpd       zmm4, zmm6, zmm21      // hp
    vfmsub213pd  zmm6, zmm21, zmm4      // lp
    vmulpd       zmm20, zmm4, zmm25
    vrndscalepd  zmm20, zmm20, 8        // q
    vfnmadd231pd zmm4, zmm20, zmm24     // hp - q*p1
    vaddpd       zmm6, zmm4, zmm6       // r
    vaddpd       zmm6, zmm6, zmm5       // a1_lo

    // w2 odd: v2 = (h - q2*p2_hi) + (lo - q2); a2_lo = lazy_mul_add(a2_lo, w512_2, v2)
    vmulpd       zmm4, zmm3, zmm27
    vrndscalepd  zmm4, zmm4, 8          // q2
    vfnmadd231pd zmm3, zmm4, zmm30      // h - q2 * p2_hi
    vsubpd       zmm4, zmm2, zmm4       // lo - q2
    vaddpd       zmm3, zmm3, zmm4       // v2
    vmulpd       zmm4, zmm8, zmm22      // hp
    vfmsub213pd  zmm8, zmm22, zmm4      // lp
    vmulpd       zmm20, zmm4, zmm27
    vrndscalepd  zmm20, zmm20, 8        // q
    vfnmadd231pd zmm4, zmm20, zmm26     // hp - q*p2
    vaddpd       zmm8, zmm4, zmm8       // r
    vaddpd       zmm8, zmm8, zmm3       // a2_lo

    // w0 odd (zmm1 still intact!)
    MOD61_VEC_ODD_BODY
    sub  rsi, 64
    dec  rcx
    jz   .Lcheckn_all3_vec_done

.Lcheckn_all3_pairs_init:
    vpxorq       zmm18, zmm18, zmm18    // w0_hi = 0
    vxorpd       zmm7,  zmm7,  zmm7     // a1_hi = 0
    vxorpd       zmm9,  zmm9,  zmm9     // a2_hi = 0
    mov  edx, 0x1FFF                    // 2^13 - 1
    vpbroadcastq zmm19, rdx
    vbroadcastsd zmm21, [rip + .Lconst_w1024_1_f64]
    vbroadcastsd zmm22, [rip + .Lconst_w1024_2_f64]

.p2align 4
.Lcheckn_all3_pair_loop:
    vmovdqu64  zmm4, [rsi]              // upper 8 limbs
    vmovdqu64  zmm1, [rsi - 64]         // lower 8 limbs

    // --- Upper 8 limbs (zmm4) into a1_hi (zmm7) and a2_hi (zmm9) ---
    vpandq     zmm2, zmm4, zmm23
    vpsrlq     zmm3, zmm4, 32
    vcvtuqq2pd zmm2, zmm2               // lo_hi
    vcvtuqq2pd zmm3, zmm3               // hi_hi
    vmulpd     zmm3, zmm3, zmm28        // h_hi = hi_hi * 2^32

    vmulpd       zmm5, zmm3, zmm25
    vrndscalepd  zmm5, zmm5, 8          // q1_hi
    vmovapd      zmm17, zmm3
    vfnmadd231pd zmm17, zmm5, zmm29     // h - q1*p1_hi
    vsubpd       zmm5, zmm2, zmm5       // lo - q1
    vaddpd       zmm17, zmm17, zmm5     // v1_hi
    vmulpd       zmm5, zmm7, zmm21      // hp1_hi
    vfmsub213pd  zmm7, zmm21, zmm5      // lp1_hi
    vmulpd       zmm20, zmm5, zmm25
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd zmm5, zmm20, zmm24
    vaddpd       zmm7, zmm5, zmm7
    vaddpd       zmm7, zmm7, zmm17      // a1_hi

    vmulpd       zmm5, zmm3, zmm27
    vrndscalepd  zmm5, zmm5, 8          // q2_hi
    vfnmadd231pd zmm3, zmm5, zmm30      // h - q2*p2_hi
    vsubpd       zmm5, zmm2, zmm5       // lo - q2
    vaddpd       zmm3, zmm3, zmm5       // v2_hi
    vmulpd       zmm5, zmm9, zmm22      // hp2_hi
    vfmsub213pd  zmm9, zmm22, zmm5      // lp2_hi
    vmulpd       zmm20, zmm5, zmm27
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd zmm5, zmm20, zmm26
    vaddpd       zmm9, zmm5, zmm9
    vaddpd       zmm9, zmm9, zmm3       // a2_hi

    // --- Lower 8 limbs (zmm1) into a1_lo (zmm6) and a2_lo (zmm8) ---
    vpandq     zmm2, zmm1, zmm23
    vpsrlq     zmm3, zmm1, 32
    vcvtuqq2pd zmm2, zmm2               // lo_lo
    vcvtuqq2pd zmm3, zmm3               // hi_lo
    vmulpd     zmm3, zmm3, zmm28        // h_lo = hi_lo * 2^32

    vmulpd       zmm5, zmm3, zmm25
    vrndscalepd  zmm5, zmm5, 8          // q1_lo
    vmovapd      zmm17, zmm3
    vfnmadd231pd zmm17, zmm5, zmm29
    vsubpd       zmm5, zmm2, zmm5
    vaddpd       zmm17, zmm17, zmm5     // v1_lo
    vmulpd       zmm5, zmm6, zmm21      // hp1_lo
    vfmsub213pd  zmm6, zmm21, zmm5      // lp1_lo
    vmulpd       zmm20, zmm5, zmm25
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd zmm5, zmm20, zmm24
    vaddpd       zmm6, zmm5, zmm6
    vaddpd       zmm6, zmm6, zmm17      // a1_lo

    vmulpd       zmm5, zmm3, zmm27
    vrndscalepd  zmm5, zmm5, 8          // q2_lo
    vfnmadd231pd zmm3, zmm5, zmm30
    vsubpd       zmm5, zmm2, zmm5
    vaddpd       zmm3, zmm3, zmm5       // v2_lo
    vmulpd       zmm5, zmm8, zmm22      // hp2_lo
    vfmsub213pd  zmm8, zmm22, zmm5      // lp2_lo
    vmulpd       zmm20, zmm5, zmm27
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd zmm5, zmm20, zmm26
    vaddpd       zmm8, zmm5, zmm8
    vaddpd       zmm8, zmm8, zmm3       // a2_lo

    // --- Fused w0 pair update on intact zmm4, zmm1 ---
    MOD61_VEC_PAIR_BODY

    sub  rsi, 128
    sub  rcx, 2
    jnz  .Lcheckn_all3_pair_loop

    // Join upper & lower sets: w0 += w0_hi * 2^512; a1 += a1_hi * w512_1; a2 += a2_hi * w512_2
    mov  rdx, 0x0000001FFFFFFFFF
    vpbroadcastq zmm17, rdx
    vpandq    zmm2,  zmm18, zmm17
    vpsllq    zmm2,  zmm2,  24
    vpsrlq    zmm18, zmm18, 37
    vpaddq    zmm18, zmm18, zmm2
    vpaddq    zmm0,  zmm0,  zmm18

    vbroadcastsd zmm21, [rip + .Lconst_w512_1_f64]
    vbroadcastsd zmm22, [rip + .Lconst_w512_2_f64]
    vmulpd       zmm4, zmm7, zmm21
    vfmsub213pd  zmm7, zmm21, zmm4
    vmulpd       zmm20, zmm4, zmm25
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd zmm4, zmm20, zmm24
    vaddpd       zmm7, zmm4, zmm7
    vaddpd       zmm6, zmm6, zmm7       // a1 = a1_lo + a1_hi * w512_1

    vmulpd       zmm4, zmm9, zmm22
    vfmsub213pd  zmm9, zmm22, zmm4
    vmulpd       zmm20, zmm4, zmm27
    vrndscalepd  zmm20, zmm20, 8
    vfnmadd231pd zmm4, zmm20, zmm26
    vaddpd       zmm9, zmm4, zmm9
    vaddpd       zmm8, zmm8, zmm9       // a2 = a2_lo + a2_hi * w512_2

.Lcheckn_all3_vec_done:
    // Exact canonical reduction of a1 (zmm6) into [0, p1) and a2 (zmm8) into [0, p2)
    vpxorq       zmm31, zmm31, zmm31
    vmulpd       zmm2, zmm6, zmm25
    vrndscalepd  zmm2, zmm2, 8
    vfnmadd231pd zmm6, zmm2, zmm24
    vcmppd       k1, zmm6, zmm31, 1
    vaddpd       zmm6 {k1}, zmm6, zmm24
    vcmppd       k1, zmm6, zmm24, 13
    vsubpd       zmm6 {k1}, zmm6, zmm24

    vmulpd       zmm2, zmm8, zmm27
    vrndscalepd  zmm2, zmm2, 8
    vfnmadd231pd zmm8, zmm2, zmm26
    vcmppd       k1, zmm8, zmm31, 1
    vaddpd       zmm8 {k1}, zmm8, zmm26
    vcmppd       k1, zmm8, zmm26, 13
    vsubpd       zmm8 {k1}, zmm8, zmm26

    // Horizontal fold w0 (zmm0) -> r11
    vmovdqa64 [rsp + 0], zmm0
    xor  eax, eax
    mov  ecx, 7
.Lcheckn_all3_w0_hfold:
    mov  rsi, [rsp + 8*rcx]
    mov  rdx, rsi
    and  rsi, r9
    shr  rdx, 61
    add  rsi, rdx
    mov  rdx, rsi
    sub  rdx, r9
    cmovae rsi, rdx
    MOD61_SCALAR_STEP
    sub  ecx, 1
    jnc  .Lcheckn_all3_w0_hfold
    mov  r11, rax

    // Store a1, a2 lanes to stack and restore Windows xmm6..xmm9
    vmovapd [rsp + 0],  zmm6
    vmovapd [rsp + 64], zmm8
.if SUPI_OS == 1
    vmovdqa xmm6, [rsp + 128]
    vmovdqa xmm7, [rsp + 144]
    vmovdqa xmm8, [rsp + 160]
    vmovdqa xmm9, [rsp + 176]
.endif

    // Horizontally fold lanes k = 7 down to 0 for acc1 and acc2
    vxorpd  xmm0, xmm0, xmm0
    vxorpd  xmm1, xmm1, xmm1
    vmovsd  xmm17, [rip + .Lconst_two64_1_f64]
    vmovsd  xmm18, [rip + .Lconst_two64_2_f64]
    mov     ecx, 7
.Lcheckn_loc_hfold:
    vmovsd xmm4, [rsp + 0 + 8*rcx]
    vmulsd xmm19, xmm0, xmm17
    vmulsd xmm21, xmm19, xmm25
    vfmsub213sd xmm0, xmm17, xmm19
    vrndscalesd xmm21, xmm21, xmm21, 8
    vfnmadd231sd xmm19, xmm21, xmm24
    vaddsd xmm0, xmm19, xmm0
    vcmpsd k1, xmm0, xmm31, 1
    vaddsd xmm0 {k1}, xmm0, xmm24
    vaddsd xmm0, xmm0, xmm4
    vcmpsd k1, xmm0, xmm24, 13
    vsubsd xmm0 {k1}, xmm0, xmm24

    vmovsd xmm5, [rsp + 64 + 8*rcx]
    vmulsd xmm19, xmm1, xmm18
    vmulsd xmm21, xmm19, xmm27
    vfmsub213sd xmm1, xmm18, xmm19
    vrndscalesd xmm21, xmm21, xmm21, 8
    vfnmadd231sd xmm19, xmm21, xmm26
    vaddsd xmm1, xmm19, xmm1
    vcmpsd k1, xmm1, xmm31, 1
    vaddsd xmm1 {k1}, xmm1, xmm26
    vaddsd xmm1, xmm1, xmm5
    vcmpsd k1, xmm1, xmm26, 13
    vsubsd xmm1 {k1}, xmm1, xmm26

    sub  ecx, 1
    jnc  .Lcheckn_loc_hfold

.Lcheckn_loc_store:
    mov  rax, r11                       // restore w0
    test r14, r14
    jz   .Lcheckn_ret
    vcvttsd2usi r8, xmm0
    vcvttsd2usi r9, xmm1
    mov  [r14 + 0],  rax                // w0
    mov  [r14 + 8],  r8                 // w1
    mov  [r14 + 16], r9                 // w2
.Lcheckn_ret:
    VEC_LEAVE_FAST

// ============================================================================
// 8. Read-Only Constants
// ============================================================================

RODATA_SECTION

.p2align 6
.Lvmb_perm_d:
    .long 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13
.Lvmb_shuf_in:
    .byte 0, 1, 2, 3, 4, 5, 6, 0x80, 7, 8, 9, 10, 11, 12, 13, 0x80
    .byte 2, 3, 4, 5, 6, 7, 8, 0x80, 9, 10, 11, 12, 13, 14, 15, 0x80
    .byte 0, 1, 2, 3, 4, 5, 6, 0x80, 7, 8, 9, 10, 11, 12, 13, 0x80
    .byte 2, 3, 4, 5, 6, 7, 8, 0x80, 9, 10, 11, 12, 13, 14, 15, 0x80
.Lvmb_il_lo:
    .quad 0, 8, 1, 9, 2, 10, 3, 11
.Lvmb_il_hi:
    .quad 4, 12, 5, 13, 6, 14, 7, 15
.Lvmb_even:
    .quad 0, 2, 4, 6, 8, 10, 12, 14
.Lvmb_odd:
    .quad 1, 3, 5, 7, 9, 11, 13, 15
.Lvmb_m28:
    .quad 0x0FFFFFFF
.Lvmb_m56:
    .quad 0x00FFFFFFFFFFFFFF
.Lvmb_shuf_out:
    .byte 0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 0x80, 0x80
    .p2align 6
.Lconst_idx_even:
    .quad 0, 2, 4, 6, 8, 10, 12, 14
.Lconst_idx_odd:
    .quad 1, 3, 5, 7, 9, 11, 13, 15
// fft_carry in one pass. The pairs of digits of two registers (lanes 0, 1, 4, 5 of each) half
// by half; from the pieces of four pairs a half (low pieces in the first table, high pieces in
// the second) to the half's limbs 0, 1, 2; and the lane of each half that holds the limb in the
// making after two and after three limbs were completed.
.Lconst_fy_gather:
    .quad 0, 4, 8, 12, 1, 5, 9, 13
.Lconst_fy_idx1:
    .quad 0, 2, 10, 0, 4, 6, 14, 0
.Lconst_fy_idx2_two:
    .quad 1, 9, 11, 0, 5, 13, 15, 0
.Lconst_fy_idx2_three:
    .quad 1, 9, 3, 0, 5, 13, 7, 0
.Lconst_fy_acc:
    .quad 2, 0, 0, 0, 6, 0, 0, 0
    .quad 3, 0, 0, 0, 7, 0, 0, 0
.Lconst_idx_00001111:
    .quad 0, 0, 0, 0, 1, 1, 1, 1
.Lconst_idx_00112233:
    .quad 0, 0, 1, 1, 2, 2, 3, 3
.Lconst_idx_interleave_lo:
    .quad 0, 8, 1, 9, 2, 10, 3, 11
.Lconst_idx_interleave_hi:
    .quad 4, 12, 5, 13, 6, 14, 7, 15
.Lconst_idx_pair_lo:
    .quad 0, 1, 8, 9, 4, 5, 12, 13
.Lconst_idx_pair_hi:
    .quad 2, 3, 10, 11, 6, 7, 14, 15
.Lconst_idx_bot_fwd_lo:
    .quad 0, 8, 1, 9, 4, 12, 5, 13
.Lconst_idx_bot_fwd_hi:
    .quad 2, 10, 3, 11, 6, 14, 7, 15
.Lconst_idx_bot_inv_lo:
    .quad 0, 2, 8, 10, 4, 6, 12, 14
.Lconst_idx_bot_inv_hi:
    .quad 1, 3, 9, 11, 5, 7, 13, 15
.Lconst_fft_neg_im:
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
.Lconst_fft_neg_re:
    .quad 0x8000000000000000, 0x0000000000000000
    .quad 0x8000000000000000, 0x0000000000000000
    .quad 0x8000000000000000, 0x0000000000000000
    .quad 0x8000000000000000, 0x0000000000000000

.Lconst_pack50_shifts:
    .quad 0, 2, 4, 6, 8, 10, 12, 14

.Lconst_unpack50_permw:
    .short 0, 1, 2, 3
    .short 3, 4, 5, 6
    .short 6, 7, 8, 9
    .short 9, 10, 11, 12
    .short 12, 13, 14, 15
    .short 15, 16, 17, 18
    .short 18, 19, 20, 21
    .short 21, 22, 23, 24

.Lconst_unpack50_permw1:
    .short 1, 2, 3, 4
    .short 4, 5, 6, 7
    .short 7, 8, 9, 10
    .short 10, 11, 12, 13
    .short 13, 14, 15, 16
    .short 16, 17, 18, 19
    .short 19, 20, 21, 22
    .short 22, 23, 24, 25

.Lconst_unpack50_permw2:
    .short 2, 3, 4, 5
    .short 5, 6, 7, 8
    .short 8, 9, 10, 11
    .short 11, 12, 13, 14
    .short 14, 15, 16, 17
    .short 17, 18, 19, 20
    .short 20, 21, 22, 23
    .short 23, 24, 25, 26

.Lconst_unpack50_permw3:
    .short 3, 4, 5, 6
    .short 6, 7, 8, 9
    .short 9, 10, 11, 12
    .short 12, 13, 14, 15
    .short 15, 16, 17, 18
    .short 18, 19, 20, 21
    .short 21, 22, 23, 24
    .short 24, 25, 26, 27

.Lconst_pack50_perm_a:
    .short 0, 1, 2, 3
    .short 5, 6, 7
    .short 9, 10, 11
    .short 13, 14, 15
    .short 17, 18, 19
    .short 21, 22, 23
    .short 25, 26, 27
    .short 29, 30, 31
    .short 0, 0, 0, 0, 0, 0, 0

.Lconst_pack50_perm_b:
    .short 0, 0, 0, 4
    .short 0, 0, 8
    .short 0, 0, 12
    .short 0, 0, 16
    .short 0, 0, 20
    .short 0, 0, 24
    .short 0, 0, 28
    .short 0, 0, 0
    .short 0, 0, 0, 0, 0, 0, 0

.Lconst_pack50_perm_a1:
    .short 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26, 27, 29, 30, 31
    .short 0, 0, 0, 0, 0, 0, 0
    .short 0, 1, 2, 3, 5, 6, 7

.Lconst_pack50_perm_a2:
    .short 18, 19, 21, 22, 23, 25, 26, 27, 29, 30, 31
    .short 0, 0, 0, 0, 0, 0, 0
    .short 0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17

.Lconst_pack50_perm_a3:
    .short 27, 29, 30, 31
    .short 0, 0, 0, 0, 0, 0, 0
    .short 0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26

.Lconst_pack50_perm_b1:
    .short 0, 0, 12, 0, 0, 16, 0, 0, 20, 0, 0, 24, 0, 0, 28, 0, 0, 0
    .short 0, 0, 0, 0, 0, 0, 0
    .short 0, 0, 0, 4, 0, 0, 8

.Lconst_pack50_perm_b2:
    .short 0, 20, 0, 0, 24, 0, 0, 28, 0, 0, 0
    .short 0, 0, 0, 0, 0, 0, 0
    .short 0, 0, 0, 4, 0, 0, 8, 0, 0, 12, 0, 0, 16, 0

.Lconst_pack50_perm_b3:
    .short 28, 0, 0, 0
    .short 0, 0, 0, 0, 0, 0, 0
    .short 0, 0, 0, 4, 0, 0, 8, 0, 0, 12, 0, 0, 16, 0, 0, 20, 0, 0, 24, 0, 0

    .p2align 3
.Lconst_p1_f64:
    .quad 0x4303E00000000008            // PRIME_LOC1 = (159 << 42) + 1
.Lconst_p1_hi_f64:
    .quad 0x4303E00000000000            // 159 << 42 (exact 8-bit mantissa)
.Lconst_inv_p1_f64:
    .quad 0x3CD9C2D14EE4A0F7            // 1.0 / PRIME_LOC1
.Lconst_p2_f64:
    .quad 0x42FCC00000000010            // PRIME_LOC2 = (115 << 42) + 1
.Lconst_p2_hi_f64:
    .quad 0x42FCC00000000000            // 115 << 42 (exact 7-bit mantissa)
.Lconst_inv_p2_f64:
    .quad 0x3CE1CF06ADA28113            // 1.0 / PRIME_LOC2
.Lconst_two32_f64:
    .quad 0x41F0000000000000            // 2^32
.Lconst_two64_1_f64:
    .quad 0x42E57FFFFFF31EA0            // 2^64 % PRIME_LOC1
.Lconst_two64_2_f64:
    .quad 0x42D7FFFFFFDC6200            // 2^64 % PRIME_LOC2
.Lconst_w512_1_f64:
    .quad 0x42D61A5A9F0F3300            // centered 2^512 mod PRIME_LOC1
.Lconst_w512_2_f64:
    .quad 0xC2BAB15A86DCD600            // centered 2^512 mod PRIME_LOC2 (-29349030321366)
.Lconst_w1024_1_f64:
    .quad 0xC2AC9CDC98964000            // centered 2^1024 mod PRIME_LOC1 (-15730020731680)
.Lconst_w1024_2_f64:
    .quad 0x42EB163C08990840            // centered 2^1024 mod PRIME_LOC2 (+238258483415106)
