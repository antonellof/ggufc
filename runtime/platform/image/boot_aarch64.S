/* Boot stub of the image platform: an arm64 Linux Image header (so QEMU -kernel and
 * U-Boot booti load it like a kernel), then register setup and the jump to C.
 * Entry: MMU off, x0 = physical address of the device tree, at EL2 or EL1.
 * m_secondary_entry: where PSCI CPU_ON starts the worker cores of a multicore model,
 * MMU off, x0 = the core index (the context id core 0 passed), at EL2 or EL1.
 * m_spin_entry: where a spin table (Raspberry Pi firmware) releases a worker core, with
 * no argument: it takes its index from m_spin_core, echoes it in m_spin_ack (MMU and
 * caches off: straight to memory, core 0 cleans its lines) and joins the path above.
 * The only assembly besides weights.S. */

/* EL2 -> EL1 (EL1 is AArch64, no timer, FP or SIMD traps, MMU off), then to label */
.macro to_el1 label
    mrs     x1, CurrentEL
    ubfx    x1, x1, #2, #2
    cmp     x1, #2
    b.ne    \label
    mov     x1, #(1 << 31)          /* HCR_EL2.RW */
    msr     hcr_el2, x1
    mrs     x1, cnthctl_el2
    orr     x1, x1, #3              /* EL1PCTEN, EL1PCEN */
    msr     cnthctl_el2, x1
    msr     cntvoff_el2, xzr
    mov     x1, #0x33ff
    msr     cptr_el2, x1
    msr     hstr_el2, xzr
    ldr     x1, =0x30d00800         /* SCTLR_EL1: RES1 bits only */
    msr     sctlr_el1, x1
    mov     x1, #0x3c5              /* EL1h, DAIF masked */
    msr     spsr_el2, x1
    adr     x1, \label
    msr     elr_el2, x1
    eret
.endm

    .section .text.head, "ax"
    .global _start
_start:
    b       entry                   /* code0 */
    nop                             /* code1 */
    .quad   M_TEXT_OFFSET           /* text_offset: load address - 2 MiB aligned base */
    .quad   __image_size            /* image_size, .bss included */
    .quad   0x2                     /* flags: little endian, 4K pages, 2 MiB aligned base */
    .quad   0, 0, 0                 /* res2..res4 */
    .ascii  "ARM\x64"               /* magic */
    .long   0                       /* res5 */

entry:
    mrs     x20, cntvct_el0         /* entry timestamp, before anything else */
    mov     x19, x0                 /* device tree */
    to_el1  at_el1

at_el1:
    mov     x1, #(3 << 20)          /* CPACR_EL1.FPEN: FP and SIMD on */
    msr     cpacr_el1, x1
    isb
    adrp    x1, __stack_top
    add     x1, x1, :lo12:__stack_top
    mov     sp, x1
    /* zero .bss (small: page tables, stack, statics; the model context is not in it) */
    adrp    x1, __bss_start
    add     x1, x1, :lo12:__bss_start
    adrp    x2, __bss_end
    add     x2, x2, :lo12:__bss_end
1:  cmp     x1, x2
    b.hs    2f
    stp     xzr, xzr, [x1], #16
    b       1b
2:  mov     x0, x19
    mov     x1, x20
    bl      m_platform_main
3:  wfe
    b       3b

    .global m_spin_entry
m_spin_entry:
    adrp    x1, m_spin_core
    add     x1, x1, :lo12:m_spin_core
    ldr     x0, [x1]
    adrp    x2, m_spin_ack
    add     x2, x2, :lo12:m_spin_ack
    str     x0, [x2]
    dsb     sy
    b       m_secondary_entry

    /* worker cores: own stack below __wstack_top, M_STACK_BYTES each, then C */
    .global m_secondary_entry
m_secondary_entry:
    mov     x19, x0                 /* core index, 1 .. M_CORES - 1 */
    to_el1  sec_el1
sec_el1:
    mov     x1, #(3 << 20)          /* CPACR_EL1.FPEN */
    msr     cpacr_el1, x1
    isb
    adrp    x1, __wstack_top
    add     x1, x1, :lo12:__wstack_top
    ldr     x2, =M_STACK_BYTES
    sub     x3, x19, #1
    msub    x1, x2, x3, x1          /* top - (core - 1) * M_STACK_BYTES */
    mov     sp, x1
    mov     x0, x19
    bl      m_platform_secondary
5:  wfe
    b       5b
