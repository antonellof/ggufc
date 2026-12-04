/* Links weights.bin into read only data as the symbol m_weights.
 * WEIGHTS_BIN is the path, passed with -DWEIGHTS_BIN="\"path\"". */
#ifndef WEIGHTS_BIN
#error "define WEIGHTS_BIN"
#endif

#if defined(__APPLE__)
    .section __TEXT,__const
    .globl _m_weights
    .globl _m_weights_end
    .p2align 6
_m_weights:
    .incbin WEIGHTS_BIN
_m_weights_end:
#else
    .section .rodata.weights,"a",%progbits
    .globl m_weights
    .globl m_weights_end
    .type m_weights, %object
    .balign 64
m_weights:
    .incbin WEIGHTS_BIN
m_weights_end:
    .size m_weights, m_weights_end - m_weights
    .section .note.GNU-stack,"",%progbits
#endif
