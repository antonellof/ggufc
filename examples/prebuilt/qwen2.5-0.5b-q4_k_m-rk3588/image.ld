/* Memory layout of the image platform. M_LOAD_ADDR (where the loader puts the image:
 * 2 MiB aligned DRAM base + text_offset) comes from the target profile through
 * --defsym. Code and tables first, the weights in their own 2 MiB aligned region (mapped
 * read only with block descriptors), then .bss (zeroed by the boot stub) and the model
 * context (not zeroed: m_init sets every field that is read before it is written). */
ENTRY(_start)

SECTIONS
{
    . = M_LOAD_ADDR;
    __image_start = .;
    .text : {
        KEEP(*(.text.head))
        *(.text .text.*)
    }
    .rodata : ALIGN(64) {
        *(EXCLUDE_FILE(*weights.o) .rodata EXCLUDE_FILE(*weights.o) .rodata.*)
    }
    .data : ALIGN(64) {
        *(.data .data.* .sdata*)
    }
    . = ALIGN(0x200000);
    __weights_start = .;
    .weights : {
        KEEP(*(.rodata.weights))
    }
    __weights_end = .;
    . = ALIGN(0x200000);
    __bss_start = .;
    .bss (NOLOAD) : {
        *(.bss .bss.* .sbss* COMMON)
        . = ALIGN(16);
        __stack_bottom = .;
        . += M_STACK_BYTES;
        __stack_top = .;
    }
    . = ALIGN(16);
    __bss_end = .;
    .noinit (NOLOAD) : ALIGN(64) {
        *(.noinit .noinit.*)
    }
    /* stacks of the worker cores of a multicore model (M_CORES - 1), and of the moved
     * main core, not zeroed */
    .stacks (NOLOAD) : ALIGN(16) {
        __wstack_bottom = .;
        . += M_STACK_BYTES * (M_CORES - 1);
        __wstack_top = .;
        /* the main core's stack when the image moves off the boot CPU (M_CPU_LIST):
         * core index 0, so top - (0 - 1) * M_STACK_BYTES, above __wstack_top */
        . += M_STACK_BYTES * M_MAIN_STACK;
        __mstack_top = .;
    }
    . = ALIGN(0x200000);
    __image_end = .;
    __image_size = __image_end - __image_start;

    /DISCARD/ : {
        *(.comment .note* .eh_frame* .ARM.attributes)
    }
}
