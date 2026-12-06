/* Image platform (aarch64): the compiled model as the kernel. Entered from
 * boot_aarch64.S at EL1 with the MMU off; sets up translation (identity map, RAM in
 * 2 MiB blocks with the weights read only, devices below), reads the device tree,
 * answers on the console and optionally powers off through PSCI.
 *
 * Bootargs (device tree /chosen, QEMU -append, U-Boot bootargs), space separated:
 *   max_tokens=N   tokens to generate per answer (default 256)
 *   shutdown=1     power off after the first answer (PSCI SYSTEM_OFF)
 *   hash=1         after each answer print the generated ids and a CRC32 chained over
 *                  the logits of every step (compared bit for bit with the hosted build)
 *   voice=1        (chat + voice) speak every answer
 *   audio=ADDR,N   (speech recognizer, voice agent) transcribe N float32 16 kHz samples
 *                  that the boot loader put at ADDR (hex; QEMU -device
 *                  loader,file=..,addr=..,force-raw=on); a voice agent answers the transcript
 *   listen=S       (speech recognizer, voice agent) the same, recorded from virtio-sound
 *   bb=ADDR        the blackboard shared with other images and the host (bb.h): ADDR
 *                  starts a memory node of its own; bbping=AREA[,N] posts N events as
 *                  that area and prints the others' (a test of the sharing)
 *   talk=1         (voice agent) realtime voice chat: listen, answer, speak, repeat;
 *                  micfile=ADDR,N takes the microphone from N float32 16 kHz samples in RAM;
 *                  with ears=1 and bb= the image is the robot's ears and voice: it posts
 *                  what it heard (BB_HEARD) and speaks the reply another area posts
 *                  (BB_SAY) instead of answering with its own chat model
 *   drive=ADDR     (decision models) drive the simulator on the console (drive.c,
 *                  tests/drive/sim.py): the reflex loop on one more CPU than the model's,
 *                  the model's core 0 on this one; the simulator writes each camera frame
 *                  (M_SEE_W x M_SEE_H RGB8) at ADDR (hex) in RAM, the DMA buffer of a
 *                  camera (QEMU: guest RAM in a shared file the simulator maps)
 *   prompt=TEXT    the question; must be last, takes the rest of the line. Without it
 *                  the image reads questions from the console, one per line, as one
 *                  conversation (the KV cache keeps the turns; "/reset" starts over,
 *                  a full context starts a new conversation;
 *                  "/off" powers off through PSCI, or halts without it).
 *
 * Weights: linked into the image (weights.S), or with M_WEIGHTS_EXTERNAL loaded by the
 * boot loader as the initrd (QEMU -initrd, U-Boot booti <img> <initrd> <dtb>); then the
 * image checks the initrd's size, alignment and CRC-32 against the values compiled into
 * model.h and halts on a mismatch before any weight is read.
 *
 * Multicore models (M_CORES > 1): core 0 starts M_CORES - 1 more CPUs of the device
 * tree's /cpus, with PSCI CPU_ON at m_secondary_entry (boot_aarch64.S), or for a CPU
 * whose enable-method is "spin-table" (Raspberry Pi firmware) by writing m_spin_entry
 * to its cpu-release-addr; each enables the MMU on core 0's tables and runs m_worker.
 * The image halts if they do not come up. shutdown=1 needs PSCI; without it the image
 * halts after the answer.
 *
 * No heap, no recursion, no libc. Compiled with -mstrict-align (it runs before the MMU
 * is on). Constants M_RAM_BASE, M_UART_BASE come from the target profile. */
#include <stddef.h>
#include <stdint.h>

#ifdef M_NO_MODEL /* an image with no model: an area of the blackboard only (M_AREA_*) */
#define M_CORES 1
#else
#include "model.h"
#endif
#include "bb.h" /* the blackboard shared with other programs (bb=ADDR) */
#ifdef M_SAY_SUB
#include "say.h" /* the TTS model linked next to this one (chat + voice) */
#endif
#ifdef M_LISTEN_SUB
#include "listen.h" /* the speech recognizer linked next to this one (voice agent) */
#define AUD_RATE LISTEN_RATE
#define AUD_MAX LISTEN_MAX_SAMPLES
#elif defined(M_HEAR)
#define AUD_RATE M_HEAR_RATE
#define AUD_MAX M_HEAR_MAX_SAMPLES
#endif

#ifdef M_WEIGHTS_EXTERNAL
#include <arm_acle.h>
const unsigned char *m_weights_base;
#endif

#define SYSREG_READER(r)                              \
    static uint64_t read_##r(void) {                  \
        uint64_t v;                                   \
        __asm__ volatile("mrs %0, " #r : "=r"(v));    \
        return v;                                     \
    }
SYSREG_READER(cntvct_el0)
SYSREG_READER(cntfrq_el0)
SYSREG_READER(id_aa64mmfr0_el1)
SYSREG_READER(sctlr_el1)
SYSREG_READER(mpidr_el1)
#define SYSREG_W(r, v) __asm__ volatile("msr " #r ", %0" ::"r"((uint64_t)(v)))
#define ISB() __asm__ volatile("isb" ::: "memory")
#define DSB() __asm__ volatile("dsb sy" ::: "memory")

extern char __image_start[], __image_end[], __weights_start[], __weights_end[];
extern char __stack_bottom[], __stack_top[];

static bb *board; /* the blackboard (bb=ADDR), once checked */
#ifndef M_NO_MODEL

/* the model context: not zeroed at boot (section .noinit), m_init sets what is read */
static m_ctx ctx __attribute__((section(".noinit")));
static float logits[M_VOCAB] __attribute__((section(".noinit")));
static int32_t ids[M_CTX] __attribute__((section(".noinit")));
#endif

/* ---- console: PL011 ---- */
#ifdef M_UART_NS16550
/* 16550 (8250, DesignWare APB UART): registers 1 << M_UART_SHIFT bytes apart, 32 bit
 * accesses with shift 2, byte accesses with shift 0. The boot loader set the baud rate. */
#if M_UART_SHIFT == 2
#define UART_REG(r) (*(volatile uint32_t *)(M_UART_BASE + ((r) << 2)))
#else
#define UART_REG(r) (*(volatile uint8_t *)(M_UART_BASE + (r)))
#endif
#define UART_THR UART_REG(0) /* transmit holding / receive buffer */
#define UART_LSR UART_REG(5) /* line status */
#define UART_TX_FULL() (!(UART_LSR & (1u << 5))) /* THRE clear */
#define UART_RX_EMPTY() (!(UART_LSR & 1u))       /* DR clear */
#define UART_DR UART_THR
#else
/* PL011 */
#define UART_DR (*(volatile uint32_t *)(M_UART_BASE + 0x00))
#define UART_FR (*(volatile uint32_t *)(M_UART_BASE + 0x18))
#define UART_TX_FULL() (UART_FR & (1u << 5))
#define UART_RX_EMPTY() (UART_FR & (1u << 4))
#endif

static void putc_(char c) {
    while (UART_TX_FULL()) {
    }
    UART_DR = (uint32_t)(unsigned char)c;
}

static void puts_(const char *s) {
    for (; *s; s++) {
        if (*s == '\n') putc_('\r');
        putc_(*s);
    }
}

static void putn(const char *s, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (s[i] == '\n') putc_('\r');
        putc_(s[i]);
    }
}

/* keys read while an answer streams (to see Esc) wait here for the line reader */
static unsigned char typeahead[4096];
static unsigned ta_head, ta_tail;

static int getc_(void) {
    if (ta_head != ta_tail) return typeahead[ta_head++ % sizeof typeahead];
    while (UART_RX_EMPTY()) {
    }
    return (int)(UART_DR & 0xff);
}

static void put_u64(uint64_t v) {
    char b[21];
    int i = 20;
    b[i] = 0;
    do {
        b[--i] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    puts_(b + i);
}

static void put_hex32(uint32_t v) {
    int i;
    for (i = 7; i >= 0; i--) putc_("0123456789abcdef"[(v >> (4 * i)) & 15]);
}

static void put_hex64(uint64_t v) {
    put_hex32((uint32_t)(v >> 32));
    put_hex32((uint32_t)v);
}

/* v / 1000 with three decimals */
static void put_milli(uint64_t v) {
    put_u64(v / 1000);
    putc_('.');
    putc_((char)('0' + v / 100 % 10));
    putc_((char)('0' + v / 10 % 10));
    putc_((char)('0' + v % 10));
}

/* ---- timer ---- */
static uint64_t t_entry, freq;

static uint64_t ticks(void) {
    ISB();
    return read_cntvct_el0();
}

/* microseconds between two counter values */
static uint64_t us(uint64_t a, uint64_t b) { return (b - a) * 1000000u / freq; }

/* ---- device tree (read only, before anything else can overwrite it) ---- */
static uint32_t be32(const unsigned char *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

static uint64_t cells(const unsigned char *p, uint32_t n) { return n == 2 ? ((uint64_t)be32(p) << 32) | be32(p + 4) : be32(p); }

static int streq(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
}

static int prefix(const char *s, const char *p) {
    while (*p && *s == *p) s++, p++;
    return !*p;
}

static char bootargs[1024];
/* spin table hand-off with m_spin_entry (boot_aarch64.S, which always references them) */
volatile uint64_t m_spin_core, m_spin_ack;
static int psci_smc, has_psci;
static uint64_t mem_base, mem_size, initrd_start, initrd_end;
#define MAX_MEMREG 8
static uint64_t memreg_base[MAX_MEMREG], memreg_size[MAX_MEMREG]; /* the device tree's memory nodes */
static int n_memreg;
static uint64_t bb_lo, bb_hi; /* the blackboard (bb=ADDR): a memory node of its own, shared with others */
#define MAX_CPUS 16
static uint64_t cpu_mpidr[MAX_CPUS]; /* reg of /cpus/cpu@*, device tree order */
/* enable-method "spin-table": the address the firmware's parked core polls (Raspberry
 * Pi firmware, QEMU raspi machines); 0: started with PSCI CPU_ON */
static uint64_t cpu_release[MAX_CPUS];
static int n_cpus;
#define MAX_VIRTIO 32
static uint64_t virtio_base[MAX_VIRTIO]; /* reg of the virtio,mmio nodes */
static int n_virtio;

static int fdt_scan(const unsigned char *fdt) {
    uint32_t off_struct, off_strings, ac = 2, sc = 1, cpus_ac = 1, p;
    int depth = 0, in_chosen = 0, in_psci = 0, in_mem = 0, in_cpus = 0, in_cpu = 0, in_virtio = 0;
    int cur_reg = 0, cur_spin = 0;
    uint64_t cur_mpidr = 0, cur_release = 0;
    if (!fdt || be32(fdt) != 0xd00dfeedu) return -1;
    off_struct = be32(fdt + 8);
    off_strings = be32(fdt + 12);
    p = off_struct;
    for (;;) {
        const uint32_t tok = be32(fdt + p);
        p += 4;
        if (tok == 1) { /* begin node */
            const char *name = (const char *)fdt + p;
            uint32_t n = 0;
            while (name[n]) n++;
            p += (n + 4) & ~3u;
            depth++;
            in_chosen = depth == 2 && streq(name, "chosen");
            in_psci = depth == 2 && prefix(name, "psci");
            if (in_psci) has_psci = 1;
            in_mem = depth == 2 && (streq(name, "memory") || prefix(name, "memory@"));
            in_virtio = depth == 2 && prefix(name, "virtio_mmio@");
            if (depth == 2) in_cpus = streq(name, "cpus");
            if (depth == 3) {
                in_cpu = in_cpus && prefix(name, "cpu@");
                cur_reg = cur_spin = 0;
                cur_mpidr = cur_release = 0;
            }
        } else if (tok == 2) { /* end node */
            if (depth == 2) in_cpus = 0;
            if (depth == 3 && in_cpu && cur_reg && n_cpus < MAX_CPUS) { /* properties in any order */
                cpu_mpidr[n_cpus] = cur_mpidr;
                cpu_release[n_cpus++] = cur_spin ? cur_release : 0;
            }
            if (depth == 3) in_cpu = 0;
            depth--;
            in_chosen = in_psci = in_mem = in_virtio = 0;
        } else if (tok == 3) { /* property */
            const uint32_t len = be32(fdt + p), nameoff = be32(fdt + p + 4);
            const char *name = (const char *)fdt + off_strings + nameoff;
            const unsigned char *val = fdt + p + 8;
            p += 8 + ((len + 3) & ~3u);
            if (depth == 1 && streq(name, "#address-cells")) ac = be32(val);
            if (depth == 1 && streq(name, "#size-cells")) sc = be32(val);
            if (in_chosen && streq(name, "bootargs")) {
                uint32_t i;
                for (i = 0; i < len && i + 1 < sizeof bootargs && val[i]; i++) bootargs[i] = (char)val[i];
                bootargs[i] = 0;
            }
            if (in_chosen && streq(name, "linux,initrd-start")) initrd_start = cells(val, len == 8 ? 2 : 1);
            if (in_chosen && streq(name, "linux,initrd-end")) initrd_end = cells(val, len == 8 ? 2 : 1);
            if (in_psci && streq(name, "method")) psci_smc = streq((const char *)val, "smc");
            if (in_cpus && depth == 2 && streq(name, "#address-cells")) cpus_ac = be32(val);
            if (in_cpu && depth == 3 && streq(name, "reg") && len >= 4 * cpus_ac) {
                cur_mpidr = cells(val, cpus_ac);
                cur_reg = 1;
            }
            if (in_cpu && depth == 3 && streq(name, "enable-method")) cur_spin = streq((const char *)val, "spin-table");
            if (in_cpu && depth == 3 && streq(name, "cpu-release-addr")) cur_release = cells(val, len == 8 ? 2 : 1);
            if (in_virtio && streq(name, "reg") && len >= 4 * ac && n_virtio < MAX_VIRTIO) virtio_base[n_virtio++] = cells(val, ac);
            if (in_mem && streq(name, "reg") && len >= 4 * (ac + sc) && n_memreg < MAX_MEMREG) {
                memreg_base[n_memreg] = cells(val, ac);
                memreg_size[n_memreg++] = cells(val + 4 * ac, sc);
            }
        } else if (tok == 4) { /* nop */
        } else {
            if (tok != 9) return -1;
            /* RAM is the memory node that holds this image (others may be shared memory) */
            for (int i = 0; i < n_memreg; i++) {
                const uint64_t b = memreg_base[i], e = b + memreg_size[i];
                if (!mem_size || ((uint64_t)(uintptr_t)__image_start >= b && (uint64_t)(uintptr_t)__image_start < e)) {
                    mem_base = b;
                    mem_size = memreg_size[i];
                }
            }
            return 0;
        }
    }
}

/* ---- PSCI ---- */
static int audio_played; /* the sound driver queued audio since boot */

static void psci_system_off(void) {
    register uint64_t x0 __asm__("x0") = 0x84000008u;
    if (!has_psci) return; /* no PSCI (Raspberry Pi firmware): the caller halts */
    if (audio_played) { /* the device has the last periods but may not have played them */
        const uint64_t t = ticks() + freq / 2;
        while (ticks() < t) {
        }
    }
    if (psci_smc) {
        __asm__ volatile("smc #0" : "+r"(x0)::"memory");
    } else {
        __asm__ volatile("hvc #0" : "+r"(x0)::"memory");
    }
}

/* ---- MMU: identity map, 4K granule, 39 bit VA, L1 1 GiB entries ---- */
#define PT_VALID 1u
#define PT_TABLE 3u
#define PT_AF (1u << 10)
#define PT_SH_INNER (3u << 8)
#define PT_RO (2u << 6)
#define PT_ATTR_DEV (0u << 2)
#define PT_ATTR_MEM (1u << 2)
#define PT_PXN (1ull << 53)
#define PT_UXN (1ull << 54)
#define GIB (1ull << 30)
#define MIB2 (1ull << 21)
#define PT_L2_TABLES 16 /* RAM mapped in 2 MiB blocks: up to 16 GiB */

static uint64_t pt_l1[512] __attribute__((aligned(4096)));
static uint64_t pt_l2[PT_L2_TABLES][512] __attribute__((aligned(4096)));
#ifdef M_PAGE_4K
/* measurement option: RAM in 4 KiB pages instead of 2 MiB blocks (up to 1 GiB) */
#define PT_L3_TABLES 512
static uint64_t pt_l3[PT_L3_TABLES][512] __attribute__((aligned(4096)));
#endif

static void mmu_enable(void);
static int read_only(uint64_t pa, uint64_t lo, uint64_t hi) { return lo < hi && pa >= lo && pa + MIB2 <= hi; }

static int mmu_on(void) {
    const uint64_t ram_lo = mem_base & ~(GIB - 1);
    const uint64_t ram_hi = (mem_base + mem_size) & ~(MIB2 - 1);
    const uint64_t map_hi = bb_hi > ram_hi ? bb_hi : ram_hi; /* the blackboard lies above RAM */
    const uint64_t code_end = ((uint64_t)(uintptr_t)__weights_start + MIB2 - 1) & ~(MIB2 - 1);
    const uint64_t w_lo = (uint64_t)(uintptr_t)__weights_start, w_hi = ((uint64_t)(uintptr_t)__weights_end + MIB2 - 1) & ~(MIB2 - 1);
    uint64_t pa;
    unsigned i, used = 0;
    if (bb_hi && bb_lo < ram_hi) return -1;
    if ((map_hi - ram_lo + GIB - 1) / GIB > PT_L2_TABLES || (map_hi + GIB - 1) / GIB > 512) return -1;
    /* devices: everything below the end of RAM that is not RAM, and the GiB of the
     * console (a Raspberry Pi 4's peripherals sit at 0xfe000000, above its first bank) */
    for (i = 0; i < 512; i++) {
        pa = (uint64_t)i * GIB;
        if (pa >= ram_lo && pa < map_hi) {
            pt_l1[i] = (uint64_t)(uintptr_t)pt_l2[used] | PT_TABLE;
            used++;
        } else if (pa < ram_hi || pa == ((uint64_t)M_UART_BASE & ~(GIB - 1))) {
            pt_l1[i] = pa | PT_VALID | PT_AF | PT_ATTR_DEV | PT_PXN | PT_UXN;
        } else {
            pt_l1[i] = 0;
        }
    }
#ifdef M_PAGE_4K
    if (used * 512 > PT_L3_TABLES) return -1;
#endif
    for (i = 0; i < used * 512; i++) {
        uint64_t a; /* attributes of this 2 MiB of RAM */
        pa = ram_lo + (uint64_t)i * MIB2;
        if (pa >= bb_lo && pa < bb_hi) { /* shared with other VMs and the host: plain data */
            pt_l2[i / 512][i % 512] = pa | PT_AF | PT_SH_INNER | PT_ATTR_MEM | PT_PXN | PT_UXN | PT_VALID;
            continue;
        }
        if (pa < mem_base || pa >= ram_hi) {
            /* not RAM, in a GiB that has RAM: devices (RK3588's UART sits in the hole
             * below 4 GiB, a Raspberry Pi's peripherals right above its RAM) */
            pt_l2[i / 512][i % 512] = pa | PT_VALID | PT_AF | PT_ATTR_DEV | PT_PXN | PT_UXN;
            continue;
        } else if ((pa >= w_lo && pa < w_hi) || read_only(pa, initrd_start, initrd_end)) {
            a = PT_AF | PT_SH_INNER | PT_ATTR_MEM | PT_RO | PT_PXN | PT_UXN; /* weights */
        } else if (pa < code_end && pa + MIB2 > (uint64_t)(uintptr_t)__image_start) {
            a = PT_AF | PT_SH_INNER | PT_ATTR_MEM | PT_UXN; /* code */
        } else {
            a = PT_AF | PT_SH_INNER | PT_ATTR_MEM | PT_PXN | PT_UXN; /* data */
        }
#ifdef M_PAGE_4K
        {
            unsigned k;
            for (k = 0; k < 512; k++) pt_l3[i][k] = (pa + (uint64_t)k * 4096u) | a | 3u;
            pt_l2[i / 512][i % 512] = (uint64_t)(uintptr_t)pt_l3[i] | PT_TABLE;
        }
#else
        pt_l2[i / 512][i % 512] = pa | a | PT_VALID;
#endif
    }
    DSB();
    mmu_enable();
    return 0;
}

/* Turn on translation with the tables in pt_l1. Reads no data in memory (core 0 wrote
 * the tables with caches on; a worker core runs this with its MMU and caches off, and
 * the table walks are cacheable and inner shareable, so they see core 0's writes). */
static void mmu_enable(void) {
    uint64_t parange, tcr, sctlr;
    parange = read_id_aa64mmfr0_el1() & 0xf;
    if (parange > 5) parange = 5;
    SYSREG_W(mair_el1, 0x00ull | (0xffull << 8)); /* attr0 device nGnRnE, attr1 normal WB RA WA */
    tcr = 25ull                                    /* T0SZ: 39 bit VA, walk starts at L1 */
          | (1ull << 8) | (1ull << 10)             /* inner, outer write back */
          | (3ull << 12)                           /* inner shareable */
          | (1ull << 23)                           /* EPD1: no TTBR1 walks */
          | (parange << 32);                       /* IPS */
    SYSREG_W(tcr_el1, tcr);
    SYSREG_W(ttbr0_el1, (uint64_t)(uintptr_t)pt_l1);
    ISB();
    __asm__ volatile("tlbi vmalle1\n dsb nsh\n isb" ::: "memory");
    sctlr = read_sctlr_el1();
    sctlr |= (1u << 0) | (1u << 2) | (1u << 12); /* M, C, I */
    sctlr &= ~(uint64_t)(1u << 1);              /* no alignment faults */
    SYSREG_W(sctlr_el1, sctlr);
    ISB();
}

/* ---- the answer ---- */
static uint32_t crc32_update(uint32_t c, const unsigned char *p, size_t n) {
    size_t i;
    int k;
    c = ~c;
    for (i = 0; i < n; i++) {
        c ^= p[i];
        for (k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}

#ifndef M_NO_MODEL
static int add(int role, const char *text, int *n) {
    const int k = role >= 0 ? m_chat_prefix(role, ids + *n, M_CTX - *n) : m_tokenize(text, ids + *n, M_CTX - *n);
    if (k < 0) return k;
    *n += k;
    return 0;
}
#endif

static int max_tokens = 256, shutdown_after, hash_mode;
static uint64_t t_mmu, t_weights, t_first_answer_token;

#ifdef M_WEIGHTS_EXTERNAL
/* CRC-32 (zlib) with the ARMv8 CRC32 instructions; p is 64 byte aligned */
static uint32_t crc32_hw(const unsigned char *p, uint64_t n) {
    uint32_t c = 0xffffffffu;
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) c = __crc32d(c, *(const uint64_t *)(const void *)(p + i));
    for (; i < n; i++) c = __crc32b(c, p[i]);
    return ~c;
}

static int weights_from_initrd(void) {
    const unsigned char *w = (const unsigned char *)(uintptr_t)initrd_start;
    uint32_t crc;
    if (!initrd_start || initrd_end <= initrd_start) {
        puts_("ggufc: no initrd: this image loads its weights from the initrd\n");
        return -1;
    }
    if (initrd_end - initrd_start != M_WEIGHTS_BYTES) {
        puts_("ggufc: initrd is ");
        put_u64(initrd_end - initrd_start);
        puts_(" bytes, the weights are ");
        put_u64(M_WEIGHTS_BYTES);
        puts_("\n");
        return -1;
    }
    if (initrd_start % 64) {
        puts_("ggufc: initrd not 64 byte aligned\n");
        return -1;
    }
    if (initrd_start < (uint64_t)(uintptr_t)__image_end && initrd_end > (uint64_t)(uintptr_t)__image_start) {
        puts_("ggufc: initrd overlaps the image\n");
        return -1;
    }
    crc = crc32_hw(w, M_WEIGHTS_BYTES);
    if (crc != M_WEIGHTS_CRC32) {
        puts_("ggufc: weights CRC-32 ");
        put_hex32(crc);
        puts_(", expected ");
        put_hex32(M_WEIGHTS_CRC32);
        puts_("\n");
        return -1;
    }
    m_weights_base = w;
    return 0;
}
#endif

/* ---- starting other CPUs: workers, or the main core the image moves to ---- */
#if M_CORES > 1 || defined(M_CPU_LIST) || defined(M_DECIDE)
extern char m_secondary_entry[];

static int64_t psci_cpu_on(uint64_t mpidr, uint64_t entry, uint64_t context) {
    register uint64_t x0 __asm__("x0") = 0xc4000003u; /* CPU_ON, SMC64 */
    register uint64_t x1 __asm__("x1") = mpidr;
    register uint64_t x2 __asm__("x2") = entry;
    register uint64_t x3 __asm__("x3") = context;
    if (psci_smc) {
        __asm__ volatile("smc #0" : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3)::"memory");
    } else {
        __asm__ volatile("hvc #0" : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3)::"memory");
    }
    return (int64_t)x0;
}

/* Spin table: core 0 hands the index of the core it releases to m_spin_entry
 * (boot_aarch64.S) through m_spin_core, and the core echoes it in m_spin_ack. The
 * released core runs with the MMU and caches off, so both sides go to memory: clean
 * (and invalidate) the lines by hand. One core at a time. */
extern char m_spin_entry[];

static void dc_civac(const volatile void *p) {
    __asm__ volatile("dc civac, %0" ::"r"(p) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

static int spin_release(uint64_t release_addr, int core) {
    volatile uint64_t *rel = (volatile uint64_t *)(uintptr_t)release_addr;
    uint64_t t0;
    m_spin_ack = ~0ull; /* no core index */
    dc_civac(&m_spin_ack);
    m_spin_core = (uint64_t)core;
    dc_civac(&m_spin_core);
    *rel = (uint64_t)(uintptr_t)m_spin_entry;
    dc_civac(rel);
    __asm__ volatile("sev" ::: "memory");
    t0 = ticks();
    for (;;) {
        dc_civac(&m_spin_ack);
        if (m_spin_ack == (uint64_t)core) return 0;
        if (us(t0, ticks()) > 1000000u) return -1;
    }
}

/* Starts the CPU with this MPIDR at m_secondary_entry as core `core`, by the device
 * tree's enable-method. */
static int start_cpu(uint64_t mpidr, int core) {
    int i;
    for (i = 0; i < n_cpus; i++) {
        if (cpu_mpidr[i] != mpidr) continue;
        if (cpu_release[i]) {
            if (spin_release(cpu_release[i], core) == 0) return 0;
            puts_("ggufc: spin table release failed for cpu ");
        } else {
            if (psci_cpu_on(mpidr, (uint64_t)(uintptr_t)m_secondary_entry, (uint64_t)core) == 0) return 0;
            puts_("ggufc: PSCI CPU_ON failed for cpu ");
        }
        put_hex64(mpidr);
        puts_("\n");
        return -1;
    }
    puts_("ggufc: the device tree has no cpu ");
    put_hex64(mpidr);
    puts_("\n");
    return -1;
}
#endif

static uint64_t self_mpidr(void) { return read_mpidr_el1() & 0xff00ffffffull; }

#if M_CORES > 1
static uint64_t t_cores;

/* Workers: MMU on with core 0's tables, then the model's worker loop. */
static void worker(int core) {
    mmu_enable();
    m_worker(&ctx, core);
}

/* Start CPUs 1 .. M_CORES - 1 (the profile's cpus, else the device tree's CPUs, other
 * than this one, in order) and wait up to one second for all of them to report ready. */
static int start_cores(void) {
    const uint64_t self = self_mpidr();
#ifdef M_CPU_LIST
    static const uint64_t list[] = {M_CPU_LIST};
    const int n_list = (int)(sizeof list / sizeof list[0]);
#else
    const uint64_t *const list = cpu_mpidr;
    const int n_list = n_cpus;
#endif
    const m_sync zero = {0};
    uint64_t t0;
    int i, core = 1;
    ctx.sync = zero; /* .noinit: not zeroed at boot */
    DSB();
    for (i = 0; i < n_list && core < M_CORES; i++) {
        if (list[i] == self) continue;
        if (start_cpu(list[i], core) != 0) return -1;
        core++;
    }
    if (core < M_CORES) {
        puts_("ggufc: ");
        put_u64((uint64_t)n_list);
        puts_(" cpus, the model is built for ");
        put_u64(M_CORES);
        puts_(" cores\n");
        return -1;
    }
    t0 = ticks();
    while (__atomic_load_n(&ctx.sync.ready, __ATOMIC_ACQUIRE) != (uint32_t)(M_CORES - 1)) {
        if (us(t0, ticks()) > 1000000u) {
            puts_("ggufc: worker cores did not start\n");
            return -1;
        }
    }
    t_cores = ticks();
    return 0;
}
#endif

#ifdef M_DECIDE
/* ---- driving demo (bootarg drive=): drive.c's reflex loop on CPU index M_CORES, the
 * console its link to the simulator; the decider on the main core ---- */
static m_see see_st __attribute__((section(".noinit")));
static uint64_t drive_addr;
static uint32_t drive_done;

static uint32_t drv_load(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void drv_store(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
static void drv_pause(void) { __asm__ volatile("yield"); }
static int drv_getc(void) { return getc_(); }

static void drv_write(const char *s, int n) {
    int i;
    for (i = 0; i < n; i++) putc_(s[i]);
}

static uint64_t drv_now_us(void) {
    const uint64_t t = ticks();
    return t / freq * 1000000u + t % freq * 1000000u / freq;
}

#include "drive.c"

static void drive_reflex(void) {
    drv_run((const uint8_t *)(uintptr_t)drive_addr);
    drv_store(&drive_done, 1u);
    for (;;) __asm__ volatile("wfe");
}

/* Start the reflex CPU: the first CPU of the list after the model's cores. */
static int start_reflex(void) {
    const uint64_t self = self_mpidr();
#ifdef M_CPU_LIST
    static const uint64_t list[] = {M_CPU_LIST};
    const int n_list = (int)(sizeof list / sizeof list[0]);
#else
    const uint64_t *const list = cpu_mpidr;
    const int n_list = n_cpus;
#endif
    int i, core = 1;
    for (i = 0; i < n_list; i++) {
        if (list[i] == self) continue;
        if (core++ == M_CORES) return start_cpu(list[i], M_CORES);
    }
    puts_("ggufc: drive= needs ");
    put_u64(M_CORES + 1);
    puts_(" cpus (the model's and the reflex loop's)\n");
    return -1;
}

static void drive(void) {
    const uint64_t a = drive_addr, end = a + (uint64_t)M_SEE_W * M_SEE_H * 3;
    if (a < mem_base || end > mem_base + mem_size || (a < (uint64_t)(uintptr_t)__image_end && end > (uint64_t)(uintptr_t)__image_start)) {
        puts_("drive=: the frame buffer must be in RAM, outside the image\n");
        return;
    }
    puts_("drive: frame buffer 0x");
    put_hex64(a);
    puts_(", reflex loop on cpu index ");
    put_u64(M_CORES);
    puts_("\n");
    if (start_reflex() != 0) return;
    drv_decider(&ctx, &see_st); /* until the simulator ends the drive */
    while (!drv_load(&drive_done)) drv_pause();
}
#endif

/* the main core's stack: the boot stack, or the moved main core's (image.ld) */
extern char __wstack_top[], __mstack_top[];
static uint64_t main_mpidr;               /* the CPU running the main loop */
static uint64_t moved_from = ~0ull; /* the boot CPU's MPIDR when the image moved off it */
static char *stk_bottom = __stack_bottom, *stk_top = __stack_top;

static void stack_paint(void) {
    volatile uint64_t *p = (volatile uint64_t *)(void *)stk_bottom;
    const uintptr_t sp = (uintptr_t)__builtin_frame_address(0) - 512;
    while ((uintptr_t)p < sp) *p++ = 0x5a5a5a5a5a5a5a5aull;
}

static uint64_t stack_used(void) {
    const uint64_t *p = (const uint64_t *)(const void *)stk_bottom;
    while ((const char *)p < stk_top && *p == 0x5a5a5a5a5a5a5a5aull) p++;
    return (uint64_t)(stk_top - (const char *)p);
}

/* Console conversations: the KV cache keeps the turns so far (conv > 0); a new turn
 * appends only the user turn and the assistant header. A one-shot prompt= starts fresh. */
#if defined(M_SAY_SUB) || defined(AUD_RATE)
/* ---- audio: virtio-sound on virtio-mmio (version 2), polled, no interrupts ----
 * Out (chat + voice): one output stream, S16 mono at SAY_RATE. In (speech recognizer):
 * one input stream, S16 mono at AUD_RATE, opened per recording. QEMU:
 * -device virtio-sound-device (streams=2 for input) and
 * -global virtio-mmio.force-legacy=false. Queues and buffers are statics; QEMU reads
 * and writes guest RAM coherently (a board needs cache maintenance here). */
#define VIO(b, r) (*(volatile uint32_t *)((b) + (r)))
#define SND_QN 16  /* descriptors per queue */
#define SND_PERIOD 1024 /* samples per transfer */
#define SND_INFLIGHT 5  /* transfers queued at once (3 descriptors each) */

struct vq_desc {
    uint64_t addr;
    uint32_t len;
    uint16_t flags, next;
};
struct vq {
    struct vq_desc desc[SND_QN] __attribute__((aligned(16)));
    struct {
        uint16_t flags, idx, ring[SND_QN], event;
    } avail __attribute__((aligned(2)));
    struct {
        uint16_t flags, idx;
        struct {
            uint32_t id, len;
        } ring[SND_QN];
        uint16_t event;
    } used __attribute__((aligned(4)));
    uint16_t last_used, avail_idx;
};
static struct vq snd_ctl, snd_tx, snd_rx;
static uint32_t vq_len; /* bytes the device wrote into the chain vq_wait returned */
static uint64_t snd_base;

static int vq_setup(struct vq *q, uint32_t sel) {
    VIO(snd_base, 0x030) = sel;
    if (VIO(snd_base, 0x034) < SND_QN || VIO(snd_base, 0x044)) return -1;
    VIO(snd_base, 0x038) = SND_QN;
    const uint64_t d = (uint64_t)(uintptr_t)q->desc, a = (uint64_t)(uintptr_t)&q->avail, u = (uint64_t)(uintptr_t)&q->used;
    VIO(snd_base, 0x080) = (uint32_t)d;
    VIO(snd_base, 0x084) = (uint32_t)(d >> 32);
    VIO(snd_base, 0x090) = (uint32_t)a;
    VIO(snd_base, 0x094) = (uint32_t)(a >> 32);
    VIO(snd_base, 0x0a0) = (uint32_t)u;
    VIO(snd_base, 0x0a4) = (uint32_t)(u >> 32);
    VIO(snd_base, 0x044) = 1;
    return 0;
}

/* Puts a chain of n buffers (the last `wr` writable by the device) at descriptor
 * `head` and tells the device. */
static void vq_push(struct vq *q, uint32_t sel, int head, const void *const *buf, const uint32_t *len, int n, int wr) {
    for (int i = 0; i < n; i++) {
        struct vq_desc *d = &q->desc[head + i];
        d->addr = (uint64_t)(uintptr_t)buf[i];
        d->len = len[i];
        d->flags = (uint16_t)((i + 1 < n ? 1u : 0u) | (i >= n - wr ? 2u : 0u));
        d->next = (uint16_t)(head + i + 1);
    }
    q->avail.ring[q->avail_idx % SND_QN] = (uint16_t)head;
    DSB();
    q->avail.idx = ++q->avail_idx;
    DSB();
    VIO(snd_base, 0x050) = sel;
}

/* Waits for the device to return one chain; its head. */
static int vq_wait(struct vq *q) {
    while (*(volatile uint16_t *)&q->used.idx == q->last_used) {
    }
    DSB();
    vq_len = q->used.ring[q->last_used % SND_QN].len;
    return (int)q->used.ring[q->last_used++ % SND_QN].id;
}

static uint32_t snd_req[8], snd_resp[16] __attribute__((aligned(8)));

/* One control request of n 32-bit words; the response status (0x8000: OK). */
static uint32_t snd_control(int n, int resp_words) {
    const void *b[2] = {snd_req, snd_resp};
    const uint32_t l[2] = {(uint32_t)n * 4u, (uint32_t)resp_words * 4u};
    snd_resp[0] = 0;
    vq_push(&snd_ctl, 0, 0, b, l, 2, 1);
    vq_wait(&snd_ctl);
    return snd_resp[0];
}

/* Finds the virtio-sound device and sets up its control, tx and rx queues, once; 0 or
 * -1. */
static int snd_dev_rc = 1;
static int snd_dev_setup(void);
static int snd_dev_init(void) {
    if (snd_dev_rc > 0) snd_dev_rc = snd_dev_setup();
    return snd_dev_rc;
}
static int snd_dev_setup(void) {
    for (int i = 0; i < n_virtio && !snd_base; i++) {
        const uint64_t b = virtio_base[i];
        if (VIO(b, 0x000) == 0x74726976u && VIO(b, 0x008) == 25) snd_base = b;
    }
    if (!snd_base) return -1;
    if (VIO(snd_base, 0x004) != 2) {
        puts_("audio: legacy virtio-mmio, start QEMU with -global virtio-mmio.force-legacy=false\n");
        return -1;
    }
    VIO(snd_base, 0x070) = 0;
    VIO(snd_base, 0x070) = 1 | 2; /* ACKNOWLEDGE, DRIVER */
    VIO(snd_base, 0x014) = 1;
    if (!(VIO(snd_base, 0x010) & 1u)) return -1; /* VIRTIO_F_VERSION_1 */
    VIO(snd_base, 0x024) = 0;
    VIO(snd_base, 0x020) = 0;
    VIO(snd_base, 0x024) = 1;
    VIO(snd_base, 0x020) = 1;
    VIO(snd_base, 0x070) = 1 | 2 | 8; /* FEATURES_OK */
    if (!(VIO(snd_base, 0x070) & 8) || vq_setup(&snd_ctl, 0) || vq_setup(&snd_tx, 2) || vq_setup(&snd_rx, 3)) return -1;
    VIO(snd_base, 0x070) = 1 | 2 | 8 | 4; /* DRIVER_OK */
    return 0;
}

/* The first stream of direction dir (0 out, 1 in) with S16 (format 5), the rate code
 * (3: 16000 Hz, 5: 32000 Hz) and one channel, from PCM_INFO (32 bytes after the 4 byte
 * header); its id, or -1. */
static int snd_find(int dir, int rate) {
    const uint32_t streams = VIO(snd_base, 0x104);
    for (uint32_t s = 0; s < streams; s++) {
        snd_req[0] = 0x0100; snd_req[1] = s; snd_req[2] = 1; snd_req[3] = 32;
        if (snd_control(4, 9) != 0x8000) continue;
        const unsigned char *info = (const unsigned char *)&snd_resp[1];
        const uint64_t formats = (uint64_t)info[8] | (uint64_t)info[9] << 8, rates = (uint64_t)info[16] | (uint64_t)info[17] << 8;
        if (info[24] == dir && info[25] <= 1 && (formats >> 5 & 1) && (rates >> rate & 1)) return (int)s;
    }
    return -1;
}

/* SET_PARAMS (mono S16 at the rate code, periods of SND_PERIOD), PREPARE, START. */
static int snd_start(int stream, int rate) {
    snd_req[0] = 0x0101; snd_req[1] = (uint32_t)stream; /* SET_PARAMS */
    snd_req[2] = SND_PERIOD * 2 * 8; snd_req[3] = SND_PERIOD * 2; snd_req[4] = 0;
    snd_req[5] = 1u | 5u << 8 | (uint32_t)rate << 16;
    if (snd_control(6, 1) != 0x8000) return -1;
    snd_req[0] = 0x0102; /* PREPARE */
    if (snd_control(2, 1) != 0x8000) return -1;
    snd_req[0] = 0x0104; /* START */
    return snd_control(2, 1) == 0x8000 ? 0 : -1;
}
#endif

#ifdef M_SAY_SUB
static int snd_stream = -1;

/* Starts the first output stream; 0, or -1 (no audio: the chat goes on silently). */
static int snd_init(void) {
    if (snd_dev_init() != 0 || (snd_stream = snd_find(0, 5)) < 0) return -1;
    return snd_start(snd_stream, 5);
}

static int16_t snd_buf[SND_INFLIGHT][SND_PERIOD];
static uint32_t snd_xfer[SND_INFLIGHT], snd_status[SND_INFLIGHT][2];
static int snd_fill, snd_cur, snd_busy;

/* Queues the current period (snd_fill samples) and moves to the next slot, once the
 * device has given that slot back (the device reads a period while it plays it). */
static void snd_flush(void) {
    if (snd_fill == 0) return;
    snd_xfer[snd_cur] = (uint32_t)snd_stream;
    const void *b[3] = {&snd_xfer[snd_cur], snd_buf[snd_cur], snd_status[snd_cur]};
    const uint32_t l[3] = {4, (uint32_t)snd_fill * 2u, 8};
    vq_push(&snd_tx, 2, snd_cur * 3, b, l, 3, 1);
    audio_played = 1;
    snd_busy++;
    snd_cur = (snd_cur + 1) % SND_INFLIGHT;
    snd_fill = 0;
    if (snd_busy == SND_INFLIGHT) { /* the slots go back in order: the next is the oldest */
        vq_wait(&snd_tx);
        snd_busy--;
    }
}

/* f32 samples to S16 with the hosted WAV writer's rounding, queued in periods. */
static void snd_play(const float *pcm, int n) {
    for (int i = 0; i < n; i++) {
        float x = pcm[i] * 32767.0f;
        x = x > 32767.0f ? 32767.0f : (x < -32768.0f ? -32768.0f : x);
        snd_buf[snd_cur][snd_fill++] = (int16_t)(x < 0.0f ? x - 0.5f : x + 0.5f);
        if (snd_fill == SND_PERIOD) snd_flush();
    }
}

static void snd_drain(void) {
    snd_flush();
    while (snd_busy) {
        vq_wait(&snd_tx);
        snd_busy--;
    }
}

static int voice_on, audio_ok;
static uint64_t t_first_audio;

/* Speaks text, one sentence at a time (as the hosted demo), streaming to the device
 * while tokens are generated. */
static void speak(const char *text) {
    static float pcm[SAY_MAX_PCM];
    static char sent[1024];
    int n = 0;
    if (!audio_ok) return;
    t_first_audio = 0;
    const uint64_t t0 = ticks();
    for (const char *p = text;; p++) {
        const int end = !*p || ((*p == '.' || *p == '!' || *p == '?' || *p == ':' || *p == ';') && (!p[1] || p[1] == ' ' || p[1] == '\n')) ||
                        *p == '\n' || n == (int)sizeof sent - 2;
        if (*p && *p != '\n' && !(n == 0 && *p == ' ')) sent[n++] = *p;
        if (end && n > 0) {
            int letters = 0, done = 0, k;
            sent[n] = 0;
            for (int i = 0; i < n; i++) letters += (sent[i] >= 'a' && sent[i] <= 'z') || (sent[i] >= 'A' && sent[i] <= 'Z') || (sent[i] >= '0' && sent[i] <= '9');
            if (letters > 0 && say_begin(sent) == 0) {
                while (!done && (k = say_step(pcm, SAY_MAX_PCM, &done)) >= 0) {
                    if (k > 0 && !t_first_audio) t_first_audio = ticks();
                    snd_play(pcm, k);
                }
            }
            n = 0;
        }
        if (!*p) break;
    }
    snd_drain();
    if (hash_mode) {
        puts_("first_audio_ms: ");
        put_milli(t_first_audio ? us(t0, t_first_audio) : 0);
        puts_("\n");
    }
}
#endif

static int conv;

#ifdef AUD_RATE
/* ---- speech in: record from the input stream, transcribe ---- */
static int16_t rx_buf[SND_INFLIGHT][SND_PERIOD];
static uint32_t rx_xfer[SND_INFLIGHT], rx_status[SND_INFLIGHT][2];
static int rx_stream = -1;

static void rx_push(int slot) {
    rx_xfer[slot] = (uint32_t)rx_stream;
    rx_status[slot][0] = 0;
    const void *b[3] = {&rx_xfer[slot], rx_buf[slot], rx_status[slot]};
    const uint32_t l[3] = {4, SND_PERIOD * 2, 8};
    vq_push(&snd_rx, 3, slot * 3, b, l, 3, 2);
}

/* Records n samples at AUD_RATE into out, SND_INFLIGHT periods queued at once;
 * the samples recorded, or -1. Gives up (-1) if the device has not delivered them by
 * twice the recording's length plus 2 s. The stream is stopped and released afterwards. */
static int snd_record(float *out, int n) {
    int got = 0, busy = 0, bad = 0;
    if (rx_stream < 0 || snd_start(rx_stream, 3) != 0) return -1;
    const uint64_t deadline = ticks() + freq * (2u * (uint64_t)n / AUD_RATE + 2u);
    for (; busy < SND_INFLIGHT; busy++) rx_push(busy);
    while (busy > 0 && !bad) {
        while (*(volatile uint16_t *)&snd_rx.used.idx == snd_rx.last_used && ticks() < deadline) {
        }
        if (*(volatile uint16_t *)&snd_rx.used.idx == snd_rx.last_used) {
            bad = 1; /* nothing came: stop, the device gives the queued periods back */
            break;
        }
        const int slot = vq_wait(&snd_rx) / 3;
        busy--;
        bad |= rx_status[slot][0] != 0x8000;
        const uint32_t bytes = vq_len >= 8 ? vq_len - 8 : 0; /* the data, then the status */
        for (uint32_t i = 0; i < bytes / 2 && got < n; i++) out[got++] = (float)rx_buf[slot][i] / 32768.0f;
        if (got < n && !bad) {
            rx_push(slot);
            busy++;
        }
    }
    snd_req[0] = 0x0105; /* STOP */
    snd_req[1] = (uint32_t)rx_stream;
    snd_control(2, 1);
    snd_req[0] = 0x0103; /* RELEASE */
    snd_control(2, 1);
    return bad ? -1 : got;
}

static float hear_pcm[AUD_MAX] __attribute__((section(".noinit")));
static uint64_t audio_addr;
static int audio_n, listen_s;

#ifdef M_LISTEN_SUB
static void answer(const char *question, int cont);

/* Voice agent: the transcript (the recognizer linked in, listen.h) is the next
 * question of the conversation, answered (and spoken with /voice) as a typed one.
 * hash=1 also prints the recognizer's generated ids. */
static void transcribe(const float *pcm, int n) {
    static char text[1024];
    const int32_t *g;
    const uint64_t t0 = ticks();
    const int k = listen_text(pcm, n, text, (int)sizeof text);
    const int ng = listen_ids(&g);
    if (hash_mode) {
        puts_("heard_ids:");
        for (int i = 0; i < ng; i++) {
            puts_(" ");
            put_u64((uint64_t)g[i]);
        }
        puts_("\n");
    }
    if (k <= 0) {
        puts_("[nothing heard]\n");
        return;
    }
    puts_(hash_mode ? "heard: " : "\x1b[1;36m>\x1b[0m ");
    puts_(text);
    puts_(hash_mode ? "\n[heard " : "\n\x1b[2m[heard ");
    put_milli(us(0, (uint64_t)n * freq / AUD_RATE));
    puts_(" ms of audio in ");
    put_milli(us(t0, ticks()));
    puts_(hash_mode ? " ms]\n" : " ms]\x1b[0m\n");
    answer(text, 1);
}
#else
static m_hear hear_st __attribute__((section(".noinit")));
static float hear_embd[(long)M_HEAR_MAX_ROWS * M_DIM] __attribute__((section(".noinit")));

/* Speech to text, as the hosted demo's -a: an empty system turn, the user turn with
 * only the audio, then greedy text from the assistant turn, printed from <asr_text>
 * on. hash=1 also prints the CRC-32 of the audio embeddings and the generated ids. */
static void transcribe(const float *pcm, int n) {
    static char text[4096];
    static const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1, crc = 0;
    int np = 0, len = 0, ng = 0;
    const uint64_t t0 = ticks();
    const int rows = m_hear_encode(&hear_st, pcm, n, hear_embd);
    const uint64_t t1 = ticks();
    conv = 0; /* the KV cache is used here */
    m_init(&ctx);
    if (rows < 0 || add(M_ROLE_SYSTEM, 0, &np) || add(M_ROLE_END, 0, &np) || add(M_ROLE_USER, 0, &np) || np + 1 > M_CTX) {
        puts_("speech input failed\n");
        return;
    }
    ids[np++] = M_TOK_AUDIO_START;
    if (m_eval(&ctx, ids, np, 0) != 0 || m_eval_embd(&ctx, hear_embd, rows, 0) != 0) {
        puts_("speech input failed\n");
        return;
    }
    np = 0;
    ids[np++] = M_TOK_AUDIO_END;
    if (add(M_ROLE_END, 0, &np) || add(M_ROLE_ASSISTANT, 0, &np) || m_eval(&ctx, ids, np, logits) != 0) {
        puts_("speech input failed\n");
        return;
    }
    const uint64_t t2 = ticks();
    if (hash_mode) puts_("ids:");
    for (; ng < max_tokens; ng++) {
        int32_t tok = m_sample(logits, &greedy, &rng);
        if (hash_mode) {
            puts_(" ");
            put_u64((uint64_t)tok);
        }
        if (tok == M_TOK_EOT || tok == M_TOK_EOS) break;
        const int k = m_detokenize(tok, text + len, (int)sizeof text - 1 - len);
        if (k > 0) len += k;
        if (ctx.pos >= M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
    }
    text[len] = 0;
    const char *t = text;
    for (const char *q = text; *q; q++) {
        if (prefix(q, "<asr_text>")) {
            t = q + 10;
            break;
        }
    }
    if (hash_mode) {
        crc = crc32_update(0, (const unsigned char *)hear_embd, (size_t)(rows > 0 ? rows : 0) * M_DIM * sizeof(float));
        puts_("\nembd_crc32: ");
        put_hex32(crc);
        puts_(" rows ");
        put_u64((uint64_t)rows);
        puts_("\n");
    }
    puts_(t);
    puts_("\n");
    puts_(hash_mode ? "" : "\x1b[2m");
    puts_("[");
    put_milli(us(0, (uint64_t)n * freq / AUD_RATE));
    puts_(" ms of audio: encoder ");
    put_milli(us(t0, t1));
    puts_(" ms, prompt ");
    put_milli(us(t1, t2));
    puts_(" ms, ");
    put_u64((uint64_t)ng);
    puts_(" tokens ");
    put_milli(us(t2, ticks()));
    puts_(" ms]");
    puts_(hash_mode ? "\n" : "\x1b[0m\n");
}

#endif

/* /listen and listen=S: record s seconds, then transcribe. */
static void hear_listen(int s) {
    int n = s * AUD_RATE;
    if (n <= 0 || n > AUD_MAX) n = AUD_MAX;
    if (rx_stream < 0) {
        puts_("no audio input (virtio-sound with an input stream: streams=2)\n");
        return;
    }
    puts_(hash_mode ? "[listening]\n" : "\x1b[2m[listening]\x1b[0m\n");
    const int got = snd_record(hear_pcm, n);
    if (got <= 0) {
        puts_("recording failed\n");
        return;
    }
    transcribe(hear_pcm, got);
}

#endif

#ifndef M_NO_MODEL
static void answer(const char *question, int cont) {
    static char piece[256];
#ifdef M_SAY_SUB
    static char said[8192]; /* the answer's text, for the voice */
    int n_said = 0;
#endif
    static int32_t end_ids[16];
    int n_end, stopped = 0;
#if M_CHAT_TRIM
    static char tq[1024]; /* the template trims message content (jinja |trim) */
    {
        int a = 0, b = 0, j;
        while (question[b]) b++;
        while (a < b && (question[a] == ' ' || (question[a] >= '\t' && question[a] <= '\r'))) a++;
        while (b > a && (question[b - 1] == ' ' || (question[b - 1] >= '\t' && question[b - 1] <= '\r'))) b--;
        if (b - a > (int)sizeof tq - 1) b = a + (int)sizeof tq - 1;
        for (j = a; j < b; j++) tq[j - a] = question[j];
        tq[b - a] = 0;
        question = tq;
    }
#endif
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    uint32_t rng = 1, crc = 0;
    int n = 0, i, n_out = 0;
    uint64_t t0, t1, t2;
    t0 = ticks();
    n_end = m_chat_prefix(M_ROLE_END, end_ids, 16);
    if (n_end < 0) { /* cannot close the turn: no conversation */
        n_end = 0;
        cont = conv = 0;
    }
    if (cont && conv) { /* continue: the new turn must fit with room for an answer */
        if (add(M_ROLE_USER, 0, &n) || add(-1, question, &n) || add(M_ROLE_END, 0, &n) || add(M_ROLE_ASSISTANT, 0, &n) ||
            ctx.pos + n + n_end + 16 > M_CTX) {
            puts_("[context full: new conversation]\n");
            conv = 0;
            n = 0;
        }
    }
    if (!(cont && conv)) {
        if (add(M_ROLE_DEFAULT_SYSTEM, 0, &n) || add(M_ROLE_USER, 0, &n) || add(-1, question, &n) || add(M_ROLE_END, 0, &n) ||
            add(M_ROLE_ASSISTANT, 0, &n)) {
            puts_("error: question too long\n");
            conv = 0;
            return;
        }
        m_init(&ctx);
    }
    if (m_eval(&ctx, ids, n, logits) != 0) {
        puts_("error: m_eval\n");
        return;
    }
    t1 = ticks();
    if (!t_first_answer_token) t_first_answer_token = t1;
    for (i = 0; i < max_tokens && n + i < M_CTX; i++) {
        const int32_t tok = m_sample(logits, &greedy, &rng);
        int k;
        if (hash_mode) crc = crc32_update(crc, (const unsigned char *)logits, sizeof logits);
        ids[n + i] = tok;
        n_out++;
        if (tok == M_TOK_EOS || tok == M_TOK_EOT) break;
        k = m_detokenize(tok, piece, (int)sizeof piece);
        if (k > 0) putn(piece, k);
#ifdef M_SAY_SUB
        for (int j = 0; j < k && n_said + 1 < (int)sizeof said; j++) said[n_said++] = piece[j];
#endif
        while (cont && !UART_RX_EMPTY()) { /* console: Esc or Ctrl-C stops the answer; */
            const int c = (int)(UART_DR & 0xff); /* other keys are kept for the next line */
            if (c == 27 || c == 3) stopped = 1;
            else if (ta_tail - ta_head < sizeof typeahead) typeahead[ta_tail++ % sizeof typeahead] = (unsigned char)c;
        }
        if (stopped) break;
        if (ctx.pos + 1 + n_end > M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) break;
    }
    t2 = ticks();
    /* close the assistant turn in the KV cache as the template writes it, for the next */
    conv = cont && ctx.pos + n_end <= M_CTX && m_eval(&ctx, end_ids, n_end, logits) == 0;
    puts_("\n");
#ifdef M_SAY_SUB
    said[n_said] = 0; /* spoken after the status line */
#endif
    if (hash_mode) {
        puts_("ids:");
        for (i = 0; i < n_out; i++) {
            putc_(' ');
            put_u64((uint64_t)ids[n + i]);
        }
        puts_("\nlogits_crc32: ");
        put_hex32(crc);
        puts_("\n");
    }
    if (cont && !hash_mode) { /* console chat: one short status line, as the hosted TUI */
        puts_("\x1b[2m");
        if (stopped) puts_("[stopped] ");
        put_u64((uint64_t)n_out);
        puts_(" tokens, ");
        put_milli(n_out > 1 ? (uint64_t)(n_out - 1) * 1000000000u / (us(t1, t2) + 1) : 0); /* tok/s x 1000 */
        puts_(" tok/s, first token ");
        put_milli(us(t0, t1));
        puts_(" ms, context ");
        put_u64((uint64_t)ctx.pos);
        puts_("/");
        put_u64(M_CTX);
        puts_("\x1b[0m\n\n");
#ifdef M_SAY_SUB
        if (voice_on && !stopped) speak(said);
#endif
        return;
    }
    puts_("{\"platform\": \"image\", \"n_prompt\": ");
    put_u64((uint64_t)n);
    puts_(", \"n_gen\": ");
    put_u64((uint64_t)n_out);
    puts_(", \"counter_hz\": ");
    put_u64(freq);
    puts_(", \"entry_ms_since_counter_start\": ");
    put_milli(us(0, t_entry));
    puts_(", \"mmu_on_ms\": ");
    put_milli(us(t_entry, t_mmu));
#ifdef M_WEIGHTS_EXTERNAL
    puts_(", \"weights\": \"initrd\", \"weights_checked_ms\": ");
    put_milli(us(t_entry, t_weights));
#else
    puts_(", \"weights\": \"linked\"");
#endif
    puts_(", \"main_mpidr\": \"0x");
    put_hex64(main_mpidr);
    if (moved_from != ~0ull) {
        puts_("\", \"moved_from_mpidr\": \"0x");
        put_hex64(moved_from);
    }
    puts_("\", \"cores\": ");
    put_u64(M_CORES);
#if M_CORES > 1
    puts_(", \"cores_up_ms\": ");
    put_milli(us(t_entry, t_cores));
#endif
    puts_(", \"prefill_ms\": ");
    put_milli(us(t0, t1));
    puts_(", \"first_token_ms_since_entry\": ");
    put_milli(us(t_entry, t1));
    puts_(", \"decode_tok_s\": ");
    put_milli(n_out > 1 && t2 > t1 ? (uint64_t)(n_out - 1) * 1000u * freq / (t2 - t1) : 0);
    puts_(", \"ram_bytes\": ");
    put_u64(M_RAM_BYTES);
    puts_(", \"stack_used_bytes\": ");
    put_u64(stack_used());
    puts_(", \"image_bytes\": ");
    put_u64((uint64_t)(__image_end - __image_start));
    puts_("}\n");
#ifdef M_SAY_SUB
    if (voice_on && !stopped) speak(said);
#endif
}

#endif

#if defined(M_SAY_SUB) && defined(M_LISTEN_SUB)
/* ---- talk=1: the realtime voice chat (as the hosted model -R), one cooperative loop ----
 * Listening: 20 ms frames from the capture source into the detector (talk_core.h); at
 * silence onset the segment is transcribed at once, and the frames that came meanwhile
 * are then read: if speech resumed, the transcript is dropped. Reply: chat tokens, TTS
 * steps and device feeding interleaved, the TTS first while less than 0.5 s of audio is
 * queued. Half duplex: the capture source is paused while the answer plays.
 * Capture: micfile=ADDR,N (float32 16 kHz samples placed by the boot loader, read at the
 * timer's pace, rewound to the last frame the detector took when a turn ends, so the
 * segments depend on the file only) or the virtio-sound input stream. One JSON line per
 * turn (guest times in ms since entry). */
#include "rt.h"
#include "talk_core.h"

#define TK_CAP (1L << 20)  /* capture ring, 65 s at 16 kHz */
#define TK_PLAY (1L << 20) /* playback ring, 32 s at 32 kHz */
#define TK_AHEAD (SAY_RATE / 2)
typedef char tk_rate_matches[TALK_RATE == AUD_RATE ? 1 : -1];

static float tk_cap[TK_CAP] __attribute__((section(".noinit")));
static int16_t tk_play[TK_PLAY] __attribute__((section(".noinit")));
static uint64_t tk_ftime[4096]; /* when each frame became available (ticks), by frame & 4095 */
static long tk_cap_w, tk_play_w, tk_play_r;
static const float *tk_file;
static long tk_file_n, tk_file_pos, tk_file_base;
static uint64_t tk_file_t0;
static int tk_rx_on, tk_rx_busy, talk_on;
static uint64_t mic_addr;
static long mic_n;

static uint64_t ms_since_entry(uint64_t t) { return us(t_entry, t) / 1000u; }

/* new samples from the capture source into the ring */
static void tk_capture(void) {
    if (tk_file) {
        const long target = tk_file_base + (long)((ticks() - tk_file_t0) * (uint64_t)TALK_RATE / freq);
        while (tk_file_pos < target) {
            tk_cap[tk_cap_w++ & (TK_CAP - 1)] = tk_file_pos < tk_file_n ? tk_file[tk_file_pos] : 0.0f;
            tk_file_pos++;
        }
        return;
    }
    if (!tk_rx_on) return;
    while (*(volatile uint16_t *)&snd_rx.used.idx != snd_rx.last_used) {
        const int slot = vq_wait(&snd_rx) / 3;
        const uint32_t bytes = vq_len >= 8 ? vq_len - 8 : 0;
        for (uint32_t i = 0; i < bytes / 2; i++) tk_cap[tk_cap_w++ & (TK_CAP - 1)] = (float)rx_buf[slot][i] / 32768.0f;
        rx_push(slot);
    }
}

static void tk_listen_start(void) {
    if (tk_file) {
        tk_file_t0 = ticks();
        tk_file_base = tk_file_pos;
    } else if (rx_stream >= 0 && snd_start(rx_stream, 3) == 0) {
        for (tk_rx_busy = 0; tk_rx_busy < SND_INFLIGHT; tk_rx_busy++) rx_push(tk_rx_busy);
        tk_rx_on = 1;
    }
}

/* pause the capture: the file is rewound to what the detector took (cap_r) */
static void tk_listen_stop(long cap_r) {
    if (tk_file) {
        tk_file_pos -= tk_cap_w - cap_r;
        tk_cap_w = cap_r;
    } else if (tk_rx_on) {
        snd_req[0] = 0x0105; /* STOP: the device gives the queued periods back */
        snd_req[1] = (uint32_t)rx_stream;
        snd_control(2, 1);
        snd_req[0] = 0x0103; /* RELEASE */
        snd_control(2, 1);
        while (*(volatile uint16_t *)&snd_rx.used.idx != snd_rx.last_used) vq_wait(&snd_rx);
        tk_rx_on = 0;
        tk_cap_w = cap_r;
    }
}

/* playback: finished periods back, then queue what the ring holds; a period is sent
 * full, or partial when flush is set or the device has nothing left */
static int tk_starved; /* the device ran dry while an answer was playing */
static void tk_pump(int flush) {
    while (snd_busy > 0 && *(volatile uint16_t *)&snd_tx.used.idx != snd_tx.last_used) {
        vq_wait(&snd_tx);
        snd_busy--;
    }
    while (snd_busy < SND_INFLIGHT) {
        const long have = tk_play_w - tk_play_r;
        if (have <= 0 || (have < SND_PERIOD && !flush && snd_busy > 0)) break;
        const int k = have < SND_PERIOD ? (int)have : SND_PERIOD;
        for (int i = 0; i < k; i++) snd_buf[snd_cur][i] = tk_play[(tk_play_r + i) & (TK_PLAY - 1)];
        tk_play_r += k;
        snd_fill = k;
        snd_xfer[snd_cur] = (uint32_t)snd_stream;
        const void *b[3] = {&snd_xfer[snd_cur], snd_buf[snd_cur], snd_status[snd_cur]};
        const uint32_t l[3] = {4, (uint32_t)k * 2u, 8};
        vq_push(&snd_tx, 2, snd_cur * 3, b, l, 3, 1);
        audio_played = 1;
        snd_busy++;
        snd_cur = (snd_cur + 1) % SND_INFLIGHT;
        snd_fill = 0;
    }
}

static void tk_play_pcm(const float *pcm, int n) {
    for (int i = 0; i < n; i++) {
        while (tk_play_w - tk_play_r >= TK_PLAY) tk_pump(0);
        float x = pcm[i] * 32767.0f; /* the hosted WAV writer's rounding */
        x = x > 32767.0f ? 32767.0f : (x < -32768.0f ? -32768.0f : x);
        tk_play[tk_play_w++ & (TK_PLAY - 1)] = (int16_t)(x < 0.0f ? x - 0.5f : x + 0.5f);
    }
}

static void put_json_str(const char *s) {
    putc_('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') putc_('\\');
        if ((unsigned char)*s >= 0x20) putc_(*s);
    }
    putc_('"');
}

/* the turn's prompt as the hosted talk.c builds it */
static int tk_prompt(const char *q, int *n, int n_end) {
    *n = 0;
    if (conv && (add(M_ROLE_USER, 0, n) || add(-1, q, n) || add(M_ROLE_END, 0, n) || add(M_ROLE_ASSISTANT, 0, n) || ctx.pos + *n + n_end + 16 > M_CTX)) {
        conv = 0;
        *n = 0;
    }
    if (!conv) {
        *n = 0;
        if (add(M_ROLE_SYSTEM, 0, n) || add(-1, TALK_SYSTEM, n) || add(M_ROLE_END, 0, n) || add(M_ROLE_USER, 0, n) || add(-1, q, n) ||
            add(M_ROLE_END, 0, n) || add(M_ROLE_ASSISTANT, 0, n))
            return -1;
        m_init(&ctx);
    }
    return 0;
}

static int ears_on;

static void talk(void) {
    static float x[TALK_FRAME], pcm[SAY_MAX_PCM];
    static char heard[1024], buf[4096], piece[256];
    static char cq[64][512];
    static int32_t end_ids[16];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    vad_t v;
    long cap_r = 0, spec_a = -1, spec_b = -1;
    int turn = 0, dropped = 0, spec_len = -1;
    const int n_end = m_chat_prefix(M_ROLE_END, end_ids, 16);
    if (mic_n > 0) {
        const uint64_t a = mic_addr, end = mic_addr + (uint64_t)mic_n * 4;
        if ((a & 3) || a < mem_base || end > mem_base + mem_size || (a < (uint64_t)(uintptr_t)__image_end && end > (uint64_t)(uintptr_t)__image_start)) {
            puts_("micfile=: the samples must be in RAM, outside the image, 4 byte aligned\n");
            return;
        }
        tk_file = (const float *)(uintptr_t)a;
        tk_file_n = mic_n;
    } else if (rx_stream < 0) {
        puts_("talk=1: no audio input (virtio-sound streams=2, or micfile=ADDR,N)\n");
        return;
    }
    if (!audio_ok || n_end < 0) {
        puts_("talk=1: no audio output\n");
        return;
    }
    if (ears_on && !board) {
        puts_("ears=1: no blackboard (bb=ADDR)\n");
        return;
    }
    puts_(ears_on ? "ears: speech recognizer and voice ready, replies come from the blackboard; listening after "
                  : "talk: speech recognizer, chat, voice ready; listening after ");
    put_milli(us(t_entry, ticks()));
    puts_(" ms\n");
    vad_init(&v, AUD_MAX);
    tk_listen_start();
    for (;;) {
        tk_capture();
        if (tk_cap_w - cap_r < TALK_FRAME) {
            if (tk_file && tk_file_pos >= tk_file_n + (long)(VAD_HANG + 2) * TALK_FRAME && !v.in_turn) break; /* input done */
            continue;
        }
        for (int i = 0; i < TALK_FRAME; i++) x[i] = tk_cap[(cap_r + i) & (TK_CAP - 1)];
        cap_r += TALK_FRAME;
        const long f0 = cap_r / TALK_FRAME - 1 - v.frame;
        tk_ftime[(cap_r / TALK_FRAME - 1) & 4095] = ticks();
        const int ev = vad_push(&v, x);
        const long a = (v.start + f0) * TALK_FRAME, b = (v.last + f0 + 1 + VAD_TAIL) * TALK_FRAME;
        if (ev == VAD_SPEC || (ev == VAD_END && (spec_a != a || spec_b != b))) {
            if (ev == VAD_END && spec_b >= 0) dropped++;
            for (long i = a; i < b; i++) hear_pcm[i - a] = tk_cap[i & (TK_CAP - 1)];
            spec_len = listen_text(hear_pcm, (int)(b - a), heard, (int)sizeof heard);
            spec_a = a;
            spec_b = b;
        }
        if (ev != VAD_END) continue;
        /* the turn is over */
        const uint64_t t_vad = tk_ftime[(v.last + f0) & 4095], t_heard = ticks();
        tk_listen_stop(cap_r);
        turn++;
        const int32_t *g;
        const int ng = listen_ids(&g);
        const int hl = spec_len;
        spec_a = spec_b = -1;
        if (hl <= 0) {
            puts_("talk: [nothing heard]\n");
            vad_reset(&v);
            tk_listen_start();
            continue;
        }
        puts_("\x1b[1;36m>\x1b[0m ");
        puts_(heard);
        puts_("\n");
        /* the answer: chat tokens, clauses, TTS steps, device feeding */
        int n = 0, nb = 0, n_out = 0, qh = 0, qt = 0, chat_done = 0, tts_on = 0, say_done = 0;
        uint32_t rng = 1, crc = 0;
        uint64_t t_first = 0, t_clause = 0;
        int dry = 0;
        uint64_t say_seen = 0, say_until = 0;
        tk_starved = 0;
        if (ears_on) { /* post what was heard; the reply comes as BB_SAY */
            bb_get(board, BB_SAY, buf, 1, &say_seen, 0, 0);
            const uint64_t now = ms_since_entry(ticks()) * 1000u;
            bb_put(board, BB_HEARD, heard, (uint32_t)hl, now);
            bb_emit(board, BB_SPEECH, BB_EV_HEARD, heard, (uint32_t)(hl < BB_EVENT_TEXT ? hl : BB_EVENT_TEXT), now);
            say_until = ticks() + freq * 8u; /* no reply in 8 s: listen again */
        } else if (tk_prompt(heard, &n, n_end) != 0 || m_eval(&ctx, ids, n, logits) != 0) {
            puts_("talk: question too long\n");
            vad_reset(&v);
            tk_listen_start();
            continue;
        }
        const long play0 = tk_play_w;
        for (;;) {
            tk_pump(chat_done && qh == qt && !tts_on);
            if (t_first == 0 && tk_play_r > play0) t_first = ticks();
            { /* the device ran dry before the answer's end: a gap */
                const int now_dry = t_first && snd_busy == 0 && tk_play_w == tk_play_r && !(chat_done && qh == qt && !tts_on);
                tk_starved += now_dry && !dry;
                dry = now_dry;
            }
            const long ahead = tk_play_w - tk_play_r + (long)snd_busy * SND_PERIOD;
            if (!tts_on && qh < qt) {
                say_done = say_begin(cq[qh++ % 64]) != 0;
                tts_on = !say_done;
            } else if (tts_on && (chat_done || ahead < TK_AHEAD)) {
                const int k = say_step(pcm, SAY_MAX_PCM, &say_done);
                if (k > 0) tk_play_pcm(pcm, k);
                if (k < 0 || say_done) tts_on = 0;
            } else if (!chat_done && ears_on) {
                uint64_t c;
                const int k = bb_get(board, BB_SAY, buf, (uint32_t)sizeof buf - 1, &c, 0, 0);
                if (k > 0 && c != say_seen) {
                    nb = k;
                    putn(buf, k);
                    bb_emit(board, BB_SPEECH, BB_EV_SAID, buf, (uint32_t)(k < BB_EVENT_TEXT ? k : BB_EVENT_TEXT), ms_since_entry(ticks()) * 1000u);
                    chat_done = 1;
                    int e;
                    while ((e = clause_end(buf, nb)) > 0 || (nb > 0 && (e = nb))) {
                        if (qt - qh < 64 && clause_clean(buf, e, cq[qt % 64], 512)) {
                            if (!t_clause) t_clause = ticks();
                            qt++;
                        }
                        for (int j = e; j < nb; j++) buf[j - e] = buf[j];
                        nb -= e;
                    }
                } else if (ticks() > say_until) {
                    puts_("[no reply]");
                    chat_done = 1;
                }
            } else if (!chat_done) {
                const int32_t tok = m_sample(logits, &greedy, &rng);
                if (hash_mode) crc = crc32_update(crc, (const unsigned char *)logits, sizeof logits);
                ids[n + n_out++] = tok;
                if (tok == M_TOK_EOS || tok == M_TOK_EOT || n_out >= TALK_MAX_GEN || n + n_out >= M_CTX) {
                    chat_done = 1;
                } else {
                    const int k = m_detokenize(tok, piece, (int)sizeof piece);
                    if (k > 0) {
                        putn(piece, k);
                        for (int j = 0; j < k && nb + 1 < (int)sizeof buf; j++) buf[nb++] = piece[j];
                    }
                    if (ctx.pos + 1 + n_end > M_CTX || m_eval(&ctx, &tok, 1, logits) != 0) chat_done = 1;
                }
                int c;
                while ((c = clause_end(buf, nb)) > 0 || (chat_done && nb > 0 && (c = nb))) {
                    if (qt - qh < 64 && clause_clean(buf, c, cq[qt % 64], 512)) {
                        if (!t_clause) t_clause = ticks();
                        qt++;
                    }
                    for (int j = c; j < nb; j++) buf[j - c] = buf[j];
                    nb -= c;
                }
                if (chat_done) conv = ctx.pos + n_end <= M_CTX && m_eval(&ctx, end_ids, n_end, logits) == 0;
            } else if (qh == qt && !tts_on) {
                if (tk_play_w == tk_play_r && snd_busy == 0) break; /* all played */
            }
        }
        const uint64_t t_done = ticks();
        puts_("\n{\"turn\": ");
        put_u64((uint64_t)turn);
        puts_(", \"seg\": [");
        put_u64((uint64_t)a);
        puts_(", ");
        put_u64((uint64_t)b);
        puts_("], \"heard\": ");
        put_json_str(heard);
        puts_(", \"heard_ids\": [");
        for (int i = 0; i < ng; i++) {
            if (i) puts_(", ");
            put_u64((uint64_t)g[i]);
        }
        puts_("], \"ids\": [");
        for (int i = 0; i < n_out; i++) {
            if (i) puts_(", ");
            put_u64((uint64_t)ids[n + i]);
        }
        puts_("], \"clauses\": [");
        for (int i = 0; i < qt; i++) {
            if (i) puts_(", ");
            put_json_str(cq[i % 64]);
        }
        puts_("], \"logits_crc32\": \"");
        put_hex32(crc);
        puts_("\", \"vad_end_ms\": ");
        put_u64(ms_since_entry(t_vad));
        puts_(", \"heard_ms\": ");
        put_u64(ms_since_entry(t_heard));
        puts_(", \"first_clause_ms\": ");
        put_u64(ms_since_entry(t_clause));
        puts_(", \"first_audio_ms\": ");
        put_u64(ms_since_entry(t_first));
        puts_(", \"done_ms\": ");
        put_u64(ms_since_entry(t_done));
        puts_(", \"latency_ms\": ");
        put_u64(t_first > t_vad ? us(t_vad, t_first) / 1000u : 0);
        puts_(", \"samples\": ");
        put_u64((uint64_t)(tk_play_w - play0));
        puts_(", \"dropped\": ");
        put_u64((uint64_t)dropped);
        puts_(", \"starved\": ");
        put_u64((uint64_t)tk_starved);
        puts_("}\n");
        dropped = 0;
        { /* deaf time, then listen again from here */
            const uint64_t until = ticks() + freq * TALK_DEAF_MS / 1000u;
            while (ticks() < until) {
            }
        }
        vad_reset(&v);
        tk_listen_start();
    }
    puts_("talk: input done\n");
}
#endif

#ifdef M_AREA_LEGS
/* ---- the legs area (runtime/robot/legs_area.c): walking for the robot's body ---- */
#include "rt.h"
#define LEGS_SAY(t) (puts_("\x1b[1;32mlegs\x1b[0m "), puts_(t), puts_("\n"))
static int legs_idle(void) {
    for (uint64_t t = ticks() + freq / 20000; ticks() < t;) { /* 50 us between polls */
    }
    return 0; /* waits for the body as long as it takes */
}
#define LEGS_IDLE() legs_idle()
#include "legs_area.c"
#endif

#ifdef M_AREA_BRAIN
/* ---- the brain area (runtime/robot/brain_area.c): the chat model decides for the robot ---- */
#include "rt.h"
static int brain_on;
#define BRAIN_PUTS(t) puts_(t)
static int brain_idle(void) {
    for (uint64_t t = ticks() + freq / 2000; ticks() < t;) { /* 0.5 ms between polls */
    }
    return 0;
}
#define BRAIN_IDLE() brain_idle()
#define BRAIN_NOW_US() us(t_entry, ticks())
#include "brain_area.c"
#endif

static uint64_t parse_hex(const char *s, const char **end) {
    uint64_t v = 0;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    for (;; s++) {
        const int d = *s >= '0' && *s <= '9' ? *s - '0' : *s >= 'a' && *s <= 'f' ? *s - 'a' + 10 : *s >= 'A' && *s <= 'F' ? *s - 'A' + 10 : -1;
        if (d < 0) break;
        v = v * 16 + (uint64_t)d;
    }
    *end = s;
    return v;
}

/* ---- the blackboard (bb=ADDR): memory shared with other images and the host ---- */
static uint64_t bb_addr;
static int bbping_area = -1, bbping_n = 50;
static const char *const area_name[BB_AREAS] = {"speech", "cortex", "vision", "motor", "body"};

/* bb=ADDR: in a device tree memory node that is not RAM, 2 MiB aligned; mapped to its end */
static int bb_setup(void) {
    for (int i = 0; i < n_memreg; i++) {
        const uint64_t b = memreg_base[i], e = b + memreg_size[i];
        if (b == mem_base || bb_addr < b || bb_addr >= e) continue;
        if ((bb_addr & (MIB2 - 1)) || ((e - bb_addr) & ~(MIB2 - 1)) < sizeof(bb)) break;
        bb_lo = bb_addr;
        bb_hi = bb_addr + ((e - bb_addr) & ~(MIB2 - 1));
        return 0;
    }
    puts_("bb=: the address must start a 2 MiB aligned part, at least ");
    put_u64(sizeof(bb));
    puts_(" bytes, of a memory node that is not this image's RAM\n");
    return -1;
}

static void put_area(int a) { puts_(a >= 0 && a < BB_AREAS ? area_name[a] : "?"); }

/* bbping=AREA[,N]: post N events as AREA, 10 a second, and print the other areas' events
 * until each has posted N or 5 s pass after ours; then the counts read and lost per area */
static void bb_ping(void) {
    static char t[64];
    uint64_t cur[BB_AREAS] = {0}, lost[BB_AREAS] = {0}, got[BB_AREAS] = {0}, bad = 0;
    bb_event e;
    const uint64_t t0 = ticks();
    uint64_t next = t0, end = 0;
    int k = 0;
    puts_("bb: ping as ");
    put_area(bbping_area);
    puts_(", boot ");
    put_u64(board->boot);
    puts_("\n");
    for (;;) {
        const uint64_t now = ticks();
        if (k < bbping_n && now >= next) {
            int n = 0;
            const char *p = "ping ";
            while (*p) t[n++] = *p++;
            uint64_t v = (uint64_t)k + 1, d = 1;
            while (d * 10 <= v) d *= 10;
            for (; d; d /= 10) t[n++] = (char)('0' + v / d % 10);
            bb_emit(board, bbping_area, BB_EV_NOTE, t, (uint32_t)n, us(t_entry, now));
            k++;
            next += freq / 10;
            if (k == bbping_n) end = now + 5 * freq;
        }
        int done = k == bbping_n;
        for (int a = 0; a < BB_AREAS; a++) {
            if (a == bbping_area) continue;
            while (bb_next(board, a, &cur[a], &e, &lost[a])) {
                got[a]++;
                bad += e.id != cur[a];
                if (e.id == 1 || e.id % 10 == 0) {
                    puts_("bb: ");
                    put_area(a);
                    puts_(" #");
                    put_u64(e.id);
                    puts_(": ");
                    putn(e.text, (int)e.len);
                    puts_("\n");
                }
            }
            done &= cur[a] >= (uint64_t)bbping_n || __atomic_load_n(&board->ring[a].head, __ATOMIC_ACQUIRE) == 0;
        }
        if (k == bbping_n && (done || now >= end)) break;
    }
    puts_("bb: done");
    for (int a = 0; a < BB_AREAS; a++) {
        if (a == bbping_area || (!got[a] && !lost[a])) continue;
        puts_(", ");
        put_area(a);
        puts_(" read ");
        put_u64(got[a]);
        puts_(" lost ");
        put_u64(lost[a]);
    }
    puts_(bad ? ", OUT OF ORDER\n" : "\n");
}

static int parse_int(const char *s) {
    int v = 0;
    while (*s >= '0' && *s <= '9') v = v * 10 + (*s++ - '0');
    return v;
}

void m_platform_main(const unsigned char *dtb, uint64_t entry_ticks);

/* fatal error: say so, power off if the bootargs asked for it, else stay halted */
static void halt(const char *why) {
    puts_(why);
    puts_("ggufc: halted\n");
    if (shutdown_after) psci_system_off();
}

/* bootargs: key=value ... prompt=rest of the line */
static const char *parse_bootargs(void) {
    const char *s = bootargs;
    while (*s) {
        while (*s == ' ') s++;
        if (prefix(s, "prompt=")) return s + 7;
        if (prefix(s, "max_tokens=")) max_tokens = parse_int(s + 11);
        if (prefix(s, "shutdown=1")) shutdown_after = 1;
        if (prefix(s, "hash=1")) hash_mode = 1;
#ifdef M_AREA_BRAIN
        if (prefix(s, "brain=1")) brain_on = 1;
#endif
        if (prefix(s, "bb=")) {
            const char *e;
            bb_addr = parse_hex(s + 3, &e);
        }
        if (prefix(s, "bbping=")) {
            bbping_area = parse_int(s + 7);
            for (const char *q = s + 7; *q && *q != ' '; q++)
                if (*q == ',') bbping_n = parse_int(q + 1);
        }
#ifdef M_DECIDE
        if (prefix(s, "drive=")) {
            const char *h = s + 6;
            if (h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h += 2;
            for (drive_addr = 0;; h++) {
                const int d = *h >= '0' && *h <= '9' ? *h - '0' : *h >= 'a' && *h <= 'f' ? *h - 'a' + 10 : *h >= 'A' && *h <= 'F' ? *h - 'A' + 10 : -1;
                if (d < 0) break;
                drive_addr = drive_addr * 16 + (uint64_t)d;
            }
        }
#endif
#ifdef M_SAY_SUB
        if (prefix(s, "voice=1")) voice_on = 1;
#endif
#ifdef AUD_RATE
        if (prefix(s, "audio=")) {
            const char *e;
            audio_addr = parse_hex(s + 6, &e);
            audio_n = *e == ',' ? parse_int(e + 1) : 0;
        }
        if (prefix(s, "listen=")) listen_s = parse_int(s + 7);
#endif
#if defined(M_SAY_SUB) && defined(M_LISTEN_SUB)
        if (prefix(s, "talk=1")) talk_on = 1;
        if (prefix(s, "ears=1")) ears_on = 1;
        if (prefix(s, "micfile=")) {
            const char *e;
            mic_addr = parse_hex(s + 8, &e);
            mic_n = *e == ',' ? parse_int(e + 1) : 0;
        }
#endif
        while (*s && *s != ' ') s++;
    }
    return 0;
}

static const char *prompt;
static void run_main(void);

/* Boot stub's entry for CPUs this image starts: core 0 is the main core the image moved
 * to (M_CPU_LIST), the others are workers. */
void m_platform_secondary(int core);
void m_platform_secondary(int core) {
    (void)core;
#ifdef M_DECIDE
    if (core == M_CORES) {
        mmu_enable();
        drive_reflex();
        return;
    }
#endif
#if M_CORES > 1
    if (core != 0) {
        worker(core);
        return;
    }
#endif
    mmu_enable();
    stk_top = __mstack_top;
    stk_bottom = __wstack_top;
    stack_paint();
    run_main();
}

void m_platform_main(const unsigned char *dtb, uint64_t entry_ticks) {
    t_entry = entry_ticks;
    freq = read_cntfrq_el0();
    if (fdt_scan(dtb) != 0 || !mem_size) {
        halt("ggufc: no usable device tree\n");
        return;
    }
    prompt = parse_bootargs();
    if ((const char *)dtb < __image_end && (const char *)dtb >= __image_start) {
        halt("ggufc: device tree inside the image\n");
        return;
    }
    if ((uint64_t)(uintptr_t)__image_start < mem_base || (uint64_t)(uintptr_t)__image_end > mem_base + mem_size)
        {
        halt("ggufc: image does not fit in RAM\n");
        return;
    }
    if (bb_addr && bb_setup() != 0) {
        halt("");
        return;
    }
    if (mmu_on() != 0) {
        halt("ggufc: RAM layout not supported\n");
        return;
    }
    t_mmu = ticks();
    stack_paint();
#ifdef M_WEIGHTS_EXTERNAL
    if (weights_from_initrd() != 0) {
        halt("");
        return;
    }
#endif
    t_weights = ticks();
#ifdef M_CPU_LIST
    { /* compute on the profile's cpus: move off a boot CPU that is not one of them */
        static const uint64_t list[] = {M_CPU_LIST};
        const uint64_t self = self_mpidr();
        unsigned i;
        int listed = 0;
        for (i = 0; i < sizeof list / sizeof list[0]; i++) listed |= list[i] == self;
        if (!listed) {
            moved_from = self;
            DSB();
            if (start_cpu(list[0], 0) != 0) {
                halt("");
                return;
            }
            for (;;) __asm__ volatile("wfe"); /* the boot CPU stays parked */
        }
    }
#endif
    run_main();
}

/* The main core's work: start the workers, then answer. */
static void run_main(void) {
#ifndef M_NO_MODEL
    static char line[1024];
#endif
    main_mpidr = self_mpidr();
#if M_CORES > 1
    if (start_cores() != 0) {
        halt("");
        return;
    }
#endif
    puts_("ggufc image: ");
#ifdef M_NO_MODEL
    puts_("no model, MMU on after ");
#else
    put_u64(M_RAM_BYTES);
    puts_(" bytes model RAM, MMU on after ");
#endif
    put_milli(us(t_entry, t_mmu));
    puts_(" ms, ");
    put_u64(M_CORES);
#if M_CORES > 1
    puts_(" cores up after ");
    put_milli(us(t_entry, t_cores));
    puts_(" ms\n");
#else
    puts_(" core\n");
#endif
    if (bb_lo) {
        board = (bb *)(uintptr_t)bb_lo;
        if (bb_check(board, bb_hi - bb_lo) != 0) {
            puts_("bb: no blackboard of this layout at 0x");
            put_hex64(bb_lo);
            puts_(" (the program that shares it initializes it first)\n");
            board = 0;
        } else {
            puts_("bb: blackboard at 0x");
            put_hex64(bb_lo);
            puts_(", ");
            put_u64((uint64_t)sizeof(bb));
            puts_(" bytes\n");
        }
    }
    if (board && bbping_area >= 0 && bbping_area < BB_AREAS) {
        bb_ping();
        if (shutdown_after) {
            psci_system_off();
            puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
        }
    }
#ifdef M_NO_MODEL /* the chat's helpers, unused here */
    (void)getc_, (void)crc32_update, (void)t_first_answer_token, (void)moved_from, (void)stack_used, (void)conv;
#endif
#ifdef M_AREA_LEGS
    if (!board) {
        halt("legs: no blackboard (bb=ADDR)\n");
        return;
    }
    legs_area(board);
    psci_system_off();
    puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
    for (;;) __asm__ volatile("wfe");
#endif
#ifdef M_AREA_BRAIN
    if (brain_on) {
        if (!board) {
            halt("brain=1: no blackboard (bb=ADDR)\n");
            return;
        }
        puts_("\x1b[1;35mbrain\x1b[0m ");
        brain_area(board, &ctx);
        psci_system_off();
        puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
        for (;;) __asm__ volatile("wfe");
    }
#endif
#ifndef M_NO_MODEL
#ifdef M_SAY_SUB
    audio_ok = snd_init() == 0;
    puts_(audio_ok ? "audio: virtio-sound, " : "audio: none (no virtio-sound device)\n");
    if (audio_ok) puts_(voice_on ? "answers are spoken (/voice to toggle)\n" : "/voice to speak the answers, /say <text>\n");
#endif
#ifdef AUD_RATE
    if (snd_dev_init() == 0) rx_stream = snd_find(1, 3);
#if defined(M_SAY_SUB) && defined(M_LISTEN_SUB)
    if (mic_n > 0) {
        puts_("audio in: micfile, ");
        put_u64((uint64_t)mic_n);
        puts_(" samples at 0x");
        put_hex64(mic_addr);
        puts_("\n");
    } else
#endif
    puts_(rx_stream >= 0 ? "audio in: virtio-sound, /listen [seconds] to speak\n" : "audio in: none (no virtio-sound input stream)\n");
    if (audio_n > 0) {
        const uint64_t a = audio_addr, end = audio_addr + (uint64_t)audio_n * 4;
        if (audio_n > AUD_MAX || (a & 3) || a < mem_base || end > mem_base + mem_size || (a < (uint64_t)(uintptr_t)__image_end && end > (uint64_t)(uintptr_t)__image_start)) {
            puts_("audio=: the samples must be in RAM, outside the image, 4 byte aligned, at most the build's maximum input\n");
        } else {
            transcribe((const float *)(uintptr_t)a, audio_n);
        }
    }
    if (listen_s > 0) hear_listen(listen_s);
#if defined(M_SAY_SUB) && defined(M_LISTEN_SUB)
    if (talk_on) {
        talk();
        if (shutdown_after) {
            for (uint64_t t = ticks() + freq / 2; ticks() < t;) { /* the last periods play */
            }
            psci_system_off();
            puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
        }
    }
#endif
    if ((audio_n > 0 || listen_s > 0) && shutdown_after) {
        psci_system_off();
        puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
    }
#endif
#ifdef M_DECIDE
    if (drive_addr) {
        drive();
        if (shutdown_after) {
            psci_system_off();
            puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
        }
        for (;;) __asm__ volatile("wfe");
    }
#endif
    if (prompt) {
        answer(prompt, 0);
        if (shutdown_after) {
            psci_system_off();
            puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
        }
    }
    if (!hash_mode)
        puts_("\x1b[2mtype a question; /help for commands, Esc stops an answer\x1b[0m\n\n");
    for (;;) { /* questions from the console */
        int n = 0, c;
        puts_(hash_mode ? "> " : "\x1b[1;36m>\x1b[0m ");
        while ((c = getc_()) != '\r' && c != '\n') {
            if ((c == 0x7f || c == 8) && n > 0) {
                n--;
                puts_("\b \b");
            } else if (c >= 0x20 && n + 1 < (int)sizeof line) {
                line[n++] = (char)c;
                putc_((char)c);
            }
        }
        line[n] = 0;
        puts_("\n");
        if (streq(line, "/help")) {
            puts_("/reset  new conversation\n/stats  context and memory\n/off    power off\n");
#ifdef M_SAY_SUB
            puts_("/say <text>  speak the text\n/voice  speak every answer (on/off)\n");
#endif
#ifdef AUD_RATE
            puts_("/listen [s]  record s seconds (default 5) and transcribe\n");
        } else if (streq(line, "/listen") || prefix(line, "/listen ")) {
            hear_listen(line[7] ? parse_int(line + 8) : 5);
#endif
#ifdef M_SAY_SUB
        } else if (prefix(line, "/say ")) {
            speak(line + 5);
        } else if (streq(line, "/voice")) {
            voice_on = !voice_on;
            puts_(voice_on ? "[voice on]\n" : "[voice off]\n");
#endif
        } else if (streq(line, "/stats")) {
            puts_("context ");
            put_u64(conv ? (uint64_t)ctx.pos : 0);
            puts_("/");
            put_u64(M_CTX);
            puts_(" tokens, model RAM ");
            put_u64(M_RAM_BYTES);
            puts_(" bytes, ");
            put_u64(M_CORES);
            puts_(" cores, main cpu 0x");
            put_hex64(main_mpidr);
            puts_("\n");
        } else if (streq(line, "/reset")) {
            conv = 0;
            puts_("[new conversation]\n");
        } else if (streq(line, "/off")) {
            psci_system_off();
            puts_(has_psci ? "ggufc: PSCI SYSTEM_OFF returned\n" : "ggufc: no PSCI to power off, halted\n");
            for (;;) __asm__ volatile("wfe");
        } else if (n) {
            answer(line, 1);
        }
    }
#endif
}
