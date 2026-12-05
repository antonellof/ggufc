/* Byte level BPE tokenizer of a generated model. Included into model.c after the
 * kernels; reads the tables that ggufc wrote into weights.bin (offsets M_TOK_*_OFF)
 * and the class table unicode_flags.h. No heap, no recursion, no libc.
 *
 * Reproduces llama.cpp's tokenizer for the supported pre-tokenizers:
 *   - user defined tokens (and control tokens in chat pieces) are cut out of the text
 *     first, longest token text first, leftmost occurrence first;
 *   - every other fragment is decoded as UTF-8 (an invalid byte becomes U+FFFD),
 *     split into pieces by the pre-tokenizer (M_TOK_PRE 1: every \p{N} alone, then
 *     the GPT-2 rule; 2: the Qwen2 rule; 3: the Llama 3 rule, Qwen2 with numbers in
 *     runs of up to three), each piece is re-encoded as UTF-8 and merged by BPE:
 *     always the pair of lowest merge rank, leftmost on a tie. With 3 (llama.cpp
 *     ignore_merges) a piece whose bytes are a token's is that token, unmerged;
 *   - M_TOK_PRE 4 (soprano) is not byte level: whitespace runs become one space, the
 *     text is lower cased (llama.cpp unicode_tolower), every \p{N} is a piece, the
 *     rest splits into runs of space, of [\p{L}\p{N}_] and of anything else; BPE
 *     starts from one symbol per character, and a symbol left without a token
 *     becomes M_TOK_UNK.
 * BPE runs in place in the caller's output array, so `max` must also hold the bytes
 * of the longest piece; max >= strlen(text) is always enough. */

#define M_TOK_U32(off) ((const uint32_t *)(const void *)(M_WBASE + (off)))
#define M_TOK_U8(off) ((const uint8_t *)(const void *)(M_WBASE + (off)))
#define M_TOK_NONE 0xFFFFFFFFu

static int tok_class(uint32_t c) {
    int lo = 0, hi = M_UC_N_RANGES - 1;
    if (c >= 0x110000u) return 0;
    while (lo < hi) { /* last range with start <= c */
        const int mid = (lo + hi + 1) / 2;
        if (m_uc_start[mid] <= c) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return m_uc_class[lo];
}

/* One code point at s[p], p < end, as llama.cpp's unicode_cpt_from_utf8 reads it. */
static uint32_t tok_decode(const unsigned char *s, int p, int end, int *len) {
    const unsigned c = s[p];
    uint32_t r;
    *len = 1;
    if (!(c & 0x80)) return c;
    if (!(c & 0x40)) return 0xFFFDu;
    if (!(c & 0x20)) {
        if (p + 1 >= end || (s[p + 1] & 0xc0) != 0x80) return 0xFFFDu;
        r = ((uint32_t)(c & 0x1f) << 6) | (s[p + 1] & 0x3fu);
        if (r < 0x80) return 0xFFFDu;
        *len = 2;
        return r;
    }
    if (!(c & 0x10)) {
        if (p + 2 >= end || (s[p + 1] & 0xc0) != 0x80 || (s[p + 2] & 0xc0) != 0x80) return 0xFFFDu;
        r = ((uint32_t)(c & 0x0f) << 12) | ((uint32_t)(s[p + 1] & 0x3f) << 6) | (s[p + 2] & 0x3fu);
        if (r < 0x800) return 0xFFFDu;
        *len = 3;
        return r;
    }
    if (!(c & 0x08)) {
        if (p + 3 >= end || (s[p + 1] & 0xc0) != 0x80 || (s[p + 2] & 0xc0) != 0x80 || (s[p + 3] & 0xc0) != 0x80) return 0xFFFDu;
        r = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[p + 1] & 0x3f) << 12) | ((uint32_t)(s[p + 2] & 0x3f) << 6) | (s[p + 3] & 0x3fu);
        if (r < 0x10000 || r > 0x10ffff) return 0xFFFDu;
        *len = 4;
        return r;
    }
    return 0xFFFDu;
}

#if M_TOK_PRE != 4 /* byte level pre-tokenizers */
/* Cursor over a fragment [beg, end): code point, class and next position at p. */
typedef struct {
    const unsigned char *s;
    int end;
} tok_frag;

#define TOK_OUT 0xFFFFFFFFu /* past the end of the fragment */
#define TOK_DEF 8           /* class bit: inside the fragment (llama.cpp flags != 0) */

static uint32_t tok_cpt(const tok_frag *f, int p) {
    int n;
    return p < f->end ? tok_decode(f->s, p, f->end, &n) : TOK_OUT;
}

static int tok_cls(const tok_frag *f, int p) {
    int n;
    return p < f->end ? tok_class(tok_decode(f->s, p, f->end, &n)) | TOK_DEF : 0;
}

static int tok_next(const tok_frag *f, int p) {
    int n;
    if (p >= f->end) return p + 1;
    (void)tok_decode(f->s, p, f->end, &n);
    return p + n;
}

/* UTF-8 of code point c into u; returns its length */
static int tok_encode(uint32_t c, unsigned char *u) {
    int m = 0;
    if (c < 0x80) {
        u[m++] = (unsigned char)c;
    } else if (c < 0x800) {
        u[m++] = (unsigned char)(0xc0 | (c >> 6));
        u[m++] = (unsigned char)(0x80 | (c & 0x3f));
    } else if (c < 0x10000) {
        u[m++] = (unsigned char)(0xe0 | (c >> 12));
        u[m++] = (unsigned char)(0x80 | ((c >> 6) & 0x3f));
        u[m++] = (unsigned char)(0x80 | (c & 0x3f));
    } else {
        u[m++] = (unsigned char)(0xf0 | (c >> 18));
        u[m++] = (unsigned char)(0x80 | ((c >> 12) & 0x3f));
        u[m++] = (unsigned char)(0x80 | ((c >> 6) & 0x3f));
        u[m++] = (unsigned char)(0x80 | (c & 0x3f));
    }
    return m;
}

#if M_TOK_PRE == 3
/* ignore_merges: the token whose bytes are the re-encoded piece [a, b), or M_TOK_NONE.
 * FNV-1a hash, open addressing (the converter's vocab_hash). */
static uint32_t tok_whole(const tok_frag *f, int a, int b) {
    const uint32_t *vt = M_TOK_U32(M_TOK_VOCAB_OFF);
    const uint32_t *offs = M_TOK_U32(M_TOK_OFFSETS_OFF);
    const uint8_t *bytes = M_TOK_U8(M_TOK_BYTES_OFF);
    uint32_t h = 2166136261u, total = 0;
    int p = a;
    while (p < b) {
        unsigned char u[4];
        int len, m, i;
        m = tok_encode(tok_decode(f->s, p, f->end, &len), u);
        for (i = 0; i < m; i++) h = (h ^ u[i]) * 16777619u;
        total += (uint32_t)m;
        p += len;
    }
    for (h &= M_TOK_VOCAB_MASK; vt[h] != M_TOK_NONE; h = (h + 1) & M_TOK_VOCAB_MASK) {
        const uint32_t id = vt[h];
        uint32_t j = offs[id];
        int same = offs[id + 1] - offs[id] == total;
        for (p = a; same && p < b;) {
            unsigned char u[4];
            int len, m, i;
            m = tok_encode(tok_decode(f->s, p, f->end, &len), u);
            for (i = 0; i < m; i++) same &= bytes[j++] == u[i];
            p += len;
        }
        if (same) return id;
    }
    return M_TOK_NONE;
}
#endif

#endif

/* Merges symbols sym[0..k) in place, always the pair of lowest rank, leftmost on a
 * tie; returns the new count. A symbol M_TOK_NONE (no token) never merges. */
static int tok_merge(int32_t *sym, int k) {
    const uint32_t *merges = M_TOK_U32(M_TOK_MERGES_OFF);
    for (;;) {
        uint32_t best_rank = M_TOK_NONE, best_res = 0;
        int best = -1, i;
        for (i = 0; i + 1 < k; i++) {
            const uint32_t l = (uint32_t)sym[i], r = (uint32_t)sym[i + 1];
            uint32_t h = (l * 2654435761u + r * 2246822519u) & M_TOK_MERGE_MASK;
            if (l == M_TOK_NONE || r == M_TOK_NONE) continue; /* byte without a token */
            while (merges[h * 4] != M_TOK_NONE) {
                if (merges[h * 4] == l && merges[h * 4 + 1] == r) {
                    if (merges[h * 4 + 2] < best_rank) {
                        best_rank = merges[h * 4 + 2];
                        best_res = merges[h * 4 + 3];
                        best = i;
                    }
                    break;
                }
                h = (h + 1) & M_TOK_MERGE_MASK;
            }
        }
        if (best < 0) break;
        sym[best] = (int32_t)best_res;
        for (i = best + 1; i + 1 < k; i++) sym[i] = sym[i + 1];
        k--;
    }
    return k;
}

#if M_TOK_PRE != 4
/* BPE of the piece [a, b) of fragment f, appended to out[*n ..]. */
static int tok_bpe(const tok_frag *f, int a, int b, int32_t *out, int *n, int max) {
    const uint32_t *byte_tok = M_TOK_U32(M_TOK_BYTE_OFF);
    int k = 0, p = a;
    int32_t *sym = out + *n;
#if M_TOK_PRE == 3
    {
        const uint32_t id = tok_whole(f, a, b);
        if (id != M_TOK_NONE) {
            if (*n + 1 > max) return M_ERR_ARG;
            out[(*n)++] = (int32_t)id;
            return 0;
        }
    }
#endif
    while (p < b) { /* re-encode code points (an invalid byte became U+FFFD) */
        int len;
        const uint32_t c = tok_decode(f->s, p, f->end, &len);
        unsigned char u[4];
        int m, i;
        m = tok_encode(c, u);
        if (*n + k + m > max) return M_ERR_ARG;
        for (i = 0; i < m; i++) sym[k++] = (int32_t)byte_tok[u[i]];
        p += len;
    }
    k = tok_merge(sym, k);
    { /* bytes without a token are dropped, as llama.cpp's byte fallback finds none */
        int i, j = 0;
        for (i = 0; i < k; i++)
            if ((uint32_t)sym[i] != M_TOK_NONE) sym[j++] = sym[i];
        *n += j;
    }
    return 0;
}

#define TOK_PIECE(endpos)                                              \
    do {                                                               \
        if ((endpos) > prev) {                                         \
            const int e_ = tok_bpe(f, prev, (endpos), out, n, max);    \
            if (e_ < 0) return e_;                                     \
        }                                                              \
        prev = (endpos);                                               \
    } while (0)
#endif

#if M_TOK_PRE == 1
/* llama.cpp unicode_regex_split_custom_gpt2 on [beg, f->end) */
static int tok_split_gpt2(const tok_frag *f, int beg, int32_t *out, int *n, int max) {
    int pos = beg, prev = beg;
    while (pos < f->end) {
        const uint32_t cpt = tok_cpt(f, pos);
        const int flags = tok_cls(f, pos);
        int flags2, nw, q;
        if (cpt == '\'' && tok_next(f, pos) < f->end) {
            const int p1 = tok_next(f, pos);
            const uint32_t c1 = tok_cpt(f, p1);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos = tok_next(f, p1);
                TOK_PIECE(pos);
                continue;
            }
            if (tok_next(f, p1) < f->end) {
                const uint32_t c2 = tok_cpt(f, tok_next(f, p1));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos = tok_next(f, tok_next(f, p1));
                    TOK_PIECE(pos);
                    continue;
                }
            }
        }
        flags2 = cpt == ' ' ? tok_cls(f, tok_next(f, pos)) : flags;
        if (flags2 & M_UC_LETTER) { /* <space>?\p{L}+ */
            if (cpt == ' ') pos = tok_next(f, pos);
            while (flags2 & M_UC_LETTER) {
                pos = tok_next(f, pos);
                flags2 = tok_cls(f, pos);
            }
            TOK_PIECE(pos);
            continue;
        }
        if (flags2 & M_UC_NUMBER) { /* <space>?\p{N}+ */
            if (cpt == ' ') pos = tok_next(f, pos);
            while (flags2 & M_UC_NUMBER) {
                pos = tok_next(f, pos);
                flags2 = tok_cls(f, pos);
            }
            TOK_PIECE(pos);
            continue;
        }
        if (!(flags2 & (M_UC_SPACE | M_UC_LETTER | M_UC_NUMBER)) && flags2) { /* <space>?[^\s\p{L}\p{N}]+ */
            if (cpt == ' ') pos = tok_next(f, pos);
            while (!(flags2 & (M_UC_SPACE | M_UC_LETTER | M_UC_NUMBER)) && flags2) {
                pos = tok_next(f, pos);
                flags2 = tok_cls(f, pos);
            }
            TOK_PIECE(pos);
            continue;
        }
        nw = 0;
        q = pos;
        while (tok_cls(f, q) & M_UC_SPACE) {
            nw++;
            q = tok_next(f, q);
        }
        if (nw > 1 && tok_cpt(f, q) != TOK_OUT) { /* \s+(?!\S) */
            int i;
            for (i = 0; i < nw - 1; i++) pos = tok_next(f, pos);
            TOK_PIECE(pos);
            continue;
        }
        if (nw > 0) { /* \s+ */
            pos = q;
            TOK_PIECE(pos);
            continue;
        }
        pos = tok_next(f, pos); /* no match */
        TOK_PIECE(pos);
    }
    return 0;
}

#endif

#if M_TOK_PRE == 2 || M_TOK_PRE == 3 || M_TOK_PRE == 5
/* letters of a word: \p{L}, and for qwen35 (M_TOK_PRE 5) also \p{M} */
#if M_TOK_PRE == 5
#define TOK_LM (M_UC_LETTER | M_UC_MARK)
#else
#define TOK_LM M_UC_LETTER
#endif
static uint32_t tok_lower_ascii(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* llama.cpp unicode_regex_split_custom_qwen2 (M_TOK_PRE 2), _llama3 (3) or _qwen35 (5)
 * on [beg, f->end); llama3 differs in \p{N}{1,3} against \p{N}, qwen35 in letter runs
 * of [\p{L}\p{M}] (TOK_LM) */
static int tok_split_qwen2(const tok_frag *f, int beg, int32_t *out, int *n, int max) {
    int pos = beg, prev = beg;
    while (pos < f->end) {
        const uint32_t cpt = tok_cpt(f, pos);
        const int flags = tok_cls(f, pos);
        int flags2, nw, q, last_rn;
        if (cpt == '\'' && tok_next(f, pos) < f->end) {
            const int p1 = tok_next(f, pos);
            const uint32_t c1 = tok_lower_ascii(tok_cpt(f, p1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos = tok_next(f, p1);
                TOK_PIECE(pos);
                continue;
            }
            if (tok_next(f, p1) < f->end) {
                const uint32_t c2 = tok_lower_ascii(tok_cpt(f, tok_next(f, p1)));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos = tok_next(f, tok_next(f, p1));
                    TOK_PIECE(pos);
                    continue;
                }
            }
        }
        if (!(cpt == '\r' || cpt == '\n' || (flags & M_UC_NUMBER))) { /* [^\r\n\p{L}\p{N}]?\p{L}+ */
            if ((flags & TOK_LM) || (tok_cls(f, tok_next(f, pos)) & TOK_LM)) {
                pos = tok_next(f, pos);
                while (tok_cls(f, pos) & TOK_LM) pos = tok_next(f, pos);
                TOK_PIECE(pos);
                continue;
            }
        }
#if M_TOK_PRE == 3
        if (flags & M_UC_NUMBER) { /* \p{N}{1,3} */
            int run = 0;
            while (tok_cls(f, pos) & M_UC_NUMBER) {
                pos = tok_next(f, pos);
                if (++run == 3) {
                    TOK_PIECE(pos);
                    run = 0;
                }
            }
            TOK_PIECE(pos);
            continue;
        }
#else
        if (flags & M_UC_NUMBER) { /* \p{N} */
            pos = tok_next(f, pos);
            TOK_PIECE(pos);
            continue;
        }
#endif
        flags2 = cpt == ' ' ? tok_cls(f, tok_next(f, pos)) : flags;
        if (!(flags2 & (M_UC_SPACE | TOK_LM | M_UC_NUMBER)) && flags) { /* <space>?[^\s\p{L}\p{N}]+[\r\n]* */
            uint32_t c2;
            if (cpt == ' ') pos = tok_next(f, pos);
            while (!(flags2 & (M_UC_SPACE | TOK_LM | M_UC_NUMBER)) && flags2) {
                pos = tok_next(f, pos);
                flags2 = tok_cls(f, pos);
            }
            c2 = tok_cpt(f, pos);
            while (c2 == '\r' || c2 == '\n') {
                pos = tok_next(f, pos);
                c2 = tok_cpt(f, pos);
            }
            TOK_PIECE(pos);
            continue;
        }
        nw = 0;
        q = pos;
        last_rn = -1;
        while (tok_cls(f, q) & M_UC_SPACE) {
            const uint32_t c2 = tok_cpt(f, q);
            q = tok_next(f, q);
            if (c2 == '\r' || c2 == '\n') last_rn = q;
            nw++;
        }
        if (last_rn >= 0) { /* \s*[\r\n]+ */
            pos = last_rn;
            TOK_PIECE(pos);
            continue;
        }
        if (nw > 1 && tok_cpt(f, q) != TOK_OUT) { /* \s+(?!\S) */
            int i;
            for (i = 0; i < nw - 1; i++) pos = tok_next(f, pos);
            TOK_PIECE(pos);
            continue;
        }
        if (nw > 0) { /* \s+ */
            pos = q;
            TOK_PIECE(pos);
            continue;
        }
        pos = tok_next(f, pos); /* no match */
        TOK_PIECE(pos);
    }
    return 0;
}

#endif

#if M_TOK_PRE == 4
/* llama.cpp unicode_tolower: binary search of the lower case map. */
static uint32_t tok_lower(uint32_t c) {
    int lo = 0, hi = M_UC_N_LOWER - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (m_uc_lower[mid][0] == c) return m_uc_lower[mid][1];
        if (m_uc_lower[mid][0] < c) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return c;
}

/* Class of a normalized character for the second soprano rule: 0 space, 1 word
 * ([\p{L}\p{N}_]), 2 anything else; 3 a number, which is a piece of its own (the
 * first rule \p{N}). */
static int tok_soprano_class(uint32_t c) {
    const int f = tok_class(c);
    if (c == ' ') return 0;
    if (f & M_UC_NUMBER) return 3;
    if ((f & M_UC_LETTER) || c == '_') return 1;
    return 2;
}

/* Ends the piece sym[0..k): BPE, then every symbol without a token becomes UNK. */
static void tok_soprano_piece(int32_t *out, int *n, int k) {
    int i;
    k = tok_merge(out + *n, k);
    for (i = 0; i < k; i++)
        if ((uint32_t)out[*n + i] == M_TOK_NONE) out[*n + i] = M_TOK_UNK;
    *n += k;
}

/* The fragment [a, b): normalize, split and BPE in one pass. One symbol per
 * normalized character; there are at most as many as bytes (a whitespace run gives
 * one, U+0130 of two bytes gives two), so max >= strlen(text) holds them. */
static int tok_fragment(const unsigned char *s, int a, int b, int32_t *out, int *n, int max) {
    const uint32_t *chr_tok = M_TOK_U32(M_TOK_BYTE_OFF);
    int p = a, k = 0, cls = -1, space = 0;
    while (p < b) {
        uint32_t c[2];
        int len, m = 1, i;
        const uint32_t raw = tok_decode(s, p, b, &len);
        p += len;
        if (tok_class(raw) & M_UC_SPACE) {
            if (space) continue;
            space = 1;
            c[0] = ' ';
        } else {
            space = 0;
            if (raw == 0x130) { /* full lower case: i and U+0307 */
                c[0] = 'i';
                c[1] = 0x307;
                m = 2;
            } else {
                c[0] = tok_lower(raw);
            }
        }
        for (i = 0; i < m; i++) {
            const int cl = tok_soprano_class(c[i]);
            if (k > 0 && (cl != cls || cl == 3)) {
                tok_soprano_piece(out, n, k);
                k = 0;
            }
            cls = cl;
            if (*n + k + 1 > max) return M_ERR_ARG;
            out[*n + k++] = (int32_t)(c[i] < 128 ? chr_tok[c[i]] : M_TOK_NONE);
        }
    }
    if (k > 0) tok_soprano_piece(out, n, k);
    return 0;
}
#else
/* A raw fragment [a, b) of s: pre-tokenize and BPE. */
static int tok_fragment(const unsigned char *s, int a, int b, int32_t *out, int *n, int max) {
#if M_TOK_PRE == 1
    /* first rule \p{N}: every number code point is a segment of its own */
    int p = a, seg = a;
    while (p < b) {
        tok_frag f;
        int len;
        const uint32_t c = tok_decode(s, p, b, &len);
        if (tok_class(c) & M_UC_NUMBER) {
            int e;
            if (p > seg) {
                f.s = s;
                f.end = p;
                e = tok_split_gpt2(&f, seg, out, n, max);
                if (e < 0) return e;
            }
            f.s = s;
            f.end = p + len;
            e = tok_split_gpt2(&f, p, out, n, max);
            if (e < 0) return e;
            seg = p + len;
        }
        p += len;
    }
    if (b > seg) {
        tok_frag f;
        f.s = s;
        f.end = b;
        return tok_split_gpt2(&f, seg, out, n, max);
    }
    return 0;
#elif M_TOK_PRE == 2 || M_TOK_PRE == 3 || M_TOK_PRE == 5
    tok_frag f;
    f.s = s;
    f.end = b;
    return tok_split_qwen2(&f, a, out, n, max);
#else
#error "unknown M_TOK_PRE"
#endif
}
#endif

/* Text of len bytes: cut out special tokens (all of them if special, else only user
 * defined ones), tokenize the rest. An explicit stack replaces recursion: entries
 * are (a, b, k) ranges still to scan from special k on, or (-1, id, 0) to emit id. */
static int tok_text(const unsigned char *s, int len, int special, int32_t *out, int max) {
    const uint32_t *offs = M_TOK_U32(M_TOK_OFFSETS_OFF);
    const uint8_t *bytes = M_TOK_U8(M_TOK_BYTES_OFF);
    const uint8_t *kind = M_TOK_U8(M_TOK_KIND_OFF);
    const uint32_t *spec = M_TOK_U32(M_TOK_SPECIAL_OFF);
    int st[3 * (M_TOK_N_SPECIAL + 2)][3];
    int sp = 0, n = 0;
    st[sp][0] = 0;
    st[sp][1] = len;
    st[sp][2] = 0;
    sp++;
    while (sp > 0) {
        int a, b, k, found = -1;
        sp--;
        a = st[sp][0];
        b = st[sp][1];
        k = st[sp][2];
        if (a < 0) {
            if (n >= max) return M_ERR_ARG;
            out[n++] = b;
            continue;
        }
        if (a >= b) continue;
        for (; k < M_TOK_N_SPECIAL; k++) {
            const uint32_t id = spec[k];
            const int tl = (int)(offs[id + 1] - offs[id]);
            const unsigned char *tt = bytes + offs[id];
            int p;
            if (!special && kind[id] == 1) continue; /* control tokens only in chat pieces */
            for (p = a; p + tl <= b; p++) {
                int i = 0;
                while (i < tl && s[p + i] == tt[i]) i++;
                if (i == tl) break;
            }
            if (p + tl <= b) {
                found = p;
                break;
            }
        }
        if (found < 0) {
            const int e = tok_fragment(s, a, b, out, &n, max);
            if (e < 0) return e;
            continue;
        }
        {
            const uint32_t id = spec[k];
            const int tl = (int)(offs[id + 1] - offs[id]);
            /* right part (same special k), the token, left part (next specials) */
            st[sp][0] = found + tl;
            st[sp][1] = b;
            st[sp][2] = k;
            sp++;
            st[sp][0] = -1;
            st[sp][1] = (int)id;
            st[sp][2] = 0;
            sp++;
            st[sp][0] = a;
            st[sp][1] = found;
            st[sp][2] = k + 1;
            sp++;
        }
    }
    return n;
}

int m_tokenize(const char *text, int32_t *out, int max) {
    if (!text || !out || max < 0) return M_ERR_ARG;
    return tok_text((const unsigned char *)text, (int)strlen(text), 0, out, max);
}

int m_detokenize(int32_t tok, char *out, int max) {
    const uint32_t *offs = M_TOK_U32(M_TOK_OFFSETS_OFF);
    const uint8_t *bytes = M_TOK_U8(M_TOK_BYTES_OFF);
    const uint8_t *kind = M_TOK_U8(M_TOK_KIND_OFF);
    int len, i;
    if (tok < 0 || tok >= M_VOCAB || !out) return M_ERR_ARG;
    if (kind[tok] == 1 || kind[tok] == 3) return 0; /* control and unused tokens print nothing */
    len = (int)(offs[tok + 1] - offs[tok]);
    if (len > max) return M_ERR_ARG;
    for (i = 0; i < len; i++) out[i] = (char)bytes[offs[tok] + i];
    return len;
}

int m_chat_prefix(int role, int32_t *out, int max) {
    if (role < 0 || role > M_ROLE_DEFAULT_SYSTEM || !out || max < 0) return M_ERR_ARG;
    return tok_text((const unsigned char *)m_chat_piece[role], (int)strlen(m_chat_piece[role]), 1, out, max);
}
