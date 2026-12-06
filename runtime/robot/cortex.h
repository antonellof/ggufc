/* The robot's "cortex": a chat model turns what was heard (and what is seen) into one of
 * a fixed set of actions plus a short spoken reply. The action is not generated freely:
 * after the prompt and "ACTION:", every allowed action is scored by the model (the sum of
 * its tokens' log probabilities) and the most likely one is taken, so the answer is
 * always a valid action and the same for the same input. Then the reply is generated
 * greedily after " | SAY:". Uses the generated library of one chat model (model.h), and
 * expf and log10f (libm, or rt.c on the image). */
#ifndef M_CORTEX_H
#define M_CORTEX_H

enum { CX_FETCH_BALL, CX_GO_BOX, CX_GO_PERSON, CX_STOP, CX_COME_BACK, CX_TURN_LEFT, CX_TURN_RIGHT, CX_SIT, CX_NONE, CX_ACTIONS };
static const char *const cx_action_name[CX_ACTIONS] = {"FETCH BALL", "GO BOX", "GO PERSON", "STOP", "COME BACK", "TURN LEFT", "TURN RIGHT", "SIT", "NONE"};

#define CX_SYSTEM \
    "You are the brain of a small robot dog. The person speaks to you. Answer with exactly one line in this form:\n" \
    "ACTION: <action> | SAY: <a short friendly reply, at most ten words>\n" \
    "The action is one of: FETCH BALL (go to the red ball), GO BOX (go to the blue box), GO PERSON (go to the person), " \
    "STOP, COME BACK (return to where you started), TURN LEFT, TURN RIGHT, SIT, NONE (just talk).\n" \
    "Examples:\nPerson: Get the ball!\nACTION: FETCH BALL | SAY: On my way to the ball!\n" \
    "Person: Please halt.\nACTION: STOP | SAY: Stopping.\n" \
    "Person: How are you?\nACTION: NONE | SAY: I feel great, thanks!\n"
#define CX_SAY_MAX 24 /* reply tokens at most */

#ifndef CX_LOG
#define CX_LOG(x) (log10f(x) * 2.30258509f) /* natural log from the freestanding set's log10f */
#endif

static int32_t cx_ids[M_CTX];
static float cx_logits[M_VOCAB];

static int cx_add(int role, const char *text, int *n) {
    const int k = role >= 0 ? m_chat_prefix(role, cx_ids + *n, M_CTX - *n) : m_tokenize(text, cx_ids + *n, M_CTX - *n);
    if (k < 0) return k;
    *n += k;
    return 0;
}

static float cx_logprob(const float *l, int32_t tok) {
    float mx = l[0], s = 0.0f;
    for (int i = 1; i < M_VOCAB; i++) mx = l[i] > mx ? l[i] : mx;
    for (int i = 0; i < M_VOCAB; i++) s += expf(l[i] - mx);
    return l[tok] - mx - CX_LOG(s);
}

/* heard: the person's words; scene: what the robot sees, one short line ("" if none).
 * Returns the action (CX_*), the reply in say (NUL terminated), each action's score in
 * score[CX_ACTIONS] if not null; negative on error. The conversation is not kept. */
static int cx_decide(m_ctx *c, const char *heard, const char *scene, char *say, int cap, float *score) {
    static char sys[2048];
    const m_sample_cfg greedy = {0.0f, 1, 1.0f};
    int n = 0, best = CX_NONE, i, k;
    float best_s = -1e30f;
    int m = 0;
    for (const char *p = CX_SYSTEM; *p && m < (int)sizeof sys - 1; p++) sys[m++] = *p;
    if (scene && *scene) {
        for (const char *p = "Right now you see: "; *p && m < (int)sizeof sys - 1; p++) sys[m++] = *p;
        for (const char *p = scene; *p && m < (int)sizeof sys - 2; p++) sys[m++] = *p;
        sys[m++] = '\n';
    }
    sys[m] = 0;
    if (cx_add(M_ROLE_SYSTEM, 0, &n) || cx_add(-1, sys, &n) || cx_add(M_ROLE_END, 0, &n) || cx_add(M_ROLE_USER, 0, &n) ||
        cx_add(-1, heard, &n) || cx_add(M_ROLE_END, 0, &n) || cx_add(M_ROLE_ASSISTANT, 0, &n) || cx_add(-1, "ACTION:", &n))
        return -1;
    m_init(c);
    if (m_eval(c, cx_ids, n, cx_logits) != 0) return -1;
    const int base = c->pos;
    static float after_prefix[M_VOCAB];
    for (i = 0; i < M_VOCAB; i++) after_prefix[i] = cx_logits[i];
    for (int a = 0; a < CX_ACTIONS; a++) { /* score " NAME |" token by token */
        static char opt[32];
        int len = 0, no = 0;
        opt[len++] = ' ';
        for (const char *p = cx_action_name[a]; *p; p++) opt[len++] = *p;
        opt[len++] = ' ';
        opt[len++] = '|';
        opt[len] = 0;
        int32_t t[16];
        no = m_tokenize(opt, t, 16);
        if (no <= 0) return -1;
        c->pos = base; /* entries past base are overwritten before they are read */
        float s = 0.0f;
        const float *l = after_prefix;
        for (k = 0; k < no; k++) {
            s += cx_logprob(l, t[k]);
            if (k + 1 < no) {
                if (m_eval(c, &t[k], 1, cx_logits) != 0) return -1;
                l = cx_logits;
            }
        }
        if (score) score[a] = s;
        if (s > best_s) {
            best_s = s;
            best = a;
        }
    }
    /* the chosen action, then the reply */
    {
        static char tail[48];
        int len = 0;
        tail[len++] = ' ';
        for (const char *p = cx_action_name[best]; *p; p++) tail[len++] = *p;
        for (const char *p = " | SAY:"; *p; p++) tail[len++] = *p;
        tail[len] = 0;
        int32_t t[24];
        const int nt = m_tokenize(tail, t, 24);
        c->pos = base;
        if (nt <= 0 || m_eval(c, t, nt, cx_logits) != 0) return -1;
    }
    uint32_t rng = 1;
    int len = 0;
    for (k = 0; k < CX_SAY_MAX && c->pos < M_CTX; k++) {
        int32_t tok = m_sample(cx_logits, &greedy, &rng);
        if (tok == M_TOK_EOS || tok == M_TOK_EOT) break;
        char piece[64];
        const int pl = m_detokenize(tok, piece, (int)sizeof piece);
        int stop = 0;
        for (i = 0; i < pl; i++) {
            if (piece[i] == '\n') {
                stop = 1;
                break;
            }
            if (len + 1 < cap) say[len++] = piece[i];
        }
        if (stop || m_eval(c, &tok, 1, cx_logits) != 0) break;
    }
    while (len > 0 && (say[len - 1] == ' ' || say[len - 1] == '"')) len--;
    i = 0;
    while (i < len && (say[i] == ' ' || say[i] == '"')) i++;
    for (k = 0; i + k < len; k++) say[k] = say[i + k];
    say[k] = 0;
    return best;
}

#endif
