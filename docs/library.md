# The generated library

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

A generated project is one model as C99: `model.h`, `model.c`, the kernels it needs, the weights, and a demo `main.c`.

## API

```c
static m_ctx ctx;                          /* every buffer of the model, sizeof = M_RAM_BYTES */
int n = 0;
n += m_chat_prefix(M_ROLE_DEFAULT_SYSTEM, ids + n, M_CTX - n);  /* template's system turn */
n += m_chat_prefix(M_ROLE_USER, ids + n, M_CTX - n);
n += m_tokenize("Why is the sky blue?", ids + n, M_CTX - n);
n += m_chat_prefix(M_ROLE_END, ids + n, M_CTX - n);
n += m_chat_prefix(M_ROLE_ASSISTANT, ids + n, M_CTX - n);
m_init(&ctx);
m_eval(&ctx, ids, n, logits);              /* prefill, then one call per decode step */
int32_t next = m_sample(logits, &cfg, &rng);
m_detokenize(next, text, sizeof text);     /* the token's bytes */
```

Every function returns a negative error code instead of a count when a buffer is too small (checks left out above). Generation stops at `M_TOK_EOS` or `M_TOK_EOT`.

`m_hidden(&ctx, h)` writes the final normalized hidden state of the last evaluated position (`M_DIM` floats, the input of the output matmul) into `h`. Speech models such as Soprano feed it to their audio decoder. `m_eval` may be called with `logits` NULL when only the hidden state is needed.

## Multicore

A multicore build (`M_CORES` > 1) needs its workers first. Run `m_worker(&ctx, i)` on a thread or CPU for each `i` from 1 to `M_CORES - 1` before calling `m_eval`. These calls never return, and the context must start zeroed (a static one does). `m_eval` runs on core 0 and shares every matmul with them. The demo `main.c` does this with pthreads.

## Rules the generated code keeps

- No `malloc`, no variable length arrays, no recursion, no file I/O outside the demo `main.c`.
- Every dimension is a compile-time constant.
- Weights are `const` and live in `.rodata`.
- The code compiles clean with `-std=c99 -Wall -Wextra -Wpedantic -Werror` on gcc and clang.
- Output is deterministic: the same GGUF, target and compiler version give byte-identical files. Constants such as the RoPE tables are computed with the compiler's own math, not the host libm.

## Chat in the terminal

Run the generated `model` with no arguments in a terminal and it opens a chat. The KV cache keeps the conversation. Answers stream as they are generated and Esc stops one. After each answer a status line gives the token count, decode speed, time to the first token and how much of the context is used. Keys: arrows to edit, Up and Down for history, Ctrl-A/E/U/W/L. Commands: `/reset`, `/stats`, `/help`, `/quit` (or Ctrl-D). It uses ANSI escapes and termios only, no library. Piped input gets the plain line mode (`model -i`).

```
qwen2.5-0.5b-instruct-q4_k_m.gguf
26.7 MB model RAM, context 1024 tokens, 1 core, greedy. /help for commands, Esc stops an answer, Ctrl-D quits.

> My name is Ada and I live in Turin.
Hello Ada! It's a pleasure to meet you. ...
47 tokens, 86.7 tok/s, first token 251 ms, context 89/1024

> What is my real name?
Your real name is Ada.
```

The kernel image gives the same chat on its serial console: the same prompt and status line, Esc to stop, and `/help`, `/stats`, `/reset`, `/off`.

## Seeing the compiler's decisions

To see every compiler decision, print the IR after any pass:

```sh
ggufc convert model.gguf --target targets/host-neon.toml --ctx 2048 --dump-ir plan_memory
```

Passes in order: `template`, `infer_shapes`, `fold_constants`, `tie_weights`, `plan_kv_cache`, `lower`, `plan_memory`, `plan_cores`, `tokenizer`, `plan_weights`.
