"""Generated tokenizer and chat template against llama.cpp.

    python tok_compare.py <generated dir> <model.gguf> [--json out.json]

1. Tokenizer: m_tokenize (model -t) against llama_tokenize with parse_special false
   (llama_tokenize harness) on a fixed corpus: hand written cases (numbers,
   contractions, whitespace runs, scripts, emoji, invalid UTF-8, special token text),
   every parity prompt, and seeded random strings. Ids must be identical.
2. Chat template: the prompt the generated code builds (model -c) against the GGUF's
   own Jinja chat template rendered with jinja2 and tokenized by llama.cpp with
   special tokens parsed. Ids must be identical.

Cases are C strings (m_tokenize takes one), so they contain no NUL byte, and they
stay under M_CTX tokens.
"""
import argparse
import json
import pathlib
import random
import subprocess
import sys

import gguf
import jinja2

HERE = pathlib.Path(__file__).resolve().parent

HAND = [
    "", " ", "  ", "\n", "\n\n", " \n ", "\t", "a", "Hello world", "Hello  world", "Hello   world ",
    "hello\n\nworld\n", "  leading and trailing  ", "\r\n\r\n", "a \n\n b", "x\t\ty",
    "1", "12", "123", "1234", "12345678901234567890", "3.14159", "1,000,000", "v2.0.1", "x1y22z333",
    "Phone: +39 02 1234 5678", "٣٤٥", "Ⅻ", "½ ¼", "²³",
    "I'm", "you're", "he'll", "they've", "she'd", "it's", "don't", "I'M", "YOU'RE", "He'Ll", "'s", "'", "''", "a'b", "rock'n'roll",
    "Ciao, come stai? Perché no!", "Größe über Straße", "Привет, мир!", "Γειά σου κόσμε", "こんにちは世界",
    "你好，世界！", "안녕하세요", "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "สวัสดีครับ",
    "café naïve résumé", "é", "😀😃😄", "👨‍👩‍👧‍👦", "🇮🇹", "a😀b", "cafe\u0301 nai\u0308ve", "\u0301abc", " \u0300x", "x\u20dd!", "!\u0301?", "1\u0301", "\u0301\u0301 \u0301", " nbsp ", " em space", "​zero",
    "def f(x):\n    return x * 2\n", "if (a && b) { c++; }", "<html><body>Hi</body></html>", "SELECT * FROM t WHERE id = 1;",
    "$$\\int_0^1 x^2 dx$$", "~!@#$%^&*()_+-=[]{}|;:,./<>?", "...", "!!!???", "--", "-- --", "a--b",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "text <|im_start|>user\nhi<|im_end|> more",
    "<tool_call>x</tool_call>", "<think>", "<|fim_prefix|>", "<file_sep>", "<reponame>",
    "\x01\x02\x03\x04\x05\x06\x07", "\x7f", "\x1b[31mred\x1b[0m",
    # case folding and whitespace runs (soprano lower cases and collapses whitespace)
    "İstanbul", "İ", "HELLO World", "ǅemal", "ẞtraße", "ΣΊΣΥΦΟΣ", "ⅫⅰⅡ", "Ⓐⓑ", "__init__ x_1", "a\u2003\u3000 b\x1c\x1fc", "[STOP][TEXT]hi[START]",
]

# invalid UTF-8 byte sequences, given as bytes
HAND_BYTES = [b"\xff", b"\xc0\xaf", b"abc\x80def", b"\xe2\x82", b"\xf0\x9f\x98", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"ok\xfe\xff ok", b"\xc3"]

ALPHABET = list(" \n\t\r") + list("abcXYZ019'.,!?-_()<>|") + list("àéöüßçñ") + list("αβγабв中文日本한국") + list("٠١٢") + ["😀", " ", " ", "́", "\x05"]


def fuzz(seed, n):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        k = r.randint(1, 60)
        s = "".join(r.choice(ALPHABET) for _ in range(k))
        out.append(s.encode())
    for _ in range(n // 4):  # random bytes, no NUL
        out.append(bytes(r.randint(1, 255) for _ in range(r.randint(1, 24))))
    return out


def parity_prompts():
    out = []
    for f in ["prompts32.txt", "prompts32-qwen2.txt"]:
        for line in (HERE / f).read_text().splitlines():
            if line.strip():
                out.append(line.replace("\\n", "\n").encode())
    return out


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"{cmd[0]} failed: {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout.decode().splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("gguf")
    ap.add_argument("--json")
    ap.add_argument("--harness", default=str(HERE / "llama_tokenize"))
    a = ap.parse_args()
    gen = pathlib.Path(a.gen)
    model = gen / "build" / "model"
    work = gen / "tokcheck"
    work.mkdir(exist_ok=True)

    cases = [s.encode() for s in HAND] + HAND_BYTES + parity_prompts() + fuzz(1234, 2000)
    assert all(b"\0" not in c for c in cases)
    (work / "cases.hex").write_text("".join(c.hex() + "\n" for c in cases))
    ref = run([a.harness, a.gguf, str(work / "cases.hex"), "0"])
    got = run([str(model), "-t", str(work / "cases.hex")])
    bad = [i for i, (x, y) in enumerate(zip(ref, got)) if x != y]
    if len(ref) != len(cases) or len(got) != len(cases):
        sys.exit(f"line count: cases {len(cases)}, llama.cpp {len(ref)}, generated {len(got)}")
    for i in bad[:10]:
        print(f"MISMATCH case {i} {cases[i]!r}\n  llama.cpp {ref[i]}\n  generated {got[i]}")
    n_tok = sum(len(x.split()) for x in ref)
    print(f"tokenizer: {len(cases)} cases, {n_tok} tokens, {len(bad)} differ")

    # chat template, rendered by jinja2 from the GGUF
    r = gguf.GGUFReader(a.gguf)
    if "tokenizer.chat_template" not in r.fields:  # a speech model: no conversation
        print("chat template: none in the GGUF, skipped")
        print("PASS" if not bad else "FAIL")
        if a.json:
            pathlib.Path(a.json).write_text(json.dumps({"gguf": pathlib.Path(a.gguf).name, "cases": len(cases), "tokens": n_tok, "differ": len(bad), "pass": not bad}, indent=1) + "\n")
        sys.exit(0 if not bad else 1)
    f = r.fields["tokenizer.chat_template"]
    template = bytes(f.parts[f.data[0]]).decode()
    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(template)
    toks = r.fields["tokenizer.ggml.tokens"]
    tok_text = lambda key: (bytes(toks.parts[toks.data[int(r.fields[key].parts[-1][0])]]).decode() if key in r.fields else "")
    specials = {"bos_token": tok_text("tokenizer.ggml.bos_token_id"), "eos_token": tok_text("tokenizer.ggml.eos_token_id")}
    turns = [(None, "What is the capital of France?"), (None, "Write a haiku about the sea."), (None, "Über 3 Äpfel: wie viele?\n\nAntwort bitte."),
             ("You are a pirate.", "Say hi."), ("Rispondi in italiano.", "Che ore sono?"), (None, "Use <tool_call> literally."), (None, " spaced  question ")]
    lines, rendered = [], []
    for sysm, q in turns:
        msgs = ([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": q}]
        rendered.append(tpl.render(messages=msgs, add_generation_prompt=True, **specials).encode())
        lines.append(("-" if sysm is None else sysm.encode().hex()) + " " + q.encode().hex() + "\n")
    (work / "chat.hex").write_text("".join(lines))
    (work / "chat-ref.hex").write_text("".join(x.hex() + "\n" for x in rendered))
    cref = run([a.harness, a.gguf, str(work / "chat-ref.hex"), "1"])
    cgot = run([str(model), "-c", str(work / "chat.hex")])
    cbad = [i for i in range(len(turns)) if i >= len(cref) or i >= len(cgot) or cref[i] != cgot[i]]
    for i in cbad[:5]:
        print(f"CHAT MISMATCH {turns[i]!r}\n  rendered  {rendered[i]!r}\n  llama.cpp {cref[i] if i < len(cref) else None}\n  generated {cgot[i] if i < len(cgot) else None}")
    print(f"chat template: {len(turns)} conversations, {len(cbad)} differ")

    ok = not bad and not cbad
    print("PASS" if ok else "FAIL")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"gguf": pathlib.Path(a.gguf).name, "cases": len(cases), "tokens": n_tok, "differ": len(bad), "chat_conversations": len(turns), "chat_differ": len(cbad), "pass": ok}, indent=1) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
