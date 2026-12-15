r"""Write the export's tokenizer and check it against the checkpoint's tiktoken tokenizer.

    python -m engines.qwen4_35b_a3b.tokenizer_check <model_dir> <export_dir> [--copy tokenizer-compat/tokenizer.json]

``--copy``: copy that checkpoint tokenizer.json instead (``save_pretrained`` writes a split regex without
``\p{M}``, so Hindi and Thai text tokenizes differently from tiktoken).

The checkpoint ships ``tiktoken.model`` (no ``tokenizer.json``). ``AutoTokenizer.from_pretrained(model_dir)``
then ``save_pretrained(<export>/tokenizer)`` writes the export's copy; the reference is ``tiktoken`` on the
checkpoint's ``tiktoken.model`` with ``Qwen4Tokenizer``'s split pattern (``tokenization_qwen4.py``). The
checkpoint dir is only read. For each of 50 varied strings, the saved tokenizer's ids must equal the
reference's, and decoding must give the string back. When the saved copy has a ``tokenizer.json`` (what the
Rust server loads), the ``tokenizers`` library is checked the same way. On success the manifest's
``"tokenizer"`` is set to the saved ``tokenizer.json`` (absolute path; the server uses it as given).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

STRINGS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "def f(x):\n    return x * 2\n",
    "for (int i = 0; i < n; ++i) { sum += a[i]; }",
    "import numpy as np\nnp.zeros((3, 4), dtype=np.float32)",
    "SELECT name, COUNT(*) FROM users WHERE age > 30 GROUP BY name;",
    '{"key": [1, 2, 3], "nested": {"a": null, "b": true}}',
    "<div class=\"x\">&amp; &lt;tag&gt;</div>",
    "fn main() { println!(\"{}\", 1 + 2); }",
    "#include <stdio.h>\nint main(void) { return 0; }",
    "\tTabbed\tline\twith\ttabs",
    "    four leading spaces",
    "trailing spaces    ",
    "a" + " " * 40 + "b",
    "\n\n\n\nmany newlines\n\n\n",
    " \t \n \r\n mixed whitespace 　 ideographic space",
    "你好，世界！今天天气很好。",
    "日本語のテキストとカタカナ、ひらがな。",
    "한국어 문장입니다. 감사합니다!",
    "繁體中文與简体中文混合 text 和 English",
    "Emoji: 😀😃😄 👍🏽 🇯🇵 👨‍👩‍👧‍👦",
    "🔥🔥🔥 fire and 🚀 rockets",
    "Math: ∑_{i=1}^{n} i² = n(n+1)/2, ∫ e^x dx, ≤ ≥ ≠ ∞",
    "Accents: café, naïve, résumé, Ångström, façade",
    "Combining: é ä ñ",
    "Русский текст: Привет, как дела?",
    "Ελληνικά: Καλημέρα κόσμε",
    "العربية: مرحبا بالعالم",
    "עברית: שלום עולם",
    "हिन्दी: नमस्ते दुनिया",
    "ไทย: สวัสดีชาวโลก",
    "Tiếng Việt: Xin chào thế giới",
    "Numbers: 0 1 12 123 1234 12345 3.14159 -42 1e-10 0xFF",
    "Phone +1 (555) 123-4567, date 2026-12-15T10:30:00Z",
    "URL: https://example.com/path?query=1&b=two#frag",
    "email-like: someone at example dot org",
    "Punctuation!!! ??? ... --- ;;; ::: ''' \"\"\"",
    "Brackets ((([[[{{{<<<>>>}}}]]])))",
    "CamelCaseIdentifier snake_case_identifier kebab-case-id",
    "ALL CAPS SENTENCE WITH SHOUTING",
    "repeated repeated repeated repeated repeated",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "Zero-width\u200bjoiner‍and﻿BOM",
    "Control-ish chars: \x07 \x1b[31mred\x1b[0m",
    "Markdown: **bold** _italic_ `code` [link](http://x.y)",
    "| col1 | col2 |\n|---|---|\n| 1 | 2 |",
    "LaTeX: \\frac{a}{b} + \\sqrt{x^2 + y^2}",
    "Mixed 中文 English 日本語 한국어 emoji 🎉 code `x=1`",
    "Line one.\r\nLine two.\rLine three.",
    "",
]


# Qwen4Tokenizer.pat_str (the checkpoint's tokenization_qwen4.py)
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")


def tiktoken_encoding(model_dir):
    """The checkpoint tokenizer's ``tiktoken.Encoding`` for plain text, built as ``Qwen4Tokenizer.__init__``
    builds it (its remote code also imports xgrammar, which the host lacks; special tokens are not needed
    for text encoded with ``disallowed_special=()``)."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    ranks = load_tiktoken_bpe(str(Path(model_dir) / "tiktoken.model"))
    return tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens={})


def check(model_dir, export_dir, copy=None):
    from transformers import AutoTokenizer
    assert len(STRINGS) == 50
    model_dir, export_dir = Path(model_dir), Path(export_dir)
    ref = tiktoken_encoding(model_dir)
    out = export_dir / "tokenizer"
    if copy:  # a tokenizer.json from the checkpoint (e.g. tokenizer-compat/), copied; the checkpoint is only read
        import shutil
        out.mkdir(parents=True, exist_ok=True)
        for f in out.iterdir():
            f.unlink()
        shutil.copyfile(model_dir / copy, out / "tokenizer.json")
        saved = None
    else:
        AutoTokenizer.from_pretrained(model_dir).save_pretrained(out)  # converted to a tokenizers backend
        saved = AutoTokenizer.from_pretrained(out)
    print("export tokenizer:", sorted(p.name for p in out.iterdir()))
    fast = None
    if (out / "tokenizer.json").exists():
        from tokenizers import Tokenizer
        fast = Tokenizer.from_file(str(out / "tokenizer.json"))
    bad = 0
    for i, s in enumerate(STRINGS):
        want = ref.encode(s, disallowed_special=())  # plain text, as Qwen4Tokenizer encodes it
        msgs = []
        if saved is not None:
            got = saved(s, add_special_tokens=False)["input_ids"]
            if got != want:
                msgs.append(f"saved ids {got[:12]} != reference {want[:12]}")
            if saved.decode(got) != s:
                msgs.append(f"decode {saved.decode(got)!r}")
        if fast is not None:
            fi = fast.encode(s, add_special_tokens=False).ids
            if fi != want:
                msgs.append(f"tokenizer.json ids {fi[:12]} != reference {want[:12]}")
            if fast.decode(fi) != s:
                msgs.append(f"tokenizer.json decode {fast.decode(fi)!r}")
        if msgs:
            bad += 1
            print(f"MISMATCH {i} {s[:40]!r}: " + "; ".join(msgs))
    print(f"tokenizer check: {50 - bad}/50 strings match (ids and round trip)"
          + ("" if fast is not None else "; no tokenizer.json written"))
    if bad == 0 and fast is not None:  # usmith-serve loads a tokenizer.json path (used as given, not manifest-relative)
        mp = export_dir / "manifest.json"
        man = json.loads(mp.read_text())
        man["tokenizer"] = str((out / "tokenizer.json").resolve())
        mp.write_text(json.dumps(man, indent=1))
        print("manifest tokenizer =", man["tokenizer"])
    return bad if fast is not None else max(bad, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("export_dir")
    ap.add_argument("--copy", help="copy this tokenizer.json (relative to model_dir) instead of save_pretrained")
    o = ap.parse_args(argv)
    raise SystemExit(1 if check(o.model_dir, o.export_dir, o.copy) else 0)


if __name__ == "__main__":
    main()
