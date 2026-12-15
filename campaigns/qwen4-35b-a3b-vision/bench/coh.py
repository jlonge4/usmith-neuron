"""Image chat coherence: 8 different 448x448 JPEGs, sequential vs 8 concurrent, greedy.

Checks: identical token ids sequential vs concurrent, exact usage (completion = max_tokens with
ignore_eos, prompt tokens equal between runs), streamed text equals non-streamed text.
"""
import base64
import io
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

port, out = int(sys.argv[1]), sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "conc"  # "seq": stream requests also one at a time
MAX = 64
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
OBJ = [("circle", (220, 30, 30)), ("square", (30, 160, 40)), ("triangle", (30, 60, 220)), ("star", (240, 200, 0)),
       ("circle", (250, 140, 0)), ("square", (130, 30, 160)), ("triangle", (0, 170, 170)), ("text", (0, 0, 0))]


def image(k):
    shape, col = OBJ[k]
    im = Image.new("RGB", (448, 448), (245, 245, 245) if k % 2 else (200, 220, 245))
    d = ImageDraw.Draw(im)
    if shape == "circle":
        d.ellipse([104, 104, 344, 344], fill=col)
    elif shape == "square":
        d.rectangle([114, 114, 334, 334], fill=col)
    elif shape == "triangle":
        d.polygon([(224, 80), (380, 360), (68, 360)], fill=col)
    elif shape == "star":
        import math
        pts = [(224 + (150 if i % 2 == 0 else 60) * math.cos(-math.pi / 2 + i * math.pi / 5),
                224 + (150 if i % 2 == 0 else 60) * math.sin(-math.pi / 2 + i * math.pi / 5)) for i in range(10)]
        d.polygon(pts, fill=col)
    else:
        d.text((224, 224), "HELLO", fill=col, font=ImageFont.load_default(size=80), anchor="mm")
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return base64.b64encode(b.getvalue()).decode()


def body(k, stream):
    return {"model": "qwen4", "max_tokens": MAX, "temperature": 0, "ignore_eos": True, "stream": stream,
            "return_token_ids": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + IMGS[k]}},
                {"type": "text", "text": "Describe this image in one sentence."}]}]}


def post(b):
    req = urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        if not b["stream"]:
            return json.loads(r.read())
        text, usage = [], None
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                if d.get("choices"):
                    dl = d["choices"][0]["delta"]
                    text.append((dl.get("reasoning_content") or "") + "\x00" + (dl.get("content") or ""))
                elif d.get("usage"):
                    usage = d["usage"]
        r_, c_ = "", ""
        for t in text:
            a, b2 = t.split("\x00")
            r_ += a
            c_ += b2
        return {"reasoning": r_, "content": c_, "usage": usage}


IMGS = [image(k) for k in range(8)]
seq = [post(body(k, False)) for k in range(8)]
with ThreadPoolExecutor(8) as ex:
    conc = list(ex.map(lambda k: post(body(k, False)), range(8)))
if mode == "seq":
    strm = [post(body(k, True)) for k in range(8)]
else:
    with ThreadPoolExecutor(8) as ex:
        strm = list(ex.map(lambda k: post(body(k, True)), range(8)))
rows, ok = [], True
for k in range(8):
    s, c, st = seq[k], conc[k], strm[k]
    ids_eq = s["choices"][0]["token_ids"] == c["choices"][0]["token_ids"]
    first_diff = next((i for i, (a, b) in enumerate(zip(s["choices"][0]["token_ids"], c["choices"][0]["token_ids"]))
                       if a != b), None)
    usage_ok = (s["usage"] == c["usage"] == st["usage"] and s["usage"]["completion_tokens"] == MAX)
    m = (s if mode == "seq" else c)["choices"][0]["message"]
    stream_eq = (st["content"] == m["content"] and st["reasoning"].strip() == (m.get("reasoning_content") or ""))
    ok &= ids_eq and usage_ok and stream_eq
    rows.append({"image": k, "object": OBJ[k][0], "ids_equal": ids_eq, "first_diff": first_diff,
                 "usage_ok": usage_ok, "usage": s["usage"], "stream_equal": stream_eq,
                 "reasoning": (s["choices"][0]["message"].get("reasoning_content") or "")[:200],
                 **({} if stream_eq else {"stream_text": [st["reasoning"], st["content"]],
                                          "ref_text": [m.get("reasoning_content"), m["content"]]})})
with open(out, "w") as f:
    json.dump({"max_tokens": MAX, "all_ok": ok, "rows": rows}, f, indent=1)
for r in rows:
    print(r["image"], r["object"], "ids", r["ids_equal"], "first_diff", r["first_diff"], "usage", r["usage_ok"],
          r["usage"]["prompt_tokens"], "stream", r["stream_equal"], "|", r["reasoning"][:90].replace("\n", " "))
print("COH", "PASS" if ok else "FAIL")
