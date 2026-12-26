#!/usr/bin/env python3
"""Convert availability SKIP sites in tests/*.cu to limbo::test::cuda_skip().

Convert only when the reason is availability (no device / low VRAM / missing model file)
AND the statement immediately after the printf is `return 0;` or `return finish(...)`.
Applicability/routing skips and `continue`-in-loop skips are left untouched.
"""
import re, pathlib

TESTS = pathlib.Path(__file__).resolve().parent / "tests"

def c_unescape(s):
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == '\\' and i + 1 < n:
            out.append({'n':'\n','t':'\t','r':'\r','\\':'\\','"':'"',"'":"'",'0':'\0'}.get(s[i+1], s[i+1]))
            i += 2
        else:
            out.append(c); i += 1
    return "".join(out)

def classify(fmt):
    f = fmt.lower()
    # applicability / routing FIRST — never convert these
    if ("no batched pass" in f or "qwen4exp's window" in f or "is not a qwen4exp model" in f
            or "moe form" in f or "moe path" in f or "no q4e window" in f):
        return None
    if "no cuda device" in f or "no gpu" in f or "needs a cuda device" in f:
        return "no CUDA device"
    if ("gb free" in f or "mb free" in f or "vram free" in f or "under 2 gb" in f
            or "of vram free" in f or "free of" in f or "need 15.5" in f or "need 1 gb" in f
            or "need 64 mb" in f or "resident needs" in f or "free beside the desktop" in f):
        return "insufficient VRAM"
    if "limbo_test_gguf is not set" in f:
        return "LIMBO_TEST_GGUF not set"
    if "cannot open" in f:
        return "model file cannot be opened"
    if "no model at" in f:
        return "model file missing"
    return None

def suite_expr(fmt, stem):
    if re.search(r'SKIP %s:', fmt):
        return "name"
    m = re.search(r'SKIP ([A-Za-z0-9_]+):', fmt)
    if m: return '"%s"' % m.group(1)
    m = re.search(r'([A-Za-z0-9_]+): SKIP', fmt)
    if m: return '"%s"' % m.group(1)
    return '"%s"' % stem

PRINTFSKIP = re.compile(r'std::printf\(\s*("(?:[^"\\]|\\.)*")')
RETURN_RE  = re.compile(r'^\s*return (0;|limbo::test::finish)')
# single-line guard:  { std::printf("SKIP..."); return 0; }
SINGLE_RE  = re.compile(r'\{\s*std::printf\("(?:[^"\\]|\\.)*"(?:\s*,[^;]*?)?\);\s*return 0;\s*\}')

def printf_close_line(lines, start_idx, char_pos):
    """Return the line index on which the std::printf statement (starting at char_pos on
    line start_idx) closes its parentheses. Paren- and string/comment-aware."""
    depth = 0
    seen_open = False
    in_str = False
    in_chr = False
    in_blk = False
    for idx in range(start_idx, len(lines)):
        s = char_pos if idx == start_idx else 0
        line = lines[idx]
        ci = s
        while ci < len(line):
            ch = line[ci]
            nxt = line[ci + 1] if ci + 1 < len(line) else ''
            if in_blk:
                if ch == '*' and nxt == '/':
                    in_blk = False; ci += 2; continue
                ci += 1; continue
            if in_str:
                if ch == '\\':
                    ci += 2; continue
                if ch == '"':
                    in_str = False
                ci += 1; continue
            if in_chr:
                if ch == '\\':
                    ci += 2; continue
                if ch == "'":
                    in_chr = False
                ci += 1; continue
            if ch == '/' and nxt == '/':
                break
            if ch == '/' and nxt == '*':
                in_blk = True; ci += 2; continue
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == '(':
                depth += 1; seen_open = True
            elif ch == ')':
                depth -= 1
                if seen_open and depth == 0:
                    return idx
            ci += 1
    return start_idx

def process(path: pathlib.Path):
    stem = path.stem
    lines = path.read_text().splitlines(keepends=True)
    out, i, changed = [], 0, 0
    while i < len(lines):
        line = lines[i]
        m = PRINTFSKIP.search(line)
        if not m:
            out.append(line); i += 1; continue
        try:
            fmt = c_unescape(m.group(1)[1:-1])
        except Exception:
            out.append(line); i += 1; continue
        reason = classify(fmt)
        if reason is None:
            out.append(line); i += 1; continue
        se = suite_expr(fmt, stem)

        # Case 1: single-line guard  { std::printf(...); return 0; }
        sm = SINGLE_RE.search(line)
        if sm and 'return 0;' in sm.group(0):
            new = line[:sm.start()] + 'return limbo::test::cuda_skip(%s, "%s");' % (se, reason) + line[sm.end():]
            out.append(new); i += 1; changed += 1; continue

        # Case 2: multi-line. Find where the printf statement closes, then require the
        # very next line to be the return.
        close_idx = printf_close_line(lines, i, m.start())
        nxt = close_idx + 1
        if nxt < len(lines) and RETURN_RE.match(lines[nxt]):
            ret_indent = lines[nxt][:len(lines[nxt]) - len(lines[nxt].lstrip())]
            out.append('%sreturn limbo::test::cuda_skip(%s, "%s");\n' % (ret_indent, se, reason))
            i = nxt + 1
            changed += 1
            continue
        # not a guard return — leave the printf line (and everything) alone
        out.append(line); i += 1; continue
    if changed:
        text = "".join(out)
        if 'limbo/check.hpp' not in text:
            text = '#include "limbo/check.hpp"\n' + text
        path.write_text(text)
    return changed

total = 0
for p in sorted(TESTS.glob("cuda_*_test.cu")):
    c = process(p)
    if c:
        print(f"{p.name}: {c} site(s)")
        total += c
print(f"TOTAL converted: {total}")