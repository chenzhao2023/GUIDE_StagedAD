"""Make a highlighted copy of the journal draft: text that is new or changed
relative to an older version is wrapped in soul's \\hl (yellow).

Word-level diff (difflib). Deleted text is not shown. A word is highlighted
only where wrapping it is safe for LaTeX: outside math, comments, and
arguments of commands other than plain groups / captions / font commands.

usage: python make_highlight_diff.py OLD.tex NEW.tex OUT.tex
"""
import difflib
import re
import sys

ALLOWED_BRACE = {None, "caption", "textbf", "textit", "emph", "footnote"}
ALLOWED_BRACE_ARG2 = {"captionof"}          # only from the 2nd argument on
ALLOWED_ENV = {"document", "abstract", "center", "minipage", "figure",
               "figure*", "table", "table*", "tabular", "tabularx",
               "itemize", "enumerate", "description", "keywords",
               "highlights", "appendices"}
WORD_CMDS_OK = {"textbf", "textit", "emph"}
TABLE_ENV = {"tabular", "tabularx"}

PREAMBLE_ADD = ("\\usepackage{xcolor}\n\\usepackage{soul}\n"
                "\\sethlcolor{yellow}\n"
                "\\newcommand{\\hlbox}[1]{{\\setlength{\\fboxsep}{0.8pt}\\colorbox{yellow}{#1}}}\n"
                "% highlighted copy: yellow = new or changed vs the previous version\n")


def scan_states(text):
    """Per character: (ok_context, in_comment). ok_context means a word that
    starts here may be wrapped (allowed env, allowed brace stack, not math)."""
    n = len(text)
    ok = [False] * n
    comment = [False] * n
    intab = [False] * n
    env = []
    braces = []          # (name, argidx)
    math = False
    i = 0
    last_closed = None   # (name, argidx) of the group closed just before
    while i < n:
        c = text[i]
        ctx_ok = (not math
                  and all(e in ALLOWED_ENV for e in env)
                  and all(b[0] in ALLOWED_BRACE or
                          (b[0] in ALLOWED_BRACE_ARG2 and b[1] >= 2)
                          for b in braces))
        ok[i] = ctx_ok
        intab[i] = any(e in TABLE_ENV for e in env)
        if c == "%" and (i == 0 or text[i - 1] != "\\"):
            j = text.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                comment[k] = True
            i = j
            continue
        if c == "\\":
            m = re.match(r"\\(begin|end)\{([^}]*)\}", text[i:])
            if m:
                if m.group(1) == "begin":
                    env.append(m.group(2))
                    last_closed = ("begin", 1)
                else:
                    if env:
                        env.pop()
                    last_closed = None
                for k in range(i, i + m.end()):
                    ok[k] = False
                i += m.end()
                continue
            if text[i:i + 2] in ("\\[", "\\("):
                math = True
                i += 2
                continue
            if text[i:i + 2] in ("\\]", "\\)"):
                math = False
                i += 2
                continue
            m = re.match(r"\\([A-Za-z]+\*?|.)", text[i:])
            i += m.end() if m else 1
            if m and m.group(1)[0].isalpha():
                last_closed = (m.group(1), 0)
            continue
        if c == "$":
            math = not math
            i += 1
            continue
        if c == "{":
            # which command does this group belong to?
            before = text[:i].rstrip()
            name, idx = None, 1
            mm = re.search(r"\\([A-Za-z]+\*?)\s*(\[[^\]]*\])?$", before)
            if mm:
                name = mm.group(1)
            elif before.endswith("}") and last_closed is not None:
                name, idx = last_closed[0], last_closed[1] + 1
            braces.append((name, idx))
            i += 1
            continue
        if c == "}":
            last_closed = braces.pop() if braces else None
            i += 1
            continue
        if c == "[" and last_closed is not None:
            i += 1
            continue
        if not c.isspace():
            last_closed = None
        i += 1
    return ok, comment, intab


def word_safe(w):
    if re.search(r"(?<!\\)[%&]", w) or "\\\\" in w:
        return False
    depth = 0
    for ch in w:
        depth += ch == "{"
        depth -= ch == "}"
        if depth < 0:
            return False
    if depth != 0:
        return False
    if len(re.findall(r"(?<!\\)\$", w)) % 2:
        return False
    outside_math = re.sub(r"(?<!\\)\$[^$]*\$", "", w)
    for cmd in re.findall(r"\\([A-Za-z]+)", outside_math):
        if cmd not in WORD_CMDS_OK:
            return False
    if re.search(r"\\[^A-Za-z%&_#$ ]", outside_math):
        return False
    return True


def box_safe(w):
    if re.search(r"(?<!\\)[%&]", w) or "\\\\" in w:
        return False
    depth = 0
    for ch in w:
        depth += ch == "{"
        depth -= ch == "}"
        if depth < 0:
            return False
    if re.search(r"\\(multicolumn|multirow|[a-z]*rule|hline|cline|rowcolor|label|caption)", w):
        return False
    return depth == 0 and len(re.findall(r"(?<!\\)\$", w)) % 2 == 0


def main(old_path, new_path, out_path):
    old = open(old_path, encoding="utf-8").read()
    new = open(new_path, encoding="utf-8").read()
    b_old = old.index("\\begin{document}")
    b_new = new.index("\\begin{document}")
    old_words = re.findall(r"\S+", old[b_old:])
    toks = [(m.start() + b_new, m.group()) for m in re.finditer(r"\S+", new[b_new:])]
    new_words = [t[1] for t in toks]

    changed = [False] * len(toks)
    sm = difflib.SequenceMatcher(None, old_words, new_words, autojunk=False)
    for op, _, _, j1, j2 in sm.get_opcodes():
        if op in ("insert", "replace"):
            for j in range(j1, j2):
                changed[j] = True

    ok, comment, intab = scan_states(new)
    mark = []
    for j, (pos, w) in enumerate(toks):
        end = pos + len(w) - 1
        base = changed[j] and ok[pos] and not comment[pos] and ok[end]
        if base and intab[pos]:
            # table cells: one \colorbox per word, so font-size commands are fine
            mark.append("box" if box_safe(w) else False)
        else:
            mark.append("hl" if base and word_safe(w) else False)

    # group consecutive marked words; never across a blank line
    out = [new[:b_new]]
    cursor = b_new
    j = 0
    n_groups = n_words = 0
    while j < len(toks):
        if not mark[j]:
            j += 1
            continue
        if mark[j] == "box":
            s, w = toks[j]
            out.append(new[cursor:s])
            out.append("\\hlbox{" + w + "}")
            cursor = s + len(w)
            n_groups += 1
            n_words += 1
            j += 1
            continue
        k = j
        while (k + 1 < len(toks) and mark[k + 1] == "hl"
               and "\n\n" not in new[toks[k][0] + len(toks[k][1]):toks[k + 1][0]]):
            k += 1
        s = toks[j][0]
        e = toks[k][0] + len(toks[k][1])
        out.append(new[cursor:s])
        out.append("\\hl{" + new[s:e] + "}")
        cursor = e
        n_groups += 1
        n_words += k - j + 1
        j = k + 1
    out.append(new[cursor:])
    res = "".join(out)
    res = res.replace("\\begin{document}", PREAMBLE_ADD + "\\begin{document}", 1)
    open(out_path, "w", encoding="utf-8").write(res)
    print(f"changed words {sum(changed)}, highlighted {n_words} in {n_groups} groups")


if __name__ == "__main__":
    main(*sys.argv[1:4])
