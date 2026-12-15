#!/usr/bin/env python3
"""Metal form of BEAGLE's kernel signatures (make_metal_kernels.sh; PLAN-metal.md decision D3).

Reads a kernel source (.cu) on stdin and writes it to stdout with every KW_GLOBAL_KERNEL signature changed in the two
ways MSL needs and the preprocessor cannot express; everything else, function bodies included, is left to
GPUImplDefs.h's FW_METAL macros:

  - a scalar argument `T name` becomes `constant T& name_mtl [[buffer(i)]]`, and the body starts with
    `T name = name_mtl;` (MSL rejects scalars passed by value, and some kernels assign to their arguments);
  - a pointer argument gets `[[buffer(i)]]`, i being its position, which is the index GPUInterfaceMetal.mm binds;
  - the thread-position builtins that GPUImplDefs.h's KW_LOCAL_ID_0 etc. read are appended.

Edits keep line breaks, so a kernel defined inside a #define (with backslash continuations) stays one macro.
"""

import re
import sys

SCALAR_SUFFIX = "_mtl"
BUILTINS = (", uint3 _beagle_lid [[thread_position_in_threadgroup]]"
            ", uint3 _beagle_gid [[threadgroup_position_in_grid]]"
            ", uint3 _beagle_lsz [[threads_per_threadgroup]]"
            ", uint3 _beagle_ngr [[threadgroups_per_grid]]")
# Calls between KW_GLOBAL_KERNEL and the kernel's name that are attributes, skipped with their parentheses
ATTRIBUTES = re.compile(r"^(__attribute__|__launch_bounds__|MTBD_BOUNDS_\w+)$")
IDENT_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def mask_comments(text):
    """The text with comments blanked (newlines kept), so offsets are the same as in the original."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(c if c == "\n" else " " for c in text[i:j]))
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def matching_paren(text, open_at):
    depth = 0
    for j in range(open_at, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced parentheses at offset %d" % open_at)


def split_params(masked, start, end):
    """(start, end) offsets of each top-level comma-separated argument in masked[start:end]."""
    spans, depth, s = [], 0, start
    for j in range(start, end):
        c = masked[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "," and depth == 0:
            spans.append((s, j))
            s = j + 1
    spans.append((s, end))
    return spans


def core_span(masked, s, e):
    """The argument without its surrounding whitespace and backslash-newlines."""
    junk = " \t\r\n\\"
    while s < e and masked[s] in junk:
        s += 1
    while e > s and masked[e - 1] in junk:
        e -= 1
    return s, e


def rewrite(text):
    masked = mask_comments(text)
    edits = []  # (offset, length replaced, new text)
    for m in re.finditer(r"\bKW_GLOBAL_KERNEL\b", masked):
        # the kernel's name: the first call that is not an attribute
        pos = m.end()
        while True:
            call = IDENT_CALL.search(masked, pos)
            if ATTRIBUTES.match(call.group(1)):
                pos = matching_paren(masked, call.end() - 1) + 1
                continue
            break
        open_at = call.end() - 1
        close_at = matching_paren(masked, open_at)
        k = close_at + 1
        while masked[k] in " \t\r\n\\":
            k += 1
        if masked[k] != "{":  # a declaration, not a definition
            continue
        body_at = k

        locals_ = []
        index = 0
        for s, e in split_params(masked, open_at + 1, close_at):
            s, e = core_span(masked, s, e)
            if s == e or masked[s:e] == "void":
                continue
            param = " ".join(masked[s:e].replace("\\\n", " ").split())
            if "*" in param:
                edits.append((e, 0, " [[buffer(%d)]]" % index))
            else:
                words = param.split()
                name, ctype = words[-1], " ".join(words[:-1])
                base = " ".join(w for w in words[:-1] if w != "const")
                edits.append((s, e - s, "constant %s& %s%s [[buffer(%d)]]" % (base, name, SCALAR_SUFFIX, index)))
                locals_.append("%s %s = %s%s;" % (ctype, name, name, SCALAR_SUFFIX))
            index += 1
        if index > 31:
            raise ValueError("%s: %d buffer arguments, Metal binds at most 31" % (call.group(1), index))
        edits.append((close_at, 0, BUILTINS))
        if locals_:
            edits.append((body_at + 1, 0, " " + " ".join(locals_)))

    # from the end, and at one offset the later edit first, so that edits at one offset keep the order they were made in
    out = text
    for _, (offset, length, new) in sorted(enumerate(edits), key=lambda x: (x[1][0], x[0]), reverse=True):
        out = out[:offset] + new + out[offset + length:]
    return out


if __name__ == "__main__":
    sys.stdout.write(rewrite(sys.stdin.read()))
