"""Bind explicit questions to unique indexed fields before using a model plan."""
import re


def words(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("&", " and "))


def phrase(s):
    return " ".join(words(s))


def contains(q, value):
    return bool(value) and f" {value} " in f" {q} "


def field(s):
    # Expand common abbreviations only in labels, not in prose such as "no records".
    return re.sub(r"\bno$", "number", phrase(s))


def prepare(documents):
    """Reconstruct subheaders in memory, preserving the original row IDs."""
    catalog = []
    for version, doc in documents.items():
        for key, source in doc["tables"].items():
            cols, rows = source["columns"], source["rows"]
            if not rows:
                continue
            first = rows[0]["cells"]
            if (len(rows) > 1 and any(a == b and a for a,b in zip(cols, first))
                    and any(a.startswith("Column ") and b for a,b in zip(cols, first))
                    and all(not b or re.search(r"[^\W\d_]", b) for b in first)):
                cols = [b if a.startswith("Column ") and b else a for a,b in zip(cols, first)]
                rows = rows[1:]
            catalog.append(((version, key), dict(source, columns=cols, rows=rows)))
    return dict(catalog)


def evidence(state, key, rows):
    version, table_id = key
    wanted = {r["row"] for r in rows}
    return [r for r in state["documents"][version]["children"]
            if r["metadata"]["table_id"] == table_id and r["metadata"]["row"] in wanted]


_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()


def page_scope(q, pages):
    requested = {int(p) for p in re.findall(r"\bpage (\d+)\b", q)}
    for n, name in enumerate(_ORDINALS, 1):
        if re.search(rf"\b{name}(?: [a-z]+)? page\b", q):
            requested.add(n)
    if re.search(r"\b(last|final)(?: [a-z]+)? page\b", q):
        requested.add(max(pages))
    return requested


def series(q, table, j):
    """Operate on an unambiguous numeric field with explicit page boundaries."""
    rows, name = table["rows"], table["columns"][j]
    label = field(name)
    if not all(re.fullmatch(r"\d+", row["cells"][j]) for row in rows):
        return
    pages = {r["page"] for r in rows}
    selected = page_scope(q, pages)
    if not selected <= pages or len(selected) > 1:
        return
    rows = [r for r in rows if not selected or r["page"] in selected]
    values = [int(r["cells"][j]) for r in rows]
    anchor = re.search(rf"\b{re.escape(label)} (\d+)\b", q)
    if anchor and re.search(r"\b(which|what) page\b", q):
        found = [r for r,v in zip(rows, values) if v == int(anchor[1])]
        if found:
            return ", ".join(f"Page {p}" for p in sorted({r["page"] for r in found})), found
    if anchor or re.search(r"\b(above|below|than|between|except|excluding|where|with|whose|before|after|and|even|odd)\b", q):
        return
    if re.search(rf"\b(?:count(?: of)?|how many|number of) (?:total )?{re.escape(label)} (entries|rows|records)\b", q):
        return f"{len(rows)} entries ({name} range {min(values)} to {max(values)}).", rows
    if contains(q, label + " range"):
        return f"{name} range {min(values)} to {max(values)}.", rows
    position = re.search(rf"\b(first|last|highest|lowest|maximum|minimum) {re.escape(label)}\b", q)
    if position:
        op = position[1]
        i = (0 if op == "first" else -1 if op == "last" else
             values.index(max(values) if op in ("highest","maximum") else min(values)))
        return f"{name}: {rows[i]['cells'][j]}", [rows[i]]


def _row_match(q, value):
    # An optional annotation may qualify a row label. Prefer the full label.
    label = phrase(value)
    if contains(q, label):
        return len(label.split()) + 1
    plain = phrase(re.sub(r"\s*\([^()]*\)\s*[*†]?$", "", value))
    if contains(q, plain):
        return len(plain.split())
    if len(plain.split()) >= 2 and contains(q, plain+"s"):
        return len(plain.split())
    if "," in value and any(contains(q, phrase(v)) and len(phrase(v)) > 2 for v in value.split(",")):
        return 1
    return 0


def lookup(q, table, j):
    rows, cols = table["rows"], table["columns"]
    by_column = {}
    for i in range(len(cols)):
        if i == j:
            continue
        hits = []
        for r in rows:
            raw = r["cells"][i]
            if not raw or not re.search(r"[^\W\d_]", raw) or phrase(raw) in ("in","the","of","a","and","to","no","yes"):
                continue
            weight = _row_match(q, raw)
            if weight:
                hits.append((weight,r))
        if hits:
            by_column[i] = hits
    if not by_column:
        return
    i = max(by_column, key=lambda k: max(w for w,_ in by_column[k]))
    hits = by_column[i]
    if len(hits)>1 and not re.search(r"\b(and|both|or)\b", q):
        hits = [(w,r) for w,r in hits if w == max(x for x,_ in hits)]
        if len(hits) != 1:
            return
    if len(hits)>8 or len({phrase(r["cells"][i]) for _,r in hits}) != len(hits):
        return
    result, used = [], []
    for _,r in hits:
        key, value = r["cells"][i],r["cells"][j]
        if not value:
            return
        if len(key)>70 or "," in key:
            key = next((s.strip() for s in key.split(",") if contains(q, phrase(s))), cols[i])
        # Move a shared measurement unit after the category for readable quantities.
        amount = re.fullmatch(r"(\d+(?:\.\d+)?)\s+([^\W\d_]+)", value)
        if amount and "/" in cols[j] and contains(phrase(cols[j]), phrase(amount[2])):
            category = re.sub(r"\s*\([^()]*\)\s*[*†]?$", "", key)
            result.append(f"{amount[1]} {category.lower()} {amount[2].lower()} per {cols[j].rsplit('/',1)[1].strip().lower()}")
        else:
            value = re.sub(r"(?<=[a-zA-Z])\s+[–—-]\s+(?=[A-Z]\d?$)", " ", value)
            result.append(f"{key} — {cols[j]}: {value}")
        used.append(r)
    return "\n".join(result), used


def resolve(state, question):
    q = phrase(question)
    candidates = []
    for key, table in state["catalog"].items():
        heading = phrase(table["heading"])
        # Match a specific numbered section even when several tables share one schema.
        sections = re.findall(r"\b([a-z]{3,}) (\d+|[ivxlcdm]+)\b", heading)
        if any(re.search(rf"\b{word} (?:\d+|[ivxlcdm]+)\b", q)
               and not contains(q, f"{word} {num}") for word,num in sections):
            continue
        for j,col in enumerate(table["columns"]):
            label = field(col)
            if len(label)<3 or label.startswith("column "):
                continue
            exact = contains(q,label)
            shared = set(words(label)) & set(words(q)) - {"of","a","in","the","on","and","number"}
            if not exact and (len(shared)<2 or "/" not in col):
                continue
            answer = series(q, table, j) if exact else None
            numeric_operation = bool(answer)
            if not answer:
                answer = lookup(q, table, j)
            if answer:
                score = (numeric_operation, sum(contains(q,f"{w} {n}") for w,n in sections),
                         len(shared), int(exact), len(set(words(heading)) & set(words(q))))
                candidates.append((score,key,answer))
    if not candidates:
        return
    best = max(score for score,_,_ in candidates)
    winners = [(key,answer) for score,key,answer in candidates if score==best]
    if len({(key[0],text) for key,(text,_) in winners}) == 1:
        return winners[0][1][0], [r for key,(_,rows) in winners for r in evidence(state,key,rows)]
