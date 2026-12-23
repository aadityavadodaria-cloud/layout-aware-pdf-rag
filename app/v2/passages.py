"""Assemble local spans and related table fields from retrieved record IDs."""
import re
from .structured import words, evidence


def keywords(value):
    skip = set("what which when where whose have with from within does about should how why the and for are can these those this that many each their them into than listed name give".split())
    return {w.removesuffix("s") for w in words(value) if len(w)>2 and w not in skip}


def paragraph(records, pos):
    """Repair visual line breaks, including a line incorrectly tagged as a title."""
    def connected(i):
        a,b = records[i:i+2]
        m,n = a["metadata"],b["metadata"]
        return (m["page"] == n["page"] and not m["table_id"] and not n["table_id"]
                and not a["document"].endswith((".","?","!")) and b["document"][:1].islower())
    lo = hi = pos
    while lo>0 and pos-lo<3 and connected(lo-1):
        lo -= 1
    while hi+1<len(records) and hi-pos<3 and connected(hi):
        hi += 1
    return lo,hi


def focused_text(state, ranked, question):
    """Return a short, strongly supported passage or defer to synthesis."""
    if not ranked or ranked[0]["reranker_score"] < .75:
        return
    wanted = keywords(question)
    first = ranked[0]["metadata"]
    records = state["documents"][first["version"]]["children"]
    if first["table_id"]:
        return
    lo,hi = paragraph(records, first["chunk"])
    def span():
        return " ".join(r["document"] for r in records[lo:hi+1])
    if re.search(r"\b(how many|how much|maximum|minimum|limit)\b",question,re.I):
        # Preserve the original unit and qualifiers, e.g. per person or per period.
        for r in ranked[:4]:
            m = r["metadata"]
            if (m["version"],m["page"]) != (first["version"],first["page"]) or m["table_id"]:
                continue
            cleaned = re.sub(r"(?<=[.!?])\s+\d+\.\s+", "\n", r["document"])
            for sentence in re.split(r"(?<=[.!?])\s+|\s+[•▪]\s+|\s+o\s+(?=[A-Z])",cleaned):
                if (re.search(r"\b\d+(?:\.\d+)?\s+[^\W\d_]", sentence)
                        and len(wanted & keywords(sentence)) >= max(2,.6*len(wanted))
                        and len(sentence)<400 and "?" not in sentence):
                    return sentence, [r]
        return
    if not re.search(r"\b(how|why|explain|describe|compare|what are)\b",question,re.I):
        return
    if not wanted or len(wanted & keywords(span())) < 2:
        return
    # Include adjacent parts of a multi-concept answer if they supply missing terms.
    for i in (hi+1,lo-1):
        if len(wanted & keywords(span())) >= .7 * len(wanted):
            break
        if 0<=i<len(records):
            r = records[i]
            m = r["metadata"]
            if (m["page"]==first["page"] and m["content_type"]=="paragraph"
                    and (wanted-keywords(span())) & keywords(r["document"])):
                lo,hi = min(lo,i),max(hi,i)
    text = span()
    if (len(text)<=1000 and "?" not in text and text.endswith((".","!"))
            and len(wanted & keywords(text))>=max(2,.62*len(wanted))):
        return text,records[lo:hi+1]


def related_fields(state, ranked, question):
    """Find descriptive cells and parallel short labels in a retrieved table."""
    wanted = keywords(question)
    if not re.search(r"\b(which|list|name|what are|enumerate)\b",question,re.I):
        return
    scopes = {}
    for hit in ranked[:5]:
        m = hit["metadata"]
        version, page = m["version"], m["page"]
        if m["table_id"]:
            scopes[(version,m["table_id"]),page] = None
    # A page may be retrieved via its title, caption or body rather than a cell.
    # Consider nearby tables on those pages only after directly matched tables.
    for hit in ranked[:5]:
        m = hit["metadata"]
        for key,table in state["catalog"].items():
            if key[0] == m["version"] and any(r["page"]==m["page"] for r in table["rows"]):
                scopes[key,m["page"]] = None
    for key,page in scopes:
        table = state["catalog"][key]
        rows = [r for r in table["rows"] if r["page"]==page]
        # Reranking may surface a detailed subrow rather than its parent.
        # Search the whole retrieved table page for repeated field labels.
        for j in range(len(table["columns"])):
            def value(row):
                return row["cells"][j]
            def matches(row):
                return wanted & keywords(value(row))
            anchors = [r for r in rows if len(matches(r))>=2 and len(value(r))>15]
            for anchor in sorted(anchors,key=lambda r:-len(matches(r))):
                text = value(anchor)
                if len(text)<90:
                    suffix = words(text)[-2:]
                    if not (keywords(" ".join(suffix)) & wanted):
                        continue
                    peers = [r for r in rows if words(value(r))[-2:]==suffix and len(value(r))<90]
                    if 2<=len(peers)<=6:
                        return "\n".join(value(r) for r in peers), evidence(state,key,peers)
                if len(text)>=90 and ":" in text and "," in text:
                    if len(keywords(text.split(":")[0]) & wanted)<2:
                        continue
                    selected = [anchor]
                    for other in rows:
                        if (abs(other["row"]-anchor["row"])==1 and ":" in value(other)
                                and (keywords(value(other).split(":")[0]) & wanted) - matches(anchor)):
                            selected.append(other)
                    pieces = []
                    for row in selected:
                        # Stop at a new, unrelated topic after a complete list.
                        part = re.split(r"(?<=[a-z]{3}\.)\s+(?=[A-Z])",value(row))[0]
                        pieces.append(part)
                    return "\n".join(pieces), evidence(state,key,selected)
