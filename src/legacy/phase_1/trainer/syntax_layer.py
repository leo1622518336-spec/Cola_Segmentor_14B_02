"""Convert fixed Stanza PROIEL analyses into surface-aligned units and gap features."""

from collections import defaultdict
import unicodedata

from phase1_data import STANZA, surface_words


PROCESSORS = {"tokenize": "proiel", "pos": "proiel_nocharlm",
              "lemma": "proiel_nocharlm", "depparse": "proiel_nocharlm"}
SUBORDINATE = {"advcl", "ccomp", "xcomp", "acl", "csubj"}
CLAUSES = ("main_clause", "subordinate_clause", "coordinate_clause", "paratactic_clause")
UNIT_TYPES = ("coordination_group", *CLAUSES, "coordinate_phrase", "prepositional_phrase",
              "noun_phrase", "participial_predication", "apposition", "vocative", "parenthetical_reporting")
NOMINAL_MODIFIERS = {"amod", "det", "nmod", "nummod", "acl", "appos", "compound", "flat", "fixed"}
PUNCTUATION = {
    "comma": ",", "semicolon": ";", "colon": ":", "dash": "-‐‑‒–—―",
    "quotation": "'\"‘’“”‚„‹›«»", "brackets": "()[]{}<>⟨⟩〈〉", "terminal": ".!?…",
}
PUNCT_FEATURES = tuple("punct_" + name for name in (*PUNCTUATION, "other"))
NUMERIC_SYNTAX = ("opens", "closes", "crossing_dependency_arcs", "left_clause_depth", "right_clause_depth",
                  "left_coordination_depth", "right_coordination_depth")
SYNTAX_BINARY = ("syntax_left_missing", "syntax_right_missing", "changes_clause", "same_governor",
                 "direct_dependency", "opens_discontinuous", "closes_discontinuous", "opens_finite",
                 "closes_finite", "left_coordinator", "right_coordinator", "syntactic_edge") + tuple(
                     role + "_" + kind for role in ("opens", "closes") for kind in UNIT_TYPES)
SYNTAX_ATTRIBUTES = ("left_upos", "right_upos", "left_relation", "right_relation", "coordinator_upos")


def overlap_ids(words, start, end):
    if start is None or end is None or start == end:
        return []
    return [w["word_id"] for w in words if w["start"] < end and start < w["end"]]


def spans_from_members(members):
    intervals = []
    for member in members:
        if not intervals or member != intervals[-1][1] + 1:
            intervals.append([member, member])
        else:
            intervals[-1][1] = member
    return intervals


def punctuation(gap):
    known = set().union(*PUNCTUATION.values())
    values = {"punct_" + name: any(c in marks for c in gap) for name, marks in PUNCTUATION.items()}
    values["punct_other"] = any(unicodedata.category(c).startswith("P") and c not in known for c in gap)
    return values


def base_relation(relation):
    return relation.partition(":")[0]


def build_units(analysis, text, surface):
    nodes = {n["analysis_id"]: n for n in analysis}
    children = defaultdict(list)
    for node in analysis:
        children[node["head"]].append(node["analysis_id"])
    roots = children[0]
    if len(roots) != 1 or nodes[roots[0]]["deprel"] != "root":
        raise ValueError("Expected one dependency root")

    def relation(i):
        return base_relation(nodes[i]["deprel"])

    def morph(i, key):
        return nodes[i]["morphology"].get(key)

    def finite(i):
        forms = [i, *(c for c in children[i] if relation(c) in {"aux", "cop"})]
        return any(morph(c, "VerbForm") == "Fin" or
                   (nodes[c]["upos"] in {"VERB", "AUX"} and morph(c, "Mood") is not None)
                   for c in forms)

    def lexical_subtree(i, exclude=()):
        members = {i}
        stack = [c for c in children[i] if c not in exclude]
        while stack:
            child = stack.pop()
            if child in members:
                raise ValueError("Cyclic dependency analysis")
            members.add(child)
            stack.extend(children[child])
        return {m for m in members if nodes[m]["surface_word_ids"] and nodes[m]["upos"] != "PUNCT"}

    def is_clause(i, anchor):
        predicate = nodes[i]["upos"] in {"VERB", "AUX"} or any(relation(c) == "cop" for c in children[i])
        has_subject = any(relation(c) in {"nsubj", "csubj"} for c in children[i])
        has_objects = any(relation(c) in {"obj", "iobj", "obl"} for c in children[i])
        shared_infinitive = (morph(i, "VerbForm") == morph(anchor, "VerbForm") == "Inf" and
                             relation(anchor) in SUBORDINATE)
        return finite(i) or (predicate and (has_subject or shared_infinitive or
                                            (morph(i, "VerbForm") == "Part" and has_objects)))

    # Check that every analysis word is reachable before projecting the tree.
    known_heads = {0, *nodes}
    if any(node["head"] not in known_heads for node in analysis):
        raise ValueError("Dependency points to a missing analysis word")
    reachable = set()
    stack = list(roots)
    while stack:
        i = stack.pop()
        if i in reachable:
            raise ValueError("Cyclic dependency analysis")
        reachable.add(i)
        stack.extend(children[i])
    if len(reachable) != len(nodes):
        raise ValueError("Disconnected dependency analysis")

    units = []

    def append(kind, i, members, trigger, **attributes):
        word_ids = sorted({w for j in members for w in nodes[j]["surface_word_ids"]})
        if not word_ids:
            return None
        intervals = spans_from_members(word_ids)
        form = "finite" if finite(i) else "nonfinite" if morph(i, "VerbForm") in {
            "Inf", "Part", "Ger", "Gdv", "Sup", "Vnoun"} or any(
                relation(child) == "cop" and morph(child, "VerbForm") is not None for child in children[i]
            ) else "undetermined"
        unit = dict(unit_id=len(units) + 1, kind=kind, center_analysis_id=i,
                    center_word_ids=nodes[i]["surface_word_ids"], analysis_member_ids=sorted(members),
                    member_word_ids=word_ids, intervals=intervals, discontinuous=len(intervals) > 1,
                    parent_unit_id=None, dependency_head_id=nodes[i]["head"],
                    predicate_form=form if kind in (*CLAUSES, "participial_predication") else None,
                    trigger=trigger, **attributes)
        units.append(unit)
        return unit["unit_id"]

    for i in nodes:
        rel = relation(i)
        detached = [c for c in children[i] if relation(c) == "parataxis" or
                    (relation(c) == "conj" and is_clause(c, i))]
        if rel == "root":
            append("main_clause", i, lexical_subtree(i, detached), "root, excluding independent conjuncts and parataxis")
        elif rel in SUBORDINATE:
            append("subordinate_clause", i, lexical_subtree(i, detached), nodes[i]["deprel"])
        elif rel == "parataxis":
            append("paratactic_clause", i, lexical_subtree(i, detached), nodes[i]["deprel"])

        if nodes[i]["upos"] in {"NOUN", "PROPN", "PRON"}:
            modifiers = {j for c in children[i] if relation(c) in NOMINAL_MODIFIERS for j in lexical_subtree(c)}
            head = {i} if nodes[i]["surface_word_ids"] else set()
            case_markers = {j for c in children[i] if relation(c) == "case" for j in lexical_subtree(c)}
            if modifiers:
                append("noun_phrase", i, head | modifiers, "nominal head and nominal modifier subtrees")
            if case_markers:
                append("prepositional_phrase", i, head | modifiers | case_markers, "nominal head with case dependent")

        if rel in {"vocative", "appos"}:
            append("vocative" if rel == "vocative" else "apposition", i, lexical_subtree(i), nodes[i]["deprel"])

        # PROIEL can assign a parenthetic inquit to root or advcl. Recover its local
        # scope only when the intact source actually sets it off on both sides.
        projected = nodes[i]["surface_word_ids"]
        if len(projected) == 1 and 1 < projected[0] < len(surface) and finite(i):
            position = projected[0] - 1
            before = text[surface[position - 1]["end"]:surface[position]["start"]]
            after = text[surface[position]["end"]:surface[position + 1]["start"]]
            if surface[position]["text"].casefold() in {"inquit", "inquiunt", "ait"} and "," in before and "," in after:
                append("parenthetical_reporting", i, {i}, "finite inquit/inquiunt/ait set off by two commas")
        if morph(i, "VerbForm") == "Part" and not finite(i) and (
                rel in {"acl", "advcl", "xcomp", "ccomp", "root", "parataxis", "conj"} or
                any(relation(c) in {"nsubj", "csubj", "obj", "iobj", "obl", "advmod"} for c in children[i])):
            append("participial_predication", i, lexical_subtree(i, detached), "VerbForm=Part, dependent predicate")

        conjuncts = [j for j in children[i] if relation(j) == "conj"]
        if conjuncts:
            parataxis = [j for j in children[i] if relation(j) == "parataxis"]
            shared_head = nodes[i]["head"]
            group_id = append("coordination_group", i, lexical_subtree(i, parataxis), "anchor with conj dependents",
                              shared_dependency_head_id=shared_head,
                              contains_clause=any(is_clause(j, i) for j in conjuncts))
            for member in [i, *conjuncts]:
                separate_branches = [j for j in children[member] if relation(j) in {"conj", "parataxis"}]
                coordinators = [j for j in children[member] if relation(j) == "cc"]
                if member == i:
                    clausal = (finite(i) or (rel in (*SUBORDINATE, "root", "parataxis") and
                                            nodes[i]["upos"] in {"VERB", "AUX"}))
                else:
                    clausal = is_clause(member, i)
                append("coordinate_clause" if clausal else "coordinate_phrase", member,
                       lexical_subtree(member, separate_branches),
                       "coordination anchor" if member == i else nodes[member]["deprel"],
                       coordination_group_id=group_id, shared_dependency_head_id=shared_head,
                       coordinator_analysis_ids=coordinators)

    priority = {kind: rank for rank, kind in enumerate(UNIT_TYPES)}
    member_sets = {u["unit_id"]: set(u["analysis_member_ids"]) for u in units}
    for unit in units:
        if unit.get("coordination_group_id") is not None:
            unit["parent_unit_id"] = unit["coordination_group_id"]
            continue
        current_id = unit["unit_id"]
        current = member_sets[current_id]
        options = []
        for other in units:
            other_id = other["unit_id"]
            if other_id == current_id:
                continue
            rank = priority[other["kind"]]
            parent = member_sets[other_id]
            if current < parent or (current == parent and rank < priority[unit["kind"]]):
                options.append((len(parent), -rank, other_id))
        if options:
            unit["parent_unit_id"] = min(options)[2]
    return units


def gap_syntax(words, analysis, units):
    by_surface = defaultdict(list)
    by_id = {node["analysis_id"]: node for node in analysis}
    for node in analysis:
        if node["upos"] != "PUNCT":
            for word_id in node["surface_word_ids"]:
                by_surface[word_id].append(node)
    by_open, by_close, by_active = defaultdict(list), defaultdict(list), defaultdict(list)
    for unit in units:
        for first, last in unit["intervals"]:
            by_open[first].append(unit)
            by_close[last].append(unit)
        for member in unit["member_word_ids"]:
            by_active[member].append(unit)

    arcs = []
    for node in analysis:
        head = by_id.get(node["head"])
        if node["upos"] != "PUNCT" and head is not None and head["upos"] != "PUNCT":
            for a in node["surface_word_ids"]:
                for b in head["surface_word_ids"]:
                    if a != b:
                        arcs.append((min(a, b), max(a, b), node["analysis_id"]))

    def clause_signature(active):
        clauses = [u for u in active if u["kind"] in CLAUSES]
        # Co-extensive main and coordination-anchor analyses represent the same clause.
        return {(u["center_analysis_id"], tuple(u["member_word_ids"])) for u in clauses}

    rows = []
    for left in range(1, len(words)):
        right = left + 1
        left_nodes, right_nodes = by_surface[left], by_surface[right]
        opens, closes = by_open[right], by_close[left]
        left_clauses, right_clauses = map(clause_signature, (by_active[left], by_active[right]))
        same_governor = any(a["head"] != 0 and a["head"] == b["head"] for a in left_nodes for b in right_nodes)
        direct = any(a["head"] == b["analysis_id"] or b["head"] == a["analysis_id"]
                     for a in left_nodes for b in right_nodes)
        cc_left = [a["upos"] for a in left_nodes if base_relation(a["deprel"]) == "cc"]
        cc_right = [b["upos"] for b in right_nodes if base_relation(b["deprel"]) == "cc"]
        row = dict(syntax_left_missing=not bool(left_nodes), syntax_right_missing=not bool(right_nodes),
                   changes_clause=bool(left_nodes and right_nodes and left_clauses != right_clauses),
                   same_governor=same_governor, direct_dependency=direct,
                   opens_discontinuous=any(u["discontinuous"] for u in opens),
                   closes_discontinuous=any(u["discontinuous"] for u in closes),
                   opens_finite=any(u["predicate_form"] == "finite" for u in opens),
                   closes_finite=any(u["predicate_form"] == "finite" for u in closes),
                   left_coordinator=bool(cc_left), right_coordinator=bool(cc_right),
                   syntactic_edge=bool(opens or closes), opens=len(opens), closes=len(closes),
                   crossing_dependency_arcs=len({arc_id for start, end, arc_id in arcs if start <= left < end}),
                   left_clause_depth=len(left_clauses), right_clause_depth=len(right_clauses),
                   left_coordination_depth=sum(u["kind"] == "coordination_group" for u in by_active[left]),
                   right_coordination_depth=sum(u["kind"] == "coordination_group" for u in by_active[right]),
                   left_upos=sorted({a["upos"] for a in left_nodes}), right_upos=sorted({a["upos"] for a in right_nodes}),
                   left_relation=sorted({a["deprel"] for a in left_nodes}),
                   right_relation=sorted({a["deprel"] for a in right_nodes}),
                   coordinator_upos=sorted(set(cc_left + cc_right)),
                   opens_unit_ids=[u["unit_id"] for u in opens], closes_unit_ids=[u["unit_id"] for u in closes])
        for role, boundary in (("opens", opens), ("closes", closes)):
            kinds = {u["kind"] for u in boundary}
            row.update({role + "_" + kind: kind in kinds for kind in UNIT_TYPES})
        rows.append(row)
    return rows


class StanzaLayer:
    def __init__(self):
        import stanza

        self.pipeline = stanza.Pipeline("la", dir=str(STANZA), package=None, processors=PROCESSORS,
                                        download_method=None, tokenize_no_ssplit=True, use_gpu=False, verbose=False)

    def analyze(self, text, words=None):
        if words is None:
            words = surface_words(text)
        try:
            return self._analyze(text, words)
        except (RuntimeError, ValueError, IndexError) as error:
            # The caller still obtains every surface word gap and the model's syntax-missing bits.
            return dict(text=text, words=words, analysis=[], units=[],
                        gaps=gap_syntax(words, [], []), conllu="",
                        warning=f"{type(error).__name__}: {error}")

    def _analyze(self, text, words):
        doc = self.pipeline(text)
        if len(doc.sentences) != 1:
            raise ValueError(f"Expected one Stanza sentence, got {len(doc.sentences)}")
        analysis = []
        for token in doc.sentences[0].tokens:
            for word in token.words:
                own_offsets = word.start_char is not None and word.end_char is not None
                start = word.start_char if own_offsets else token.start_char
                end = word.end_char if own_offsets else token.end_char
                morphology = dict(item.split("=", 1) for item in word.feats.split("|") if "=" in item) if word.feats else {}
                analysis.append(dict(analysis_id=word.id, token_id=list(token.id), text=word.text,
                                     lemma=word.lemma, upos=word.upos or "X", xpos=word.xpos, morphology=morphology,
                                     head=word.head, deprel=word.deprel or "dep", start=start, end=end,
                                     offset_source="analysis_word" if own_offsets else "stanza_token",
                                     surface_word_ids=overlap_ids(words, start, end)))
        units = build_units(analysis, text, words)
        warning = None
        if any(n["upos"] != "PUNCT" and n["start"] is None for n in analysis):
            warning = "A lexical analysis word has no Stanza character offset"
        return dict(text=text, words=words, analysis=analysis, units=units,
                    gaps=gap_syntax(words, analysis, units), conllu=format(doc, "c"), warning=warning)
