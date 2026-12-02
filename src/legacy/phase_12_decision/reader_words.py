import re

MARK=re.compile(r"[,;:.!?]")

def words(row):
    return [row["text"][a:b] for a,b in row["words"]]

def grammar_marks(row):
    return [j for j,((_,a),(b,_)) in enumerate(zip(row["words"],row["words"][1:]),1)
            if MARK.search(row["text"][a:b])]
