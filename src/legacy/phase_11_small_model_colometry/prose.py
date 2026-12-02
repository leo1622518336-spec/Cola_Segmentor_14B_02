"""Sentence boundaries for Hartel plain text, including paragraph-ending punctuation fragments."""
import re
from axis import WORD, STOP

# This is the source corpus's uppercase Roman-enumeration exception. An additional
# full stop can still end a sentence, as in Quirinum "XIIII.. Numquam".
ROMAN_STOP=re.compile("".join(r"(?<!\b"+"[IVXLCDM]"*n+")" for n in range(1,9))+STOP.pattern)


def sentence_axes(text,roman_ordinals=False):
    stop=ROMAN_STOP if roman_ordinals else STOP
    out=[];previous_line_end=0;chapter_start=0
    for line in re.finditer(r"[^\r\n]+",text):
        if len(re.findall(r"\r\n|\r|\n",text[previous_line_end:line.start()]))>1:
            chapter_start=len(out)
        previous_line_end=line.end();s=line.start()
        for match in [*stop.finditer(line[0]),None]:
            e=line.start()+match.end() if match else line.end()
            a=s
            while a<e and text[a].isspace():a+=1
            words=[m.span() for m in WORD.finditer(text[a:e])]
            if words:out.append((a,e,words))
            elif text[a:e].strip() and len(out)>chapter_start:
                previous,_,axis=out[-1];out[-1]=(previous,e,axis)
            s=e
    return out

