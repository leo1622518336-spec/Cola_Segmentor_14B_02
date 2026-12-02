"""Phase-one pilot candidates, NOT a validated scansion or author classifier.

Separate source text, macron-service hypotheses, lexical syllable candidates,
boundary decisions and quotation overlap. Do not collapse unresolved alternatives
into a preferred Cyprian pattern. The production scanner is phase two.
"""
from pathlib import Path
import hashlib
import json
import re
import unicodedata

BASE = Path(__file__).resolve().parents[1] / 'data/rhythm-phase1'
VOWELS = 'aeiouyāēīōūȳăĕĭŏŭäëïöüÿ'
LONG = 'āēīōūȳ'
DIPHTHONGS = {'ae','au','oe'}
MUTES = 'bcdgpt'
WEAK = {'et','in','ad','a','ab','de','ex','e','per','pro','cum','non','est','esse','ut','nec','ne','si','sed','aut','vel','uel','at','o'}


def load(name):
    return json.loads((BASE/name).read_text(encoding='utf-8'))


def save(name, value):
    (BASE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def unmark(text):
    return ''.join(c for c in unicodedata.normalize('NFD',text.lower()) if not unicodedata.combining(c))


def consonant_units(text):
    return re.sub(r'([cpt])h',r'\1',text.replace('h','').replace('x','ks').replace('z','ds'))


def nuclei(word):
    lower = unicodedata.normalize('NFC',word.lower())
    plain = unmark(lower)
    if plain in {'cui','huic'}:
        at=plain.index('u')
        return [(at,at+2)]
    result=[]
    index=0
    while index<len(lower):
        char=lower[index]
        if char not in VOWELS:
            index+=1;continue
        if plain[index]=='u' and index and plain[index-1]=='q':
            index+=1;continue
        if plain in {'adsuevit','consueverant'} and plain[index]=='u' and index and plain[index-1]=='s':
            index+=1;continue
        # Common labiovelar ngu before a vowel; uncertain lexical cases flagged below.
        if plain[index]=='u' and index>=2 and plain[index-2:index]=='ng' and index+1<len(plain) and plain[index+1] in 'aeio':
            index+=1;continue
        end=index+1
        if plain[index:index+2] in DIPHTHONGS and index+1<len(lower) and lower[index+1] not in LONG+'äëïöüÿ':
            end+=1
        result.append((index,end))
        index=end
    return result


def analyze_word(word):
    word=unicodedata.normalize('NFC',word)
    lower=word.lower();plain=unmark(lower);ns=nuclei(word)
    flags=[]
    if not ns:flags.append('non_latin_or_unrecognized_word')
    if 'eu' in plain or plain in {'cui','huic','cuius','huius'}:
        flags.append('vowel_sequence_requires_lexical_review')
    if 'ngu' in plain or re.search(r'su[aeo]',plain):
        flags.append('consonantal_u_requires_lexical_review')
    if 'i' in plain and 'j' not in plain:
        flags.append('i_vowel_consonant_assignment_from_service_not_independently_checked')
    cuts=[0]
    quantities=[];natural=[];reasons=[]
    for index,(a,b) in enumerate(ns):
        diphthong=b-a==2
        n='long_candidate' if diphthong or any(c in LONG for c in lower[a:b]) else 'short_candidate'
        natural.append(n)
        between=plain[b:ns[index+1][0]] if index+1<len(ns) else plain[b:]
        units=consonant_units(between.replace('qu','q'))
        if n=='long_candidate':
            quantities.append(['-']);reasons.append('diphthong' if diphthong else 'macron_service_hypothesis')
        elif len(units)>=2:
            if len(units)==2 and units[0] in MUTES and units[1] in 'lr':
                quantities.append(['u','-']);reasons.append('mute_liquid_requires_profile')
            else:
                quantities.append(['-']);reasons.append('two_consonant_units_within_word')
        elif index+1<len(ns) and units=='j':
            quantities.append(['-']);reasons.append('intervocalic_consonantal_i')
        else:
            quantities.append(['u']);reasons.append('unmarked_vowel_service_hypothesis')
        if index+1<len(ns):
            # Display division only; compound boundaries not resolved by this pilot.
            next_a=ns[index+1][0]
            if not between:
                cut=b
            elif between=='x':
                cut=next_a
            elif len(between)==1 or between in {'qu','ch','ph','th'} or (len(between)==2 and between[0] in MUTES and between[1] in 'lr'):
                cut=b
            elif between.endswith(('qu','gu','su','ch','ph','th')):
                cut=next_a-2
            else:
                cut=next_a-1
            cuts.append(cut)
    cuts.append(len(word))
    syllables=[word[cuts[i]:cuts[i+1]] for i in range(len(ns))]
    if len(ns)<=2:
        stress=[0] if ns else []
    else:
        stress=[]
        if reasons[-2]=='mute_liquid_requires_profile':
            stress=[len(ns)-3]
            flags.append('prose_accent_uses_light_mute_liquid; compound_exception_requires_review')
        else:
            if '-' in quantities[-2]:stress.append(len(ns)-2)
            if 'u' in quantities[-2]:stress.append(len(ns)-3)
    if plain.endswith(('que','ve','ne')):
        flags.append('enclitic_or_lexical_ending_requires_morphology')
        # A spelling suffix is not proof of an enclitic: crimine, nomine, bene.
        # Do not invent a second accent before morphological confirmation.
    if plain in WEAK:flags.append('metrical_word_or_weak_word_requires_syntactic_review')
    if plain in {'illic','istic','adhuc','illuc','istuc'}:
        stress=[max(0,len(ns)-1)]
        flags.append('lexical_final_stress_exception')
    return {'word':word,'syllables_candidate':syllables,'nuclei':[[a,b] for a,b in ns],
            'vowel_quantity_candidate':natural,'syllable_quantity_within_word':quantities,
            'quantity_basis':reasons,'stress_syllable_indices_zero_based':stress,'flags':flags,
            'status':'automatic_candidate_not_gold'}


def terminal_window(marked):
    marked=unicodedata.normalize('NFC',marked)
    tokens=list(re.finditer(r'[^\W\d_]+',marked,re.UNICODE))[-4:]
    words=[{**analyze_word(m.group()),'marked_text_start':m.start(),'marked_text_end':m.end()} for m in tokens]
    relations=[]
    for index in range(len(words)-1):
        left=unmark(words[index]['word']);right=unmark(words[index+1]['word'])
        hiatus=bool(re.search(r'[aeiouy]m?$',left) and re.match(r'h?[aeiouy]',right))
        relations.append({'left_word':index,'right_word':index+1,
                          'vowel_contact':hiatus,
                          'alternatives':['hiatus','elision_or_prodelision_requires_profile'] if hiatus else ['no_vowel_elision_trigger'],
                          'cross_word_position':'not_collapsed_into_within_word_quantity'})
    return {'words':words,'word_boundaries':[i+1 for i in range(len(words)-1)],
            'contacts':relations,'final_syllable':'anceps_x_at_selected_endpoint',
            'joint_type':None,'joint_type_status':'deferred_until_rule_profile_and_candidate_resolution',
            'scope':'last_four_orthographic_words; within-word quantities only; not connected-prose scansion'}


def main():
    corpus={d['work_id']:d for d in [json.loads(p.read_text(encoding='utf-8')) for p in (BASE/'corpus').glob('*.json')]}
    samples=load('pilot-200.json')['samples']
    macros={r['sample_id']:r for r in load('annotation/macron-candidates.json')}
    reviewed={(r['work_id'],r['segment_id'],r['text']):r for r in load('annotation/parent-first-pass.json')}
    if (BASE/'annotation/parent-final-pass.json').exists():
        reviewed.update({(r['work_id'],r['segment_id'],r['text']):r for r in load('annotation/parent-final-pass.json')})
    quotes=[q for q in load('quotation-annotations.json')['spans']
            if q.get('kind','external_direct_quotation')=='external_direct_quotation']
    all_spans=load('quotation-annotations.json')['spans']
    text_issues=load('text-issue-spans.json')
    independent_path='reviews/pilot-review/final-boundary-function-review.json'
    if not (BASE/independent_path).exists():independent_path='reviews/pilot-review/initial-boundary-function-review.json'
    independent={(r['work_id'],r['segment_id'],r['text']):r for r in load(independent_path)}
    output=[]
    for row in samples:
        macro=macros[row['sample_id']]
        if macro['original_text']!=row['text'] or macro['source_hash']!=row['source_hash']:
            raise ValueError('Stale macron candidates: '+row['sample_id'])
        tokens=list(re.finditer(r'[^\W\d_]+',row['text'],re.UNICODE))
        tail_start=row['start']+tokens[max(0,len(tokens)-4)].start()
        overlaps=[q for q in quotes if q['work_id']==row['work_id'] and q['segment_id']==row['segment_id'] and q['start']<row['end'] and q['end']>tail_start]
        terminal_issues=[q for q in text_issues if q['work_id']==row['work_id'] and q['segment_id']==row['segment_id'] and q['start']<row['end'] and q['end']>tail_start]
        unit_issues=[q for q in text_issues if q['work_id']==row['work_id'] and q['segment_id']==row['segment_id'] and q['start']<row['end'] and q['end']>row['start']]
        review=reviewed.get((row['work_id'],row['segment_id'],row['text']))
        second=independent.get((row['work_id'],row['segment_id'],row['text']))
        function=second.get('recommended_function') if second else None
        if not function:function=review['function'] if review else 'pending'
        discourse=[q for q in all_spans if q.get('kind') not in (None,'external_direct_quotation') and q['work_id']==row['work_id'] and q['segment_id']==row['segment_id'] and q['start']<row['end'] and q['end']>row['start']]
        window=terminal_window(macro['macronized_candidate'])
        for word in window['words']:
            word['service_flags']=[f for f in macro['response_word_flags'] if f['start']<word['marked_text_end'] and f['end']>word['marked_text_start']]
            if word['service_flags']:word['flags'].append('service_lexical_uncertainty_at_this_word')
        last_punctuation=re.search(r'[.!?;:]\s*[»”\"]?\s*$',row['text'])
        strength='strong' if last_punctuation and last_punctuation.group().strip()[0] in '.!?' else 'internal_or_paragraph'
        entry={**row,'boundary_review':'assistant_edition_endpoint_review' if review else 'requires_new_text_review',
               'boundary_strength':strength,'function':function,
               'function_review':review,'quotation_overlap_at_terminal_window':overlaps,
               'independent_assistant_review':second,'discourse_or_borrowing_envelopes':discourse,
               'syntactic_endpoint_status':second['finding_type'] if second and second['finding_type'].startswith(('valid_','dependent_','speech_setup')) else 'edition_endpoint',
               'text_issues_at_terminal_window':terminal_issues,
               'text_issues_in_unit':unit_issues,
               'author_baseline_eligible':not overlaps and not terminal_issues and not any(i['kind'] in {'unresolved_punctuation_or_scan_speck','crux','lacuna'} for i in unit_issues) and review is not None and review['function']!='invalid_punctuation_fragment' and not (second and second.get('baseline_exclusion_recommended')),
               'baseline_caveat':'conservative author/narrator discourse selection; reported speech retained separately; dialogue work speaker strata retained; not accepted phonological reading',
               'phonology':window,'macron_source':macro,
               'scansion':{'status':'candidate_features_only_not_gold','quantity_and_stress':window},
               'human_phonology_review':False}
        output.append(entry)
    short=[]
    for case in load('resolved-human-decisions.json')['decisions']:
        segment=next(s for s in corpus[case['work_id']]['segments'] if s['id']==case['segment_id'])
        for member in case['members']:
            sid=f'S{len(short)+1:03}'
            assert segment['text'][member['start']:member['end']]==member['text']
            assert case['source_hash']==segment['source_hash']
            macro=macros[sid]
            assert macro['original_text']==member['text']
            short.append({**member,'sample_id':sid,'case_id':case['case_id'],'work_id':case['work_id'],
                          'segment_id':case['segment_id'],'source_hash':case['source_hash'],
                          'boundary_review':'user_confirmed','phonology':terminal_window(macro['macronized_candidate']),
                          'macron_source':macro,'human_phonology_review':False})
    result={'schema':'rhythm-phase1-annotated-pilot-v1','status':'assistant_reviewed_boundaries_and_candidate_phonology_not_human_gold',
            'rules_version':'phase1-candidate-v1','samples':output,'short_colon_supplement':short,
            'counts':{'ordinary':len(output),'short':len(short),'pending_function':sum(r['function']=='pending' for r in output),
                      'quotation_window_overlap':sum(bool(r['quotation_overlap_at_terminal_window']) for r in output),
                      'human_phonology_gold':0},
            'rule_sources':['https://dcc.dickinson.edu/grammar/latin/syllables',
                            'https://dcc.dickinson.edu/grammar/latin/quantity-syllables',
                            'https://dcc.dickinson.edu/grammar/latin/accents',
                            'https://alatius.com/macronizer/'],
            'limitations':['Classical baseline only, not a reconstruction of Cyprian pronunciation',
                           'Service supplies one lexical hypothesis; alternate lexical quantities are not exhaustive',
                           'Interword syllabification, elision and metrical words unresolved',
                           'No author attribution or joint rhythm classification in phase one']}
    save('annotation/pilot-annotated.json',result)
    print(json.dumps(result['counts']))


if __name__=='__main__':main()
