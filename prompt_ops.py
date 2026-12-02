"""Small deterministic grammar for text-driven mask Boolean operations."""
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Plan:
    include: tuple[str, ...]
    exclude: tuple[str, ...] = ()
    invert: bool = False

def concepts(text):
    parts = re.split(r'\s*(?:,\s*(?:and\s+)?|\band\b|\bor\b)\s*', text, flags=re.I)
    if not parts or any(not t.strip() for t in parts):
        raise ValueError('Incomplete list of objects')
    return tuple(dict.fromkeys(re.sub(r'^(?:all\s+(?:the\s+)?|the\s+|an?\s+)', '', t.strip(), flags=re.I).strip() for t in parts))

def parse_prompt(prompt):
    prompt = prompt.strip()
    if not prompt: raise ValueError('Enter an object description')
    if re.search(r'\b(?:intersect|intersection|but not both)\b', prompt, re.I):
        raise ValueError('Intersection and exclusive-or are not supported yet')
    inv = re.fullmatch(r'(?:everything|all(?: objects| pixels)?)\s+(?:except(?:\s+for)?|excluding|without)\s+(.+)', prompt, re.I)
    if inv:
        plan=Plan(concepts(inv[1]), invert=True)
    else:
        parts=re.split(r'\s+(?:without|excluding|except(?:\s+for)?|minus|but not)\s+', prompt, flags=re.I)
        if len(parts)>2: raise ValueError('Use one exclusion clause at a time')
        plan=Plan(concepts(parts[0]), concepts(parts[1]) if len(parts)==2 else ())
    # In portrait prompts SAM 3 may interpret "head" as only the hair.
    # Expand the exact standalone concept; do not alter descriptive phrases.
    def expand(terms):
        return tuple(dict.fromkeys(part for term in terms for part in
            (('head','face') if term.casefold() in ('head','human head') else (term,))))
    plan=Plan(expand(plan.include),expand(plan.exclude),plan.invert)
    if any(not s for s in plan.include+plan.exclude): raise ValueError('Incomplete object description')
    if len(plan.include)+len(plan.exclude)>10: raise ValueError('Use up to 10 object descriptions')
    return plan

def evaluate(plan, detect, report=lambda _:None):
    """detect returns (boolean mask or None, number of detected instances)."""
    import numpy as np
    masks={}; missing=[]; count=0
    terms=tuple(dict.fromkeys(plan.include+plan.exclude))
    for i,term in enumerate(terms,1):
        report(f'Segmenting {i}/{len(terms)}: {term}')
        mask,n=detect(term)
        if mask is None or not np.any(mask): missing.append(term)
        else: masks[term]=np.asarray(mask,dtype=bool); count+=n
    # Never silently apply an incomplete compound operation.
    if missing: return None,count,missing
    out=np.logical_or.reduce([masks[t] for t in plan.include])
    if plan.invert: out=np.logical_not(out)
    if plan.exclude: out=np.logical_and(out,np.logical_not(np.logical_or.reduce([masks[t] for t in plan.exclude])))
    return out,count,[]

def combine_probabilities(plan, probabilities):
    """Fuzzy set operations on membership scores, not calibrated joint probabilities."""
    import numpy as np
    out=np.maximum.reduce([probabilities[t] for t in plan.include])
    if plan.invert: out=1.0-out
    if plan.exclude:
        excluded=np.maximum.reduce([probabilities[t] for t in plan.exclude])
        out=np.minimum(out,1.0-excluded)
    return np.clip(out,0,1).astype(np.float32,copy=False)
