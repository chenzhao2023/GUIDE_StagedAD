"""Explicit tracer identification; never infer tracer from diagnosis or isotope alone."""
import re
from .images import PipelineError

PATTERNS = {
    'FBP': r'(?<![A-Z0-9])(?:AV[ _-]?45|F[ _-]?18AV[ _-]?45|ADNI[ _-]?[1234GO]*AV[ _-]?45|FBP|FLORBETAPIR)(?![A-Z0-9])',
    'FBB': r'(?<![A-Z0-9])(?:FBB|FLORBETABEN|NEURACEQ)(?![A-Z0-9])',
    'NAV4694': r'(?<![A-Z0-9])(?:NAV[ -]?4694|NAV|AZD[ -]?4694|FLUTAFURANOL)(?![A-Z0-9])',
    'PIB': r'(?<![A-Z0-9])(?:PIB|PITTSBURGH\s*(?:COMPOUND\s*)?B)(?![A-Z0-9])',
}

def identify_tracer(description):
    text=str(description).upper()
    found=[t for t,p in PATTERNS.items() if re.search(p,text)]
    if len(found)!=1:
        raise PipelineError(f'Description must identify exactly one of FBP, FBB, PIB, NAV4694; found {found}: {description}')
    if re.search(r'FDG|AV[ -]?1451|FLORTAUCIPIR|MK[ -]?6240|PI[ -]?2620|\bTAU\b',text):
        raise PipelineError(f'Conflicting non-amyloid tracer in Description: {description}')
    return found[0]

def canonical_tracer(value):
    return identify_tracer(value)

def nominal_window(tracer):
    return (90.,110.) if canonical_tracer(tracer)=='FBB' else (50.,70.)


def resolve_tracer(description, declared=None):
    """Use explicit dataset knowledge only when it does not contradict metadata."""
    if declared is None:
        return identify_tracer(description)
    tracer=canonical_tracer(declared)
    text=str(description).upper()
    if re.search(r'FDG|AV[ -]?1451|FLORTAUCIPIR|MK[ -]?6240|PI[ -]?2620|\bTAU\b',text):
        raise PipelineError(f'Declared {tracer} conflicts with non-amyloid Description: {description}')
    found=[t for t,p in PATTERNS.items() if re.search(p,text)]
    if len(found)>1 or (found and found!=[tracer]):
        raise PipelineError(f'Declared {tracer} conflicts with Description tracers {found}: {description}')
    return tracer
