"""Resolve the support side of a single balance from explicit foot or leg cues."""
import re

_SIDE = r"(?:(?:the|your|my|their|her|his|one's|a)\s+)?(left|right)\s+(?:leg|foot)\b"
_SUPPORT = re.compile(r"\b(?:balanc(?:e|es|ing)|stand(?:s|ing)?|stood)\s+(?:still\s+)?on\s+" + _SIDE)
_LIFT = re.compile(r"\b(?:lift(?:s|ing)?|rais(?:e|es|ing))\s+" + _SIDE)


def stance_from_text(prompt):
    text = ' '.join(prompt.lower().replace('’',"'").split())
    if re.search(r"\b(?:no|not|never|without|avoid|switch|alternate|alternating)\b|n't\b", text):
        raise ValueError('This balance generator needs one affirmative support side for the entire take.')
    supports = set(_SUPPORT.findall(text))
    raised = set(_LIFT.findall(text))
    supports.update('right' if side=='left' else 'left' for side in raised)
    if len(supports)!=1:
        raise ValueError('Specify one stance, such as “balance on your left foot and lift your right foot”.')
    return supports.pop()
