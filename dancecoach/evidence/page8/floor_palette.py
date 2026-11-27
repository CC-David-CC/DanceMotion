"""Frequent RGB bins from the bottom edge of an upright image."""
import numpy as np


def bottom_palette(rgb):
    b,g,r=(rgb.astype(np.int32)//8).transpose(2,0,1)
    bins=(b*32+g)*32+r
    strip=bins[-12:]
    freq=np.bincount(strip.ravel(),minlength=32**3)
    return (freq[bins]>=.005*strip.size).astype(np.uint8)
