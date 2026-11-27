"""Average temporally sampled sRGB image strips in linear intensity."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

folder = Path(sys.argv[1])
with Image.open(folder/'0-0.png') as image:
    width,height = image.size
output = np.empty((height,width,3),np.uint8)
bounds = np.linspace(0,height,9,dtype=int)
for band,(start,end) in enumerate(zip(bounds[:-1],bounds[1:])):
    samples = []
    for i in range(3):
        with Image.open(folder/f'{band}-{i}.png') as image:
            rgb = np.asarray(image.convert('RGB'))[start:end]/255
        samples.append(np.where(rgb<=0.04045,rgb/12.92,((rgb+0.055)/1.055)**2.4))
    linear = np.mean(samples,axis=0)
    rgb = np.where(linear<=0.0031308,12.92*linear,1.055*linear**(1/2.4)-0.055)
    output[start:end] = np.rint(255*rgb).clip(0,255).astype(np.uint8)
Image.fromarray(output).save(sys.argv[2])
