"""Build a known, noncoplanar four-marker layout in meters with top-left-first corners."""
from pathlib import Path
import cv2
import json

out=Path(__file__).resolve().parent
family=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
layout={}
for marker,(x,y,z) in enumerate(((.7,1.25,.55),(1.1,1.25,1.65),(.7,-1.25,.55),(1.1,-1.25,1.65))):
    # The dark square is 0.54 m wide; a white quiet zone surrounds it.
    corners=[[x,y+dy,z+dz] for dy,dz in ((.27,.27),(-.27,.27),(-.27,-.27),(.27,-.27))]
    pattern=cv2.aruco.generateImageMarker(family,marker,6)
    layout[marker]=dict(corners=corners,pattern=(pattern>0).astype(int).tolist())
(out/'layout.json').write_text(json.dumps(layout)+'\n')
