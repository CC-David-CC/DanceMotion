"""Read a private room calibration operation from stdin. Emit corners or a fit."""
import json
import sys
import cv2
from stereo_board import observe_pair,fit_observations

cv2.setNumThreads(1)
data=json.load(sys.stdin)
try:
    if sys.argv[1]=='observe':
        result=observe_pair(data,'pair-%d-%d'%tuple(c['frame'] for c in data['cameras']))
    else:
        result=fit_observations(data['rows'],data['square_mm'])
    print(json.dumps(dict(result=result),allow_nan=False))
except (ValueError,cv2.error,IndexError,KeyError) as err:
    print(json.dumps(dict(error=str(err) if not isinstance(err,cv2.error) else 'Board fit failed. Capture more varied board poses.')))
