from pathlib import Path
import sys,json,cv2
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'carry'))
from propagate import run
cv2.setNumThreads(1)
folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here
result=run(json.loads((folder/'boxes.json').read_text()),folder)
(folder/'carry').mkdir(exist_ok=True)
(folder/'carry/boxes.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
