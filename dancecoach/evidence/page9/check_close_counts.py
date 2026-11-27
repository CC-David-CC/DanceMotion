"""Race both camera uploads with normal closure using a new disposable room."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image

base = 'https://arpa.net.ai/dancecoach/private/rooms'
with urlopen(Request(base, data=b'', headers={'Origin': 'https://arpa.net.ai'}), timeout=15) as response:
    room = json.load(response)
url = base + '/' + room['id']
buf = io.BytesIO()
Image.new('RGB', (16, 16)).save(buf, format='JPEG')

def call(method, suffix, token, data=None):
    headers = {'Authorization': 'Bearer ' + token}
    if data is not None:
        headers['Content-Type'] = 'image/jpeg'
    try:
        with urlopen(Request(url + suffix, method=method, data=data, headers=headers), timeout=15) as r:
            return r.status, r.read()
    except HTTPError as err:
        return err.code, b''

def upload(slot):
    return call('PUT', '/' + str(slot), room['cameras'][slot-1], buf.getvalue())[0]

try:
    for slot in (1, 2):
        assert upload(slot) == 204
    gate = Barrier(3)
    def race(slot):
        gate.wait(timeout=10)
        return upload(slot)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(race, slot) for slot in (1, 2)]
        gate.wait(timeout=10)
        status, receipt = call('DELETE', '?return_counts=true', room['viewer'])
        assert status == 200
        concurrent = [job.result() for job in jobs]
    assert all(status in (204, 404) for status in concurrent)
    counts = json.loads(receipt)
    assert counts == [1 + (status == 204) for status in concurrent]
    after = [upload(slot) for slot in (1, 2)]
    assert after == [404, 404]
    evidence = dict(preclose_accepted=[1, 1], concurrent_put_status=concurrent,
                    final_counts=counts, postclose_put_status=after)
    print(evidence)
    Path(__file__).with_name('two-camera-close-counts.json').write_text(json.dumps(evidence, indent=2)+'\n')
finally:
    call('DELETE', '', room['viewer'])
