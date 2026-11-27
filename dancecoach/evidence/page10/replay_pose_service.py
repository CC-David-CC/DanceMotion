"""Pass encoded fixture images to the deployed single-frame observer in order."""
import json
import shlex
import subprocess

remote = """
import socket,sys
source=sys.stdin.buffer
while header:=source.read(4):
    image=source.read(int.from_bytes(header,'big'))
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect('/run/dancecoach-live-pose/infer.sock')
        client.sendall(header+image)
        with client.makefile('rb') as response:
            sys.stdout.buffer.write(response.readline())
"""

def infer(images):
    packet = b"".join(len(im).to_bytes(4,"big")+im for im in images)
    output = subprocess.run(["ssh","box-webhost","sudo -n -u site-arpa-net-ai python3 -c "+shlex.quote(remote)],
                            input=packet,stdout=subprocess.PIPE,check=True)
    return [json.loads(row) for row in output.stdout.splitlines()]
