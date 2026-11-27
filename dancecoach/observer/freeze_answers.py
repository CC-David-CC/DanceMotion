"""Query a stateless model with the frozen image observations and its own prior turns."""
import hashlib
import json
from pathlib import Path
import subprocess

folder=Path(__file__).resolve().parents[1]/'evidence'
data=(folder/'observations.json').read_bytes()
result={'observation_sha256':hashlib.sha256(data).hexdigest(),'turns':[]}
messages=[{'role':'system','content':'Answer concisely from these image observations alone. Cite observation IDs. Disclose unsupported facts. Compare only measured units. '+data.decode()}]
for question in ['What repetitions did the dancer perform?', 'Show me the second one.', 'What happened immediately before that?', 'Compare the second rise with the first.', 'What music was playing?']:
    messages.append({'role':'user','content':question})
    req=dict(messages=messages,temperature=0,max_tokens=250,cache_prompt=False,chat_template_kwargs={'enable_thinking':False})
    raw=subprocess.check_output(['ssh','llm-49','curl -fsS http://localhost:18491/v1/chat/completions -H "Content-Type: application/json" --data-binary @-'],input=json.dumps(req).encode())
    completion=json.loads(raw)
    answer=completion['choices'][0]['message']['content']
    result['model']=completion['model']
    result['turns'].append(dict(question=question,answer=answer))
    messages.append({'role':'assistant','content':answer})
with (folder/'camera-answers.json').open('x') as f: json.dump(result,f,indent=2)
