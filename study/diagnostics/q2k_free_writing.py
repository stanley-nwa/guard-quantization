import json,csv,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,'/workspace/full')
from score import GGUF,free_run,spread
from common import read_jsonl
m=Path('models/qwen0.6b');man=json.loads((m/'manifest.json').read_text());L=man['label_ids']
rows=[r for r in read_jsonl(m/'tokens.jsonl') if len(r['ids'])+16<=4096]
sc={r['id']:r['label'] for r in csv.DictReader(open('results/qwen0.6b/Q2_K.csv'))}
e=GGUF(m/'Q2_K.gguf','cuda',4096,2,None)
from collections import Counter
for n in (40,400):
    c=Counter();b=Counter()
    for r in spread(rows,n):
        before,lab=free_run(e,r['ids'],L)
        c[((lab or 'none').strip(),sc[r['id']])]+=1
        b[(e.llm.detokenize(before)[:30].decode('utf8','replace'),lab is None)]+=1
    print(n,sorted(c.items(),key=lambda x:-x[1]));print(b.most_common(6),len(b))
