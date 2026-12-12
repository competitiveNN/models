#!/usr/bin/env python3
import json, re, os
from pathlib import Path
SRC=Path(os.environ.get("GLA_SRC","/models/safetensors/Qwen3.8-27B-GLA-g2-INT4"))
DST=Path(os.environ.get("GLA_DST","/models/safetensors/Qwen3.8-27B-GLA-g2-INT4-XPU"))
cfg=json.loads((SRC/'config.json').read_text())
orig_idx=json.loads((SRC/'model.safetensors.index.json').read_text())
wm=dict(orig_idx['weight_map'])
g1=cfg['quantization_config']['config_groups']['group_1']
pats=[re.compile(p.removeprefix('re:')) for p in g1['targets']]
group1={k.rsplit('.',1)[0] for k in wm if k.endswith('.weight_packed') and any(p.fullmatch(k.rsplit('.',1)[0]) for p in pats)}
for b in group1:
    shard=wm.pop(b+'.weight_packed')
    wm.pop(b+'.weight_scale',None); wm.pop(b+'.weight_shape',None)
    wm[b+'.weight']=shard
    wm[b+'.weight_scale']=shard
out={'metadata':{'total_size':sum(p.stat().st_size for p in DST.glob('*.safetensors'))},'weight_map':wm}
p=DST/'model.safetensors.index.json'
if p.exists() or p.is_symlink(): p.unlink()
p.write_text(json.dumps(out))
print('group1',len(group1),'total_size',out['metadata']['total_size'])
