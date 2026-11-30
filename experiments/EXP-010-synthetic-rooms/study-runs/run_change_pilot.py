#!/usr/bin/env python3
"""Run a locked image-only change pilot against local Ollama."""
import argparse, base64, hashlib, importlib.util, json, re, time, uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / 'change-pairs/image-only/ten-view-pilot'
spec = importlib.util.spec_from_file_location('base_runner', HERE / 'run_locked_ollama.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
TAGS = {'gemma4:e4b-it-q4_K_M', 'qwen3.5:4b-q4_K_M', 'qwen3-vl:8b-instruct-q4_K_M', 'qwen3-vl:4b-instruct-q4_K_M'}

def digest(data): return hashlib.sha256(data).hexdigest()
def stamp(): return datetime.now(timezone.utc).isoformat(timespec='milliseconds')
def fail(message): raise ValueError(message)
def keys(obj, expected):
    if not isinstance(obj, dict) or set(obj) != set(expected): fail('Expected fields: ' + ', '.join(expected))
def snapshot():
    raw = (PACKAGE / 'index.json').read_bytes()
    index = json.loads(raw)
    catalog = {}
    for e in index['images']:
        room, phase, view = e['room'], e['phase'], e['view']
        if type(room) is not int or room not in range(1, 11) or type(view) is not int or view not in range(1, 11) or phase not in ('before','after'): fail('Invalid index entry')
        rel = f'room-{room:02d}/{phase}/view-{view:02d}.png'
        if e['file'] != 'image-only/ten-view-pilot/' + rel or rel in catalog: fail('Invalid or repeated index path')
        path = (PACKAGE / rel).resolve(strict=True)
        if not path.is_relative_to(PACKAGE.resolve()): fail('Image outside package')
        data = path.read_bytes()
        if not data.startswith(b'\x89PNG\r\n\x1a\n') or digest(data) != e['sha256']: fail('Image hash mismatch: ' + rel)
        catalog[rel] = {'sha256': digest(data), 'size_bytes': len(data)}
    if len(catalog) != 200: fail('Expected 200 distinct images')
    return catalog, digest(raw)

def validate(p, index_hash, stage='all'):
    keys(p, ['schema_version','status','protocol_id','index_sha256','models','options','think','items'])
    if p['schema_version'] != 1 or p['status'] != 'locked' or p['index_sha256'] != index_hash: fail('Protocol must be locked to current index')
    if not isinstance(p['protocol_id'], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',p['protocol_id']): fail('Invalid protocol ID')
    if not isinstance(p['models'],list) or len(p['models']) != 4: fail('Four models required')
    for m in p['models']:
        keys(m,['tag','digest'])
        if not isinstance(m['digest'],str) or not re.fullmatch(r'[0-9a-f]{64}',m['digest']): fail('Invalid model digest')
    if {m['tag'] for m in p['models']} != TAGS: fail('Expected four local vision tags')
    o=p['options']; keys(o,['num_ctx','num_predict','temperature','top_p','top_k','seed'])
    for k in ('num_ctx','num_predict','top_k','seed'):
        if type(o[k]) is not int or o[k] < (1 if k in ('num_ctx','num_predict') else 0): fail('Invalid '+k)
    if type(o['temperature']) not in (int,float) or not 0 <= o['temperature'] <= 2 or type(o['top_p']) not in (int,float) or not 0 < o['top_p'] <= 1: fail('Invalid sampling options')
    if type(p['think']) is not bool: fail('think must be boolean')
    sizes={'full-view':(10,52), 'remainder':(52,60), 'all':(52,), 'inventory':(10,), 'inventory-smoke':(10,)}
    if not isinstance(p['items'],list) or len(p['items']) not in sizes[stage]: fail('Unexpected item count for stage')
    counts=Counter(); ids=set()
    for item in p['items']:
        keys(item,['id','kind','room','views','images','prompt'])
        if not isinstance(item['id'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',item['id']) or item['id'] in ids: fail('Invalid or duplicate item id')
        ids.add(item['id']); room=item['room']; views=item['views']; images=item['images']
        if type(room) is not int or room not in range(1,11) or not isinstance(views,list) or len(views) not in (1,3,5,7,10) or any(type(v) is not int or v not in range(1,11) for v in views) or len(set(views)) != len(views): fail('Invalid room/views')
        if not isinstance(item['prompt'],str) or not item['prompt'].strip(): fail('Empty prompt')
        if item['kind'] not in ('change','exact_repeat','different_view','inventory'): fail('Invalid condition')
        if not isinstance(images,list) or any(not isinstance(x,str) for x in images): fail('Images must be a list of paths')
        before=[f'room-{room:02d}/before/view-{v:02d}.png' for v in views]
        if item['kind'] == 'inventory':
            if stage not in ('inventory','inventory-smoke') or views != list(range(1,11)) or images != before: fail('Inventory needs ordered before views 1 through 10')
        elif item['kind'] == 'different_view':
            # The two image sets may be grouped or interleaved; each view has a different partner.
            if len(images) != 2*len(views): fail('Different-view control needs one pair per view')
            grouped = images[:len(views)] == before
            interleaved = images[::2] == before
            partners = images[len(views):] if grouped else images[1::2] if interleaved else []
            if len(partners)!=len(before) or any(not re.fullmatch(rf'room-{room:02d}/before/view-(?:0[1-9]|10)\.png',second) or second == first for first,second in zip(before,partners)): fail('Invalid different-view control pair')
        else:
            second_phase='after' if item['kind']=='change' else 'before'
            allowed=[x for v in views for x in (f'room-{room:02d}/before/view-{v:02d}.png',f'room-{room:02d}/{second_phase}/view-{v:02d}.png')]
            if Counter(images) != Counter(allowed): fail('Images must contain each matched pair exactly once')
        if item['kind'] in ('change','inventory'): counts[(room,len(views))]+=1
        else: counts[item['kind']]+=1
    if len(p['items']) == 10:
        expected_kind='inventory' if stage in ('inventory','inventory-smoke') else 'change'
        if any(counts[(room,10)] != 1 for room in range(1,11)) or sum(counts.values()) != 10 or any(i['kind'] != expected_kind for i in p['items']): fail('Expected one full-view item per room')
    elif len(p['items']) == 60:
        if any(counts[(room,n)] != 1 for room in range(1,11) for n in (1,3,5,7)) or counts['exact_repeat'] != 10 or counts['different_view'] != 10 or sum(counts.values()) != 60: fail('Incomplete expanded remainder schedule')
        for room in range(1,11):
            if any(sum(i['room']==room and i['kind']==kind for i in p['items']) != 1 for kind in ('exact_repeat','different_view')): fail('Each room needs both controls')
    elif any(counts[(room,n)] != 1 for room in range(1,11) for n in (1,3,5,7,10)) or counts['exact_repeat'] != 1 or counts['different_view'] != 1: fail('Incomplete schedule')

def prepare(item, model, p, catalog):
    encoded=[]; images=[]
    for rel in item['images']:
        if rel not in catalog: fail('Unknown image')
        path=(PACKAGE/rel).resolve(strict=True)
        if not path.is_relative_to(PACKAGE.resolve()): fail('Image outside package')
        data=path.read_bytes(); sha=digest(data)
        if sha != catalog[rel]['sha256']: fail('Image changed: '+rel)
        encoded.append(base64.b64encode(data).decode('ascii'))
        images.append({'path':rel,'sha256':sha,'size_bytes':len(data)})
    payload={'model':model['tag'],'messages':[{'role':'user','content':item['prompt'],'images':encoded}], 'stream':False,'think':p['think'],'options':p['options'],'truncate':False,'keep_alive':'5m'}
    return json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode(),images

def main():
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check-inputs',action='store_true'); group.add_argument('--preflight',action='store_true'); group.add_argument('--run',action='store_true'); parser.add_argument('--protocol',type=Path); parser.add_argument('--stage',choices=('full-view','remainder','all','inventory','inventory-smoke'),default='all')
    args=parser.parse_args(); catalog,index_hash=snapshot()
    if args.check_inputs:
        print(json.dumps({'images_verified':len(catalog),'index_sha256':index_hash},indent=2)); return
    if not args.protocol: fail('--protocol is required')
    raw=args.protocol.read_bytes(); p=json.loads(raw); validate(p,index_hash,args.stage)
    available,version=base.local_models(); verified=base.verify_models(p['models'],available); shown=base.show_models(p['models'],p['think'])
    if digest((PACKAGE/'index.json').read_bytes()) != index_hash: fail('Index changed during preflight')
    selected=[item for item in p['items'] if (item['room']==1 if args.stage=='inventory-smoke' else args.stage in ('all','inventory') or ((item['kind']=='change' and len(item['views'])==10) == (args.stage=='full-view')))]
    for item in selected: prepare(item,p['models'][0],p,catalog)
    summary={'status':'ready','stage':args.stage,'selected_item_ids':[item['id'] for item in selected],'index_sha256':index_hash,'protocol_sha256':digest(raw),'ollama_version':version,'model_metadata':verified,'model_parameters_and_thinking':shown,'protocol':p,'planned_calls':len(selected)*len(p['models']),'truncate_requested':False}
    if args.preflight:
        print(json.dumps(summary,indent=2)); return
    directory=HERE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-change-pilot-'+uuid.uuid4().hex[:8]); directory.mkdir(); (directory/'records').mkdir()
    summary.update(status='running',started_at_utc=stamp(),recorded_calls=0); base.atomic_json(directory/'run.json',summary)
    for item in selected:
      for model in p['models']:
        index=summary['recorded_calls']+1; record={'item_id':item['id'],'kind':item['kind'],'room':item['room'],'views':item['views'],'model':model,'prompt':item['prompt'],'options':p['options'],'think':p['think'],'truncate_requested':False,'started_at_utc':stamp()}; start=time.monotonic()
        try:
            if digest((PACKAGE/'index.json').read_bytes()) != index_hash: fail('Index changed during run')
            available,_=base.local_models(); base.verify_models([model],available)
            payload,record['ordered_images']=prepare(item,model,p,catalog); record['request_sha256']=digest(payload)
            status,body=base.api('POST','/api/chat',payload,timeout=900); record['http_status']=status; record['raw_response_body']=body; record['raw_response_sha256']=digest(body.encode())
            if status != 200: fail('HTTP '+str(status))
            response=json.loads(body); record['done_reason']=response.get('done_reason'); record['output_truncated']=response.get('done_reason') in ('length','max_tokens')
            if response.get('done') is not True or response.get('model') != model['tag']: fail('Incomplete or mismatched response')
            if args.stage in ('inventory','inventory-smoke') and record['output_truncated']: fail('Inventory output reached the generation limit')
            record['status']='ok'
        except (Exception,KeyboardInterrupt) as exc:
            record['status']='failed'; record['error_type']=type(exc).__name__; record['error_message']=str(exc)
        record['ended_at_utc']=stamp(); record['wall_seconds']=round(time.monotonic()-start,6); base.atomic_json(directory/'records'/f'{index:04d}.json',record); summary['recorded_calls']=index
        if record['status']!='ok':
            summary.update(status='aborted',failure_record=f'records/{index:04d}.json',ended_at_utc=stamp()); base.atomic_json(directory/'run.json',summary); print(directory); raise SystemExit(2)
        base.atomic_json(directory/'run.json',summary)
    summary.update(status='complete',ended_at_utc=stamp()); base.atomic_json(directory/'run.json',summary); print(directory)

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,TypeError) as exc:
        raise SystemExit('Preflight failed: '+str(exc))
