"""Minimal local observation labeler, modeled on the student-kit layout."""
import argparse, copy, csv, datetime, hashlib, io, json, math, mimetypes, os, re, secrets, threading, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
STATIC=ROOT/'tools/physical_labeler'
YES=['yes','no','uncertain']
QUESTIONS={
 'field_proximity':['near','separated','uncertain'],
 'field_orientation':['chest','back','side','uncertain'],
 'contact':YES,'handling':YES,'belongs':YES+['not_applicable'],
 'pair_proximity':['near','separated','uncertain'],
 'passing':['actor_past_other','other_past_actor','both','neither','uncertain'],
 'actor_front_other_back':YES,'other_front_actor_back':YES,
 'clothing':['scrubs','gown','uncertain']}
SURFACE_REFERENCES=['nearest_working_field','left_table','center_table','right_table','operative_site','other','unclear']
def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)

def validate_observation(o,clip,complete=True):
 if not isinstance(o,dict):raise ValueError('Invalid observation')
 ids={p['id'] for p in clip['people']}
 if o.get('actor') not in ids or o.get('surface_reference') not in SURFACE_REFERENCES:raise ValueError('Invalid person/field reference')
 if o.get('other_person') is not None and (o['other_person'] not in ids or o['other_person']==o['actor']):raise ValueError('Choose a different other person')
 if not all(finite(o.get(k)) for k in ['start_s','end_s']) or not 0<=o['start_s']<=o['end_s']<=clip['duration_s']:raise ValueError('Invalid time range')
 if o['start_s']==o['end_s'] and o['start_s']>=clip['duration_s']:raise ValueError('Choose a frame before the clip ends')
 answers=o.get('answers')
 if not isinstance(answers,dict) or set(answers)-set(QUESTIONS) or any(answers[k] not in QUESTIONS[k] for k in answers):raise ValueError('Invalid answer')
 if complete and not answers:raise ValueError('Select at least one observation; unanswered items stay unlabeled')
 if o.get('passing') is not None:raise ValueError('Passing belongs inside answers')
 if complete and o['start_s']==o['end_s'] and answers.get('passing') not in [None,'uncertain']:raise ValueError('Passing needs a time range')
 pair_keys={'pair_proximity','passing','actor_front_other_back','other_front_actor_back'}
 if o.get('other_person') is None and any(answers.get(k) not in [None,'uncertain'] for k in pair_keys):raise ValueError('Choose the other person for pair observations')
 if not isinstance(o.get('note',''),str) or len(o.get('note',''))>2000:raise ValueError('Note too long')
 if complete and (not isinstance(o.get('id'),str) or not 1<=len(o['id'])<=80):raise ValueError('Invalid observation ID')

def validate(state,clip):
 if not isinstance(state,dict) or set(state)!={'revision','observations','drafts','completed'}:raise ValueError('Old or invalid labeling format; reload the page')
 if not isinstance(state['revision'],int) or isinstance(state['revision'],bool) or state['revision']<0:raise ValueError('Invalid revision')
 if not isinstance(state['completed'],bool):raise ValueError('Invalid completion')
 if not isinstance(state['observations'],list) or len(state['observations'])>3000:raise ValueError('Too many observations')
 seen=set()
 for o in state['observations']:
  validate_observation(o,clip)
  if o['id'] in seen:raise ValueError('Duplicate observation')
  seen.add(o['id'])
 ids={p['id'] for p in clip['people']}
 if not isinstance(state['drafts'],dict) or set(state['drafts'])-ids:raise ValueError('Invalid drafts')
 for actor,draft in state['drafts'].items():
  validate_observation(draft,clip,False)
  if draft['actor']!=actor:raise ValueError('Draft person mismatch')
 if state['completed'] and ({o['actor'] for o in state['observations']}!=ids or state['drafts']):raise ValueError('Save an observation for every person, including E people')

class Conflict(ValueError):pass
class Store:
 def __init__(self,directory):
  self.directory=Path(directory);self.project=json.loads((self.directory/'project.json').read_text());self.clips={c['qid']:c for c in self.project['clips']};self.lock=threading.RLock()
  self.labels=self.directory/'annotations';self.labels.mkdir(exist_ok=True);(self.labels/'backups').mkdir(exist_ok=True)
  metadata=self.labels/'project_reference.json';fingerprint=hashlib.sha256(json.dumps(self.project,sort_keys=True).encode()).hexdigest()
  previous=json.loads(metadata.read_text()) if metadata.exists() else {}
  if previous and (previous.get('project_sha256')!=fingerprint or previous.get('schema_version')!=2) and list(self.labels.glob('q*.json')):raise ValueError('Project/format changed after labeling; use a new project')
  self.generation=previous.get('generation') or secrets.token_hex(12)
  metadata.write_text(json.dumps(dict(schema_version=2,project_id=self.project['id'],project_sha256=fingerprint,generation=self.generation),indent=2)+'\n')
 def public_project(self):
  project=copy.deepcopy(self.project)
  for c in project['clips']:c.pop('proposals',None)
  return project
 def load(self,qid):
  path=self.labels/(qid+'.json')
  return json.loads(path.read_text()) if path.exists() else dict(revision=0,observations=[],drafts={},completed=False)
 def save(self,qid,state):
  if qid not in self.clips:raise ValueError('Unknown clip')
  validate(state,self.clips[qid])
  with self.lock:
   previous=self.load(qid)
   if state['revision']!=previous['revision']:raise Conflict('Changed in another tab. Reload before editing.')
   path=self.labels/(qid+'.json');state=copy.deepcopy(state);state['revision']+=1
   if path.exists():
    (self.labels/'backups'/f'{qid}.{previous["revision"]:06d}.json').write_bytes(path.read_bytes())
    for old in sorted((self.labels/'backups').glob(qid+'.*.json'))[:-50]:old.unlink()
   tmp=path.with_suffix('.tmp')
   with tmp.open('w') as f:json.dump(state,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
   tmp.replace(path);return state
 def export(self):
  with self.lock:states={q:self.load(q) for q in self.clips}
  data=dict(schema_version=2,exported_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),project=self.public_project(),annotations=states,
   policy='Explicit human observations only. Blank is unlabeled, not No; uncertainty is explicit. Gold reference visible. No surface boxes were confirmed or annotated. Surface references are human descriptive references, not verified bounding-box/object identities. All field predicates in a record refer to the same selected field reference. Confirmation remains separate from development tuning.')
  rows=[]
  for q,state in states.items():
   for o in state['observations']:
    for predicate,value in o['answers'].items():rows.append(dict(qid=q,split=self.clips[q]['split'],clip_completed=state['completed'],observation_id=o['id'],actor=o['actor'],surface_reference=o['surface_reference'],other_person=o['other_person'],start_s=o['start_s'],end_s=o['end_s'],predicate=predicate,value=value,note=o['note']))
  out=io.BytesIO()
  with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
   z.writestr('annotations.json',json.dumps(data,indent=2));csvout=io.StringIO();fields=['qid','split','clip_completed','observation_id','actor','surface_reference','other_person','start_s','end_s','predicate','value','note'];w=csv.DictWriter(csvout,fields);w.writeheader();w.writerows(rows);z.writestr('observations.csv',csvout.getvalue());z.writestr('README.txt',data['policy'])
  return out.getvalue()

def handler_for(store, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and not str(args[0]).startswith('GET /frames/'): super().log_message(fmt, *args)

        def respond(self, code, data, mime='application/json', headers=None):
            if isinstance(data, (dict, list)): data = json.dumps(data).encode()
            if isinstance(data, str): data = data.encode()
            self.send_response(code); self.send_header('Content-Type', mime); self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store'); self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            for k, v in (headers or {}).items(): self.send_header(k, v)
            self.end_headers()
            if self.command != 'HEAD': self.wfile.write(data)

        def file(self, path):
            if not path.is_file(): return self.respond(404, {'error': 'File not found'})
            size = path.stat().st_size; start, end = 0, size-1; status = 200
            request_range = self.headers.get('Range')
            if request_range:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', request_range)
                if not match or not any(match.groups()): return self.respond(416, b'', headers={'Content-Range': f'bytes */{size}'})
                left, right = match.groups()
                if left: start = int(left); end = min(size-1, int(right)) if right else size-1
                else: start = max(0, size-int(right))
                if start > end or start >= size: return self.respond(416, b'', headers={'Content-Range': f'bytes */{size}'})
                status = 206
            self.send_response(status); self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end-start+1)); self.send_header('Accept-Ranges', 'bytes'); self.send_header('X-Content-Type-Options', 'nosniff')
            if status == 206: self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command != 'HEAD':
                try:
                    with path.open('rb') as f:
                        f.seek(start); remaining=end-start+1
                        while remaining:
                            chunk=f.read(min(65536, remaining))
                            if not chunk: break
                            self.wfile.write(chunk); remaining-=len(chunk)
                except (BrokenPipeError, ConnectionResetError): pass

        def do_HEAD(self): self.do_GET()

        def do_GET(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}: return self.respond(403, {'error':'Loopback host required'})
            path = urlsplit(self.path).path
            if path == '/api/project': return self.respond(200, dict(project=store.public_project(), token=token, questions=QUESTIONS, generation=store.generation, surface_references=SURFACE_REFERENCES))
            if path == '/api/annotations':
                with store.lock: data = {q: store.load(q) for q in store.clips}
                return self.respond(200, data)
            if path == '/api/export': return self.respond(200, store.export(), 'application/zip', {'Content-Disposition': 'attachment; filename="physical-evidence-labels.zip"'})
            if path.startswith('/media/'):
                name=path[7:]
                if name not in {q+'.mp4' for q in store.clips}: return self.respond(404, {})
                return self.file(store.directory/'media'/name)
            if path.startswith('/frames/'):
                name=path[8:]
                if name not in {n for c in store.clips.values() for n in c['frame_names']}: return self.respond(404, {})
                return self.file(store.directory/'frames'/name)
            static = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}
            if path in static: return self.file(STATIC/static[path])
            return self.respond(404, {'error':'Not found'})

        def do_POST(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}: return self.respond(403, {'error':'Loopback host required'})
            path=urlsplit(self.path).path
            origin=self.headers.get('Origin')
            allowed={f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}
            if (origin and origin not in allowed) or not secrets.compare_digest(self.headers.get('X-Annotation-Token',''),token): return self.respond(403, {'error':'Invalid local request token/origin'})
            match=re.fullmatch('/api/clips/(q[0-9]+)',path)
            if not match: return self.respond(404, {'error':'Unknown endpoint'})
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 2_000_000: raise ValueError('Invalid request size')
                if self.headers.get('Content-Type','').split(';')[0] != 'application/json': raise ValueError('JSON required')
                state=json.loads(self.rfile.read(length))
                return self.respond(200, store.save(match[1],state))
            except Conflict as exc: return self.respond(409, {'error':str(exc)})
            except (ValueError, TypeError, KeyError) as exc: return self.respond(400, {'error':str(exc)})
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project-dir',type=Path,default=ROOT/'notebooks/physical_evidence_benchmark'); p.add_argument('--port',type=int,default=8768)
    args=p.parse_args(); store=Store(args.project_dir.resolve()); server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(store,secrets.token_urlsafe(32)))
    print(f'Physical evidence labeler: http://127.0.0.1:{server.server_port}\nLabels: {store.labels}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
