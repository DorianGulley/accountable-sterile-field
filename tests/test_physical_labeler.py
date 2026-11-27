import io,json,sys,tempfile,threading,unittest,zipfile
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from physical_labeler import Store,Conflict,validate,handler_for,ThreadingHTTPServer

class PhysicalLabelerTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)
  self.clip=dict(qid='q0001',split='development',duration_s=3,people=[dict(id='P1',gold_class='E'),dict(id='P2',gold_class='A')],proposals=[dict(id='W0',status='unreviewed')],frame_names=['S001_axis4_000001.jpg'])
  (self.path/'project.json').write_text(json.dumps(dict(id='test',clips=[self.clip])));(self.path/'media').mkdir();(self.path/'media/q0001.mp4').write_bytes(b'0123456789');self.store=Store(self.path)
 def tearDown(self):self.tmp.cleanup()
 def state(self):return self.store.load('q0001')
 def observation(self,**changes):
  o=dict(id='human-1',actor='P1',surface_reference='nearest_working_field',other_person='P2',start_s=0,end_s=3,answers=dict(contact='uncertain'),note='Occluded');o.update(changes);return o
 def test_no_box_confirmation_or_inferred_negatives(self):
  s=self.state();self.assertEqual(set(s),{'revision','observations','drafts','completed'});self.assertEqual(s['observations'],[]);self.assertNotIn('proposals',self.store.public_project()['clips'][0]);s['observations']=[self.observation()];validate(s,self.clip)
 def test_partial_observations_and_uncertainty_survive_restart(self):
  s=self.state();s['observations']=[self.observation()];s=self.store.save('q0001',s);self.assertEqual(Store(self.path).load('q0001'),s);self.assertEqual(s['observations'][0]['answers'],{'contact':'uncertain'})
 def test_legacy_session_payload_cannot_be_restored(self):
  with self.assertRaisesRegex(ValueError,'reload'):self.store.save('q0001',dict(revision=0,surfaces=[],observations=[],draft=None,completed=False))
 def test_stale_revision_cannot_overwrite(self):
  s=self.state();self.store.save('q0001',s)
  with self.assertRaises(Conflict):self.store.save('q0001',s)
 def test_project_change_cannot_reuse_old_annotations(self):
  self.store.save('q0001',self.state());d=json.loads((self.path/'project.json').read_text());d['clips'][0]['duration_s']=4;(self.path/'project.json').write_text(json.dumps(d))
  with self.assertRaisesRegex(ValueError,'changed'):Store(self.path)
 def test_drafts_remain_separate_for_each_person(self):
  s=self.state();s['drafts']={'P1':self.observation(),'P2':self.observation(actor='P2',other_person='P1')};self.store.save('q0001',s)
  with zipfile.ZipFile(io.BytesIO(self.store.export())) as z:self.assertEqual(len(z.read('observations.csv').decode().splitlines()),1);self.assertEqual(len(json.loads(z.read('annotations.json'))['annotations']['q0001']['drafts']),2)
 def test_completion_requires_e_people_and_no_pending_drafts(self):
  s=self.state();s['observations']=[self.observation(actor='P2',other_person='P1')];s['completed']=True
  with self.assertRaisesRegex(ValueError,'every person'):validate(s,self.clip)
  s['observations'].append(self.observation(id='human-2'));validate(s,self.clip)
  s['drafts']['P1']=self.observation()
  with self.assertRaises(ValueError):validate(s,self.clip)
 def test_empty_facts_invalid_targets_and_bad_times_rejected(self):
  for change in [dict(answers={}),dict(other_person='P1'),dict(start_s=-1),dict(start_s=float('nan')),dict(end_s=4),dict(answers={'made_up':'yes'}),dict(start_s=3,end_s=3)]:
   s=self.state();s['observations']=[self.observation(**change)]
   with self.assertRaises(ValueError):validate(s,self.clip)
 def test_passing_needs_range(self):
  s=self.state();s['observations']=[self.observation(start_s=.8,end_s=.8,answers=dict(passing='actor_past_other'))]
  with self.assertRaisesRegex(ValueError,'range'):validate(s,self.clip)
 def test_export_has_descriptive_references_no_human_boxes_and_backup(self):
  s=self.state();s['observations']=[self.observation()];s=self.store.save('q0001',s);self.store.save('q0001',s)
  self.assertTrue((self.path/'annotations/backups/q0001.000001.json').exists())
  with zipfile.ZipFile(io.BytesIO(self.store.export())) as z:
   d=json.loads(z.read('annotations.json'));self.assertEqual(d['schema_version'],2);self.assertNotIn('proposals',d['project']['clips'][0]);self.assertIn('No surface boxes were confirmed',d['policy']);self.assertIn('uncertain',z.read('observations.csv').decode())
 def test_http_range_token_origin_and_generation(self):
  server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(self.store,'test-token'));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
  try:
   with urlopen(base+'/api/project') as r:self.assertEqual(json.load(r)['generation'],self.store.generation)
   with urlopen(Request(base+'/media/q0001.mp4',headers={'Range':'bytes=2-5'})) as r:self.assertEqual(r.status,206);self.assertEqual(r.read(),b'2345')
   for extra in [{},{'X-Annotation-Token':'test-token','Origin':'http://untrusted.example'}]:
    with self.assertRaises(HTTPError) as error:urlopen(Request(base+'/api/clips/q0001',data=json.dumps(self.state()).encode(),headers={'Content-Type':'application/json',**extra}))
    self.assertEqual(error.exception.code,403)
   with urlopen(Request(base+'/api/clips/q0001',data=json.dumps(self.state()).encode(),headers={'Content-Type':'application/json','X-Annotation-Token':'test-token'})) as r:self.assertEqual(json.load(r)['revision'],1)
  finally:server.shutdown();server.server_close();thread.join()

if __name__=='__main__':unittest.main()
