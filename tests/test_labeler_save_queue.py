"""Regression for an empty flush freezing subsequent browser saves."""
import shutil,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(shutil.which('node'),'Node unavailable for JavaScript save-queue test')
class SaveQueueTests(unittest.TestCase):
 def test_empty_flush_does_not_block_later_saves_and_edits_are_drained(self):
  source=(ROOT/'tools/physical_labeler/app.js').read_text();flush=source[source.index('async function flush()'):source.index('\nfunction box(')]
  harness='''const assert=require('node:assert/strict');
let dirty=new Set(),saving=null,conflict=false,token='test',labels={q:{revision:0,observations:[]}},calls=[];
function status(){} function remember(){}
async function fetch(url,request){const data=JSON.parse(request.body);calls.push(data);return {ok:true,json:async()=>({revision:data.revision+1})};}
'''+flush+'''
(async()=>{
 await flush(); dirty.add('q'); labels.q.observations.push('first');
 await flush(); assert.equal(calls.length,1); assert.equal(labels.q.revision,1); assert.equal(saving,null);
 await flush(); dirty.add('q'); labels.q.observations.push('second');
 await flush(); assert.equal(calls.length,2); assert.deepEqual(calls[1].observations,['first','second']);assert.equal(calls[1].revision,1);
 let release; fetch=async (url,request)=>{const data=JSON.parse(request.body);calls.push(data);if(calls.length===3)await new Promise(resolve=>release=resolve);return {ok:true,json:async()=>({revision:data.revision+1})};};
 dirty.add('q');const pending=flush();labels.q.observations.push('during request');dirty.add('q');release();await pending;
 assert.equal(calls.length,4);assert.equal(calls[3].revision,3);assert.equal(labels.q.revision,4);assert.equal(dirty.size,0);
})().catch(e=>{console.error(e);process.exit(1);});'''
  subprocess.run(['node','-e',harness],check=True,cwd=ROOT,capture_output=True,text=True)
