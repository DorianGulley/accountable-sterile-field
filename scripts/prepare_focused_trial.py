import os,sys,json,pickle,subprocess,concurrent.futures,hashlib,argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ap=argparse.ArgumentParser(description='Prepare paired overview/context crops without gold-based targeting')
ap.add_argument('--root',type=Path,default=Path('notebooks/qwen_benchmark_runs/temporal-focused-dev-001'))
ap.add_argument('--samples',type=int,default=6,help='0 uses all source frames at 5 fps')
ap.add_argument('--raw-dir',type=Path)
ap.add_argument('--qids',nargs='+',default=['q0000','q0006','q0682','q2542','q0417','q2683','q0003','q0016'])
ap.add_argument('--confirmation-qids',nargs='*',default=['q0003','q0016'])
cli_args=ap.parse_args();root=cli_args.root.resolve()
if cli_args.samples not in [0] and cli_args.samples<2:raise ValueError('Need at least two samples')
def samples(v):
 return list(range(v['N'])) if cli_args.samples==0 else sorted({round(i*(v['N']-1)/(cli_args.samples-1)) for i in range(cli_args.samples)})
w=pickle.load(open(root/'kit/data/inputs_full_min0.4.pkl','rb'))
qids=cli_args.qids
raw=(cli_args.raw_dir.resolve() if cli_args.raw_dir else root/'raw');raw.mkdir(exist_ok=True);assets=root/'assets';assets.mkdir(exist_ok=True)
jobs={}
for q in qids:
 v=w[q];ns=samples(v)
 for n in ns:
  name=f"{v['session']}_axis4_{v['s0']+n:06d}.jpg";jobs[name]=v['session']
env=dict(os.environ,CLOUDSDK_PYTHON=sys.executable)
def get(item):
 name,session=item;dst=raw/name
 if not dst.exists():subprocess.run(['gcloud','storage','cp',f'gs://bucket-surgery-students-qwen/frames/{session}/{name}',str(dst),'--quiet'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,env=env)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:list(ex.map(get,jobs.items()))
font=ImageFont.truetype(str(root/'kit/fonts/DejaVuSans-Bold.ttf'),13)
def render(im,boxes,rect):
 im=im.crop(rect).resize((512,288),Image.Resampling.LANCZOS);d=ImageDraw.Draw(im);x0,y0,x1,y1=rect
 for b in boxes.itertuples():
  x=(b.x1-x0)*512/(x1-x0);y=(b.y1-y0)*288/(y1-y0);xx=(b.x2-x0)*512/(x1-x0);yy=(b.y2-y0)*288/(y1-y0)
  if xx<0 or x>512 or yy<0 or y>288:continue
  d.rectangle((x,y,xx,yy),outline='yellow',width=2);d.text((max(0,x),max(0,y-15)),b.P,font=font,fill='black',stroke_width=2,stroke_fill='yellow')
 return im
manifest=[]
for q in qids:
 v=w[q];ns=samples(v);frames=[];allboxes=v['boxes'];people=[]
 for p in v['ids']:
  b=allboxes[allboxes.P==p]
  if not b.empty:people.append(p)
 for n in ns:
  im=Image.open(raw/f"{v['session']}_axis4_{v['s0']+n:06d}.jpg");bs=allboxes[allboxes.frame_index==v['s0']+n];name=f'{q}_{n:03d}_overview.jpg';render(im,bs,(0,0,3840,2160)).save(assets/name,quality=92)
  crops={}
  for p in people:
   b=bs[bs.P==p]
   if b.empty: b=allboxes[allboxes.P==p].iloc[[abs(allboxes[allboxes.P==p].frame_index-v['s0']-n).argmin()]]
   b=b.iloc[0];cx=(b.x1+b.x2)/2;cy=(b.y1+b.y2)/2
   # fixed 1536x864 context crop, includes torso, hands and neighboring surfaces.
   left=max(0,min(3840-1536,round(cx-768)));top=max(0,min(2160-864,round(cy-432)))
   rect=(left,top,left+1536,top+864);cn=f'{q}_{n:03d}_{p}.jpg';render(im,bs,rect).save(assets/cn,quality=92);crops[p]=dict(file=cn,rect=rect,box_present=p in bs.P.values)
  frames.append(dict(t=n/5,n=n,overview=name,crops=crops))
 # nearest candidates from annotations, no labels used in targeting.
 pairs={}
 for p in people:
  distance={}
  for n in ns:
   b=allboxes[allboxes.frame_index==v['s0']+n];a=b[b.P==p]
   if a.empty:continue
   a=a.iloc[0]
   for z in b.itertuples():
    if z.P==p:continue
    gap=max(0,z.x1-a.x2,a.x1-z.x2)**2+max(0,z.y1-a.y2,a.y1-z.y2)**2
    distance[z.P]=min(distance.get(z.P,float('inf')),gap)
  pairs[p]=sorted(distance,key=lambda x:(distance[x],x))[:2]
 manifest.append(dict(qid=q,W=v['W'],session=v['session'],ids=v['ids'],visible_ids=people,context=v['c3'],frames=frames,pairs=pairs,split='confirmation' if q in cli_args.confirmation_qids else 'diagnostic'))
(root/'focused_manifest.json').write_text(json.dumps(manifest,indent=2))
(root/'protocol.json').write_text(json.dumps(dict(version='focused-paired-v1',qids=qids,arms=['overview','focused'],frames=cli_args.samples or 'all source frames at 5fps',output_image_size=[512,288],crop_original_size=[1536,864],overview_anchor=1,crop_policy='All annotated people, fixed context crop centered on bounding box; no gold in crop selection; two nearest 2D box-gap people for passing questions',pixel_budget_equal=True,metric_distance='Unknown unless visible geometry supports it; 2D proximity alone insufficient',split='Development only; confirmation S069/S041; no D labels available; test sessions untouched',gates='Need correct newly recovered A/B/C at non-degraded positive precision and manually checked predicate improvement; formatting/recall-only gains insufficient for full run',spot_vm_usd_per_hour=.510832),indent=2))
print('prepared',len(manifest),'windows',len(jobs),'raw frames',sum(len(m['visible_ids']) for m in manifest),'people')
