"""Independent membership audit using recorded actual shape quaternions."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
for path in sorted(a.root.glob('e*/manifest.json')):
 r=json.loads(path.read_text());data=np.load(path.parent/'geometry.npz');errors=[]
 for i,(positions,shapes,trace) in enumerate(zip(data['positions'],data['shapes'],r['trace'])):
  masks=[]
  for offset,border,height in ((0,.045,.22),(5,.04,.22)):
   q=shapes[offset,6:10];x,y,z,w=q
   rot=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
   local=(positions-shapes[offset,:3])@rot
   # Inner wall separation from actual wall centers, independent of commanded pose.
   dx=np.linalg.norm(shapes[offset+2,:3]-shapes[offset+1,:3])-border
   dz=np.linalg.norm(shapes[offset+4,:3]-shapes[offset+3,:3])-border
   mask=(abs(local[:,0])<=dx/2)&(abs(local[:,2])<=dz/2)&(local[:,1]>=border/2)&(local[:,1]<=height)
   masks.append(mask)
  src,rec=masks;counts=[int(src.sum()),int(rec.sum()),int((~(src|rec)).sum())]
  if counts!=trace['counts'] or (src&rec).any():errors.append(i)
 final=data['positions'][-1];sh=data['shapes'][-1];stock=[]
 for off,b,h in ((0,.045,.22),(5,.04,.22)):
  mask=(final[:,0]>=sh[off+1,0]-b/2)&(final[:,0]<=sh[off+2,0]+b/2)&(final[:,2]>=sh[off+3,2]-b/2)&(final[:,2]<=sh[off+4,2]+b/2)&(final[:,1]>=sh[off,1]-b/2)&(final[:,1]<=sh[off,1]+h+b/2)
  stock.append(float(mask.mean()*100))
 print(path.parent.name,'count mismatches',len(errors),'stock final source/receiver',stock)
 if errors:raise ValueError('Independent quaternion count audit failed: '+str(errors[:5]))
