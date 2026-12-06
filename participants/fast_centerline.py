"""Extract the original road segments from only the unique projected RGB pixels."""
from functools import lru_cache
import numpy as np
from .cv_planner import _ground_pixels, _LATERAL, _DISTANCES, _HALF_WIDTH

@lru_cache(maxsize=4)
def _projection(h,w):
    area=(h,w)==(240,320)
    oh,ow=(120,160) if area else (h,w)
    r,c,v=_ground_pixels(oh,ow)
    ids,back=np.unique(r[:,None]*ow+c,return_inverse=True)
    yy,xx=divmod(ids,ow)
    if area: yy,xx=yy*2,xx*2
    start=_LATERAL[np.argmax(v,axis=1)].tolist()
    end=_LATERAL[len(_LATERAL)-1-np.argmax(v[:,::-1],axis=1)].tolist()
    return area,yy,xx,back.reshape(c.shape),v,start,end

def _centerline(frame):
    area,yy,xx,back,view,first,last=_projection(*frame.shape[:2])
    rgb=frame[yy,xx].astype(np.int16)
    if area:
        rgb+=frame[yy+1,xx]; rgb+=frame[yy,xx+1]; rgb+=frame[yy+1,xx+1]
        rgb=(rgb+2)>>2
    r,g,b=rgb.T
    good=(np.abs(r-g)<=23)&(np.abs(b-g)<=26)&(g>=14)&(g<=245)
    mask=good[back]&view
    # Padding preserves runs meeting either boundary of a strip.
    padded=np.zeros((len(_DISTANCES),len(_LATERAL)+2),dtype=bool)
    padded[:,1:-1]=mask
    rows,edge=np.nonzero(padded[:,1:]!=padded[:,:-1])
    rr=rows[::2]; starts=edge[::2]; ends=edge[1::2]
    if not len(starts): return _DISTANCES[:0],np.empty(0)
    join=(rr[1:]==rr[:-1]) & ((starts[1:]-ends[:-1])<=5)
    new=np.r_[True,~join]
    row=rr[new]; lo=_LATERAL[starts[new]]; hi=_LATERAL[ends[np.r_[~join,True]]-1]
    broad=hi-lo>=.35
    row=row[broad].tolist(); lo=lo[broad].tolist(); hi=hi[broad].tolist()
    centers=[]; p=0.; j=0
    for i in range(len(_DISTANCES)):
        if j==len(row) or row[j]!=i: break
        score=float("inf"); chosen_gap=0.; low=high=0.
        while j<len(row) and row[j]==i:
            l,h=lo[j],hi[j]; gap=max(l-p,p-h); s=gap+.15*abs((l+h)*.5-p)
            if s<score: score,chosen_gap,low,high=s,gap,l,h
            j+=1
        if chosen_gap>.4: break
        if low==first[i] and high==last[i]:
            a=high-_HALF_WIDTH; z=low+_HALF_WIDTH
            center=min(max(p,a),z) if a<=z else p
        elif low==first[i]: center=high-_HALF_WIDTH
        elif high==last[i]: center=low+_HALF_WIDTH
        else: center=(low+high)*.5
        if centers and abs(center-p)>.65: break
        p=center; centers.append(center)
    return _DISTANCES[:len(centers)],np.asarray(centers)
