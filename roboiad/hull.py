import math
import numpy as np
from PIL import Image

def K_of(ax,ay,W,H):
    return np.array([[W/(2*math.tan(ax/2)),0,W/2],[0,H/(2*math.tan(ay/2)),H/2],[0,0,1]])

def lookat_point(cams):
    # least-squares closest point to all optical-axis rays (camera center + viewing dir)
    A=np.zeros((3,3)); b=np.zeros(3)
    for c in cams:
        R,t=c["w2c"][:3,:3],c["w2c"][:3,3]; C=-R.T@t; d=R.T@np.array([0,0,1.])  # OpenCV +z forward
        P=np.eye(3)-np.outer(d,d); A+=P; b+=P@C
    return np.linalg.solve(A,b)

def visual_hull(cams, n1=64, n2=128, hit_frac=0.92):
    data=[]
    for c in cams:
        img=np.asarray(Image.open(c["p"]).convert("RGB")); H,W=img.shape[:2]
        m=(np.asarray(Image.open(c["mask"]).convert("L"))>0) if "mask" in c else (255-img.astype(np.int16)).sum(2)>42
        data.append((c,img,m,np.asarray(c["K"],np.float64),W,H))
    ctr=lookat_point(cams)
    Cs=np.stack([-c["w2c"][:3,:3].T@c["w2c"][:3,3] for c in cams])
    r=0.35*np.linalg.norm(Cs-ctr,axis=1).mean()
    def carve(lo,hi,n):
        gs=np.stack(np.meshgrid(*[np.linspace(lo[i],hi[i],n) for i in range(3)],indexing="ij"),-1).reshape(-1,3)
        keep=np.zeros(len(gs)); cols=np.zeros((len(gs),3)); seen=np.zeros(len(gs))
        for c,img,m,K,W,H in data:
            pc=(c["w2c"][:3,:3]@gs.T+c["w2c"][:3,3:4]).T
            z=pc[:,2]; uv=(K@pc.T).T; u=uv[:,0]/np.maximum(z,1e-6); v=uv[:,1]/np.maximum(z,1e-6)
            ok=(z>0.05)&(u>=0)&(u<W)&(v>=0)&(v<H)
            ui=np.clip(u.astype(int),0,W-1); vi=np.clip(v.astype(int),0,H-1)
            inm=ok&m[vi,ui]
            keep+=inm; seen+=ok
            cols[inm]+=img[vi[inm],ui[inm]]/255.0
        frac=keep/np.maximum(seen,1)
        sel=(frac>=hit_frac)&(seen>=len(data)*0.8)
        return gs[sel], cols[sel]/np.maximum(keep[sel,None],1)
    lo,hi=ctr-r,ctr+r
    pts,_=carve(lo,hi,n1)
    if len(pts)<50: raise RuntimeError(f"hull empty ({len(pts)}) — check masks/poses")
    lo2,hi2=pts.min(0)-0.05*r,pts.max(0)+0.05*r
    pts,cols=carve(lo2,hi2,n2)
    # Preserve the carving sampler used by the matched comparison; main()
    # applies its final 30k budget as a second deterministic sampling step.
    if len(pts)>40000:
        idx=np.random.RandomState(0).choice(len(pts),40000,replace=False); pts,cols=pts[idx],cols[idx]
    return pts,cols

def save_ply(path,pts,cols):
    from plyfile import PlyData, PlyElement
    v=np.zeros(len(pts),dtype=[("x","f4"),("y","f4"),("z","f4"),("red","u1"),("green","u1"),("blue","u1")])
    v["x"],v["y"],v["z"]=pts.T.astype(np.float32)
    c=(np.clip(cols,0,1)*255).astype(np.uint8); v["red"],v["green"],v["blue"]=c.T
    PlyData([PlyElement.describe(v,"vertex")]).write(path)
