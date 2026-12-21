
"""The room's splat cut into things that can move. Arrays on the GPU; every Gaussian has an owner (0: the room)."""
import numpy as np, json, glob, math, torch, cv2
from gsplat import rasterization
try: from gsplat.cuda._wrapper import spherical_harmonics
except Exception: spherical_harmonics=None
D='cuda'; TOP=.7359; TOPIDX=(0,0)
NAMES=['room','thermos','basket','bottle_1','bottle_2','bottle_3','bottle_4','screwdriver','glue','cable']
BOT=[(.002,.580),(-.077,.563),(-.130,.628),(-.178,.558)]
def hdr(p):
    f=open(p,'rb'); n=0; props=[]
    while True:
        l=f.readline().decode().strip()
        if l.startswith('element vertex'): n=int(l.split()[-1])
        if l.startswith('property'): props.append(l.split()[-1])
        if l=='end_header': return n,np.dtype([(k,'<f4') for k in props]),f.tell()
def retop(g,own,patch,step=.002,hx=.399,hy=.696):
    """The table's top inside |x|<hx, |y|<hy as a grid of flat Gaussians every step, coloured from a top-down render."""
    P=g[:,:3]; h=P[:,2]-TOP; top=(own==0)&(abs(P[:,0])<hx)&(abs(P[:,1])<hy)&(h>-.02)&(h<.015)&(g[:,51]>-10)
    t=lambda a:torch.tensor(a,device=D,dtype=torch.float32); G=t(g[top]); Z=10.; f=Z/step; W,H=int(round(2*hx/step)),int(round(2*hy/step))
    T=torch.eye(4,device=D); T[:3,:3]=torch.diag(t([1.,-1.,-1.])); T[2,3]=TOP+Z  # above the centre, looking down; image x: +x, image y: -y
    K=t([[f,0,W/2],[0,f,H/2],[0,0,1]]); sh=torch.cat([G[:,3:6][:,None],G[:,6:51].reshape(-1,3,15).transpose(1,2)],1)
    # each Gaussian's colour seen from above, as the video saw the top: the median over straight down and 35 deg tilted
    # towards each side (the colour without its view-dependent part is greyer than any view of it)
    c,s_=math.cos(math.radians(35)),math.sin(math.radians(35))
    V=[(0,0,-1)]+[(s_*a,s_*b,-c) for a,b in ((1,0),(-1,0),(0,1),(0,-1))]
    rgb=torch.stack([(spherical_harmonics(3,t(v).expand(len(G),3).contiguous(),sh)+.5).clamp(0,1) for v in V]).median(0).values
    out,a,_=rasterization(G[:,:3],torch.nn.functional.normalize(G[:,55:59],dim=1),torch.exp(G[:,52:55]),torch.sigmoid(G[:,51]),rgb,torch.linalg.inv(T)[None],K[None],W,H,near_plane=1.,packed=True)
    a=a[0,...,0].cpu().numpy(); im=out[0].cpu().numpy()/np.maximum(a,1e-6)[...,None]; hole=(a<.5).astype(np.uint8)
    im=cv2.inpaint((np.clip(im,0,1)*255).astype(np.uint8),hole,5,cv2.INPAINT_TELEA).astype(np.float32)/255
    print('table top: %d Gaussians replaced by a %dx%d grid, %.1f %% inpainted'%(top.sum(),W,H,100*hole.mean()))
    import os
    if os.environ.get('RETOP_DUMP'): cv2.imwrite(os.environ['RETOP_DUMP'],cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
    u,v=np.meshgrid(np.arange(W),np.arange(H)); x=(u+.5-W/2)*step; y=-(v+.5-H/2)*step
    # the top is one plain material: away from the tape its colour is the render's smooth trend (a quadratic in x and y
    # per channel, fitted twice without the outliers), which drops the blotches the splat's top carries
    dark=(im.mean(2)<.45).astype(np.uint8); nc,lab,st,_=cv2.connectedComponentsWithStats(dark)
    dark=np.isin(lab,1+np.flatnonzero(st[1:,cv2.CC_STAT_AREA]>=60)).astype(np.uint8)  # the tape; not the specks left by the things
    tape=cv2.dilate(dark,np.ones((5,5),np.uint8))>0
    X=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1); keep=~tape
    for _ in range(2):
        coef=np.linalg.lstsq(X[keep],im[keep],rcond=None)[0]; base=X@coef; r=np.abs(im-base).max(2); keep=~tape&(r<2.5*np.median(r[~tape])+.01)
    wt=cv2.GaussianBlur(tape.astype(np.float32),(0,0),1.)[...,None]; im=np.clip(wt*im+(1-wt)*base,0,1).astype(np.float32)
    if os.environ.get('RETOP_DUMP'): cv2.imwrite(os.environ['RETOP_DUMP'].replace('.png','_plain.png'),cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
    q=np.zeros((W*H,59),np.float32); q[:,0]=x.ravel(); q[:,1]=y.ravel(); q[:,2]=TOP-.0005; q[:,3:6]=(im.reshape(-1,3)-.5)/.28209
    q[:,51]=6; q[:,52:54]=np.log(.75*step); q[:,54]=np.log(.0003); q[:,55]=1
    g=g.copy(); g[top,51]=-20; global TOPIDX; TOPIDX=(len(g),len(g)+len(q))
    return np.concatenate([g,q]),np.concatenate([own,np.zeros(len(q),own.dtype)]),np.concatenate([patch,np.zeros(len(q),bool)])
def seg_dist(P,a,b):
    a,b=np.array(a),np.array(b); d=b-a; t=np.clip(((P-a)@d)/(d@d),0,1); return np.linalg.norm(P-a-t[:,None]*d,axis=1)
def in_poly(P,poly):
    poly=np.asarray(poly,np.float32); return np.array(cv2.convexHull(poly)).reshape(-1,2), None
def build():
    p=sorted(glob.glob('/room30k/gsplat/ply/*.ply'))[-1]; n,dt,off=hdr(p); g=np.fromfile(p,dtype=dt,count=n,offset=off).view('<f4').reshape(n,59).copy()
    P=g[:,:3]; op=1/(1+np.exp(-g[:,51])); C=.5+.28209*g[:,3:6]; lum=C.mean(1); chroma=C.max(1)-C.min(1); S=np.exp(g[:,52:55]); h=P[:,2]-TOP
    white=(lum>.55)&(chroma<.12); own=np.zeros(n,np.int32); near=(abs(P[:,0])<.5)&(abs(P[:,1])<.75)&(h>-.03)&(h<.5)
    Q=P[:,:2]
    # the basket: its own footprint at each height, from a convex hull of its orange points
    org=near&(C[:,0]-C[:,2]>.25)&(h>.01)&(h<.24)&(abs(Q[:,1]+.116)<.19)&(abs(Q[:,0]+.066)<.25)&(op>.3)
    hull=cv2.convexHull(Q[org].astype(np.float32)).reshape(-1,2); c=hull.mean(0); hull=c+(hull-c)*1.03
    ins=np.zeros(n,bool); k=np.flatnonzero(near)
    e=np.roll(hull,-1,0)-hull; nrm=np.stack([-e[:,1],e[:,0]],1); nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)
    if ((c-hull[0])@nrm[0])<0: nrm=-nrm
    ins[k]=(((Q[k][:,None]-hull[None])*nrm[None]).sum(-1)>0).all(1)
    # and 5 cm round it: the table's shadowed patch under and beside the basket showed wherever the basket was moved
    insx=np.zeros(n,bool); insx[k]=(((Q[k][:,None]-hull[None])*nrm[None]).sum(-1)>-.05).all(1)
    own[ins&((h>.006)|((h>-.02)&(C[:,0]-C[:,2]>.12)))&(h<.26)]=2
    for i,(x,y) in enumerate(BOT):
        r=np.hypot(Q[:,0]-x,Q[:,1]-y); d=np.min([np.hypot(Q[:,0]-a,Q[:,1]-b) for a,b in BOT],0)
        own[near&(r<.047)&(r<=d)&((h>.004)|((h>-.02)&~white))&(h<.36)]=3+i
    for i,(a,b,w) in enumerate([((.065,.235),(-.18,.180),.017),((.055,.376),(.125,.456),.02),((-.32,.253),(-.308,.468),.012)]):
        own[near&(seg_dist(Q,a,b)<w)&(h<.04)&((h>.004)|~white)&(h>-.012)]=7+i
    # haze that went with the things, and everything the table had under them
    big=S.max(1)>.03; dirt=(own==2)&(h<.035)&~((C[:,0]-C[:,2]>.3)|((lum<.2)&(h>.02))); tail=np.zeros(n,bool); prof=lambda z:np.interp(z,[0,.008,.15,.19,.235,.30],[.036,.0395,.0395,.032,.0175,.0165])
    for i,(x,y) in enumerate(BOT): tail|=(own==3+i)&((np.hypot(Q[:,0]-x,Q[:,1]-y)>prof(h)+.004)|(S.max(1)>.014)|((h<.006)&white)|(h<-.001))
    own_bad=tail|dirt|((own>2)&(big|(op<.02)))|((own==2)&(S.max(1)>.06))
    low=h<.045; fo=near&(own==2)&low&(C[:,0]-C[:,2]>.3)&(op>.3); fh=cv2.convexHull(Q[fo].astype(np.float32)).reshape(-1,2); fe=np.roll(fh,-1,0)-fh; fn=np.stack([-fe[:,1],fe[:,0]],1); fn/=np.linalg.norm(fn,axis=1,keepdims=True)
    if ((fh.mean(0)-fh[0])@fn[0])<0: fn=-fn
    own_bad|=(own==2)&((h<.001)|((h<.03)&~(((Q[:,None]-fh[None])*fn[None]).sum(-1)>-.004).all(1)))
    slab=(abs(Q[:,0])<.40)&(abs(Q[:,1])<.695)&(h>-.12)&(h<.02)&(own==0); gone=np.zeros(n,bool); ks=np.flatnonzero(slab)
    infoot=(((Q[ks][:,None]-fh[None])*fn[None]).sum(-1)>-.006).all(1); tape=(lum[ks]<.35)&(chroma[ks]<.12)&(Q[ks,0]<-.2); gone[ks]=infoot|((ins[ks]|insx[ks])&~tape)
    gone|=(own==0)&(abs(Q[:,0])<.39)&(abs(Q[:,1])<.685)&(h>.006)&(h<.40)  # nothing else stands on the table: haze
    for x,y in BOT: gone|=slab&(np.hypot(Q[:,0]-x,Q[:,1]-y)<.05)
    gone|=near&(own==0)&(np.hypot(Q[:,0]+.117,Q[:,1]+.523)<.062)&(h>-.12)
    for a,b,w in [((.065,.235),(-.18,.180),.016),((.055,.376),(.125,.456),.02),((-.32,.253),(-.308,.468),.011)]: gone|=slab&(seg_dist(Q,a,b)<w)
    q=g[:,55:59]/np.linalg.norm(g[:,55:59],axis=1,keepdims=True); w_,x_,y_,z_=q.T; tall=np.sqrt((2*(x_*z_-w_*y_)*S[:,0])**2+(2*(y_*z_+w_*x_)*S[:,1])**2+((1-2*(x_*x_+y_*y_))*S[:,2])**2)
    ring=np.min([np.hypot(Q[:,0]-x,Q[:,1]-y) for x,y in BOT+[(-.117,-.523)]],0)<.11; gone|=near&(own==0)&ring&(abs(h)<.06)&((chroma>.05)|(lum<.6)|(tall>.004)|(h>.003))&~((lum<.3)&(chroma<.1)&(Q[:,0]<-.24))
    flat=(own==0)&~gone&(abs(Q[:,0])<.395)&(abs(Q[:,1])<.69)&(h>-.04)&(h<.03)&(lum>.4); g[flat,2]=np.minimum(g[flat,2],TOP-1.3*tall[flat]+.001)
    g[gone|own_bad,51]=-20; print('dropped',gone.sum(),own_bad.sum()); white&=~gone; op=1/(1+np.exp(-g[:,51]))
    # the table again under what moves
    surf=near&(own==0)&white&(abs(h)<.012)&(op>.3)&(S.max(1)<.08)
    def cell(mask_fn,lo,hi):
        s=.004; X,Y=np.meshgrid(np.arange(lo[0],hi[0],s),np.arange(lo[1],hi[1],s)); G=np.stack([X.ravel(),Y.ravel()],1); return G[mask_fn(G)]
    G=[cell(lambda G:(((G[:,None]-hull[None])*nrm[None]).sum(-1)>-.05).all(1),hull.min(0)-.05,hull.max(0)+.05)]
    for x,y in BOT+[(-.117,-.523)]: G.append(cell(lambda G:np.hypot(G[:,0]-x,G[:,1]-y)<.10,(x-.105,y-.105),(x+.105,y+.105)))
    for a,b,w in [((.065,.235),(-.18,.180),.017),((.055,.376),(.125,.456),.021),((-.32,.253),(-.308,.468),.012)]:
        lo,hi=np.minimum(a,b)-.02,np.maximum(a,b)+.02; G.append(cell(lambda G:seg_dist(G,a,b)<w,lo,hi))
    G=[q[(abs(q[:,0])<.395)&(abs(q[:,1])<.692)] for q in G]
    G=np.concatenate(G); from scipy.spatial import cKDTree
    t=cKDTree(Q[surf]); d,j=t.query(G,k=80); w=1/(d+.015)**2*op[surf][j]; col=(C[surf][j]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
    f=np.zeros((len(G),59),np.float32); f[:,:2]=G; f[:,2]=TOP-.0035; f[:,3:6]=(col-.5)/.28209; f[:,51]=5; f[:,52:54]=np.log(.0034); f[:,54]=np.log(.0004); f[:,55]=1
    print('fill',len(f)); g=np.concatenate([g,f]); own=np.concatenate([own,np.zeros(len(f),np.int32)]); patch=np.concatenate([np.zeros(n,bool),np.ones(len(f),bool)])
    # the table's top, again: from the robot's head the view grazes it, from where the video never looked, and there the
    # view-dependent colour of its flat Gaussians turns grey and what lies under them shows through (grey stains the
    # table does not have). It is drawn instead as one opaque layer of small flat Gaussians, coloured from the room seen
    # from above (as the video saw the top)
    g,own,patch=retop(g,own,patch)
    # the thermos, from its textured mesh
    import trimesh
    # thermos_bake.py's samples of it, coloured from the video frames, with how each height shines with the view
    # (spherical harmonics of degree 1-2, the same on r, g and b); without them, the mesh's own texture
    import os; tp=os.path.join(os.path.dirname(os.path.abspath(__file__)),'assets','thermos_points.npz')
    at=np.array(json.load(open('/viz/prop.json'))['position_m'])
    sp=os.path.join(os.path.dirname(tp),'thermos_splat.npz')  # object_splat.py: its own splat, trained on the video
    if os.path.exists(sp):
        z=np.load(sp); m=len(z['means']); shv=None; print('thermos: trained splat',sp,'held-out PSNR',z['psnr_test'])
    elif os.path.exists(tp):
        z=np.load(tp); pts,N,tc=z['pts'].astype(np.float64),z['normals'].astype(np.float64),z['rgb']; m=len(pts); shv=z['sh']; print('thermos: baked',tp)
    else:
        tm=trimesh.load('/viz/thermos.glb',force='mesh',process=False); m=140000; pts,fi=trimesh.sample.sample_surface(tm,m,seed=0)
        bary=trimesh.triangles.points_to_barycentric(tm.triangles[fi],pts); uv=(tm.visual.uv[tm.faces[fi]]*bary[...,None]).sum(1); im=np.asarray(tm.visual.material.baseColorTexture.convert('RGB'),np.float32)/255
        H,W=im.shape[:2]; tc=im[np.clip(((1-uv[:,1])*H).astype(int),0,H-1),np.clip((uv[:,0]*W).astype(int),0,W-1)]; N=tm.face_normals[fi]; shv=None; print('thermos: mesh texture')
    f=np.zeros((m,59),np.float32)
    if os.path.exists(sp):  # already where the thermos was filmed (room frame); gsplat's channel-major SH layout
        f[:,:3]=z['means']; f[:,3:6]=z['sh0']; f[:,6:51]=z['shN'].transpose(0,2,1).reshape(m,45); f[:,51]=z['opacities']; f[:,52:55]=z['scales']; f[:,55:59]=z['quats']
    else:
        f[:,:3]=pts+at; f[:,3:6]=(tc-.5)/.28209; f[:,51]=5; f[:,52:54]=np.log(.0011); f[:,54]=np.log(.0002)
        if shv is not None:
            for c in range(3): f[:,6+15*c:6+15*c+8]=shv
        q=np.zeros((m,4)); q[:,0]=1+N[:,2]; q[:,1]=-N[:,1]; q[:,2]=N[:,0]; bad=q[:,0]<1e-5; q[bad]=[0,1,0,0]; f[:,55:]=q/np.linalg.norm(q,axis=1,keepdims=True)
    g=np.concatenate([g,f]); own=np.concatenate([own,np.ones(m,np.int32)]); patch=np.concatenate([patch,np.zeros(m,bool)])
    # what is left of the real thermos' volume in the splat (train_masked.py saw nothing there)
    r=np.hypot(g[:,0]-at[0],g[:,1]-at[1]); left=(own==0)&(r<.055)&(g[:,2]>TOP+.004)&(g[:,2]<TOP+.3); g[left,51]=-20
    # the bottles' unseen halves: the seen half turned by 180 degrees
    az=np.zeros(len(g),np.float32); add=[g]; ao=[own]; aa=[az]
    for i,(x,y) in enumerate(BOT):
        k=np.flatnonzero((own==3+i)&(g[:,51]>-1)); a=np.arctan2(g[k,1]-y,g[k,0]-x); z=g[k,2]-TOP; w=(1/(1+np.exp(-g[k,51])))*np.exp(g[k,52:55]).max(1)**2*((z<.16)); c=np.linspace(-np.pi,np.pi,73)[:-1]; cnt=np.histogram(a,bins=72,range=(-np.pi,np.pi),weights=np.minimum(w,np.percentile(w,95)))[0]
        best=max(range(72),key=lambda m:np.sort(np.roll(cnt,-m)[:36])[:12].sum()); a0=-np.pi+best*2*np.pi/72; inh=((a-a0)%(2*np.pi))<np.pi; print('bottle',i+1,'seen half from',round(np.degrees(a0)),'deg',cnt.round(3).tolist()[::6]); g[k[~inh],51]=-20; b=g[k[inh]].copy(); b[:,0]=2*x-b[:,0]; b[:,1]=2*y-b[:,1]; q=b[:,55:59].copy(); b[:,55]=-q[:,3]; b[:,56]=-q[:,2]; b[:,57]=q[:,1]; b[:,58]=q[:,0]
        add.append(b); ao.append(np.full(len(b),3+i)); aa.append(np.full(len(b),1,np.float32))
    g=np.concatenate(add); own=np.concatenate(ao); az=np.concatenate(aa); patch=np.concatenate([patch,np.zeros(len(g)-len(patch),bool)]); global AZ; AZ=az
    for i,nm in enumerate(NAMES): print(nm,(own==i).sum(), np.round(g[own==i][:,:3].mean(0),3))
    return g,own,patch,hull
class Scene:
    def __init__(s):
        g,own,patch,hull=build(); t=lambda a:torch.tensor(a,device=D,dtype=torch.float32)
        s.P,s.op,s.S=t(g[:,:3]),torch.sigmoid(t(g[:,51])),torch.exp(t(g[:,52:55])); s.q=torch.nn.functional.normalize(t(g[:,55:59]),dim=1)
        s.sh=torch.cat([t(g[:,3:6])[:,None],t(g[:,6:51]).reshape(-1,3,15).transpose(1,2)],1); s.own=torch.tensor(own,device=D,dtype=torch.long); s.patch=torch.tensor(patch,device=D); s.hull=hull; s.n=len(g); s.az=torch.tensor(AZ>0,device=D)
        s.istop=torch.zeros(s.n,dtype=torch.bool,device=D); s.istop[TOPIDX[0]:TOPIDX[1]]=True  # retop's grid
        s.c0=torch.stack([s.P[s.own==i].mean(0) if i else torch.zeros(3,device=D) for i in range(len(NAMES))])
        # contact shadows: the table's surface Gaussians, and each thing's lowest centimetre and a half (its footprint)
        h=s.P[:,2]-TOP; s.tbl=torch.nonzero((s.own==0)&(h.abs()<.012)&(s.P[:,0].abs()<.41)&(s.P[:,1].abs()<.71)).squeeze(1); s.foot={}
        gen=torch.Generator(device=D).manual_seed(0)
        for i in range(1,len(NAMES)):
            k=torch.nonzero((s.own==i)&(s.op>.3)).squeeze(1)
            if len(k)==0: continue
            z=s.P[k,2]; low=k[z<torch.quantile(z,.005)+.015]
            s.foot[i]=s.P[low[torch.randperm(len(low),generator=gen,device=D)[:600]]]
    def sh_rgb(s,dirs,sh=None):
        return (spherical_harmonics(3,dirs,s.sh if sh is None else sh)+.5).clamp(0,1)
    def thing_rgb(s,i,R,t,eye):
        """Thing i's view-dependent colour seen from eye with the thing at its pose (R, t): its own frame's directions."""
        k=s.own==i; d=s.P[k]+(R[i].T@(t[i]-eye)); return s.sh_rgb(torch.nn.functional.normalize(d,dim=1),s.sh[k])
    def shadow(s,R,t,hide):
        """How much light reaches each table Gaussian (s.tbl) past the things' footprints: a soft contact shadow that
        fades as the thing is lifted."""
        shade=torch.ones(len(s.tbl),device=D); Q=s.P[s.tbl,:2]
        for i,F in s.foot.items():
            if i in hide: continue
            Fw=F@R[i].T+t[i]; zf=float(Fw[:,2].min())-TOP
            if zf>.12: continue
            lo,hi=Fw[:,:2].min(0).values-.06,Fw[:,:2].max(0).values+.06; k=torch.nonzero(((Q>=lo)&(Q<=hi)).all(1)).squeeze(1)
            if len(k)==0: continue
            near=torch.cdist(Q[k],Fw[:,:2]).min(1).values
            shade[k]=shade[k]*(1-.5*torch.exp(-(near/.016)**2)*math.exp(-max(zf,0.)/.035))
        return shade
    def table_depth(s,T_wc,K,W,H,rays=None):
        """The camera depth at which each pixel's ray meets the table's top (inf where it misses the table); rays [H,W,3]
        (camera frame, z = 1) for a camera other than a pinhole."""
        if rays is None:
            v,u=torch.meshgrid(torch.arange(H,device=D,dtype=torch.float32)+.5,torch.arange(W,device=D,dtype=torch.float32)+.5,indexing='ij')
            rays=torch.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],torch.ones_like(u)],-1)
        d=rays@T_wc[:3,:3].T; e=T_wc[:3,3]
        z=(TOP-e[2])/torch.where(d[...,2].abs()>1e-6,d[...,2],torch.full_like(d[...,2],-1e-6)); p=e[:2]+z[...,None]*d[...,:2]
        hit=(z>0)&(p[...,0].abs()<.40)&(p[...,1].abs()<.695)
        return torch.where(hit,z,torch.full_like(z,float('inf')))
    def render(s,T_wc,K,W,H,R=None,t=None,hide=(),rgb=None,bg=(0,0,0),scale=1.,op=None,extra=None,mode='RGB+ED',layered=True,cam='pinhole',rays=None,paint=None):
        """R [10,3,3], t [10,3]: every thing's pose, p -> R p + t (None: where it stood). cam: gsplat's camera model
        ('pinhole' or 'fisheye', equidistant), rays: its pixels' rays for the table's hit test (table_depth).
        layered: the room and the things (with extra, the robot) are rasterized apart and put together by depth, so that
        the table's big flat Gaussians, sorted by their centres, cannot veil the foot of a thing standing on them; the
        table also gets the things' contact shadows."""
        P,q=s.P,s.q; eye=T_wc[:3,3]
        if R is not None:
            Ro=R[s.own]; P=torch.einsum('nij,nj->ni',Ro,P)+t[s.own]; q=qmul(mat2q(R)[s.own],q); dirs=torch.einsum('nji,nj->ni',Ro,P-eye)
        else: dirs=P-eye
        dirs=torch.where(s.az[:,None],dirs*torch.tensor([-1.,-1.,1.],device=D),dirs)
        if rgb is None: rgb=s.sh_rgb(torch.nn.functional.normalize(dirs,dim=1))
        if paint:  # thing i -> (r, g, b): repainted in that colour, its own light and shade kept (ood.py's stand-ins)
            rgb=rgb.clone()
            for i,c in paint.items():
                k=s.own==i; L=rgb[k].mean(1,keepdim=True); ref=L[s.op[k]>.3].median().clamp(min=1e-3)
                rgb[k]=(torch.tensor(c,device=D,dtype=torch.float32)*(L/ref)).clamp(0,1)
        o=s.op if op is None else op
        for i in hide: o=torch.where(s.own==i,torch.zeros_like(o),o)
        S=s.S*scale
        bgt=torch.tensor(bg,device=D,dtype=torch.float32); vm=torch.linalg.inv(T_wc)[None]
        if not layered:
            if extra is not None: P,q,S,o,rgb=[torch.cat([a,b]) for a,b in zip((P,q,S,o,rgb),extra)]
            out,a,_=rasterization(P,q,S,o,rgb,vm,K[None],W,H,render_mode=mode,near_plane=.05,packed=cam=='pinhole',backgrounds=None,camera_model=cam)
            im=out[0,...,:3]+(1-a[0])*bgt; return im.clamp(0,1),(out[0,...,3] if out.shape[-1]>3 else None),a[0,...,0]
        if R is not None:
            rgb=rgb.clone(); rgb[s.tbl]=rgb[s.tbl]*s.shadow(R,t,hide)[:,None]
        room=(s.own==0)&(o>0)&~s.istop; thing=(s.own!=0)&(o>0); top=s.istop&(o>0)
        layers=[]
        for sel,ex in ((room,None),(thing,extra),(top,None)):
            Pl,ql,Sl,ol,cl=P[sel],q[sel],S[sel],o[sel],rgb[sel]
            if ex is not None: Pl,ql,Sl,ol,cl=[torch.cat([a,b]) for a,b in zip((Pl,ql,Sl,ol,cl),ex)]
            if len(Pl)==0: layers.append((torch.zeros(H,W,3,device=D),torch.full((H,W),1e9,device=D),torch.zeros(H,W,device=D))); continue
            out,a,_=rasterization(Pl,ql,Sl,ol,cl,vm,K[None],W,H,render_mode='RGB+ED',near_plane=.05,packed=cam=='pinhole',backgrounds=None,camera_model=cam)
            layers.append((out[0,...,:3],out[0,...,3],a[0,...,0]))
        (cA,dA,aA),(cB,dB,aB),(cT,dTl,aT)=layers
        # the table's top is rasterized on its own and covers the room wherever the ray meets it: the room's big
        # Gaussians under and beside the top, sorted by their centres, are drawn over it from the robot's grazing view
        # (grey veils), and nothing of the room stands on the table
        dT=s.table_depth(T_wc,K,W,H,rays); hit=torch.isfinite(dT)&(aT>.5)
        cA=torch.where(hit[...,None],cT,cA); dA=torch.where(hit,dTl,dA); aA=torch.where(hit,aT,aA)
        # a thing counts as in front up to 5 cm behind the room's expected depth: that depth is pulled towards the camera
        # by the table's wide Gaussians (centred nearer than where the ray meets the table) and the haze over it, and
        # nothing stands that close behind a room surface (everything is on the table, in front of the wall). From the
        # OAK's upright head the view grazes the table and the pull is over 10 cm: the basket's floor and inner walls and
        # the thermos' foot sank into the table. Nothing of the room stands on the table, so whatever of a thing is
        # nearer than where the ray meets the table's top is in front.
        front=((dB<dA+.05)|(aA<.05)|(torch.isfinite(dT)&(dB<dT+.005)))&(aB>1e-4)
        im=torch.where(front[...,None],cB+(1-aB)[...,None]*cA,cA+(1-aA)[...,None]*cB)
        a=1-(1-aA)*(1-aB); im=im+(1-a)[...,None]*bgt
        return im.clamp(0,1),(torch.where(front,dB,dA) if 'D' in mode else None),a
def qmul(a,b):
    w,x,y,z=a.unbind(-1); W,X,Y,Z=b.unbind(-1); return torch.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],-1)
def mat2q(R):
    from scipy.spatial.transform import Rotation as Ro
    q=Ro.from_matrix(R.double().cpu().numpy()).as_quat(); return torch.tensor(q[:,[3,0,1,2]],device=R.device,dtype=torch.float32)
def look(eye,tgt,up=(0,0,1)):
    e,g=np.array(eye,float),np.array(tgt,float); z=(g-e)/np.linalg.norm(g-e); x=np.cross(z,up); x/=np.linalg.norm(x); T=np.eye(4); T[:3,:3]=np.column_stack([x,np.cross(z,x),z]); T[:3,3]=e; return torch.tensor(T,device=D,dtype=torch.float32)
def cam(W,H,fov=62): f=W/2/math.tan(math.radians(fov/2)); return torch.tensor([[f,0,W/2],[0,f,H/2],[0,0,1]],device=D,dtype=torch.float32)
def np8(im): return (im*255).byte().cpu().numpy()
