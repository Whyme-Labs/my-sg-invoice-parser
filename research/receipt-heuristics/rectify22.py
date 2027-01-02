"""Conservative blind paper geometry with explicit output-to-source mapping."""
import math, numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageOps
def project(T,xy):
    z=np.asarray(T,dtype=float)@np.array([xy[0],xy[1],1.])
    if abs(z[2])<1e-10:raise ValueError('point at infinity')
    return z[:2]/z[2]
def homography(dst,src):
    rows=[];rhs=[]
    for (x,y),(u,v) in zip(dst,src):
        rows += [[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]];rhs += [u,v]
    z=np.linalg.solve(np.asarray(rows,float),np.asarray(rhs,float))
    return np.r_[z,1.].reshape(3,3)
def warp(im,T,size):
    v=np.asarray(T,float).reshape(-1);assert abs(v[8])>1e-10
    return im.transform(tuple(map(int,size)),Image.Transform.PERSPECTIVE,tuple(v[:8]/v[8]),Image.Resampling.BICUBIC,fillcolor=(255,255,255))
def poly_area(q):
    a=np.asarray(q,float);return abs(np.dot(a[:,0],np.roll(a[:,1],-1))-np.dot(a[:,1],np.roll(a[:,0],-1)))/2
def intersect_lines(a,b):
    # x=a0*y+a1, y=b0*x+b1
    den=1-a[0]*b[0]
    if abs(den)<.1:raise ValueError('parallel')
    y=(b[0]*a[1]+b[1])/den
    return np.array([a[0]*y+a[1],y])
def fit_line(x,y):
    p=np.polyfit(x,y,1);res=abs(y-np.polyval(p,x));cut=max(2,np.quantile(res,.75))
    ok=res<=cut
    if sum(ok)>=8:p=np.polyfit(x[ok],y[ok],1)
    return p
def paper_quad(im):
    w,h=im.size;r=min(1.,600/max(w,h));p=ImageOps.grayscale(im).resize((max(1,round(w*r)),max(1,round(h*r))),Image.Resampling.BILINEAR)
    g=ndi.gaussian_filter(np.asarray(p,dtype=float),1.5);lo,hi=np.quantile(g,[.20,.80])
    if hi-lo<35:return None,'contrast_low'
    b=g>(lo+.48*(hi-lo));b=ndi.binary_closing(b,iterations=3);b=ndi.binary_fill_holes(b)
    lab,n=ndi.label(b)
    if not n:return None,'no_component'
    counts=np.bincount(lab.ravel());counts[0]=0;region=lab==counts.argmax();frac=region.mean()
    if not .35<=frac<=.92:return None,'component_area'
    yy,xx=np.nonzero(region);y0,y1=yy.min(),yy.max();x0,x1=xx.min(),xx.max()
    # Avoid clipped page when boundary coincides with image edges.
    if y0<=3 or x0<=3 or y1>=p.height-4 or x1>=p.width-4:return None,'edge_clipped'
    if y1-y0<.45*p.height or x1-x0<.35*p.width:return None,'shape'
    ys=np.arange(round(y0+(y1-y0)*.22),round(y0+(y1-y0)*.78))
    xs=np.arange(round(x0+(x1-x0)*.22),round(x0+(x1-x0)*.78))
    try:
        le=fit_line(ys,np.array([np.flatnonzero(region[y])[0] for y in ys]))
        ri=fit_line(ys,np.array([np.flatnonzero(region[y])[-1] for y in ys]))
        top=fit_line(xs,np.array([np.flatnonzero(region[:,x])[0] for x in xs]))
        bot=fit_line(xs,np.array([np.flatnonzero(region[:,x])[-1] for x in xs]))
        quad=np.array([intersect_lines(le,top),intersect_lines(ri,top),intersect_lines(ri,bot),intersect_lines(le,bot)])
    except (ValueError,IndexError,np.linalg.LinAlgError):return None,'fit_failure'
    if not np.isfinite(quad).all() or quad[:,0].min()<1 or quad[:,1].min()<1 or quad[:,0].max()>p.width-1 or quad[:,1].max()>p.height-1:return None,'corners_oob'
    if not .32<=poly_area(quad)/(p.width*p.height)<=.95:return None,'quad_area'
    edges=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1);ww=(edges[0]+edges[2])/2;hh=(edges[1]+edges[3])/2
    if not .15<=ww/max(1,hh)<=1.65:return None,'aspect'
    # Only rectify meaningful perspective or axis skew, not an already rectangular crop.
    tilt=max(abs(le[0]),abs(ri[0]),abs(top[0]),abs(bot[0]))
    stretch=max(edges[0]/max(1,edges[2]),edges[2]/max(1,edges[0]),edges[1]/max(1,edges[3]),edges[3]/max(1,edges[1]))
    if tilt<.055 and stretch<1.10:return None,'near_rectangular'
    q=quad/np.array([p.width/w,p.height/h])
    return q,'accepted'
def image_deskew(im):
    w,h=im.size;r=min(1.,550/max(w,h));small=ImageOps.grayscale(im).resize((max(1,round(w*r)),max(1,round(h*r))),Image.Resampling.BILINEAR)
    g=np.asarray(small,dtype=float);local=ndi.uniform_filter(g,size=25);mask=(local-g>18)&(g<220)
    # Exclude border shadows/long lines; remove large components.
    mask[:3]=False;mask[-3:]=False;mask[:,:3]=False;mask[:,-3:]=False
    lab,n=ndi.label(mask);sizes=np.bincount(lab.ravel());sizes[0]=0
    keep=(sizes>=2)&(sizes<=max(20,.003*mask.size));mask=keep[lab]
    if mask.sum()<100:return 0.,0.,'low_ink'
    def score(angle):
        z=ndi.rotate(mask.astype(np.float32),angle,reshape=True,order=0,mode='constant',cval=0);s=z.sum(axis=1)
        return float((s@s)/max(1,s.sum()**2))
    coarse={float(a):score(a) for a in range(-12,13,2)}
    a=max(coarse,key=lambda a:(coarse[a],-abs(a)))
    if abs(a)>=12:return 0.,0.,'outside_range'
    fine={round(a+i*.5,2):score(a+i*.5) for i in range(-3,4)}
    a=max(fine,key=lambda a:(fine[a],-abs(a)));gain=fine[a]/max(1e-12,coarse[0.])-1
    if abs(a)<1 or gain<.075:return 0.,gain,'weak_angle'
    return a,gain,'accepted'
def rotation_map(w,h,deg):
    # Output->input inverse. Visual positive angle rotates source CCW.
    t=math.radians(deg);c=math.cos(t);s=math.sin(t);R=np.array([[c,s],[-s,c]])
    corners=np.array([[0,0],[w,0],[w,h],[0,h]],float);cen=np.array([w/2,h/2]);rot=(corners-cen)@R.T
    lo=rot.min(axis=0);hi=rot.max(axis=0);dims=np.ceil(hi-lo).astype(int);inv=R.T
    T=np.eye(3);T[:2,:2]=inv;T[:2,2]=inv@lo+cen
    return T,tuple(map(int,dims))
def rectify(im):
    im=im.convert('RGB');w,h=im.size;T=np.eye(3);q,reason=paper_quad(im);applied=[]
    if q is not None:
        edges=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1);uw=(edges[0]+edges[2])/2;uh=(edges[1]+edges[3])/2
        scale=min(1,2400/max(uw,uh));size=(max(1,round(uw*scale)),max(1,round(uh*scale)))
        dest=[(0,0),(size[0],0),size,(0,size[1])]
        A=homography(dest,q);im=warp(im,A,size);T=T@A;applied.append('perspective')
    angle,gain,dr=image_deskew(im)
    if angle:
        A,size=rotation_map(*im.size,angle)
        # Bound intermediate raster to 1.8x source and no arbitrarily large output.
        if size[0]*size[1]<=1.8*im.width*im.height:
            im=warp(im,A,size);T=T@A;applied.append('deskew')
    small=np.asarray(ImageOps.grayscale(im).resize((100,100)),dtype=float)
    q05,q95=np.quantile(small,[.05,.95])
    # Pure contrast normalization only for unusually compressed luminance.
    if q95-q05<105:
        im=ImageOps.autocontrast(ImageOps.grayscale(im),cutoff=1).convert('RGB');applied.append('contrast')
    info=dict(applied=applied,quad_reason=reason,deskew_reason=dr,angle=angle,projection_gain=float(gain),source_size=[w,h],output_size=list(im.size),map=T.tolist())
    return im,info
def map_words(words,T,source_size):
    out=[];w,h=source_size
    for x in words:
        p=np.array([project(T,(a,b)) for a,b in ((x['x1'],x['y1']),(x['x1'],x['y2']),(x['x2'],x['y1']),(x['x2'],x['y2']))])
        a,b=p.min(axis=0);c,d=p.max(axis=0)
        a=max(0,a);b=max(0,b);c=min(w,c);d=min(h,d)
        if c>a and d>b:out.append(dict(x,x1=float(a),y1=float(b),x2=float(c),y2=float(d)))
    return out
