"""Cell-center rasterization of the union of projected SoftGym mesh triangles."""
import numpy as np


def topology(nx, nz):
    # Pinned PyFlex bindings/helpers.h CreateSpringGrid: diagonal upper-left to lower-right.
    triangles=[]
    for z in range(1,nz):
        for x in range(1,nx):
            a=(z-1)*nx+x-1;b=a+1;c=z*nx+x;d=c-1
            triangles.extend(((a,b,c),(a,c,d)))
    return np.asarray(triangles,dtype=int)


def raster(points, triangles, origin, shape, spacing):
    points=np.asarray(points)
    if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():
        raise ValueError('Need finite projected XY positions')
    mask=np.zeros(shape,dtype=bool)
    for tri in points[triangles]:
        lo=np.maximum(np.floor((tri.min(axis=0)-origin)/spacing-.5).astype(int),0)
        hi=np.minimum(np.ceil((tri.max(axis=0)-origin)/spacing-.5).astype(int),np.array(shape[::-1])-1)
        if np.any(lo>hi):continue
        a,b,c=tri; u=b-a;v=c-a;det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1e-15:continue
        xs=origin[0]+(np.arange(lo[0],hi[0]+1)+.5)*spacing
        ys=origin[1]+(np.arange(lo[1],hi[1]+1)+.5)*spacing
        dx=xs[None,:]-a[0];dy=ys[:,None]-a[1]
        s=(dx*v[1]-dy*v[0])/det;t=(u[0]*dy-u[1]*dx)/det
        mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]|=(s>=-1e-10)&(t>=-1e-10)&(s+t<=1+1e-10)
    return mask


def scores(cloth,target):
    overlap=int(np.sum(cloth&target));area=int(cloth.sum());target_area=int(target.sum())
    if not target_area:raise ValueError('Empty target')
    return dict(coverage=overlap/target_area,outside=(area-overlap)/area if area else None,
                iou=overlap/int(np.sum(cloth|target)),cloth_cells=area,target_cells=target_area)
