import numpy as np
from PIL import Image, ImageDraw

def render_pair(pose, parents, camera):
    def project(pts):
        return pts @ camera[:,:3].T + camera[:,3]
    background = (26,38,51)
    mesh = Image.new('RGB',(640,480),background)
    draw = ImageDraw.Draw(mesh)
    splat = np.zeros((480,640,3)) + background

    triangles = []
    bones = sorted((i for i,p in enumerate(parents) if p>=0),key=lambda i:-pose[i,1])
    for i in bones:
        a,b = pose[parents[i]],pose[i]
        delta = b-a
        length = np.linalg.norm(delta)
        if length < .001: continue
        axis = delta/length
        u = np.cross(axis,np.eye(3)[np.argmin(abs(axis))]);u /= np.linalg.norm(u)
        v = np.cross(axis,u)
        radius = np.clip(.23*length,.018,.09)
        center = (a+b)/2
        ring = np.arange(12)*np.pi/6
        radial = np.cos(ring)[:,None]*u+np.sin(ring)[:,None]*v
        previous = None
        for latitude in np.linspace(-np.pi/2,np.pi/2,9):
            vertices = center+axis*np.sin(latitude)*length/2+radial*np.cos(latitude)*radius
            if previous is not None:
                for k in range(12):
                    j=(k+1)%12
                    for tri in ([previous[k],previous[j],vertices[k]],[previous[j],vertices[j],vertices[k]]):
                        tri=np.array(tri)
                        normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
                        shade=.55+.45*abs(normal[2])/max(1e-10,np.linalg.norm(normal))
                        triangles.append((tri[:,1].mean(),project(tri),tuple(int(c*shade) for c in (90,196,205))))
            previous=vertices
        cov3 = np.outer(axis,axis)*(length/4)**2 + (np.eye(3)-np.outer(axis,axis))*(radius/2)**2
        cov = camera[:,:3] @ cov3 @ camera[:,:3].T
        inv = np.linalg.inv(cov)
        x,y=project(center)
        extent = 5*np.sqrt(np.diag(cov))
        x0,y0 = np.maximum(0, np.floor([x,y]-extent).astype(int))
        x1,y1 = np.minimum([640,480], np.ceil([x,y]+extent).astype(int))
        if x1 <= x0 or y1 <= y0: continue
        yy,xx = np.mgrid[y0:y1,x0:x1]
        dx,dy=xx-x,yy-y
        alpha=np.exp(-.5*(inv[0,0]*dx**2+2*inv[0,1]*dx*dy+inv[1,1]*dy**2))[:,:,None]
        patch = splat[y0:y1,x0:x1]
        patch += alpha*(np.array([90,196,205])-patch)
    for _,points,color in sorted(triangles,key=lambda t:-t[0]):
        draw.polygon([tuple(p) for p in points],fill=color)
    return mesh, Image.fromarray(splat.astype("uint8"))
