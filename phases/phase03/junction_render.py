"""Physical camera and architectural detail for the Junction viewer."""
from collections import defaultdict
import random
from math import sin, cos, pi
import numpy as np
from phases.paths import PHASE03
from phases.phase03.junction import TX, buildings

WIDTH, HEIGHT = 1800, 1152
HALF = 102.
EYE = [36., -150., 334.]


def project(point):
    forward = -np.array(EYE)/np.linalg.norm(EYE)
    right = np.cross(forward,[0.,0.,1.])
    right /= np.linalg.norm(right)
    up = np.cross(right,forward)
    return [round(float(WIDTH/2 + np.dot(point,right)*WIDTH/(2*HALF)),2),
            round(float(HEIGHT/2 - np.dot(point,up)*WIDTH/(2*HALF)),2)]


def geometry(sites=(TX,)):
    # Meshes grouped by finish. Road furniture and foliage are visual detail.
    groups = defaultdict(lambda: ([],[]))
    rng = random.Random(751)
    def mesh(color, vertices, faces):
        v,f = groups[color]
        n = len(v)
        v.extend(vertices)
        f.extend((n+a,n+b,n+c) for a,b,c in faces)

    def box(x,y,z,w,d,h,c):
        verts = [(x+a*w/2, y+b*d/2, z+off) for off in (0,h)
                 for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        mesh(c, verts, [(0,2,1),(0,3,2),(4,5,6),(4,6,7),
                        (0,1,5),(0,5,4),(1,2,6),(1,6,5),
                        (2,3,7),(2,7,6),(3,0,4),(3,4,7)])

    def ball(x,y,z,r,c):
        pts,faces = [],[]
        for j in range(6):
            a = pi*(j/5-.5)
            for i in range(9):
                b = 2*pi*(i+j*.42)/9
                s = r*rng.uniform(.83,1.15)
                pts.append((x+s*cos(b)*cos(a), y+s*sin(b)*cos(a),z+s*sin(a)))
                if j:
                    p,q = (j-1)*9+i, (j-1)*9+(i+1)%9
                    faces.extend([(p,q,p+9),(p+9,q,q+9)])
        mesh(c,pts,faces)

    # Boulevard with four lanes, pedestrian islands and marked crossings.
    box(0,0,-.18,320,260,.18,'4b525a')
    for cx,w in [(-99,106),(0,64),(99,106)]:
        for s in (-1,1):
            for y,d in [(23,30),(78,64)]:
                box(cx,s*y,0,w,d,.14,'e5dccc')
                box(cx,s*y,.14,w-.48,d-.48,.04,'bfb8ab')
                for x in np.arange(cx-w/2+2,cx+w/2,3):
                    box(x,s*y,.18,.032,d-.3,.01,'908f88')
                for v in np.arange(y-d/2+2,y+d/2,2):
                    box(cx,s*v,.18,w-.3,.037,.01,'9b978d')
        for y in (-7.2,-.16,.16,7.2):
            box(cx,y,0,w-.8,.11,.012,'e7dab0' if abs(y)<1 else 'dedfda')
        for x in np.arange(cx-w/2+1,cx+w/2-1,5):
            for y in (-3.65,3.65):
                box(x,y,.001,2.35,.13,.012,'e5e4db')
    for cx in [-39,39]:
        for y in range(-90,91,5):
            if abs(y)>12 and abs(abs(y)-42)>6:
                box(cx,y,0,.13,2.65,.014,'efd6a1')
        for s in [-1,1]:
            for k in range(-8,9):
                box(cx+s*9.25,k*.81,0,2.45,.43,.013,'eeeee5')
            for k in range(-7,8):
                box(cx+k*.8,s*10.1,0,.43,2.38,.013,'eeeee5')
            for k in [-1,1]:
                box(cx+s*6.28,k*24.8,0,.10,24,.013,'ddddcf')
                box(cx+s*3,k*12.6,0,5.8,.3,.013,'e4e2d3')
                box(cx+s*11.6,k*3.65,0,.3,6.65,.013,'e4e2d3')

    # Facades, individual glazed bays, cornices, skylights, HVAC and solar roofs.
    for idx,(x,y,w,d,n,mat) in enumerate(buildings()):
        h=n*3.2
        paint=rng.choice(['e9dfcf','ddceb8','cbbdad','f0ebe2']) if mat=='concrete' else (
            'b87354' if mat=='brick' else '597482')
        trim = 'eae4d9' if mat!='glass' else 'b4c4c8'
        box(x,y,.18,w,d,h-.18,paint)
        for j in range(n):
            z=.35+j*3.2
            if j==0 or mat=='glass' or j==n-1:
                box(x,y,z+2.72,w+.4,d+.4,.22,trim)
            for side in (-1,1):
                for across in (True, False):
                    span,depth = (w,d) if across else (d,w)
                    def facade(p,off,z,l,t,height,c):
                        if across:
                            box(x+p,y+side*(depth/2+off),z,l,t,height,c)
                        else:
                            box(x+side*(depth/2+off),y+p,z,t,l,height,c)
                    bays=int(span/2.7)
                    for k in range(bays):
                        p=span*((k+.5)/bays-.5)
                        glass=rng.choice(['294354','334d5d','597381','3a5360','75909a'])
                        bw=span/bays-.14 if mat=='glass' or not j else 1.75
                        facade(p,.045,z+.38,bw,.12,2.22,glass)
                        facade(p,.13,z+.34,bw+.13,.25,.13,trim)
                        facade(p,.12,z+.4,.075,.12,2.16,trim)
                        if j==0 and k%3==1:
                            facade(p,.74,z+2.48,bw+1.15,1.6,.2,
                                   ['d98b52','377b70','eee4c8'][idx%3])
        box(x,y,h,w+.28,d+.28,.23,'d9d6cd')
        box(x,y,h+.23,w-.68,d-.68,.08,rng.choice(['99948c','a8a59e','c7bfb2','8b9399']))
        for s in (-1,1):
            box(x+s*(w/2-.14),y,h+.23,.3,d,.4,trim)
            box(x,y+s*(d/2-.14),h+.23,w,.3,.4,trim)
        roof=h+.31
        box(x-4,y+2,roof,5.8,5,2,paint)
        box(x-4,y+2,roof+2,6.15,5.3,.21,'dddcd6')
        for j in range(3):
            box(x+4+j*1.8,y+3,roof,1.5,2.3,.85,'dadbd5')
            box(x+4+j*1.8,y+3,roof+.85,1.2,1.37,.05,'555c61')
            for l in range(4):
                box(x+3.52+j*1.8+l*.3,y+3,roof+.9,.08,1.34,.02,'9b9b98')
        if idx%3:
            box(x,y-4.15,roof,13,4.55,.29,'9da4a6')
            for j in range(7):
                for k in range(3):
                    box(x-5.45+j*1.82,y-5.55+k*1.4,roof+.3,1.72,1.31,.08,'2f495e')
        else:
            box(x+1,y-4,roof,11,.65,.55,'b8b7af')
            box(x-4,y-1.8,roof,.65,4.5,.54,'c7c5ba')

    def car(x,y,vertical):
        def part(a,b,z,w,d,h,c):
            if vertical: box(x+b,y+a,z,d,w,h,c)
            else: box(x+a,y+b,z,w,d,h,c)
        color=rng.choice(['e6e0d7','f3f1e9','be5040','267585','27405c','90969b','e3ae53'])
        part(0,0,.26,4.35,1.84,.74,color)
        part(-.14,0,1,2.84,1.65,.47,'213843')
        part(-.21,0,1.47,2.08,1.6,.125,color)
        for s in (-1,1):
            for t in (-1,1):
                part(s*1.42,t*.86,.08,.66,.21,.55,'1c2126')
                part(s*2.18,t*.55,.66,.06,.42,.19,'f7f6ed' if s==1 else 'bb3123')
    for y, positions in [(-5.4,[-93,-66,-18,11,64]),(-1.9,[-75,-26,30,84]),
                         (2,[-86,-8,19,61,74]),(5.4,[-56,4,24,91])]:
        for x in positions: car(x,y,False)
    for x in [-39,39]:
        for j,y in enumerate([-51,-26,19,32,54]):
            car(x+(-1)**j*3,y,True)
    def tree(x,y):
        box(x,y,.18,2.6,2.6,.15,'727e53')
        box(x,y,.33,.34,.34,3,'71513a')
        for dx,dy,dz in [(0,0,1.2),(-.82,-.58,0),(.95,-.24,.2),(0,.9,.1)]:
            ball(x+dx,y+dy,3.8+dz,rng.uniform(1.5,2.15),
                 rng.choice(['538041','75994d','4c7e4c','87a455','427251']))
    for x in [-100,-91,-74,-63,-51,-26,-14,-6,8,16,26,52,64,73,89,98]:
        for s in (-1,1):
            if abs(x)>5: tree(x,s*12.3)
    for x in [-48.4,-29.7,29.7,48.4]:
        for y in [-53,-39,-21,19,39,52]: tree(x,y)
    # Base-station mast and three panel sectors.
    for x,y,h in sites:
        box(x,y,.2,1.7,1.7,.95,'787e83')
        box(x,y,1,.52,.52,h-1,'d5dbda')
        for z in [h-3.5,h-.9]:
            box(x,y,z,2.85,.48,.18,'5f6d79')
        for offset in [-1.24,0,1.24]:
            box(x+offset,y-.38,h-3.8,.68,.51,3.9,'f7f8f5')
    return groups

def render(sites=(TX,), filename=PHASE03 / 'web/junction_city.png'):
    import mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
    T = mi.ScalarTransform4f
    scene = {'type':'scene',
             'sun':{'type':'directional','direction':[.53,-.46,-1],
                    'irradiance':{'type':'rgb','value':[2.75,2.54,2.23]}},
             'ambient':{'type':'constant','radiance':{'type':'rgb','value':[.35,.40,.47]}},
             'sensor':{'type':'orthographic',
                       'to_world':T.look_at(origin=EYE,target=[0,0,0],up=[0,0,1]) @ T.scale([HALF,HALF,1]),
                       'film':{'type':'hdrfilm','width':WIDTH,'height':HEIGHT,
                               'rfilter':{'type':'box'}}},
             'integrator':{'type':'path','max_depth':3}}
    for color,(verts,faces) in geometry(sites).items():
        v = np.array(verts,dtype='f')
        f = np.array(faces,dtype=np.uint32)
        obj = mi.Mesh('mesh'+color,len(v),len(f))
        obj.set_bsdf(mi.load_dict({'type':'diffuse','reflectance':{'type':'rgb',
            'value':[(x/255.)**2.2 for x in bytes.fromhex(color)]}}))
        params=mi.traverse(obj)
        params['vertex_positions']=v.ravel()
        params['faces']=f.ravel()
        params.update()
        scene['m'+color]=obj
    print('Rendering Junction',flush=True)
    scene=mi.load_dict(scene)
    total = np.zeros((HEIGHT,WIDTH,3),np.float32)
    for seed in range(96):
        total += mi.render(scene,spp=2,seed=seed).numpy()
    mi.util.write_bitmap(str(filename),total/96,write_async=False)


if __name__=='__main__':
    render()
