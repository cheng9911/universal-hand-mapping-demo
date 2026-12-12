"""Render matched source photos and six URDF meshes as a five-row kinematic video."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import trimesh

os.environ.setdefault('PYOPENGL_PLATFORM','osmesa')
os.environ.setdefault('LP_NUM_THREADS','6')
from OpenGL import GL as gl, osmesa
from OpenGL.GL.shaders import compileProgram, compileShader
from motion import ARCHIVE, origin, vector, sha, P
from six_hands import TRAINED, EXTERNAL, LABELS, prepare

HERE=Path(__file__).resolve().parent
ALL=TRAINED+EXTERNAL
WIDTH,HEIGHT=2560,1752
FPS,VIDEO_FRAMES=24,144
LEFT,RIGHT=78,2482
GAP=15
RGB_W,MESH_W=409,315
TILE_H=254
MARGIN_Y=271
ROW_GAP=20
DOF={'linker':16,'inspire':6,'ability':6,'svh':8,'xhand':12,'wuji':20}
CAPTIONS={
 'A':'Range of motion', 'B':'Finger interaction', 'C':'Pointing', 'D':'Finger counting', 'E':'Non-contact motion'
}
PALETTE={'linker':(.30,.46,.63),'inspire':(.36,.52,.62),'ability':(.30,.58,.53),
         'svh':(.51,.54,.63),'xhand':(.67,.46,.26),'wuji':(.61,.48,.33)}
FONT=Path('/usr/share/fonts/truetype/liberation2')
DARK='#18283D'
SOFT='#52677D'
PAPER='#F5F5F1'
LINE='#D5DCE3'
WARM='#886233'
BORDER='#E9DAC8'
BLUE='#24486C'

def norm(x):
    return x/np.linalg.norm(x)

def font(size, kind='Regular'):
    file='LiberationSerif-Regular.ttf' if kind=='Serif' else f'LiberationSans-{kind}.ttf'
    return ImageFont.truetype(str(FONT/file),size)

class Renderer:
    def __init__(self,width,height):
        self.w=width
        self.h=height
        self.buf=(ctypes.c_ubyte*(width*height*4))()
        self.context=osmesa.OSMesaCreateContextExt(osmesa.OSMESA_RGBA,24,0,0,None)
        assert self.context and osmesa.OSMesaMakeCurrent(self.context,self.buf,gl.GL_UNSIGNED_BYTE,width,height)
        gl.glViewport(0,0,width,height)
        gl.glEnable(gl.GL_DEPTH_TEST)
        vert="""#version 120
uniform mat4 X;
uniform mat4 V;
uniform mat4 P;
varying vec3 n;
void main() {
    n=mat3(V*X)*gl_Normal;
    gl_Position=P*V*X*gl_Vertex;
}
"""
        frag="""#version 120
uniform vec3 color;
varying vec3 n;
void main() {
    vec3 N=normalize(n);
    if (!gl_FrontFacing) N=-N;
    vec3 L=normalize(vec3(-0.48,0.65,0.88));
    vec3 F=normalize(vec3(0.65,0.08,0.36));
    float key=max(dot(N,L),0.);
    float fill=max(dot(N,F),0.);
    float spec=pow(max(dot(N,normalize(L+vec3(0,0,1))),0.),24.);
    float rim=pow(1.-abs(N.z),3.)*.10;
    vec3 lit=color*(.57+.50*key+.16*fill)+vec3(.12)*spec+vec3(.25,.34,.44)*rim;
    gl_FragColor=vec4(clamp(lit,0.,1.),1.);
}
"""
        self.shader=compileProgram(compileShader(vert,gl.GL_VERTEX_SHADER),compileShader(frag,gl.GL_FRAGMENT_SHADER))
        gl.glUseProgram(self.shader)
        self.uniform={name:gl.glGetUniformLocation(self.shader,name) for name in ('X','V','P','color')}
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
        gl.glClearColor(.961,.970,.978,1.)

    def load(self,tree,path):
        parts=[]
        for link in tree.findall('link'):
            for k,vis in enumerate(link.findall('visual')):
                geom=vis.find('geometry/mesh')
                if geom is None:
                    continue
                name=geom.get('filename')
                assert not name.startswith('package://'),name
                mesh=trimesh.load_scene(path.parent/name,process=True).to_geometry()
                scale=vector(geom,'scale','1 1 1')
                v=np.asarray(mesh.vertices)
                assert len(v) and np.isfinite(v).all()
                v=v*scale
                local=origin(vis.find('origin'))
                # Visual origin and mesh scale come directly from the URDF.
                v=v@local[:3,:3].T+local[:3,3]
                model=trimesh.Trimesh(vertices=v,faces=mesh.faces,process=False)
                faces=np.ascontiguousarray(model.faces,dtype=np.uint32)
                a=np.ascontiguousarray(np.c_[model.vertices,model.vertex_normals],dtype=np.float32)
                vb,ib=gl.glGenBuffers(2)
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER,int(vb))
                gl.glBufferData(gl.GL_ARRAY_BUFFER,a.nbytes,a,gl.GL_STATIC_DRAW)
                gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER,int(ib))
                gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER,faces.nbytes,faces,gl.GL_STATIC_DRAW)
                bounds=np.array([v.min(0),v.max(0)])
                parts.append((link.get('name'),k,int(vb),int(ib),faces.size,bounds))
        assert parts
        return parts

    def matrix(self,key,value):
        gl.glUniformMatrix4fv(self.uniform[key],1,gl.GL_TRUE,np.ascontiguousarray(value,dtype=np.float32))

    def draw(self,mesh,poses,palette,view,projection):
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        self.matrix('V',view)
        self.matrix('P',projection)
        for link,k,vb,ib,n,_ in mesh:
            assert link in poses,link
            base=any(x in link.lower() for x in ('palm','base','wrist'))
            factor=0.77 if base else (1.08 if any(x in link for x in ('distal','tip','link4')) else 1.)
            gl.glUniform3f(self.uniform['color'],*(float(a*factor) for a in palette))
            self.matrix('X',poses[link])
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER,vb)
            gl.glVertexPointer(3,gl.GL_FLOAT,24,ctypes.c_void_p(0))
            gl.glNormalPointer(gl.GL_FLOAT,24,ctypes.c_void_p(12))
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER,ib)
            gl.glDrawElements(gl.GL_TRIANGLES,n,gl.GL_UNSIGNED_INT,ctypes.c_void_p(0))
        gl.glFinish()
        pic=np.ctypeslib.as_array(self.buf).reshape(self.h,self.w,4)[::-1,:,:3]
        return Image.fromarray(pic.copy())

    def close(self):
        osmesa.OSMesaDestroyContext(self.context)

def view_from_palm(basis):
    forward,side,normal=basis.T
    look=norm(-normal + .40*side - .13*forward)
    x=norm(np.cross(forward,look))
    y=norm(np.cross(look,x))
    return np.stack((x,y,look))

def camera_setup(hands,clips,parts,basis):
    b=view_from_palm(basis)
    mins,maxs={},{}
    for h in ALL:
        bounds=[]
        for link,_,_,_,_,box in parts[h]:
            xyz=np.stack(np.meshgrid(*box.T)).T.reshape(-1,3)
            a=xyz.T
            for c in clips:
                T=hands[h].to_human@c[5][h][0][link]
                world=T[:,:3,:3]@a+T[:,:3,3,None]
                bounds.append((b @ world).transpose(0,2,1).reshape(-1,3))
        bounds=np.concatenate(bounds)
        mins[h],maxs[h]=bounds.min(0),bounds.max(0)
    r=TILE_H/MESH_W
    span=max(max((maxs[h]-mins[h])[1],r*(maxs[h]-mins[h])[0]) for h in ALL)
    fit=1.76/span
    proj=np.diag([fit*r,fit,-1.8,1.])
    views={}
    for h in ALL:
        v=np.eye(4)
        v[:3,:3]=b
        v[:3,3]=-(mins[h]+maxs[h])*.5
        views[h]=v
    return views,proj

def blend(rgb1,rgb2,t):
    return tuple(round((1-t)*a+t*b) for a,b in zip(rgb1,rgb2))

def make_tiles(data,clips):
    rows=json.loads((HERE/'rgb_manifest.json').read_text())
    p=ARCHIVE.parent/'data/public/interhand/annotations/annotations/all/InterHand2.6M_test_camera.json'
    calib=json.loads(p.read_text())
    tiles={}
    for label,_,sequence,ix,frames,_ in clips:
        files=rows[label]['actual']
        assert [r['frame'] for r in files]==frames
        camera=Path(files[0]['path']).parent.name.removeprefix('cam')
        capture=sequence.split('/')[1].removeprefix('Capture')
        config=calib[capture]
        with Image.open(HERE/files[0]['path']) as img:
            iw,ih=img.size
        if camera in config['camrot']:
            R=np.array(config['camrot'][camera])
            C=np.array(config['campos'][camera])
            f=np.array(config['focal'][camera])
            c=np.array(config['princpt'][camera])
            xyz=data['raw_world'][ix]*1000
            visible=data['raw_joint_valid'][ix]&np.isfinite(xyz).all(2)
            if visible.any():
                uv=(xyz-C) @ R.T
                uv=uv[:,:,:2]/np.maximum(uv[:,:,2:],1.)*f+c
                center=uv[visible]
                lo,hi=np.quantile(center,[.025,.975],axis=0)
            else:
                lo,hi=np.array([0,0]),np.array([iw,ih])
            lo=np.clip(lo,0,[iw,ih])
            hi=np.clip(hi,0,[iw,ih])
            mid=(lo+hi)*.5
            w,h=np.maximum(hi-lo,1)*1.30
            a=RGB_W/TILE_H
            w=max(w,h*a,180)
            h=w/a
            x0=int(max(0,min(iw-w,mid[0]-w*.5)))
            y0=int(max(0,min(ih-h,mid[1]-h*.5)))
            rect=(x0,y0,min(iw,int(x0+w)),min(ih,int(y0+h)))
        else:
            # These cameras have RGB in the official archive but no local calibration.
            # Keep a fixed wide crop verified against the real frames in the shot.
            rect={'C': (0,168,334,431), 'E': (0,211,334,473)}[label]
        print('RGB crop',label,camera,rect,flush=True)
        tile=[]
        for info in files:
            p=HERE/info['path']
            assert sha(p)==info['sha256']
            with Image.open(p) as im:
                im=im.convert('RGB').crop(rect)
            im=ImageOps.contain(im,(RGB_W,TILE_H),Image.LANCZOS)
            b=Image.new('RGB',(RGB_W,TILE_H),'#151E28')
            b.paste(im,((RGB_W-im.width)//2,(TILE_H-im.height)//2))
            tile.append(b)
        tiles[label]=tile
    return tiles

def positions():
    yield LEFT
    for i in range(6):
        yield LEFT+RGB_W+GAP+i*(MESH_W+GAP)+(18 if i>=4 else 0)

def canvas(clips):
    img=Image.new('RGB',(WIDTH,HEIGHT),PAPER)
    d=ImageDraw.Draw(img)
    xs=list(positions())
    d.text((LEFT,35),'From human motion to six robot hands',font=font(62,'Serif'),fill=DARK)
    d.text((LEFT,115),'Five held-out subjects. In each row, one recorded left-hand motion drives all six robot models.',font=font(28),fill=SOFT)
    groups=[
        (xs[0],xs[0]+RGB_W,'Recorded human movement',BLUE,'#E7EEF4'),
        (xs[1],xs[4]+MESH_W,'Training-covered hands',BLUE,'#E7EEF4'),
        (xs[5],xs[6]+MESH_W,'Unseen hand geometries',WARM,'#F2E9DC')
    ]
    for a,b,name,ink,fill in groups:
        d.rounded_rectangle((a,172,b,215),radius=8,fill=fill)
        d.text(((a+b)//2,194),name,font=font(23,'Bold'),fill=ink,anchor='mm')
    for i,k in enumerate(('source',)+ALL):
        x=xs[i]+(RGB_W if i==0 else MESH_W)//2
        name='InterHand2.6M RGB' if i==0 else LABELS[k]
        d.text((x,242),name,font=font(27,'Bold'),fill=DARK,anchor='mm')
    for i,clip in enumerate(clips):
        y=MARGIN_Y+i*(TILE_H+ROW_GAP)
        for j,x in enumerate(xs):
            w=RGB_W if j==0 else MESH_W
            d.rectangle((x-1,y-1,x+w,y+TILE_H),outline=BORDER if j>=5 else LINE,width=1)
    line=MARGIN_Y+5*(TILE_H+ROW_GAP)-4
    d.line((LEFT,line,RIGHT,line),fill=LINE,width=2)
    d.text((LEFT,line+19),'RGB and robot poses share the same source frame in each row. Excerpts use the archived MANO-derived input.',font=font(22),fill=SOFT)
    d.text((LEFT,line+52),'Rightmost columns use the frozen zero-shot decoder followed by visualization IK. Playback is sampled.',font=font(22),fill=SOFT)
    return img

def render(mode):
    data,basis,hands,clips=prepare(HERE/'matrix_motion_provenance.json')
    render=Renderer(MESH_W,TILE_H)
    parts={h:render.load(hands[h].tree,hands[h].path) for h in ALL}
    views,proj=camera_setup(hands,clips,parts,basis)
    photos=make_tiles(data,clips)
    shell=canvas(clips)
    xs=list(positions())
    cache={}
    caption_font=font(21,'Bold')
    def step(t):
        out=shell.copy()
        d=ImageDraw.Draw(out)
        for r,(label,subject,seq,_,frames,robot) in enumerate(clips):
            i=(t//4)%len(frames)
            y=MARGIN_Y+r*(TILE_H+ROW_GAP)
            out.paste(photos[label][i],(xs[0],y))
            for j,h in enumerate(ALL,1):
                key=(label,i,h)
                if key not in cache:
                    t_h=hands[h].to_human
                    pose_i={link:t_h@mat[i] for link,mat in robot[h][0].items()}
                    cache[key]=render.draw(parts[h],pose_i,PALETTE[h],views[h],proj)
                out.paste(cache[key],(xs[j],y))
            label_text=f'{label}   {CAPTIONS[label]}'
            d.rounded_rectangle((xs[0]+12,y+TILE_H-43,xs[0]+30+int(d.textlength(label_text,font=caption_font)),y+TILE_H-11),
                                radius=5,fill='#132337')
            d.text((xs[0]+20,y+TILE_H-36),label_text,font=caption_font,fill='white')
        return out
    if mode=='preview':
        for i in (0,16,28):
            step(i).save(HERE/f'matrix-preview-{i:03}.jpg',quality=93)
    else:
        (HERE/'matrix-poster.webp').unlink(missing_ok=True)
        step(16).save(HERE/'matrix-poster.webp',quality=92)
        destination=HERE/'five-subject-six-hand-retargeting.mp4'
        proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
                               '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast',
                               '-threads','6','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],
                              stdin=subprocess.PIPE)
        try:
            for i in range(VIDEO_FRAMES):
                proc.stdin.write(step(i).tobytes())
                if i%24==0: print('render frame',i,'/',VIDEO_FRAMES,flush=True)
        finally:
            proc.stdin.close()
        assert proc.wait()==0
        print('rendered',destination,flush=True)
    render.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['preview','video'])
    args=ap.parse_args()
    render(args.mode)
