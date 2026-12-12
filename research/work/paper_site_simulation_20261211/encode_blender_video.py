"""Composite Blender's transparent rendered frames over the labeled comparison grid."""
from pathlib import Path
import argparse
import json
import subprocess

from PIL import Image,ImageDraw
from render_mano_matrix import (poster_shell,positions,font,WIDTH,HEIGHT,LEFT,RIGHT,
    MARGIN_Y,ROW_GAP,TILE_H,RGB_W,CAPTIONS,SOFT,PAPER,LINE)
from solve_blender_rows import STORE, FRAMES, FPS

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'five-mano-six-hand-blender.mp4'
POSTER=HERE/'blender-realcolor-poster.webp'
META=[json.loads((STORE/f'{label}.json').read_text()) for label in 'ABCDE']

def shell(target):
    bg=poster_shell()
    d=ImageDraw.Draw(bg)
    x=next(positions())
    for i,rec in enumerate(META):
        y=MARGIN_Y+i*(TILE_H+ROW_GAP)
        d.rectangle((x,y,x+RGB_W-1,y+TILE_H-1),fill='#F5EFE8')
        lbl=rec['row']
        d.text((x+14,y+TILE_H-36),f'{lbl}  {CAPTIONS[lbl]}',font=font(21,'Bold'),fill='#543627')
        d.text((x+RGB_W-14,y+TILE_H-32),f'{rec["palm_width_mm"]:.1f} mm palm',font=font(18),fill='#543627',anchor='rt')
    y=MARGIN_Y+5*(TILE_H+ROW_GAP)-4
    d.rectangle((0,y,WIDTH,HEIGHT),fill=PAPER)
    d.line((LEFT,y,RIGHT,y),fill=LINE,width=2)
    d.text((LEFT,y+19),'Blender rendering of URDF meshes. Materials follow the model assets and hardware references.',font=font(22),fill=SOFT)
    d.text((LEFT,y+52),'One resampled MANO sequence per row. Unseen hands use a frozen geometry decoder with visualization IK.',font=font(22),fill=SOFT)
    return bg.resize(target,Image.LANCZOS).convert('RGBA')

def compose(bg,front):
    with Image.open(front) as f:
        return Image.alpha_composite(bg,f.convert('RGBA')).convert('RGB')

def main(preview):
    first=HERE/'realcolor-preview-036.png'
    with Image.open(first) as im:
        w,h=im.size
        assert im.mode=='RGBA'
    bg=shell((w,h))
    if preview:
        for i in [36,94,156]:
            img=compose(bg,HERE/f'realcolor-preview-{i:03}.png')
            img.save(HERE/f'realcolor-composed-{i:03}.webp',quality=92)
    else:
        files=sorted((HERE/'blender_real_frames').glob('*.png'))
        assert len(files)==FRAMES
        compose(bg,files[35]).save(POSTER,quality=92)
        ffmpeg=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{w}x{h}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast',
            '-threads','6','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(OUTPUT)],
            stdin=subprocess.PIPE)
        try:
            for i,p in enumerate(files):
                ffmpeg.stdin.write(compose(bg,p).tobytes())
                if i%48==0: print('Encoded',i,'/',FRAMES,flush=True)
        finally:
            ffmpeg.stdin.close()
        assert ffmpeg.wait()==0

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--preview',action='store_true')
    main(a.parse_args().preview)
