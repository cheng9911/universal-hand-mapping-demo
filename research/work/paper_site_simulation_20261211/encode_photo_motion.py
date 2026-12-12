from pathlib import Path
import subprocess
import time
from PIL import ImageDraw
import encode_blender_video as base

output=Path(__file__).resolve().parent/'photo_revision'
width,height=1920,1314
labels=['Open-hand motion','Finger occlusion','Knuckle flexion','Non-contact motion','Pointing']
ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r','16','-i','-','-an','-c:v','libx264','-preset','fast','-threads','6','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'comparison.mp4')],stdin=subprocess.PIPE)
for part,view in enumerate(['palmar','dorsal']):
 bg=base.shell((width,height)); d=ImageDraw.Draw(bg)
 d.rectangle((40,78,1880,115),fill=base.PAPER)
 txt=['Palm view  /  Five hand shapes perform five motions. Each row shares one input across all six robots.','Dorsal view  /  Five further motions from the same operators, applied to the same MANO shapes.'][part]
 d.text((58,84),txt,font=base.font(21),fill=base.SOFT)
 if part:
  for i,label in enumerate(labels):
   y=int(.75*(base.MARGIN_Y+i*(base.TILE_H+base.ROW_GAP)+base.TILE_H-36))
   d.rectangle((62,y-2,263,y+20),fill='#F5EFE8')
   d.text((69,y),f'{chr(65+i)}  {label}',font=base.font(16,'Bold'),fill='#543627')
 for i in range(1,193):
  path=output/view/f'{i:04}.png'
  for attempt in range(180):
   if (i<192 and path.with_name(f'{i+1:04}.png').exists()) or (i==192 and 'Blender quit' in (output/f'{view}.log').read_text()):break
   time.sleep(.8)
  img=base.compose(bg,path)
  if i==36: img.save(output/f'{view}.webp',quality=92)
  ff.stdin.write(img.tobytes())
ff.stdin.close()
assert ff.wait()==0
