#!/usr/bin/env python3
from PIL import Image, ImageDraw, ImageFont
import subprocess, os
W,H=1920,1080
slides=[
("Round-Up Rescue","Spare change, directed by long-stay risk\nPetFinder.my — AI Fur Good"),
("Some animals wait","Older, mixed-breed and black-coated animals\ncan wait 31+ days while others leave in days.\nShelters pay food, litter and vet bills for that wait."),
("A tiny risk model","Logistic regression predicts P(adoption takes 31+ days)\n19 features, numpy-only, weights under 5 KB\nGroupKFold by RescuerID — no rescuer leakage"),
("Round up at the counter","Pay RM 17.40, round up to RM 20\nRM 2.60 goes to named animals with concrete needs\nSplit by long-stay risk, capped at remaining need"),
("Demo: no server, no API","Static page, inference in the browser\nPayments clearly labelled sandbox / simulated\nTry the round-up simulator live"),
("Budget Deployment","Cost per 1,000 users: about RM 0 / month\nStatic hosting + in-browser inference\nProjected fund: about RM 32,000 / month"),
("Honest status","Current metrics use a synthetic placeholder dataset\nwith the PetFinder schema — not real performance.\nNext: rerun on real starter data before final judging."),
("Round-Up Rescue","github.com/cahmbengkok/round-up-rescue\ncahmbengkok.github.io/round-up-rescue\nSmall change. A face, a name, a finish line."),
]
os.makedirs('/tmp/petvid',exist_ok=True)
def font(sz,bold=False):
    p='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    return ImageFont.truetype(p,sz)
for i,(t,b) in enumerate(slides):
    im=Image.new('RGB',(W,H),(18,42,38)); d=ImageDraw.Draw(im)
    d.rectangle([0,H-90,W,H],fill=(245,166,35))
    d.text((120,180),t,font=font(92,True),fill=(255,255,255))
    d.multiline_text((120,380),b,font=font(52),fill=(220,240,230),spacing=24)
    d.text((120,H-65),'Round-Up Rescue — PetFinder.my AI Fur Good',font=font(34,True),fill=(20,20,20))
    im.save(f'/tmp/petvid/{i:02d}.png')
# 9s per slide = 72s
with open('/tmp/petvid/list.txt','w') as f:
    for i in range(len(slides)):
        f.write(f"file '{i:02d}.png'\nduration 9\n")
    f.write(f"file '{len(slides)-1:02d}.png'\n")
subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i','/tmp/petvid/list.txt','-vf','fps=30,format=yuv420p','-c:v','libx264','-preset','medium','-crf','20',os.path.expanduser('~/workspace/petfinder/writeup/demo.mp4')],check=True)
print('done')
