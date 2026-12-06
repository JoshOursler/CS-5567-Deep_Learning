"""Create two report charts and a detector augmentation example figure."""
from pathlib import Path
import argparse
import random
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from detector_augmentation import augment_detector_sample

COLORS = {"small": "#3976A8", "medium": "#3B9B88", "large": "#E2A23A",
          "fully_occluded": "#8055A5", "heavily_occluded": "#CF6E55",
          "partly_occluded": "#E2A23A", "mostly_visible": "#3B9B88"}


def font(size, bold=False):
    options = ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
               "C:/Windows/Fonts/segoeui.ttf"]
    for p in options:
        try: return ImageFont.truetype(p, size)
        except OSError: pass
    return ImageFont.load_default()


def chart(path, title, categories, values, colors, ylabel):
    W, H = 1600, 900
    im = Image.new("RGB", (W,H), "white"); d=ImageDraw.Draw(im)
    d.text((90,55), title, fill="#17324D", font=font(44,True))
    d.text((92,118), ylabel, fill="#506477", font=font(24))
    left, top, right, bottom = 130, 190, 1510, 700
    maxv=max(values) if values else 1
    maxv=max(1, int((maxv*1.15+9)//10)*10)
    for t in range(0,maxv+1,max(1,maxv//5)):
        y=bottom-int((bottom-top)*t/maxv)
        d.line((left,y,right,y),fill="#E6EBEF",width=2)
        d.text((50,y-14),f"{t:,}",fill="#6A7D8E",font=font(20))
    n=len(categories); slot=(right-left)/max(n,1); bw=min(110,slot*.55)
    for i,(cat,val) in enumerate(zip(categories,values)):
        x=left+slot*(i+.5); h=(bottom-top)*val/maxv
        d.rounded_rectangle((x-bw/2,bottom-h,x+bw/2,bottom),radius=9,fill=colors[i])
        d.text((x,bottom-h-35),f"{val:,}",anchor="mm",fill="#17324D",font=font(22,True))
        d.text((x,bottom+36),cat,anchor="mm",fill="#30485C",font=font(21))
    d.line((left,bottom,right,bottom),fill="#52697C",width=3)
    im.save(path)


def main(root, out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    clean=pd.concat([pd.read_csv(p) for p in sorted((root/'cleaned').glob('*_cleaned.csv'))],ignore_index=True)
    size=clean.groupby('size_group').size().reindex(['small','medium','large'],fill_value=0)
    vis=clean.groupby('visibility_group').size().reindex(['fully_occluded','heavily_occluded','partly_occluded','mostly_visible'],fill_value=0)
    chart(out/'chart_size_distribution.png','MOT16: Pedestrian Box Size',list(size.index),list(size.values),[COLORS[k] for k in size.index],'Number of valid pedestrian boxes')
    chart(out/'chart_visibility_distribution.png','MOT16: Pedestrian Visibility',list(vis.index),list(vis.values),[COLORS[k] for k in vis.index],'Number of valid pedestrian boxes')
    seq='MOT16-02'; image_path=root/'sources'/seq/'seqinfo.ini'
    # Use an available source frame; image paths point into the raw dataset.
    raw_image=Path(args_raw)/'train'/seq/'img1'/'000050.jpg'
    boxes=clean[(clean.sequence==seq)&(clean.frame==50)][['xmin','ymin','xmax','ymax']].to_numpy()
    if not raw_image.is_file():
        raw_image=next((Path(args_raw)/'train'/seq/'img1').glob('*.jpg'))
        frame=int(raw_image.stem); boxes=clean[(clean.sequence==seq)&(clean.frame==frame)][['xmin','ymin','xmax','ymax']].to_numpy()
    with Image.open(raw_image) as source: source=source.convert('RGB')
    augmented,new_boxes=augment_detector_sample(source,boxes,rng=random.Random(2026),flip_probability=1.0,
                                                 brightness_range=(0.7,0.7),contrast_range=(1.15,1.15),scale_range=(1.12,1.12))
    def panel(im,bb,title):
        im=im.copy(); draw=ImageDraw.Draw(im)
        for x1,y1,x2,y2 in bb: draw.rectangle((x1,y1,x2,y2),outline="#00E0A4",width=max(2,im.width//500))
        im.thumbnail((760,540),Image.Resampling.LANCZOS)
        canvas=Image.new('RGB',(780,610),'white');canvas.paste(im,((780-im.width)//2,55))
        ImageDraw.Draw(canvas).text((25,15),title,fill="#17324D",font=font(27,True));return canvas
    left=panel(source,boxes,'Original image + ground-truth boxes')
    right=panel(augmented,new_boxes,'Flip + brightness/contrast + scale')
    figure=Image.new('RGB',(1600,650),'#F3F6F8');figure.paste(left,(10,15));figure.paste(right,(810,15))
    ImageDraw.Draw(figure).text((25,625),'Boxes receive the same flip/scale transform and are clipped to the image.',fill="#506477",font=font(22))
    figure.save(out/'augmentation_example.png')
    print('Wrote report charts and augmentation figure to',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--raw-root',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();args_raw=args.raw_root;main(args.root,args.out)
