"""Clean MOT16, preserve every GT record with groups, crop people and rank targets.
Run: python code/prepare_data.py --raw-root /path/to/data --output .
"""
from pathlib import Path
import argparse
import configparser
import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image

SEQUENCES=['MOT16-02','MOT16-04','MOT16-05','MOT16-09','MOT16-10','MOT16-11','MOT16-13']
SPLITS={'train':['MOT16-02','MOT16-04','MOT16-05','MOT16-10','MOT16-13'],
        'validation':['MOT16-09'],'held_out_test':['MOT16-11']}
COLS=['frame','track_id','left','top','width','height','flag','class_id','visibility']


def size_group(area):
    a=np.asarray(area,dtype=float)
    return np.select([~np.isfinite(a)|(a<=0),a<32**2,a<96**2],['invalid','small','medium'],default='large')


def visibility_group(vis):
    v=np.asarray(vis,dtype=float)
    return np.select([~np.isfinite(v)|(v<0)|(v>1),v==0,v<0.3,v<0.7],
                     ['invalid','fully_occluded','heavily_occluded','partly_occluded'],default='mostly_visible')


def clean_sequence(raw_root,seq,out):
    seq_root=Path(raw_root)/'train'/seq
    ini=configparser.ConfigParser();ini.read(seq_root/'seqinfo.ini')
    if 'Sequence' not in ini:raise FileNotFoundError(seq_root/'seqinfo.ini')
    cfg=ini['Sequence'];W,H,N,FPS=map(int,[cfg['imWidth'],cfg['imHeight'],cfg['seqLength'],cfg['frameRate']])
    original=pd.read_csv(seq_root/'gt/gt.txt',header=None,names=COLS)
    d=original.apply(pd.to_numeric,errors='coerce')
    d.insert(0,'gt_row',np.arange(1,len(d)+1))
    d.insert(0,'sequence',seq)
    d.insert(1,'split',next(k for k,v in SPLITS.items() if seq in v))
    d['xmin_raw']=d.left-1;d['ymin_raw']=d.top-1
    d['xmax_raw']=d.xmin_raw+d.width;d['ymax_raw']=d.ymin_raw+d.height
    d['xmin']=d.xmin_raw.clip(0,W);d['ymin']=d.ymin_raw.clip(0,H)
    d['xmax']=d.xmax_raw.clip(0,W);d['ymax']=d.ymax_raw.clip(0,H)
    d['raw_area']=d.width*d.height
    d['clipped_area']=(d.xmax-d.xmin).clip(lower=0)*(d.ymax-d.ymin).clip(lower=0)
    d['raw_size_group']=size_group(d.raw_area)
    d['size_group']=size_group(d.clipped_area)
    d['visibility_group']=visibility_group(d.visibility)
    # First-failure order matches the midterm logic, with full frame-range validation.
    reason=pd.Series('',index=d.index,dtype='object')
    def reject(mask,label):reason.loc[(reason=='')&mask]=label
    reject(~np.isfinite(d[COLS].to_numpy(dtype=float)).all(axis=1),'nonfinite_field')
    reject(d.flag!=1,'ignored_flag')
    reject(d.class_id!=1,'non_pedestrian_class')
    reject((d.frame%1!=0)|(d.track_id%1!=0)|(d.track_id<1)|(d.frame<1)|(d.frame>N),'invalid_frame_or_identity')
    reject(~d.visibility.between(0,1),'invalid_visibility')
    reject((d.width<=0)|(d.height<=0)|(d.xmax<=d.xmin)|(d.ymax<=d.ymin),'invalid_box')
    d['rejection_reason']=reason;d['is_detection_eligible']=reason==''
    d['was_clipped']=~np.isclose(d[['xmin_raw','ymin_raw','xmax_raw','ymax_raw']].to_numpy(),d[['xmin','ymin','xmax','ymax']].to_numpy()).all(axis=1)
    d['image_width']=W;d['image_height']=H
    # Identity keys retain sequence context; they are not ground-truth labels for inference.
    d['identity_key']=seq+':'+d.track_id.map(lambda x:str(int(x)) if pd.notna(x) and float(x).is_integer() else str(x))
    d['image_path']=d.frame.map(lambda f:f'train/{seq}/img1/{int(f):06d}.jpg' if pd.notna(f) and float(f).is_integer() else '')
    d['label']=np.where(d.is_detection_eligible,1,-1)
    # A crop must contain visible pixels. Keep all positive-visibility valid
    # person boxes; do not impose an arbitrary visibility or minimum-height cut.
    d['reid_eligible']=d.is_detection_eligible&(d.visibility>0)
    clean=d[d.is_detection_eligible].copy()
    if clean.duplicated(['sequence','frame','track_id']).any():raise ValueError('Duplicate identity/frame: '+seq)
    clean[['frame','track_id']]=clean[['frame','track_id']].astype('int64')
    (out/'cleaned').mkdir(parents=True,exist_ok=True)
    (out/'all_gt').mkdir(exist_ok=True)
    d.to_csv(out/'all_gt'/f'{seq}_all_gt.csv',index=False)
    clean.to_csv(out/'cleaned'/f'{seq}_cleaned.csv',index=False)
    source_dir=out/'sources'/seq;source_dir.mkdir(parents=True,exist_ok=True)
    for src in ['gt/gt.txt','seqinfo.ini']:shutil.copy2(seq_root/src,source_dir/Path(src).name)
    meta={'sequence':seq,'split':clean['split'].iloc[0],'frames_expected':N,'width':W,'height':H,'fps':FPS,
          'raw_gt_rows':len(d),'retained_boxes':len(clean),'identities':int(clean.track_id.nunique()),
          'excluded_rows':int((~d.is_detection_eligible).sum()),'clipped_boxes':int(clean.was_clipped.sum()),
          'reid_eligible_crops':int(clean.reid_eligible.sum()),
          'frames_with_no_labels':N-clean.frame.nunique()}
    return d,clean,meta


def process_images(raw_root,seq,clean,meta,out,workers=6):
    raw_root=Path(raw_root).resolve();out=Path(out).resolve()
    byframe={int(f):g for f,g in clean.groupby('frame')}
    # Pre-create all identity folders before worker threads start. On Windows,
    # concurrent recursive mkdir calls can race even with exist_ok=True.
    split=str(clean['split'].iloc[0])
    for tid in clean.loc[clean.reid_eligible,'track_id'].unique():
        (out/'reid_crops'/split/seq/f'id_{int(tid):06d}').mkdir(parents=True,exist_ok=True)
    def one(frame):
        file=Path(raw_root)/f'train/{seq}/img1/{frame:06d}.jpg'
        data=file.read_bytes()
        with Image.open(file) as im:
            im.load()
            if im.size!=(meta['width'],meta['height']):raise ValueError('Image dimension mismatch: '+str(file))
            im=im.convert('RGB')
            manifest=[]
            rows=byframe.get(frame)
            if rows is not None:
                for r in rows[rows.reid_eligible].itertuples():
                    left,top,right,bottom=math.floor(r.xmin),math.floor(r.ymin),math.ceil(r.xmax),math.ceil(r.ymax)
                    crop=im.crop((left,top,right,bottom)).resize((64,128),Image.Resampling.BILINEAR)
                    rel=Path('reid_crops')/r.split/seq/f'id_{r.track_id:06d}'/f'{frame:06d}.jpg'
                    dest=out/rel
                    crop.save(dest,quality=95,subsampling=0)
                    manifest.append({'crop_path':rel.as_posix(),'sequence':seq,'split':r.split,'frame':frame,
                      'track_id':r.track_id,'identity_key':r.identity_key,'source_image':r.image_path,
                      'xmin':r.xmin,'ymin':r.ymin,'xmax':r.xmax,'ymax':r.ymax,
                      'crop_left':left,'crop_top':top,'crop_right':right,'crop_bottom':bottom,
                      'visibility':r.visibility,'size_group':r.size_group,'visibility_group':r.visibility_group,
                      'height':128,'width':64,'color':'RGB','sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
        audit={'sequence':seq,'frame':frame,'path':f'train/{seq}/img1/{frame:06d}.jpg',
               'width':meta['width'],'height':meta['height'],'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        return manifest,audit
    crops=[];images=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(m,a) in enumerate(pool.map(one,range(1,meta['frames_expected']+1)),1):
            crops.extend(m);images.append(a)
            if i%200==0:print(f'{seq}: decoded {i}/{meta["frames_expected"]}, crops {len(crops)}',flush=True)
    if len(images)!=meta['frames_expected']:raise ValueError('Incomplete sequence')
    return crops,images


def target_candidates(clean_all,out):
    d=clean_all.copy()
    d['near_count']=0;d['max_person_iou']=0.
    for _,g in d.groupby(['sequence','frame'],sort=False):
        b=g[['xmin','ymin','xmax','ymax']].to_numpy(float)
        c=(b[:,:2]+b[:,2:])/2
        wh=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2]))
        inter=wh[:,:,0]*wh[:,:,1]
        area=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
        iou=inter/np.maximum(area[:,None]+area[None,:]-inter,1e-9)
        dist=np.linalg.norm(c[:,None,:]-c[None,:,:],axis=2)
        height=np.minimum((b[:,3]-b[:,1])[:,None],(b[:,3]-b[:,1])[None,:])
        near=(iou>=0.1)|(dist<=0.75*height)
        np.fill_diagonal(near,False);np.fill_diagonal(iou,0)
        d.loc[g.index,'near_count']=near.sum(axis=1)
        d.loc[g.index,'max_person_iou']=iou.max(axis=1)
    records=[]
    for (seq,tid),g in d.groupby(['sequence','track_id']):
        g=g.sort_values('frame')
        interior=(g.xmin>0)&(g.ymin>0)&(g.xmax<g.image_width)&(g.ymax<g.image_height)
        occ=(g.visibility<0.5)&interior&(g.max_person_iou>=0.1)
        # Require a 3-frame run to reduce isolated annotation noise.
        frames=g.loc[occ,'frame'].to_numpy(int)
        runs=[]
        for f in frames:
            if runs and f==runs[-1][-1]+1:runs[-1].append(int(f))
            else:runs.append([int(f)])
        events=[r for r in runs if len(r)>=3]
        valid=len(g)>=100 and bool(events) and (g.near_count>0).any()
        if not valid:continue
        event=max(events,key=len)
        before=g[(g.frame<event[0])&(g.visibility>=0.7)]
        after=g[(g.frame>event[-1])&(g.visibility>=0.7)]
        reacquisition=not before.empty and not after.empty
        records.append({'sequence':seq,'split':g['split'].iloc[0],'track_id':int(tid),
          'identity_key':f'{seq}:{int(tid)}','start_frame':int(g.frame.min()),'end_frame':int(g.frame.max()),
          'annotated_frames':len(g),'span_frames':int(g.frame.max()-g.frame.min()+1),
          'coverage_ratio':len(g)/(g.frame.max()-g.frame.min()+1),
          'mean_visibility':float(g.visibility.mean()),'minimum_visibility':float(g.visibility.min()),
          'near_other_people_frames':int((g.near_count>0).sum()),'occlusion_proxy_frames':int(occ.sum()),
          'occlusion_event_start':event[0],'occlusion_event_end':event[-1],
          'visible_before_and_after':reacquisition,
          'suggested_demo_start':max(int(g.frame.min()),event[0]-60),
          'suggested_demo_end':min(int(g.frame.max()),event[-1]+60),
          'score':len(g)+50*int(reacquisition)+min(int(occ.sum()),100)})
    result=pd.DataFrame(records).sort_values(['score','annotated_frames'],ascending=False)
    result['rank_within_sequence']=result.groupby('sequence').cumcount()+1
    result.to_csv(out/'target_candidates.csv',index=False)
    enriched=d[['sequence','frame','track_id','near_count','max_person_iou']]
    enriched.to_csv(out/'target_proximity_evidence.csv',index=False)
    preferred=result[result['split']=='held_out_test'].head(3)
    chosen=preferred if len(preferred) else result.head(3)
    (out/'target_candidates.json').write_text(json.dumps({'selection_type':'GT-only illustrative target selection, not model tuning',
      'occlusion_definition':'visibility<0.5, box strictly inside image, person IoU>=0.1, >=3 consecutive frames; proxy requires visual confirmation',
      'near_definition':'person IoU>=0.1 OR center distance<=0.75*minimum pair height',
      'minimum_track_frames':100,'preferred':json.loads(chosen.to_json(orient='records'))},indent=2),encoding='utf-8')
    return result


def main(raw_root,output,workers=6,annotations_only=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    split={'schema_version':1,'source_dataset':'MOT16 official training split','train':SPLITS['train'],
           'validation':SPLITS['validation'],'held_out_test':SPLITS['held_out_test'],
           'confirmation':{'owner':'Josh','status':'pending final check','confirmed':False},
           'held_out_test_note':'MOT16-11 is held out from the PUBLIC TRAINING data; it is not the official MOT16 test split.',
           'identity_scope':'sequence:track_id; sequence-disjoint split does not guarantee real-world people never recur across videos',
           'rules':{'detector':{'flag':1,'class_id':1,'min_visibility':None,'coordinates':'MOT 1-based xywh to 0-based clipped xyxy'},
                    'reid':{'min_visibility_exclusive':0,'min_clipped_height_px':None,'height':128,'width':64,'color':'RGB'},
                    'size_group':{'basis':'clipped box area in original image pixels','small':'0 < area < 1024','medium':'1024 <= area < 9216','large':'area >= 9216'},
                    'visibility_group':{'fully_occluded':'visibility == 0','heavily_occluded':'0 < visibility < 0.3','partly_occluded':'0.3 <= visibility < 0.7','mostly_visible':'0.7 <= visibility <= 1'}}}
    (out/'split.json').write_text(json.dumps(split,indent=2),encoding='utf-8')
    allrows=[];cleans=[];metas=[];allcrops=[];image_audit=[]
    for seq in SEQUENCES:
        raw,clean,meta=clean_sequence(raw_root,seq,out)
        allrows.append(raw);cleans.append(clean);metas.append(meta)
        print('Cleaned',seq,meta['retained_boxes'],'boxes',flush=True)
        if not annotations_only:
            m,a=process_images(raw_root,seq,clean,meta,out,workers)
            allcrops.extend(m);image_audit.extend(a)
    allgt=pd.concat(allrows,ignore_index=True);clean=pd.concat(cleans,ignore_index=True)
    stats=pd.DataFrame(metas);stats.to_csv(out/'dataset_statistics.csv',index=False)
    clean.groupby(['sequence','split','size_group']).size().rename('boxes').reset_index().to_csv(out/'size_group_statistics.csv',index=False)
    clean.groupby(['sequence','split','visibility_group']).size().rename('boxes').reset_index().to_csv(out/'visibility_group_statistics.csv',index=False)
    for split_name,sequences in SPLITS.items():
        pd.DataFrame([{'sequence':seq,'frame':f,'image_path':f'train/{seq}/img1/{f:06d}.jpg'} for seq in sequences for f in range(1,next(m['frames_expected'] for m in metas if m['sequence']==seq)+1)]).to_csv(out/f'{split_name}_frames.csv',index=False)
    targets=target_candidates(clean,out)
    summary={'sequences':7,'source_frames':int(stats.frames_expected.sum()),'raw_gt_rows':len(allgt),
             'clean_boxes':len(clean),'sequence_scoped_identities':int(clean.identity_key.nunique()),
             'excluded_rows':int((~allgt.is_detection_eligible).sum()),'clipped_boxes':int(clean.was_clipped.sum()),
             'eligible_reid_crops':int(clean.reid_eligible.sum()),'target_candidates':len(targets),
             'images_decoded':len(image_audit),'crops_written':len(allcrops),'annotation_only':annotations_only}
    if not annotations_only:
        manifest=pd.DataFrame(allcrops).sort_values(['split','sequence','track_id','frame']).reset_index(drop=True)
        train_ids=sorted(manifest.loc[manifest['split']=='train','identity_key'].unique())
        mapping={key:i for i,key in enumerate(train_ids)}
        manifest['train_identity_label']=manifest.identity_key.map(mapping).fillna(-1).astype(int)
        manifest['identity_crop_count']=manifest.groupby('identity_key').identity_key.transform('size')
        manifest['usable_as_positive_pair']=manifest.identity_crop_count>=2
        manifest.to_csv(out/'reid_manifest.csv',index=False)
        (out/'reid_train_identity_map.json').write_text(json.dumps(mapping,indent=2),encoding='utf-8')
        pd.DataFrame(image_audit).to_csv(out/'image_validation.csv',index=False)
        assert len(allcrops)==int(clean.reid_eligible.sum())
        assert len(image_audit)==5316
        sets={k:set(manifest.loc[manifest['split']==k,'identity_key']) for k in SPLITS}
        assert not sets['train']&sets['validation'] and not sets['train']&sets['held_out_test']
    assert len(allgt)==len(clean)+summary['excluded_rows']
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--annotations-only',action='store_true')
    a=p.parse_args();main(a.raw_root,a.output,a.workers,a.annotations_only)
