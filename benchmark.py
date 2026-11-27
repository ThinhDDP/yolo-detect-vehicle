"""Rendering-free YOLO26s/O-Quickhull benchmarks for the existing traffic project."""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path
import time
from collections import Counter
import numpy as np

IMAGE_SUFFIXES={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
TRAFFIC_FIELDS=['source_frame','repeat','mode_order','width','height','vehicles_yolo',
                'vehicles_combined','motorcycles','components','input_points','hull_vertices',
                'yolo_only_ms','combined_predict_ms','point_extraction_ms','hull_ms',
                'combined_ms','paired_delta_ms','geometry_check_passed']
GEOMETRY_FIELDS=['case','n_requested','n_unique','repeat','seed','input_sha256',
                 'hull_ms','hull_vertices','reference_extreme_points',
                 'extreme_set_match','point_containment_passed','containment_points_checked']


def sha256(path):
    path=Path(path)
    if not path.is_file():return None
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def save_json(path,value):
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(f'Not JSON serializable: {type(v)}')
    Path(path).write_text(json.dumps(value,indent=2,default=convert,allow_nan=False))


def stats(values):
    a=np.asarray(list(values),float)
    a=a[np.isfinite(a)]
    if not len(a):return None
    return dict(samples=int(a.size),mean=float(a.mean()),median=float(np.median(a)),
                p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),
                std=float(a.std()),minimum=float(a.min()),maximum=float(a.max()))

def shape_pixel_area(hulls):
    """Pixel-center area of the UNION of exact rectilinear component shapes.

    Integer coordinates are pixel centers, consistent with the YOLO mask.
    Closed boundaries count. Row bands avoid allocating a frame-sized raster;
    no clipping to the original mask, box or source frame is performed.
    This is digital occupied-pixel area, not continuous shoelace area.
    """
    polygons=[];events=set()
    for hull in hulls:
        p=np.asarray(hull,float).reshape(-1,2)
        if not len(p):continue
        if not np.isfinite(p).all():raise ValueError('Nonfinite shape vertices')
        for a,z in zip(p,np.roll(p,-1,axis=0)):
            if a[0]!=z[0] and a[1]!=z[1]:raise ValueError('Expected exact rectilinear shape')
        polygons.append(p)
        for y in p[:,1]:
            events.add(int(np.ceil(y)));events.add(int(np.floor(y))+1)
    area=0
    for y,next_y in zip(sorted(events),sorted(events)[1:]):
        if next_y<=y:continue
        intervals=[]
        for p in polygons:
            crossing=[]
            for a,z in zip(p,np.roll(p,-1,axis=0)):
                if a[0]==z[0]:
                    if (a[1]>y)!=(z[1]>y):crossing.append(float(a[0]))
                    if min(a[1],z[1])<=y<=max(a[1],z[1]) and a[0]==np.rint(a[0]):
                        x=int(a[0]);intervals.append((x,x))
                if a[1]==z[1] and a[1]==y:
                    lo=int(np.ceil(min(a[0],z[0])));hi=int(np.floor(max(a[0],z[0])))
                    if lo<=hi:intervals.append((lo,hi))
            crossing.sort()
            if len(crossing)%2:raise ValueError('Invalid closed shape crossings')
            for left,right in zip(crossing[::2],crossing[1::2]):
                lo=int(np.ceil(left));hi=int(np.floor(right))
                if lo<=hi:intervals.append((lo,hi))
        merged=[]
        for lo,hi in sorted(intervals):
            if merged and lo<=merged[-1][1]+1:merged[-1][1]=max(hi,merged[-1][1])
            else:merged.append([lo,hi])
        area+=(next_y-y)*sum(hi-lo+1 for lo,hi in merged)
    return int(area)


def tightness_metrics(mask_pixels,hulls):
    area=shape_pixel_area(hulls)
    return dict(shape_area_px=area,tightness=float(mask_pixels/area) if area else None,
                tightness_status='ok' if area else 'zero_shape_area')


def summarize_tightness(rows):
    """Count each frame/detection once, so repeats don't inflate area evidence."""
    observations={}
    for row in sorted(rows,key=lambda r:r.get('repeat',0)):
        if row.get('tightness') is None or not row.get('shape_area_px'):continue
        key=(row.get('source_frame',0),row.get('detection_index',0))
        observations.setdefault(key,row)
    values=list(observations.values());ratios=stats(r['tightness'] for r in values)
    denominator=sum(r['shape_area_px'] for r in values)
    return dict(tightness_observations=len(values),
                mean_tightness=None if ratios is None else ratios['mean'],
                median_tightness=None if ratios is None else ratios['median'],
                pooled_tightness=sum(r['mask_pixels'] for r in values)/denominator if denominator else None)


TIGHTNESS_DEFINITION={
    'formula':'tightness = YOLO mask occupied pixels / algorithm shape occupied pixels',
    'shape_area':'Union of exact unsmoothed component hulls, sampled at integer pixel centers, including boundaries',
    'zero_denominator':'null/blank, never infinity or a fabricated zero',
    'aggregation':'mean/median per observation and pooled sum(mask pixels)/sum(shape pixels); repeats deduplicated',
    'interpretation':'Not IoU or ground-truth accuracy. Ratios above 1 are retained: a sparse-point hull may exclude dense mask pixels.',
    'timing':'Area and ratio calculations occur outside algorithm timers.'}


def time_stage(fn,synchronize=lambda:None):
    synchronize()
    start=time.perf_counter_ns()
    result=fn()
    synchronize()
    return result,(time.perf_counter_ns()-start)/1e6


def contains_points(points,polygon):
    """Closed rectilinear polygon/path membership; validation, never timed."""
    p=np.asarray(points,float).reshape(-1,2)
    poly=np.asarray(polygon,float).reshape(-1,2)
    interior=np.zeros(len(p),bool);edge=interior.copy()
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        low=np.minimum(a,b);high=np.maximum(a,b)
        bounded=np.all((p>=low-1e-7)&(p<=high+1e-7),axis=1)
        if a[0]==b[0]:
            edge |= bounded & (np.abs(p[:,0]-a[0])<1e-7)
            interior ^= ((a[1]>p[:,1]) != (b[1]>p[:,1])) & (p[:,0]<a[0])
        elif a[1]==b[1]:edge |= bounded & (np.abs(p[:,1]-a[1])<1e-7)
        else:raise ValueError('Hull has non-rectilinear edges')
    return interior|edge


def build_hulls(groups):
    """Same point adapter as the project, without validation or rendering.

    Includes array conversion, image-to-Cartesian y flip, hull_polygon()'s
    deduplication/endpoint discovery/O-Quickhull/reconstruction, and return flip.
    """
    from orthogonal_hull import hull_polygon
    outputs=[]
    for group in groups:
        p=np.asarray(group['points_xy'],dtype=float).reshape(-1,2).copy()
        if not len(p):continue
        p[:,1]*=-1
        hull=hull_polygon(p)
        hull[:,1]*=-1
        outputs.append(hull)
    return outputs


def check_hulls(groups,hulls):
    nonempty=[g for g in groups if len(g['points_xy'])]
    return len(nonempty)==len(hulls) and all(
        contains_points(g['points_xy'],h).all() for g,h in zip(nonempty,hulls))


def extract_groups(result):
    """Real polygon conversion + CPU transfer + per-component grouping stage.

    Uses the existing traffic.py adapter; no RLE, display dots or smoothing.
    Model prediction must have retina_masks=True for original coordinates.
    """
    from traffic import group_boundary_points
    if result.boxes is None or len(result.boxes)==0:return [],[]
    if result.masks is None:raise RuntimeError('An instance-segmentation checkpoint is required')
    if tuple(result.masks.data.shape[1:])!=tuple(result.orig_shape):
        raise RuntimeError('Expected original-resolution masks: use retina_masks=True')
    polygons=result.masks.xy
    if len(polygons)!=len(result.boxes):raise RuntimeError('Mask/detection count mismatch')
    boxes=result.boxes.xyxy.cpu().numpy()
    classes=result.boxes.cls.cpu().numpy().astype(int)
    groups=[]
    for i,box in enumerate(boxes):
        h,w=result.orig_shape
        x1,y1=np.floor(box[:2]).astype(int)
        x2,y2=np.ceil(box[2:]).astype(int)
        x1,y1=max(0,x1),max(0,y1);x2,y2=min(w,x2),min(h,y2)
        mask=result.masks.data[i,y1:y2,x1:x2].cpu().numpy()>0.5
        groups.extend(group_boundary_points(mask,polygons[i],(x1,y1)))
    return groups,classes.tolist()


def paired_trial(predict,frame,synchronize,combined_first=False):
    """Two separate predictions on the identical frame; randomized mode order.

    Stores neither result during the other mode, avoiding doubled GPU result
    memory. Counters and all geometry validation occur outside timed regions.
    """
    values={};details={}
    def baseline():
        result,elapsed=time_stage(lambda:predict(frame),synchronize)
        values['yolo_only_ms']=elapsed
        details['vehicles_yolo']=0 if result.boxes is None else len(result.boxes)
        del result
    def combined():
        synchronize();start=time.perf_counter_ns()
        result,predict_ms=time_stage(lambda:predict(frame),synchronize)
        (groups,classes),extraction_ms=time_stage(lambda:extract_groups(result))
        hulls,hull_ms=time_stage(lambda:build_hulls(groups))
        total_ms=(time.perf_counter_ns()-start)/1e6
        values.update(combined_predict_ms=predict_ms,point_extraction_ms=extraction_ms,
                      hull_ms=hull_ms,combined_ms=total_ms)
        details.update(vehicles_combined=0 if result.boxes is None else len(result.boxes),
                       motorcycles=sum(c==predict.motorcycle_id for c in classes),
                       components=len(groups),input_points=sum(len(g['points_xy']) for g in groups),
                       hull_vertices=sum(len(h) for h in hulls),
                       geometry_check_passed=bool(check_hulls(groups,hulls)))
        del result
    for fn in ([combined,baseline] if combined_first else [baseline,combined]):fn()
    return dict(**values,**details,paired_delta_ms=values['combined_ms']-values['yolo_only_ms'],
                mode_order='combined,yolo' if combined_first else 'yolo,combined')


def summarize_traffic(rows):
    timings={key:stats(r[key] for r in rows) for key in
             ['yolo_only_ms','combined_predict_ms','point_extraction_ms','hull_ms','combined_ms','paired_delta_ms']}
    count=len(rows)
    only=sum(r['yolo_only_ms'] for r in rows)
    combined=sum(r['combined_ms'] for r in rows)
    return dict(timing_ms=timings,
                compute_only_fps=dict(yolo=count*1000/only if only else None,
                                      yolo_plus_hull=count*1000/combined if combined else None),
                aggregate_combined_slowdown_ratio=combined/only if only else None,
                paired_mean_change_percent=(combined/only-1)*100 if only else None,
                frames=len({r['source_frame'] for r in rows}),trials=count,
                geometry_check_failures=sum(not r['geometry_check_passed'] for r in rows),
                detection_count_mismatches=sum(r['vehicles_yolo']!=r['vehicles_combined'] for r in rows),
                latency_by_workload=[dict(minimum_components=lo,maximum_components=hi,
                    combined_ms=stats(r['combined_ms'] for r in rows if lo<=r['components']<=hi),
                    hull_ms=stats(r['hull_ms'] for r in rows if lo<=r['components']<=hi))
                    for lo,hi in [(0,0),(1,25),(26,100),(101,1000000)]],
                accuracy_measured=False,
                interpretation='Prediction API latency includes preprocessing/model/postprocessing. '
                    'Combined adds actual polygon extraction/grouping and exact hulls. '
                    'No rendering, artificial dots, smoothing, input decoding, validation or output IO is timed. '
                    'FPS is serialized compute-only capacity, not live-camera or rendered-video FPS. '
                    'Repeated frames and within-frame trials are correlated; percentiles are descriptive.')


def iter_frames(source,limit=60,stride=1):
    import cv2
    path=Path(source)
    if path.is_dir():
        paths=sorted(p for p in path.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:raise ValueError('Image directory is empty')
        for selected,(index,p) in enumerate((i,p) for i,p in enumerate(paths) if i%stride==0):
            if selected>=limit:return
            image=cv2.imread(str(p))
            if image is None:raise ValueError(f'Could not decode {p.name}')
            yield index,image
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        image=cv2.imread(str(path))
        if image is None:raise ValueError('Could not decode image')
        yield 0,image
    else:
        if not path.is_file():raise ValueError('Use a local video, image or image directory')
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():raise ValueError('Could not open local video')
        index=selected=0
        try:
            while selected<limit:
                ok,image=cap.read()
                if not ok:break
                if index%stride==0:
                    yield index,image;selected+=1
                index+=1
        finally:cap.release()


def synchronize_model(model):
    import torch
    device=next(model.model.parameters()).device
    if device.type=='cuda':torch.cuda.synchronize(device)
    elif device.type=='mps':torch.mps.synchronize()


def load_model(args):
    import torch
    import ultralytics
    from ultralytics import YOLO
    if Path(args.model).suffix.lower()!='.pt':
        raise ValueError('This benchmark supports PyTorch .pt segmentation checkpoints')
    torch.manual_seed(args.seed)
    if args.torch_threads:torch.set_num_threads(args.torch_threads)
    start=time.perf_counter_ns();model=YOLO(args.model)
    loading_ms=(time.perf_counter_ns()-start)/1e6
    if model.task!='segment':raise ValueError('Use YOLO instance-segmentation weights')
    ids={name:i for i,name in model.names.items()}
    missing=set(args.classes)-ids.keys()
    if missing:raise ValueError(f'Classes absent from model: {sorted(missing)}')
    metadata=dict(torch_version=torch.__version__,ultralytics_version=ultralytics.__version__,
                  torch_threads=torch.get_num_threads(),model_initialization_ms=loading_ms,
                  checkpoint_sha256=sha256(getattr(model,'ckpt_path',args.model)),
                  selected_class_ids={name:ids[name] for name in args.classes})
    return model,[ids[name] for name in args.classes],metadata


def run_traffic(args,out):
    import cv2
    cv2.setNumThreads(args.cv_threads)
    model,class_ids,model_metadata=load_model(args)
    kwargs=dict(imgsz=args.imgsz,conf=args.conf,iou=args.iou,max_det=args.max_det,
                classes=class_ids,retina_masks=True,agnostic_nms=False,verbose=False)
    if args.device is not None:kwargs['device']=args.device
    def predict(frame):return model.predict(frame,**kwargs)[0]
    predict.motorcycle_id=next((i for i,n in model.names.items() if n=='motorcycle'),-1)
    stream=iter_frames(args.source,args.frames,args.stride)
    first=next(stream,None)
    if first is None:raise ValueError('Source has no frames')
    # Even warmup=0 does one setup call: metadata/API/device initialization
    # cannot be fairly allocated to just one of the two paired modes.
    warmups=max(1,args.warmup)
    for _ in range(warmups):
        result=predict(first[1]);groups,_=extract_groups(result);build_hulls(groups);del result
    synchronize_model(model)
    rng=np.random.default_rng(args.seed)
    rows=[];frame_hashes=[]
    with (out/'traffic_trials.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=TRAFFIC_FIELDS);writer.writeheader()
        for index,frame in itertools.chain([first],stream):
            frame_hashes.append(dict(source_frame=index,decoded_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest()))
            for repeat in range(args.repeats):
                row=paired_trial(predict,frame,lambda:synchronize_model(model),bool(rng.integers(2)))
                row.update(source_frame=index,repeat=repeat,width=frame.shape[1],height=frame.shape[0])
                writer.writerow(row);rows.append(row)
            if len(frame_hashes)%10==0:print(f'{len(frame_hashes)} frames benchmarked',flush=True)
    device=next(model.model.parameters()).device
    model_metadata.update(actual_device=str(device),cv_threads=cv2.getNumThreads(),warmup_calls=warmups)
    if device.type=='cuda':
        import torch
        model_metadata['gpu_name']=torch.cuda.get_device_name(device)
    save_json(out/'environment.json',{**environment(args),**model_metadata})
    save_json(out/'sampled_frames.json',frame_hashes)
    report=summarize_traffic(rows)
    save_json(out/'traffic_summary.json',report)
    write_report(out,'Traffic benchmark',report)


VEHICLE_OBJECT_FIELDS=['source_frame','repeat','detection_index','class_id','vehicle_type',
    'mask_pixels','bbox_width','bbox_height','components','input_points','hull_vertices',
    'hull_ms','geometry_check_passed','status','shape_area_px','tightness','tightness_status']
VEHICLE_FRAME_FIELDS=['source_frame','repeat','width','height','detections','vehicle_counts',
    'yolo_ms','point_extraction_ms','hull_sum_ms','hull_loop_ms','combined_ms']
VEHICLE_SUMMARY_FIELDS=['vehicle_type','frame_observations','frames_present','object_trials',
    'timed_hull_trials','mean_points','median_points','mean_mask_pixels','mean_components',
    'mean_hull_ms','median_hull_ms','p95_hull_ms','geometry_check_failures',
    'tightness_observations','mean_tightness','median_tightness','pooled_tightness']


def extract_instances(result,names):
    """Keep class/instance association while using the project's point adapter."""
    from traffic import group_boundary_points
    if result.boxes is None or len(result.boxes)==0:return []
    if result.masks is None:raise RuntimeError('Use an instance-segmentation checkpoint')
    if tuple(result.masks.data.shape[1:])!=tuple(result.orig_shape):
        raise RuntimeError('Expected original-resolution masks (retina_masks=True)')
    polygons=result.masks.xy
    boxes=result.boxes.xyxy.cpu().numpy()
    classes=result.boxes.cls.cpu().numpy().astype(int)
    if len(polygons)!=len(boxes):raise RuntimeError('Mask/detection count mismatch')
    instances=[];h,w=result.orig_shape
    for index,(box,cls) in enumerate(zip(boxes,classes)):
        x1,y1=np.floor(box[:2]).astype(int);x2,y2=np.ceil(box[2:]).astype(int)
        x1,y1=max(0,x1),max(0,y1);x2,y2=min(w,x2),min(h,y2)
        mask=result.masks.data[index,y1:y2,x1:x2].cpu().numpy()>0.5
        groups=group_boundary_points(mask,polygons[index],(x1,y1))
        instances.append(dict(detection_index=index,class_id=int(cls),vehicle_type=names[int(cls)],
            mask_pixels=int(mask.sum()),bbox_width=float(box[2]-box[0]),
            bbox_height=float(box[3]-box[1]),groups=groups))
    return instances


def vehicle_trial(predict,frame,names,synchronize,rng):
    """One shared YOLO pass, class-associated CPU hull jobs in random order."""
    synchronize();start=time.perf_counter_ns()
    result,yolo_ms=time_stage(lambda:predict(frame),synchronize)
    instances,extraction_ms=time_stage(lambda:extract_instances(result,names))
    timed=[];loop_start=time.perf_counter_ns()
    for index in rng.permutation(len(instances)):
        instance=instances[int(index)]
        if instance['groups']:
            hulls,elapsed=time_stage(lambda:build_hulls(instance['groups']))
        else:hulls,elapsed=[],None
        timed.append((instance,hulls,elapsed))
    loop_ms=(time.perf_counter_ns()-loop_start)/1e6
    combined_ms=(time.perf_counter_ns()-start)/1e6
    # All counters, correctness checks and CSV construction follow the timers.
    objects=[]
    for instance,hulls,elapsed in timed:
        groups=instance['groups']
        objects.append({key:value for key,value in instance.items() if key!='groups'} |
            dict(**tightness_metrics(instance['mask_pixels'],hulls),components=len(groups),input_points=sum(len(g['points_xy']) for g in groups),
                 hull_vertices=sum(len(h) for h in hulls),hull_ms=elapsed,
                 geometry_check_passed=bool(check_hulls(groups,hulls)),
                 status='ok' if groups else 'no_visible_points'))
    objects.sort(key=lambda row:row['detection_index'])
    frame_row=dict(width=frame.shape[1],height=frame.shape[0],detections=len(instances),
                   vehicle_counts=json.dumps(dict(Counter(i['vehicle_type'] for i in instances)),sort_keys=True),
                   yolo_ms=yolo_ms,point_extraction_ms=extraction_ms,
                   hull_sum_ms=sum(ms for _,_,ms in timed if ms is not None),
                   hull_loop_ms=loop_ms,combined_ms=combined_ms)
    return frame_row,objects


def summarize_vehicles(frame_rows,objects,vehicle_types):
    summaries=[]
    for name in vehicle_types:
        rows=[r for r in objects if r['vehicle_type']==name]
        latency=stats(r['hull_ms'] for r in rows if r['hull_ms'] is not None)
        points=stats(r['input_points'] for r in rows)
        area=stats(r['mask_pixels'] for r in rows)
        components=stats(r['components'] for r in rows)
        summaries.append(dict(vehicle_type=name,
            frame_observations=sum(r['repeat']==0 for r in rows),
            frames_present=len({r['source_frame'] for r in rows}),object_trials=len(rows),
            timed_hull_trials=0 if latency is None else latency['samples'],
            mean_points=None if points is None else points['mean'],
            median_points=None if points is None else points['median'],
            mean_mask_pixels=None if area is None else area['mean'],
            mean_components=None if components is None else components['mean'],
            mean_hull_ms=None if latency is None else latency['mean'],
            median_hull_ms=None if latency is None else latency['median'],
            p95_hull_ms=None if latency is None else latency['p95'],
            geometry_check_failures=sum(not r['geometry_check_passed'] for r in rows),
            **summarize_tightness([r for r in rows if r['geometry_check_passed']])))
    return dict(vehicles=summaries,tightness_definition=TIGHTNESS_DEFINITION,
        shared_frame_timing_ms={key:stats(r[key] for r in frame_rows) for key in
             ['yolo_ms','point_extraction_ms','hull_sum_ms','hull_loop_ms','combined_ms']},
        frames=len({r['source_frame'] for r in frame_rows}),frame_trials=len(frame_rows),
        accuracy_measured=False,per_class_yolo_latency_available=False,
        interpretation='YOLO timing is shared per frame, not attributable to a vehicle class. '
            'Hull latency is measured separately for each predicted instance, including all of its '
            'components, in randomized job order. Counts at repeat=0 are frame observations, '
            'not unique tracked vehicles; object trials include repeated timings. Missing-class '
            'latencies are null, not zero. Results are conditional on YOLO detections; missed '
            'vehicles do not appear without independent labels. Vehicle hull costs depend on '
            'point count, components and predicted shape, not a class-specific hull algorithm.')


def run_vehicles(args,out):
    import cv2
    cv2.setNumThreads(args.cv_threads)
    model,class_ids,model_metadata=load_model(args)
    kwargs=dict(imgsz=args.imgsz,conf=args.conf,iou=args.iou,max_det=args.max_det,
                classes=class_ids,retina_masks=True,agnostic_nms=False,verbose=False)
    if args.device is not None:kwargs['device']=args.device
    def predict(frame):return model.predict(frame,**kwargs)[0]
    stream=iter_frames(args.source,args.frames,args.stride)
    first=next(stream,None)
    if first is None:raise ValueError('Source has no frames')
    for _ in range(max(1,args.warmup)):
        result=predict(first[1]);instances=extract_instances(result,model.names)
        for instance in instances:build_hulls(instance['groups'])
        del result
    synchronize_model(model)
    rng=np.random.default_rng(args.seed);frame_rows=[];objects=[];hashes=[]
    with (out/'vehicle_frames.csv').open('w',newline='') as ff, \
         (out/'vehicle_objects.csv').open('w',newline='') as of:
        frame_writer=csv.DictWriter(ff,fieldnames=VEHICLE_FRAME_FIELDS);frame_writer.writeheader()
        object_writer=csv.DictWriter(of,fieldnames=VEHICLE_OBJECT_FIELDS);object_writer.writeheader()
        for index,frame in itertools.chain([first],stream):
            hashes.append(dict(source_frame=index,decoded_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest()))
            for repeat in range(args.repeats):
                frame_row,instance_rows=vehicle_trial(predict,frame,model.names,
                                                      lambda:synchronize_model(model),rng)
                frame_row.update(source_frame=index,repeat=repeat)
                frame_writer.writerow(frame_row);frame_rows.append(frame_row)
                for row in instance_rows:
                    row.update(source_frame=index,repeat=repeat)
                    object_writer.writerow(row);objects.append(row)
            if len(hashes)%10==0:print(f'{len(hashes)} frames benchmarked by vehicle type',flush=True)
    report=summarize_vehicles(frame_rows,objects,args.classes)
    with (out/'vehicle_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=VEHICLE_SUMMARY_FIELDS);writer.writeheader()
        writer.writerows(report['vehicles'])
    device=next(model.model.parameters()).device
    model_metadata.update(actual_device=str(device),cv_threads=cv2.getNumThreads(),
                          warmup_calls=max(1,args.warmup))
    if device.type=='cuda':
        import torch
        model_metadata['gpu_name']=torch.cuda.get_device_name(device)
    save_json(out/'environment.json',{**environment(args),**model_metadata})
    save_json(out/'sampled_frames.json',hashes);save_json(out/'vehicle_summary.json',report)
    write_vehicle_report(out,report)


def write_vehicle_report(out,report):
    def number(value):return 'n/a' if value is None else f'{value:.3f}'
    lines=['# Benchmark by predicted vehicle type','',report['interpretation'],'',
        '| Type | Frame observations | Frames present | Hull trials | Mean points | Median tightness | Median hull ms | p95 hull ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in report['vehicles']:
        lines.append(f"| {r['vehicle_type']} | {r['frame_observations']} | {r['frames_present']} | "
                     f"{r['timed_hull_trials']} | {number(r['mean_points'])} | {number(r['median_tightness'])} | "
                     f"{number(r['median_hull_ms'])} | {number(r['p95_hull_ms'])} |")
    lines+=['','## Shared frame timings','',
            '| Stage | Mean ms | Median ms | p95 ms |','| --- | ---: | ---: | ---: |']
    for name,r in report['shared_frame_timing_ms'].items():
        if r:lines.append(f"| {name} | {r['mean']:.3f} | {r['median']:.3f} | {r['p95']:.3f} |")
    lines+=['','No detection accuracy is measured in this mode. Use labeled accuracy mode for per-class precision, recall and AP.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def accuracy_by_vehicle(report,names):
    rows=[]
    box={r['class_name']:r for r in report['box']['per_class']}
    mask={r['class_name']:r for r in report['segmentation']['per_class']}
    for name in names:
        row={'vehicle_type':name,'box_metrics_reported':name in box,'mask_metrics_reported':name in mask}
        for task,lookup in [('box',box),('mask',mask)]:
            for metric in ['precision','recall','ap50','ap50_95']:
                row[f'{task}_{metric}']=lookup.get(name,{}).get(metric)
        rows.append(row)
    return rows

ALGORITHM_NAMES=['oquickhull','sort_scan','pairwise']
ALGORITHM_FIELDS=['source_frame','detection_index','repeat','vehicle_type','algorithm',
    'mask_pixels','components','input_points','largest_component_points','input_sha256',
    'hull_ms','hull_vertices','point_containment_passed','matches_oquickhull','status','error',
    'shape_area_px','tightness','tightness_status']
ALGORITHM_SUMMARY_FIELDS=['vehicle_type','algorithm','frame_observations','trials','valid_trials',
    'skipped_trials','mismatched_trials','failed_trials','mean_points','median_ms','p95_ms',
    'tightness_observations','mean_tightness','median_tightness','pooled_tightness']


def directional_extrema(points,method):
    """Four closed-quadrant maximal sets via independently implemented baselines."""
    p=np.asarray(points,float)
    output=[]
    for signs in [(-1,1),(-1,-1),(1,-1),(1,1)]:
        q=p*signs  # the target quadrant becomes maximize x and y
        if method=='sort_scan':
            order=np.lexsort((-q[:,1],-q[:,0]))
            y=q[order,1]
            previous=np.r_[-np.inf,np.maximum.accumulate(y)[:-1]]
            output.append(p[order[y>previous]])
        elif method=='pairwise':
            chosen=[]
            for i,point in enumerate(q):
                dominated=np.all(q>=point,axis=1)&np.any(q>point,axis=1)
                if not dominated.any():chosen.append(p[i])
            output.append(np.asarray(chosen,float).reshape(-1,2))
        else:raise ValueError(f'Unknown extrema method: {method}')
    return output


def reconstruct_orthogonal_boundary(points,quadrants):
    """Same endpoint/right-elbow convention as the project's connected hull.

    This shared baseline reconstruction consumes independently found extreme
    sets. It does not call the O-Quickhull routine or use a Euclidean hull.
    """
    p=points;x,y=p.T
    top=p[y==y.max()];bottom=p[y==y.min()]
    left=p[x==x.min()];right=p[x==x.max()]
    pairs=[(top[np.argmin(top[:,0])],left[np.argmax(left[:,1])]),
           (left[np.argmin(left[:,1])],bottom[np.argmin(bottom[:,0])]),
           (bottom[np.argmax(bottom[:,0])],right[np.argmin(right[:,1])]),
           (right[np.argmax(right[:,1])],top[np.argmax(top[:,0])])]
    chain=[]
    for (a,z),extreme in zip(pairs,quadrants):
        low=np.minimum(a,z);high=np.maximum(a,z)
        interior=extreme[np.all((extreme>low)&(extreme<high),axis=1)]
        if len(interior):
            interior=interior[np.argsort(interior[:,0])]
            if z[0]<a[0]:interior=interior[::-1]
        chain.extend([a,*interior,z])
    vertices=[]
    for a,z in zip(chain,chain[1:]+chain[:1]):
        if not vertices or not np.array_equal(vertices[-1],a):vertices.append(a)
        dx,dy=z-a
        if dx!=0 and dy!=0:
            elbow=np.array([z[0],a[1]]) if dx*dy<0 else np.array([a[0],z[1]])
            vertices.append(elbow)
    if len(vertices)>1 and np.array_equal(vertices[0],vertices[-1]):vertices.pop()
    return np.asarray(vertices,float).reshape(-1,2)


def baseline_polygon(points,method):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():
        raise ValueError('Expected finite Nx2 points')
    p=np.unique(p,axis=0)
    if len(p)<2:return p
    return reconstruct_orthogonal_boundary(p,directional_extrema(p,method))


def build_algorithm_hulls(groups,algorithm):
    if algorithm=='oquickhull':return build_hulls(groups)
    hulls=[]
    for group in groups:
        p=np.asarray(group['points_xy'],float).reshape(-1,2).copy()
        if not len(p):continue
        p[:,1]*=-1
        hull=baseline_polygon(p,algorithm);hull[:,1]*=-1
        hulls.append(hull)
    return hulls


def boundary_signature(polygon):
    """Traversal-independent exact boundary equality, including line paths.

    Merges collinear boundary intervals so harmless redundant vertices don't
    cause false mismatches. Coordinates are compared exactly, not rasterized.
    """
    p=np.asarray(polygon,float).reshape(-1,2)
    if not len(p):return ()
    if len(p)==1:return (('point',float(p[0,0]),float(p[0,1])),)
    intervals={}
    for a,z in zip(p,np.roll(p,-1,axis=0)):
        if np.array_equal(a,z):continue
        if a[0]==z[0]:key=('vertical',float(a[0]));span=sorted([float(a[1]),float(z[1])])
        elif a[1]==z[1]:key=('horizontal',float(a[1]));span=sorted([float(a[0]),float(z[0])])
        else:raise ValueError('Non-orthogonal output')
        intervals.setdefault(key,[]).append(span)
    if not intervals:return (('point',float(p[0,0]),float(p[0,1])),)
    signature=[]
    for key,spans in sorted(intervals.items()):
        merged=[]
        for lo,hi in sorted(spans):
            if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
            else:merged.append([lo,hi])
        signature.extend((key[0],key[1],lo,hi) for lo,hi in merged)
    return tuple(signature)


def same_boundaries(a,b):
    return len(a)==len(b) and all(boundary_signature(x)==boundary_signature(y) for x,y in zip(a,b))


def instance_hash(instance):
    digest=hashlib.sha256()
    for group in instance['groups']:
        p=np.asarray(group['points_xy'],dtype='<f8').reshape(-1,2)
        digest.update(np.asarray(p.shape,dtype='<i8').tobytes());digest.update(p.tobytes())
    return digest.hexdigest()


def algorithm_trials(instances,algorithms,repeats,rng,pairwise_limit=1000,visual_outputs=None):
    """Freeze/hash inputs, shuffle timed jobs, then validate all outputs.

    Reuse a timed O-Quickhull output as the boundary reference rather than
    pre-running that algorithm on every object and warming its caches first.
    """
    metadata={}
    for index,instance in enumerate(instances):
        groups=instance['groups']
        metadata[index]=dict(input_sha256=instance_hash(instance),
            components=len(groups),input_points=sum(len(g['points_xy']) for g in groups),
            largest_component_points=max([len(g['points_xy']) for g in groups],default=0))
    jobs=[(i,algorithm,repeat) for i in range(len(instances)) for algorithm in algorithms for repeat in range(repeats)]
    pending=[];references={}
    for job_index in rng.permutation(len(jobs)):
        index,algorithm,repeat=jobs[int(job_index)]
        instance=instances[index];groups=instance['groups'];meta=metadata[index]
        row=dict(detection_index=instance['detection_index'],repeat=repeat,
            vehicle_type=instance['vehicle_type'],algorithm=algorithm,mask_pixels=instance['mask_pixels'],
            **meta,hull_ms=None,hull_vertices=None,point_containment_passed=None,
            matches_oquickhull=None,status='ok',error='',shape_area_px=None,tightness=None,tightness_status='unavailable')
        hulls=None
        if not meta['input_points']:row['status']='no_visible_points'
        elif algorithm=='pairwise' and meta['largest_component_points']>pairwise_limit:
            row['status']='skipped_pairwise_limit'
        else:
            try:
                hulls,elapsed=time_stage(lambda:build_algorithm_hulls(groups,algorithm))
                row.update(hull_ms=elapsed,hull_vertices=sum(len(p) for p in hulls))
                if algorithm=='oquickhull' and index not in references:references[index]=hulls
            except Exception as error:
                row['status']='error';row['error']=str(error)[:200]
        pending.append((index,row,hulls))
    # These checks deliberately follow ALL timers, not just their own timer.
    area_cache={}
    for index,row,hulls in pending:
        if row['status']!='ok':continue
        try:
            row['point_containment_passed']=bool(check_hulls(instances[index]['groups'],hulls))
            if index not in references:row['status']='reference_error'
            else:row['matches_oquickhull']=same_boundaries(references[index],hulls)
            if not row['point_containment_passed']:row['status']='containment_failed'
            elif row['matches_oquickhull'] is False:row['status']='boundary_mismatch'
            # Expensive metrics run after every algorithm timer. Equal boundary
            # signatures share the same digital area without recomputing it.
            key=(index,tuple(boundary_signature(p) for p in hulls))
            if key not in area_cache:
                area_cache[key]=tightness_metrics(row['mask_pixels'],hulls)
            row.update(area_cache[key])
        except Exception as error:
            row['status']='error';row['error']=str(error)[:200]
    if visual_outputs is not None:
        # Capture actual repeat-0 outputs only AFTER all timed work/checks.
        for _,row,hulls in pending:
            if row['repeat']==0:
                visual_outputs.append(dict(detection_index=row['detection_index'],algorithm=row['algorithm'],
                    status=row['status'],tightness=row['tightness'],shape_area_px=row['shape_area_px'],
                    hulls=[] if hulls is None else [p.copy() for p in hulls]))
    return [row for _,row,_ in pending]


def summarize_algorithms(rows,vehicle_types,algorithms):
    summaries=[];paired=[]
    for name in vehicle_types:
        for algorithm in algorithms:
            selected=[r for r in rows if r['vehicle_type']==name and r['algorithm']==algorithm]
            valid=[r for r in selected if r['status']=='ok']
            timing=stats(r['hull_ms'] for r in valid)
            points=stats(r['input_points'] for r in selected)
            summaries.append(dict(vehicle_type=name,algorithm=algorithm,
                frame_observations=len({(r['source_frame'],r['detection_index']) for r in selected}),
                trials=len(selected),valid_trials=len(valid),
                skipped_trials=sum(r['status'] in ['skipped_pairwise_limit','no_visible_points'] for r in selected),
                mismatched_trials=sum(r['status']=='boundary_mismatch' for r in selected),
                failed_trials=sum(r['status'] in ['error','reference_error','containment_failed'] for r in selected),
                mean_points=None if points is None else points['mean'],
                median_ms=None if timing is None else timing['median'],p95_ms=None if timing is None else timing['p95'],
                **summarize_tightness(valid)))
        reference={(r['source_frame'],r['detection_index'],r['repeat']):r for r in rows
                   if r['vehicle_type']==name and r['algorithm']=='oquickhull' and r['status']=='ok'}
        for algorithm in algorithms:
            if algorithm=='oquickhull':continue
            ratios=[]
            for row in rows:
                if row['vehicle_type']!=name or row['algorithm']!=algorithm or row['status']!='ok':continue
                ref=reference.get((row['source_frame'],row['detection_index'],row['repeat']))
                if ref and ref['input_sha256']==row['input_sha256'] and ref['hull_ms']>0:
                    ratios.append(row['hull_ms']/ref['hull_ms'])
            paired.append(dict(vehicle_type=name,competitor=algorithm,paired_trials=len(ratios),
                competitor_time_divided_by_oquickhull_time=stats(ratios)))
    return dict(algorithms=summaries,paired_comparisons=paired,accuracy_measured=False,tightness_definition=TIGHTNESS_DEFINITION,
        baseline_definitions={'oquickhull':'existing exact hull_polygon implementation',
            'sort_scan':'four-quadrant sorting/maxima scans plus full orthogonal boundary reconstruction',
            'pairwise':'quadratic all-pairs quadrant dominance plus full orthogonal boundary reconstruction'},
        interpretation='Same frozen YOLO polygon points and connected-component grouping for every algorithm. '
            'Timers include conversion, deduplication, extreme discovery and boundary reconstruction; '
            'exclude YOLO, extraction, correctness checks, hashing, drawing and IO. '
            'Only containment-passing outputs with matching exact boundary signatures enter summary timings '
            'and paired ratios. A mismatch is not proof which algorithm is wrong; inspect raw outputs/assumptions. '
            'Ratios >1 favor O-Quickhull. Baselines are generic implementations, not claimed reproductions '
            'of the published O-Graham or Montuno-Fournier codes. Sparse input assumptions/uniqueness are not certified.')

ALGORITHM_TITLES={'oquickhull':'O-Quickhull','sort_scan':'Directional sort-and-scan',
                  'pairwise':'Pairwise dominance'}


def render_algorithm_picture(frame,instances,algorithms,visual_outputs,panel_width=640,
                             blank=False,crop=None,caption=''):
    """Exact retained outputs, one panel per algorithm; no algorithm recomputation.

    Invalid/skipped jobs retain their own status. An unavailable result is
    never replaced with another algorithm's polygon just to fill a panel.
    """
    import cv2
    lookup={(v['detection_index'],v['algorithm']):v for v in visual_outputs}
    h,w=frame.shape[:2]
    x0,y0,x1,y1=(0,0,w,h) if crop is None else crop
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Invalid picture crop')
    source=frame[y0:y1,x0:x1]
    ph=max(2,round(source.shape[0]*panel_width/source.shape[1]))
    header,footer=74,58
    sheet=np.full((ph+header+footer,panel_width*len(algorithms),3),245,np.uint8)
    for column,algorithm in enumerate(algorithms):
        panel=np.full_like(source,255) if blank else source.copy()
        statuses=[];labels=[];tightness_values=[]
        for instance in instances:
            index=instance['detection_index'];cls=instance['class_id']
            output=lookup.get((index,algorithm))
            status='unavailable' if output is None else output['status'];statuses.append(status)
            if status=='ok' and output.get('tightness') is not None:tightness_values.append(output['tightness'])
            color=((37*cls+80)%230+25,(71*cls+30)%230+25,(113*cls+10)%230+25)
            if status not in ['ok','no_visible_points','skipped_pairwise_limit']:
                color=(40,40,220)
            paths=[];inside=np.zeros(panel.shape[:2],np.uint8)
            if output is not None:
                for hull in output['hulls']:
                    p=np.rint(hull).astype(np.int32).reshape(-1,2)-[x0,y0]
                    if not len(p):continue
                    paths.append(p)
                    if len(p)>=3:cv2.fillPoly(inside,[p],1)
            fill=inside.astype(bool)
            pastel=.4*255+.6*np.asarray(color)
            panel[fill]=np.rint(.82*panel[fill]+.18*pastel).astype(np.uint8)
            for p in paths:
                if len(p)==1:cv2.circle(panel,tuple(p[0]),1,color,-1)
                else:cv2.polylines(panel,[p],len(p)>2,color,1,cv2.LINE_AA)
            if not blank:
                points=[np.asarray(g['points_xy']) for g in instance['groups'] if len(g['points_xy'])]
                if points:
                    location=np.rint(np.concatenate(points).min(axis=0)).astype(int)-[x0,y0]
                    labels.append((f"#{index+1} {instance['vehicle_type']}",location,color))
        start=column*panel_width
        sheet[header:header+ph,start:start+panel_width]=cv2.resize(panel,(panel_width,ph))
        # Place labels after resizing, so close-up crops don't magnify text.
        for label,location,color in labels:
            width=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.43,1)[0][0]
            px=max(2,min(panel_width-width-2,int(round(location[0]*panel_width/source.shape[1]))))
            py=max(14,min(ph-3,int(round(location[1]*ph/source.shape[0]))-4))
            cv2.putText(sheet,label,(start+px,header+py),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
        ok=sum(status=='ok' for status in statuses)
        skipped=sum(status in ['no_visible_points','skipped_pairwise_limit'] for status in statuses)
        failed=len(statuses)-ok-skipped
        cv2.putText(sheet,ALGORITHM_TITLES[algorithm],(start+10,24),
                    cv2.FONT_HERSHEY_SIMPLEX,.58,(30,30,30),1,cv2.LINE_AA)
        cv2.putText(sheet,f'Valid: {ok} | skipped/empty: {skipped} | mismatch/error: {failed}',
                    (start+10,51),cv2.FONT_HERSHEY_SIMPLEX,.42,
                    (30,30,190) if failed else (65,65,65),1,cv2.LINE_AA)
        value='n/a' if not tightness_values else f'{np.mean(tightness_values):.3f}'
        cv2.putText(sheet,f'Mean tightness: {value}',(start+10,68),
                    cv2.FONT_HERSHEY_SIMPLEX,.40,(65,65,65),1,cv2.LINE_AA)
    cv2.putText(sheet,caption,(10,header+ph+22),cv2.FONT_HERSHEY_SIMPLEX,.48,(30,30,30),1,cv2.LINE_AA)
    cv2.putText(sheet,'Exact hulls, same inputs. Matching algorithms should look alike; compare speed in report.md.',
                (10,header+ph+44),cv2.FONT_HERSHEY_SIMPLEX,.40,(65,65,65),1,cv2.LINE_AA)
    return sheet


def export_algorithm_pictures(out,frame,instances,algorithms,visual_outputs,frame_index,
                              state,panel_width=640,save_frame=True,class_examples=1):
    import cv2
    def save_pair(directory,stem,selected,crop,kind,vehicle_type=None):
        directory.mkdir(parents=True,exist_ok=True)
        caption=f"Source frame {frame_index}"+(f" | {vehicle_type}" if vehicle_type else ' | all detections')
        paths={}
        for blank,suffix in [(False,'scene'),(True,'blank')]:
            image=render_algorithm_picture(frame,selected,algorithms,visual_outputs,
                                          panel_width,blank,crop,caption)
            path=directory/f'{stem}_{suffix}.png'
            if not cv2.imwrite(str(path),image):raise RuntimeError('Could not save algorithm comparison picture')
            paths[suffix]=path.relative_to(out).as_posix()
            if kind=='frame' and not state['first_frame_saved']:
                first=out/('algorithm_comparison_blank.png' if blank else 'algorithm_comparison.png')
                if not cv2.imwrite(str(first),image):raise RuntimeError('Could not save first comparison picture')
        state['manifest'].append(dict(source_frame=frame_index,kind=kind,vehicle_type=vehicle_type,
            detection_indices=[i['detection_index'] for i in selected],crop_xyxy=crop,**paths))
        if kind=='frame':state['first_frame_saved']=True
    if save_frame:
        save_pair(out/'pictures',f'frame_{frame_index:06d}',instances,None,'frame')
    for instance in instances:
        name=instance['vehicle_type'];count=state['class_counts'][name]
        if count>=class_examples:continue
        points=[np.asarray(g['points_xy']) for g in instance['groups'] if len(g['points_xy'])]
        if not points:continue
        pts=np.concatenate(points);h,w=frame.shape[:2]
        lo=np.floor(pts.min(axis=0)).astype(int)-10
        hi=np.ceil(pts.max(axis=0)).astype(int)+11
        crop=[max(0,int(lo[0])),max(0,int(lo[1])),min(w,int(hi[0])),min(h,int(hi[1]))]
        safe_name=''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
        stem=f"{instance['class_id']:02d}_{safe_name}_{count+1:02d}"
        save_pair(out/'vehicle_pictures',stem,[instance],crop,'vehicle',name)
        state['class_counts'][name]+=1


def run_algorithms(args,out):
    import cv2
    cv2.setNumThreads(args.cv_threads)
    model,class_ids,model_metadata=load_model(args)
    kwargs=dict(imgsz=args.imgsz,conf=args.conf,iou=args.iou,max_det=args.max_det,
                classes=class_ids,retina_masks=True,agnostic_nms=False,verbose=False)
    if args.device is not None:kwargs['device']=args.device
    def predict(frame):return model.predict(frame,**kwargs)[0]
    stream=iter_frames(args.source,args.frames,args.stride);first=next(stream,None)
    if first is None:raise ValueError('No source frames')
    for _ in range(max(1,args.warmup)):
        result=predict(first[1]);warm_instances=extract_instances(result,model.names);del result
    for algorithm in args.algorithms:
        eligible=[i['groups'] for i in warm_instances if i['groups'] and
                  (algorithm!='pairwise' or max(len(g['points_xy']) for g in i['groups'])<=args.pairwise_max_points)]
        groups=eligible[0] if eligible else [{'points_xy':[[0,0],[0,1],[1,1],[1,0]]}]
        build_algorithm_hulls(groups,algorithm)
    rng=np.random.default_rng(args.seed);rows=[];frames=[]
    picture_state=dict(class_counts=Counter(),first_frame_saved=False,manifest=[])
    with (out/'algorithm_trials.csv').open('w',newline='') as f, (out/'algorithm_inputs.jsonl').open('w') as points_file:
        writer=csv.DictWriter(f,fieldnames=ALGORITHM_FIELDS);writer.writeheader()
        for frame_index,frame in itertools.chain([first],stream):
            result,yolo_ms=time_stage(lambda:predict(frame),lambda:synchronize_model(model))
            instances,extract_ms=time_stage(lambda:extract_instances(result,model.names));del result
            frames.append(dict(source_frame=frame_index,yolo_ms=yolo_ms,point_extraction_ms=extract_ms,
                               detections=len(instances),decoded_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest()))
            points_file.write(json.dumps(dict(source_frame=frame_index,instances=[dict(
                detection_index=i['detection_index'],vehicle_type=i['vehicle_type'],
                input_sha256=instance_hash(i),point_groups=i['groups']) for i in instances]))+'\n')
            visual_outputs=None if args.no_pictures else []
            trials=algorithm_trials(instances,args.algorithms,args.repeats,rng,
                                    args.pairwise_max_points,visual_outputs)
            for row in trials:row['source_frame']=frame_index;writer.writerow(row);rows.append(row)
            if not args.no_pictures:
                export_algorithm_pictures(out,frame,instances,args.algorithms,visual_outputs,frame_index,
                    picture_state,args.picture_panel_width,(len(frames)-1)%args.picture_stride==0,
                    args.picture_examples)
            if len(frames)%10==0:print(f'{len(frames)} frames compared across hull algorithms',flush=True)
    save_json(out/'picture_manifest.json',picture_state['manifest'])
    report=summarize_algorithms(rows,args.classes,args.algorithms)
    report['pictures']=picture_state['manifest']
    report.update(frames=len(frames),shared_yolo_ms=stats(f['yolo_ms'] for f in frames),
                  shared_extraction_ms=stats(f['point_extraction_ms'] for f in frames))
    save_json(out/'algorithm_summary.json',report);save_json(out/'algorithm_frames.json',frames)
    with (out/'algorithm_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=ALGORITHM_SUMMARY_FIELDS);writer.writeheader();writer.writerows(report['algorithms'])
    with (out/'algorithm_pairs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['vehicle_type','competitor','paired_trials','median_time_ratio','p95_time_ratio'])
        writer.writeheader()
        for row in report['paired_comparisons']:
            ratio=row['competitor_time_divided_by_oquickhull_time']
            writer.writerow(dict(vehicle_type=row['vehicle_type'],competitor=row['competitor'],
                paired_trials=row['paired_trials'],median_time_ratio=None if ratio is None else ratio['median'],
                p95_time_ratio=None if ratio is None else ratio['p95']))
    model_metadata.update(actual_device=str(next(model.model.parameters()).device),
        cv_threads=cv2.getNumThreads(),hull_algorithms=args.algorithms,pairwise_limit=args.pairwise_max_points)
    save_json(out/'environment.json',{**environment(args),**model_metadata})
    lines=['# Orthogonal hull algorithms by predicted vehicle type','',report['interpretation'],'',
           '| Vehicle | Algorithm | Observations | Valid trials | Median ms | p95 ms | Median tightness | Mismatches | Skipped | Failed |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    fmt=lambda x:'n/a' if x is None else f'{x:.4f}'
    for r in report['algorithms']:
        lines.append(f"| {r['vehicle_type']} | {r['algorithm']} | {r['frame_observations']} | {r['valid_trials']} | "
                     f"{fmt(r['median_ms'])} | {fmt(r['p95_ms'])} | {fmt(r['median_tightness'])} | {r['mismatched_trials']} | {r['skipped_trials']} | {r['failed_trials']} |")
    lines+=['','## Paired time ratios','',
            'Each ratio is competitor time / O-Quickhull time on the same instance and repeat. Above 1 favors O-Quickhull.',
            '', '| Vehicle | Competitor | Paired trials | Median ratio |','| --- | --- | ---: | ---: |']
    for r in report['paired_comparisons']:
        timing=r['competitor_time_divided_by_oquickhull_time']
        lines.append(f"| {r['vehicle_type']} | {r['competitor']} | {r['paired_trials']} | "
                     f"{fmt(None if timing is None else timing['median'])} |")
    if picture_state['manifest']:
        lines+=['','## Picture comparisons','',
            'Pictures use actual retained outputs, outside the timers. Exact matching hulls should look alike.']
        if picture_state['first_frame_saved']:
            lines+=['','[First scene comparison](algorithm_comparison.png) | [White-background comparison](algorithm_comparison_blank.png)']
        for picture in picture_state['manifest']:
            if picture['kind']=='vehicle':
                lines.append(f"- {picture['vehicle_type']}: [scene]({picture['scene']}) | [white background]({picture['blank']})")
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def generate_points(case,n,seed):
    rng=np.random.default_rng(seed)
    if case=='square':return rng.uniform(-1,1,(n,2))
    angle=rng.uniform(0,2*np.pi,n)
    radius=np.sqrt(rng.uniform(0,1,n)) if case=='disc' else np.ones(n)
    return np.column_stack([radius*np.cos(angle),radius*np.sin(angle)])


def reference_extrema(points):
    """Independent four-quadrant maxima via sorting and scanning, not Quickhull.

    This checks extreme-point sets, not hull uniqueness or assumption A.
    """
    p=np.unique(np.asarray(points,float),axis=0);chosen=set()
    for signs in [(1,1),(-1,1),(-1,-1),(1,-1)]:
        q=p*signs
        order=np.lexsort((-q[:,1],-q[:,0]));best=-np.inf
        for i in order:
            if q[i,1]>best:chosen.add(tuple(p[i]));best=q[i,1]
    return chosen


def run_geometry(args,out):
    from orthogonal_hull import hull_polygon
    rows=[]
    with (out/'geometry_trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=GEOMETRY_FIELDS);writer.writeheader()
        for case_index,case in enumerate(args.cases):
            for n in args.sizes:
                for repeat in range(args.repeats):
                    seed=args.seed+case_index*1000003+n*31+repeat
                    points=generate_points(case,n,seed)
                    # Warm-up uses this input but is excluded, as is generation,
                    # the independent reference, checks, hashing and file IO.
                    for _ in range(args.warmup):hull_polygon(points)
                    polygon,ms=time_stage(lambda:hull_polygon(points))
                    reference=reference_extrema(points)
                    original={tuple(v) for v in points}
                    got={tuple(v) for v in polygon}&original
                    check_indices=np.linspace(0,len(points)-1,min(len(points),args.check_points),dtype=int)
                    check_points=points[check_indices]
                    row=dict(case=case,n_requested=n,n_unique=len(original),repeat=repeat,seed=seed,
                             input_sha256=hashlib.sha256(points.tobytes()).hexdigest(),hull_ms=ms,
                             hull_vertices=len(polygon),reference_extreme_points=len(reference),
                             extreme_set_match=got==reference,
                             point_containment_passed=bool(contains_points(check_points,polygon).all()),
                             containment_points_checked=len(check_points))
                    writer.writerow(row);rows.append(row)
                print(f'{case}: {n} input points completed',flush=True)
    groups=[dict(case=case,n=n,hull_ms=stats(r['hull_ms'] for r in rows if r['case']==case and r['n_requested']==n),
                 mean_hull_vertices=float(np.mean([r['hull_vertices'] for r in rows if r['case']==case and r['n_requested']==n])))
            for case in args.cases for n in args.sizes]
    report=dict(groups=groups,extreme_set_mismatches=sum(not r['extreme_set_match'] for r in rows),
                containment_failures=sum(not r['point_containment_passed'] for r in rows),
                reference='all input extrema checked by independent sort-and-scan; containment checks up to '
                    f'{args.check_points} deterministically sampled points per input, never timed',
                assumption_A_certified=False,
                interpretation='Times this Python implementation of hull_polygon, including deduplication, '
                    'eight endpoints, four chains and rectilinear reconstruction. No plotting/smoothing. '
                    'Each repeat uses a new reproducible input; no claim these samples prove asymptotic '
                    'complexity, a unique hull for every point set, or superiority over another library.')
    save_json(out/'environment.json',environment(args));save_json(out/'geometry_summary.json',report)
    write_report(out,'O-Quickhull scaling benchmark',report)


def evaluate_metric(metric,names):
    output=dict(precision=float(metric.mp),recall=float(metric.mr),map50=float(metric.map50),
                map50_95=float(metric.map),per_class=[])
    for i,cls in enumerate(metric.ap_class_index):
        precision,recall,ap50,ap=metric.class_result(i)
        output['per_class'].append(dict(class_id=int(cls),class_name=names[int(cls)],
             precision=float(precision),recall=float(recall),ap50=float(ap50),ap50_95=float(ap)))
    return output


def run_accuracy(args,out):
    model,class_ids,model_metadata=load_model(args)
    kwargs=dict(data=args.data,split=args.split,imgsz=args.imgsz,batch=args.batch,
                conf=0.001,iou=args.iou,classes=class_ids,workers=0,plots=False,
                project=str(out.resolve()),name='validation',exist_ok=False,verbose=False)
    if args.device is not None:kwargs['device']=args.device
    result=model.val(**kwargs)
    report=dict(dataset=args.data,split=args.split,
                box=evaluate_metric(result.box,model.names),
                segmentation=evaluate_metric(result.seg,model.names),
                accuracy_measured=True,
                interpretation='Supervised YOLO validation only. Precision and recall use the '
                    'validator-selected confidence operating point; they are not necessarily at traffic --conf. '
                    'No hull accuracy or classification gain is inferred. Dataset class IDs must match '
                    'the checkpoint. No tiled inference, display dots, smoothing or hulls are applied.')
    save_json(out/'environment.json',{**environment(args),**model_metadata})
    class_rows=accuracy_by_vehicle(report,args.classes)
    report['vehicle_types']=class_rows
    with (out/'accuracy_by_vehicle.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(class_rows[0]));writer.writeheader();writer.writerows(class_rows)
    save_json(out/'accuracy_summary.json',report);write_report(out,'YOLO labeled-data validation',report)
    with (out/'report.md').open('a') as f:
        f.write('\n## Accuracy by vehicle type\n\n'
                '| Type | Box P | Box R | Box AP50-95 | Mask P | Mask R | Mask AP50-95 |\n'
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n')
        for row in class_rows:
            values=[row['vehicle_type']]+[
                'not reported' if row[key] is None else f"{row[key]:.4f}" for key in
                ['box_precision','box_recall','box_ap50_95','mask_precision','mask_recall','mask_ap50_95']]
            f.write('| '+' | '.join(values)+' |\n')
        f.write('\nA missing class row is not evidence of zero accuracy; check ground-truth class presence.\n')


def environment(args):
    import orthogonal_hull
    return dict(python=platform.python_version(),platform=platform.platform(),
                cpu=platform.processor() or platform.machine(),numpy=np.__version__,
                arguments=vars(args),benchmark_sha256=sha256(__file__),
                hull_source_sha256=sha256(orthogonal_hull.__file__),
                time_clock='perf_counter_ns, converted to milliseconds',
                timing_unit='ms',rendering_timed=False)


def write_report(out,title,data):
    lines=[f'# {title}','',data['interpretation'],'']
    if 'timing_ms' in data:
        lines+=['| Stage | Mean ms | Median ms | p95 ms |','| --- | ---: | ---: | ---: |']
        for stage,v in data['timing_ms'].items():
            if v:lines.append(f"| {stage} | {v['mean']:.3f} | {v['median']:.3f} | {v['p95']:.3f} |")
        lines+=['',f"Compute-only capacity: YOLO {data['compute_only_fps']['yolo']:.2f} frames/s; "
                   f"combined {data['compute_only_fps']['yolo_plus_hull']:.2f} frames/s.",
                f"Containment check failures: {data['geometry_check_failures']}. "
                   f"Count mismatches: {data['detection_count_mismatches']}."]
    elif 'groups' in data:
        lines+=['| Input | Points | Median ms | p95 ms | Mean output vertices |',
                '| --- | ---: | ---: | ---: | ---: |']
        for g in data['groups']:
            lines.append(f"| {g['case']} | {g['n']} | {g['hull_ms']['median']:.3f} | "
                         f"{g['hull_ms']['p95']:.3f} | {g['mean_hull_vertices']:.1f} |")
        lines+=['',f"Extreme-point mismatches: {data['extreme_set_mismatches']}; "
                   f"containment failures: {data['containment_failures']}."]
    else:
        lines+=['| Task | Precision | Recall | mAP50 | mAP50-95 |',
                '| --- | ---: | ---: | ---: | ---: |']
        for task in ['box','segmentation']:
            d=data[task];lines.append(f"| {task} | {d['precision']:.4f} | {d['recall']:.4f} | "
                                     f"{d['map50']:.4f} | {d['map50_95']:.4f} |")
        lines+=['','See accuracy_summary.json for motorcycle and other per-class results.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    for mode in ['traffic','vehicles','algorithms','geometry','accuracy']:
        s=sub.add_parser(mode);s.add_argument('--output',required=True)
        s.add_argument('--seed',type=int,default=123)
        if mode in ['traffic','vehicles','algorithms','geometry']:
            s.add_argument('--repeats',type=int,default=5 if mode=='geometry' else 3)
            s.add_argument('--warmup',type=int,default=1 if mode=='geometry' else 10)
        if mode in ['traffic','vehicles','algorithms','accuracy']:
            s.add_argument('--model',default='yolo26s-seg.pt')
            s.add_argument('--device',default=None)
            s.add_argument('--imgsz',type=int,default=1280)
            s.add_argument('--iou',type=float,default=.7)
            s.add_argument('--classes',nargs='+',default=['bicycle','car','motorcycle','bus','truck'])
            s.add_argument('--torch-threads',type=int,default=0,help='0 keeps the PyTorch default')
        if mode in ['traffic','vehicles','algorithms']:
            s.add_argument('--source',required=True);s.add_argument('--frames',type=int,default=60)
            s.add_argument('--stride',type=int,default=1);s.add_argument('--conf',type=float,default=.20)
            s.add_argument('--max-det',type=int,default=1000)
            s.add_argument('--cv-threads',type=int,default=1)
        if mode=='algorithms':
            s.add_argument('--algorithms',nargs='+',choices=ALGORITHM_NAMES,default=ALGORITHM_NAMES.copy())
            s.add_argument('--pairwise-max-points',type=int,default=1000)
            s.add_argument('--no-pictures',action='store_true',help='Disable all comparison picture exports')
            s.add_argument('--picture-stride',type=int,default=10,help='Save a sheet every N sampled frames')
            s.add_argument('--picture-examples',type=int,default=1,help='Close-up examples per predicted vehicle type; 0 disables')
            s.add_argument('--picture-panel-width',type=int,default=640)
        if mode=='geometry':
            s.add_argument('--check-points',type=int,default=256,help='Maximum point-containment samples per synthetic set')
            s.add_argument('--sizes',nargs='+',type=int,default=[100,1000,5000,10000])
            s.add_argument('--cases',nargs='+',choices=['square','disc','circle'],default=['square','disc','circle'])
        if mode=='accuracy':
            s.add_argument('--data',required=True);s.add_argument('--split',choices=['val','test'],default='test')
            s.add_argument('--batch',type=int,default=1)
    return p


def main():
    args=parser().parse_args()
    for key in ['repeats','frames','stride','max_det','cv_threads','batch','check_points','pairwise_max_points','picture_stride']:
        if hasattr(args,key) and getattr(args,key)<1:raise SystemExit(f'--{key.replace("_","-")} must be positive')
    if hasattr(args,'warmup') and args.warmup<0:raise SystemExit('--warmup must be nonnegative')
    if hasattr(args,'sizes') and any(n<1 for n in args.sizes):raise SystemExit('Point counts must be positive')
    if hasattr(args,'imgsz') and args.imgsz<32:raise SystemExit('--imgsz must be >=32')
    if hasattr(args,'iou') and not 0<args.iou<=1:raise SystemExit('--iou must be in (0,1]')
    if hasattr(args,'conf') and not 0<args.conf<=1:raise SystemExit('--conf must be in (0,1]')
    if hasattr(args,'torch_threads') and args.torch_threads<0:raise SystemExit('--torch-threads must be nonnegative')
    if args.seed<0:raise SystemExit('--seed must be nonnegative')
    if args.mode=='algorithms' and (args.picture_examples<0 or args.picture_panel_width<320):
        raise SystemExit('--picture-examples must be nonnegative and --picture-panel-width >=320')
    if args.mode=='algorithms' and len(set(args.algorithms))!=len(args.algorithms):
        raise SystemExit('List each algorithm only once')
    if args.mode=='algorithms' and 'oquickhull' not in args.algorithms:
        raise SystemExit('Include oquickhull for the paired baseline comparison')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    {'traffic':run_traffic,'vehicles':run_vehicles,'algorithms':run_algorithms,'geometry':run_geometry,'accuracy':run_accuracy}[args.mode](args,out)
    print(f'Saved benchmark to {out}')


if __name__=='__main__':main()
