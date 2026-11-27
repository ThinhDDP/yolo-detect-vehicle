"""Paired comparison: one YOLO prediction, mask boundary points vs component O-Quickhulls."""
from __future__ import annotations
import csv
import json
from collections import Counter
from pathlib import Path
import time
import numpy as np
from traffic import get_parser, infer, decode_mask, group_boundary_points
from orthogonal_hull import hull_polygon


OBJECT_FIELDS = ['frame','detection_index','class_name','confidence','mask_pixels',
                 'hull_union_pixels','added_pixels','removed_pixels','area_ratio',
                 'mask_vs_hull_iou', 'hull_components','hull_vertices','hull_build_ms',
                 'input_points','input_points_inside_hulls','point_source',
                 'intersection_pixels','union_pixels']
FRAME_FIELDS = ['frame','vehicles','shared_yolo_pipeline_ms','hull_build_ms',
                'mask_decode_ms','geometry_metrics_ms','detection_mask_pixels_sum',
                'detection_hull_pixels_sum','detection_added_pixels_sum',
                'micro_mask_vs_hull_iou','render_ms',
                'detection_removed_pixels_sum','intersection_pixels_sum','union_pixels_sum']


def parser():
    p = get_parser()
    p.description = __doc__
    p.set_defaults(output='runs/yolo_hull_comparison',mask_alpha=0.22)
    p.add_argument('--panel-width',type=int,default=960,
                   help='Display width for each side of the comparison')
    p.add_argument('--point-step',type=int,default=1,
                   help='Display every Nth input vertex; all vertices still feed O-Quickhull')
    p.add_argument('--point-radius',type=int,default=1,
                   help='YOLO boundary dot radius in source-image pixels')
    p.add_argument('--boundary-spacing',type=float,default=0.0,
                   help='Legacy option (ignored): boundary dots are never displayed')
    p.add_argument('--interior-spacing',type=int,default=4,
                   help='Approximate spacing of irregular interior dots in pixels; 0 disables')
    p.add_argument('--smooth-epsilon',type=float,default=1.2,
                   help='Display outline simplification tolerance in source pixels; 0 disables')
    p.add_argument('--smooth-radius',type=float,default=3.0,
                   help='Display-only corner rounding radius in source pixels; 0 disables')
    p.add_argument('--geometry-stride',type=int,default=1,
                   help='Save blank hull and interior-dot PNGs every N video frames')
    p.add_argument('--geometry-labels',action='store_true',
                   help='Include vehicle labels on the blank geometry canvas')
    p.add_argument('--warmup',type=int,default=3,
                   help='Warm-up inference passes excluded from reported timings')
    p.add_argument('--roi',nargs=4,type=int,metavar=('X1','Y1','X2','Y2'),
                   help='Optional source-pixel crop, applied identically to both sides')
    p.add_argument('--synthetic-demo',action='store_true',
                   help='Illustrative fabricated masks only; no neural inference')
    return p


def points_in_polygon(points, polygon):
    """Closed-set membership, including rectilinear edges and degenerate paths."""
    points=np.asarray(points,dtype=float).reshape(-1,2)
    p=np.asarray(polygon,dtype=float).reshape(-1,2)
    inside=np.zeros(len(points),bool);boundary=inside.copy()
    if not len(p):
        return inside
    eps=1e-7
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        lo=np.minimum(a,b);hi=np.maximum(a,b)
        within=np.all((points>=lo-eps)&(points<=hi+eps),axis=1)
        if a[0]==b[0]:
            boundary |= within & (np.abs(points[:,0]-a[0])<=eps)
            if a[1]!=b[1]:
                crossing=(a[1]>points[:,1]) != (b[1]>points[:,1])
                inside ^= crossing & (points[:,0]<a[0])
        elif a[1]==b[1]:
            boundary |= within & (np.abs(points[:,1]-a[1])<=eps)
        else:
            raise ValueError('Expected a rectilinear hull')
    return inside|boundary


def rasterize_polygon(polygon, shape):
    """Sample the closed hull at integer pixel centers (YOLO contour convention).

    Includes far edges without expanding the underlying continuous polygon.
    Lines and single-point hulls are supported, without rectangle substitutes.
    """
    p=np.asarray(polygon,dtype=float).reshape(-1,2)
    out=np.zeros(shape,bool)
    h,w=shape
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        if a[0]==b[0]:
            lo=max(0,min(h,int(np.ceil(min(a[1],b[1])))))
            hi=max(0,min(h,int(np.ceil(max(a[1],b[1])))))
            end=max(0,min(w,int(np.ceil(a[0]))))
            out[lo:hi,:end] ^= True
        elif a[1]!=b[1]:
            raise ValueError('Expected rectilinear edges')
    # Include the boundary itself, including zero-area paths.
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        if a[0]==b[0] and np.isclose(a[0],round(a[0])):
            x=int(round(a[0]))
            lo=max(0,int(np.ceil(min(a[1],b[1]))))
            hi=min(h,int(np.floor(max(a[1],b[1])))+1)
            if 0<=x<w: out[lo:hi,x]=True
        if a[1]==b[1] and np.isclose(a[1],round(a[1])):
            y=int(round(a[1]))
            lo=max(0,int(np.ceil(min(a[0],b[0]))))
            hi=min(w,int(np.floor(max(a[0],b[0])))+1)
            if 0<=y<h: out[y,lo:hi]=True
    return out


def point_hulls(groups):
    """Pass each stored point set directly to the existing O-Quickhull routine.

    Image y-down is negated for the Cartesian routine, then restored. The fixed
    right-elbow convention chooses a representative for ambiguous sparse sets;
    no claim of a unique hull is made without the paper's assumption A.
    """
    components=[]
    for group in groups:
        points=np.asarray(group['points_xy'],dtype=float).reshape(-1,2)
        if not len(points):
            continue
        if not np.isfinite(points).all():
            raise ValueError('Point coordinates must be finite')
        cartesian=points.copy();cartesian[:,1]*=-1
        polygon=hull_polygon(cartesian)
        polygon[:,1]*=-1
        covered=points_in_polygon(points,polygon)
        if not covered.all():
            raise RuntimeError('O-Quickhull did not enclose its input points; '
                               'the point set may violate its assumptions')
        components.append({'polygon':polygon.tolist(),'points_xy':points.tolist(),
                           'source':group['source'],'points_inside':int(covered.sum())})
    return components


def compare_detection(d, frame_index, detection_index):
    t0=time.perf_counter()
    mask=decode_mask(d['mask_rle'])
    decode_ms=(time.perf_counter()-t0)*1000
    if 'point_groups' not in d:
        raise RuntimeError('Missing YOLO polygon points. Replace traffic.py together with compare.py.')
    t0=time.perf_counter()
    components=point_hulls(d['point_groups'])
    build_ms=(time.perf_counter()-t0)*1000
    t0=time.perf_counter()
    hull=np.zeros_like(mask)
    origin=np.asarray(d['mask_rle']['origin_xy'],dtype=float)
    for component in components:
        local_polygon=np.asarray(component['polygon'])-origin
        hull |= rasterize_polygon(local_polygon,mask.shape)
    original=int(mask.sum());enclosed=int(hull.sum())
    intersection=int((mask&hull).sum());union=int((mask|hull).sum())
    added=int((hull&~mask).sum());removed=int((mask&~hull).sum())
    # Polygon vertices represent pixel centers, not whole pixel cells. A hull
    # must contain its INPUT POINTS; do not falsely require it to contain every
    # pixel of the dense mask after contour simplification.
    row=dict(frame=frame_index,detection_index=detection_index,
             class_name=d['class_name'],confidence=d['confidence'],
             mask_pixels=original,hull_union_pixels=enclosed,added_pixels=added,
             removed_pixels=removed,area_ratio=enclosed/original if original else None,
             mask_vs_hull_iou=intersection/union if union else None,
             hull_components=len(components),hull_vertices=sum(len(c['polygon']) for c in components),
             hull_build_ms=build_ms,input_points=sum(len(c['points_xy']) for c in components),
             input_points_inside_hulls=sum(c['points_inside'] for c in components),
             point_source=';'.join(sorted({c['source'] for c in components})),
             intersection_pixels=intersection,union_pixels=union)
    metrics_ms=(time.perf_counter()-t0)*1000
    return dict(detection=d,mask=mask,hull=hull,added=hull&~mask,
                removed=mask&~hull,components=components,row=row,
                decode_ms=decode_ms,metrics_ms=metrics_ms)


def text_lines(canvas, lines, x, y, scale=.55, spacing=23, color=(235,235,235)):
    import cv2
    for line in lines:
        cv2.putText(canvas,line,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        y += spacing


def display_points(item, boundary_spacing=0.0, interior_spacing=4, point_radius=1):
    """Irregular reproducible dots strictly inside each mask; no boundary vertices.

    The old boundary_spacing argument is accepted for CLI/API compatibility
    but ignored. Clearance also accounts for the rendered dot's footprint.
    Thin fragments with no safe interior produce no dots instead of boundary
    substitutes. Hull inputs remain the original stored model point groups.
    """
    import cv2
    if interior_spacing<0 or point_radius<1:
        raise ValueError('Interior spacing must be nonnegative and radius positive')
    mask=item['mask']
    if not mask.size or not mask.any() or interior_spacing==0:
        return np.empty((0,2),int)
    origin=np.asarray(item['detection']['mask_rle']['origin_xy'],dtype=int)
    # Padding is essential for an all-foreground cropped mask, whose image
    # edges would otherwise be treated as infinitely far from background.
    padded=np.pad(mask.astype(np.uint8),1)
    distance=cv2.distanceTransform(padded,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    clearance=point_radius+1
    safe=distance>clearance
    h,w=mask.shape
    # One independently jittered candidate per image-space cell avoids the
    # regular rows/columns of a grid. Hashing integer cell coordinates keeps
    # samples reproducible and independent of frame index or bounding-box size.
    spacing=interior_spacing
    xs=np.arange(origin[0]//spacing,(origin[0]+w-1)//spacing+1)
    ys=np.arange(origin[1]//spacing,(origin[1]+h-1)//spacing+1)
    xx,yy=np.meshgrid(xs,ys)
    cells=np.column_stack([xx.ravel(),yy.ravel()])
    def mix(value):
        value=value.astype(np.uint32)
        value=(value^(value>>16))*np.uint32(0x7feb352d)
        value=(value^(value>>15))*np.uint32(0x846ca68b)
        return value^(value>>16)
    keys=(cells[:,0].astype(np.uint32)*np.uint32(73856093) ^
          cells[:,1].astype(np.uint32)*np.uint32(19349663))
    jitter_x=(mix(keys^np.uint32(0x9e3779b9))%spacing).astype(int)
    jitter_y=(mix(keys^np.uint32(0x85ebca6b))%spacing).astype(int)
    global_points=cells*spacing+np.column_stack([jitter_x,jitter_y])
    local=global_points-origin
    valid=(local[:,0]>=0)&(local[:,0]<w)&(local[:,1]>=0)&(local[:,1]<h)
    local=local[valid]
    return local[safe[local[:,1],local[:,0]]]+origin if len(local) else np.empty((0,2),int)


def smooth_display_polygon(polygon, epsilon=1.2, radius=3.0):
    """Simplify tiny steps and round corners locally, for rendering only.

    Exact hull vertices are never overwritten. Curves/diagonal segments are
    not orthogonal hulls and are not used for containment, area or IoU metrics.
    Degenerate single-point and line paths retain their exact representation.
    """
    import cv2
    p=np.asarray(polygon,dtype=float).reshape(-1,2).copy()
    if len(p)<3:
        return p
    twice_area=abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))
    if twice_area<1e-8:
        return p
    if epsilon>0:
        approx=cv2.approxPolyDP(p.astype(np.float32),epsilon,True).reshape(-1,2).astype(float)
        if len(approx)>=3:
            p=approx
    if radius<=0:
        return p
    rounded=[]
    for prev,corner,nxt in zip(np.roll(p,1,axis=0),p,np.roll(p,-1,axis=0)):
        a=prev-corner;b=nxt-corner
        la=np.linalg.norm(a);lb=np.linalg.norm(b)
        if la<1e-8 or lb<1e-8:
            rounded.append(corner[None,:]);continue
        reach=min(radius,.3*la,.3*lb)
        entry=corner+a/la*reach;exit=corner+b/lb*reach
        t=np.linspace(0,1,6)[:,None]
        rounded.append((1-t)**2*entry+2*(1-t)*t*corner+t**2*exit)
    return np.concatenate(rounded)


def paint_hulls(out, item, alpha=0.22, smooth_epsilon=1.2, smooth_radius=3.0):
    """Same smoothed outline and light translucent fill on any background."""
    import cv2
    cls=item['detection']['class_id']
    color=np.array(((37*cls+80)%230+25,(71*cls+30)%230+25,
                    (113*cls+10)%230+25),dtype=np.uint8)
    pastel=np.rint(.4*255+.6*color).astype(np.uint8)
    x,y=item['detection']['mask_rle']['origin_xy']
    h,w=item['mask'].shape
    roi=out[y:y+h,x:x+w]
    fill=np.zeros((h,w),np.uint8)
    paths=[]
    for component in item['components']:
        p=smooth_display_polygon(component['polygon'],smooth_epsilon,smooth_radius)
        pixels=np.rint(p).astype(np.int32).reshape(-1,2)
        if not len(pixels):
            continue
        paths.append(pixels)
        if len(pixels)>=3:
            cv2.fillPoly(fill,[pixels-[x,y]],1)
    inside=fill.astype(bool)
    # Union the per-component fills before blending to avoid darker overlaps.
    roi[inside]=np.rint((1-alpha)*roi[inside]+alpha*pastel).astype(np.uint8)
    for pixels in paths:
        if len(pixels)==1:
            cv2.circle(out,tuple(pixels[0]),1,color.tolist(),-1)
        else:
            cv2.polylines(out,[pixels],len(pixels)>2,color.tolist(),1,cv2.LINE_AA)
    return color


def render_geometry_only(shape, items, labels=False, alpha=0.22,
                         smooth_epsilon=1.2, smooth_radius=3.0):
    """White background with smoothed hull outlines and a light interior fill."""
    import cv2
    out=np.full((shape[0],shape[1],3),255,dtype=np.uint8)
    for i,item in enumerate(items):
        color=paint_hulls(out,item,alpha,smooth_epsilon,smooth_radius)
        if labels:
            d=item['detection'];x,y=np.rint(d['bbox_xyxy'][:2]).astype(int)
            cv2.putText(out,f"#{i+1} {d['class_name']}",(max(0,x),max(16,y-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,color.tolist(),1,cv2.LINE_AA)
    return out


def paint_interior_points(out, item, point_step=1, point_radius=1, interior_spacing=4):
    """Shared dot renderer so the comparison and blank canvas match exactly."""
    import cv2
    cls=item['detection']['class_id']
    color=((37*cls+80)%230+25,(71*cls+30)%230+25,(113*cls+10)%230+25)
    for px,py in display_points(item,0,interior_spacing,point_radius)[::point_step]:
        cv2.circle(out,(int(px),int(py)),point_radius,color,-1,cv2.LINE_8)


def render_points_only(shape, items, point_step=1, point_radius=1, interior_spacing=4):
    """White background with only the YOLO mask-interior display dots.

    Same image/ROI coordinates, color, radius and density as the left panel;
    no labels, outlines, fills, boxes, model vertices or scene pixels.
    """
    out=np.full((shape[0],shape[1],3),255,dtype=np.uint8)
    for item in items:
        paint_interior_points(out,item,point_step,point_radius,interior_spacing)
    return out


def draw_geometry(frame, items, hull_side, alpha, boxes, point_step=1, point_radius=1,
                  boundary_spacing=0.0, interior_spacing=4,
                  smooth_epsilon=1.2, smooth_radius=3.0):
    import cv2
    out=frame.copy()
    for i,item in enumerate(items):
        d=item['detection'];cls=d['class_id']
        color=np.array(((37*cls+80)%230+25,(71*cls+30)%230+25,
                        (113*cls+10)%230+25),dtype=np.uint8)
        if hull_side:
            paint_hulls(out,item,alpha,smooth_epsilon,smooth_radius)
        else:
            paint_interior_points(out,item,point_step,point_radius,interior_spacing)
        x1,y1,x2,y2=np.rint(d['bbox_xyxy']).astype(int)
        if boxes:
            cv2.rectangle(out,(x1,y1),(x2,y2),color.tolist(),1)
        cv2.putText(out,f"#{i+1} {d['class_name']}",
                    (max(0,x1),max(16,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color.tolist(),1,cv2.LINE_AA)
    return out


def render(frame, items, frame_row, args, synthetic=False):
    import cv2
    pw = args.panel_width
    ph = max(2,int(round(frame.shape[0]*pw/frame.shape[1])))
    # Keep video encoder dimensions even.
    ph += ph % 2
    head,foot = 108,94
    canvas = np.full((ph+head+foot,2*pw,3),24,dtype=np.uint8)
    counts = Counter(item['detection']['class_name'] for item in items)
    count_text = 'Vehicles: ' + (', '.join(f'{k}={v}' for k,v in sorted(counts.items())) or '0')
    original = frame_row['detection_mask_pixels_sum']
    hull = frame_row['detection_hull_pixels_sum']
    ratio = hull/original if original else 1
    for side in [0,1]:
        img = draw_geometry(frame,items,bool(side),args.mask_alpha,args.show_boxes,
                            args.point_step,args.point_radius,args.boundary_spacing,args.interior_spacing,
                            args.smooth_epsilon,args.smooth_radius)
        canvas[head:head+ph,side*pw:(side+1)*pw] = cv2.resize(img,(pw,ph))
        title = 'YOLO26s-seg: interior display points' if side==0 else 'O-Quickhull: smoothed display'
        if synthetic:
            title = 'ILLUSTRATION: interior points' if side==0 else 'ILLUSTRATION: smoothed hull display'
        lines = [title,count_text,
                 f'Mask pixels (sum): {original}' if side==0 else
                 f'Exact hull pixels: {hull} | area x{ratio:.3f}',
                 'Same detections and class labels on both sides']
        text_lines(canvas,lines,side*pw+12,22,scale=.50,spacing=23)
    lines = ['Interior dots are mask display samples; O-Quickhull uses original YOLO polygon vertices.',
             'Smoothed outline and fill are for display; metrics and geometry.jsonl use the exact hull.',
             f"Frame {frame_row['frame']} | hull construction {frame_row['hull_build_ms']:.2f} ms"
             + (' | no YOLO inference in synthetic illustration' if synthetic else
                f" | shared YOLO pipeline {frame_row['shared_yolo_pipeline_ms']:.2f} ms")]
    text_lines(canvas,lines,12,head+ph+25,scale=.52,spacing=24)
    return canvas


def synthetic_example():
    """Schematic shapes, not a neural detection or a real traffic result."""
    from traffic import encode_mask
    import cv2
    frame = np.full((360,640,3),(55,55,55),np.uint8)
    # Two silhouettes emphasize that a rectangle may not change, while
    # concavities and holes can change. Coordinates avoid text overlaps.
    masks = []
    a = np.zeros((160,120),bool)
    a[15:145,12:35] = True
    a[115:145,12:108] = True
    a[15:145,85:108] = True  # U-shaped visible-mask example
    masks.append((a,(90,100),'motorcycle',3))
    b = np.zeros((150,160),bool)
    b[15:135,12:148] = True
    b[45:95,60:100] = False  # Hole
    masks.append((b,(340,110),'car',2))
    ds = []
    for mask,(x,y),name,cls in masks:
        h,w = mask.shape
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        points=np.concatenate([c.reshape(-1,2) for c in contours]).astype(float)+[x,y]
        groups=group_boundary_points(mask,points,(x,y))
        for g in groups:
            g['source']='synthetic_external_contour'
        ds.append(dict(class_id=cls,class_name=name,confidence=.9,
                       bbox_xyxy=[x,y,x+w,y+h],mask_rle=encode_mask(mask,(x,y)),
                       point_groups=groups))
    return frame,ds


def synchronize(model):
    """Wait on the actual model backend when measuring wall time."""
    import torch
    parameter = next(model.model.parameters())
    device = parameter.device
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    elif device.type=='mps':
        torch.mps.synchronize()


def make_frame_row(index, items, inference_ms):
    rows = [i['row'] for i in items]
    a = sum(r['mask_pixels'] for r in rows)
    h = sum(r['hull_union_pixels'] for r in rows)
    return dict(frame=index,vehicles=len(items),shared_yolo_pipeline_ms=inference_ms,
                hull_build_ms=sum(r['hull_build_ms'] for r in rows),
                mask_decode_ms=sum(i['decode_ms'] for i in items),
                geometry_metrics_ms=sum(i['metrics_ms'] for i in items),
                detection_mask_pixels_sum=a,detection_hull_pixels_sum=h,
                detection_added_pixels_sum=sum(r['added_pixels'] for r in rows),
                micro_mask_vs_hull_iou=(sum(r['intersection_pixels'] for r in rows)/
                    sum(r['union_pixels'] for r in rows)) if sum(r['union_pixels'] for r in rows) else None,
                detection_removed_pixels_sum=sum(r['removed_pixels'] for r in rows),
                intersection_pixels_sum=sum(r['intersection_pixels'] for r in rows),
                union_pixels_sum=sum(r['union_pixels'] for r in rows),render_ms=0)


def summary(rows, synthetic, args):
    def stats(name):
        v=[r[name] for r in rows if r[name] is not None]
        return dict(mean=float(np.mean(v)),median=float(np.median(v)),
                    p95=float(np.percentile(v,95))) if v else None
    a = sum(r['detection_mask_pixels_sum'] for r in rows)
    h = sum(r['detection_hull_pixels_sum'] for r in rows)
    return dict(mode='synthetic illustration; no YOLO inference' if synthetic else 'paired real inference',
                frames=len(rows),detection_observations=sum(r['vehicles'] for r in rows),
                shared_yolo_pipeline_ms=stats('shared_yolo_pipeline_ms'),
                additional_hull_construction_ms=stats('hull_build_ms'),
                mask_decode_ms=stats('mask_decode_ms'),
                geometry_metrics_ms=stats('geometry_metrics_ms'),render_ms=stats('render_ms'),
                total_added_pixels_across_observations=sum(r['detection_added_pixels_sum'] for r in rows),
                total_removed_pixels_across_observations=sum(r['detection_removed_pixels_sum'] for r in rows),
                pooled_area_ratio=h/a if a else None,
                pooled_mask_vs_hull_iou=(sum(r['intersection_pixels_sum'] for r in rows)/
                    sum(r['union_pixels_sum'] for r in rows)) if sum(r['union_pixels_sum'] for r in rows) else None,
                detection_classification_difference='none: both sides use the same predictions',
                accuracy_measured=False,warmup_passes=0 if synthetic else args.warmup,
                timing_note='YOLO pipeline includes prediction, CPU transfer, mask encoding and optional tiles; '
                            'hull construction and point containment checks exclude decoding, raster metrics, rendering and file IO. '
                            'Comparison rendering and metric work can affect timing; these are profiling observations.')


def main():
    args = parser().parse_args()
    if (not np.isfinite(args.smooth_epsilon) or args.smooth_epsilon<0
        or not np.isfinite(args.smooth_radius) or args.smooth_radius<0
        or not np.isfinite(args.boundary_spacing) or args.boundary_spacing < 0
        or args.interior_spacing < 0 or args.geometry_stride < 1 or args.point_step < 1 or args.point_radius < 1 or args.panel_width < 640 or args.panel_width % 2 or args.warmup < 0 or args.imgsz < 32
        or not 0 < args.conf <= 1 or not 0 < args.iou <= 1 or args.max_det < 1
        or not 0 <= args.mask_alpha <= 1 or args.tile_size < 0
        or not 0 <= args.tile_overlap < 1 or not 0 < args.tile_nms <= 1
        or args.max_frames < 0 or (args.fps is not None and args.fps <= 0)):
        raise SystemExit('Invalid size, threshold, warmup, overlap or FPS setting')
    import cv2
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    synthetic = args.synthetic_demo
    is_image = synthetic or Path(args.source).suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
    cap = writer = None
    model = None
    class_ids = []
    fps = None
    frame_number = 0
    frame_rows = []
    metadata = dict(vars(args))
    if '://' in metadata['source']:
        metadata['source'] = '<stream URL redacted>'
    metadata.update(comparison='same YOLO predictions and same point groups on both sides',
                    synthetic=synthetic,hull_input='result.masks.xy, split by 4-connected mask component',
                    coordinates='pixel centers; global image xy; image y negated inside O-Quickhull',
                    assumption_A_verified=False,
                    hull_convention='fixed right-elbow representative; uniqueness not certified',
                    display_points='deterministic image-space jittered interior dots, boundaries hidden; display only',
                    confidence_display=False,
                    smoothed_display_only=True,metrics_use_exact_hulls=True,
                    geometry_export='white canvas, smoothed final hull display and translucent fill; one per selected frame',
                    points_export='white canvas of YOLO interior display dots; same settings and selected frames' )
    if not synthetic:
        import ultralytics
        from ultralytics import YOLO
        model = YOLO(args.model)
        if model.task != 'segment':
            raise SystemExit('Use an instance-segmentation checkpoint')
        name_to_id = {v:k for k,v in model.names.items()}
        missing = set(args.classes)-name_to_id.keys()
        if missing:
            raise SystemExit(f'Classes missing from checkpoint: {sorted(missing)}')
        class_ids = [name_to_id[c] for c in args.classes]
        metadata['ultralytics_version'] = ultralytics.__version__
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    if not is_image:
        (out/'geometry_frames').mkdir()
        (out/'yolo_point_frames').mkdir()
    try:
        if synthetic:
            still,synthetic_ds = synthetic_example()
        elif is_image:
            still = cv2.imread(args.source)
            if still is None:
                raise RuntimeError('Could not read image')
        else:
            source = int(args.source) if args.source.isdecimal() else args.source
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError('Could not open video/stream')
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            fps = args.fps or (native_fps if np.isfinite(native_fps) and native_fps>0 else 25)
        with (out/'objects.csv').open('w',newline='') as object_file, \
             (out/'frames.csv').open('w',newline='') as frame_file, \
             (out/'geometry.jsonl').open('w') as geometry_file:
            objects = csv.DictWriter(object_file,fieldnames=OBJECT_FIELDS);objects.writeheader()
            frames = csv.DictWriter(frame_file,fieldnames=FRAME_FIELDS);frames.writeheader()
            while True:
                if is_image:
                    if frame_number:
                        break
                    frame = still
                else:
                    ok,frame = cap.read()
                    if not ok:
                        break
                if args.roi:
                    if synthetic:
                        raise ValueError('ROI is only supported with real image/video input')
                    x1,y1,x2,y2 = args.roi
                    if not (0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]):
                        raise ValueError('ROI must lie inside the source frame')
                    frame = frame[y1:y2,x1:x2]
                if synthetic:
                    ds = synthetic_ds
                    inference_ms = None
                else:
                    if frame_number==0:
                        for _ in range(args.warmup):
                            infer(model,frame,args,class_ids)
                        # Warm-up also initializes the predictor backend.
                        if not args.warmup:
                            # A zero-warmup timing intentionally includes first-use setup.
                            t0 = time.perf_counter()
                            ds = infer(model,frame,args,class_ids)
                            synchronize(model)
                            inference_ms = (time.perf_counter()-t0)*1000
                    if frame_number or args.warmup:
                        synchronize(model)
                        t0 = time.perf_counter()
                        ds = infer(model,frame,args,class_ids)
                        synchronize(model)
                        inference_ms = (time.perf_counter()-t0)*1000
                items = [compare_detection(d,frame_number,i) for i,d in enumerate(ds)]
                row = make_frame_row(frame_number,items,inference_ms)
                t0 = time.perf_counter()
                image = render(frame,items,row,args,synthetic)
                save_geometry=is_image or frame_number%args.geometry_stride==0
                blank=render_geometry_only(frame.shape,items,args.geometry_labels,args.mask_alpha,
                                           args.smooth_epsilon,args.smooth_radius) if save_geometry else None
                dots=render_points_only(frame.shape,items,args.point_step,args.point_radius,
                                        args.interior_spacing) if save_geometry else None
                row['render_ms'] = (time.perf_counter()-t0)*1000
                if save_geometry:
                    target=out/'geometry_only.png' if is_image else out/'geometry_frames'/f'frame_{frame_number:06d}.png'
                    if not cv2.imwrite(str(target),blank):
                        raise RuntimeError('Could not save blank geometry image')
                    dots_target=out/'yolo_points_only.png' if is_image else out/'yolo_point_frames'/f'frame_{frame_number:06d}.png'
                    if not cv2.imwrite(str(dots_target),dots):
                        raise RuntimeError('Could not save blank YOLO interior-dot image')
                    if not is_image and frame_number==0:
                        if not cv2.imwrite(str(out/'geometry_only.png'),blank):
                            raise RuntimeError('Could not save first blank geometry image')
                        if not cv2.imwrite(str(out/'yolo_points_only.png'),dots):
                            raise RuntimeError('Could not save first blank YOLO interior-dot image')
                for item in items:
                    objects.writerow(item['row'])
                frames.writerow(row)
                geometry_file.write(json.dumps({'frame':frame_number,'detections':[
                    {'detection_index':i,'class_name':item['detection']['class_name'],
                     'point_groups':item['detection']['point_groups'],
                     'hulls':item['components']} for i,item in enumerate(items)]})+'\n')
                frame_rows.append(row)
                if is_image:
                    if not cv2.imwrite(str(out/'comparison.png'),image):
                        raise RuntimeError('Could not save comparison image')
                else:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),
                                                 fps,(image.shape[1],image.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError('MP4 codec unavailable')
                        cv2.imwrite(str(out/'first_frame.png'),image)
                    writer.write(image)
                frame_number += 1
                if frame_number % 30==0:
                    print(f'{frame_number} paired frames processed',flush=True)
                if args.max_frames and frame_number>=args.max_frames:
                    break
        if not frame_rows:
            raise RuntimeError('Source yielded no frames')
        (out/'summary.json').write_text(json.dumps(summary(frame_rows,synthetic,args),indent=2))
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
    print(f'Saved comparison and metrics to {out}')


if __name__=='__main__':
    main()
