"""Conservative mask-only subregion identities and frame-specific moving study truth.

No ML, optical flow or RGB registration. Semantic CUTIE objects remain unchanged.
"""
from collections import deque
from copy import deepcopy
import hashlib
import math

import cv2
import numpy as np

from .local_ground_truth import LocalGroundTruthSetup, context_fingerprint, polygon_mask

MODE = 'subregion_2d'
WARNING = 'Allergen region tracking uncertain. Please review.'


class PieceNames:
    """Trial-local display names independent of technical ID suffixes."""
    def __init__(self):
        self.names = {}
        self.counts = {}

    def name(self, region):
        identifier = region['subregion_id']
        if identifier not in self.names:
            food = region['component_id']
            self.counts[food] = self.counts.get(food, 0) + 1
            self.names[identifier] = f"{region['component_label']} piece {self.counts[food]}"
        return self.names[identifier]


def mask_fingerprint(components):
    digest=hashlib.sha256()
    for component in components:
        digest.update(component.component_id.encode());digest.update(component.mask.tobytes())
        digest.update(str((component.uncertain,component.tracking_status)).encode())
    return digest.hexdigest()


def encode_mask(mask):
    ys,xs=np.nonzero(mask)
    x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
    local=mask[y0:y1,x0:x1]
    edges=np.diff(np.r_[0,local.reshape(-1).astype('int8'),0])
    starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    return dict(bbox=[x0,y0,x1,y1],runs=np.stack([starts,ends-starts],axis=1).tolist(),
                area=int(len(xs)),centroid=[float(xs.mean()),float(ys.mean())])


def contains(region,point):
    if point is None or not region.get('visible',True):return False
    x,y=point;x0,y0,x1,y1=region['bbox']
    if not x0<=x<x1 or not y0<=y<y1:return False
    index=(int(y)-y0)*(x1-x0)+int(x)-x0
    # Cropped run-length encoding preserves holes and exact foreground pixels.
    return any(start<=index<start+length for start,length in region['runs'])


def decoded_mask(region,shape):
    x0,y0,x1,y1=region['bbox'];local=np.zeros((y1-y0)*(x1-x0),bool)
    for start,length in region['runs']:local[start:start+length]=True
    mask=np.zeros(shape,bool);mask[y0:y1,x0:x1]=local.reshape(y1-y0,x1-x0)
    return mask


def normalized_polygon(points,bbox):
    x0,y0,x1,y1=bbox
    return [[(x-x0)/max(x1-x0-1,1),(y-y0)/max(y1-y0-1,1)] for x,y in points]


def projected_polygon(binding,region):
    polygon=binding.get('local_polygon')
    if not polygon:return None
    x0,y0,x1,y1=region['bbox']
    return [[x0+u*max(x1-x0-1,1),y0+v*max(y1-y0-1,1)] for u,v in polygon]


class MaskSubregions:
    """Mutual-best centroid/shape assignment; ambiguity never silently moves truth."""
    def __init__(self,min_area=20):
        self.min_area=min_area;self.records={};self.next_ids={};self.frame_index=None;self.timestamp=None
        self.components={};self.shape=None
        self.keep=set();self.geometry_valid=True
        self.piece_names=PieceNames()

    def _parts(self,component):
        count,labels,stats,_=cv2.connectedComponentsWithStats(component.mask.astype('uint8'))
        result=[]
        for index in range(1,count):
            if stats[index,4]<self.min_area:continue
            mask=labels==index;region=encode_mask(mask);x0,y0,x1,y1=region['bbox']
            region.update(component_id=component.component_id,component_label=component.label,
                descriptor=cv2.resize(mask[y0:y1,x0:x1].astype('uint8'),(32,32),interpolation=cv2.INTER_NEAREST).astype(bool),
                aspect=(x1-x0)/max(y1-y0,1),visible=True)
            result.append(region)
        return sorted(result,key=lambda r:(r['centroid'][1],r['centroid'][0]))

    @staticmethod
    def shape_iou(a,b):
        return float(np.logical_and(a,b).sum()/max(np.logical_or(a,b).sum(),1))

    def _cost(self,old,new):
        distance=math.dist(old['centroid'],new['centroid'])
        x0,y0,x1,y1=old['bbox']
        gate=max(24.,.65*math.hypot(x1-x0,y1-y0),.04*math.hypot(*self.shape))
        ratio=new['area']/old['area']
        if distance>gate or not .2<=ratio<=5:return math.inf
        shape=self.shape_iou(old['descriptor'],new['descriptor'])
        return .55*distance/gate+.3*(1-shape)+.15*abs(math.log(ratio))

    def _new(self,part,status='TRACKING',reason=''):
        number=self.next_ids.get(part['component_id'],1);self.next_ids[part['component_id']]=number+1
        record={**part,'subregion_id':f"{part['component_id']}_region_{number:03d}",'number':number,
            'status':status,'reason':reason,'reference_area':part['area'],'reference_aspect':part['aspect'],
            'reference_descriptor':part['descriptor'].copy()}
        self.records[record['subregion_id']]=record
        return record

    def seed(self,frame,components):
        self.__init__(self.min_area);self.shape=frame.image.shape[:2]
        self.components={c.component_id:c.label for c in components}
        for component in components:
            for part in self._parts(component):self._new(part)
        self.frame_index,self.timestamp=frame.index,frame.timestamp

    def observe(self,frame,components,replace=False):
        if self.frame_index is None:self.seed(frame,components);return
        if frame.index<self.frame_index or frame.index==self.frame_index and not replace:return
        previous={key:deepcopy(value) for key,value in self.records.items() if value['visible']}
        for record in self.records.values():record.update(visible=False,status='LOST',reason='Region is no longer visible')
        if frame.image.shape[:2]!=self.shape or frame.timestamp<=self.timestamp and not replace:
            self.geometry_valid=False
            self.frame_index,self.timestamp=frame.index,frame.timestamp
            return
        for component in components:
            parts=self._parts(component)
            old=[r for r in previous.values() if r['component_id']==component.component_id]
            costs=np.array([[self._cost(a,b) for b in parts] for a in old],dtype=float).reshape(len(old),len(parts))
            matched=set();topology=len(old)!=len(parts)
            for i,before in enumerate(old):
                if not parts:continue
                order=np.argsort(costs[i]);j=int(order[0]);cost=costs[i,j]
                if not math.isfinite(cost):continue
                column=np.sort(costs[:,j]);row=np.sort(costs[i])
                if int(np.argmin(costs[:,j]))!=i:continue
                if (len(row)>1 and row[1]-cost<.12) or (len(column)>1 and column[1]-cost<.12):continue
                part=parts[j];matched.add(j)
                ratio=part['area']/before['reference_area'];aspect=part['aspect']/before['reference_aspect']
                shape=self.shape_iou(before['reference_descriptor'],part['descriptor'])
                shift=[part['centroid'][k]-before['centroid'][k] for k in range(2)]
                split=topology and any(contains(before,[other['centroid'][k]-shift[k] for k in range(2)]) for n,other in enumerate(parts) if n!=j)
                merged=topology and any(contains(part,[other['centroid'][k]+shift[k] for k in range(2)]) for other in old if other['subregion_id']!=before['subregion_id'])
                good=not split and not merged and .70<=ratio<=1.35 and .6<=aspect<=1.67 and shape>=.60 and not component.uncertain and component.tracking_status!='LOST'
                reason='' if good else 'Regions merged, split, changed shape or tracking became uncertain'
                self.records[before['subregion_id']]={**before,**part,'status':'TRACKING' if good else 'UNCERTAIN','reason':reason}
            for j,part in enumerate(parts):
                if j not in matched:self._new(part,'UNCERTAIN','New or ambiguously matched region; review its identity')
        self.frame_index,self.timestamp=frame.index,frame.timestamp
        self.records={key:r for key,r in self.records.items() if r['visible'] or key in self.keep}

    def confirm(self,identifier):
        record=self.records.get(identifier)
        if not record or not record['visible']:raise ValueError('Choose a currently visible food region')
        record.update(status='TRACKING',reason='',reference_area=record['area'],reference_aspect=record['aspect'],
                      reference_descriptor=record['descriptor'].copy())

    def public_records(self):
        return [{**{k:deepcopy(v) for k,v in record.items() if k not in {'descriptor','reference_descriptor','reference_area','reference_aspect','aspect'}},
                 'display_name':self.piece_names.name(record)}
                for record in self.records.values()]


def subregion_at(context,component_id,position,override=None):
    regions=[r for r in context.get('subregions',[]) if r['component_id']==component_id]
    visible=[r for r in regions if contains(r,position)]
    if len(visible)!=1:return None,None
    observed=visible[0]
    if override is not None:
        references=[r for r in context.get('reference_regions',[]) if r['component_id']==component_id]
        target=next((r for r in [*regions,*references] if r['subregion_id']==override),None)
        if target is None:raise ValueError('Choose a subregion belonging to the captured sample food')
        # An explicit historical identity correction affects this sample only.
        return override,{**observed,'subregion_id':override,'status':'RESEARCHER_CONFIRMED'}
    return (observed['subregion_id'] if observed['status']=='TRACKING' else None),observed


def moving_truth_at(data,context,component_label,component_id,position,reliable=True,override=None):
    result=dict(ground_truth_mode=MODE,ground_truth_status='UNRESOLVED',ground_truth_tracking_status='UNCERTAIN',
        ground_truth_component=None,ground_truth_subregion_id=None,ground_truth_region_id=None,
        final_subregion_id=None,sample_inside_contaminated_region=None,allergen_present=None,
        ground_truth_reason='A matching captured region and sample location are required')
    if not context or not context.get('confirmed'):return result
    result['ground_truth_tracking_status']='UNCERTAIN' if any(value!='TRACKING' for value in context['tracking'].values()) else 'TRACKING'
    if not reliable or position is None:return result
    if len(position)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in position):return result
    width,height=context['frame_size_wh']
    if not 0<=position[0]<width or not 0<=position[1]<height or component_id not in context['components']:return result
    if context['components'][component_id].strip().casefold()!=component_label.strip().casefold():return result
    bindings=context['bindings']
    relevant=[binding for binding in bindings if binding['component_id']==component_id]
    identifier,observed=subregion_at(context,component_id,position,override)
    result['final_subregion_id']=identifier
    if override is not None and (observed is None or identifier is None):
        result['ground_truth_reason']='The sample location has no uniquely visible food area'
        return result
    owners={b['component_id'] for b in bindings}
    result['ground_truth_component']=next(iter(owners)) if len(owners)==1 else None
    if len(relevant)==1:result['ground_truth_subregion_id']=relevant[0]['subregion_id']
    if relevant:
        uncertain=[b for b in relevant if context['tracking'].get(b['region_id'])!='TRACKING']
        if uncertain and override is None:
            result['ground_truth_reason']=WARNING
            return result
        if observed is not None and identifier is None:
            result['ground_truth_reason']='Sample subregion identity is uncertain'
            return result
    result.update(ground_truth_status='RESOLVED',ground_truth_tracking_status='RESEARCHER_CONFIRMED' if override else result['ground_truth_tracking_status'],
        sample_inside_contaminated_region=False,allergen_present=False,ground_truth_reason='Sample is outside the contaminated subregion')
    for binding in relevant:
        if identifier!=binding['subregion_id']:continue
        polygon=projected_polygon(binding,observed)
        inside=polygon is None or cv2.pointPolygonTest(np.array(polygon,np.float32),tuple(float(v) for v in position),False)>=0
        result.update(ground_truth_subregion_id=binding['subregion_id'])
        if inside:
            result.update(ground_truth_region_id=binding['region_id'],sample_inside_contaminated_region=True,
                          allergen_present=True,ground_truth_reason='Sample is inside the current contaminated subregion area')
            break
    return result


class SubregionGroundTruthSetup(LocalGroundTruthSetup):
    def __init__(self,data):
        super().__init__(data)
        self.registry=MaskSubregions();self.contexts=deque(maxlen=16);self.latched=set();self.reference_key=None
        self.last_signature=None
        self.last_fingerprint=None
        self.reference_regions=[];self.reference_image_reference=None

    def prepare_reference(self,frame,components):
        if self.registry.frame_index is None:
            self.registry.seed(frame,components)
            self.reference_key=context_fingerprint(frame,components)
            self.data['frame_size_wh']=list(frame.image.shape[1::-1])
            self.last_signature=tuple((c.component_id,id(c.mask)) for c in components)
            self.last_fingerprint=mask_fingerprint(components)

    def invalidate(self,clear=False):
        super().invalidate(True)
        self.registry=MaskSubregions();self.contexts.clear();self.latched.clear();self.reference_key=None
        self.last_signature=None
        self.last_fingerprint=None
        self.reference_regions=[];self.reference_image_reference=None

    def select(self,component_id,subregion_id,components,region_id=None):
        if self.drawing:raise ValueError('Save or cancel the current area first')
        record=self.registry.records.get(subregion_id)
        if not record or record['component_id']!=component_id or not record['visible']:
            raise ValueError('Choose one currently visible region of the selected food')
        if region_id is False:region_id=None
        elif region_id is None and len(self.data['contaminated_regions'])==1:region_id=self.data['contaminated_regions'][0]['region_id']
        if region_id is None:region_id=f'allergen_region_{self.next_region:03d}';self.next_region+=1
        binding=dict(region_id=region_id,component_id=component_id,component_label=record['component_label'],
                     subregion_id=subregion_id,local_polygon=None)
        self.data['contaminated_regions']=[r for r in self.data['contaminated_regions'] if r['region_id']!=region_id]+[binding]
        self.contaminated=True;self.data['contaminated_trial']=True;self.changed()

    def select_point(self,component_id,point,components,region_id=None):
        records=self.registry.public_records()
        matches=[r for r in records if r['component_id']==component_id and contains(r,point)]
        if len(matches)!=1:raise ValueError('Click inside one visible region of the selected food')
        self.select(component_id,matches[0]['subregion_id'],components,region_id)

    def begin(self,component_id,components,region_id=None):
        if self.drawing:raise ValueError('Save or cancel the current area first')
        binding=next((r for r in self.data['contaminated_regions'] if (r['region_id']==region_id if region_id else r['component_id']==component_id)),None)
        if binding is None:raise ValueError('Choose the contaminated food region before marking a smaller area')
        self.drawing={**deepcopy(binding),'polygon':[]};self.changed()

    def save_area(self,frame,components):
        if self.drawing is None:raise ValueError('Mark an area first')
        region=self.registry.records[self.drawing['subregion_id']]
        points=self.drawing['polygon'];mask=polygon_mask(points,frame.image.shape[:2])
        current=decoded_mask(region,frame.image.shape[:2])
        if not (mask&current).any():raise ValueError('Mark an area inside the selected food region')
        x0,y0,x1,y1=region['bbox']
        if any(not x0<=x<x1 or not y0<=y<y1 for x,y in points):raise ValueError('Keep the smaller area inside the selected region')
        binding={k:v for k,v in self.drawing.items() if k!='polygon'}
        binding['local_polygon']=normalized_polygon(points,region['bbox'])
        self.data['contaminated_regions']=[r for r in self.data['contaminated_regions'] if r['region_id']!=binding['region_id']]+[binding]
        self.drawing=None;self.changed()

    def confirm(self,frame,components):
        if self.drawing:raise ValueError('Save or cancel the current area first')
        if self.contaminated and not self.data['contaminated_regions']:raise ValueError('Choose the contaminated food region first')
        self.prepare_reference(frame,components)
        for binding in self.data['contaminated_regions']:
            self.registry.confirm(binding['subregion_id']);self.latched.discard(binding['region_id'])
        self.data.update(confirmed=True,frame_size_wh=list(frame.image.shape[1::-1]),
            reference_frame_index=frame.index,reference_timestamp=frame.timestamp,
            reference_fingerprint=context_fingerprint(frame,components))
        self.reference_regions=[r for r in self.registry.public_records() if r['visible']]
        self.reference_image_reference=None
        self.revision+=1;self._remember()

    def set_reference_image(self, reference):
        self.reference_image_reference=reference;self._remember()

    def _remember(self):
        self.registry.keep={r['subregion_id'] for r in self.data['contaminated_regions']}
        tracking={}
        for binding in self.data['contaminated_regions']:
            record=self.registry.records.get(binding['subregion_id'])
            if record is None or record['status']!='TRACKING' or not record['visible']:self.latched.add(binding['region_id'])
            tracking[binding['region_id']]='UNCERTAIN' if binding['region_id'] in self.latched else 'TRACKING'
        context=dict(mode=MODE,confirmed=self.data['confirmed'] and self.registry.geometry_valid,frame_index=self.registry.frame_index,
            timestamp=self.registry.timestamp,frame_size_wh=list(self.registry.shape[::-1]),
            components=deepcopy(self.registry.components),bindings=deepcopy(self.data['contaminated_regions']),
            reference_regions=deepcopy(self.reference_regions),reference_image_reference=self.reference_image_reference,
            reference_frame_index=self.data.get('reference_frame_index'),reference_timestamp=self.data.get('reference_timestamp'),
            subregions=self.registry.public_records(),tracking=tracking,revision=self.revision)
        if self.contexts and self.contexts[-1]['frame_index']==context['frame_index']:self.contexts.pop()
        self.contexts.append(context)

    def observe(self,frame,components):
        if not self.data['confirmed'] or self.registry.frame_index is None:return
        if frame.index<self.registry.frame_index:return
        signature=tuple((c.component_id,id(c.mask)) for c in components)
        replace=frame.index==self.registry.frame_index
        if replace and signature==self.last_signature and not any(c.mask.flags.writeable for c in components):return
        fingerprint=mask_fingerprint(components)
        if replace and fingerprint==self.last_fingerprint:
            self.last_signature=signature;return
        self.registry.observe(frame,components,replace=replace)
        self.last_signature=signature;self.last_fingerprint=fingerprint;self._remember()

    def capture(self,frame,components):
        if not self.data['confirmed']:
            return dict(mode=MODE,confirmed=False,frame_index=frame.index,timestamp=frame.timestamp,reason='Ground truth is being reviewed')
        self.observe(frame,components)
        context=next((c for c in reversed(self.contexts) if c['frame_index']==frame.index and c['timestamp']==frame.timestamp),None)
        return deepcopy(context) if context else dict(mode=MODE,confirmed=False,frame_index=frame.index,
            timestamp=frame.timestamp,reason='No matching ground truth snapshot was available')

    def state(self):
        state=super().state();records=self.registry.public_records()
        tracking=self.contexts[-1]['tracking'] if self.contexts else {}
        uncertain=any(v!='TRACKING' for v in tracking.values())
        state.update(mode=MODE,subregions=[{k:v for k,v in r.items() if k!='runs'} for r in records],
            coordinate_frame='subregion_relative',
            tracking_status='UNCERTAIN' if uncertain else 'TRACKING',tracking_warning=WARNING if uncertain else '',
            tracking_frame_index=self.registry.frame_index)
        # Compatibility with the existing private setup renderer, not persisted truth.
        for binding in state['contaminated_regions']:
            region=next((r for r in records if r['subregion_id']==binding['subregion_id'] and r['visible']),None)
            if region:
                polygon=projected_polygon(binding,region)
                if polygon is None:
                    contours,_=cv2.findContours(decoded_mask(region,self.registry.shape).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    polygon=max(contours,key=cv2.contourArea)[:,0,:].tolist()
                binding['polygon']=[[round(x),round(y)] for x,y in polygon]
        return state
