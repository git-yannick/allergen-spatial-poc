"""Researcher-only original-area choices; independent of live ID counters."""
import cv2
import numpy as np

from .subregion_ground_truth import decoded_mask


def area_letter(index):
    text='';index+=1
    while index:
        index,remainder=divmod(index-1,26);text=chr(65+remainder)+text
    return text


def reference_choices(context,component_id):
    if not context:return []
    regions=[r for r in context.get('reference_regions',[]) if r['component_id']==component_id]
    return [dict(subregion_id=r['subregion_id'],letter=area_letter(i),
                 label=f"{r['component_label']} area {area_letter(i)}") for i,r in enumerate(regions)]


def reference_image(image,context,component_id):
    output=image.copy();choices=reference_choices(context,component_id)
    records={r['subregion_id']:r for r in context.get('reference_regions',[])}
    for choice in choices:
        region=records[choice['subregion_id']];mask=decoded_mask(region,image.shape[:2])
        color=(200,155,70)
        output[mask]=(output[mask]*.65+np.array(color)*.35).astype('uint8')
        contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output,contours,-1,color,2)
        x,y=(round(v) for v in region['centroid'])
        label=choice['letter']
        cv2.putText(output,label,(max(3,x-16),max(22,y)),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),3,cv2.LINE_AA)
        cv2.putText(output,label,(max(3,x-16),max(22,y)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(output,'Original reviewed areas',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),3,cv2.LINE_AA)
    cv2.putText(output,'Original reviewed areas',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    return output
