"""Inspect held-out originals and export RGB setup evidence; no ML inference."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from src.benchmarking.common import file_hash, write_json
from src.tracking_source import TrackingSource

NAMES=['IMG_3032','IMG_3013','IMG_2862']


def fit(image,width,height):
    h,w=image.shape[:2];scale=min(width/w,height/h)
    resized=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    result=np.zeros((height,width,3),np.uint8)
    y=(height-resized.shape[0])//2;x=(width-resized.shape[1])//2
    result[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    return result


def inspect(directory,output):
    output.mkdir(parents=True,exist_ok=True);reports=[]
    for name in NAMES:
        path=directory/f'{name}.MOV';target=output/name/'setup';target.mkdir(parents=True,exist_ok=True)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:stream_side_data=rotation:format=duration',
            '-of','json',str(path)],text=True))
        stream=probe['streams'][0];source=TrackingSource(path,max_dimension=640)
        try:
            indices=list(dict.fromkeys(np.linspace(0,source.frame_count-1,20).astype(int).tolist()))
            images=[];actual=[]
            for index in indices:
                frame=source.read(index);actual.append(index)
                thumb=fit(frame.image,320,180)
                canvas=cv2.copyMakeBorder(thumb,24,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
                cv2.putText(canvas,f'{name} f{index} {frame.timestamp:.2f}s',(5,17),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
                images.append(canvas)
                cv2.imwrite(str(target/f'rgb_f{index:06d}.png'),frame.image)
            sheet=np.vstack([np.hstack(images[i:i+4]) for i in range(0,len(images),4)])
            cv2.imwrite(str(target/'rgb_contact_sheet.png'),sheet)
            first=source.native_frame(0)
            cv2.imwrite(str(target/'initial_frame.png'),first.image)
            scale=960/max(first.image.shape[:2])
            cv2.imwrite(str(target/'initial_rgb_960.png'),cv2.resize(first.image,
                (round(first.image.shape[1]*scale),round(first.image.shape[0]*scale)),interpolation=cv2.INTER_AREA))
            report=dict(name=name,source_path=str(path.resolve()),source_sha256=file_hash(path),
                duration_seconds=float(stream.get('duration',probe['format']['duration'])),frame_count=source.frame_count,
                fps=source.fps,codec=stream['codec_name'],coded_wh=[stream['width'],stream['height']],
                decoded_wh=list(first.image.shape[1::-1]),tracking_wh=list(source.output_shape[::-1]),
                rotation_degrees=next((s['rotation'] for s in stream.get('side_data_list',[]) if 'rotation' in s),0),
                inspection_source_frames=actual,original_modified=False,working_copy_created=False,
                assessment_status='RGB inspection and researcher-reviewed initialization pending')
            write_json(target/'inspection.json',report);reports.append(report)
            print(json.dumps(report),flush=True)
        finally:source.close()
    write_json(output/'inspection.json',dict(videos=reports,method='Original files decoded by existing TrackingSource; max_dimension=640 unchanged; RGB contact sheets only, no model calls'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/cutie_cross_video'))
    args=p.parse_args();inspect(args.video_dir,args.output)


if __name__=='__main__':main()
