"""Infer the shared ViT-L prior from the restored PNG sequence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image


def main():
    p=argparse.ArgumentParser()
    p.add_argument('frames',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--vda-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--prior-form',choices=('relative','metric'),default='relative')
    a=p.parse_args()
    if not a.checkpoint.is_file() or not a.vda_root.is_dir():
        raise RuntimeError('VDA source and checkpoint are required')
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        return h.hexdigest()
    expected={'relative':'43df27c6b396042ba34ff7b798ab279f64d204d2e86d7a373968f8fa36d0e6fa',
              'metric':'24eba25342e7ee0f054be25da6a852ebd7cfa40cd6bf41a353ecb6abfe24e620'}
    checkpoint_sha256=digest(a.checkpoint)
    if checkpoint_sha256!=expected[a.prior_form]:
        raise RuntimeError('checkpoint SHA-256 differs from the expected model')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    sys.path.insert(0,str(a.vda_root))
    from video_depth_anything.video_depth import VideoDepthAnything
    model=VideoDepthAnything(encoder='vitl',features=256,out_channels=[256,512,1024,1024],
                            metric=a.prior_form=='metric')
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu'),strict=True)
    model=model.to('cuda').eval()
    paths=sorted(a.frames.glob('*.png'))
    if not paths:
        raise RuntimeError('no restored RGB frames')
    frames=np.stack([np.asarray(Image.open(path).convert('RGB'),dtype=np.uint8) for path in paths],axis=0)
    if frames.shape[1:]!=(480,640,3):
        raise RuntimeError('expected restored 640x480 RGB frames')
    with torch.no_grad():
        values,_=model.infer_video_depth(frames,target_fps=-1,input_size=518,device='cuda',fp32=False)
    values=np.asarray(values,dtype=np.float32)
    if len(values)!=len(paths) or not np.all(np.isfinite(values)) or np.any(values<0.):
        raise RuntimeError('invalid VDA output')
    a.output.mkdir(parents=True,exist_ok=False)
    for i,value in enumerate(values):
        np.save(a.output/f'{i:06d}.npy',value)
    (a.output/'receipt.json').write_text(json.dumps(dict(prior_form=a.prior_form,
        checkpoint_sha256=checkpoint_sha256,frames=len(paths),
        outputs=[dict(name=x.name,sha256=digest(x)) for x in sorted(a.output.glob('*.npy'))]),indent=2)+'\n')


if __name__=='__main__':main()
