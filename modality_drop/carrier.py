"""The fixed x265, Upscale-A-Video and Video Depth Anything path."""
from pathlib import Path
import json
import os
import subprocess


def run(command, log, cwd=None):
    with Path(log).open('a') as f:
        try:
            subprocess.run([str(x) for x in command], cwd=cwd, check=True,
                           stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ,'HF_HUB_OFFLINE':'1',
                                'PYTORCH_CUDA_ALLOC_CONF':'max_split_size_mb:256'})
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'{Path(command[0]).name} failed (exit status {exc.returncode}); '
                               f'see {Path(log).absolute()}') from exc


def encode_rgb(rgb, output, ffmpeg, *, crf=22, size=(160,120)):
    if type(crf) is not int or not 0 <= crf <= 51:
        raise RuntimeError('CRF must be an integer from 0 to 51')
    if tuple(size) not in ((160,120),(128,96)):
        raise RuntimeError('carrier resolution must be 160x120 or 128x96')
    rgb,output = Path(rgb),Path(output)
    paths = sorted(rgb.glob('*.png'))
    frames = len(paths)
    if output.exists():
        raise RuntimeError(f'output already exists: {output}')
    if not frames or any(not path.is_file() or path.name != f'{i:06d}.png'
                         for i, path in enumerate(paths)):
        raise RuntimeError('RGB frames must be a nonempty consecutive sequence from 000000.png')
    output.mkdir(parents=True)
    run([ffmpeg,'-y','-loglevel','error','-framerate','15','-start_number','0',
         '-i',rgb/'%06d.png','-frames:v',frames,'-vf',f'scale={size[0]}:{size[1]}',
         '-c:v','libx265','-crf',crf,'-pix_fmt','yuv420p',output/'lr.mp4'],output/'encode.log')
    (output/'settings.json').write_text(json.dumps(dict(crf=crf,size=list(size),frames=frames),indent=2)+'\n')


def restore(bitstream, output, *, ffmpeg, ffprobe, uav_root, uav_python,
            vda_root, vda_python, checkpoint):
    bitstream,output,uav_root = Path(bitstream).absolute(),Path(output).absolute(),Path(uav_root).absolute()
    uav_python=Path(uav_python).absolute()
    vda_python=Path(vda_python).absolute()
    if output.exists():
        raise RuntimeError(f'output already exists: {output}')
    for path in (bitstream,ffmpeg,ffprobe,uav_python,vda_python,checkpoint,
                 uav_root/'inference_upscale_a_video.py',Path(vda_root)/'video_depth_anything/video_depth.py'):
        if not Path(path).is_file():
            raise RuntimeError(f'missing restoration dependency: {path}')
    try:
        probe = subprocess.check_output([str(ffprobe),'-v','error','-select_streams','v:0',
                     '-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',str(bitstream)])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'{Path(ffprobe).name} failed (exit status {exc.returncode}) '
                           f'while probing {bitstream}') from exc
    shape=json.loads(probe)['streams']
    if len(shape)!=1 or (shape[0]['width'],shape[0]['height']) not in ((160,120),(128,96)):
        raise RuntimeError('unexpected carrier resolution')
    expected=int(shape[0]['nb_read_frames'])
    output.mkdir(parents=True)
    run([uav_python,uav_root/'inference_upscale_a_video.py','-i',bitstream,'-o',output/'uav',
         '-n','150','-g','6','-s','20','-p','13,15','--no_llava'],
         output/'restore.log',cwd=uav_root)
    videos=sorted((output/'uav').rglob('*.mp4'))
    if len(videos)!=1:
        raise RuntimeError('expected one restored RGB video')
    frames=output/'frames';frames.mkdir()
    normalize=[] if shape[0]['width']==160 else ['-vf','scale=640:480:flags=bilinear']
    run([ffmpeg,'-y','-loglevel','error','-i',videos[0],*normalize,'-start_number','0',frames/'%06d.png'],output/'restore.log')
    if len(list(frames.glob('*.png')))!=expected:
        raise RuntimeError('restored frame count differs')
    run([vda_python,Path(__file__).with_name('vda.py'),frames,output/'prior',
         '--vda-root',Path(vda_root).absolute(),'--checkpoint',Path(checkpoint).absolute()],output/'prior.log')
