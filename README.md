# Modality-Drop Codec

Code for the paper *Modality-Drop RGB-D Video Coding with Rate-Adaptive Metric-Depth Side Information* (IEEE Transactions on Multimedia).

## Installation

Requires Linux, an NVIDIA GPU and FFmpeg with libx265.

```bash
python3.9 -m venv .venv-uav && .venv-uav/bin/pip install -r requirements/upscale-a-video.txt
python3.10 -m venv .venv && .venv/bin/pip install -r requirements/vda.txt

mkdir -p third_party pretrained
git clone https://github.com/sczhou/Upscale-A-Video third_party/Upscale-A-Video
git clone https://github.com/DepthAnything/Video-Depth-Anything third_party/Video-Depth-Anything
for c in vvenc vvdec; do
  git clone https://github.com/fraunhoferhhi/$c third_party/$c
  cmake -S third_party/$c -B third_party/$c/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
  cmake --build third_party/$c/build -j4
done
```

Place the [Upscale-A-Video models](https://github.com/sczhou/Upscale-A-Video#-dependencies-and-installation) in `pretrained/upscale_a_video/` and link them with `ln -sr pretrained/upscale_a_video third_party/Upscale-A-Video/pretrained_models/upscale_a_video`. Download the [Video Depth Anything Large](https://huggingface.co/depth-anything/Video-Depth-Anything-Large) checkpoint to `pretrained/video_depth_anything_vitl.pth`.

## Usage

Inputs are 640×480 RGB frames `inputs/rgb/000000.png, …` and, for encoding, depth frames `inputs/depth/000000.npy, …` in metres (0 for missing values; indoor scenes up to 15 m).

```bash
source .venv/bin/activate

# Sender
python -m modality_drop carrier-encode --rgb inputs/rgb --output outputs/rgb
python -m modality_drop restore --bitstream outputs/rgb/lr.mp4 --output outputs/encoder
python -m modality_drop encode --prior outputs/encoder/prior --depth inputs/depth --kind affine --output outputs/affine.bin
python -m modality_drop encode --prior outputs/encoder/prior --depth inputs/depth --kind sparse --k 4 --output outputs/sparse.bin
python -m modality_drop encode --prior outputs/encoder/prior --depth inputs/depth --kind dense --qp 32 --output outputs/dense

# Receiver (outputs/rgb/lr.mp4 and one depth stream are transmitted)
python -m modality_drop restore --bitstream outputs/rgb/lr.mp4 --output outputs/decoder
python -m modality_drop decode --prior outputs/decoder/prior --stream outputs/affine.bin --output outputs/decoded-affine
python -m modality_drop decode --prior outputs/decoder/prior --stream outputs/sparse.bin --output outputs/decoded-sparse
python -m modality_drop decode --prior outputs/decoder/prior --stream outputs/dense --output outputs/decoded-dense
```

## Citation

```bibtex
@article{liu_modality_drop_rgbd,
  author = {Liu, Qi and Chen, Huajun and Wang, Yifei},
  title = {Modality-Drop {RGB-D} Video Coding with Rate-Adaptive Metric-Depth Side Information},
  journal = {IEEE Transactions on Multimedia},
  note = {Accepted for publication}
}
```
