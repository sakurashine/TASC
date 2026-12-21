## Requirements

The implementation is based on Python and PyTorch.

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

## Pretrained Models

Please download the pretrained TASC model and place it in the designated checkpoint directory.

- **stage1:** [Google Drive](https://drive.google.com/file/d/1b2i2vOQOqs9Kotvc4-oR9rySnx-bsae9/view?usp=drive_link)
- **stage2:** [Google Drive](https://drive.google.com/file/d/1b2i2vOQOqs9Kotvc4-oR9rySnx-bsae9/view?usp=drive_link)

## Inference

To perform low-light image enhancement using the pretrained model, run:

```bash
python evaluate.py --config config.yml --resume "ckpt/U3D/model_latest.pth.tar" \
```

## Train

To perform model training from scratch, run:

```bash
python train.py --config 'config.yml'
```
