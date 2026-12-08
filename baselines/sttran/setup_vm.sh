set -x
cd /root
python -c "import torchvision, scipy, numpy; print(torchvision.__version__, scipy.__version__, numpy.__version__)"
git clone -q https://github.com/yrcong/STTran && cd STTran && git log -1 --oneline
pip install -q "scipy==1.1.0" cython dill easydict h5py "opencv-python-headless==4.1.2.30" pandas tqdm pyyaml "gdown==4.6.0" pillow==6.2.2 2>&1 | tail -5
pip list 2>/dev/null | grep -iE "torch|scipy|numpy|opencv|gdown|pillow|cython"
cd lib/draw_rectangles && python setup.py build_ext --inplace >/root/build_draw.log 2>&1; echo draw $?
cd ../fpn/box_intersections_cpu && python setup.py build_ext --inplace >/root/build_box.log 2>&1; echo box $?
cd /root/STTran/fasterRCNN/lib && TORCH_CUDA_ARCH_LIST="7.5" python setup.py build develop >/root/build_frcnn.log 2>&1; echo frcnn $?
mkdir -p /root/STTran/fasterRCNN/models /root/ckpt
cd /root && gdown -q "https://drive.google.com/uc?id=1-u930Pk0JYz3ivS6V_HNTM1D5AxmN5Bs" -O /root/STTran/fasterRCNN/models/faster_rcnn_ag.pth; echo gd1 $?
gdown -q "https://drive.google.com/uc?id=1dBE90bQaXB-xogRdyAJa2A5S8RwYvjPp" -O /root/ckpt/sgdet.tar; echo gd2 $?
ls -la /root/STTran/fasterRCNN/models /root/ckpt
echo SETUP_DONE
