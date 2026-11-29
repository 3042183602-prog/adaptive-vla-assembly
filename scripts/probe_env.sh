#!/usr/bin/env bash
set +e
echo "== host =="; hostname; uname -a
echo "== gpu =="; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || echo "nvidia-smi FAILED"
echo "== cuda =="; nvcc --version 2>/dev/null | tail -2; ls -d /usr/local/cuda* 2>/dev/null
echo "== python =="; which python python3 conda mamba 2>/dev/null; python3 -V 2>&1
echo "== conda envs =="; conda env list 2>/dev/null || echo "no conda"
echo "== isaac =="; ls -d $HOME/IsaacLab $HOME/isaacsim $HOME/isaac-sim /opt/isaac* 2>/dev/null
find $HOME -maxdepth 3 -name 'isaaclab*' 2>/dev/null | head
echo "== torch =="; python3 -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())" 2>&1 | head -2
echo "== disk =="; df -h $HOME /tmp 2>/dev/null | tail -3
echo "== headless =="; echo "DISPLAY=$DISPLAY"; ls /dev/dri 2>/dev/null || echo "no /dev/dri"
