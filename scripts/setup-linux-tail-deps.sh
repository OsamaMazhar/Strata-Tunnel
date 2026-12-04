#!/usr/bin/env bash
# System packages for a Pascal Linux tail on Ubuntu 20.04 (focal) and derivatives such as elementary OS 6 / Mint 20.
# Installs: NVIDIA driver 535 (newest branch that still supports Pascal well with CUDA 12.2), CUDA toolkit 12.2 from
# NVIDIA's apt repository, gcc/g++ 10, Python 3.10 from the deadsnakes PPA, OpenSSH server, and cmake/ninja from pip.
# Review before running: it adds two apt sources and needs sudo. Reboot after a driver install.
#
#   scripts/setup-linux-tail-deps.sh
set -euo pipefail
. /etc/os-release
CODENAME=${UBUNTU_CODENAME:-$VERSION_CODENAME}
[ "$CODENAME" = focal ] || echo "warning: tested on Ubuntu 20.04 (focal), this is $CODENAME" >&2

sudo apt-get update
sudo apt-get install -y build-essential gcc-10 g++-10 git curl ethtool openssh-server software-properties-common \
    python3-pip

# NVIDIA driver from the Ubuntu archive (skip if nvidia-smi already reports 535 or newer)
if ! nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -qE '^(53[5-9]|5[4-9][0-9])'; then
    sudo apt-get install -y nvidia-driver-535
    echo "Reboot, then run this script again." && exit 0
fi

# CUDA 12.2 toolkit from NVIDIA's repository (toolkit only: keeps the driver above)
if [ ! -x /usr/local/cuda-12.2/bin/nvcc ]; then
    curl -fsSLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb
    sudo apt-get update
    sudo apt-get install -y cuda-toolkit-12-2
fi

# Python 3.10 for the tail stage and the model packer (focal ships 3.8)
if ! command -v python3.10 >/dev/null; then
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt-get update
fi
sudo apt-get install -y python3.10 python3.10-venv

# CMake >= 3.24 and Ninja (focal ships CMake 3.16)
python3 -m pip install --user --upgrade "cmake>=3.24" ninja

export PATH="$HOME/.local/bin:$PATH"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
/usr/local/cuda-12.2/bin/nvcc --version | tail -1
g++-10 --version | head -1; python3.10 --version; cmake --version | head -1; ninja --version
echo 'Add ~/.local/bin to PATH (e.g. in ~/.profile) so cmake and ninja are found.'
