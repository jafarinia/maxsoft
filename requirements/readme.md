# Requirements

The system and software requirements needed to reproduce the experiments in this paper.  
You may either:

- Install dependencies manually using `req.txt`.
- Use the provided Docker image. (suggester)

## System Requirements

- **Operating System**: Ubuntu 22.04 LTS (or 20.04 LTS), or a compatible Linux distribution  
- **Python**: Version 3.8 or later  
- **GPU**: CUDA-compatible GPU

### Notes

- **GPU Requirement**: The MIL training code **must** be run on a GPU.
- **Disk Space**: Ensure sufficient disk space for dataset downloads and preprocessing.
  - Raw whole-slide images (WSIs) are extremely large, especially compared to pre-computed embeddings.

---

## Software Requirements

### 1. AWS CLI (for CAMELYON16)

To download the raw whole-slide images of the
[CAMELYON16 dataset](https://camelyon16.grand-challenge.org/Data/),
you need the [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/cli-chap-welcome.html).

Install it using:

```bash
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
./aws/install
````

---

### 2. GDC Data Transfer Tool (for TCGA)

To download the
[TCGA-LUAD dataset](https://portal.gdc.cancer.gov/projects/TCGA-LUAD),
the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool) is required.

> **Note**: This tool is automatically downloaded and installed when running the
> `download_tcga_lung.sh` script. No manual installation is required.

---

### 3. OpenSlide (optional, for slide patching)

[OpenSlide](https://openslide.org/api/python/) is required **only if** you intend to patch whole-slide images yourself.

Install OpenSlide with:

```bash
apt-get update
apt-get install openslide-tools
```

---

### 4. Python Dependencies

All required Python packages can be installed via:

```bash
pip install -r req.txt
```

## Ready-to-Use Docker Image

We provide the Docker image that matches our experimental environment.

### Prerequisites

Make sure the following are installed:

* [Docker](https://docs.docker.com/engine/install/ubuntu)
* [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

---

### Download and Load the Docker Image

Download the Docker image tar file from:

* [https://huggingface.co/Amirhosseinalamdar/navmil-image/resolve/main/histo.tar](https://huggingface.co/Amirhosseinalamdar/navmil-image/resolve/main/histo.tar)

The image is based on:

* `nvcr.io/nvidia/pytorch:23.04-py3`
  with additional required packages preinstalled.

Load the image:

```bash
docker load --input histo.tar
```

---

### Create and Run a Container

Create a container from the image:

```bash
docker run \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p <PORT_NO>:22 \
  -itd \
  --name <NAME> \
  --mount type=bind,source=<REAL_PATH>,target=<VIRTUAL_PATH> \
  histo:1.0
```

**Parameter explanation:**

* `<PORT_NO>`: Host port mapped to container port 22

  * If you SSH to a different port, adjust accordingly.
* `<NAME>`: Arbitrary name for the container.
* `<REAL_PATH>`: Path on the host machine.
* `<VIRTUAL_PATH>`: Path inside the container where `<REAL_PATH>` is mounted.

---

### Access the Container

To open an interactive shell:

```bash
docker exec -it <NAME> bash
```

If an OpenSSH server is configured inside the container, you may also SSH directly into it.

---

### Additional Packages Inside the Container

Once inside the container, install the following packages:

```bash
pip install tabulate
pip install scikit-image
```

Install ASAP (required for some slide-processing utilities):

```bash
wget https://github.com/computationalpathologygroup/ASAP/releases/download/ASAP-2.1/ASAP-2.1-py38-Ubuntu2004.deb
sudo apt install ./ASAP-2.1-py38-Ubuntu2004.deb
```

Verify and configure ASAP:

```bash
dpkg -L asap | grep multiresolution
export PYTHONPATH=$PYTHONPATH:/opt/ASAP/bin
source ~/.bashrc   # or ~/.zshrc
```

---

## Reproducibility Notes

* For the closest reproduction of our reported results, we recommend using:

  * **GPU**: NVIDIA RTX 4090
  * **Docker setup** described above

* We observed that:

  * Changing the GPU model, or
  * Changing the PyTorch version, can sometimes lead to differences in a small number of results.


## Hyperparameter Recommendations for Custom Setups

If you are running experiments on a different hardware or software configuration, we recommend performing a hyperparameter sweep over:

* **Learning Rate (LR)**:

  ```
  [0.1, 0.2, 0.002, 0.0002]
  ```

* **Weight Decay (WD)**:

  ```
  [0.05, 0.005, 0.0005]
  ```

* **Weight Initialization (WI)**:

  ```
  [xavier-uniform, truncated-normal, orthogonal]
  ```

This typically yields stable and competitive performance across a wide range of setups.
