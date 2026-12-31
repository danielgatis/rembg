<p align="center">
  <img src="docs/images/logo.png" alt="Rembg Logo" width="600" />
</p>

<div align="center">
  <p align="center">Rembg is a tool to remove image backgrounds. It can be used as a CLI, Python library, HTTP server, or Docker container.</p>
  <div style="display: flex; flex-direction: row; justify-content: center; gap: 8px; flex-wrap: wrap; margin-top: 8px;">
    <a href="https://img.shields.io/badge/License-MIT-blue.svg"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License" /></a>
    <a href="https://huggingface.co/spaces/KenjieDec/RemBG"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-blue" alt="Hugging Face Spaces" /></a>
    <a href="https://bgremoval.streamlit.app/"><img src="https://img.shields.io/badge/🎈%20Streamlit%20Community-Cloud-blue" alt="Streamlit App" /></a>
    <a href="https://colab.research.google.com/github/danielgatis/rembg/blob/main/docs/rembg.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" /></a>
    <a href="https://repomapr.com/danielgatis/rembg"><img src="https://img.shields.io/badge/RepoMapr-View_Interactive_Diagram-blue?style=flat&logo=github" alt="RepoMapr" /></a>
  </div>
</div>

<br/>

<p align="center">
    <a href="https://trendshift.io/repositories/2846" target="_blank">
        <img src="https://trendshift.io/api/badge/repositories/2846" alt="danielgatis%2Frembg | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/>
    </a>
</p>

## Sponsors

<table>
 <tr>
    <td align="center" vertical-align="center">
      <a href="https://photoroom.com/api/remove-background?utm_source=rembg&utm_medium=github_webpage&utm_campaign=sponsor" >
        <img src="https://www.photoroom.com/favicons/apple-touch-icon.png" width="120px;" alt="PhotoRoom" />
      </a>
    </td>
    <td align="center" vertical-align="center">
      <b>PhotoRoom Remove Background API</b>
      <br />
      <a href="https://photoroom.com/api/remove-background?utm_source=rembg&utm_medium=github_webpage&utm_campaign=sponsor">https://photoroom.com/api</a>
      <br />
      <p width="200px">
        Fast and accurate background remover API<br/>
      </p>
    </td>
  </tr>
</table>

**If this project has helped you, please consider making a [donation](https://www.buymeacoffee.com/danielgatis).**

## Requirements

```text
python: >=3.12, <3.15
```

## Installation

Choose **one** of the following backends based on your hardware:

### CPU support

```bash
pip install "rembg[cpu]" # for library
pip install "rembg[cpu,cli]" # for library + cli
```

### GPU support (NVIDIA/CUDA)

First, check if your system supports `onnxruntime-gpu` by visiting [onnxruntime.ai](https://onnxruntime.ai/getting-started) and reviewing the installation matrix.

<p style="display: flex;align-items: center;justify-content: center;">
  <img alt="onnxruntime-installation-matrix" src="docs/images/onnxruntime-installation-matrix.png" width="400" />
</p>

If your system is compatible, run:

```bash
pip install "rembg[gpu]" # for library
pip install "rembg[gpu,cli]" # for library + cli
```

> **Note:** NVIDIA GPUs may require `onnxruntime-gpu`, CUDA, and `cudnn-devel`. See [#668](https://github.com/danielgatis/rembg/issues/668#issuecomment-2689830314) for details. If `rembg[gpu]` doesn't work and you can't install CUDA or `cudnn-devel`, use `rembg[cpu]` with `onnxruntime` instead.

### GPU support (AMD/ROCm)

ROCm support requires the `onnxruntime-rocm` package. Install it by following [AMD's documentation](https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/native_linux/install-onnx.html).

Once `onnxruntime-rocm` is installed and working, install rembg with ROCm support:

```bash
pip install "rembg[rocm]" # for library
pip install "rembg[rocm,cli]" # for library + cli
```

### Apple Silicon (CoreML)

rembg runs on the CPU on macOS. The `onnxruntime` macOS wheels also include CoreML, which you can turn on with `providers`:

```python
from rembg import new_session

session = new_session(
    "isnet-general-use",
    providers=[
        ("CoreMLExecutionProvider", {"ModelCacheDirectory": "/path/to/cache"}),
        "CPUExecutionProvider",
    ],
)
```

Or with the CLI:

```shell
rembg p -m isnet-general-use -x '{"providers": [["CoreMLExecutionProvider", {"ModelCacheDirectory": "/path/to/cache"}], "CPUExecutionProvider"]}' path/to/input path/to/output
```

CoreML compiles the model when the session is created, which takes several seconds. `ModelCacheDirectory` keeps the result for the next run. onnxruntime never clears that directory, so empty it if you replace a model file.

It helps `isnet-general-use` and `u2net_human_seg` when you process many images. Avoid it with `birefnet-general`: compiling it can take minutes and a lot of memory. See the [CoreML options](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html).

### HEIC/HEIF/AVIF support (optional)

Add the `heif` extra to read HEIC, HEIF, and AVIF images via `pillow-heif` (combine it with your hardware backend):

```bash
pip install "rembg[cpu,heif]" # for library
pip install "rembg[cpu,cli,heif]" # for library + cli
```

## Usage as a CLI

After installation, you can use rembg by typing `rembg` in your terminal.

The `rembg` command has these subcommands:

- `i` - single files
- `p` - folders (batch processing)
- `s` - HTTP server
- `b` - RGB24 pixel binary stream
- `d` - download models ahead of time
- `m` - migrate models from the legacy `~/.u2net` directory

You can get help about the main command using:

```shell
rembg --help
```

You can also get help for any subcommand:

```shell
rembg <COMMAND> --help
```

### rembg `i`

Used for processing single files.

**Remove background from a remote image:**

```shell
curl -s http://input.png | rembg i > output.png
```

**Remove background from a local file:**

```shell
rembg i path/to/input.png path/to/output.png
```

**Omit the output path** (writes `<input_stem>.out.png` next to the input):

```shell
rembg i path/to/input.png
# → path/to/input.out.png
```

If `stdout` is redirected (e.g. `rembg i input.png > out.png`), the output is written to `stdout` instead.

**Specify a model:**

```shell
rembg i -m u2netp path/to/input.png path/to/output.png
```

**Return only the mask:**

```shell
rembg i -om path/to/input.png path/to/output.png
```

**Apply alpha matting:**

```shell
rembg i -a path/to/input.png path/to/output.png
```

**Remove color fringing from soft edges:**

```shell
rembg i -dc path/to/input.png path/to/output.png
```

See [Color decontamination](#color-decontamination) for what this does.

**Pass extra parameters (SAM example):**

```shell
rembg i -m sam -x '{ "sam_prompt": [{"type": "point", "data": [724, 740], "label": 1}] }' examples/plants-1.jpg examples/plants-1.out.png
```

**Pass extra parameters (custom model):**

```shell
rembg i -m u2net_custom -x '{"model_path": "~/.u2net/u2net.onnx"}' path/to/input.png path/to/output.png
```

**Use the withoutBG cloud API:**

[Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=cli). [Sample results](https://withoutbg.com/pro-model-api/results?ref=rembg&utm_medium=readme&utm_content=cli).

```shell
export WITHOUTBG_API_KEY=sk_...
rembg i -m withoutbg path/to/input.png path/to/output.png
```

**Use the Atlas Cloud API (hosted Midjourney background removal):**

```shell
export ATLASCLOUD_API_KEY=apikey-...
rembg i -m atlascloud path/to/input.png path/to/output.png
```

The job is asynchronous and can take over a minute per image. Pick another [Atlas Cloud](https://www.atlascloud.ai?utm_source=github&utm_medium=link&utm_campaign=rembg) model with `ATLASCLOUD_MODEL` or `-x '{"model": "midjourney/v8.1/remove-background"}'`.

Or pass the key via extras:

```shell
rembg i -m withoutbg -x '{"api_key":"sk_..."}' path/to/input.png path/to/output.png
```

### rembg `p`

Used for batch processing entire folders.

**Process all images in a folder:**

```shell
rembg p path/to/input path/to/output
```

**Watch mode (process new/changed files automatically):**

```shell
rembg p -w path/to/input path/to/output
```

### rembg `s`

Used to start an HTTP server.

```shell
rembg s --host 0.0.0.0 --port 7000 --log_level info
```

For complete API documentation, visit: `http://localhost:7000/api`

**Disable the Gradio UI (reduces idle CPU usage):**

```shell
rembg s --no-ui
```

**Serve cloud models (atlascloud, withoutbg):**

They are off by default, because a request without its own `api_key` is billed to the API key set in the server's environment.

```shell
rembg s --allow-remote-models
```

**Limit how many models stay loaded in memory (default 8):**

```shell
rembg s --max-sessions 4
```

The `extras` parameter only accepts `model_path`, `sam_model`, `sam_quant`, `sam_prompt`, `cc`, `cloth_category`, `vitmatte_model`, `putalpha`, `api_key`, `model`, `timeout` and `poll_timeout`.

**Remove background from an image URL:**

```shell
curl -s "http://localhost:7000/api/remove?url=http://input.png" -o output.png
```

**Remove background from an uploaded image:**

```shell
curl -s -F file=@/path/to/input.jpg "http://localhost:7000/api/remove" -o output.png
```

### rembg `b`

Process a sequence of RGB24 images from stdin. This is intended to be used with programs like FFmpeg that output RGB24 pixel data to stdout.

```shell
rembg b <width> <height> -o <output_specifier>
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `width` | Width of input image(s) |
| `height` | Height of input image(s) |
| `output_specifier` | Printf-style specifier for output filenames (e.g., `output-%03u.png` produces `output-000.png`, `output-001.png`, etc.). Omit to write to stdout. |

**Example with FFmpeg:**

```shell
ffmpeg -i input.mp4 -ss 10 -an -f rawvideo -pix_fmt rgb24 pipe:1 | rembg b 1280 720 -o folder/output-%03u.png
```

> **Note:** The width and height must match FFmpeg's output dimensions. The flags `-an -f rawvideo -pix_fmt rgb24 pipe:1` are required for FFmpeg compatibility.

## Usage as a Library

**Input and output as bytes:**

```python
from rembg import remove

with open('input.png', 'rb') as i:
    with open('output.png', 'wb') as o:
        input = i.read()
        output = remove(input)
        o.write(output)
```

**Input and output as a PIL image:**

```python
from rembg import remove
from PIL import Image

input = Image.open('input.png')
output = remove(input)
output.save('output.png')
```

**Input and output as a NumPy array:**

```python
from rembg import remove
import cv2

input = cv2.imread('input.png')
output = remove(input)
cv2.imwrite('output.png', output)
```

**Force output as bytes:**

```python
from rembg import remove

with open('input.png', 'rb') as i:
    with open('output.png', 'wb') as o:
        input = i.read()
        output = remove(input, force_return_bytes=True)
        o.write(output)
```

**Batch processing with session reuse (recommended for performance):**

```python
from pathlib import Path
from rembg import remove, new_session

session = new_session()

for file in Path('path/to/folder').glob('*.png'):
    input_path = str(file)
    output_path = str(file.parent / (file.stem + ".out.png"))

    with open(input_path, 'rb') as i:
        with open(output_path, 'wb') as o:
            input = i.read()
            output = remove(input, session=session)
            o.write(output)
```

**withoutBG cloud API:**

[Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=python). [Sample results](https://withoutbg.com/pro-model-api/results?ref=rembg&utm_medium=readme&utm_content=python).

```python
from rembg import remove, new_session

session = new_session("withoutbg", api_key="sk_...")
# or set WITHOUTBG_API_KEY and omit api_key=

with open('input.png', 'rb') as i:
    with open('output.png', 'wb') as o:
        output = remove(i.read(), session=session)
        o.write(output)
```

**Atlas Cloud API:**

```python
from rembg import remove, new_session

session = new_session("atlascloud", api_key="apikey-...")
# or set ATLASCLOUD_API_KEY and omit api_key=

with open('input.png', 'rb') as i:
    with open('output.png', 'wb') as o:
        output = remove(i.read(), session=session)
        o.write(output)
```

For more examples, see the [examples](docs/USAGE.md) page.

## Choosing an edge mode

Rembg has three ways to turn a mask into a cutout. They differ only in how they
treat the *soft* pixels along an edge — hair, fur, fabric, motion blur.

| Mode | Flag | Fixes edge color | Refines the mask | Cost |
| --- | --- | --- | --- | --- |
| Naive | *(default)* | No | No | Free |
| Decontaminate | `-dc` | Yes | No | Negligible |
| Alpha matting | `-a` | Yes | Yes | Slow |
| ViTMatte | `-vm` | Yes | Yes | Slow, extra download |

They are alternatives, not layers — `-a` already decontaminates internally, so
passing both changes nothing. Pick one:

**Use the default (naive)** when the subject has hard edges — products, cars,
logos, screenshots — or when the background was already close in color to the
subject. There is nothing to correct, so the extra work buys nothing.

**Use `-dc`** when the cutout has a colored halo: the subject was shot against
a strongly colored background (green grass, blue sky, a painted wall) and that
color survives as a rim around hair or fine detail. This is the common case,
and it is cheap enough to leave on for a whole batch.

**Use `-a`** when the *shape* of the mask is wrong, not just its color — the
model cut through strands of hair, or left a hard stair-stepped edge where the
subject is genuinely soft. It re-estimates coverage with a closed-form solver,
and it is much slower than `-dc`. That solver can fail to converge on some
images; rembg falls back to a decontaminated cutout when that happens.

**Use `-vm`** for the same problem as `-a`, when you want the fine detail back.
ViTMatte predicts the alpha with a network instead of solving for it, so it
recovers more of the wispy strands `-a` tends to clip, and it cannot fail to
converge. It costs an extra ~110 MB download on first use and runs slower than
`-a`. Pick a different checkpoint with
`-x '{"vitmatte_model": "base-distinctions-646"}'`:

| Checkpoint | Download | Notes |
| --- | --- | --- |
| `small-distinctions-646` | ~110 MB | The default. Best quality per byte. |
| `small-composition-1k` | ~110 MB | Trained on synthetic composites. |
| `base-distinctions-646` | ~380 MB | Slightly more detail, ~2.5x the runtime. |
| `base-composition-1k` | ~380 MB | Larger, synthetic training set. |

### Which model to pair it with

The newer models (`bria-rmbg`, `birefnet-*`, `isnet-general-use`) already
produce a soft, well-shaped alpha, so their masks rarely need `-a` — reach for
`-dc` first and only try `-a` if the edge shape itself is wrong. `bria-rmbg` is
the default, so this is the advice that applies unless you pass `-m`.

The older models (`u2net`, `u2netp`, `silueta`) tend to produce firmer, blockier
edges. They benefit most from `-a` on hair-heavy portraits, and are also where
its solver is most likely to struggle.

For portraits specifically, `birefnet-portrait` with `-dc` is a good starting
point, and `-vm` when the hair detail matters more than the runtime. If you are
batch-processing and cannot inspect each result, prefer `-dc` over `-a`: it is
faster and cannot fail.

> Note: `-ppm` (post-process mask) thresholds the mask into a fully binary one,
> which leaves no partially transparent pixels at all. Combining it with `-dc`
> is pointless — there is nothing left to correct. Use one or the other.

## Color decontamination

On a soft edge — hair, fur, motion blur — a pixel is not purely foreground or
purely background. The camera captured a blend of the two:

```
captured = alpha * foreground + (1 - alpha) * background
```

Making that pixel semi-transparent does not undo the blend, so the background
color stays mixed into it and shows up as a colored halo around fine detail.
A subject shot against green grass keeps a green rim; against a blue wall, a
blue one. This is the same operation Photoshop calls *Decontaminate Colors*
and Nuke calls *decontamination*.

Rembg can estimate the true foreground color and write that instead. This is
opt-in:

```python
from rembg import remove

output = remove(input, decontaminate=True)
```

```shell
rembg i -dc path/to/input.png path/to/output.png   # single file
rembg p -dc path/to/input path/to/output           # folder
```

```shell
curl -s "http://localhost:7000/api/remove?url=...&dc=true" > output.png
```

Notes:

- It only changes color, never coverage — the alpha channel is untouched.
- The cost is negligible next to model inference, which dominates runtime.
- `--alpha-matting` already does this internally, so the flag is ignored there.

## Usage with Docker

### CPU Only

Replace the `rembg` command with `docker run danielgatis/rembg`:

```shell
docker run -v .:/data danielgatis/rembg i /data/input.png /data/output.png
```

To build the image yourself, run this from the root of the repository:

```shell
docker build -t rembg -f docker/Dockerfile.cpu .
```

To start the HTTP server on port 7000 with Docker Compose:

```shell
docker compose --project-directory . -f docker/docker-compose.yml up
```

Set `PUBLIC_PORT` and `REPLICAS_COUNT` in a `.env` file in the root to change the port mapping and the number of replicas.

### NVIDIA CUDA GPU Acceleration

**Requirements:** Your host must have the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed.

CUDA acceleration requires `cudnn-devel`, so you need to build the Docker image yourself. See [#668](https://github.com/danielgatis/rembg/issues/668#issuecomment-2689914205) for details.

**Build the image** from the root of the repository:

```shell
docker build -t rembg-nvidia-cuda-cudnn-gpu -f docker/Dockerfile.gpu .
```

> **Note:** This image requires ~11GB of disk space (CPU version is ~1.6GB). Only the default model, `bria-rmbg`, is included.

**Run the container:**

```shell
sudo docker run --rm -it --gpus all -v /dev/dri:/dev/dri -v $PWD:/data rembg-nvidia-cuda-cudnn-gpu i -m birefnet-general /data/input.png /data/output.png
```

**Tips:**

- You can create your own NVIDIA CUDA image and install `rembg[gpu,cli]` in it.
- Use `-v /path/to/models/:/root/.rembg` to store model files outside the container, avoiding re-downloads.

## Models

Local ONNX models are automatically downloaded on first use and saved under `~/.rembg/models/` (see [Where models are stored](#where-models-are-stored)). The `withoutbg` model is a cloud API backend and does not download a local model.

### Available Models

Sample results and benchmark scores for each model are hosted by [withoutBG](https://withoutbg.com/?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=disclosure), which supports rembg: signups through these links help fund the project.

- u2net ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx), [source](https://github.com/xuebinqin/U-2-Net), [sample results](https://withoutbg.com/models/u2net?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=u2net)): A pre-trained model for general use cases.
- u2netp ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx), [source](https://github.com/xuebinqin/U-2-Net), [sample results](https://withoutbg.com/models/u2netp?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=u2netp)): A lightweight version of u2net model.
- u2net_human_seg ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx), [source](https://github.com/xuebinqin/U-2-Net)): A pre-trained model for human segmentation.
- u2net_cloth_seg ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx), [source](https://github.com/levindabhi/cloth-segmentation), [details](https://withoutbg.com/models/u2net_cloth_seg?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=u2net_cloth_seg)): A pre-trained model for Cloths Parsing from human portrait. Here clothes are parsed into 3 category: Upper body, Lower body and Full body.
- silueta ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx), [source](https://github.com/xuebinqin/U-2-Net/issues/295), [sample results](https://withoutbg.com/models/silueta?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=silueta)): Same as u2net but the size is reduced to 43Mb.
- isnet-general-use ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx), [source](https://github.com/xuebinqin/DIS), [sample results](https://withoutbg.com/models/isnet-general-use?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=isnet-general-use)): A new pre-trained model for general use cases.
- isnet-anime ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx), [source](https://github.com/SkyTNT/anime-segmentation)): A high-accuracy segmentation for anime character.
- sam ([download encoder](https://github.com/danielgatis/rembg/releases/download/v0.0.0/vit_b-encoder-quant.onnx), [download decoder](https://github.com/danielgatis/rembg/releases/download/v0.0.0/vit_b-decoder-quant.onnx), [source](https://github.com/facebookresearch/segment-anything), [details](https://withoutbg.com/models/sam?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=sam)): A pre-trained model for any use cases.
- birefnet-general ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx), [source](https://github.com/ZhengPeng7/BiRefNet), [sample results](https://withoutbg.com/models/birefnet-general?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=birefnet-general)): A pre-trained model for general use cases.
- birefnet-general-fp16 ([source](https://github.com/ZhengPeng7/BiRefNet)): birefnet-general converted to float16 on first use (`pip install "rembg[fp16]"`). Roughly 30% faster on CUDA with near-identical masks; it does not reduce VRAM, and on CPU it is usually slower than birefnet-general.
- birefnet-general-lite ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx), [source](https://github.com/ZhengPeng7/BiRefNet), [sample results](https://withoutbg.com/models/birefnet-general-lite?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=birefnet-general-lite)): A light pre-trained model for general use cases.
- birefnet-portrait ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx), [source](https://github.com/ZhengPeng7/BiRefNet), [sample results](https://withoutbg.com/models/birefnet-portrait?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=birefnet-portrait)): A pre-trained model for human portraits.
- birefnet-dis ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-DIS-epoch_590.onnx), [source](https://github.com/ZhengPeng7/BiRefNet), [sample results](https://withoutbg.com/models/birefnet-dis?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=birefnet-dis)): A pre-trained model for dichotomous image segmentation (DIS).
- birefnet-hrsod ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-HRSOD_DHU-epoch_115.onnx), [source](https://github.com/ZhengPeng7/BiRefNet), [sample results](https://withoutbg.com/models/birefnet-hrsod?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=birefnet-hrsod)): A pre-trained model for high-resolution salient object detection (HRSOD).
- birefnet-cod ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-COD-epoch_125.onnx), [source](https://github.com/ZhengPeng7/BiRefNet)): A pre-trained model for concealed object detection (COD).
- birefnet-massive ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-massive-TR_DIS5K_TR_TEs-epoch_420.onnx), [source](https://github.com/ZhengPeng7/BiRefNet), [sample results](https://withoutbg.com/models/birefnet-massive?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=birefnet-massive)): A pre-trained model with massive dataset.
- ben3 ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/ben3.onnx), [source](https://github.com/PramaLLC/BEN3)): Prama LLC's open BEN3 foreground mask generator (MIT), mirrored from the [FP32 ONNX export by Crealika](https://huggingface.co/Crealika/BEN3-ONNX/tree/39eec8b229faabf547c4952993288dcf81dc3309). Runs at 1024x1024 (~434 MB); faster and lighter than birefnet-general. Its weights include Meta's DINOv3 encoder, so they are also subject to the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md) (no military, nuclear, espionage or weapons use; redistribution must include that license).
- birefnet-dynamic ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet_dynamic-1024x1024.onnx), [source](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic)): A general-use model trained on arbitrary input shapes (256x256 to 2304x2304); this export runs at 1024x1024, like birefnet-general.
- bria-rmbg ([download](https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx), [source](https://huggingface.co/briaai/RMBG-2.0), [sample results](https://withoutbg.com/models/bria-rmbg?ref=rembg&utm_medium=readme&utm_campaign=models&utm_content=bria-rmbg)): **The default.** A state-of-the-art background removal model by BRIA AI. At ~1.02 GB it is the largest local model here and runs at 1024x1024, so it is slower than u2net; pass `-m u2net` for a smaller, faster model with blockier edges. Note that RMBG-2.0 is released under a [BRIA license](https://huggingface.co/briaai/RMBG-2.0) that requires a paid agreement for commercial use. Model weights carry their own licenses, independent of rembg's MIT license — check the linked source before using any model commercially.
- withoutbg ([API](https://withoutbg.com/?ref=rembg&utm_medium=readme&utm_content=models), [sample results](https://withoutbg.com/pro-model-api/results?ref=rembg&utm_medium=readme&utm_content=models)): Cloud API backend. [Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=models). Pass `api_key` via `-x` / `new_session(...)`, or set `WITHOUTBG_API_KEY`. Images are sent to withoutBG's servers; max upload size is 20 MB.
- atlascloud ([API](https://www.atlascloud.ai?utm_source=github&utm_medium=link&utm_campaign=rembg)): Cloud API backend running `midjourney/v8.2/remove-background` by default. Pass `api_key` via `-x` / `new_session(...)`, or set `ATLASCLOUD_API_KEY`; change the model with `model` or `ATLASCLOUD_MODEL`. Requests are asynchronous and can take over a minute. Images are sent to Atlas Cloud's servers; max upload size is 20 MB.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `REMBG_HOME` | Path to the directory where models are stored. Defaults to `$XDG_DATA_HOME/rembg` (or `~/.rembg` if `XDG_DATA_HOME` is not set). |
| `XDG_DATA_HOME` | Base data directory used when `REMBG_HOME` is not set. |
| `U2NET_HOME` | Deprecated. Still honored, and still takes precedence over `REMBG_HOME` when set, so existing setups keep working. Prefer `REMBG_HOME`. |
| `MODEL_CHECKSUM_DISABLED` | When set (e.g. `MODEL_CHECKSUM_DISABLED=1`), disables hash verification for downloaded models. This is useful if you want to use your own custom/converted model files without rembg re-downloading the originals. |
| `OMP_NUM_THREADS` | Sets the number of threads used by ONNX Runtime for inference. |
| `WITHOUTBG_API_KEY` | API key for the `withoutbg` cloud session. [Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=env). |
| `ATLASCLOUD_API_KEY` | API key for the `atlascloud` cloud session. |
| `ATLASCLOUD_MODEL` | Atlas Cloud model used by the `atlascloud` session. Defaults to `midjourney/v8.2/remove-background`. |

### Where models are stored

Each model gets its own directory under `~/.rembg/models/`:

```
~/.rembg/models/u2net/u2net.onnx
~/.rembg/models/birefnet-general/birefnet-general.onnx
~/.rembg/models/sam/sam_vit_b_01ec64.encoder.onnx
~/.rembg/models/sam/sam_vit_b_01ec64.decoder.onnx
```

Earlier versions put every model straight into `~/.u2net/`, regardless of its
architecture. That directory is still read, so upgrading never re-downloads a
model you already have. New downloads go to the layout above.

To move existing downloads across:

```shell
rembg m --dry-run     # show what would move
rembg m               # copy into the new layout, leaving the originals alone
```

The originals are kept unless you pass `--delete-source`, so a partial run can
never lose a multi-gigabyte download. Interrupted downloads leave `tmp*` files
behind; `--clean-orphans` removes those.

### Using custom model files

If you need to use a modified version of a model (e.g. converted to a different ONNX IR version for compatibility with an older CUDA toolkit), you can prevent rembg from overwriting it:

1. Set `MODEL_CHECKSUM_DISABLED=1`
2. Place your custom `.onnx` file in that model's directory (e.g. `~/.rembg/models/u2net/u2net.onnx`) with the expected filename
3. Rembg will detect the file exists and use it without re-downloading

Paths passed as `model_path` must sit inside `~/.rembg` or the legacy `~/.u2net`; anything else is rejected.

## FAQ

### When will this library support Python version 3.xx?

This library depends on [onnxruntime](https://pypi.org/project/onnxruntime). Python version support is determined by onnxruntime's compatibility.

## Development

The project uses [uv](https://docs.astral.sh/uv/). To set up an environment with the CPU backend, the CLI and the development tools:

```bash
uv sync --extra cpu --extra cli --extra fp16
```

Then prefix commands with `uv run --no-sync`:

```bash
uv run --no-sync rembg --help
uv run --no-sync pytest tests/unit
```

`--no-sync` keeps the extras installed. The tests in `tests/unit` use no models. Those in `tests/integration` run every model and download several GB; add `--update-results` to overwrite their expected images.

Check the code before opening a pull request:

```bash
uv run --no-sync ruff check --fix
uv run --no-sync ruff format
uv run --no-sync mypy
```

To run ruff on every commit, install [pre-commit](https://pre-commit.com) and run `pre-commit install`.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.

### Repository layout

| Path | Contents |
| --- | --- |
| `rembg/` | The Python package |
| `tests/` | Unit and integration tests |
| `docs/` | Usage guide, Colab notebook and images |
| `examples/` | Sample inputs and their cutouts |
| `docker/` | CPU and GPU Dockerfiles and the Compose file |
| `packaging/windows/` | PyInstaller spec and Inno Setup scripts of the Windows installers |
| `man/` | Manual page of the CLI |

To build the Windows executables, run `./packaging/windows/build-exe.ps1` from the root of the repository in PowerShell. Add `-CpuOnly` to skip the GPU build.

## Support

If you find this project useful, consider buying me a coffee (or a beer):

<a href="https://www.buymeacoffee.com/danielgatis" target="_blank"><img src="https://bmc-cdn.nyc3.digitaloceanspaces.com/BMC-button-images/custom_images/orange_img.png" alt="Buy Me A Coffee" style="height: auto !important;width: auto !important;"></a>

## License

Copyright (c) 2020-present [Daniel Gatis](https://github.com/danielgatis)

Licensed under the [MIT License](./LICENSE.txt).
