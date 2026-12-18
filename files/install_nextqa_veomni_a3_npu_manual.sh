#!/usr/bin/env bash
# Qwen3-Omni / Ascend A3（VeOmni 后端）：Conda 环境手动安装与验证清单。
# 配套 verl-omni feat/qwen3-omni-npu-veomni（基于 main 885c096 / vLLM 0.33.0 / VeOmni 0.1.14）。
# 在 Linux Bash 中逐节复制执行；任一步失败时先解决问题，再继续下一节。
# 适用：Linux / Ascend A3（ascend910_9391），已安装 CANN 9.1.0、ATB 和 Conda。
# 工具、编译器和用户态库优先安装到 Conda；驱动、固件、CANN/ATB 使用主机安装。
# 驱动、NPU 设备、CANN 和 ATB 必须已就绪；本文件不安装驱动、CANN 或 Conda。
# 使用全新的独立环境执行安装。

# ===== 1. 集中配置（换机器、目录或环境时先修改本节） =====
set -o pipefail

# 常用本地目录调整（ENV_ROOT 不要包含空格或隐藏路径）
export ENV_ROOT=/path/to/your/env-root-veomni
export VERL_OMNI_DIR=/path/to/your/verl-omni
export ASCEND_ROOT=/usr/local/Ascend/ascend-toolkit
export ATB_ROOT="${ATB_ROOT:-$ASCEND_ROOT/../nnal/atb}"

# 基础目录
export SRC_DIR="$ENV_ROOT/src"
export ENV_PREFIX="$ENV_ROOT/conda"
export LOG_DIR="$ENV_ROOT/logs"
export PYTHON_VERSION=3.12
export CONSTRAINTS_FILE="$ENV_ROOT/npu-constraints.txt"
export REQUIREMENTS_FILE="$ENV_ROOT/environment-requirements.txt"

# 网络配置
export CONDA_CHANNEL=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
export PIP_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
export ASCEND_PIP_INDEX_URL=https://mirrors.huaweicloud.com/ascend/repos/pypi
export HUAWEI_PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export PYTORCH_CPU_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/
export MOONCAKE_INDEX_URL=https://mirrors.aliyun.com/pypi/web/simple
export PIP_TRUSTED_HOST="mirror.sjtu.edu.cn s3.jcloud.sjtu.edu.cn download.pytorch.org download-r2.pytorch.org mirrors.huaweicloud.com mirrors.tuna.tsinghua.edu.cn mirrors.aliyun.com ascend.devcloud.huaweicloud.com"

# 基础组件
export GCC_VERSION=12
export CLANG_VERSION=15
CONDA_PACKAGES=(
  pip setuptools wheel packaging
  git wget curl ca-certificates cmake make ninja pkg-config unzip
  "gcc=$GCC_VERSION" "gxx=$GCC_VERSION" "clang=$CLANG_VERSION" "clangxx=$CLANG_VERSION"
  "libgcc-ng>=12" "libstdcxx-ng>=12"
  numactl libnuma rdma-core jemalloc libhiredis
  libxcb libgl libglib xorg-libsm xorg-libxext xorg-libxrender
  ffmpeg libsndfile
)
export PRELOAD_CONDA_LIBSTDCXX=0
# 留空时由 vLLM-Ascend 构建通过 npu-smi 自动识别；无卡构建机上设为 ascend910_9391。
export SOC_VERSION=""
export COMPILE_CUSTOM_KERNELS=1

# 固定上游源码版本（对齐 verl-omni main@885c096 的 .github/*_pin.txt 与 pyproject.toml）。
export VLLM_REF=v0.33.0
export VLLM_ASCEND_REF=760d7ecbb962135fff738726825cffacc74f5d2f
export VLLM_OMNI_REF=6039984e397d3b4b28afd4538fa0207594e3ecba
export VERL_REF=f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c

# Python 包版本；约束文件和安装命令统一引用这里的配置。
export TORCH_VERSION=2.10.0+cpu
export TORCHVISION_VERSION=0.25.0+cpu
export TORCHAUDIO_VERSION=2.10.0+cpu
export TORCH_NPU_VERSION=2.10.0.post7
export TRITON_ASCEND_VERSION=3.6.0.post2
# vLLM-Ascend 760d7ecb 在 A3 worker 初始化时必需；A2/A5 需换对应后缀。
export FLA_NPU_PACKAGE="flash-linear-attention-npu-a3==26.9.1"
export MOONCAKE_VERSION=0.3.11.post1
# 须满足 verl-omni pyproject.toml 的 transformers>=5.16.1,<5.19.0（5.18.0 对齐 verl pin，也可改用 5.16.1）。
export TRANSFORMERS_VERSION=5.18.0
export ACCELERATE_VERSION=1.14.0
export PEFT_VERSION=0.22.0
export DIFFUSERS_VERSION=0.43.0
export TRANSFER_QUEUE_VERSION=0.1.12
export RAY_VERSION=2.56.1
export VEOMNI_VERSION=0.1.14
export TORCHCODEC_REF=v0.10.0

# 安装与构建设置。
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1


# ===== 2. 用 Conda 按绝对路径创建独立环境 =====
conda_with_shell_proxy() {
  "$active_conda_base/bin/python" -c '
import os
import sys

if __name__ == "__main__":
    proxy_names = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
    # 小写优先；显式空值也代表 shell 的选择。统一大小写以兼容不同下载后端。
    use_shell_proxy = any(name in os.environ or name.upper() in os.environ for name in proxy_names)
    if use_shell_proxy:
        for name in proxy_names:
            value = os.environ.get(name, os.environ.get(name.upper()))
            if value is not None:
                os.environ[name] = os.environ[name.upper()] = value
        from conda.base.context import context
        # 仅在这个独立进程内覆盖配置，让下载后端读取 shell 的代理及 NO_PROXY。
        context.proxy_servers = {}

    from conda.cli.main import main
    sys.exit(main(*sys.argv[1:]))
' "$@"
}
if ! command -v conda >/dev/null 2>&1; then
  printf '当前 shell 找不到 conda，请先加载你要使用的 Conda，再执行本节。\n' >&2
elif ! active_conda_base="$(conda info --base)"; then
  printf '无法查询当前 Conda 的安装根目录，请检查 conda info --base。\n' >&2
elif [[ -z "$active_conda_base" || ! -r "$active_conda_base/etc/profile.d/conda.sh" ]]; then
  printf '当前 Conda 初始化脚本不可读取：%s/etc/profile.d/conda.sh\n' "$active_conda_base" >&2
elif [[ "$ENV_PREFIX" != /* ]]; then
  printf 'ENV_PREFIX 必须是绝对路径：%s\n' "$ENV_PREFIX" >&2
elif [[ -e "$ENV_PREFIX" ]]; then
  printf '目标环境已存在，请改用新目录：%s\n' "$ENV_PREFIX" >&2
else
  printf '使用当前 Conda：%s\n' "$active_conda_base"
  source "$active_conda_base/etc/profile.d/conda.sh" &&
  conda --version &&
  mkdir -p "$SRC_DIR" "$LOG_DIR" &&
  conda_with_shell_proxy create -y --insecure -p "$ENV_PREFIX" --override-channels -c "$CONDA_CHANNEL" \
    --strict-channel-priority "python=$PYTHON_VERSION" "${CONDA_PACKAGES[@]}" &&
  conda activate "$ENV_PREFIX" &&
  python - <<'PY'
import os
import pathlib
import sys
assert pathlib.Path(sys.prefix).resolve() == pathlib.Path(os.environ['ENV_PREFIX']).resolve()
expected = tuple(map(int, os.environ['PYTHON_VERSION'].split('.')))
assert sys.version_info[:len(expected)] == expected, sys.version
print(sys.executable)
PY
fi
# 任一步失败或路径检查未通过时停止本节，不要执行后续安装章节。

# ===== 3. 将 Ascend 和动态库路径保存到 Conda 环境 =====
configure_conda_environment() (
  set -e
  if [[ "${CONDA_PREFIX:-}" != "$ENV_PREFIX" ]]; then
    printf '请先 conda activate "%s"，当前环境不匹配。\n' "$ENV_PREFIX" >&2
    return 1
  fi
  unset PYTHONPATH
  source "$ASCEND_ROOT/set_env.sh" || return 1
  source "$ATB_ROOT/set_env.sh" || return 1
  python - <<'PY'
import json
import os
import pathlib
import subprocess

prefix = pathlib.Path(os.environ['ENV_PREFIX']).resolve()
cxx_library = prefix / 'lib/libstdc++.so.6'
if not cxx_library.is_file():
    raise SystemExit(f'缺少 {cxx_library}，先安装 Conda 的 libstdcxx-ng。')

def prepend_path(first, previous):
    # 去重并去掉空项，避免空路径项意外指向当前工作目录。
    return ':'.join(dict.fromkeys([str(p) for p in first] + [p for p in previous.split(':') if p]))

# 保存官方 setup 导出的 Ascend 变量，不保存 pip 镜像等安装专用配置。
settings = {
    key: value for key, value in os.environ.items()
    if key.startswith(('ASCEND_', 'ATB_', 'CANN_', 'TBE_', 'TOOLCHAIN_'))
    and key != 'ASCEND_PIP_INDEX_URL'
}
settings.update({
    'LD_LIBRARY_PATH': prepend_path([prefix / 'lib'], os.environ.get('LD_LIBRARY_PATH', '')),
    'LIBRARY_PATH': prepend_path([prefix / 'lib'], os.environ.get('LIBRARY_PATH', '')),
    'PKG_CONFIG_PATH': prepend_path([prefix / 'lib/pkgconfig', prefix / 'share/pkgconfig'],
                                    os.environ.get('PKG_CONFIG_PATH', '')),
    'PYTHONPATH': os.environ.get('PYTHONPATH', ''),
    'PYTHONNOUSERSITE': '1',
    'PIP_TRUSTED_HOST': os.environ['PIP_TRUSTED_HOST'],
    'ENV_ROOT': os.environ['ENV_ROOT'],
    'SRC_DIR': os.environ['SRC_DIR'],
    'VERL_OMNI_DIR': os.environ['VERL_OMNI_DIR'],
    'LOG_DIR': os.environ['LOG_DIR'],
})
preload = os.environ.get('PRELOAD_CONDA_LIBSTDCXX', '0')
if preload not in ('0', '1'):
    raise SystemExit('PRELOAD_CONDA_LIBSTDCXX 必须为 0 或 1。')
if preload == '1':
    other_preloads = [p for p in os.environ.get('LD_PRELOAD', '').replace(':', ' ').split()
                     if 'libstdc++' not in p]
    settings['LD_PRELOAD'] = ':'.join([str(cxx_library), *other_preloads])

conda = os.environ['CONDA_EXE']
record = pathlib.Path(os.environ['ENV_ROOT']) / 'conda-env-vars.json'
# 关闭本脚本以前开启的预加载时，清除本脚本管理的旧设置。
previous = json.loads(record.read_text()) if record.exists() else {}
if preload == '0' and 'LD_PRELOAD' in previous:
    subprocess.run([conda, 'env', 'config', 'vars', 'unset', '-p', str(prefix), 'LD_PRELOAD'], check=True)
subprocess.run([conda, 'env', 'config', 'vars', 'set', '-p', str(prefix),
                *[f'{key}={value}' for key, value in sorted(settings.items())]], check=True)
record.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + '\n')
print('Conda 环境变量已保存：', record)
print('LD_LIBRARY_PATH:', settings['LD_LIBRARY_PATH'])
PY
)
configure_conda_environment && conda deactivate && conda activate "$ENV_PREFIX"
# 上一步失败时先处理，不要继续。重新激活后才会应用持久变量。
conda env config vars list -p "$ENV_PREFIX"

source "$ASCEND_ROOT/set_env.sh"
source "$ATB_ROOT/set_env.sh"
conda deactivate && conda activate "$ENV_PREFIX"

check_environment_tools() {
  local tool missing=0
  for tool in git gcc g++ clang cmake make ninja pkg-config ffmpeg ffprobe; do
    if ! command -v "$tool"; then missing=1; fi
  done
  return "$missing"
}
check_environment_tools
npu-smi info
ffmpeg -version
ffprobe -version
# CANN、ATB、NPU 驱动和内核 RDMA 驱动必须已在主机上可用。

# 在独立 Python 进程中检查动态链接器实际选择的 C++ 库。
python - <<'PY'
import ctypes
import os
import pathlib
ctypes.CDLL('libstdc++.so.6')
expected = (pathlib.Path(os.environ['CONDA_PREFIX']) / 'lib/libstdc++.so.6').resolve()
loaded = {pathlib.Path(line.split(maxsplit=5)[-1].removesuffix(' (deleted)')).resolve()
          for line in pathlib.Path('/proc/self/maps').read_text().splitlines()
          if '/libstdc++.so.6' in line}
print('Loaded libstdc++:', *sorted(map(str, loaded)), sep='\n')
assert loaded == {expected}, (
    '未使用 Conda C++ 库；检查 LD_PRELOAD/RPATH，必要时设置 PRELOAD_CONDA_LIBSTDCXX=1 后重做第 3 节',
    loaded, expected)
PY

# ===== 4. 检查自有 verl-omni 源码与各仓版本 pin =====
check_verl_omni_source() (
  printf '检查 VERL_OMNI_DIR=%q\n' "${VERL_OMNI_DIR:-}"
  if [[ -z "${VERL_OMNI_DIR:-}" ]]; then
    printf 'VERL_OMNI_DIR 未设置，请先执行第 1 节。\n' >&2
    return 1
  fi
  if [[ "$VERL_OMNI_DIR" != /* ]]; then
    printf 'VERL_OMNI_DIR 不是绝对路径：%q\n' "$VERL_OMNI_DIR" >&2
    return 1
  fi
  if [[ "$VERL_OMNI_DIR" == *$'\r'* || "$VERL_OMNI_DIR" == *$'\n'* ]]; then
    printf 'VERL_OMNI_DIR 含回车或换行，请重新输入路径：%q\n' "$VERL_OMNI_DIR" >&2
    return 1
  fi
  if [[ ! -d "$VERL_OMNI_DIR" ]]; then
    printf '目录不存在、符号链接失效，或当前用户无法访问：%q\n' "$VERL_OMNI_DIR" >&2
    return 1
  fi
  if [[ ! -f "$VERL_OMNI_DIR/pyproject.toml" ]]; then
    printf '目录可见，但缺少 pyproject.toml；请指定项目根目录：%q\n' "$VERL_OMNI_DIR" >&2
    return 1
  fi
  if [[ ! -r "$VERL_OMNI_DIR/pyproject.toml" ]]; then
    printf 'pyproject.toml 不可读取，请检查权限：%q\n' "$VERL_OMNI_DIR" >&2
    return 1
  fi
  if [[ ! -d "$VERL_OMNI_DIR/verl_omni" && ! -d "$VERL_OMNI_DIR/src/verl_omni" ]]; then
    printf '缺少 Python 包目录 verl_omni/ 或 src/verl_omni/，请核对源码内容：%q\n' "$VERL_OMNI_DIR" >&2
    return 1
  fi
  cd "$VERL_OMNI_DIR" || return 1
  # 有 pin 文件时核对配套版本；不对自有源码执行 clone/checkout/reset。
  for entry in "vllm_ascend:$VLLM_ASCEND_REF" "vllm_omni:$VLLM_OMNI_REF" "verl:$VERL_REF"; do
    pin_file=".github/${entry%%:*}_pin.txt"
    if [[ -f "$pin_file" ]]; then
      actual="$(tr -d '[:space:]' < "$pin_file")"
      if [[ "$actual" != "${entry#*:}" ]]; then
        printf '版本配置与 %s 不一致（期望 %s，实际 %s），请核对第 1 节或先更新 verl-omni 分支。\n' \
          "$pin_file" "${entry#*:}" "$actual" >&2
        return 1
      fi
    else
      printf '未找到 %s，请手动核对该引擎的配套版本。\n' "$pin_file"
    fi
  done
  # 同步核对 pyproject.toml 中的 vllm、TransferQueue 与 veomni pin。
  python - <<'PY'
import os
import pathlib
import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

project = tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']
reqs = {canonicalize_name(Requirement(r).name): Requirement(r) for r in project['dependencies']}

expected_vllm = Version(os.environ['VLLM_REF'].lstrip('v'))
assert expected_vllm in reqs['vllm'].specifier, (expected_vllm, str(reqs['vllm']))

expected_tq = Version(os.environ['TRANSFER_QUEUE_VERSION'])
assert expected_tq in reqs['transferqueue'].specifier, (expected_tq, str(reqs['transferqueue']))

expected_tf = Version(os.environ['TRANSFORMERS_VERSION'])
assert expected_tf in reqs['transformers'].specifier, (expected_tf, str(reqs['transformers']))

expected_peft = Version(os.environ['PEFT_VERSION'])
assert expected_peft in reqs['peft'].specifier, (expected_peft, str(reqs['peft']))

expected_diffusers = Version(os.environ['DIFFUSERS_VERSION'])
assert expected_diffusers in reqs['diffusers'].specifier, (expected_diffusers, str(reqs['diffusers']))

veomni_extra = project.get('optional-dependencies', {}).get('veomni', [])
if veomni_extra:
    veomni_req = Requirement(veomni_extra[0])
    expected_veomni = Version(os.environ['VEOMNI_VERSION'])
    assert expected_veomni in veomni_req.specifier, (expected_veomni, str(veomni_req))

print('verl-omni pyproject.toml 版本核对通过')
PY
)
check_verl_omni_source
# 检查失败时停止，修正路径或版本后再继续。

# ===== 5. 基础 Python / PyTorch 2.10 / torch-npu 2.10.0.post7 =====
python -m pip install modelscope "ray[default]==$RAY_VERSION" 'protobuf>3.20.0'
python -m pip install --force-reinstall \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" "torchaudio==$TORCHAUDIO_VERSION" \
  --index-url "$PYTORCH_CPU_INDEX_URL"
python -m pip install --force-reinstall "torch-npu==$TORCH_NPU_VERSION" \
  --index-url "$HUAWEI_PIP_INDEX_URL" --extra-index-url "$ASCEND_PIP_INDEX_URL" \
  --extra-index-url "$PYTORCH_CPU_INDEX_URL"

# ===== 6. vLLM 0.33.0：NPU 路径使用 empty target，不安装 CUDA vLLM wheel =====
git clone --depth 1 --branch "$VLLM_REF" https://github.com/vllm-project/vllm.git "$SRC_DIR/vllm"
cd "$SRC_DIR/vllm"
python -m pip install regex --index-url "$HUAWEI_PIP_INDEX_URL" &&
python -c 'import regex; print(regex.__version__, regex.__file__)' &&
VLLM_TARGET_DEVICE=empty python -m pip install -e '.[audio]' \
  --index-url "$HUAWEI_PIP_INDEX_URL" --extra-index-url "$PYTORCH_CPU_INDEX_URL" &&
python -m pip uninstall -y triton || true

# ===== 7. vLLM-Ascend（760d7ecb）+ triton-ascend 3.6.0.post2 + flash-linear-attention-npu-a3 =====
git clone https://github.com/vllm-project/vllm-ascend.git "$SRC_DIR/vllm-ascend"
cd "$SRC_DIR/vllm-ascend"
git checkout --detach "$VLLM_ASCEND_REF"
git submodule update --init --recursive
VLLM_BATCH_INVARIANT=1 PIP_EXTRA_INDEX_URL="$ASCEND_PIP_INDEX_URL" \
  python -m pip install -v -e . \
  --extra-index-url "$ASCEND_PIP_INDEX_URL" --extra-index-url "$PYTORCH_CPU_INDEX_URL"
python -m pip uninstall -y triton triton-ascend || true
python -m pip install --no-deps "triton-ascend==$TRITON_ASCEND_VERSION" \
  --extra-index-url "$ASCEND_PIP_INDEX_URL"
python -m pip install --no-deps "$FLA_NPU_PACKAGE" \
  --extra-index-url "$ASCEND_PIP_INDEX_URL"
python -m pip install concurrent-log-handler

# ===== 8. 按顺序安装 vLLM-Omni、verl、verl-omni =====
git clone https://github.com/vllm-project/vllm-omni.git "$SRC_DIR/vllm-omni"
cd "$SRC_DIR/vllm-omni"
git checkout --detach "$VLLM_OMNI_REF"
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . \
  --extra-index-url "$ASCEND_PIP_INDEX_URL" --extra-index-url "$PYTORCH_CPU_INDEX_URL"

git clone https://github.com/verl-project/verl.git "$SRC_DIR/verl"
cd "$SRC_DIR/verl"
git checkout --detach "$VERL_REF"
python -m pip install -e . \
  --extra-index-url "$ASCEND_PIP_INDEX_URL" --extra-index-url "$PYTORCH_CPU_INDEX_URL"

python -m pip install --no-deps -e "$VERL_OMNI_DIR"
python -m pip install Levenshtein pytest

# ===== 9. 补全 Python 与音视频依赖，最终对齐版本 =====
# 前面安装 verl-omni 使用 --no-deps；从其元数据补齐普通依赖，但不重新解析/替换
# 已安装的三个源码引擎包。不安装 .[gpu]/.[fa2]/.[omni]（后者要求 torchaudio>=2.11）。
cat > "$CONSTRAINTS_FILE" <<EOF
torch==$TORCH_VERSION
torchvision==$TORCHVISION_VERSION
torchaudio==$TORCHAUDIO_VERSION
torch-npu==$TORCH_NPU_VERSION
transformers==$TRANSFORMERS_VERSION
accelerate==$ACCELERATE_VERSION
peft==$PEFT_VERSION
diffusers==$DIFFUSERS_VERSION
TransferQueue==$TRANSFER_QUEUE_VERSION
ray==$RAY_VERSION
triton-ascend==$TRITON_ASCEND_VERSION
av<19
EOF
python - <<'PY'
import os
import pathlib
import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
source = pathlib.Path(os.environ['VERL_OMNI_DIR'])
project = tomllib.loads((source / 'pyproject.toml').read_text())['project']
engine_packages = {'vllm', 'vllm-omni', 'verl', 'veomni'}
deps = [r for r in project['dependencies']
        if canonicalize_name(Requirement(r).name) not in engine_packages]
deps += project['optional-dependencies']['audio']
deps += ['librosa>=0.10.2', 'soundfile>=0.13.1', 'av>=14',
         'qwen-vl-utils>=0.0.14', 'einops>=0.8.1']
pathlib.Path(os.environ['REQUIREMENTS_FILE']).write_text('\n'.join(deps) + '\n')
PY
python -m pip install -r "$REQUIREMENTS_FILE" \
  -c "$CONSTRAINTS_FILE" \
  --extra-index-url "$ASCEND_PIP_INDEX_URL" --extra-index-url "$PYTORCH_CPU_INDEX_URL"

# 最终 torch 与 torch-npu 对齐；--no-deps 保留前面已经安装的依赖。
python -m pip install --force-reinstall --no-deps \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" "torchaudio==$TORCHAUDIO_VERSION" \
  --index-url "$PYTORCH_CPU_INDEX_URL"
python -m pip install --force-reinstall --no-deps "torch-npu==$TORCH_NPU_VERSION" \
  --index-url "$HUAWEI_PIP_INDEX_URL" --extra-index-url "$ASCEND_PIP_INDEX_URL" \
  --extra-index-url "$PYTORCH_CPU_INDEX_URL"
python -m pip install --upgrade onnxruntime -c "$CONSTRAINTS_FILE"

# ===== 9.1 安装 TorchCodec：torch 2.10 对应 v0.10.0，CPU 源码构建 =====
python -m pip install pybind11 &&
(
  set -e

  if [[ ! -d "$SRC_DIR/torchcodec" ]]; then
    git clone --depth 1 --branch "$TORCHCODEC_REF" \
      https://github.com/pytorch/torchcodec.git \
      "$SRC_DIR/torchcodec"
  fi

  cd "$SRC_DIR/torchcodec"

  if [[ "$(git rev-parse HEAD)" != "$(git rev-parse "${TORCHCODEC_REF}^{commit}")" ]]; then
    echo "TorchCodec 源码不是 $TORCHCODEC_REF，请先核对版本。" >&2
    exit 1
  fi

  TORCHCODEC_PYBIND11_DIR="$(python -m pybind11 --cmakedir)"
  test -f "$TORCHCODEC_PYBIND11_DIR/pybind11Config.cmake"

  CMAKE_PREFIX_PATH="$TORCHCODEC_PYBIND11_DIR" \
  ENABLE_CUDA=0 \
  CMAKE_BUILD_PARALLEL_LEVEL=8 \
    python -m pip install -v -e . --no-build-isolation --no-deps

  python - <<'PY'
import torch
from importlib.metadata import version
from torchcodec.decoders import VideoDecoder

print("torch:", torch.__version__)
print("torchcodec:", version("torchcodec"))
print("TorchCodec decoder import OK")
PY
)

# ===== 9.2 安装 VeOmni 0.1.14（本清单必需） =====
# 参考：https://verl-omni.readthedocs.io/en/latest/start/engine_backends.html
# 使用 --no-deps 安装基础包，避免 VeOmni 元数据中的 datasets<=2.21.0 或 torch 依赖
# 覆盖已固定的 torch/torch-npu/transformers/datasets 版本。
python -m pip install --no-deps "veomni==$VEOMNI_VERSION"
python -m pip install audioread -c "$CONSTRAINTS_FILE"

# ===== 10. 安装与 VeOmni NPU 后端完整检查 =====
conda list -p "$ENV_PREFIX" --explicit > "$LOG_DIR/conda-explicit.txt"
python -m pip freeze > "$LOG_DIR/pip-freeze.txt"
python -m pip check > "$LOG_DIR/pip-check.txt" 2>&1 || true
cat "$LOG_DIR/pip-check.txt"
# 注意：veomni==0.1.14 声明 datasets<=2.21.0，若仅这一项在 pip check 中提示冲突属于预期（已用 --no-deps 安装）；
# 其他包缺失或冲突需先排查。

cat > "$ENV_ROOT/check_environment.py" <<'PY'
import importlib
import os
import pathlib
import sys
import traceback
from importlib.metadata import version

print('python:', sys.executable)
print('prefix:', sys.prefix)
print('LD_LIBRARY_PATH:', os.environ.get('LD_LIBRARY_PATH', ''))
print('LD_PRELOAD:', os.environ.get('LD_PRELOAD', ''))
print('PYTHONPATH:', os.environ.get('PYTHONPATH', ''))
print('ASCEND_HOME_PATH:', os.environ.get('ASCEND_HOME_PATH', ''))
print('ATB_HOME_PATH:', os.environ.get('ATB_HOME_PATH', ''))
prefix = pathlib.Path(sys.prefix).resolve()
expected_cxx = (prefix / 'lib/libstdc++.so.6').resolve()

def report_cxx_library():
    loaded = {pathlib.Path(line.split(maxsplit=5)[-1].removesuffix(' (deleted)')).resolve()
              for line in pathlib.Path('/proc/self/maps').read_text().splitlines()
              if '/libstdc++.so.6' in line}
    print('Loaded libstdc++:', *sorted(map(str, loaded)), sep='\n')
    return loaded

# 首先直接导入 verl_omni，避免提前导入 torch 或用 ctypes 预载正确库后掩盖问题。
try:
    import verl_omni
except Exception:
    traceback.print_exc()
    report_cxx_library()
    raise SystemExit(1)
assert report_cxx_library() == {expected_cxx}, '实际加载的 libstdc++ 不属于当前 Conda 环境'
assert os.environ.get('PYTHONNOUSERSITE') == '1', 'Conda 持久变量未生效'

import torch
import torch_npu
print('torch:', torch.__version__, torch.__file__, 'git:', torch.version.git_version)
print('NPU available:', torch.npu.is_available(), 'count:', torch.npu.device_count())
for package, key in (
    ('torch', 'TORCH_VERSION'),
    ('torch-npu', 'TORCH_NPU_VERSION'),
    ('triton-ascend', 'TRITON_ASCEND_VERSION'),
    ('transformers', 'TRANSFORMERS_VERSION'),
    ('peft', 'PEFT_VERSION'),
    ('TransferQueue', 'TRANSFER_QUEUE_VERSION'),
    ('veomni', 'VEOMNI_VERSION'),
):
    if os.environ.get(key):
        assert version(package) == os.environ[key], (package, version(package), os.environ[key])
assert torch.npu.is_available()

root = pathlib.Path(os.environ['SRC_DIR']).resolve()
for name in ('vllm', 'vllm_ascend', 'vllm_omni', 'verl', 'verl_omni'):
    module = importlib.import_module(name)
    path = pathlib.Path(module.__file__).resolve()
    print(name, version(name.replace('_', '-')), path)
    expected_source = (pathlib.Path(os.environ['VERL_OMNI_DIR']).resolve()
                       if name == 'verl_omni' else root / name.replace('_', '-'))
    assert path.is_relative_to(expected_source), (name, 'loaded outside configured checkout', path, expected_source)

# 核对 vLLM-Ascend 自定义算子、triton-ascend 与 flash-linear-attention-npu。
import triton
from triton.backends import backends
print('triton:', triton.__version__, sorted(backends))
import vllm_ascend
import vllm_ascend.vllm_ascend_C
aclnn_lib = (
    pathlib.Path(vllm_ascend.__file__).parent
    / '_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so'
)
assert aclnn_lib.is_file(), f'missing compiled aclnn custom op library: {aclnn_lib}'
print('vllm_ascend_C & aclnn custom ops OK')

fla_dist = os.environ['FLA_NPU_PACKAGE'].split('==', 1)[0]
print(f'{fla_dist}:', version(fla_dist))

# 核对 VeOmni NPU 后端、Qwen3-Omni 独立 modeling 与 verl-omni 引擎注册。
import veomni
from veomni.arguments import OpsImplementationConfig
from veomni.distributed.offloading import (
    load_model_to_gpu, load_optimizer, offload_model_to_cpu, offload_optimizer,
)
from veomni.models.transformers.qwen3_omni_moe import modeling_qwen3_omni_moe
from veomni.ops import VeomniOp
from veomni.utils.device import IS_NPU_AVAILABLE

assert IS_NPU_AVAILABLE, 'VeOmni 未检测到 NPU（IS_NPU_AVAILABLE=False）'
ops_cfg = OpsImplementationConfig(
    moe_implementation='fused_npu',
    cross_entropy_loss_implementation='chunk_loss',
    rms_norm_implementation='torch_npu',
    gated_mlp_implementation='eager',
    rotary_pos_emb_implementation='torch_npu',
    rotary_pos_emb_vision_implementation='torch_npu',
    load_balancing_loss_implementation='eager',
)
assert ops_cfg.moe_implementation == 'fused_npu'
assert ops_cfg.gated_mlp_implementation == 'eager'
VeomniOp('moe_experts', 'standard', 'fused_npu')
VeomniOp('rms_norm', 'standard', 'torch_npu')
VeomniOp('rope', 'full', 'torch_npu')
VeomniOp('gated_mlp', 'standard', 'eager')
VeomniOp('cross_entropy_loss', 'standard', 'chunk_loss')
from verl.workers.engine.base import EngineRegistry
from verl_omni.workers.engine.veomni.omni_impl import OmniVeOmniEngine
engine_cls = EngineRegistry.get_engine_cls('omni_model', 'veomni')
assert engine_cls is OmniVeOmniEngine, (engine_cls, OmniVeOmniEngine)
print('VeOmni NPU engine registered:', engine_cls)
print('veomni:', version('veomni'), veomni.__file__)
print('VeOmni Qwen3-Omni standalone modeling OK:', modeling_qwen3_omni_moe.__file__)

for name in ('ray', 'transformers', 'accelerate', 'peft', 'diffusers', 'TransferQueue',
             'qwen-omni-utils', 'qwen-vl-utils', 'av', 'torchaudio', 'audioread'):
    print(name, version(name))

# 仅检查 NPU 基础运行；不是完整训练验证。
assert torch.ones(4, device='npu').sum().cpu().item() == 4
print('Basic import / VeOmni NPU checks passed')
PY

# 清除父进程中保存的这些变量，再通过 conda run 激活并运行新的 Python 进程，
# 验证导入依赖的是 Conda 持久配置，而不是安装终端临时 source 的结果。
python - <<'PY' 2>&1 | tee "$LOG_DIR/import-check.txt"
import json
import os
import pathlib
import subprocess
import sys
root = pathlib.Path(os.environ['ENV_ROOT'])
settings = json.loads((root / 'conda-env-vars.json').read_text())
clean_env = dict(os.environ)
for name in settings:
    clean_env.pop(name, None)
# 避免同一 prefix 被 Conda 当作 reactivate，部分版本不会重新读取 config vars。
for name in list(clean_env):
    if name.startswith(('CONDA_PREFIX', '__CONDA_SHLVL_')) or name in ('CONDA_DEFAULT_ENV', 'CONDA_PROMPT_MODIFIER'):
        clean_env.pop(name)
clean_env['CONDA_SHLVL'] = '0'
result = subprocess.run([os.environ['CONDA_EXE'], 'run', '-p', os.environ['ENV_PREFIX'],
                         '--no-capture-output', 'python', '-u', str(root / 'check_environment.py')],
                        env=clean_env, cwd=root)
sys.exit(result.returncode)
PY
# 检查输出与退出状态；出现 import/ABI/API 错误时先解决安装问题。
{
  for repo in vllm vllm-ascend vllm-omni verl; do
    printf '%s ' "$repo"
    git -C "$SRC_DIR/$repo" rev-parse HEAD
  done
  printf 'verl-omni path: %s\n' "$VERL_OMNI_DIR"
  git -C "$VERL_OMNI_DIR" rev-parse HEAD
  git -C "$VERL_OMNI_DIR" status --short
} | tee "$LOG_DIR/source-shas.txt"

# ===== 11. 验证 PR #812 脚本与 CPU 回归测试 =====
cd "$VERL_OMNI_DIR"
bash -n examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni_npu_nextqa_v1.sh
pytest -s \
  tests/pipelines/test_qwen3_omni_veomni_on_cpu.py \
  tests/workers/test_omni_veomni_engine_on_cpu.py \
  tests/utils/test_qwen3_omni_veomni_npu_launcher_on_cpu.py

# NPU 启动示例（替换为实际路径；先跑 1-2 步 smoke 可追加 trainer.total_training_steps=2 trainer.val_before_train=false）：
# MODEL_PATH=/models/Qwen3-Omni-30B-A3B-Instruct \
# TRAIN_FILE=/datasets/NextQA/train.parquet \
# VAL_FILE=/datasets/NextQA/validation.parquet \
# OUTPUT_DIR=/checkpoints/qwen3_omni_nextqa_veomni \
# bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni_npu_nextqa_v1.sh \
#   trainer.total_training_steps=2 trainer.val_before_train=false
