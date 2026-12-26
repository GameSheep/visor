# uv 安装教程

镜像来源: 主用-清华TUNA (https://pypi.tuna.tsinghua.edu.cn/simple/uv/)
检索到 uv 最新版本: 0.13.10

## 1. Windows 推荐 - 独立安装器（无需 Python 环境）
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

## 2. macOS / Linux - 独立安装器
  curl -LsSf https://astral.sh/uv/install.sh | sh

## 3. 通过 PyPI 安装（可配国内镜像加速）
  pip install uv
  pip install uv -i https://pypi.tuna.tsinghua.edu.cn/simple        # 清华 TUNA
  pip install uv -i https://mirrors.aliyun.com/pypi/simple/         # 阿里云
  pip install uv -i https://repo.huaweicloud.com/repository/pypi/simple/  # 华为云

## 4. 其他包管理器
  winget install --id=astral-sh.uv -e
  scoop install main/uv
  brew install uv

## 5. 核验安装
  uv --version

## 附录: 官方 install.ps1 头部注释
# Licensed under the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed