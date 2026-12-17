# 🔍 QQ 群图 & 表情包本地离线搜索引擎 (QQ Image Search)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8%20%7C%20CPU-ee4c2c)
![SigLIP 2](https://img.shields.io/badge/Vision-SigLIP%202-4f8cff)
![RapidOCR](https://img.shields.io/badge/OCR-RapidOCR%20PP--OCRv6-22c55e)
![License](https://img.shields.io/badge/License-MIT-green)

> **痛点解决**：在 QQ 群里划过去一张超好笑的 meme、表情包或报错截图，过几天突然想找却怎么翻聊天记录都找不到？
> 本工具直接为 **QQ NT 本地图片与表情包缓存** 建立离线多模态 + OCR 混合索引，让你用**一句话描述画面**、**回忆图里几个字**或**粘贴相似图**，毫秒级把那张图搜出来，一键 `Ctrl+V` 发回 QQ。

---

## ✨ 核心特性

- **专为 QQ NT 缓存结构深度优化**：
  - 自动合并扫描 `nt_data\Pic`（群聊图片）与 `nt_data\Emoji\emoji-recv`（群友发的收藏表情包）。
  - 按 32 位 MD5 去重，按 **`Ori > Thumb (*_720) > Thumb (*_0)`** 选最高清版本——即使当时只是“一划而过”没点原图，QQ 缓存的高清 `_720`（往往达 1080p/1280px）也会被完整检索。
  - 按真实文件头（magic bytes）识别图片格式，彻底修复 QQ 常把 PNG/GIF 存成 `.jpg` 后缀导致的动图不播放、读取异常问题。
- **双路混合检索（中文友好 · 毫秒级响应）**：
  - **视觉语义 + 以图搜图**：基于多语言 **SigLIP 2**（`so400m` / `base` 可选），直接搜中文画面（如“戴墨镜的猫”“二次元白毛哭”“聊天截图”），并支持随时 `Ctrl+V` / 拖拽图片搜同款。
  - **高精度文字提取**：基于 **RapidOCR（PP-OCRv6 中英日多语言）** + SQLite FTS5 中文 bigram/unigram 全文索引，精准命中表情包台词、梗图文字与代码报错截图。
  - **GIF 动图智能抽帧**：自动抽取首帧与中间帧参与识别，避免动图第一帧黑屏漏检。
- **GPU/CPU 双轨并行 + 倒序建索引 + 实时监听**：
  - 从最新日期往前反向建索引，几分钟内即可先搜最近几周的图；GPU 向量化与 CPU OCR 互不阻塞。
  - `watchdog` 实时监听新落盘的图片，群里刚划过去的图约 **1 秒内自动可搜**。
- **开箱即用的网页端引导与设置**：
  - **4 步新手向导**：启动自动检测本机 GPU/模型与 QQ NT 目录，无需手动翻找几十层文件夹。
  - **网页端设置中心**：目录管理、模型/镜像切换、线程与批大小调节、失败重试、缩略图缓存清理全部可视化完成。
  - **一键复制发回 QQ**：静态图用 `CF_DIB` 位图直接贴成聊天气泡图片，GIF 自动修正 `.gif` 后缀并用 `CF_HDROP` 保留动画。
- **100% 本地离线与隐私安全**：
  - 绝不上传任何图片或聊天信息到云端；绝不触碰或破解 QQ 加密数据库 `nt_msg.db`。

---

## 🚀 快速开始（Windows）

### 方式一：一键脚本启动（推荐）

1. 安装 [uv](https://docs.astral.sh/uv/)（若尚未安装，在 PowerShell 运行）：
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. 克隆本仓库并双击根目录下的 **`start.bat`**：
   ```powershell
   git clone https://github.com/<your-username>/qq-image-search.git
   cd qq-image-search
   .\start.bat
   ```
3. 首次运行会自动创建 `.venv` 并安装依赖，随后自动打开 `http://127.0.0.1:8765` 并弹出 **新手配置向导**：
   - 点 **「✨ 自动检测本机 QQ 目录」** 一键添加你的 `Pic` 和 `emoji-recv`
   - 选择模型档位（6GB+ 显存推荐 `SO400M`，4GB 显存/纯 CPU 推荐 `Base`）
   - 点 **「🚀 保存配置并开始使用」** 即可！

### 方式二：命令行启动

```powershell
uv sync --python 3.12
.venv\Scripts\python.exe -m app.main serve --open
```

---

## 📥 离线 / 手动下载模型（弱网 / 校园网推荐）

首次运行会自动下载模型（可在网页向导或设置中选择国内镜像 `https://hf-mirror.com`）。如果网络较慢，也可以用下载工具手动下载后放进项目 `models/` 目录，程序会**优先纯离线加载，无需联网**：

### 1. 视觉模型（二选一）

| 档位 | 模型 ID | 权重大小 | 显存占用 | 存放目录 |
| :--- | :--- | :---: | :---: | :--- |
| **旗舰推荐** | `google/siglip2-so400m-patch14-384` | ~4.3 GB | ~2.2 GB | `models/siglip2-so400m-patch14-384/` |
| **轻量高速** | `google/siglip2-base-patch16-384` | ~1.5 GB | ~1.0 GB | `models/siglip2-base-patch16-384/` |

将仓库中的 `model.safetensors` 以及配置/分词器文件（`config.json`, `preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`）放入对应目录即可（网页端「设置中心 → 模型与下载」内置了直达链接与一键打开目录按钮）。

- 国内镜像：`https://hf-mirror.com/google/siglip2-so400m-patch14-384/tree/main`
- 官方地址：`https://huggingface.co/google/siglip2-so400m-patch14-384/tree/main`

### 2. OCR 模型（可选，默认自动从国内 ModelScope 秒下，约 30 MB）

若需完全离线，将以下两个文件放入 `models/rapidocr/`：
- `PP-OCRv6_det_small.onnx`：https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx
- `PP-OCRv6_rec_small.onnx`：https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx

---

## ⌨️ 快捷键与使用技巧

| 操作 | 效果 |
| :--- | :--- |
| `/` | 快速聚焦搜索框 |
| `Ctrl + V` / 拖拽图片进页面 | 直接以图搜图 |
| 卡片悬停「复制」或大图内按 `C` | 一键复制到剪贴板，回 QQ `Ctrl+V` 直接发送 |
| `←` / `→` / `Esc` | 大图模式下切换上一张 / 下一张 / 关闭 |
| 顶部 `⚙` / `?` | 随时打开设置中心或重看新手引导 |

---

## 🛠️ 常用命令行工具

```powershell
# 启动网页服务 + 后台索引 + 实时监听
.venv\Scripts\python.exe -m app.main serve --open

# 仅扫描 QQ 目录更新数据库
.venv\Scripts\python.exe -m app.main scan

# 命令行批量建索引（可加 --limit 500 试跑）
.venv\Scripts\python.exe -m app.main index

# 查看当前索引统计
.venv\Scripts\python.exe -m app.main stats
```

---

## ❓ 常见问题 (FAQ)

- **没有 NVIDIA 独立显卡能用吗？**
  可以。程序会自动回退到 CPU 运行，建议在新手向导第 3 步选择轻量版 `siglip2-base-patch16-384` 并调低批大小。
- **为什么只搜得到最近几个月的图？**
  QQ NT 默认只会在本地保留你在这台电脑上登录并查看过的图片缓存；历史没点开过的旧群聊图片只有当你滑到过才会落盘。
- **建索引中途关机/关闭程序会丢进度吗？**
  不会。所有索引结果按批次实时写入 `data/index.db`（SQLite WAL 模式），下次打开自动断点续跑。
- **会把我的个人 QQ 号传到 GitHub 吗？**
  不会。`.gitignore` 已默认忽略 `config.json`、`data/` 与 `models/`，仓库中仅包含不含任何个人路径的 `config.example.json`。

---

## 📁 项目结构

```text
qq-image-search/
├── app/
│   ├── config.py        # 配置加载/持久化与模型预设
│   ├── qq_detect.py     # 本机 QQ NT 账号与 Pic/emoji-recv 自动探测
│   ├── scanner.py       # MD5 去重、文件头魔数识别、动图抽帧
│   ├── db.py            # SQLite + FTS5 中文分词 + 内存余弦向量检索
│   ├── models.py        # SigLIP 2（离线优先）与 RapidOCR 封装
│   ├── indexer.py       # GPU/CPU 双轨后台索引 + watchdog 实时监控
│   ├── search.py        # OCR + 视觉语义 RRF 融合排序与以图搜图
│   ├── clipboard.py     # Windows 原生剪贴板复制 (CF_DIB / CF_HDROP)
│   ├── server.py        # FastAPI 接口、设置中心 API 与静态服务
│   └── main.py          # CLI 入口
├── web/                 # 零构建纯前端（瀑布流、新手向导、设置中心）
├── tests/               # 核心单元测试
├── config.example.json  # 配置模板（真实 config.json 已 gitignore）
├── start.bat            # Windows 一键安装与启动脚本
└── pyproject.toml
```

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。
