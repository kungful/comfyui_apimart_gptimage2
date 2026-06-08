# ComfyUI-APIMart-GPTImage2

一款功能强大的 ComfyUI 自定义节点插件，集成了 **APIMart、RunningHub、Grsai** 三大平台的 AI 图像生成能力，支持 20+ 模型、多图参考绑定、人脸模糊、LLM 对话、分镜拆分等多种功能。

## 功能特性

### 核心节点

| 节点 | 功能说明 |
|------|----------|
| **统一图片生成器** (UnifiedImageGenerator) | 集成 APIMart + RunningHub + Grsai 三大平台，支持 20+ 模型统一调用 |
| **提示词输入** (PromptText) | 多行提示词输入节点 |
| **图片计数** (ImageCount) | 输出批次图片数量 |
| **参考图绑定提示词** (ImageRoleLabels) | 为每张参考图指定角色（服装/面部/姿势/背景等），输出结构化绑定提示词 |
| **参考图角色预处理** (ReferenceImagePreprocessor) | 预处理参考图角色信息 |
| **人脸模糊处理器** (FaceObfuscator) | 自动检测并模糊人脸区域 |
| **分镜分割器** (StoryboardSplitter) | 将多个生成结果拆分到分镜格子中 |
| **分镜列表** (StoryboardList) | 管理分镜列表数据 |
| **字符串列表合并** (StringListMerge) | 合并多个字符串列表 |
| **RunningHub LLM 对话** (RunningHubLLMChat) | 通过 RunningHub API 调用 LLM 模型 |
| **RunningHub LLM 视觉对话** (RunningHubLLMVisionChat) | 通过 RunningHub API 调用视觉 LLM 模型 |

### 支持的图像生成模型

- **GPT-Image-2** (官方/非官方渠道，参考图 ≤16)
- **Gemini 3.1 Flash / 3 Pro / 2.5 Flash** (官方/非官方渠道，参考图 ≤14)
- **Imagen 4.0** (文生图)
- **Grok-Imagine** (文生图/图生图，参考图 ≤10)
- **全能图片 PRO / V2** (低价渠道版 + 官方稳定版，支持 Ultra)
- **Grsai** GPT-Image-2 / Nano-Banana 系列

### 支持的 LLM 模型

- DeepSeek V4 Pro
- Qwen 3.7 Max
- Doubao Seed 2.0 Pro
- MiniMax M2.7
- Gemini 3.5 Flash (视觉)
- Claude Opus 4.8 (视觉)
- GLM-5V Turbo (视觉)
- Grok 4.3 (视觉)

## 安装

### 方法一：ComfyUI Manager（推荐）

在 ComfyUI Manager 中搜索 `ComfyUI-APIMart-GPTImage2` 安装。

### 方法二：手动安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-username/ComfyUI-APIMart-GPTImage2
cd ComfyUI-APIMart-GPTImage2
pip install -r requirements.txt
```

### 配置 API 密钥

1. 在插件目录创建 `secrets.json` 文件：

```json
{
  "apimart": "你的apimart密钥",
  "runninghub": "你的runninghub密钥",
  "grsai": "你的grsai密钥"
}
```

2. 也可以通过环境变量配置：
   - `APIMART_API_KEY`
   - `RUNNINGHUB_API_KEY`
   - `GRSAI_API_KEY`

密钥获取地址：
- APIMart: https://apimart.ai/zh/keys
- RunningHub: https://www.runninghub.cn/enterprise-api/sharedApi
- GrsAI: https://grsai.ai/zh

## Demo 展示

### 服装和动作更换

![服装和动作更换](demo/demo%20(1).png)

### 产品精修

![产品精修](demo/demo%20(2).png)

### 模特三视图创作

![模特三视图创作](demo/demo%20(3).png)

### 电商主图和详情图

![电商主图和详情图](demo/demo%20(4).png)

### 参考图角色绑定

![参考图角色绑定](demo/demo%20(5).png)

## 工作流

所有工作流示例文件存放在 `workflows/` 目录下，你可以直接拖入 ComfyUI 使用：

### 基础功能工作流

| 工作流文件 | 说明 |
|-----------|------|
| `开发的节点插件.json` | 所有开发节点的展示和测试 |
| `测试llm.json` | LLM 对话节点测试 |
| `grsAI_chat_LLM.json` | GrsAI Chat LLM 测试 |
| `gguf.json` | GGUF 模型测试 |
| `测试deepseek反推.json` | DeepSeek 反推测试 |
| `反推测试.json` | 通用反推测试 |

### 图像处理工作流

| 工作流文件 | 说明 |
|-----------|------|
| `图片路由选择.json` | 图片路由和选择逻辑 |
| `解决批次图像被裁剪的bug.json` | 批次图像裁剪修复 |
| `前端传入多图for循环判断.json` | 多图循环处理 |
| `人脸模糊和绑定图片.json` | 人脸模糊 + 参考图绑定 |
| `测试人体分割和骨架提取.json` | 人体分割和骨架提取 |
| `提取人物身上的服装或产品.json` | 从人物提取服装/产品 |

### 商业应用工作流

| 工作流文件 | 说明 |
|-----------|------|
| `服装和动作更换工作流.json` | 服装和动作替换 |
| `姿势控制.json` | 姿势控制生成 |
| `产品精修.json` | 产品图精修 |
| `输入模特产品动作.json` | 模特 + 产品 + 动作组合 |
| `模特三视图创作.json` | 模特三视图生成 |
| `分镜列表索引拆解.json` | 分镜索引拆解 |
| `循环运算.json` | 循环运算处理 |
| `循环运算 图像.json` | 图像循环运算 |

### 达到商业量产的流

`workflows/达到商业量产的流/` 目录包含经过验证的商业生产级工作流：

| 工作流文件 | 说明 |
|-----------|------|
| `2图输入txt_to_image输入模特产品动作 - 升级 .json` | 2图输入商业工作流 |
| `3图txt_to_image输入模特产品动作 - 升级.json` | 3图输入商业工作流 |
| `4图输入模特产品动作 - 升级.json` | 4图输入商业工作流 |
| `模特三视图创作.json` | 商业级模特三视图 |

## 依赖

```
requests
Pillow
torch
numpy
opencv-python
```

## 许可证

MIT License

## 致谢

- [APIMart](https://apimart.ai) - AI 图像生成 API 平台
- [RunningHub](https://www.runninghub.cn) - 企业级 AI 图像生成平台
- [GrsAI](https://grsai.ai) - AI 图像生成服务
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) - 强大的 AI 图像工作流引擎
