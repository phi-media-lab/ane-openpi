# GitHub Push Preparation

日期：2026-03-08

## 1. 当前项目结构评估

当前工作区有两个明显的 git 边界问题：

1. `/Users/fbsh/ane-openpi` 不是独立 git 仓库
   - 在这个目录运行 `git`，会错误地落到父目录 `/Users/fbsh`
   - 这就是为什么 `git status` 会把整个 home 目录都当成未跟踪内容

2. `openpi/` 是一个嵌套仓库
   - 真正的代码改动都在 `openpi/` 内部
   - 如果直接把当前目录初始化成仓库而不处理嵌套边界，`openpi/` 会被当成 gitlink / 子仓库，而不是当前项目的普通目录树

除此之外，还有两个 push blocker：

3. `openpi/artifacts/` 目前约 `20G`
   - 包含大量 `.mlpackage`、`.mlmodelc`、trace 提取物、private spike 产物
   - 不能原样推到 GitHub

4. 当前 remote 完全不对
   - 当前能看到的 `origin` 属于父目录 `/Users/fbsh`
   - 指向 `https://github.com/fbsh/3dgs-ecommerce.git`
   - 与当前项目无关

## 2. 当前项目的合理发布边界

适合推送的内容：

- 顶层报告、计划、draft 回应
- `openpi/src` 中的代码改动
- `openpi/scripts` 中的实验/导出/benchmark 脚本
- 轻量结果产物：`.json` / `.md` / `.txt` / `.npz`

不适合直接推送的内容：

- `openpi/.venv`
- `.DS_Store` 等本地系统文件
- 大型 `.mlpackage`
- 大型 `.mlmodelc`
- private API spike 二进制和提取物
- `openpi/third_party` 中的大型静态资源

## 3. 当前准备方案

采用非破坏性导出方案：

- 不直接改当前工作区的嵌套 git 结构
- 生成一个干净的 export 仓库副本
- 在 export 副本中：
  - 去掉嵌套 git 元数据
  - 排除大产物
  - 保留代码、文档和轻量结果
  - 初始化独立 git 仓库
  - 将 `origin` 指向：
    - `https://github.com/phi-media-lab/ane-openpi.git`

## 4. 已新增工具

- `prepare_github_export.sh`

用途：

- 从当前工作区导出一个 push-ready 副本
- 默认导出到：
  - `/Users/fbsh/ane-openpi-export`

## 5. 使用方式

```bash
cd /Users/fbsh/ane-openpi
bash prepare_github_export.sh
```

或指定导出目录：

```bash
bash prepare_github_export.sh /path/to/export-dir
```

## 6. 导出后应看到的状态

导出目录会：

- 成为独立 git 仓库
- remote `origin` 指向目标 GitHub 仓库
- `git status` 只反映当前项目内容
- 不再混入 home 目录内容

## 7. 当前建议

当前最稳妥的 push 路线是：

1. 用 export 仓库作为第一次推送的来源
2. 在 export 仓库里检查最终纳入的文件集合
3. 再决定是否：
   - 只推代码 + 文档 + 轻量结果
   - 或进一步补一个根目录 `README` / 首屏说明

## 8. 一句话

当前工作区本身不适合直接推到 GitHub；正确做法是先导出一个干净、独立、去除重资产的仓库副本，再从那个副本推送到 `phi-media-lab/ane-openpi.git`。
