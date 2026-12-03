# 仓库指南

## 代码与开发环境

Python 源码位于 `src/handumi/`，Vive 追踪的原生封装位于 `native/handumi_survive/`，测试位于 `tests/`。

- 初始化 Python 开发环境时运行 `uv sync`。查看 CLI 子命令时运行 `uv run handumi --help`。Python 版本要求、CLI 入口和 Ruff 规则见 [pyproject.toml](pyproject.toml)。
- 配置硬件工作站时，用 `--device` 选择追踪设备。默认设备是 Vive，Meta Quest 使用 `bash install.sh --device meta`。安装步骤与可选组件见 [README 第 1.2 节](README.md#12-安装项目依赖并编译原生-libsurvive-模块)。

## 代码风格与注释

代码注释使用中文，优先说明单位、坐标系、变量用途或实现原因。

- Python 使用四空格缩进，模块和函数使用 `snake_case`，类使用 `PascalCase`。
- 新增 Python 模块时写中文模块 docstring。新增或修改函数、方法和类时，用中文 docstring 说明职责。参数有单位、返回值有特殊含义或调用有副作用时，写明相应约定。
- 新增或修改公共 Python 接口时，用类型标注说明参数和返回值。
- 修改仓库自有的 C/C++ 源码时，使用中文 Doxygen 注释。文件头包含 `@file` 和 `@brief`，接口说明功能、参数、返回值及重要副作用。新增或修改的变量在声明和定义处均用中文注释说明用途。

## 验证与交付

- 行为改动交付前，用 `uv run pytest <测试路径>` 运行覆盖该行为的用例并确认通过。改动错误处理时，验证对应的失败路径。已有用例未覆盖改动时，在 `tests/` 对应功能目录补充用例。运行全套测试使用 `uv run pytest`。
- 涉及硬件或外部服务时，优先用 fixture 和 mock 验证可自动测试的行为。交付说明列出实际执行的命令及结果。需要手动验证但未执行时，写明待验证的行为和所需设备、服务或可选依赖。
- 环境已安装 Ruff 时，可运行 `ruff check src tests` 检查 Python 代码。
- 修改 Sphinx 文档后，按文档说明构建 HTML，以构建成功且无警告为完成。环境准备和链接检查方法见 [文档构建说明](docs/README.md)。

## 本机配置与发布包

从仓库示例创建本机配置。机器专用文件包括 `configs/rig.yaml` 以及 `configs/calibration/` 下 `umi/local/`、`robot_tcp/local/`、`table/local/` 中的实测标定数据。`table/local/example.yaml` 是可提交、可打包的公开模板。

提交前检查暂存内容，确认未包含凭据、本机配置或实测数据。修改打包规则时，检查生成的 wheel 和 sdist 文件清单，确认两种发布包均排除了这些私有文件。

## 提交与拉取请求

- 创建提交时使用 Conventional Commits，按主题拆分，摘要使用祈使语气。具体步骤见 [handumi-commit](.agents/skills/handumi-commit/SKILL.md)。
- 拉取请求说明改动、动机和验证结果，并链接相关 issue。预览或回放界面有可见变化时，附上能展示该变化的截图或录屏。
