# 由助手运行

素材整理、测量、证据和配置由制作助手负责。盲评意见来自新的独立评审。使用本技能内置脚本，图像检查需要 Python 3.10+、Pillow。Spine 试改还需要 NumPy 和本机 Spine 4.3 命令行，可设置 SPINE_EXE。

以下示例从本技能根目录运行，W 代表独立工作目录。输入只读，每步检查退出码。只看一张图或比较已有版本时，跳到[随时盲审](turn-review.md)，无需先诊断或改工程。

## 1 参考与预判

先看原画。原画是一个已有角度的起点。记录目标的画面方向。同一角色且姿态可信的目标用 `--reference`。外部教学图只作结构提示，确有需要时从[转面结构图](turn-structure.md)选一张传给 `--hint`。小图看不清可单独打开原尺寸。没有同角色目标就保留推测，不能将教学图传给 `--reference`、`--cell` 或盲评。参考为无边框等分九宫格时才加 `--cell`。沿用 Spine 编辑帧编号，画面上排 **7 8 9**，中排 **4 5 6**，下排 **1 2 3**。不同项目先核对编号。其他类型的拼图先人工判断分隔，切图留存。

```sh
python scripts/spine_review.py start W/session W/source.png W/forecast.json --pose "画面向右，近水平转" --reference W/grid.jpg --cell 6
```

完全没有角度参考就去掉最后两项。由助手根据真实观察现场填 `forecast.json`，不得照搬范例。预判在展示候选前封存。若已经见过候选，注明回顾性分析，不能声称盲推。

```json
{
  "origin":"原画头倾、注视方向、表情、关键身份特征与遮挡",
  "observations":[
    {"part":"中轴与下颌","expect":"这张画里哪两处相对关系会改变","disprove":"哪种画面会否定推断"},
    {"part":"发根和耳侧","expect":"这束发压在谁的前面，转过去会先露出什么","disprove":"哪张隔离图会推翻解释"}
  ],
  "uncertain":"无法凭现有画面确定的内容，含参考之间的矛盾"
}
```

## 2 取图和检查

本地拼图优先，避免发大量单帧。整套九轴先小图找最破坏身份的方向，再挑那一格做深入检查。下列命令为可选入口。候选是一张图时用 `--grid`，独立帧按 1 至 9 传入时用 `--frames`，按其他顺序提供时加 `--order 789456123` 等。左右只根据画面定义。无目标图可用 `--source` 填中心。外部图片不能逐张拉伸眼鼻对齐。

```sh
python scripts/spine_review.py survey W/nine.png --grid W/candidate.jpg --reference W/guide.jpg
python scripts/spine_review.py survey W/nine-frames.png --frames W/1.png W/2.png W/3.png W/4.png W/5.png W/6.png W/7.png W/8.png W/9.png --reference W/guide.jpg
```

有视频时先本地均匀抽帧拼图。下例对 150 帧视频使用 FFmpeg，需要本机能运行 `ffmpeg`。已有帧图时跳过。按帧序和画面定位转向、俯仰和歪头，然后回到精确帧。禁止按视频与工程的同帧号强行配对。

```sh
ffmpeg -n -loglevel error -i W/guide.mp4 -vf "select=not(mod(n\,5)),scale=270:-1,tile=5x6" -frames:v 1 W/sheet.png
```

有 .spine 时，先确认动画、帧率、素材、槽名和与画面对应的固定世界框。填 `shot.json`。下例只是一个具有独显动画的项目，真实动作、裁切、键号和保护项根据当前项目替换。`box` 为 Spine 世界坐标 [左, 上, 右, 下]。`peak` 是要改的定点，`context` 是去程、中段与回程，`isolate` 是同驱动分层，`guard` 放原姿、相邻方向和编辑态等保护证据。各组除 peak 均可省略。每组至多 12 个标签，勿用版本号、优劣描述泄露答案。

```json
{
  "skeleton":"角色的骨架名", "version":"4.3.26", "fps":30, "scale":65,
  "box":[-650,4140,790,2540], "peak":["演示",34],
  "context":{"F09":["演示",9],"F22":["演示",22],"F28":["演示",28],"F68":["演示",68],"F82":["演示",82]},
  "isolate":{"FACE":["独显脸",34],"HAIR":["独显发",34]},
  "guard":{"SETUP":["空白动作",0],"EDIT5":["00_九轴造型编辑",5],"EDIT6":["00_九轴造型编辑",6]}
}
```

```sh
python scripts/spine_review.py spine-probe W/input.spine W/shot.json W/base
python scripts/spine_review.py inspect W/session W/base/frames.json
```

只有图片时，第二条也可以直接以单张图片替代 `frames.json`，或填图路径清单。路径相对清单文件。`view` 仅标识同一驱动和构图，仍须目视核对。

```json
{"peak":"high.png","context":{"START":"start.png","MID":"mid.png","BACK":"back.png"},"isolate":{"FACE":"solo.png"},"guard":{"SETUP":"setup.png"},"view":"camera-A"}
```

先看 `round-01/check/02-overview.png` ，再看路径、分层和保护拼图。核对手、表情、发束和物理状态。两个版本都没有足够证据时停止选择。一个定帧可诊断，不能证明运动成立。

## 3 找因与修正示意

在工程中查明截图中的确切地标。不要猜文件名是前发还是后发。下面命令用当前编辑帧、世界框与输入工程的 images 近似反推给定屏幕点下面的槽。按从后到前返回候选及 UV。仅处理正常继承、固定缩放、平移键、默认皮肤中的原生 mesh。检查是否与实际截图、当前皮肤一致。动态绘制顺序、裁剪、叠加控制、颜色透明度、其他类型附件和物理会改变可见结果，必须用真渲染验证。

```sh
python scripts/spine_review.py mesh-space W/base/readback/角色的骨架名.json W/images W/shot.json "00_九轴造型编辑" 6 0.24,0.68 0.31,0.73
```

若已有分层不足，用 `{"hide":["经核实的槽名"]}` 作为 `hide.json`，在副本暂时移除这些槽的 setup 附件和动画附件键。另取同角度对照，检查其他驱动没有变。这一版只供诊断，不能成为候选。隐藏含裁剪件的槽会改变下游遮挡，需另做对照。

```sh
python scripts/spine_review.py spine-probe W/input.spine W/shot.json W/isolated --edit W/hide.json
python scripts/spine_review.py diagnose W/session W/issue.json
```

`issue.json` 用一个主因和一个反例。`crop` 为原定点图左上至右下的归一化框。所有线段仍以**未裁的定点图**为坐标系，左上 0,0，右下 1,1。红色箭头表示拟移动，青线表示保护，不假装是已经修好的效果。目视核对 `06-lines.png` 的落点。

```json
{
  "where":"方向、时间、部位与相邻地标",
  "observed":"看得见的现象及原画身份如何受损",
  "alternative":"另一种可能解释",
  "test":"检查了哪些画面，观察到什么，为什么支持这次试改",
  "action":"仅此一项操作，给出对象、方向及依据",
  "protect":"必须保持的东西",
  "reject_if":"出现什么就撤回",
  "crop":[0.35,0.42,0.86,0.82],
  "lines":[{"kind":"move","points":[[0.52,0.65],[0.59,0.65]]},{"kind":"lock","points":[[0.58,0.72],[0.62,0.74],[0.66,0.72]]}]
}
```

## 4 从保留版试改

优先走这个入口。输入必须由 `spine_probe.py` 采集。`iterate.py` 从当前记录定位母版、检查文件指纹与构图，创建未修改的空导入对照和试改工程，回读 JSON 和实渲，检查保护项与预期之外的变化，成功后直接生成 `round-01/public`。勿再执行 pair。可用 `--control W/test1/control` 复用同一输入同配方的空导入对照。`--portable` 把图片带入独立试验目录。用于本地测试，不自动作为发布工程。

```sh
python scripts/spine_review.py iterate W/session W/change.json W/test1 --portable --protect guard.SETUP guard.EDIT5 context.F09 isolate.FACE
```

上例用于试发束，因此保护独显脸。改嘴时可将最后一项改为 `isolate.HAIR`。标签必须确实存在且按意图应静止。保护帧逐像素相等是隔离实验的技术条件。若失败，检查重导精度、物理、镜头与实际差分位置，必要时单独用 probe 回读并记录人工复核。禁止为通过而随意删除保护项。

`change.json` 每轮仅试一项假设，互相依附的局部可同改。用动画和实际编辑键，勿把播放帧误当编辑帧。只改已有键，不改原姿态。平移的 delta 为父骨局部坐标位移，须确定横纵方向和父级缩放。例中数值均为示意，不能套用到另一角色。

```json
{"animation":"00_九轴造型编辑","frame":6,"neutral":5,"changes":[{"bone":"已确认的控制骨名","delta":[10,0]}]}
```

已有 mesh 变形键可用一个软边椭圆。`region` 为渲染图内归一化的中心 x、中心 y、水平半径、垂直半径。也可用 `uv` 表示原附件的 UV 范围，二选一。`delta` 为 Spine 世界单位，正 x 向右，正 y 向上。视口图的 y 正向朝下，换算时反号。使用现有平移驱动的固定缩放骨，按各权重骨的局部缩放反算偏移。

```json
{"animation":"00_九轴造型编辑","frame":6,"neutral":5,"changes":[{"slot":"已确认的发片槽","region":[0.2,0.5,0.12,0.22],"delta":[0,-8]}]}
```

处理前确认该编辑动画由直接键表达，滑块在编辑态已解耦。带旋转、缩放动画、切变、其他约束、特殊继承、复杂曲线和链接网格时，用项目内的制作工具做副本。脚本检查试改网格关键形之间线性过渡的三角形，不能覆盖完整运行时。修改量需要落在实际可用素材范围内。必须复开正常动作，另看邻向和物理。

已有两个版本、只有图或另有制作脚本时可手动配对，先按同一取图配方导出新版本，然后执行下例。帧标签、顺序、尺寸及构图一致。用同一张原画和目标，不接受切换姿势或镜头冒充改进。若只有定帧，仍可给出偏好，脚本会保留母版。

```sh
python scripts/spine_review.py pair W/session W/new/frames.json
```

## 5 交独立评审

完成 pair 以后，执行[独立盲审](turn-review.md)中的两阶段流程。不要把上面的预判、证据图或命令发送给评审。每次只给中性任务和指定匿名图，先锁定整体意见，再交局部和复测。两次连续撤回或达到预设轮数时停止反复尝试。局部接纳只改变工作副本指向，不覆盖任何原件。脚本不负责调用模型。

    python scripts/spine_review.py report W/session
    python scripts/spine_review.py jury W/review.html W/session

离线页面内含版本对应关系、改动及证据。只用于揭晓后由人复核，禁止送入盲审。若用户说明自己的选择，记录具体角度与画面依据，下一次换姿态复核。不可从一次偏好推导通用比例。
