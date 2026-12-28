# 从独立参考拟合九轴

本页供执行助手使用。先按[素材清单](head-model.md)确认图、视频和两个独立模型，再由助手校对标注。分层、测量、发根与耳根定位、遮挡补画、编译和验收由助手完成。只做标注或讨论方案时，在用户要求的步骤停止。

## 1. 先确认入口和材料

从本 Skill 的 `scripts/spine_nine.py` 运行。下文假设以 Skill 为当前目录，读写路径指向外部工作目录。实际使用绝对路径，每次输出到新位置，保留原工程和用户改过的版本。

```text
python -c "import numpy, PIL; print(numpy.__version__, PIL.__version__)"
python scripts/spine_nine.py --help
python scripts/nine_selftest.py
```

先在本机现有解释器中选能完成任务的版本。Windows 可用 `py -0p` 查路径。基础求形用 NumPy 与 Pillow。`track` 和视频读取还需要 OpenCV，已有图格手量坐标不需要它。Spine 指定可运行对应 4.3.x 的命令行。入口没有 `track` 或 `fit` 时先检查是否误用旧副本。

需要视频解码或自动跟踪时，再运行 `python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'SIFT_create'))"`。自动配准需要 SIFT。缺少 SIFT 时可手动提供 `--to-source` 变换。

| 制作阶段 | 工具负责 | 助手负责 |
|---|---|---|
| v8 整头运动 | 共用姿态权重、双侧下颌弧、眼部浅曲面、五官深度、头皮和发束样条、局部防翻 | 选真实姿态、复核对应点、判断哪些头发相连、控制远眼和鼻影 |
| v9 接缝 | 俯仰末段重分配、耳根轮廓测量、局部盖片、裁剪和借图 | 定耳前耳后层序、缺面、发根内外侧和遮挡区 |
| v10 待机 | 从最终三角形插值原有控制骨与发链位置，减去已继承的位移 | 选跟随面、检查眼皮 UP/DOWN、眨眼和物理，复核原动作 |
| v11 编辑 | 一个二维控制器、九帧可改造型、编辑点归零的弧度补偿 | 在编辑轨检查造型和手柄覆盖，保护后期人工修改 |

不能沿用别人的角色坐标、帧号、图层编号、头模和发型参数。旧 `solver=legacy` 只供旧九轴简化场回归，原正反功能骨另见主 Skill §5.6。

## 2. 建立可信观测

先按[主指南](nine-axis.md)执行 `prepare`、复核分组并校对标注，得到 `plan.json` 和 `marks.json`。始终以原画为中心。参考可以是用户给的九格图、分角度图、视频，或助手按要求实际生成并筛选的图。中心画错时用真实原图校准。肩膀、衣领、瞳孔注视、嘴形、发缝和侧别不能无故变化。角度不足就标清外推方向，别把同一个角度重复标成几格。

### 静态九格

```text
python scripts/spine_nine.py refs "参考/九格.png" --out "工作/格"
python scripts/spine_nine.py track "工作/格" --marks "输入/marks.json" --anchors "工作/plan.json" --jaw --out "工作/测量"
```

### 视频或非规则方向

```text
python scripts/spine_nine.py refs "参考/转动.mp4" --sample 30 --out "工作/选帧"
python scripts/spine_nine.py track "参考/转动.mp4" --poses "工作/poses.json" --marks "输入/marks.json" --anchors "工作/plan.json" --jaw --out "工作/测量"
```

`poses.json` 是一组实际帧。示例仅演示结构，真正制作应覆盖左右、抬低头及可用的斜向姿态。多余的中间帧留作独立验算。也可传同画幅图片所在目录，把 `frame` 换为 `file`。参考中心仅一项。视频从 0 数帧。控制框 X 向画面右、Y 向上，范围各为 [-1,1]。把实拍的不满幅姿态登记在实际位置。

```json
[
  {"frame":0,"x":0,"y":0},
  {"frame":12,"x":-0.9,"y":0.35,"weight":0.9},
  {"frame":17,"x":-0.6,"y":0.7,"holdout":true},
  {"frame":32,"x":0.12,"y":-1}
]
```

- 先用原画与中心画面做一次配准，每帧只扣除稳定衣肩测得的镜头平移。肩颈在动或被裁掉时，指定 `--stable-box 左 上 右 下`，单位为参考帧像素。没有稳定特征就核对漂移，必要时手量。中心配准有误时，`--to-source a b c d e f` 指定从参考中心到原截图的变换。不要逐帧按眼鼻重新对齐，否则会消掉转面。
- `overlay.png` 展示叠点，`tracking.json` 记录中性映射、平移、置信度和待核对项。`--jaw` 只保留能看清的下颌短弧。检查瞳孔是否跟到高光、鼻尖是否跟到阴影、嘴是否换表情、耳饰是否跑到别的发片。缺测可以保留。局部误认只降低该点权重。避免追逐视频中每一处纹理差。
- `targets.json` 与 `anchors.json` 坐标已经回到原截图，`registered/` 存放供对照的配准图。复制测量目录为修订版再修改，保留原记录。复核时一次看一张拼图。
- `--measurements` 读取该目录，替代计划中的 `targets` 和 `neutral`。若有 `anchors.json`，用该文件里的点和属性。原有发根等锚点必须一致。改过原始标注后重跑跟踪。手量数据已写进计划时改用 `--compare` 只读取对照，避免丢失已校准数据。

### 手工校准字段

`anchors` 放在 plan 中，可为字典或相对 plan 的文件路径。以标注截图左上角为原点，X 向右、Y 向下。全头配准点可在裁切框外。助手只标决定形状或接缝的少数点，头发复杂时按束分组，先量共用分缝、发际、额前最低点、两侧鬓发、帽檐和马尾绑点。只有仍对不上的束才增加点。

```json
{
  "anchors": {
    "part":{"point":[180,62],"role":"front","mode":"root","layers":["前发甲","前发乙"]},
    "crown":{"point":[226,23],"role":"scalp","mode":"rim"},
    "tip":{"point":[244,158],"role":"front","mode":"point","weight":0.86},
    "tie":{"point":[370,115],"role":"tail","mode":"socket"}
  },
  "neutral":{"marks":{"irisL":[[130,188]],"irisR":[[255,190]],"chin":[[185,346]]}},
  "targets":[
    {"id":"left","x":-1,"y":0,"weight":0.94,
     "marks":{"irisL":[[97,187]],"irisR":[[216,191]],"chin":[[167,342]],"cornersL":[[83,186],[113,184]]},
     "anchors":{"part":[142,58],"crown":[224,21],"tip":[207,155],"tie":[393,110]},
     "confidence":{"tip":0.48,"cornersL":0.78}},
    {"id":"test","x":-0.72,"y":0.16,"holdout":true,"marks":{"chin":[[172,335]]}}
  ]
}
```

- `targets` 可用数组、相对 plan 的 JSON 路径，或每行用 `file` 载入目标数据。外部 targets 文件中 `file` 相对该文件解析。`neutral` 是参考独有的中心点，可用 `x=0,y=0` 行替代。两种形式选一。输入未配准时逐行给 `to_source`，转换点为 `(a*u+b*v+c,d*u+e*v+f)`。原画的 setup 不动。
- 目标 `marks` 接受原五官组、按画面左右排序的 `cornersL/R`、下颌开放折线 `outline`、同序的 `scalp/front/back/tail` 点组。头发点组需要 `neutral.marks` 有等长对应点。缺部分点优先用具名 `anchors`，下颌局部点命名为 `jaw_L1` 等并归入 `face`。耳根不能冒充下颌。
- 如果视角变化大且瞳孔有稳定纹理，可选 `pupilGuideL/R`。中心和目标各标四个对应点，依次为瞳孔左色边、右色边、上特征点、下特征点。脚本据此弱校准宽高和剪切。睫毛包围框属于 `eyeL/R`，不要当瞳孔宽度。脚本不会凭空补出这些观测。
- `confidence` 按组或锚点给 0 到 1，零值剔除。缺测直接省略。`holdout=true` 不参与校准、角度估计和曲面求解。完全重复的控制位置只能检查重复性。
- `root` 把接触区锁到同一个头皮场。`layers` 用于检查实际相交的图层，可用 `review_radius` 指定检查半径。`rim` 用于发际和头顶，`socket` 指定单个后脑绑点。`point` 为一般对应。只希望单个发束使用的点同时设 `localOnly=true`，并将其列入下节的 `materials`，不要把该点拉力传播到其他发片。

## 3. 求形与局部修正

```text
python scripts/spine_nine.py fit "工作/plan.json" --marks "输入/marks.json" --measurements "工作/测量" --require-reference --out "工作/拟合"
```

先看 `fit.png` 中橙色参考点与计算结果，再检查 `fit.json`。`references` 只统计参与拟合的行，`uniquePoses` 去重，`coverage` 和 `anchorViews` 分别记录部件和锚点。`unobserved` 给出远离采样的极限方向。`training` 与 `holdout` 误差均在原截图像素中计算，发生在实际网格、局部发片、后处理和遮挡之前。`draft` 表示无实测方向，`partial` 表示有缺测、外推或偏差提示，`measured` 也需要验收。留出帧不足时不要宣称已验证插值。

- 默认 `solver=volume`。控制位置共用低阶多项式与小范围径向基函数。椭球仅约束头皮，双眼同向、眼层共面，俯仰保留上下缘的轻微透视。鼻子可比脸面突出，嘴保持浅面。下颌从脸颊分两段走到下巴。发片与脸使用平滑样条，并依据导出网格局部限制折叠。深度图可选，见主指南。
- 可用 `volume.pivot` 指定原截图枢轴，`radii` 是头部局部方向的横、纵、深三个像素半径。`eyeDepth/noseDepth/mouthDepth` 单位为脸宽。`angleFit` 默认开启。报告角度只表示运动先验。先核对原始画框和有无左右颠倒，再改这些量。
- 脸线或帽檐支撑点不足时可用 `"refine":{"face":1,"scalp":1}`。默认保留旧网格，1 或 2 次细分在三角形边中点按骨骼分别插值权重贡献。带原 deform、链接网格或序列的部件要先做专门迁移。不要全身加密。重复试算前审查输出体积。
- `materials` 只处理同一块表面。`sheet` 为柔性，适合一束头发及其阴影。`rigid` 使用限幅仿射，适合帽徽、发卡、耳饰。仅有一点时只能确定平移，需要旋转或透视就补多个分散对应点。局部点不可重复驱动其他表面。相邻发片共享的 `root` 同时列入两组。先保证发根，再放开发梢。
- `easePitch` 默认检查末段集中运动。可指定局部调整数组，锁住中心和每个俯仰端点。`areaFloor` 默认 0.29，是局部修正目标。若 `strain` 或 `strainAfterPitch` 修正量很大，先查观测错配、共享发根和局部混合，再看真实角度，别只降阈值。
- `meshFollow` 默认由 `prepare` 开启。原控制骨按最终三角形的重心坐标移动，父级已传递的量只扣一次。`meshFollow.anchors` 可指定原骨的跟随层及可选截图点。核查 `skipped`，共用身体骨和约束源通常不能直接跟随。已有眼皮 UP/DOWN、瞳孔、眨眼和发链应保留。`eyeMotion` 是风险提示，原眼皮动画在极限透视下仍需手动验证。

```json
{
  "materials": {
    "bang":{"layers":["前发甲","甲阴影"],"anchors":["part","tip"],"mode":"sheet","mix":0.8},
    "badge":{"layers":["帽徽"],"anchors":["pinA","pinB","pinC"],"mode":"rigid","scale":[0.88,1.08]}
  },
  "meshFollow":{"auto":true,"anchors":{"尾束控制":{"layer":"发带::发带","point":[370,115]}}},
  "easePitch":[{"roles":["scalp","front"],"point":[160,91],"radius":[72,92],"mix":0.72}]
}
```

## 4. 处理露底与接触关系

先看实际槽序、绘制顺序动画和裁剪。侧发与侧后发的名字不能决定相对耳朵的前后关系。固定头姿，临时隐藏单束再恢复，核对它与眼尾、脸缘、耳朵、肩和后发的交点。确认缺面才考虑补片。下例的 `behind` 仅适用于实际画面中头发被耳朵挡住、耳根又被脸缘遮住的部位。`behind`、`faceClips`、`stick`、`adjustments` 的语法见主指南。以下字段相互独立，名称、区域和幅度都要据当前素材确定。

```json
{
  "behind":[["耳后发","右耳"],["右耳","脸底"]],
  "details":[{"source":"脸底::脸底","name":"鼻影","role":"nose","bone":"鼻控制","box":[182,210,217,245],"feather":4,"fill":"rows"}],
  "covers":[{"source":"头皮::头皮","after":"脸线","before":"刘海","box":[90,25,146,49],"feather":4}],
  "borrow":[{"source":"右耳::右耳","name":"另一侧耳","role":"earL","before":"脸底","bone":"头","rect":[90,157,150,225],"mirror":true}],
  "earContacts":[{"face":"脸底","ear":"另一侧耳","exposure":[-8,null,24],"offsetY":[0,null,-4],"inset":4}]
}
```

| 项目 | 坐标与边界 |
|---|---|
| `details` | 用**源贴图像素**整数框从静态不透明脸底取一处小阴影。`fill` 选水平两侧插值 `rows`、垂直 `columns` 或 RGB 数组。仅在补片完全不透明处补底，验证贴回原位零色差。需保证边缘是干净肤色。若有独立位移数据，用新槽名加入 `materials`，否则随分组。 |
| `covers` | 用**源贴图像素**的 `box` 或按顺序的凸 `polygon`，`feather` 可逐边设置。仅复用不透明像素，沿用源 UV、权重、网格和变形轨。放在 `after` 之后、`before` 之前。全程看盖片边缘。 |
| `borrow` | 用**标注截图像素**指定新层的 `rect` 或左上、右上、右下、左下 `quad`。复用完整原图，默认水平镜像，可指定 `mirror=false`。适合少量露出的耳、耳饰和眼尾。源层有独立权重或运动时，新补面需要另设跟随。 |
| `earContacts` | 从实际脸底和耳朵的透明度边界采样，限制露出与重叠。`companions` 列出同组耳饰。`exposure`、`offsetY` 用**截图像素**按 456 或 123456789 给值，中心填 null。正露出向外，负露出藏在脸后。`inset` 和 `maxShift` 控制最小重叠和位移上限。仍要看实渲中的前后遮挡。 |

裁剪、动态槽序、换肤、原变形或绑定冲突时，先在副本处理。不能用空白图片充当补面。需要新的笔触时，优先按已有原图和授权调用可用的生图能力局部补画。汇报中列清借图、镜像、补底、手绘或生成的部分。

## 5. 从同一份测量编译并回读

```text
python scripts/spine_nine.py build "工作/plan.json" --marks "输入/marks.json" --measurements "工作/测量" --require-reference --spine --qa motion --out "工作/检查"
python scripts/spine_nine.py verify "工作/检查"
```

1. 第一次可先 `--qa nine`。正式回读查看 `reference.png`、`contact.png` 和 `checks.json`。每对左图独立参考，右图实际控制器渲染。视频未到角落时，另看九格极限。标注缺项和遮挡要结合源图判断。不要对 AI 错认的发束追求逐像素一致。
2. `report.json` 应有 `pipeline.version=turn9-v2`、`solver=volume-v2` 和正确输入摘要。确认实际执行的分组、测量、局部曲面、补片和原控制骨。`meshReview.roots` 给出相交部位和相对滑动，`pitch` 检查末段行程，`compression` 检查沿边和中轴的采样间面积。未命中透明度或没有重叠样本时要另看实渲。
3. `--qa motion` 另测 200 帧 Turn、四边和可用的待机叠加。检查大帧差前后、闭眼、四角和反向拖动。`originalTimelines` 仅核对序列化，仍要看原待机和叠加效果。手工拖拽修改九帧与交付方式见[主指南第 5 节](nine-axis.md)。
4. 如果眼鼻点已贴近，发根、帽檐或下颌仍不对，回到分层与边缘观测。若结构校验通过但画面错位，优先看素材缺面、裁剪、父骨、绘制顺序和原有动态约束。保留同一个求形入口，记录计划修改与检查结果。不要把一次回读通过当成成品验收。
