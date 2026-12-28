# Spine 4.3 JSON 与 CLI 技术备忘

## 1. CLI

```powershell
$sp = if ($env:SPINE_EXE) { $env:SPINE_EXE } else { (Get-Command Spine.com -ErrorAction Stop).Source }
& $sp -i 'x.spine'                               # 信息：骨架名/尺寸/骨/槽/动画/dopesheet fps
& $sp -i 'x.spine' -o 'outdir' -e json           # 导出 JSON（文件名=骨架名，常为中文）
& $sp -i 'x.json' -o 'new.spine' -r '骨架名'      # JSON 导入成 .spine（目标已存在会合并，务必先判断不存在）
& $sp -i 'x.spine' -e 'render.export.json'       # 按导出配置渲染 PNG 序列
```

- 输出中有 `Complete.` 才算成功；失败看 `Cause:` 行。
- 中文文件名在 Python 里用 glob 再复制成 ASCII 名；PowerShell 跑 Python 前设 `$env:PYTHONIOENCODING='utf-8'`。
- 导出配置（export-png）关键字段：`skeleton`、`animationType: single`、`animation`、`scale`（百分比）、`cropX/cropY/cropWidth/cropHeight`（骨架世界坐标）、`rangeStart/rangeEnd`、`background: null`（透明）、`fps`、`output`（前缀路径）、`renderBones: false`。完整模板见 `scripts/spine_render.py`。

## 2. 骨骼

```json
{"name": "eye_R_up", "parent": "face_root", "x": 0, "y": 0, "rotation": 0,
 "scaleX": 3, "scaleY": 3, "color": "00d8ffff", "icon": "circle"}
```

- `icon` 可用：`circle`、`square`、`star`、`diamond`、`arrows`、`ik`（`cross/point/dot` 会被丢弃）。
- **零长度控制骨不写 `length`。缩放过的骨不要再挂子骨（子骨会被一起缩放）。**
- **显示样式与驱动逻辑分开**：脸部正反控制骨等需要频繁拖拽的操作骨，可以使用普通骨骼样式、明确长度和区分颜色，放在人物外侧，便于选取。不必用大圆点或大菱形代替骨骼；不要把仅用于操作的图标缩放误传给网格或子骨。

## 3. 网格附件

```json
{"type": "mesh", "uvs": [...], "triangles": [...], "hull": N, "edges": [...],
 "vertices": [骨数, 骨索引, 局部x, 局部y, 权重, 骨索引, ...], "width": W, "height": H}
```

- **加权顶点里各骨必须按骨索引升序**，否则导入报 `[aioob] Index -2 out of bounds`。
- 局部坐标 = 顶点世界坐标换算到该骨的局部坐标（含骨的世界旋转和缩放）。
- 规则网格：边界顶点按顺时针排在前面（`hull` = 边界顶点数），`edges` 写边界环。
- 槽位的 `bone` 设为主权重骨。

### 3.1 region 转 mesh 时

- region 附件的 `x/y` 是相对所属骨骼的局部坐标，**不能直接当世界坐标**。先应用图片自身旋转，再经过所属骨骼的世界变换；转换后先比对 setup 图片位置，再做动画。
- 加权顶点先写影响骨数量，再写 `(骨索引, 局部x, 局部y, 权重)`；不要把顶点位置误当骨索引。
- 边界顶点排在内部顶点之前；edges 使用 UV 数组索引。格式错误时 CLI 可能导入成功但丢内部边线，必须看警告并重开导出核对。
- 不必为了转面强行造规则矩形网。默认网格够用就用，不够再按脸/身体的结构补点。

## 4. 约束

新绑人物腿部先读 [辅助骨跟随与独立膝盖控制](leg-ik.md)。下例为千夏单腿的 `constraints` 数组，骨名换成指南里的名称，补全了部分默认字段。换角色时按本侧重算弯曲方向和匹配偏移，尤其不要照搬 `rotation / x / y`。混合从约 0.8 试起，只调膝目标的变换约束。

```json
[
  {"type":"ik","name":"ik_aux_L","bones":["aux1_L","aux2_L"],"target":"ankle_L","bendPositive":true},
  {
    "type":"transform","name":"knee_follow_L","source":"aux2_L","bones":["knee_L"],
    "rotation":44.20555,"x":405.0944,"y":466.1486,
    "properties":{
      "rotate":{"to":{"rotate":{"max":100}}},
      "x":{"to":{"x":{"max":100}}},
      "y":{"to":{"y":{"max":100}}},
      "scaleX":{"offset":1,"to":{"scaleX":{"offset":1,"max":2}}},
      "scaleY":{"offset":1,"to":{"scaleY":{"offset":1,"max":2}}},
      "shearY":{"to":{"shearY":{"max":100}}}
    },
    "mixRotate":0.7198,"mixX":0.7198,"mixY":0.7198,
    "mixScaleX":0.7198,"mixScaleY":0.7198,"mixShearY":0.7198
  },
  {"type":"ik","name":"ik_thigh_L","bones":["thigh_L"],"target":"knee_L","compress":true,"stretch":true},
  {"type":"ik","name":"ik_shin_L","bones":["shin_L"],"target":"ankle_L","compress":true,"stretch":true},
  {"type":"ik","name":"ik_foot_L","bones":["foot_L"],"target":"toe_L"}
]
```

变换约束（face_down 反向跟随 face_up，两骨同父）：
```json
{"type": "transform", "name": "face_down", "source": "face_up", "bones": ["face_down"],
 "localSource": true, "localTarget": true, "additive": true,
 "properties": {"x": {"offset": 0, "to": {"x": {"scale": -1}}},
                "y": {"offset": 300, "to": {"y": {"scale": -1}}}},
 "mixX": 1, "mixY": 1}
```
- 上例反向跟随的 `offset` 填源骨 setup 的本地值，否则 setup 姿势就有位移。
- 不同父级之间用 local 变换约束会因坐标系不同出现方向错误（v4 鼻子不跟）。

裁剪附件（`type: clipping`, `end`, `vertexCount`, `vertices`）可导入，但用脚本做的"以身体为遮罩"在动画里没跟身体，未解决。

## 5. 动画曲线

- 关键帧 `{"time": 秒, "value": v, "curve": [cx1, cy1, cx2, cy2]}`，curve 是**绝对**时间/值的贝塞尔控制点；首帧 time=0 可省略。
- 循环正弦：在每个半周期峰谷放键（斜率 0），首尾按正弦值+斜率补键 → 接缝为 0。
- 眨眼：`f0` 开眼 → `f0+3` 闭 → `f0+4` 停 → `f0+8` 开，闭合段 ease-in、睁开段 ease-out。

## 6. 其他坑

- 导入大 PSD 时部分工具可能超出内存限制。优先使用已导入的工程，或用 Spine 自带的 PSD 导入。需要逐层裁图时安装 `psd-tools`，用 [trim_psd_layers.py](../scripts/trim_psd_layers.py) 的 `--start` 和 `--end` 分批处理。脚本按 PSD 顶层条目输出 PNG 和坐标清单，组内的图层会合成一张。需要分别运动的部位请在副本中拆到顶层，或换用支持保留子层的导入方式。裁图之后还需组装骨架。
- 脚本不要和标准库同名（`bisect.py` 会让 PIL 导入失败）。
- numpy 2.x 没有 `ndarray.ptp()`，用 `np.ptp(a)`。
- PIL 打开大图前设 `Image.MAX_IMAGE_PIXELS = None`。

## 7. 继承与约束（仪玄案例新增）

**关掉继承旋转**（让软链拖在后面）：

```json
{"name": "bird_44", "parent": "bird_23", "inherit": "noRotationOrReflection"}
```

- 可用值：`normal`、`onlyTranslation`、`noRotationOrReflection`、`noScale`、`noScaleOrReflection`。
- 用在：飞羽、尾羽、衣摆、流苏、长发末段的**链根**。主体转动时它们不硬跟，自然拖后。人工工程 `Yixuan.json` 大量使用。
- 注意：只给链根设一次，不要每节都设（否则整条链都不跟，会像固定在世界上）。

**变换约束：只跟位移、不跟旋转/缩放**（动物总骨跟手）：

```json
{"type": "transform", "name": "bird_follow", "source": "bird_perch", "bones": ["bird_root"],
 "properties": {"x": {"offset": 0, "to": {"x": {"scale": 1}}},
                "y": {"offset": 0, "to": {"y": {"scale": 1}}}},
 "mixX": 1, "mixY": 1}
```

- 只写 x/y 的映射、不写 rotation/scale，且不设 `mixRotate/mixScaleX`（缺省 0）= 只跟位移。
- 反向跟随用 `scale: -1` + `mix = -1`（转面反骨、鸟头转面都是这个写法）。
- 上述反向跟随的 `offset` 要填源骨 setup 的本地值，否则 setup 姿势就有位移。

**约束顺序**。Spine 4.3 导出数据按 `constraints` 数组的顺序求解。按依赖关系排列，相互依赖的约束不要按名字重排。人物腿部先算辅助双骨 IK，再由辅助骨 2 驱动膝盖目标，最后依次求解大腿、小腿和脚的单骨 IK。导入后回读确认。

## 8. 手 K 循环的数学（仪玄 v21）

- **键必须落在整数帧上**：`time = round(设计帧 × TS) / fps`，不要输出 3.63333s 这种时间。相邻键取整后撞到同一帧时丢弃后一个。
- 稀疏关键帧拟合正弦：每个周期在波峰、波谷各放一个键，**值取满幅、切线放平**，贝塞尔手柄取 `(f1-f0)/3`，误差 ≈ 1%。
- 公式（设计帧空间，`per` 为周期帧数）：

```python
val   = mid + amp*cos(2π(t-peak)/per)
slope = -amp*(2π/per)*sin(2π(t-peak)/per)     # 首尾补键用；峰谷处 slope=0
```

- 首尾两键必须同值同斜率，循环接缝才是 0。
- 误差大的骨（卷成钩的呆毛）加谐波：每周期 6 键，1~3 次谐波拟合。
- **整体减速后，错帧量要除回时间缩放**：`peak0 = 26 + shift/TS`、`tot = lc*P + extra/TS`，否则错帧被一起放大。
- 普通手调循环优先保留可编辑的峰谷和必要过渡键。逐帧烘焙会增加后续调整成本。

## 9. 从图层 alpha 求中线的正确做法（头发/布条建骨）

- 宽发束或弯曲发片的切片质心可能离开轮廓。沿透明度遮罩内部的中线布置骨骼。
- 正确流程：
  1. 读图层 alpha → 二值遮罩（降采样 3~4 倍即可）。
  2. 从发根最近像素做 BFS，得测地距离场；取最远点回溯得到**真实路径**。
  3. 对路径做平滑（滑动平均 k=3~4）。
  4. 按**曲率加权重采样**：转角大的地方点多（骨短），直的地方点少（骨长）。
- 大片头发（宽/扁的整片）不要用单条路径：用 `scipy` 距离变换做代价（路径偏向图形中间，不抄近道）+ Dijkstra 最短路求中轴，再按“子发丝的发根位置”切分组点。
- `scipy.sparse.csgraph.dijkstra` + `scipy.ndimage.distance_transform_edt` 够用；代价 `w = step * (Emax/(E+0.5))**2`。

## 10. 读别人的工程（参考/人工工程）时

- 4.2 与 4.3 的 JSON 结构基本兼容，`skeleton.spine` 字段会标明版本；直接用 `json.load` 读，不要用 CLI 转（省一步且不改文件）。
- 权重读法：mesh 的 `vertices` 是 `[骨数, (骨索引, 局部x, 局部y, 权重)...]` 循环；按顶点的局部坐标反算世界坐标后才能和画面上的位置对上。
- 估权重分布：把顶点按横/纵坐标分成 6 段，统计每段对各控制骨的平均权重，就能看出“中间多、边缘少”的梯度。
- **先看整体结构，再读数值**：骨架、头颈关系、腿部结构与 IK、约束顺序/坐标空间和网格分区都要看。不能把局部权重表或骨名单独当答案复刻到新工程。

### 10.1 转面贴合与范围

- 先做共同发根区、呆毛根部、发卡接触区等贴合点清单。贴合区共用相同 UP/DOWN；接触物调用被接触部位的同一权重函数，再沿发链/结构渐变。
- 不要按画面高度硬切前/后发权重。前发主要跟 UP、DOWN 接近 0；后发保留少量 DOWN 和明确净 UP，不能让整片正负抵消。
- 小数权重完全合法，不需要取整。参考工程中大量权重小于 1%。
- 轻微转面跟随整体呼吸：整体下压时脸低头，站起时脸抬头；X/Y 同步，不添加额外碎起伏。
- 权重只能平移/拉伸，不能替代真实旋转与遮挡变化；大幅转身需要换图或局部重绘。
