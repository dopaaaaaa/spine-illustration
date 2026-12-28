# 独立造型评审与盲选

本页给制作端。用户可随时要求“审一下这张图”“对比两版”“做完后盲选并迭代”。单审、比较和改工程分开。制作助手不投票。需要委派时调用新的独立子代理，保留每次收到的真实答复。

## 选入口

- 单张或现成两版直接审。比较以同构图、同驱动、同裁切为前提。纯定帧可以盲选造型，不推断运动是否合格。只有一份时说明是独立单稿评审，不伪造对手。
- 新做九轴先只看原画和独立参考，按[看图方法](turn-review-art.md)记录两个可被推翻的关系，再看真实渲染。先连续转面，再看九个位置、四角过渡、回程和原姿态。先查单脸，再合发，再加前景和物理。用户不想改动时只给证据与修法。
- 需要修改时，按[预判、定位和局部试改](turn-review-run.md)走 `start → inspect → diagnose → iterate 或 pair`，对当前保留稿一次只试一个原因。试改素材用空导入对照排除重导误差。在新目录操作，避免再次叠加九轴。复杂重绑或重拟合走原构建流程再用 pair 对比。
- 初版或已有两版可从正式构建的工作目录直接取样。用 `--spine --qa motion` 的真实帧。选择最需要核对的格及其去回程，不能只挑明显有利的时刻。原点是 5，图上排 789、中排 456、下排 123。示例中的 W 替换为外部工作目录。

```text
python scripts/spine_review.py sample W/base --cell 6 --shot edge --frames 38 42 45 48 52 --out W/a.json
python scripts/spine_review.py sample W/other --cell 6 --shot edge --frames 38 42 45 48 52 --out W/b.json
python scripts/spine_review.py compare W/a.json W/b.json --reference W/target.png --crop .1 .15 .9 .85 --out W/blind
```

可以直接用 PNG/JPG 或对应 frames.json 替代 a.json、b.json。单稿省略第二个输入。正式 sample 带同镜头原位，比较时原位一致就显示为 REST。REST 是回读对照，不能代替原画。要核对独立来源时先将原图和目标按同一机位留白匹配，再用 --source W/original.png。没有独立原画时不能断言角色还原度。目标图要有原画或一致的原位帧才可使用。没有这两者时可直接比较两张图。没有可靠同姿态目标就省略 --reference。视角不匹配先重取，提前移除水印、文件名、候选编号、标注和任何暗示答案的字样。两版以上先选固定基线再逐对独立比较，保留分歧和未测对，不把随机轮次作为总排名。

## 只向独立会话发图

1. 制作端在本机执行 `python scripts/spine_review.py packet W/blind`。试改时改用 W/session。匿名图在 W/blind/public 或 W/session/round-NN/public。只允许对应阶段列出的文件。先验证 SHA-256，确认画面上也没有可识别的版本信息。两版的第一阶段只看全头和相邻动作，不能先发局部或诊断。单稿只需一阶段，可加同机位的其他姿态检查。
2. 用**从未参与本次任务的全新独立审图子代理**。在 Codex 中用 `multi_agent_v1__spawn_agent`，显式 `fork_context:false`，以结构化 `items` 发送。文本只取 packet 的固定 prompt，每张图片只送 data URL。不得把文件路径、文件夹、父对话、制作 Skill、角色历史、用户偏好、候选顺序、分数、红线、任务日志、改法或第一阶段答案拼进请求。不使用 resume、fork 旧会话或同一助手切换身份。评审禁止调用任何工具、查询项目、历史或记忆。能在平台禁用工具或限制目录时一并禁用。新会话隔离父对话，不能把提示词当作操作系统权限隔离。
3. 下面片段仅供主助手在有这些工具的宿主中执行。packet 是上一步 JSON 对象，publicDir 仅在制作端使用。先核对阶段和图名，再读出图像。不要把下面的代码发送给评审。

```javascript
const items = [{type: "text", text: packet.prompt}]
for (const name of packet.images) {
  const pic = await tools.view_image({path: publicDir + "/" + name})
  items.push({type: "image", image_url: pic.image_url})
}
const reviewer = await tools.multi_agent_v1__spawn_agent({fork_context: false, items})
```

4. 等独立答复，保存原始 JSON 和真实会话 ID。结果取回后关闭已完成的评审，释放名额。记录第一阶段后才取下一包。第二阶段必须再创建一个全新会话，只给当前 packet。脚本拒绝同一轮或同一试改历史内复用 ID。不要伪造 ID、替评审填写答案、循环重评直到满意或在投票前查 private、版本映射和 jury 页面。
5. 若平台不能新建隔离会话、无法只传图片、评审访问了项目或身份暴露，本轮独立评审无效。先解决原因或换全新会话与匿名包。仍不可用时说明“独立盲审未完成”，可做普通自检，不自动接纳改动。若用户要求硬隔离且平台无法强制禁用工具，必须如实说明。单张图不称为两版盲选。

## 核对评审会话

在 Codex 能读取本轮评审回执时，两个阶段都要用 `--from-thread`。在记录答复前，主助手只读刚创建的评审 ID，检查从第一轮到最后一轮都是这次任务。仅保留 ID、分页与完成状态、公开请求、动作类型及最终公开答复。不要向第二名评审发送上一人的任何内容。下面的 trace 只存到制作端，不能放进 public。宿主接口不同可按同等字段转换，不能删掉额外轮次、消息或任何工具事件。

```javascript
const res = await tools.mcp__codex_app__read_thread({
  threadId: reviewer.agent_id, turnLimit: 2, itemLimit: 100,
  maxOutputCharsPerItem: 19000, includeOutputs: false
})
const d = res.structuredContent ?? JSON.parse(res.content[0].text)
const trace = {
  thread: {id: d.thread.id}, page: d.page,
  turns: d.turns.map(t => ({
    status: t.status, error: !!t.error,
    itemCursor: t.itemCursor, hasMoreItems: t.hasMoreItems,
    items: t.items.map(v => {
      if (v.type === "userMessage") return {
        type: v.type, content: v.content.map(c => c.type === "text"
          ? {type: c.type, text: c.text} : {type: c.type})
      }
      if (v.type === "agentMessage") return {type: v.type, phase: v.phase, text: v.text}
      return {type: v.type}
    })
  }))
}
```

每阶段分别把 trace 保存成 UTF-8 JSON。命令中的 ID1、ID2 替换为实际会话 ID。脚本核对 ID、完整单轮、无工具调用、问题逐字一致、图片数量一致，再从公开答复提取原始 JSON。会话接口不返回图片原始字节，因此发图前仍须检查 packet 所列摘要与顺序。此检查不证明系统级权限已隔离。若问题、工具调用或记录完整性检查失败，不能去掉参数重试。只有在宿主确实有独立评审但不提供回执接口时，才用每人原始答复文件省略 `--from-thread`。此时记录为 host_declared，注明“宿主未提供可核查的会话记录”，仅供人工参考，不能自动接纳试改。

```text
python scripts/spine_review.py record W/blind W/free.json --phase free --agent ID1 --from-thread
python scripts/spine_review.py packet W/blind
python scripts/spine_review.py record W/blind W/detail.json --phase detail --agent ID2 --from-thread
python scripts/spine_review.py conclude W/blind
```

单稿记录 free 后直接 conclude。成对比较允许 L、R、持平、都差或无法判断。先固定整体观察，再独立评局部、左右换位和同图对照。任何复测不一致或退步都标为不确定，不能按局部偏好定稿。若用户要多名评审，每人单独生成随机比较，互不看结果，全部记录完再揭晓。重点核对能复述的画面证据、冲突和漏项，不按多数票硬选。

## 试改如何保留或回退

试改把上述 W/blind 换成 W/session。制作端单独提供 `W/technical.json`，在 conclude 命令末尾加 `--checks W/technical.json`。记录示例如下。

```json
{"same_view":false,"technical":false,"continue":false,"reason":"填写同机位、同驱动、回读和保护部位的实际复核结果"}
```

布尔项只能据实填写。两份独立会话都通过核验、局部稳定胜出、整头胜出或持平、有邻帧、同图和换位复测通过、技术及保护项通过且没有退步，才允许 keep_local。否则 rollback，下一轮从保留稿开始。默认最多三轮，连续两次撤回停止叠改，改查遮挡、朝向、补图和参考冲突。直接比较不会改工程。真正交付前重开正常合成，复核中心、四角、连续转面、反向、其他方向、手/鸟和物理。没有测的范围和仍有的问题明确说明。剪辑对照只用于审图，用户只要工程时不交付过程文件。
