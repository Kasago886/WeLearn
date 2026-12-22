import { useState } from 'react'
import { Link } from 'react-router-dom'

import { errorMessage } from '../api/client'
import { settingsApi, subjectsApi, streamPaths } from '../api/endpoints'
import type {
  AnswerRecord,
  HintPayload,
  NodeDecision,
  OptionsPayload,
  SourceItemPayload,
  SourcesPayload,
  SseEvent,
  ToolUsePayload,
  VerdictPayload,
} from '../api/types'
import { Banner, Spinner, VerdictCard } from '../components/Banner'
import { AssistantText, Conversation, StreamingBubble, UserBubble } from '../components/Conversation'
import { Markdown } from '../components/Markdown'
import { NodeHistoryPanel } from '../components/NodeHistoryPanel'
import { NodeStateBadge } from '../components/StatusBadge'
import { useResource } from '../hooks/useResource'
import { useTurnStream } from '../hooks/useTurnStream'
import { useSubject } from './subjectContext'

const DIRECTION_LABELS: Record<string, string> = {
  simpler: '讲得更基础一些',
  example: '换一个例子',
  hint: '只给提示，别直接说答案',
}

const CHOICE_LABELS: Record<NodeDecision, string> = {
  reteach: '继续换角度重讲',
  show_answer: '查看参考答案',
  advance: '直接进入下一个节点',
}

const EMPTY_ANSWERS: AnswerRecord[] = []

/** 路径侧栏：节点目录 + 状态 + 当前节点高亮 + 整体进度（P6 布局的左栏）。 */
function PathSidebar({
  currentNodeId,
  historyNodeId,
  onSelectHistory,
}: {
  currentNodeId: string | null
  historyNodeId: string | null
  onSelectHistory: (nodeId: string) => void
}) {
  const { state } = useSubject()
  const nodes = state.path?.nodes ?? []
  const mastered = nodes.filter((node) => node.state === 'mastered').length
  const ratio = nodes.length > 0 ? mastered / nodes.length : 0

  return (
    <aside className="card card-tight">
      <h2 style={{ fontSize: '1rem' }}>学习路径</h2>
      <p className="muted small">
        已掌握 {mastered}/{nodes.length}
      </p>
      <div className="progress-bar" aria-label={`掌握度 ${Math.round(ratio * 100)}%`}>
        <span style={{ width: `${Math.round(ratio * 100)}%` }} />
      </div>
      <ol className="node-list" style={{ marginTop: 12 }}>
        {nodes.map((node) => (
          <li key={node.id} className={`node-item${node.id === currentNodeId ? ' current' : ''}`}>
            <div className="node-item-head">
              {/* 点标题看这个节点的历史：用户实测提出的缺口——学过的东西要找回来，只能靠记忆里翻 */}
              <button
                type="button"
                className="node-button small"
                aria-pressed={node.id === historyNodeId}
                title="查看这个节点的历史对话"
                onClick={() => onSelectHistory(node.id)}
              >
                {node.index}. {node.title}
              </button>
            </div>
            <NodeStateBadge state={node.state} />
            {node.attempts > 0 ? <span className="muted small"> 尝试 {node.attempts} 次</span> : null}
          </li>
        ))}
      </ol>
    </aside>
  )
}

/** 三选一（FR-408）：重试耗尽后必须由用户决定下一步，后端不会自动前进。 */
function OptionsCard({
  payload,
  disabled,
  onDecide,
}: {
  payload: OptionsPayload
  disabled: boolean
  onDecide: (decision: NodeDecision, direction?: string) => void
}) {
  const [direction, setDirection] = useState('simpler')
  const directions = payload.directions.length > 0 ? payload.directions : Object.keys(DIRECTION_LABELS)

  return (
    <div className="card">
      <h2>接下来怎么做？</h2>
      <p>{payload.message}</p>
      <div className="field" style={{ maxWidth: 320 }}>
        <label htmlFor="direction">重讲的方向</label>
        <select id="direction" value={direction} onChange={(event) => setDirection(event.target.value)}>
          {directions.map((item) => (
            <option key={item} value={item}>
              {DIRECTION_LABELS[item] ?? item}
            </option>
          ))}
        </select>
      </div>
      <div className="btn-row">
        {(payload.choices.length > 0 ? payload.choices : (['reteach', 'show_answer', 'advance'] as NodeDecision[])).map(
          (choice) => (
            <button
              key={choice}
              type="button"
              className={choice === 'advance' ? 'btn' : 'btn btn-primary'}
              disabled={disabled}
              onClick={() => onDecide(choice, choice === 'reteach' ? direction : undefined)}
            >
              {CHOICE_LABELS[choice] ?? choice}
            </button>
          ),
        )}
      </div>
    </div>
  )
}

export function TeachingPage() {
  const { subjectId, state, reloadState } = useSubject()
  const stream = useTurnStream()
  // 图与教学正文各自累计：共用一个流会让一张图把讲解覆盖掉
  const diagram = useTurnStream()
  // 联网查证同理：回答来自网页，不该混进教学正文
  const web = useTurnStream()
  const [verdict, setVerdict] = useState<VerdictPayload | null>(null)
  const [options, setOptions] = useState<OptionsPayload | null>(null)
  const [hint, setHint] = useState<HintPayload | null>(null)
  const [domainError, setDomainError] = useState<string | null>(null)
  const [pendingAnswer, setPendingAnswer] = useState<string | null>(null)
  const [answer, setAnswer] = useState('')
  const [question, setQuestion] = useState('')
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  const [historyNodeId, setHistoryNodeId] = useState<string | null>(null)
  const [showDiagram, setShowDiagram] = useState(false)
  const [diagramFocus, setDiagramFocus] = useState('')
  // 图是在哪个节点上生成的：换节点后旧图仍然留着（丢内容比多看一眼更糟），但必须标明出处
  const [diagramNodeId, setDiagramNodeId] = useState<string | null>(null)
  const [webOpen, setWebOpen] = useState(false)
  const [webQuery, setWebQuery] = useState('')
  const [webSources, setWebSources] = useState<SourceItemPayload[]>([])
  const [webError, setWebError] = useState<string | null>(null)
  // 标记网页回答是哪个节点上的：换节点后答案仍在，但同样要标明出处
  const [webNodeId, setWebNodeId] = useState<string | null>(null)
  // 本轮实际执行过的工具（FR-1009）：让用户看出"用了什么、是内置的还是哪个外部服务器"
  const [toolsUsed, setToolsUsed] = useState<ToolUsePayload[]>([])

  const { data, error, reload } = useResource(() => subjectsApi.teaching(subjectId), [subjectId])
  // 思维链是否展示由设置决定（FR-713）：写死成 true 会让"关闭展示"这个开关形同虚设
  const settings = useResource(() => settingsApi.get(), [])
  const showReasoning = settings.data?.settings.show_reasoning ?? false

  const session = data?.session ?? state.session
  const node = data?.node ?? state.node
  const pendingQuestion = session.pending_question
  const answers: AnswerRecord[] = data?.answers ?? EMPTY_ANSWERS
  const paused = session.state === 'paused'
  const completed = session.state === 'completed'
  const needsDecision = data?.needs_decision ?? state.needs_decision
  const lastAction = data?.last_action ?? null

  // 本地乐观气泡与服务端记录在渲染时对齐：服务端一旦有了这条作答就不再显示本地副本
  const showPendingAnswer =
    pendingAnswer !== null && !answers.some((record) => record.answer === pendingAnswer)

  function afterTurn(): void {
    reload()
    reloadState()
  }

  function handleEvent(event: SseEvent): void {
    if (event.type === 'error') {
      setDomainError(String(event.data.message ?? '这一步没能完成，请重试。'))
      return
    }
    if (event.type === 'verdict') {
      setVerdict(event.data as unknown as VerdictPayload)
      return
    }
    if (event.type === 'options') {
      setOptions(event.data as unknown as OptionsPayload)
      return
    }
    if (event.type === 'hint') {
      setHint(event.data as unknown as HintPayload)
      return
    }
    if (event.type === 'node_state') {
      setOptions(null)
      return
    }
    if (event.type === 'tool') {
      const payload = event.data as unknown as ToolUsePayload
      setToolsUsed((current) =>
        current.some((item) => item.name === payload.name) ? current : [...current, payload],
      )
    }
  }

  function start(): void {
    setDomainError(null)
    setVerdict(null)
    setOptions(null)
    setHint(null)
    setToolsUsed([])
    void stream.run(streamPaths.teachStart(subjectId), undefined, handleEvent).then(afterTurn)
  }

  function submit(text: string): void {
    if (anyStreaming) return
    setDomainError(null)
    setVerdict(null)
    setOptions(null)
    setHint(null)
    setToolsUsed([])
    setPendingAnswer(text)
    setAnswer('')
    void stream.run(streamPaths.teachAnswer(subjectId), { answer: text }, handleEvent).then(afterTurn)
  }

  /** 要提示：不传级别，让后端按连续失败次数自动选级（FR-407）。 */
  function requestHint(level?: number): void {
    if (anyStreaming) return
    setDomainError(null)
    setHint(null)
    setToolsUsed([])
    void stream
      .run(streamPaths.teachHint(subjectId), level ? { level } : {}, handleEvent)
      .then(afterTurn)
  }

  /** 穿插提问：回答后回到主线，不改变节点状态（FR-411）。 */
  function ask(): void {
    const text = question.trim()
    if (!text || anyStreaming) return
    setAsking(false)
    setQuestion('')
    setDomainError(null)
    setHint(null)
    setToolsUsed([])
    void stream.run(streamPaths.teachAsk(subjectId), { question: text }, handleEvent).then(afterTurn)
  }

  /** 要一张图（FR-418）：与穿插提问同属岔路，不改节点状态、不计入作答。 */
  function generateDiagram(): void {
    if (anyStreaming) return
    setShowDiagram(true)
    setDiagramNodeId(node?.id ?? null)
    setToolsUsed([])
    void diagram.run(streamPaths.teachDiagram(subjectId), { focus: diagramFocus.trim() })
  }

  function handleWebEvent(event: SseEvent): void {
    if (event.type === 'error') {
      setWebError(String(event.data.message ?? '这一步没能完成，请重试。'))
      return
    }
    if (event.type === 'sources') {
      setWebSources((event.data as unknown as SourcesPayload).items ?? [])
    }
  }

  /** 联网查证（FR-1004）：先搜索网页再作答。与穿插提问同属岔路，不改节点状态。 */
  function askWeb(): void {
    const text = webQuery.trim()
    if (!text || anyStreaming) return
    setWebOpen(true)
    setWebError(null)
    setWebSources([])
    setWebNodeId(node?.id ?? null)
    setWebQuery('')
    setToolsUsed([])
    void web.run(streamPaths.teachWeb(subjectId), { query: text }, handleWebEvent)
  }

  /** 重新生成上一条回复（FR-413）。 */
  function regenerate(): void {
    if (anyStreaming || !lastAction) return
    setDomainError(null)
    setVerdict(null)
    setOptions(null)
    setHint(null)
    setToolsUsed([])
    void stream.run(streamPaths.teachRegenerate(subjectId), undefined, handleEvent).then(afterTurn)
  }

  function decide(decision: NodeDecision, direction?: string): void {
    if (anyStreaming) return
    setDomainError(null)
    setOptions(null)
    setToolsUsed([])
    void stream
      .run(
        streamPaths.teachDecision(subjectId),
        direction ? { decision, direction } : { decision },
        handleEvent,
      )
      .then(afterTurn)
  }

  function act(action: Promise<unknown>): void {
    setBusy(true)
    setDomainError(null)
    void action
      .then(afterTurn)
      .catch((cause: unknown) => setDomainError(errorMessage(cause)))
      .finally(() => setBusy(false))
  }

  // 同样地：刷新数据时保留现有界面，避免把手里的流式内容换掉
  if (data === null) {
    return error !== null ? <Banner onRetry={reload}>{error}</Banner> : <Spinner label="正在加载教学页…" />
  }

  const generating = stream.streaming
  // 三条流写的都是同一段会话记忆：一次只让其中一个在跑，否则两轮增量会交错落库
  const anyStreaming = generating || diagram.streaming || web.streaming
  const canAnswer = (data?.can_answer ?? state.can_answer) && !anyStreaming && !paused

  // 判定卡片会被写进作答记录（刷新后仍在），因此一旦服务端已经有了这张卡，
  // 就不再单独浮一张同样内容的卡，否则同一份判定会显示两遍
  const verdictInHistory =
    verdict !== null &&
    answers.some(
      (record) =>
        record.verdict === verdict.verdict &&
        record.feedback === verdict.feedback &&
        record.missing_points.join('|') === verdict.missing_points.join('|'),
    )
  const showFloatingVerdict = verdict !== null && !verdictInHistory

  return (
    <div className="workspace">
      <PathSidebar
        currentNodeId={node?.id ?? null}
        historyNodeId={historyNodeId}
        onSelectHistory={(nodeId) => setHistoryNodeId((current) => (current === nodeId ? null : nodeId))}
      />

      <div className="stack">
        {error ? <Banner onRetry={reload}>{error}</Banner> : null}
        {domainError ? <Banner>{domainError}</Banner> : null}
        {stream.httpError ? <Banner>{stream.httpError}</Banner> : null}

        {historyNodeId !== null ? (
          <section className="card stack" aria-label="节点历史">
            <div className="row-between">
              <h2>
                节点历史：
                {(state.path?.nodes ?? []).find((item) => item.id === historyNodeId)?.title ?? '（节点已不存在）'}
              </h2>
              <div className="btn-row">
                <Link className="btn btn-sm" to={`/subjects/${subjectId}/archive`}>
                  在档案里查看
                </Link>
                <button type="button" className="btn btn-sm" onClick={() => setHistoryNodeId(null)}>
                  返回教学
                </button>
              </div>
            </div>
            {/* 历史与教学区展示的是同一条问答，同时出现会让人以为是两次作答 */}
            <p className="muted small">教学区已收起。关闭后可继续当前节点。</p>
            <NodeHistoryPanel subjectId={subjectId} nodeId={historyNodeId} />
          </section>
        ) : (
          <>
            {paused ? (
              <Banner tone="notice">
                学习已暂停，作答通道已关闭。
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={busy}
                  onClick={() => act(subjectsApi.resume(subjectId))}
                >
                  继续学习
                </button>
              </Banner>
            ) : null}
            {completed ? (
              <Banner tone="notice">本次学习的所有节点都已完成，可以回到主题列表开始新的主题。</Banner>
            ) : null}
            {data?.review ? (
              <Banner tone="notice">
                正在回顾上一节「{data.review.node_title}」：这道题属于回顾，不属于当前节点的检查点；
                答对就继续讲当前节点，答错会回到那一节补一遍。
              </Banner>
            ) : null}

            <div className="card">
              <div className="row-between">
                <h2>
                  {node ? `${data?.node_index ?? node.index}/${data?.node_total ?? state.path?.nodes.length ?? 1} · ${node.title}` : '当前节点'}
                  {node ? <NodeStateBadge state={node.state} /> : null}
                </h2>
                <div className="btn-row">
                  {paused ? (
                    <button type="button" className="btn btn-sm" disabled={busy} onClick={() => act(subjectsApi.resume(subjectId))}>
                      继续学习
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={busy || anyStreaming || completed}
                      onClick={() => act(subjectsApi.pause(subjectId))}
                    >
                      暂停
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busy || anyStreaming || node === null || completed}
                    onClick={() => {
                      if (window.confirm('确定跳过当前节点吗？它会记入薄弱点，之后可以复习补上。')) {
                        setVerdict(null)
                        setOptions(null)
                        setToolsUsed([])
                        void stream.run(streamPaths.teachSkip(subjectId), undefined, handleEvent).then(afterTurn)
                      }
                    }}
                  >
                    跳过本节点
                  </button>
                </div>
              </div>

              {node ? (
                <>
                  <p className="small muted">目标：{node.objective}</p>
                  {node.key_points.length > 0 ? (
                    <details open>
                      <summary>本节点要点</summary>
                      <ul className="small">
                        {node.key_points.map((point) => (
                          <li key={point}>{point}</li>
                        ))}
                      </ul>
                    </details>
                  ) : null}
                  {node.summary_note ? (
                    <details>
                      <summary>本节点小结</summary>
                      <Markdown text={node.summary_note} />
                    </details>
                  ) : null}
                </>
              ) : (
                <p className="muted">还没有进行中的节点，点击「开始学习」进入第一个节点。</p>
              )}
            </div>

            <div className="card">
              <Conversation>
                {answers.map((record) => (
                  <div key={record.id} style={{ display: 'contents' }}>
                    <AssistantText text={record.question} />
                    <UserBubble text={record.answer} />
                    <div className="row row-assistant">
                      <div style={{ maxWidth: '88%', width: '100%' }}>
                        <VerdictCard
                          payload={{
                            verdict: record.verdict,
                            confidence: record.confidence ?? 0,
                            feedback: record.feedback,
                            hit_points: record.hit_points,
                            missing_points: record.missing_points,
                          }}
                        />
                      </div>
                    </div>
                  </div>
                ))}

                {showPendingAnswer ? <UserBubble text={pendingAnswer ?? ''} /> : null}

                {pendingQuestion ? <AssistantText text={pendingQuestion} /> : null}

                {stream.streaming || stream.text ? (
                  <StreamingBubble
                    text={stream.text}
                    reasoning={stream.reasoning}
                    streaming={stream.streaming}
                    stopped={stream.stopped}
                    showReasoning={showReasoning}
                  />
                ) : null}
              </Conversation>

              {showFloatingVerdict ? (
                <div className="row row-assistant">
                  <div style={{ maxWidth: '88%', width: '100%' }}>
                    <VerdictCard payload={verdict} />
                  </div>
                </div>
              ) : null}

              {toolsUsed.length > 0 ? (
                <p className="node-state-notice" role="status" aria-label="本轮使用的工具">
                  本轮调用了工具：
                  {toolsUsed.map((item) => (
                    <span key={item.name} style={{ marginRight: 10 }}>
                      {item.source === 'mcp'
                        ? `外部工具「${item.server}」· ${item.tool}`
                        : `内置工具 · ${item.label}`}
                      {item.ok ? '' : '（失败）'}
                    </span>
                  ))}
                </p>
              ) : null}

              <form
                className="composer"
                onSubmit={(event) => {
                  event.preventDefault()
                  const text = answer.trim()
                  if (text && canAnswer) submit(text)
                }}
              >
                <textarea
                  aria-label="你的回答"
                  value={answer}
                  disabled={!canAnswer && !anyStreaming}
                  placeholder={
                    pendingQuestion
                      ? '写出你的理解，尽量讲清关键点'
                      : '点击「开始学习」让老师讲解并提出检查点问题'
                  }
                  onChange={(event) => setAnswer(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && !event.shiftKey) {
                      event.preventDefault()
                      event.currentTarget.form?.requestSubmit()
                    }
                  }}
                />
                <div className="composer-actions">
                  {generating ? (
                    <button type="button" className="btn" onClick={stream.stop}>
                      停止生成
                    </button>
                  ) : (
                    <button type="submit" className="btn btn-primary" disabled={!answer.trim() || !canAnswer}>
                      提交作答
                    </button>
                  )}
                  {!pendingQuestion && !anyStreaming && !completed && !paused ? (
                    <button type="button" className="btn" onClick={start}>
                      {session.node_taught ? '继续学习' : '开始学习'}
                    </button>
                  ) : null}
                </div>
              </form>

              {/* 教学动作条（FR-407 / FR-411 / FR-413） */}
              <div className="btn-row" style={{ marginTop: 8 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={anyStreaming || paused || completed || !pendingQuestion}
                  title="按你连续失败的次数自动决定提示深浅"
                  onClick={() => requestHint()}
                >
                  给点提示
                </button>
                <details className="inline-details">
                  <summary className="small muted">指定提示级别</summary>
                  <div className="btn-row" style={{ marginTop: 6 }}>
                    <button type="button" className="btn btn-sm" disabled={anyStreaming} onClick={() => requestHint(1)}>
                      1 方向性
                    </button>
                    <button type="button" className="btn btn-sm" disabled={anyStreaming} onClick={() => requestHint(2)}>
                      2 关键要素
                    </button>
                    <button type="button" className="btn btn-sm" disabled={anyStreaming} onClick={() => requestHint(3)}>
                      3 近似答案
                    </button>
                  </div>
                </details>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={anyStreaming || paused || completed}
                  onClick={() => setAsking((value) => !value)}
                >
                  {asking ? '收起提问' : '穿插提问'}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={anyStreaming || paused || completed || node === null}
                  title="把当前节点的关系画成时序图或流程图"
                  onClick={() => setShowDiagram((value) => !value)}
                >
                  {showDiagram ? '收起图' : '画一张图'}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={anyStreaming || paused || completed || node === null}
                  title="先搜索网页再回答；回答来自公开网页，不是教学材料"
                  onClick={() => setWebOpen((value) => !value)}
                >
                  {webOpen ? '收起查证' : '联网查证'}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={anyStreaming || lastAction === null}
                  title={lastAction === null ? '当前没有可重新生成的回复' : `上一步：${lastAction}`}
                  onClick={regenerate}
                >
                  重新生成上一条
                </button>
              </div>

              {asking ? (
                <form
                  className="composer"
                  onSubmit={(event) => {
                    event.preventDefault()
                    ask()
                  }}
                >
                  <textarea
                    aria-label="提问"
                    value={question}
                    placeholder="想问什么都可以，比如「这个和我学过的 XX 有什么区别」。答完会回到当前问题。"
                    onChange={(event) => setQuestion(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !event.shiftKey) {
                        event.preventDefault()
                        event.currentTarget.form?.requestSubmit()
                      }
                    }}
                  />
                  <div className="composer-actions">
                    <button type="submit" className="btn btn-primary" disabled={!question.trim() || anyStreaming}>
                      提问
                    </button>
                    <span className="muted small">不会计入作答</span>
                  </div>
                </form>
              ) : null}

              {hint ? (
                <p className="node-state-notice">
                  本轮给出的是 <strong>第 {hint.level} 级：{hint.label}</strong>
                  {hint.question ? ` · 问题没有变：${hint.question}` : ''}
                </p>
              ) : null}
            </div>

            {showDiagram ? (
              <section className="card" aria-label="节点关系图">
                <h2>把关系画成图</h2>
                <p className="muted small">
                  不确定要画什么就留空，由老师挑本节点最容易讲混的那处关系。涉及先后顺序、消息往来、
                  状态流转的内容才会画成图；纯定义与公式不画。
                </p>
                <form
                  className="composer"
                  onSubmit={(event) => {
                    event.preventDefault()
                    generateDiagram()
                  }}
                >
                  <input
                    aria-label="想画清楚的部分"
                    value={diagramFocus}
                    placeholder="想画清楚哪处关系？（可留空）"
                    disabled={diagram.streaming}
                    onChange={(event) => setDiagramFocus(event.target.value)}
                  />
                  <div className="composer-actions">
                    {diagram.streaming ? (
                      <button type="button" className="btn" onClick={diagram.stop}>
                        停止生成
                      </button>
                    ) : (
                      <button type="submit" className="btn btn-primary" disabled={anyStreaming}>
                        生成图
                      </button>
                    )}
                    <span className="muted small">不会计入作答</span>
                  </div>
                </form>
                {diagram.httpError ? <Banner>{diagram.httpError}</Banner> : null}
                {diagramNodeId !== null && diagramNodeId !== (node?.id ?? null) ? (
                  <p className="node-state-notice">
                    这张图是在节点「
                    {(state.path?.nodes ?? []).find((item) => item.id === diagramNodeId)?.title ?? '（已删除）'}
                    」上生成的，当前节点已换成「{node?.title ?? '（无）'}」。要画当前节点的关系，点一次「生成图」。
                  </p>
                ) : null}
                {diagram.text ? (
                  <div className="diagram-body">
                    <Markdown text={diagram.text} />
                  </div>
                ) : diagram.streaming ? null : (
                  <p className="muted small">还没有生成图。</p>
                )}
              </section>
            ) : null}

            {webOpen ? (
              <section className="card" aria-label="联网查证">
                <h2>联网查证</h2>
                <p className="muted small">
                  查证会用设置里选定的搜索来源（关闭 / DeepSeek / 自定义服务）。回答来自公开网页，
                  <strong>不是本节点的教学材料</strong>，也不计入作答。
                </p>
                <form
                  className="composer"
                  onSubmit={(event) => {
                    event.preventDefault()
                    askWeb()
                  }}
                >
                  <input
                    aria-label="想查证的问题"
                    value={webQuery}
                    disabled={web.streaming}
                    placeholder="例如：核函数在 sklearn 里的实现叫什么"
                    onChange={(event) => setWebQuery(event.target.value)}
                  />
                  <div className="composer-actions">
                    {web.streaming ? (
                      <button type="button" className="btn" onClick={web.stop}>
                        停止生成
                      </button>
                    ) : (
                      <button type="submit" className="btn btn-primary" disabled={anyStreaming || !webQuery.trim()}>
                        查证
                      </button>
                    )}
                  </div>
                </form>
                {webError ? <Banner>{webError}</Banner> : null}
                {web.httpError ? <Banner>{web.httpError}</Banner> : null}
                {webNodeId !== null && webNodeId !== (node?.id ?? null) ? (
                  <p className="node-state-notice">
                    这次查证是在节点「
                    {(state.path?.nodes ?? []).find((item) => item.id === webNodeId)?.title ?? '（已删除）'}
                    」上发起的，当前节点已换成「{node?.title ?? '（无）'}」。
                  </p>
                ) : null}
                {web.text ? (
                  <div className="diagram-body">
                    <Markdown text={web.text} />
                  </div>
                ) : web.streaming ? null : (
                  <p className="muted small">还没有结果。</p>
                )}
                {webSources.length > 0 ? (
                  <>
                    <p className="small muted" style={{ marginTop: 10 }}>
                      来源（与正文里的 [n] 对应）：
                    </p>
                    <ol className="sources-list">
                      {webSources.map((source) => (
                        <li key={source.url}>
                          <a href={source.url} target="_blank" rel="noreferrer">
                            {source.title}
                          </a>
                          {source.site_name ? <span className="muted small"> · {source.site_name}</span> : null}
                          <div className="muted small">{source.snippet}</div>
                          <div className="source-url">{source.url}</div>
                        </li>
                      ))}
                    </ol>
                  </>
                ) : null}
              </section>
            ) : null}

            {needsDecision && options === null && !anyStreaming ? (
              <OptionsCard
                payload={{
                  kind: 'exhausted',
                  choices: ['reteach', 'show_answer', 'advance'],
                  message: '这个节点已经尝试多次。你可以选择：继续换个角度重讲、查看参考答案，或直接进入下一个节点。',
                  directions: ['simpler', 'example', 'hint'],
                }}
                disabled={busy}
                onDecide={decide}
              />
            ) : null}

            {options !== null && !anyStreaming ? (
              <OptionsCard payload={options} disabled={busy} onDecide={decide} />
            ) : null}
          </>
        )}
      </div>
    </div>
  )
}
