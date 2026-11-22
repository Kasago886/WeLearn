/**
 * Mermaid 图渲染（FR-418）。
 *
 * 三条约束决定了实现方式：
 *
 * 1. **按需加载**：mermaid 本身很大（含解析器与各图种的渲染器），用动态 import 单独切块，
 *    只有页面真的出现图时才下载，不拖慢首屏。
 * 2. **只认两种图**：模型输出不可全信，`sequenceDiagram` / `flowchart` 之外的图种
 *    （甘特、饼图、思维导图……）既不服务于这里的场景，边界也更大，直接拒绝并按源码展示。
 * 3. **等文本停止变化再渲染**：流式输出期间代码块每 60ms 变一次，而半截图代码必然解析失败。
 *    每次都试会白白跑几十次解析，因此消抖到停稳后再渲染。
 *
 * 安全性：`securityLevel: 'strict'` 让图内文本只当文本——写进 HTML 标签或事件也不会执行。
 * mermaid 抛出的解析异常一律捕获后降级成源码，不能让一段畸形图把整页渲染带崩。
 */

import { useEffect, useId, useState } from 'react'

type MermaidApi = (typeof import('mermaid'))['default']

type RenderState =
  | { kind: 'loading' }
  | { kind: 'ready'; svg: string }
  | { kind: 'failed' }

/** 只放行这两类：与提示词里给模型的说法保持一致。 */
const ALLOWED = /^\s*(sequenceDiagram|flowchart|graph)\b/

/** 文本停止变化多久后开始渲染。取 300ms：比流式合帧的 60ms 长一个量级，又不让人觉得卡。 */
const SETTLE_MS = 300

let loader: Promise<MermaidApi> | null = null
let renderSeq = 0

function loadMermaid(): Promise<MermaidApi> {
  loader ??= import('mermaid').then((module) => {
    const mermaid = module.default
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: 'base',
      fontFamily: "'Segoe UI', 'Microsoft YaHei', 'PingFang SC', sans-serif",
      themeVariables: {
        primaryColor: '#e8f0ff',
        primaryTextColor: '#1c2433',
        primaryBorderColor: '#2f6fed',
        lineColor: '#6b7688',
        secondaryColor: '#f8fafc',
        tertiaryColor: '#ffffff',
      },
    })
    return mermaid
  })
  return loader
}

export function MermaidDiagram({ source }: { source: string }) {
  const reactId = useId().replace(/[^a-zA-Z0-9]/g, '')
  const [state, setState] = useState<RenderState>({ kind: 'loading' })
  const code = source.trim()
  const allowed = ALLOWED.test(code)

  useEffect(() => {
    // 图种不在白名单里就不必解析：渲染期已经直接展示源码了
    if (!allowed) return
    let cancelled = false
    const timer = window.setTimeout(() => {
      renderSeq += 1
      loadMermaid()
        .then((mermaid) => mermaid.render(`mermaid-${reactId}-${renderSeq}`, code))
        .then((result) => {
          if (!cancelled) setState({ kind: 'ready', svg: result.svg })
        })
        .catch(() => {
          if (!cancelled) setState({ kind: 'failed' })
        })
    }, SETTLE_MS)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [allowed, code, reactId])

  if (!allowed || state.kind === 'failed') {
    return (
      <div className="mermaid-fallback">
        <p className="muted small">这张图没能渲染出来，下面是它的源码：</p>
        <pre>{source}</pre>
      </div>
    )
  }

  if (state.kind === 'ready') {
    // svg 由 mermaid 在 strict 模式下生成，图内文本不会被当成 HTML 执行
    return <div className="mermaid-figure" dangerouslySetInnerHTML={{ __html: state.svg }} />
  }

  return <div className="mermaid-figure muted small">正在渲染图…</div>
}
