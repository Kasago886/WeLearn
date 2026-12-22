import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { errorMessage } from '../api/client'
import { assessmentApi, documentsApi, subjectsApi } from '../api/endpoints'
import { Banner } from '../components/Banner'

const DEPTH_OPTIONS = ['入门了解', '系统掌握', '深入原理']

/**
 * 新建主题（P2）。
 *
 * 「跳过测评」不是省略步骤，而是明确地按零基础处理（FR-205）：后端会落下"未测评"的痕迹，
 * 画像与路径都会带上这个前提。
 *
 * 资料（FR-1001）是可选的：主题建好后再逐份上传——上传要等解析，放在创建之前会让
 * "创建"按钮长时间没有反应，而解析失败时主题也已经建好了，不如先把人放进去再说。
 */
export function NewSubjectPage() {
  const navigate = useNavigate()
  const [title, setTitle] = useState('')
  const [goal, setGoal] = useState('')
  const [depth, setDepth] = useState('')
  const [background, setBackground] = useState('')
  const [files, setFiles] = useState<File[]>([])
  const [url, setUrl] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function create(): Promise<string | null> {
    setError(null)
    try {
      const created = await subjectsApi.create({
        title,
        goal: goal.trim() || null,
        depth: depth.trim() || null,
        background: background.trim() || null,
      })
      if (created.duplicate_title_hint) {
        // 同名不是错误（FR-107），继续流程，由主题页体现"已有同名"
        console.info('已存在同名主题，继续创建')
      }
      return created.subject.id
    } catch (cause) {
      setError(errorMessage(cause))
      return null
    }
  }

  /** 把选好的资料传到刚建好的主题上；返回失败原因列表（空表示都成功了）。 */
  async function attachTo(subjectId: string): Promise<string[]> {
    const failures: string[] = []
    for (const file of files) {
      try {
        const created = await documentsApi.upload(subjectId, file)
        if (!created.document.usable) {
          failures.push(`${file.name}：${created.document.error ?? '解析失败'}`)
        }
      } catch (cause) {
        failures.push(`${file.name}：${errorMessage(cause)}`)
      }
    }
    const target = url.trim()
    if (target) {
      try {
        const created = await documentsApi.addUrl(subjectId, target)
        if (!created.document.usable) {
          failures.push(`网页：${created.document.error ?? '没有抓到正文'}`)
        }
      } catch (cause) {
        failures.push(`网页：${errorMessage(cause)}`)
      }
    }
    return failures
  }

  async function submit(mode: 'assess' | 'path'): Promise<void> {
    if (busy || !title.trim()) return
    setBusy(true)
    setError(null)
    try {
      const id = await create()
      if (!id) return
      const failures = await attachTo(id)
      if (failures.length > 0) {
        // 主题已经建好了：直接把人带到资料页看哪份没成功，比留在原地再点一次创建要好
        navigate(`/subjects/${id}/documents`, {
          state: { notice: `主题已创建，但这些资料没能收录：${failures.join('；')}` },
        })
        return
      }
      if (mode === 'path') {
        try {
          await assessmentApi.skip(id)
        } catch (cause) {
          setError(errorMessage(cause))
          return
        }
        // 让路径页直接开始生成，省掉一次额外点击
        navigate(`/subjects/${id}/path`, { state: { generate: true } })
        return
      }
      navigate(`/subjects/${id}/assessment`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="stack" style={{ maxWidth: 720 }}>
      <div className="page-head">
        <div>
          <h1>新建学习主题</h1>
          <p className="muted">先给这个主题起个名字，其余都可以留空。</p>
        </div>
        <Link className="btn" to="/">
          返回列表
        </Link>
      </div>

      {error ? <Banner>{error}</Banner> : null}

      <form
        className="card"
        onSubmit={(event) => {
          event.preventDefault()
          void submit('assess')
        }}
      >
        <div className="field">
          <label htmlFor="title">概念名称（必填）</label>
          <input
            id="title"
            value={title}
            onChange={(event) => setTitle(event.target.value)}
            placeholder="例如：贝叶斯定理"
            required
          />
          <span className="hint">写具体概念比写大领域更好教，例如「贝叶斯定理」优于「概率论」。</span>
        </div>

        <div className="form-grid">
          <div className="field">
            <label htmlFor="goal">学习目标（选填）</label>
            <input
              id="goal"
              value={goal}
              onChange={(event) => setGoal(event.target.value)}
              placeholder="例如：能在面试里讲清楚"
            />
          </div>
          <div className="field">
            <label htmlFor="depth">期望深度（选填）</label>
            <input
              id="depth"
              value={depth}
              onChange={(event) => setDepth(event.target.value)}
              placeholder="例如：系统掌握"
              list="depth-options"
            />
            <datalist id="depth-options">
              {DEPTH_OPTIONS.map((option) => (
                <option key={option} value={option} />
              ))}
            </datalist>
          </div>
        </div>

        <div className="field">
          <label htmlFor="background">已有背景（选填）</label>
          <textarea
            id="background"
            value={background}
            onChange={(event) => setBackground(event.target.value)}
            placeholder="例如：学过基础概率，但说不清公式里的每一项"
          />
          <span className="hint">写得越具体，测评与讲解越贴合你的实际情况。</span>
        </div>

        <div className="field">
          <label htmlFor="new-subject-files">参考资料（选填）</label>
          <input
            id="new-subject-files"
            type="file"
            multiple
            disabled={busy}
            onChange={(event) => {
              setFiles(Array.from(event.target.files ?? []))
            }}
          />
          <span className="hint">
            讲义、论文、笔记都可以。纯文本、代码、PDF、DOCX、XLSX 优先在本机解析；建好主题后再传也行（「资料」页签）。
          </span>
          {files.length > 0 ? (
            <span className="hint">
              待上传 {files.length} 个：{files.map((item) => item.name).join('、')}
            </span>
          ) : null}
        </div>

        <div className="field">
          <label htmlFor="new-subject-url">参考网页（选填）</label>
          <input
            id="new-subject-url"
            value={url}
            disabled={busy}
            placeholder="例如 https://example.com/article（需要先在设置里开启网页搜索来源）"
            onChange={(event) => setUrl(event.target.value)}
          />
        </div>

        <div className="btn-row">
          <button type="submit" className="btn btn-primary" disabled={busy || !title.trim()}>
            {busy ? '创建中…' : '创建并开始知识基础确认'}
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy || !title.trim()}
            onClick={() => void submit('path')}
          >
            跳过测评，直接生成路径
          </button>
        </div>
      </form>
    </div>
  )
}
