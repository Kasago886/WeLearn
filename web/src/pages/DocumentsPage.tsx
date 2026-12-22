import { useRef, useState } from 'react'
import { useLocation } from 'react-router-dom'

import { errorMessage } from '../api/client'
import { documentsApi } from '../api/endpoints'
import type { SubjectDocument } from '../api/types'
import { Banner, Spinner } from '../components/Banner'
import { formatDateTime } from '../components/labels'
import { useResource } from '../hooks/useResource'
import { useSubject } from './subjectContext'

const PARSER_LABELS: Record<string, string> = {
  local: '本地解析',
  deepseek: '接口解析',
  url: '网页收录',
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
}

/**
 * 主题资料页（FR-1001~FR-1003）。
 *
 * 上传/收录是耗时操作（本地解析完还要把文件留一份），因此按钮在请求期间禁用，
 * 一次只发一个文件；失败原因直接落在对应条目上，不弹全局提示——
 * 同一批上传里一个成功一个失败是很常见的情况。
 */
export function DocumentsPage() {
  const { subjectId } = useSubject()
  const location = useLocation()
  const routeNotice = (location.state as { notice?: string } | null)?.notice ?? null
  const { data, error, loading, reload } = useResource(() => documentsApi.list(subjectId), [subjectId])
  const [problem, setProblem] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(routeNotice)
  const [busy, setBusy] = useState(false)
  const [url, setUrl] = useState('')
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  if (loading && data === null) return <Spinner label="正在加载资料…" />
  if (error && data === null) return <Banner onRetry={reload}>{error}</Banner>

  const items: SubjectDocument[] = data?.items ?? []
  const limits = data?.limits

  async function uploadFiles(files: FileList | null): Promise<void> {
    if (files === null || files.length === 0) return
    setBusy(true)
    setProblem(null)
    setNotice(null)
    const failures: string[] = []
    for (const file of Array.from(files)) {
      try {
        await documentsApi.upload(subjectId, file)
      } catch (cause) {
        failures.push(`${file.name}：${errorMessage(cause)}`)
      }
    }
    if (fileInputRef.current) fileInputRef.current.value = ''
    if (failures.length > 0) setProblem(`有 ${failures.length} 个文件没传上：${failures.join('；')}`)
    reload()
    setBusy(false)
  }

  async function addUrl(): Promise<void> {
    const target = url.trim()
    if (!target || busy) return
    setBusy(true)
    setProblem(null)
    setNotice(null)
    try {
      const created = await documentsApi.addUrl(subjectId, target)
      setUrl('')
      setNotice(
        created.document.usable
          ? `已收录网页「${created.document.filename}」（约 ${created.document.char_count} 字）。`
          : `网页已收录，但没能抓到正文：${created.document.error ?? '未知原因'}`,
      )
      reload()
    } catch (cause) {
      setProblem(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }

  async function remove(document: SubjectDocument): Promise<void> {
    if (!window.confirm(`确定删除资料「${document.filename}」吗？删掉后它不再进入讲解。`)) return
    setBusy(true)
    setProblem(null)
    try {
      await documentsApi.remove(subjectId, document.id)
      reload()
    } catch (cause) {
      setProblem(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="stack">
      <div className="card">
        <h2>主题资料</h2>
        <p className="muted small">
          上传与这个主题相关的讲义、论文、笔记，讲解与路径规划会参考它们。纯文本、代码、PDF、DOCX、XLSX
          会优先在本机解析（不花接口的钱）；其他格式交给接口解析。也可以在下面贴一个网页地址直接收录。
        </p>
        {limits ? (
          <p className="muted small">
            已收录 {items.length}/{limits.max_documents} 份 · 单个文件上限 {formatBytes(limits.max_bytes)}
          </p>
        ) : null}

        {problem ? <Banner>{problem}</Banner> : null}
        {notice ? <Banner tone="notice">{notice}</Banner> : null}

        <div className="field">
          <label htmlFor="doc-files">上传文件</label>
          <div className="row-between">
            <input
              id="doc-files"
              ref={fileInputRef}
              type="file"
              multiple
              disabled={busy}
              onChange={(event) => void uploadFiles(event.target.files)}
            />
            <span className="muted small">{busy ? '正在处理…' : '可一次选多个'}</span>
          </div>
        </div>

        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault()
            void addUrl()
          }}
        >
          <input
            aria-label="网页地址"
            value={url}
            disabled={busy}
            placeholder="或者贴一个网页地址，例如 https://example.com/article"
            onChange={(event) => setUrl(event.target.value)}
          />
          <div className="composer-actions">
            <button type="submit" className="btn btn-primary" disabled={busy || !url.trim()}>
              收录网页
            </button>
          </div>
        </form>
      </div>

      <div className="card">
        <h2>已收资料（{items.length}）</h2>
        {items.length === 0 ? (
          <p className="muted">还没有资料。上面上传一份，讲解就会按它的内容来讲。</p>
        ) : (
          <ul className="doc-list">
            {items.map((document) => (
              <li key={document.id} className="doc-item">
                <div className="row-between">
                  <div>
                    <strong>
                      {document.url ? (
                        <a href={document.url} target="_blank" rel="noreferrer">
                          {document.filename}
                        </a>
                      ) : (
                        document.filename
                      )}
                    </strong>
                    <span className="muted small">
                      {' '}
                      · {PARSER_LABELS[document.parser] ?? document.parser} · {formatDateTime(document.created_at, '刚刚')}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    disabled={busy}
                    onClick={() => void remove(document)}
                  >
                    删除
                  </button>
                </div>
                <p className="small">
                  {document.usable ? (
                    <>可用于教学 · 约 {document.char_count} 字</>
                  ) : (
                    <span className="badge badge-warn">解析失败</span>
                  )}
                  {!document.usable && document.error ? (
                    <span className="muted"> {document.error}</span>
                  ) : null}
                </p>
                {document.preview ? (
                  <details>
                    <summary className="small muted">查看正文开头</summary>
                    <pre className="doc-preview">{document.preview}</pre>
                  </details>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
