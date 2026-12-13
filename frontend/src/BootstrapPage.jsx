import React, { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router'
import './bootstrap.css'

const labels = { aotai2800: '鳌太线', lopnur: '罗布泊', k2: 'K2 雪山' }
const environmentLabels = {forest: '森林 · 重点学习', open: '开阔地', rough: '复杂地形'}
const statuses = { starting: '正在初始化', running: '自举进行中', stopping: '本轮结束后停止', finished: '已结束', failed: '运行失败', detached: '服务已重启 · 进程未接管' }
const outcomes = { review_completed: '核实完成', review_incomplete: '核实未完成', reset_requested: '请求复位', running: '运行中', failed: '失败', interrupted: '已中断', completed: '完成', no_candidates: '无候选', no_usable_traces: '无有效轨迹' }
const reviewEndLabels = { review_time_budget: '达到单轮时长预算', model_call_budget: '达到模型调用预算', complete_history_exceeds_byte_budget: '达到累计通信预算', complete_request_exceeds_byte_budget: '完整请求超过单次大小预算', protocol_repair_budget_exhausted: '格式修正次数耗尽', disconnected: '连接中断', stopped: '已停止', repeated_decision: '重复相同指令且未取得进展', action_limit: '达到显式设置的动作次数限制' }
const identities = { pending: '身份待核实', confirmed_person: '已确认为人员', rejected_nonperson: '已排除', unknown: '身份未知' }
const primitiveLabels = { AIM_AND_CAPTURE: '调整视向并拍摄', MOVE_TO_VIEWPOINT: '水平换位并拍摄', CHANGE_ALTITUDE: '调整高度并拍摄', ORBIT_TARGET: '环绕目标并拍摄', SCAN_LOCAL_REGION: '扫描寻找目标', SET_FOV_AND_CAPTURE: '调整视场并拍摄', UPDATE_CANDIDATE: '更新核实结论', RESET: '恢复本轮初始状态', RESUME_SEARCH: '核实完成 · 自动收尾' }
const reasons = { wall_clock_budget: '已达到设定时长', model_call_budget: '已达到模型调用预算', user_stop_file: '已按要求停止', all_cases_independently_verified: '场景已通过独立验证', unrecoverable_initialization_failure: '场景初始化失败' }
const initialView = { azimuth: 45, elevation: 28, distance: 32, north: 0, east: 0, up: 0 }
const phaseLabels = {starting_scene:'正在启动或复位 UE 场景，尚未请求模型', sampling:'正在采样并测量新位置，尚未请求模型', acquiring_first_detection:'正在获取首检图像，尚未生成原语', reviewing:'正在核实；等待模型决策或原语执行', failed:'本轮执行失败，请查看下方原因', review_completed:'本轮核实已完成', review_incomplete:'本轮核实未完成，请查看运行日志', reset_requested:'模型已请求 RESET，等待恢复本轮首检状态', prepared:'首检验证完成，未调用模型'}
const clamp = (v, min, max) => Math.min(max, Math.max(min, v))
const clock = (value) => {
  const seconds = Math.max(0, Math.floor(value || 0))
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60].map(v => String(v).padStart(2, '0')).join(':')
}
async function api(url, options = {}) {
  const response = await fetch('/api/bootstrap' + url, options)
  const data = await response.json()
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '参数无效，请检查输入。')
  return data
}

function Observer({ session, ready, runId }) {
  const [view, setView] = useState(initialView)
  const [image, setImage] = useState(null)
  const [notice, setNotice] = useState('等待 UE 场景就绪')
  const currentView = useRef(view)
  const drag = useRef(null)
  useEffect(() => { currentView.current = view }, [view])
  useEffect(() => { setView(initialView) }, [runId])
  useEffect(() => {
    let cancelled = false, timer, objectUrl
    const controller = new AbortController()
    setImage(null)
    setNotice(ready ? '正在连接 UE 观察相机…' : '等待 UE 场景就绪；初始化结束前也可观看。')
    async function next() {
      const started = Date.now()
      try {
        const query = new URLSearchParams(currentView.current)
        const response = await fetch(`/api/bootstrap/sessions/${session}/observer?${query}`, { signal: controller.signal, cache: 'no-store' })
        if (!response.ok) throw new Error('画面暂不可用，等待场景就绪…')
        const blob = await response.blob()
        if (cancelled) return
        const previous = objectUrl
        objectUrl = URL.createObjectURL(blob)
        setImage(objectUrl)
        setNotice('')
        if (previous) URL.revokeObjectURL(previous)
      } catch (error) {
        if (!cancelled) setNotice(error.message)
      }
      if (!cancelled) timer = setTimeout(next, Math.max(100, 500 - (Date.now() - started)))
    }
    if (ready && session) next()
    return () => { cancelled = true; clearTimeout(timer); controller.abort(); if (objectUrl) URL.revokeObjectURL(objectUrl) }
  }, [session, ready, runId])
  const zoom = (factor) => setView(v => ({ ...v, distance: clamp(v.distance * factor, 3, 200) }))
  return <section className="panel observer-panel">
    <div className="panel-title"><h2>UE 自由观察</h2><span className={ready ? 'live-dot' : ''}>{ready ? 'LIVE · Drone0' : '等待场景'}</span></div>
    <div className="observer-screen" tabIndex={0} role="region" aria-label="UE 观察画面，方向键旋转，加减键缩放"
      onPointerDown={e => { if (!ready) return; e.currentTarget.setPointerCapture(e.pointerId); drag.current = { x: e.clientX, y: e.clientY } }}
      onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}
      onPointerMove={e => {
        if (!drag.current) return
        const dx = e.clientX - drag.current.x, dy = e.clientY - drag.current.y
        drag.current = { x: e.clientX, y: e.clientY }
        setView(v => e.shiftKey ? { ...v, east: clamp(v.east - dx * v.distance / 500, -250, 250), north: clamp(v.north + dy * v.distance / 500, -250, 250) } :
          { ...v, azimuth: ((v.azimuth - dx * .4 + 540) % 360) - 180, elevation: clamp(v.elevation + dy * .25, 5, 85) })
      }}
      onKeyDown={e => {
        if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-'].includes(e.key)) return
        e.preventDefault()
        if (['+', '='].includes(e.key)) zoom(.8)
        else if (e.key === '-') zoom(1.25)
        else setView(v => ({ ...v, azimuth: ((v.azimuth + (e.key === 'ArrowLeft' ? -8 : e.key === 'ArrowRight' ? 8 : 0) + 540) % 360) - 180,
          elevation: clamp(v.elevation + (e.key === 'ArrowUp' ? 5 : e.key === 'ArrowDown' ? -5 : 0), 5, 85) }))
      }}>
      {image ? <img src={image} alt="UE 实时外部相机：单无人机及周边场景" draggable={false} /> : <div className="observer-empty"><span className="observer-orbit">◎</span><strong>等待 UE 实时画面</strong><p>UE 就绪后即可观看采样、首检和原语执行</p></div>}
      {notice && <span className="observer-notice">{notice}</span>}
      {image && <div className="observer-hud"><span>独立外部相机 · NED 米</span><span>{view.distance.toFixed(0)} m · {view.elevation.toFixed(0)}°</span></div>}
    </div>
    <div className="observer-controls">
      <span>拖动旋转 · Shift + 拖动平移 · 方向键旋转</span>
      <div><button type="button" disabled={!ready} aria-label="放大" onClick={() => zoom(.8)}>＋</button>
        <button type="button" disabled={!ready} aria-label="缩小" onClick={() => zoom(1.25)}>－</button>
        <button type="button" disabled={!ready} onClick={() => setView(v => ({ ...v, up: clamp(v.up + 5, -100, 100) }))}>升高</button>
        <button type="button" disabled={!ready} onClick={() => setView(v => ({ ...v, up: clamp(v.up - 5, -100, 100) }))}>降低</button>
        <button type="button" disabled={!ready} onClick={() => setView(initialView)}>回到无人机</button></div>
    </div>
  </section>
}

export default function BootstrapPage() {
  const [params, setParams] = useSearchParams()
  const selected = params.get('session') || ''
  const [options, setOptions] = useState(null)
  const [scenes, setScenes] = useState([])
  const [minutes, setMinutes] = useState(360)
  const [budget, setBudget] = useState(240)
  const [apiService, setApiService] = useState('deepseek')
  const [models, setModels] = useState({})
  const [sessions, setSessions] = useState([])
  const [job, setJob] = useState(null)
  const [error, setError] = useState('')
  const [connectionError, setConnectionError] = useState('')
  const [pending, setPending] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    api('/options', { signal: controller.signal }).then(data => {
      setOptions(data); setScenes(data.scenes.filter(s => s.available).map(s => s.id))
    }).catch(e => { if (e.name !== 'AbortError') setError(e.message) })
    return () => controller.abort()
  }, [])
  useEffect(() => {
    let stopped = false, timer
    const controller = new AbortController()
    setJob(null)
    async function refresh() {
      try {
        const list = await api('/sessions', { signal: controller.signal })
        if (stopped) return
        setSessions(list)
        if (!selected && list.length) { setParams({ session: list[0].session }, { replace: true }); return }
        if (selected) {
          const result = await api('/sessions/' + encodeURIComponent(selected), { signal: controller.signal })
          if (!stopped) setJob(result)
        }
        if (!stopped) setConnectionError('')
      } catch (e) { if (!stopped) setConnectionError(e.message) }
      if (!stopped) timer = setTimeout(refresh, 1800)
    }
    refresh()
    return () => { stopped = true; clearTimeout(timer); controller.abort() }
  }, [selected, setParams])
  const active = sessions.some(s => ['starting', 'running', 'stopping'].includes(s.status)) || Boolean(job?.owned)
  const runningJob = sessions.find(s => ['starting', 'running', 'stopping'].includes(s.status)) || (job?.owned ? job : null)
  const shownScenes = runningJob?.scenes || scenes
  const apiServices = options?.api_services || []
  const configuredService = apiServices.find(s => s.id === apiService)
  const model = models[apiService] ?? configuredService?.default_model ?? ''
  const shownService = runningJob?.api_service || apiService
  const shownModel = runningJob?.model ?? model
  const canStart = configuredService?.available && model.trim() && options?.weights_ready && scenes.length > 0 && !active && !pending
  async function start(e) {
    e.preventDefault(); setPending(true); setError('')
    try {
      const result = await api('/sessions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scenes, duration_minutes: Number(minutes), max_model_calls: Number(budget), api_service: apiService, model: model.trim() }) })
      setJob(result); setSessions(previous => [result, ...previous]); setParams({ session: result.session })
    } catch (e) { setError(e.message) } finally { setPending(false) }
  }
  async function stop() {
    setPending(true); setError('')
    try { setJob(await api(`/sessions/${selected}/stop`, { method: 'POST' })) }
    catch (e) { setError(e.message) } finally { setPending(false) }
  }
  const currentName = job?.current ? labels[job.scenes.find(n => job.current.group_id.includes(n))] || `任务 ${job.current.task_id}` : '等待启动'
  const results = new Map((job?.results || []).map(r => [r.command_id, r]))
  const identity = [...(job?.results || [])].reverse().find(r => r.identity)?.identity || 'pending'
  return <main className="bootstrap-page">
    <div className="bootstrap-heading"><div><p className="eyebrow">PRIMITIVE EXPLORATION</p><h1>原语自举控制台</h1><p>从首次检测开始核实，在多个白天单人场景中积累任务经验与全局假设。</p></div>
      <span className={`bootstrap-status ${job?.owned ? 'is-live' : ''}`}>{statuses[job?.status] || '尚未启动'}{environmentLabels[job?.sampling_stratum] && ` · ${environmentLabels[job.sampling_stratum]}`}</span></div>
    <div className="bootstrap-layout">
      <aside className="bootstrap-sidebar">
        <section className="panel bootstrap-config"><div className="panel-title"><h2>启动自举</h2><span>1 架无人机</span></div>
          <form onSubmit={start}>
            <fieldset disabled={active || pending}>
              <legend>轮换场景</legend><p className="field-hint">全图分区随机布点，鳌太线优先学习森林；RESET 留在本场景，恢复本轮首检状态重试。</p>
              <div className="scene-options">{options?.scenes.map(scene => <label className={shownScenes.includes(scene.id) ? 'selected' : ''} key={scene.id}>
                <input type="checkbox" checked={shownScenes.includes(scene.id)} disabled={!scene.available} onChange={e => setScenes(v => e.target.checked ? [...v, scene.id] : v.filter(n => n !== scene.id))} />
                <span>{scene.name}<small>{scene.available ? '白天 · 全图分区' : '地图未安装'}</small></span><b>{shownScenes.includes(scene.id) ? String(shownScenes.indexOf(scene.id) + 1).padStart(2, '0') : '—'}</b>
              </label>) || <p>正在读取场景…</p>}</div>
              <label className="api-field">API 服务<select aria-label="API 服务" value={shownService} onChange={e => setApiService(e.target.value)}>{apiServices.map(service => <option key={service.id} value={service.id}>{service.name}{service.available ? '' : '（未配置密钥）'}</option>)}</select></label>
              <label className="api-field">模型 ID<input aria-label="模型 ID" type="text" required maxLength="200" value={shownModel} placeholder={shownService === 'openrouter' ? '提供商/模型名称' : 'deepseek-flash'} onChange={e => setModels(previous => ({ ...previous, [apiService]: e.target.value }))} /></label>
              <p className="field-hint">选择支持图片输入和 JSON 输出的模型。OpenRouter 使用其完整模型 ID；密钥由后端环境读取。</p>
              <label className="number-field">持续时间 <span><input type="number" min="1" max="1440" step="1" required value={runningJob?.duration_minutes ?? minutes} onChange={e => setMinutes(e.target.value)} /> 分钟</span></label>
              <div className="duration-presets">{[60, 180, 360, 720].map(n => <button type="button" className={(runningJob?.duration_minutes ?? Number(minutes)) === n ? 'chosen' : ''} key={n} onClick={() => setMinutes(n)}>{n / 60} 小时</button>)}</div>
              <label className="number-field">模型调用预算 <span><input type="number" min="1" max="10000" step="1" required value={runningJob?.max_model_calls ?? budget} onChange={e => setBudget(e.target.value)} /> 次</span></label>
            </fieldset>
            <p className="field-hint">达到时长或调用预算即结束。启动后通过所选 API 服务发送仿真图像与公开观测；不限制探索回合数。</p>
            {configuredService && !configuredService.available && <p className="bootstrap-warning">后端尚未加载 {configuredService.key_env}。</p>}
            {options && !options.weights_ready && <p className="bootstrap-warning">缺少本地检测模型。</p>}
            <button className="bootstrap-start" disabled={!canStart}>{pending ? '正在处理…' : active ? '自举正在运行' : '启动自举 →'}</button>
          </form>
        </section>
        <section className="panel bootstrap-session"><div className="panel-title"><h2>会话</h2><span>{sessions.length} 条记录</span></div>
          <select aria-label="自举会话" value={selected} onChange={e => setParams({ session: e.target.value })}><option value="">选择会话</option>{sessions.map(s => <option key={s.session} value={s.session}>{new Date(s.started_at * 1000).toLocaleString('zh-CN', { hour12: false })} · {statuses[s.status]}</option>)}</select>
          <dl><div><dt>当前场景</dt><dd>{currentName}</dd></div><div><dt>当前轮次</dt><dd>{job?.current?.episode || job?.current?.attempt || '—'}{job?.current?.reset_retry && ' · RESET 重试'}</dd></div><div><dt>单轮状态</dt><dd>{outcomes[job?.run_status] || job?.run_status || '—'}</dd></div></dl>
          {job?.session && <><p className="field-hint">{apiServices.find(s => s.id === (job.api_service || 'deepseek'))?.name || job.api_service || 'DeepSeek 官网'}{job.model && ` · ${job.model}`}</p><p className="session-id" title={job.session}>{job.session}</p></>}
          {job?.can_stop && <button className="pause-mission" type="button" disabled={pending} onClick={stop}>当前轮结束后停止</button>}
          {job?.status === 'stopping' && <p className="field-hint">已请求停止，等待当前核实完成并保存记忆。</p>}
          {job?.status === 'detached' && <p className="bootstrap-warning">该会话未被当前服务接管，请在原启动窗口检查进程。</p>}
          {job?.stop_reason && <p className="field-hint">{reasons[job.stop_reason] || job.stop_reason}</p>}
        </section>
      </aside>
      <div className="bootstrap-content">
        {(error || connectionError) && <p className="bootstrap-error" role="alert">{error || connectionError}</p>}
        <div className="metrics bootstrap-metrics"><div><span>已运行 / 计划</span><strong>{clock(job?.elapsed_seconds)}</strong><small>{job?.duration_minutes || minutes} 分钟</small></div>
          <div><span>探索回合</span><strong>{job?.episodes ?? job?.attempts ?? 0}</strong><small>已执行 {job?.attempts || 0} 次（含 RESET 重试）</small></div>
          <div><span>模型调用</span><strong>{job?.used_model_calls || 0} <small>/ {job?.max_model_calls || budget}</small></strong><small>决策次数，重试可能增加请求</small></div>
          <div><span>记忆草稿</span><strong>{job?.task_cards || 0} <small>任务</small> · {job?.global_hypotheses || 0} <small>全局</small></strong><small>待独立验证，未发布为正式记忆</small></div></div>
        <Observer session={selected} ready={Boolean(job?.observer_ready)} runId={job?.current?.run_id} />
        <div className="bootstrap-detail-grid">
          <section className="panel"><div className="panel-title"><h2>本轮原语</h2><span>{job?.commands?.length || 0} 条</span></div>
            <div className="primitive-feed">{job?.commands?.length ? job.commands.map((command, i) => <article key={command.command_id || i}>
              <span className="step-index">{String(i + 1).padStart(2, '0')}</span><div><strong title={command.action}>{primitiveLabels[command.action] || command.action}</strong><p>{command.reason || command.rationale || command.args?.reason || command.arguments?.reason || '根据当前证据执行'}</p>{command.args?.purpose && <small>{command.args.purpose === 'diagnostic' ? '辅助观察 · 不计入身份确认' : '确认取证'}</small>}</div><span>{results.get(command.command_id)?.status || '执行中'}</span>
            </article>) : <div className="bootstrap-placeholder"><p>{phaseLabels[job?.phase] || "等待大模型生成第一个原语"}</p>{job?.phase_error && <p role="alert">{job.phase_error}</p>}</div>}</div>
            {job?.run_status === 'review_incomplete' && job.review_end_reason && <p className="field-hint">本轮结束原因：{reviewEndLabels[job.review_end_reason] || job.review_end_reason}</p>}
          </section>
          <section className="panel"><div className="panel-title"><h2>机载核实帧</h2><span>{job?.frame_id ? identities[identity] || identity : '模型实际观测'}</span></div>
            {job?.frame_id ? <><img className="bootstrap-evidence" src={`/api/observations/${job.frame_id}/rgb`} alt="本轮最新机载核实图像" /><p className="field-hint" style={{padding: "0 15px"}}><a href={`/api/observations/${job.frame_id}/rgb`} target="_blank" rel="noreferrer">打开原图查看细节</a></p></> : <p className="bootstrap-placeholder">完成首检后显示真实观测</p>}
          </section>
        </div>
        <section className="panel"><div className="panel-title"><h2>场景轮换记录</h2><span>最近 60 轮</span></div><div className="bootstrap-table-wrap"><table className="bootstrap-table"><thead><tr><th>场景</th><th>轮次</th><th>状态</th><th>任务卡</th></tr></thead><tbody>{[...(job?.entries || [])].reverse().map(e => <tr key={e.run_id}><td>{labels[job.scenes.find(n => e.group_id.includes(n))] || e.task_id}</td><td>{e.episode || e.attempt}{e.reset_retry && " · 重试"}</td><td>{outcomes[e.status] || e.status}{e.error && <small title={e.error}> · {e.error}</small>}{e.status === 'review_incomplete' && e.review_outcome?.reason && <small> · {reviewEndLabels[e.review_outcome.reason] || e.review_outcome.reason}</small>}</td><td>{e.cards.length}</td></tr>)}{!job?.entries?.length && <tr><td colSpan="4">启动后自动按所选顺序轮换场景</td></tr>}</tbody></table></div></section>
        <details className="panel bootstrap-logs"><summary>运行日志</summary><pre>{job?.logs || '暂无日志'}</pre></details>
      </div>
    </div>
  </main>
}
