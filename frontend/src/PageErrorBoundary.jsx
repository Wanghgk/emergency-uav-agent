import React from 'react'

export default class PageErrorBoundary extends React.Component {
  state = { error: null, attempt: 0 }

  static getDerivedStateFromError(error) {
    return { error }
  }

  render() {
    if (this.state.error) return <main>
      <section className="panel page-error" role="alert">
        <h1>页面暂时无法显示</h1>
        <p>读取任务记录时出现异常。后台任务会继续运行，可以重试或通过上方导航切换页面。</p>
        <details><summary>错误详情</summary><pre>{this.state.error.message}</pre></details>
        <button type="button" onClick={() => this.setState(state => ({ error: null, attempt: state.attempt + 1 }))}>重新加载页面数据</button>
      </section>
    </main>
    return <React.Fragment key={this.state.attempt}>{this.props.children}</React.Fragment>
  }
}
