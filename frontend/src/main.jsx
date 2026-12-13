import React from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router'
import App from './ReplayApp.jsx'
import BootstrapPage from './BootstrapPage.jsx'
import PageErrorBoundary from './PageErrorBoundary.jsx'
import './styles.css'

createRoot(document.getElementById('root')).render(<BrowserRouter>
  <nav className="app-nav" aria-label="主导航">
    <NavLink to="/" end>搜救任务与回放</NavLink>
    <NavLink to="/bootstrap">原语自举</NavLink>
  </nav>
  <Routes>
    <Route path="/" element={<PageErrorBoundary key="replay"><App /></PageErrorBoundary>} />
    <Route path="/bootstrap" element={<PageErrorBoundary key="bootstrap"><BootstrapPage /></PageErrorBoundary>} />
    <Route path="*" element={<main><h1>页面不存在</h1><NavLink to="/">返回任务页</NavLink></main>} />
  </Routes>
</BrowserRouter>)
