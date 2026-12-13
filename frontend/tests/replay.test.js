import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import { buildSync } from 'esbuild'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { missionPrefix, replayStart, trackCenter } from '../src/replayState.js'

const root = fileURLToPath(new URL('../', import.meta.url))
const cache = path.join(root, 'node_modules', '.cache')
mkdirSync(cache, { recursive: true })
const directory = mkdtempSync(path.join(cache, 'replay-test-'))
const bundle = path.join(directory, 'replay.cjs')
buildSync({ entryPoints: [path.join(root, 'src/ReplayApp.jsx')], outfile: bundle, bundle: true, platform: 'node', format: 'cjs', packages: 'external' })
const { Replay, FleetLive } = createRequire(import.meta.url)(bundle)
after(() => rmSync(directory, { recursive: true, force: true }))

const basemap = { width_px: 512, height_px: 512, north: 1300, south: 1000, east: 1400, west: 1100 }
const frame = {
  frame_id: 'a'.repeat(32), run_id: 'b'.repeat(32), timestamp: '2026-11-26T15:11:14Z',
  map_id: 'lopnur', task_id: 280, vehicle_name: 'Drone0', drone_position: [1090, 1258, -12],
  camera_intrinsics: { width: 640, height: 640 }, depth_camera_intrinsics: { width: 192, height: 192 },
}
const mission = {
  profile: 'nearfield-bootstrap', status: 'running', task: { map_name: 'lopnur', task_id: 280 },
  fleet: { Drone0: 'scout' }, alarm: { north: 1100, east: 1250, half_width: 35, expected_people: 1 },
  events: [{ type: 'observation', frame_id: frame.frame_id, timestamp: frame.timestamp, detections: [], inference_ms: 1183 }],
}

test('bootstrap labels precede the task name for both nearfield and coverage exploration', () => {
  assert.equal(missionPrefix({ run_kind: 'bootstrap' }), '[自举] ')
  assert.equal(missionPrefix({ profile: 'nearfield-bootstrap' }), '[自举] ')
  assert.equal(missionPrefix({ profile: 'fleet', data_split: 'exploration' }), '[自举] ')
  assert.equal(missionPrefix({ profile: 'fleet' }), '')
  assert.equal(missionPrefix(undefined), '')
})

test('nearfield first observation renders without a departure position', () => {
  const html = renderToStaticMarkup(React.createElement(Replay, { frames: [frame], mission, basemap }))
  assert.match(html, /较首帧高度变化/)
  assert.match(html, /0\.00/)
  assert.match(html, /原始画面|Drone0/)
  assert.doesNotMatch(html, /NaN|undefined/)
})

test('starting run with a cached basemap but no observation or telemetry renders', () => {
  const html = renderToStaticMarkup(React.createElement(FleetLive, { mission: { ...mission, status: 'starting' }, basemap }))
  assert.match(html, /正在启动 ESARBench/)
  assert.match(html, /等待机队回传位置/)
  assert.doesNotMatch(html, /NaN|undefined/)
})

test('ordinary fleet keeps its true departure elevation', () => {
  const html = renderToStaticMarkup(React.createElement(Replay, { frames: [frame], mission: { ...mission, profile: 'fleet', start_ned_m: [1000, 1200, 8] }, basemap }))
  assert.match(html, /较出发点高程/)
  assert.match(html, /20\.00/)
})

test('legacy observations render without a mission record', () => {
  const html = renderToStaticMarkup(React.createElement(Replay, { frames: [frame], basemap }))
  assert.match(html, /较首帧高度变化/)
  assert.doesNotMatch(html, /NaN|undefined/)
})

test('map focuses on real observations or map bounds without assuming NED origin', () => {
  assert.deepEqual(replayStart(mission, [frame]), frame.drone_position)
  assert.deepEqual(replayStart({ events: [{ type: 'fleet_ready', vehicles: { Drone0: [1, 2, -3] } }] }, []), [1, 2, -3])
  assert.equal(replayStart({}, []), null)
  assert.deepEqual(trackCenter({ positions: [frame.drone_position], latest: true, basemap }), frame.drone_position)
  assert.deepEqual(trackCenter({ positions: [], latest: true, basemap }), [1150, 1250])
})
