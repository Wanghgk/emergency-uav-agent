// NED metres from actual mission records. Missing positions are never treated as zero.
export function missionPrefix(run) {
  return run?.run_kind === 'bootstrap' || run?.profile === 'nearfield-bootstrap' || run?.data_split === 'exploration' ? '[自举] ' : ''
}

export function isNedPoint(point) {
  return Array.isArray(point) && point.length === 3 && point.every(Number.isFinite)
}

export function replayStart(mission, frames) {
  if (isNedPoint(mission?.start_ned_m)) return mission.start_ned_m
  return frames.find(frame => isNedPoint(frame.drone_position))?.drone_position ||
    Object.values(mission?.events?.find(event => event.type === 'fleet_ready')?.vehicles || {}).find(isNedPoint) || null
}

export function trackCenter({ snapshot, start, positions, step, latest, basemap }) {
  const recorded = latest || !positions[step] ?
    Object.values(snapshot?.positions || {}).find(isNedPoint) || positions.findLast(isNedPoint) : positions[step]
  // With no telemetry, only choose a map focal point; do not invent an aircraft pose.
  return [recorded, start].find(isNedPoint) ||
    [(basemap.north + basemap.south) / 2, (basemap.east + basemap.west) / 2]
}
