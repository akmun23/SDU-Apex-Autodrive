export const nav = [
  { id: 'home', group: 'Overview', label: 'Overview', icon: 'overview', path: '/' },
  { id: 'sim', group: 'Run', label: 'Simulator', icon: 'play', path: '/sim',
    quick: { title: 'Run a Unity batch trial', text: 'Drive laps in batchmode and record a bag.' } },
  { id: 'optimizer', group: 'Run', label: 'Optimizer', icon: 'sliders', path: '/optimizer',
    quick: { title: 'Start the raceline optimizer', text: 'Prepare a map route and run the offline search.' } },
  { id: 'runs', group: 'Inspect', label: 'Runs', icon: 'activity', path: '/runs',
    quick: { title: 'Open a run', text: 'Inspect laps, telemetry and recorded bags.' } },
  { id: 'maps', group: 'Inspect', label: 'Maps & lines', icon: 'map', path: '/maps',
    quick: { title: 'Inspect maps and racelines', text: 'Compare lines, corners and speed profiles.' } },
  { id: 'params', group: 'Inspect', label: 'Controller', icon: 'sliders', path: '/params',
    quick: { title: 'Tune controller parameters', text: 'Compare profiles and build MPC overlays.' } },
  { id: 'jobs', group: 'Bottom', label: 'Jobs', icon: 'jobs', path: '/jobs' },
];
