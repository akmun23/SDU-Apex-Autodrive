export const nav = [
  { id: 'home', group: 'Overview', label: 'Overview', icon: 'overview', path: '/' },
  { id: 'sim', group: 'Run', label: 'Simulator', icon: 'play', path: '/sim',
    quick: { title: 'Run a Unity batch trial', text: 'Drive laps in batchmode and record a bag.' } },
  { id: 'runs', group: 'Inspect', label: 'Runs', icon: 'activity', path: '/runs',
    quick: { title: 'Open a run', text: 'Inspect laps, telemetry and recorded bags.' } },
  { id: 'jobs', group: 'Bottom', label: 'Jobs', icon: 'jobs', path: '/jobs' },
];
