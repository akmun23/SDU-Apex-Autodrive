export function syncCursor(charts) {
  const remove = charts.map((chart) => chart.onCursor((x) => {
    for (const sibling of charts) if (sibling !== chart) sibling.setCursor(x);
  }));
  return () => remove.forEach((unsubscribe) => unsubscribe());
}
