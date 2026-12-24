export interface Point2D {
  x: number;
  y: number;
}

/**
 * Largest-Triangle-Three-Buckets (LTTB) downsampler keeping React/ECharts
 * memory strictly bounded during 24h–168h+ continuous training runs.
 */
export function lttbDownsample(data: Point2D[], threshold: number): Point2D[] {
  const n = data.length;
  if (threshold >= n || threshold <= 0) return data;
  if (threshold <= 2) return n >= 2 ? [data[0], data[n - 1]] : [...data];

  const sampled: Point2D[] = [data[0]];
  const bucketSize = (n - 2) / (threshold - 2);
  let a = 0;

  for (let i = 0; i < threshold - 2; i++) {
    const avgRangeStart = Math.floor((i + 1) * bucketSize) + 1;
    const avgRangeEnd = Math.min(Math.floor((i + 2) * bucketSize) + 1, n);
    let avgX = 0;
    let avgY = 0;
    const avgLen = Math.max(1, avgRangeEnd - avgRangeStart);
    for (let j = avgRangeStart; j < avgRangeEnd; j++) {
      avgX += data[j].x;
      avgY += data[j].y;
    }
    avgX /= avgLen;
    avgY /= avgLen;

    const rangeOffs = Math.floor(i * bucketSize) + 1;
    const rangeTo = Math.min(Math.floor((i + 1) * bucketSize) + 1, n);
    const pointA = data[a];
    let maxArea = -1;
    let nextA = rangeOffs;

    for (let j = rangeOffs; j < rangeTo; j++) {
      const area =
        Math.abs(
          (pointA.x - avgX) * (data[j].y - pointA.y) -
            (pointA.x - data[j].x) * (avgY - pointA.y)
        ) * 0.5;
      if (area > maxArea) {
        maxArea = area;
        nextA = j;
      }
    }
    sampled.push(data[nextA]);
    a = nextA;
  }

  sampled.push(data[n - 1]);
  return sampled;
}
