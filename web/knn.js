// KNN prediction matching scikit-learn's StandardScaler + KNeighborsClassifier
// (uniform weights, Euclidean distance). Verified by tests/test_web_parity.py.

/**
 * @param {object} model  web/model.json: {features, classes, k, mean, scale, X, y}
 * @param {Record<string, number>} values  raw measurements keyed by feature name
 * @returns {{crop: string, votes: Array<{crop: string, count: number}>}}
 */
export function predict(model, values) {
  const x = model.features.map((f, i) => (values[f] - model.mean[i]) / model.scale[i]);

  const nearest = model.X
    .map((row, j) => ({ j, d: row.reduce((sum, v, i) => sum + (v - x[i]) ** 2, 0) }))
    .sort((a, b) => a.d - b.d || a.j - b.j)
    .slice(0, model.k);

  const counts = new Array(model.classes.length).fill(0);
  for (const { j } of nearest) counts[model.y[j]] += 1;

  // Ties go to the first class in sorted order, like numpy.argmax in sklearn.
  const best = counts.indexOf(Math.max(...counts));
  const votes = counts
    .map((count, c) => ({ crop: model.classes[c], count }))
    .filter((v) => v.count > 0)
    .sort((a, b) => b.count - a.count || a.crop.localeCompare(b.crop));
  return { crop: model.classes[best], votes };
}
