// Reads rows (JSON array of feature objects) from stdin, prints web/knn.js predictions as JSON.
import { readFileSync } from "node:fs";
import { predict } from "../web/knn.js";

const model = JSON.parse(readFileSync(new URL("../web/model.json", import.meta.url)));
const rows = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(rows.map((r) => predict(model, r).crop)));
