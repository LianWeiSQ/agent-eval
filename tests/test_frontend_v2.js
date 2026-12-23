const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const appCode = fs.readFileSync(
  path.join(__dirname, "..", "agent_eval", "static", "app.js"),
  "utf8"
);

const context = {
  window: { addEventListener: () => {} },
  document: {
    documentElement: { setAttribute: () => {}, getAttribute: () => "light" },
    getElementById: () => ({ textContent: "", classList: { add: () => {}, remove: () => {}, toggle: () => {} } }),
    querySelectorAll: () => [],
  },
  localStorage: { getItem: () => "light", setItem: () => {} },
  fetch: async () => ({ ok: true, json: async () => ({ ok: true, data: {} }) }),
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  URLSearchParams,
};
vm.createContext(context);
vm.runInContext(appCode, context);

assert.equal(context.fmtPct(0.625), "62.5%");
assert.equal(context.fmtTokens(642595.2), "642.6k");
assert.equal(context.fmtTokens(1704414), "1.70M");
assert.ok(context.renderDiffHtml("+added line\n-removed line").includes("diff-line add"));
assert.ok(
  context.tierBadgeHtml({ tone: "success", label: "主力准入 · 高性价比", reason: "ok" }).includes("主力准入")
);
assert.ok(
  context
    .formatPluginTriggersInline({ dev: { ast_navigator: 4, output_loop_guard: 2 }, holdout: { ast_navigator: 5 } })
    .includes("ast_navigator×9")
);
assert.equal(typeof context.openAbMicroscopeExact, "function");
assert.equal(typeof context.openEvoLaunchDrawer, "function");
assert.equal(typeof context.decideEvoReview, "function");
assert.equal(typeof context.openPiSyncModal, "function");
assert.equal(typeof context.openHarnessExportModal, "function");
assert.ok(!appCode.toLowerCase().includes("mmlu"));
console.log("Agent-Eval 2.0 frontend unit assertions passed.");
