const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const html = fs.readFileSync(path.join(__dirname, "../web/settings.html"), "utf8");
const watcher = html.slice(html.indexOf("async function watchDesktopJob("), html.indexOf("function chatRender("));

test("progress reaches the terminal event after a disconnected poll", async () => {
  const messages = [];
  const states = [new Error("offline"), {state:"running", note:"第 75 屏"}, {state:"done", note:"找到标题"}];
  const context = {
    async api() {
      assert.ok(states.length);
      const state = states.shift();
      if (state instanceof Error) throw state;
      return state;
    },
    setTimeout(resolve) { resolve(); },
  };
  const watch = vm.runInNewContext(watcher + "\nwatchDesktopJob", context);
  await watch("example", message => messages.push(message));
  assert.match(messages[0], /重连/);
  assert.deepEqual(messages.slice(1), ["第 75 屏", "找到标题"]);
});
