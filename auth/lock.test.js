// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A lock lost during a request, with a made-up connection. The real thing is in server.test.js. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { test } from "node:test";
import { createLock } from "./lock.js";

test("a request that loses the lock fails even when it ends well, and gets no more of the database", async () => {
  const connection = Object.assign(new EventEmitter(), { query: async () => {}, release: () => {} });
  const lock = createLock({ connect: async () => connection });
  const main = lock.guard({ connect: async () => ({ query: async () => "row", release: () => {} }) });
  const busy = (error) => error.body.code === "BUSY";
  const request = (lose) =>
    lock.run(async () => {
      await lock.take();
      const open = await main.connect();
      assert.equal(await open.query("select 1"), "row");
      if (lose) {
        connection.emit("error", new Error("gone"));
        assert.equal(lock.held(), false);
        await assert.rejects(open.query("commit"), busy);
        await assert.rejects(main.connect(), busy);
        await assert.rejects(lock.take(), busy);
      }
      return new Response("done");
    });
  assert.equal((await request(true)).status, 503);
  assert.equal((await request(false)).status, 200, "the next request is not affected");
});
