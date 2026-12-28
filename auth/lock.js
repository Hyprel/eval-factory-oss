// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * One change at a time, for rules Better Auth checks with a read followed by a separate write: "is there another
 * admin?" then "remove this one", or "are there no accounts yet?" then "create one". Two such requests at once would
 * both pass the check. A request that calls `take()` waits for the one before it, and holds the lock until its answer
 * is ready (`run` releases it, whatever happened), so its reads see everything earlier requests wrote.
 *
 * It is a Postgres advisory lock, so it also covers two copies of this server during a redeploy. It has a connection
 * of its own: waiting requests must never use up the pool that the request holding the lock still needs. When that
 * connection breaks, the lock is gone: the request then fails, and `guard` keeps it from writing anything more.
 */
import { AsyncLocalStorage } from "node:async_hooks";
import { APIError } from "better-auth/api";

/** Any fixed number no other part of the app uses as an advisory lock key. */
export const LOCK_KEY = 7_301_730_501;
const WAIT_MS = 10_000;
/** The options of the pool given to createLock: one connection. */
export const LOCK_POOL = { max: 1, connectionTimeoutMillis: WAIT_MS };
const BUSY = { code: "BUSY", message: "The server is busy. Try again in a moment." };
const busy = () => new APIError("SERVICE_UNAVAILABLE", BUSY);

export function createLock(pool) {
  const requests = new AsyncLocalStorage();

  /** Runs one request (`handle` answers a Response); a lock it takes ends with it. */
  async function run(handle) {
    const request = { client: null, lost: false, release: null };
    try {
      const response = await requests.run(request, handle);
      return request.lost ? Response.json(BUSY, { status: 503 }) : response;
    } finally {
      await request.release?.();
    }
  }

  const held = () => {
    const request = requests.getStore();
    return !!request?.client && !request.lost;
  };

  async function take() {
    const request = requests.getStore();
    if (!request) throw new Error("lock.take() outside lock.run()");
    if (request.lost) throw busy();
    if (request.client) return;
    let client;
    const onLost = (error) => {
      if (!request.lost) console.error(`voice-bench auth: the lock was lost during a request, which fails: ${error.message}`);
      request.lost = true;
    };
    try {
      client = await pool.connect();
      client.on("error", onLost); // the pool listens only while a connection is idle
      await client.query(`BEGIN; SET LOCAL lock_timeout = ${WAIT_MS}; SELECT pg_advisory_xact_lock(${LOCK_KEY})`);
    } catch (error) {
      client?.release(error); // closed, not reused: the listener goes with it
      console.error(`voice-bench auth: could not take the lock: ${error.message}`);
      throw busy();
    }
    request.client = client;
    request.release = async () => {
      try {
        await client.query("COMMIT");
        client.release();
        client.off("error", onLost);
      } catch (error) {
        client.release(error);
      }
    };
  }

  /** The pool Better Auth uses: a request that lost the lock gets no further connection, query or commit from it. */
  function guard(main) {
    return {
      connect: async () => {
        const request = requests.getStore();
        const check = () => {
          if (request?.lost) throw busy();
        };
        check();
        const client = await main.connect();
        return {
          query: async (...args) => {
            check();
            return client.query(...args);
          },
          // closed rather than reused: its transaction may still be open, as the rollback was refused too
          release: (error) => client.release(error || !!request?.lost),
        };
      },
      end: () => main.end(),
    };
  }

  return { run, take, held, guard };
}
