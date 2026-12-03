// A server restart mid-stream must not leave the cut-off assistant message open forever.
//
// The restart settles the stale tool parts but never the assistant message itself; it is only
// finished later, as a side effect of the next Step.Started. So when the resumed turn is stopped
// before it publishes a step (here: while its start snapshot is still being captured), the
// cut-off message stays open at idle.
import { describe, expect } from "bun:test"
import path from "path"
import { Context, Deferred, Effect, Exit, Layer, Scope, Stream } from "effect"
import { AI, LanguageModel, StreamEvent } from "@opencode/ai/effect"
import { OpenAIChat } from "@opencode/ai/internal/protocols"
import { TestLLM } from "@opencode/ai/testing"
import { Agent } from "@opencode/core/agent"
import { Database } from "@opencode/core/database/database"
import { AppNodeBuilder } from "@opencode/core/effect/app-node-builder"
import { LayerNodePlatform } from "@opencode/core/effect/app-node-platform"
import { Watcher } from "@opencode/core/filesystem/watcher"
import { LocationServiceMap } from "@opencode/core/location-service-map"
import { Model } from "@opencode/core/model"
import { Permission } from "@opencode/core/permission"
import { PersistentPty } from "@opencode/core/persistent-pty"
import { Provider } from "@opencode/core/provider"
import { AbsolutePath } from "@opencode/core/schema"
import { Session } from "@opencode/core/session"
import { SessionRestart } from "@opencode/core/session/execution/restart"
import { SessionRunnerModel } from "@opencode/core/session/runner/model"
import { Shell } from "@opencode/core/shell"
import { Snapshot } from "@opencode/core/snapshot"
import { Environment } from "@opencode/core/environment/index"
import { LayerNode } from "@opencode/util/effect/layer-node"
import { Global } from "@opencode/util/global"
import { fakeDaemon } from "./fixture/persistent-pty-daemon"
import { recordingEnvironmentLayer } from "./fixture/environment"
import { tempGlobalLayer } from "./fixture/global"
import { offlineModels } from "./fixture/models"
import { tmpdirScoped } from "./fixture/tmpdir"
import { testEffect } from "./lib/effect"
import { permissionLayer } from "./lib/permission"

const it = testEffect(tempGlobalLayer)

const model = SessionRunnerModel.node.replace(
  Layer.succeed(SessionRunnerModel.Service, {
    select: (session) => Effect.fail(new SessionRunnerModel.ModelNotSelectedError({ sessionID: session.id })),
    resolve: () =>
      Effect.succeed(
        SessionRunnerModel.resolved(LanguageModel.make({ id: "restart", provider: "test", route: OpenAIChat.route }), {
          capabilities: { tools: true, input: ["text"], output: ["text"] },
          cost: [],
          limit: { context: 200_000, output: 32_000 },
        }),
      ),
  }),
)

// A snapshot capture the second server can hold open, so the resumed step is stopped before its
// first output (and before its Step.Started).
const snapshot = (hold: () => Effect.Effect<Snapshot.ID | undefined>) =>
  Layer.succeed(
    Snapshot.Service,
    Snapshot.Service.of({
      transform: () => Effect.succeed({ dispose: Effect.void }),
      reload: () => Effect.void,
      capture: hold,
      files: () => Effect.succeed([]),
      diff: () => Effect.succeed([]),
      restore: () => Effect.void,
    }),
  )

const world = Effect.gen(function* () {
  const daemon = yield* fakeDaemon()
  const root = (yield* tmpdirScoped()).path
  const data = path.join(root, "data")
  const global = Global.layerWith({
    data,
    cache: path.join(root, "cache"),
    config: path.join(root, "config"),
    state: path.join(root, "state"),
    tmp: path.join(root, "tmp"),
    bin: path.join(root, "cache", "bin"),
    log: path.join(data, "log"),
    repos: path.join(data, "repos"),
  })
  const database = yield* Layer.build(Database.layer())
  const llm = yield* Layer.build(TestLLM.testLayer({ fallback: TestLLM.text("Done", "done") }))
  const project = (yield* tmpdirScoped()).path
  const spawns: import("effect/process").ChildProcess.Command[] = []
  const snapshotHold = yield* Deferred.make<void>()
  let holdSnapshots = false
  const server = (scope: Scope.Scope) =>
    Layer.buildWithScope(
      Layer.provide(
        AppNodeBuilder.build(
          LayerNode.group([
            PersistentPty.node,
            Shell.daemonNode,
            Session.node,
            LocationServiceMap.node,
            SessionRestart.node,
          ]),
          [
            Global.node.replace(global),
            Database.node.replace(Layer.succeedContext(database)),
            LayerNodePlatform.aiClient.replace(Layer.succeedContext(Context.pick(AI.Service)(llm))),
            PersistentPty.node.replace(PersistentPty.configured(daemon.options)),
            Environment.node.replace(recordingEnvironmentLayer(spawns)),
            Permission.node.replace(permissionLayer({ assert: () => Effect.void })),
            Watcher.node.replace(Watcher.configured({ enabled: false })),
            Snapshot.node.replace(
              snapshot(() =>
                holdSnapshots
                  ? Deferred.await(snapshotHold).pipe(Effect.as<Snapshot.ID | undefined>(undefined))
                  : Effect.undefined,
              ),
            ),
            offlineModels,
            model,
          ],
        ),
        Layer.succeed(SessionRestart.DurableTools, new Set<string>()),
      ),
      scope,
    )
  return {
    llm: Context.get(llm, TestLLM.Test),
    project,
    server,
    releaseSnapshots: () =>
      Effect.sync(() => void (holdSnapshots = false)).pipe(Effect.andThen(Deferred.succeed(snapshotHold, undefined))),
    holdSnapshots: () => Effect.sync(() => void (holdSnapshots = true)),
  }
})

const assistants = (sessions: Session.Interface, sessionID: Session.ID) =>
  sessions.context(sessionID).pipe(
    Effect.orDie,
    Effect.map((messages) =>
      messages.flatMap((message) =>
        message.type === "assistant" ? [{ id: message.id, completed: message.time.completed }] : [],
      ),
    ),
  )

const until = <E>(check: () => Effect.Effect<boolean, E>): Effect.Effect<void, E> =>
  Effect.suspend(check).pipe(
    Effect.flatMap((ok) => (ok ? Effect.void : Effect.sleep(5).pipe(Effect.andThen(until(check))))),
  )

describe("restart mid-stream", () => {
  it.live("closes the cut-off assistant when the resumed turn is stopped before its first step event", () =>
    Effect.gen(function* () {
      const { llm, project, server, holdSnapshots, releaseSnapshots } = yield* world
      yield* llm.serve((request) => {
        const body = JSON.stringify(request)
        if (body.includes("server restarted")) return Stream.never
        if (body.includes("alpha"))
          return TestLLM.hangAfter(
            StreamEvent.textStart({ id: "text-1" }),
            StreamEvent.textDelta({ id: "text-1", text: "Hel" }),
          )
        return TestLLM.text("Done", "done")
      })

      const first = yield* Scope.make()
      const one = yield* server(first)
      const sessions = Context.get(one, Session.Service)
      const session = yield* sessions.create({
        location: { directory: AbsolutePath.make(project) },
        agent: Agent.ID.make("build"),
        model: Model.Ref.make({ id: Model.ID.make("restart"), providerID: Provider.ID.make("test") }),
      })
      yield* sessions.prompt({ sessionID: session.id, text: "alpha" })
      yield* until(() => assistants(sessions, session.id).pipe(Effect.map((rows) => rows.length > 0)))
      expect(yield* assistants(sessions, session.id)).toMatchObject([{ completed: undefined }])

      // A graceful restart preserves the claim and leaves the cut-off message open for the next server.
      expect(yield* Context.get(one, PersistentPty.Service).handoff()).not.toBeNull()
      yield* Scope.close(first, Exit.void)
      expect(yield* assistants(sessions, session.id)).toMatchObject([{ completed: undefined }])

      const second = yield* Scope.make()
      yield* Effect.addFinalizer(() => Scope.close(second, Exit.void))
      yield* holdSnapshots()
      const two = yield* server(second)
      const resumed = Context.get(two, Session.Service)
      yield* Context.get(two, SessionRestart.Service).resumeSuspendedSessions
      // The resumed turn is in its step, waiting on the start snapshot before it can publish Step.Started.
      yield* until(() =>
        llm
          .requests()
          .pipe(
            Effect.map((requests) => requests.some((request) => JSON.stringify(request).includes("server restarted"))),
          ),
      )

      // The user stops the resumed turn before it produces anything for a new assistant message.
      yield* resumed.interrupt(session.id)
      yield* resumed.wait(session.id)
      yield* releaseSnapshots()

      const rows = yield* assistants(resumed, session.id)
      expect(rows.filter((row) => row.completed === undefined)).toEqual([])
    }),
  )
})
