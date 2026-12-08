/**
 * localmotive-pi: connects pi to a localmotive gateway.
 *
 *  - registers the gateway's role models (coder, tools, review, worker, auto) as a provider
 *  - records every tool call to .localmotive/trace.jsonl (input for the script compiler)
 *  - shortens long tool output, keeping the full text on disk
 *  - lm_map: summarise or extract from many files in parallel, off the main context
 *  - lm_ask: hand a self-contained question to another role in a fresh context
 *  - guard rails: time limit on shell commands, repeated-call detector, tool and context budget
 *    with a written handoff note for the next session
 *  - registers compiled scripts from .localmotive/scripts/ as single tools
 *
 * Environment:
 *   LOCALMOTIVE_URL       gateway address (default http://127.0.0.1:8200)
 *   LOCALMOTIVE_API_KEY   gateway key, if it has one
 *   LOCALMOTIVE_CONTEXT   working context pi should assume (default 64000 tokens)
 *   LOCALMOTIVE_BASH_TIMEOUT  default time limit for shell commands, in seconds (default 180; 0 = none)
 *   LOCALMOTIVE_MAX_TOOL_CALLS  tool calls per session before a handoff is requested (default 120)
 *   LOCALMOTIVE_GUARDS    set to 0 to turn off the loop, budget and context guards
 *   LOCALMOTIVE_DIGEST    longest tool output passed to the model, in characters (default 6000; 0 = off)
 */
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "typebox";
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const URL_ = (process.env.LOCALMOTIVE_URL ?? "http://127.0.0.1:8200").replace(/\/+$/, "");
const KEY = process.env.LOCALMOTIVE_API_KEY ?? "";
const WORK_CONTEXT = Number(process.env.LOCALMOTIVE_CONTEXT ?? 64000);
const DIGEST = Number(process.env.LOCALMOTIVE_DIGEST ?? 6000);
const BASH_TIMEOUT = Number(process.env.LOCALMOTIVE_BASH_TIMEOUT ?? 180); // seconds; 0 = no default
const MAX_TOOL_CALLS = Number(process.env.LOCALMOTIVE_MAX_TOOL_CALLS ?? 120);
const GUARDS = process.env.LOCALMOTIVE_GUARDS !== "0"; // loop, budget and context guards
const FILE_LIMIT = 60_000; // characters of one file sent to lm_map / lm_ask

const headers = (): Record<string, string> => ({
  "Content-Type": "application/json",
  ...(KEY ? { Authorization: `Bearer ${KEY}` } : {}),
});

async function post(path: string, body: unknown, signal?: AbortSignal): Promise<any> {
  const r = await fetch(URL_ + path, { method: "POST", headers: headers(), body: JSON.stringify(body), signal });
  const text = await r.text();
  if (!r.ok) throw new Error(`localmotive ${path} returned ${r.status}: ${text.slice(0, 400)}`);
  return JSON.parse(text);
}

function dir(cwd: string, ...parts: string[]): string {
  const d = join(cwd, ".localmotive", ...parts);
  mkdirSync(d, { recursive: true });
  return d;
}

function textOf(content: any): string {
  if (!Array.isArray(content)) return "";
  return content.filter((c) => c?.type === "text").map((c) => c.text ?? "").join("\n");
}

function readForModel(cwd: string, path: string): string {
  const abs = resolve(cwd, path.replace(/^@/, ""));
  const text = readFileSync(abs, "utf8");
  return text.length > FILE_LIMIT ? text.slice(0, FILE_LIMIT) + "\n[file cut here]" : text;
}

function runScript(file: string, args: string[], cwd: string, signal?: AbortSignal) {
  return new Promise<{ code: number; out: string }>((done) => {
    const p = spawn("bash", [file, ...args], { cwd, signal });
    let out = "";
    p.stdout.on("data", (d) => (out += d));
    p.stderr.on("data", (d) => (out += d));
    p.on("error", (e) => done({ code: 127, out: out + String(e) }));
    p.on("close", (code) => done({ code: code ?? 1, out }));
  });
}

function tail(text: string, lines: number): string {
  const all = text.trimEnd().split("\n");
  return all.length <= lines ? all.join("\n") : `[${all.length - lines} earlier lines not shown]\n` + all.slice(-lines).join("\n");
}

export default async function (pi: ExtensionAPI) {
  // ---- provider: one model per gateway role ------------------------------------------------
  let models: Array<{ id: string; context_window?: number }> = [];
  try {
    const r = await fetch(URL_ + "/v1/models", { headers: headers(), signal: AbortSignal.timeout(3000) });
    models = ((await r.json()) as any).data ?? [];
  } catch {
    models = ["auto", "coder", "tools", "review", "worker"].map((id) => ({ id })); // gateway not up yet
  }
  pi.registerProvider("localmotive", {
    name: "localmotive",
    baseUrl: URL_ + "/v1",
    apiKey: KEY || "none",
    api: "openai-completions",
    compat: { supportsDeveloperRole: false, supportsReasoningEffort: false },
    models: models.map((m) => ({
      id: m.id,
      name: `localmotive ${m.id}`,
      reasoning: true,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      // A deliberately small working context: deep contexts are what make local models slow.
      contextWindow: m.context_window ? Math.min(m.context_window, WORK_CONTEXT) : WORK_CONTEXT,
      maxTokens: Number(process.env.LOCALMOTIVE_MAX_OUTPUT ?? 16384),
    })),
  } as any);

  // ---- recorder ----------------------------------------------------------------------------
  const session = `${Date.now().toString(36)}-${process.pid}`;
  const started = new Map<string, { t: number; args: any }>();
  let cutoffs = 0;
  const record = (cwd: string, row: Record<string, unknown>) => {
    try {
      appendFileSync(join(dir(cwd), "trace.jsonl"), JSON.stringify({ ts: Date.now(), session, ...row }) + "\n");
    } catch {
      /* recording must never break the agent */
    }
  };

  pi.on("tool_execution_start", async (e: any) => {
    started.set(e.toolCallId, { t: Date.now(), args: e.args });
  });

  pi.on("tool_execution_end", async (e: any, ctx) => {
    const s = started.get(e.toolCallId);
    started.delete(e.toolCallId);
    record(ctx.cwd, {
      type: "tool",
      tool: e.toolName,
      args: s?.args,
      ok: !e.isError,
      ms: s ? Date.now() - s.t : null,
      out_chars: textOf(e.result?.content).length,
      exit: e.result?.details?.exitCode ?? null,
    });
  });

  pi.on("message_end", async (e: any, ctx) => {
    const m = e.message;
    if (m?.role !== "assistant" || !m.usage) return;
    record(ctx.cwd, { type: "llm", model: m.model, input: m.usage.input, output: m.usage.output, cache_read: m.usage.cacheRead, stop: m.stopReason });
    // A reply that hits the output limit loses whatever tool call it was writing, and the agent
    // would otherwise just stop. Tell the model what happened so it retries in smaller steps.
    const calledTool = Array.isArray(m.content) && m.content.some((c: any) => c?.type === "toolCall");
    if (m.stopReason === "length" && !calledTool && cutoffs < 3) {
      cutoffs++;
      try {
        pi.sendUserMessage(
          "Your last reply was cut off at the output length limit before it called any tool, so nothing was saved. " +
            "Continue the task, but think briefly and work in smaller steps: write at most about 150 lines " +
            "per tool call, creating a long file with its first part and adding the rest with further edits.",
          { deliverAs: "followUp" },
        );
      } catch {
        /* not streaming any more: nothing to continue */
      }
    }
  });

  // ---- guard rails ------------------------------------------------------------------------------
  // Three things go wrong in long local-model sessions: programs that never end, the same call
  // repeated without anything changing, and a context that grows until the model loses the plot.
  // The cure for the last two is the same: stop, leave a note, and let a fresh session continue.
  const seen = new Map<string, number>(); // identical calls since the last change to any file
  let toolCalls = 0;
  let blocked = 0;
  let handoff = 0; // 0 = working; otherwise the tool-call count at which the handoff was requested
  let projectEdits = 0; // calls that changed a project file (not the agent's own notes)
  let nudged = false;
  const HANDOFF_FILE = ".localmotive/handoff.md";
  const changesFiles = (name: string, input: any) =>
    name === "edit" || name === "write" ||
    (name === "bash" && /(^|[\s;&|])(sed\s+-i|tee|mv|cp|rm|git|patch|mkdir|touch)\b|>/.test(String(input?.command ?? "")));

  const askForHandoff = (why: string) => {
    if (handoff) return;
    handoff = toolCalls || 1;
    try {
      pi.sendUserMessage(
        `Stop working on the task now: ${why}. A fresh session will continue from your files. ` +
          `Write a note for it to ${HANDOFF_FILE} (at most 30 lines): what is finished, what still fails and ` +
          `what you believe the cause is, what you tried that did not work, and the next step to take. ` +
          `Then reply with one line and stop.`,
        { deliverAs: "steer" },
      );
    } catch {
      /* not streaming: the session is ending anyway */
    }
  };

  pi.on("tool_call", async (e: any, ctx) => {
    toolCalls++;
    if (e.toolName === "bash" && BASH_TIMEOUT > 0 && !e.input.timeout) e.input.timeout = BASH_TIMEOUT;
    // `pkill -f PATTERN` matches whole command lines: a pattern that is part of the project's path also
    // matches the runner, this agent and its shell, and has ended a whole build that way.
    if (e.toolName === "bash" && /\b(pkill|killall)\b[^;&|\n]*\s(-[a-zA-Z]*[fr]\b|--full\b|--regexp\b)|\bpgrep\b[^;&\n]*\s(-[a-zA-Z]*f\b|--full\b)[^;&\n]*\|[^;&\n]*\bkill\b/.test(String(e.input?.command ?? ""))) {
      return {
        block: true,
        reason:
          "Not run: `pkill -f` (and `killall -r`) match whole command lines, so they also kill the runner that " +
          "started you, and your own shell, whose command lines contain the project's path. Kill by exact " +
          "program name (`pkill -x NAME`) or by the process ids you started (`kill PID`).",
      };
    }
    if (!GUARDS) return;
    if (handoff && toolCalls - handoff > 6) {
      ctx.abort();
      return { block: true, reason: "This session is over. Stop." };
    }
    if (handoff) return; // let it write the note
    if (toolCalls > MAX_TOOL_CALLS) {
      askForHandoff(`this session has used its budget of ${MAX_TOOL_CALLS} tool calls`);
      return;
    }
    if (changesFiles(e.toolName, e.input)) {
      seen.clear();
      if (!/\.localmotive\//.test(JSON.stringify(e.input ?? {}))) projectEdits++;
      return;
    }
    const sig = e.toolName + JSON.stringify(e.input);
    const n = (seen.get(sig) ?? 0) + 1;
    seen.set(sig, n);
    if (n > 2) {
      blocked++;
      if (blocked >= 6) askForHandoff("you keep repeating calls that cannot give a new result");
      return {
        block: true,
        reason:
          `You have already made this exact call ${n - 1} times since the last file change, with the same result. ` +
          `It was not run again. Use the result you have: change the code, or look somewhere you have not looked.`,
      };
    }
  });

  pi.on("turn_end", async (_e: any, ctx) => {
    if (!GUARDS || handoff) return;
    const used = ctx.getContextUsage()?.tokens ?? 0;
    if (used > WORK_CONTEXT * 0.85) askForHandoff(`the conversation has grown to ${used} tokens`);
    else if (!nudged && projectEdits === 0 && used > WORK_CONTEXT * 0.5 && process.env.LOCALMOTIVE_CHECK) {
      // Reading until the room is gone, then leaving a fine note and no work, is the commonest way a
      // session on a large code base fails.
      nudged = true;
      try {
        pi.sendUserMessage(
          `You have used half of this session's room and have not changed a single project file. Reading and ` +
            `analysis are not progress; a session that ends that way has done nothing. Make your first edit to ` +
            `the code in your next call. From here on read only the lines you are about to change (grep for ` +
            `the place, then read a short range), build early, and fix what the build or the check reports.`,
          { deliverAs: "steer" },
        );
      } catch {
        /* not streaming */
      }
    }
  });

  // ---- output digests ----------------------------------------------------------------------
  pi.on("tool_result", async (e: any, ctx) => {
    if (!DIGEST || e.toolName === "read" || e.toolName.startsWith("lm_")) return;
    const text = textOf(e.content);
    if (text.length <= DIGEST) return;
    const file = join(dir(ctx.cwd, "out"), `${e.toolCallId.replace(/[^\w-]/g, "_")}.txt`);
    writeFileSync(file, text);
    const head = text.slice(0, Math.floor(DIGEST * 0.3));
    const end = text.slice(-Math.floor(DIGEST * 0.7));
    const note = `\n\n[... ${text.length - DIGEST} characters left out; full output: ${file} ...]\n\n`;
    return { content: [{ type: "text", text: head + note + end }] };
  });

  // ---- lm_map: many files, one small call each, spread over the fleet ---------------------
  pi.registerTool({
    name: "lm_map",
    label: "Map over files",
    description:
      "Apply one instruction to many files in parallel on the local fleet and get one short structured " +
      "result per file. The files are not added to this conversation. Good for summarising, locating, or " +
      "extracting facts across more files than you want to read yourself.",
    promptSnippet: "Summarise or extract from many files in parallel without reading them into context",
    promptGuidelines: [
      "Use lm_map instead of reading files one by one when you need an overview of more than three files.",
    ],
    parameters: Type.Object({
      paths: Type.Array(Type.String(), { description: "Files to process (relative to the working directory)" }),
      instruction: Type.String({ description: "What to produce for each file" }),
      fields: Type.Optional(
        Type.Array(Type.String(), { description: "Names of the string fields wanted per file (default: summary)" }),
      ),
      combine: Type.Optional(Type.String({ description: "Optional instruction to merge all results into one answer" })),
    }),
    async execute(_id, params: any, signal, _onUpdate, ctx) {
      const fields: string[] = params.fields?.length ? params.fields : ["summary"];
      const schema = {
        type: "object",
        required: fields,
        additionalProperties: false,
        properties: Object.fromEntries(fields.map((f) => [f, { type: "string" }])),
      };
      const items: Array<{ id: string; text: string }> = [];
      const skipped: string[] = [];
      for (const p of params.paths) {
        try {
          items.push({ id: p, text: `File: ${p}\n\n${readForModel(ctx.cwd, p)}` });
        } catch (err) {
          skipped.push(`${p}: ${(err as Error).message}`);
        }
      }
      if (!items.length) throw new Error(`no readable files. ${skipped.join("; ")}`);
      const spec: any = { items, instruction: params.instruction, schema, role: "worker", max_tokens: 500 };
      if (params.combine) spec.reduce = { instruction: params.combine, role: "coder", max_tokens: 1200 };
      const out = await post("/v1/map", spec, signal);
      const lines = out.results.map((r: any) =>
        r.output ? `${r.id}: ${JSON.stringify(r.output)}` : `${r.id}: FAILED ${r.error ?? ""}`,
      );
      let text = lines.join("\n");
      if (out.reduce) text += `\n\nCOMBINED:\n${typeof out.reduce.output === "string" ? out.reduce.output : JSON.stringify(out.reduce.output)}`;
      if (skipped.length) text += `\n\nSKIPPED:\n${skipped.join("\n")}`;
      return { content: [{ type: "text", text }], details: out.stats };
    },
  });

  // ---- lm_ask: a second opinion in a fresh context ----------------------------------------
  pi.registerTool({
    name: "lm_ask",
    label: "Ask another role",
    description:
      "Send a self-contained question, optionally with files, to another model role (review, coder, worker) " +
      "in a fresh context and get its answer. The other model sees only what you pass here.",
    promptSnippet: "Get a review or second opinion from another model role in a fresh context",
    promptGuidelines: ["Use lm_ask with role review to have finished work checked before you report it done."],
    parameters: Type.Object({
      role: Type.String({ description: "review, coder, worker or tools" }),
      question: Type.String({ description: "Everything the other model needs to know, and what you want back" }),
      paths: Type.Optional(Type.Array(Type.String(), { description: "Files to include in full" })),
    }),
    async execute(_id, params: any, signal, _onUpdate, ctx) {
      let content = params.question;
      for (const p of params.paths ?? []) content += `\n\n===== ${p} =====\n${readForModel(ctx.cwd, p)}`;
      const out = await post(
        "/v1/chat/completions",
        { model: params.role, max_tokens: 2500, messages: [{ role: "user", content }] },
        signal,
      );
      const text = out.choices?.[0]?.message?.content || "(empty answer)";
      return { content: [{ type: "text", text }], details: { usage: out.usage } };
    },
  });

  // ---- run_check: the task's own definition of done ---------------------------------------
  const CHECK = process.env.LOCALMOTIVE_CHECK;
  if (CHECK) {
    pi.registerTool({
      name: "run_check",
      label: "Run the task check",
      description:
        `Runs the command that decides whether the current task is done: ${CHECK}. ` +
        "Returns pass or fail and the end of the output. Takes no arguments.",
      promptSnippet: "Run the task's check command and get pass/fail with the end of the output",
      promptGuidelines: ["Use run_check instead of typing the task's check command into bash."],
      parameters: Type.Object({}),
      async execute(_id, _params, signal, _onUpdate, ctx) {
        const limit = Number(process.env.LOCALMOTIVE_CHECK_TIMEOUT ?? 600);
        const res = await new Promise<{ code: number; out: string }>((done) => {
          const p = spawn("timeout", ["-k", "5", String(limit), "bash", "-c", CHECK], { cwd: ctx.cwd, signal });
          let out = "";
          p.stdout.on("data", (d) => (out += d));
          p.stderr.on("data", (d) => (out += d));
          p.on("error", (e) => done({ code: 127, out: out + String(e) }));
          p.on("close", (code) => done({ code: code ?? 137, out }));
        });
        writeFileSync(join(dir(ctx.cwd, "out"), "run_check.txt"), res.out);
        if (res.code === 0) return { content: [{ type: "text", text: `PASS\n${tail(res.out, 4)}` }], details: { code: 0 } };
        const why = res.code === 124 ? ` (still running after ${limit}s: an endless loop?)`
          : res.code === 137 ? " (killed: out of memory or runaway process?)" : "";
        throw new Error(`FAIL, exit code ${res.code}${why}\n${tail(res.out, 70)}\n[full output: .localmotive/out/run_check.txt]`);
      },
    });
  }

  // ---- compiled scripts --------------------------------------------------------------------
  // `localmotive scripts compile` writes .localmotive/scripts/<name>.sh and <name>.json.
  const registered = new Set<string>();
  pi.on("session_start", async (_e, ctx) => {
    const sdir = join(ctx.cwd, ".localmotive", "scripts");
    if (!existsSync(sdir)) return;
    for (const f of readdirSync(sdir).filter((n) => n.endsWith(".json"))) {
      let m: any;
      try {
        m = JSON.parse(readFileSync(join(sdir, f), "utf8"));
      } catch {
        continue;
      }
      if (m.stale || !m.name || registered.has(m.name)) continue;
      registered.add(m.name);
      const paramNames: string[] = m.params ?? [];
      pi.registerTool({
        name: `script_${m.name}`,
        label: m.name,
        description: `${m.description} Runs: ${m.commands.join(" ; ")}. Returns the exit code and the end of the output.`,
        promptSnippet: m.description,
        promptGuidelines: [`Use script_${m.name} instead of running ${m.commands.map((c: string) => `\`${c}\``).join(" then ")} through bash.`],
        parameters: Type.Object(Object.fromEntries(paramNames.map((p) => [p, Type.String()]))),
        async execute(_id, params: any, signal, _onUpdate, c) {
          const res = await runScript(join(sdir, `${m.name}.sh`), paramNames.map((p) => String(params[p] ?? "")), c.cwd, signal);
          const keep = res.code === 0 ? (m.digest?.ok_lines ?? 15) : (m.digest?.fail_lines ?? 80);
          const full = join(dir(c.cwd, "out"), `script_${m.name}.txt`);
          writeFileSync(full, res.out);
          const text = `exit code ${res.code}\n${tail(res.out, keep)}\n[full output: ${full}]`;
          if (res.code === 126 || res.code === 127) {
            // Drift guard: the script no longer runs here. Retire it and fall back to plain commands.
            writeFileSync(join(sdir, `${m.name}.json`), JSON.stringify({ ...m, stale: true }, null, 2) + "\n");
            throw new Error(`script_${m.name} no longer works and has been retired; run the commands with bash.\n${text}`);
          }
          if (res.code !== 0) throw new Error(text);
          return { content: [{ type: "text", text }], details: { code: res.code } };
        },
      });
    }
  });
}
