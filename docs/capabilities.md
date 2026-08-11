# Capability audit

A subsystem-by-subsystem account of what Glaze has, what was added to close the
gaps, and what was deliberately not built. The reference list is the standard
inventory of AI-agent subsystems; each row says where the capability lives and,
where it does not exist, why not.

Three verdicts are used:

- **present** — implemented, tested, and reachable from the agent.
- **added** — did not exist; built to close this gap.
- **not built** — deliberately absent, with the reason. Absent capabilities are
  worth more as an honest list than as stubs.

---

## Core intelligence

| capability | verdict | where |
| --- | --- | --- |
| Planning | present | `planner/planner.py` — plans only above a complexity threshold |
| Replanning | present | `Planner.replan()`, triggered by reflection or step failure |
| Goal tracking | **added** | `agent/goals.py` — a goal tree with acceptance criteria |
| Working memory | **added** | `agent/working_memory.py` — distilled facts for one run |
| Short-term memory | present | `memory/short_term.py` — summarised, not truncated |
| Long-term memory | present | `memory/manager.py` preferences |
| Episodic memory | present | `MemoryManager.record_episode`, and habits derived from them |
| Semantic memory | present | `MemoryManager.learn_fact` |
| Context management | present | `agent/context.py` + the conversation window |
| Context compression | present | `compact_conversation`, plus working memory, which is what lets bulky observations be dropped |
| Self-reflection | present | `agent/reflection.py` — continue / replan / finish |
| Confidence estimation | **added** | `agent/verification.py::estimate_confidence` — no model call |
| Uncertainty handling | **added** | `UncertaintyPolicy` — two thresholds, both raised by risk |
| State management | present | `RunState`, one per request, so concurrent runs do not collide |

Goal tracking and planning are separate on purpose. A plan says *how*; a goal
says *what for* and what would count as done. A replan changes the plan and
never the goal.

## Agent execution

| capability | verdict | where |
| --- | --- | --- |
| Agent loop | present | `agent/loop.py` — ReAct with conditional planning |
| Task executor | present | `planner/scheduler.py` — DAG, parallel where independent |
| Task verifier | **added** | `agent/verification.py::TaskVerifier` |
| Observation system | present | tool results normalised into observations |
| Action verification | **added** | verification for answers; `webauto.state` for screen actions |
| Error recovery | present | retry, replan, and blocked-step propagation |
| Retry system | present | `core/utils/retry.py`, plus per-tool `Tool.retries` |
| Timeout system | present | per-tool and global, in the executor |
| Rollback | **added** | `core/rollback.py` + the `undo` skill |
| Background tasks | **added** | `runtime/jobs.py` + the `jobs` skill |
| Scheduler | present | `runtime/scheduler.py` — cron-like recurring tasks |
| Event bus | present | `core/events.py` — dot-namespaced, subscriber-isolated |

## Tool system

| capability | verdict | where |
| --- | --- | --- |
| Registry | present | `tools/registry.py` |
| Discovery | present | `ToolRegistry.search`, `ToolRouter.rank` |
| Router | **added** | `tools/router.py` — shortlists a large catalogue by relevance |
| Validator | present | Pydantic models, validated before the policy runs |
| Permissions | present | `safety/policy.py` |
| Risk levels | present | declared per tool, escalated by argument inspection |
| Timeouts | present | executor |
| Retries | **added** | `Tool.retries`, transient failures only, never cancellation |
| Logging | present | structured, with secret redaction |
| Health checks | **added** | `Tool.health()`, probed across the catalogue by the router |

## Computer control

| capability | verdict | where |
| --- | --- | --- |
| Screen capture | present | `vision/screen.py` |
| Computer vision | present | `vision/grounding.py` — contours plus OCR |
| OCR | present | `vision/ocr.py` |
| Mouse / keyboard | present | `desktop` skill |
| Clipboard | present | `clipboard` skill |
| Window manager | present | `desktop.list_windows`, `focus_window`, `window_state` |
| Multi-monitor | present | `vision.monitors`, `hardware.displays` |
| DPI / resolution | **added** | `hardware.displays` reports scale alongside resolution |
| UI element detection | present | `UIGrounder.elements` |
| Semantic UI control | present | `desktop.click_text`, `vision.find_element` |

## System

| capability | verdict | where |
| --- | --- | --- |
| Process manager | present | `system.processes`, `system.kill_process` |
| Service manager | **added** | `services` skill — systemd, sysvinit, `sc`, launchctl |
| Registry manager | **added** | `registry` skill — Windows only, guarded elsewhere |
| Environment manager | present | `environment` skill |
| System information | present | `system.info` |
| System monitor | present | `system.resources` |
| Device manager | **added** | `hardware.usb`, `hardware.storage` |
| Audio device manager | **added** | `hardware.audio_devices` |
| Power management | **added** | `power` skill |
| Network manager | present | `network` skill |

## Filesystem

| capability | verdict | where |
| --- | --- | --- |
| File manager | present | `filesystem` skill |
| File search / content search | present | `filesystem.search` |
| File watcher | **added** | `files.watch` |
| File organiser | present | `filesystem.organise` |
| Duplicate detector | **added** | `files.duplicates` — size groups before hashing |
| File comparator | **added** | `files.compare` — unified diff, or first-differing byte |
| PDF / DOCX parser | present | `documents` skill |
| XLSX parser | **added** | `files.read_spreadsheet` |
| CSV parser | present | `data` skill |
| Archive manager | present | `filesystem.compress`, `filesystem.extract` |

## Web

| capability | verdict | where |
| --- | --- | --- |
| Web search | present | `browser.search` |
| Browser control | **added** | `webauto` skill — Playwright |
| Page reader | present | `browser.fetch`, `webauto.read` |
| DOM analyser | **added** | `webauto.elements`, `webauto.links` |
| Form filler | **added** | `webauto.fill`, `webauto.fill_form` |
| Tab manager | **added** | `webauto.tabs` |
| Download manager | present | `browser.download` |
| Cookie manager | **added** | `webauto.cookies` — names and scopes, never values |
| Popup / auth / CAPTCHA detection | **added** | `webauto.state` |
| Page change detection | **added** | `webauto.wait_for` |
| Upload manager | not built | `webauto.fill` handles file inputs; a separate tool would add nothing |

## Voice and environment

Every capability in these two groups was already present: wake word, VAD,
streaming STT and TTS, barge-in, audio device selection, noise handling; and
time, timezone, location, weather, OS, hostname, username, active window, screen
info, network status, CPU, RAM and disk. **GPU information** was the one gap and
is now `hardware.gpu`.

## Skills

Registry, loader, discovery, dependencies, permissions, versioning,
configuration and health checks are all present in `skills/`.

**Skill sandboxing** is *not built*, and the reason is worth stating: skills run
in-process, so a skill can do anything Python can do. The isolation that exists
is the permission system and the safety policy, which govern what a skill's
*tools* may do. Real isolation would need a subprocess or a WASM boundary, and
pretending the current design provides it would be worse than saying it does not.

## Developer, C/C++ and reverse engineering

The single largest gap, now four skills and one review layer.

| area | verdict | where |
| --- | --- | --- |
| Code architecture / review / clean code | **added** | `advisor.architecture`, `advisor.api_design`, `quality` |
| Refactoring signals | **added** | `quality.complexity`, `quality.long_functions`, `quality.duplication` |
| Dead code / duplication / naming / comments | **added** | `quality` — including the comment that restates its code |
| Header dependency analysis | **added** | `build.includes` |
| ABI compatibility | **added** | `advisor.api_design` |
| RAII / ownership / lifetime / move semantics | **added** | `advisor.cpp_memory` |
| Exception safety / undefined behaviour | **added** | `advisor.undefined_behaviour` |
| Data race / deadlock / memory ordering | **added** | `advisor.concurrency` |
| Memory layout / cache locality | **added** | `advisor.performance` |
| Compiler / flag / linker analysis | **added** | `build.compile`, `build.flags`, `build.explain_error` |
| Build system / CMake | **added** | `build.cmake` |
| Template analysis | **added** | `advisor.templates` |
| Symbol resolution / demangling | **added** | `disasm.symbols`, `disasm.demangle` |
| Dependency graph / call graph | **added** | `disasm.call_graph` |
| Disassembly / C→ASM | **added** | `disasm.disassemble`, `disasm.to_assembly` |
| Instruction, SIMD and extension analysis | **added** | `disasm.instruction`, `hardware.cpu` |
| Kernel: memory, concurrency, IRQL, IRP, MDL, bugchecks | **added** | `advisor.kernel`, `advisor.crash` |
| Hypervisor: VMX/SVM, VMCS/VMCB, VM-exit, EPT/NPT | **added** | `advisor.hypervisor` |
| ImGui: state, IDs, docking, fonts, DPI, performance | **added** | `advisor.imgui` |
| PE / ELF / Mach-O, sections, imports, exports | **added** | `binary` — pure Python, no dependencies |
| Strings, entropy, packing detection | **added** | `binary.strings`, `binary.entropy` |
| Binary diff | **added** | `binary.diff` |
| Type / structure / signature recovery | **added** | `advisor.reverse` |
| Exploit mitigations (checksec) | **added** | `binary.hardening` |

### Not built, and why

- **Decompiler.** Writing one is a multi-year project, and shelling out to Ghidra
  or IDA would be a wrapper around software the user may not have. `disasm` plus
  `advisor.reverse` reads decompiler output when you have one.
- **PDB and DWARF parsers.** The formats are large and the toolchain already
  reads them: `nm`, `objdump`, `readelf` and `llvm-symbolizer` are wrapped
  instead. What `binary` implements from scratch is the part that must work with
  nothing installed.
- **WinDbg / KD integration.** Requires a live debug session, which is a
  different execution model from a tool call. `advisor.crash` analyses the output
  of the commands rather than issuing them.
- **ETW / WPP tracing.** Windows-only, needs elevation, and produces volumes of
  data that would need their own storage layer.
- **Assembler and instruction encoder.** `disasm.to_assembly` covers "what does
  the compiler emit"; hand-assembling bytes is served better by `as` or `nasm`
  directly.
- **Function similarity and clustering.** Needs a corpus and an index to compare
  against; without one it produces confident nonsense.
- **XREF engine, control-flow and basic-block graphs.** `disasm.call_graph`
  covers the question people actually ask ("what calls this?"). Full CFG
  reconstruction on stripped binaries is a decompiler problem.
- **Live patching.** Modifying a running process is a debugger's job, and the
  failure mode is a corrupted process rather than an error message.

Everything on that list would be a wrapper around tooling the user already has,
or a shallow imitation of a specialist tool. The tools that exist do the analysis
themselves.

---

## Added after the first audit

Four subsystems that the audit did not list, because the reference inventory
does not name them — and each one changes what Glaze *is* rather than what it
knows.

| capability | where | why it matters |
| --- | --- | --- |
| Code editing | `glaze/editing/`, `edit` skill | Glaze could read and judge code but not change it. Edits are anchored to content rather than line numbers, applied as transactions, and reversible as a whole. |
| Semantic code understanding | `glaze/lsp/`, `lsp` skill | Everything before this was regex plus `ast` for Python. A language server gives exact definitions, references, types and renames in every language that has one. |
| Debugging | `glaze/debugger/`, `debug` skill | `advisor.crash` reads debugger output; this issues the commands. Breakpoints, stepping, real locals, expressions evaluated in the frame that failed. |
| Desktop interface | `glaze/server/`, `desktop/` | The CLI was the only way in. An Agent API over WebSocket and HTTP lets a desktop shell — or anything else — drive the same runtime without a second copy of the agent. |
| Runtime reconfiguration | `glaze/server/settings.py` | Configuration was read once at startup, so changing the model meant restarting. Providers are now rebuilt on the next request, safety policy is re-derived, and every editable section is validated against the same schema the file uses. |
| Project management | `glaze/server/projects.py` | The agent worked wherever it was launched. Projects are now remembered, pinned, and creatable — a folder, a repository and a `.gitignore`, and nothing you have to delete afterwards. |
| Working-tree review | `glaze/server/vcs.py` | Change sets show what one edit did; this shows what the project currently is, whoever changed it. Read-only by construction, so the interface can refresh it without asking permission. |
| Initiative | `glaze/runtime/triggers.py`, `suggestions` skill | Everything else is reactive. Triggers propose — never act — subject to quiet hours, cooldowns, rate limits, and dismissals that stick. |

The design constraint on the last one is worth stating: the hard part of
proactivity is not noticing things, it is deciding that most of what you noticed
is not worth interrupting for. An assistant that interrupts badly gets muted,
and a muted assistant has no initiative at all.

---

## Inventory

51 skills, 369 tools. `glaze tools` lists them with risk levels and whether your
permissions currently allow each one; `glaze skills` shows which loaded and any
that failed.
