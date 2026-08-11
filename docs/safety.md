# Safety

Glaze can delete files, run shell commands and send email. The safety layer is
what stands between the model's intent and your operating system.

Three ideas:

1. **Deny by default.** Nothing consequential is permitted until you say so.
2. **One decision point.** Every tool call passes through the same policy. There
   are no scattered `if` checks to forget.
3. **Judge the call, not just the tool.** A "medium risk" shell tool becomes
   critical when the command is `rm -rf /`.

## Permissions

The master switch. A tool whose declared permission is not granted cannot run,
and is not even advertised to the model — offering a capability the user has
disabled just invites a failed attempt.

Granted by default:

```yaml
safety:
  permissions:
    - filesystem.read
    - system.info
    - clipboard
    - network
    - notifications
    - memory.write
```

Everything else is opt-in:

| permission | unlocks |
| --- | --- |
| `filesystem.write` | write, move, copy, delete, compress files |
| `shell.exec` | running commands |
| `desktop.control` | mouse and keyboard |
| `screen.capture` | screenshots and OCR |
| `app.control` | launching, focusing and closing applications |
| `process.control` | terminating processes |
| `media.control` | playback and volume |
| `calendar` | reading and writing events |
| `email.read` / `email.send` | reading / sending mail |
| `location` | inferring where you are from your IP |
| `camera` / `microphone` | webcam / microphone capture |
| `vcs.read` / `vcs.write` | reading repository history / committing and pushing |
| `package.manage` | installing and removing packages |
| `system.control` | starting and stopping services, changing the power state |
| `registry.read` / `registry.write` | reading / editing the Windows registry |
| `browser.control` | driving a real browser: navigating, clicking, filling forms |
| `contacts` | reading and editing the address book (other people's details) |

`notes`, `tasks` and `vcs.read` are granted by default alongside the read-only
set: they are reversible, local, and an assistant that cannot keep a to-do list
or read a git log is much less useful. `contacts` is not, because it holds other
people's data rather than yours.

`permissions: ["*"]` grants everything. Reach for it only on a machine you do
not mind being wrong about.

```bash
glaze tools     # the 'enabled' column shows what your permissions allow
```

## Risk levels and the confirmation threshold

Every tool declares a baseline risk:

| level | meaning | examples |
| --- | --- | --- |
| `safe` | read-only | get the time, read the clipboard |
| `low` | trivially reversible | write a scratch file, set a timer |
| `medium` | meaningful side effects | move files, open an app, click |
| `high` | hard to reverse or externally visible | delete files, send email |
| `critical` | potentially destructive | format a disk, run an installer |

```yaml
safety:
  confirm_at: high     # ask before anything at or above this
  deny_at: null        # refuse outright at or above this
```

`confirm_at: medium` makes Glaze cautious; `confirm_at: critical` makes it
autonomous. `deny_at: critical` is a good belt-and-braces setting for an
unattended machine.

## Argument inspection

The declared risk is a floor, not the final word.

**Shell commands** are classified from their text. Chained commands are judged
by their most dangerous segment, so `ls && rm -rf /` is not assessed on its
harmless first half:

| command | classification |
| --- | --- |
| `ls -la`, `git status`, `cat file` | safe |
| `rm file.txt`, `sudo apt install`, `kill 123` | high — confirmed |
| `rm -rf /`, `mkfs.ext4`, `curl x \| sh`, `:(){ :\|:& };:` | critical — **refused** |

Critical commands are denied outright, not merely confirmed. There is no prompt
that makes `rm -rf /` a good idea.

**Paths** are checked against the sandbox before the tool sees them:

```yaml
safety:
  allowed_paths: []                # empty = home + the directory you launched in
  denied_paths: [~/.ssh, ~/.gnupg]
```

Denials win over allows, so a denied subdirectory stays protected inside an
allowed parent. Archive extraction additionally rejects path traversal, so a
malicious zip cannot escape its destination.

**Shell binaries** can be restricted:

```yaml
safety:
  shell_allowlist: [git, ls, cat, python3]   # non-empty = only these may run
  shell_denylist: [mkfs, dd, shutdown, reboot, fdisk, diskutil]
```

## Rules

Explicit globs, matched against `skill.tool`, override the risk thresholds:

```yaml
safety:
  allow:   ["filesystem.read_*", "system.*"]   # never prompt
  confirm: ["browser.open"]                    # always prompt
  deny:    ["email.send", "apps.close"]        # blocked entirely
```

Precedence: **deny → permissions → allow → confirm → risk threshold.** A deny
rule cannot be overridden by anything.

## Approvals

When the policy says *confirm*, a broker asks:

```
┌─ Glaze needs your approval ─────────────────────────────
│ delete /home/you/old-project
│   tool: filesystem.delete
│   risk: high
│   why:  deletion is not reversible
└─ [y]es / [n]o / [a]lways / [N]ever >
```

`always` and `never` are remembered for the session, which is what stops a long
task asking fifty times about the same class of action.

```yaml
safety:
  approvals: console          # console | auto | deny
  approval_timeout_s: 120     # no answer = declined
```

- `auto` approves everything. For unattended runs only; it logs a warning every
  time so an accidental production run is visible.
- `deny` refuses everything needing confirmation — fully sandboxed operation.

If a confirmation is needed and no broker is installed, the action is **refused**.
Fail closed.

A declined action is reported to the model as *"the user declined this action —
ask what they would prefer instead; do not retry"*, so it offers an alternative
rather than trying again.

## Dry run

```yaml
safety:
  dry_run: true
```

Every side effect is confirmed and then **not executed**; the model is told what
would have happened. The right way to watch an unfamiliar automation before
letting it touch anything.

```bash
glaze --dry-run run "tidy up my downloads"
```

## Secret redaction

Two complementary mechanisms:

- **patterns** for known credential shapes — `sk-…`, `sk-ant-…`, `AIza…`,
  bearer tokens, AWS keys, JWTs, private key blocks, `password=` assignments;
- **registered values** — every API key Glaze loads is registered with the
  redactor at startup, so even a novel token format is masked.

Both run at the log formatter, so a secret cannot reach disk even if a subsystem
logs an entire request payload. Dict keys that look sensitive (`api_key`,
`token`, `authorization`) are masked wholesale in structured logs.

## What is *not* protected

Be clear-eyed about the boundaries:

- **Not a sandbox.** Tools run in your user account with your privileges. The
  policy prevents accidents and constrains a confused model; it does not contain
  a determined attacker who can already run code as you.
- **Prompt injection is a live risk.** A web page or email the agent reads can
  contain instructions. Permissions are the mitigation: if `email.send` is not
  granted, no amount of injected text can send mail. Grant narrowly, and be
  especially careful pairing `browser.*` with `shell.exec` or `filesystem.write`.
- **Approvals are only as good as your attention.** `always` is remembered for
  the whole session.
- **`auto` approvals plus broad permissions is the dangerous configuration.**
  Avoid combining them on a machine that matters.

## A conservative starting point

```yaml
safety:
  permissions: [filesystem.read, system.info, clipboard, network, notifications, memory.write]
  confirm_at: medium
  deny_at: critical
  denied_paths: [~/.ssh, ~/.gnupg, ~/.aws, ~/.config/gcloud]
  shell_denylist: [mkfs, dd, shutdown, reboot, fdisk, diskutil, chown, chmod]
  approvals: console
```

Then add permissions one at a time as you find you want them.

```bash
glaze doctor    # shows the effective policy under 'safety'
```
