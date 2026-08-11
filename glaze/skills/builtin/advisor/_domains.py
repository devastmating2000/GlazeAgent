"""Domain profiles for the expert-review tools.

Each profile is the difference between "review this code" and a review worth
reading. The model already knows C++; what it does not do unprompted is check
the twenty specific things that go wrong in *kernel* C++, in the order that
matters, and refuse to comment on the ones it cannot see from the excerpt.

A profile carries three things:

* ``checklist`` — what to look for, written as the questions a reviewer who has
  debugged this class of bug would actually ask.
* ``traps`` — regex patterns that catch the mechanical mistakes cheaply and
  exactly. These run before the model and are reported as findings in their own
  right, so an obvious IRQL violation is caught deterministically rather than
  probabilistically.
* ``prompt`` — the framing: what the reviewer is, and what it must not claim.

The traps are conservative on purpose. A false positive in a security review
costs an hour of someone's day, so a pattern is only included when the thing it
matches is nearly always wrong in that domain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Trap:
    """A mechanical mistake worth catching without a model call."""

    pattern: re.Pattern[str]
    finding: str
    severity: str = "warning"
    #: Match across the whole text rather than line by line. Needed whenever the
    #: mistake is a *relationship* between lines — a widget inside a loop, an
    #: allocation that is never checked on the following line.
    multiline: bool = False

    def scan(self, text: str) -> list[tuple[int, str]]:
        if self.multiline:
            hits = []
            for match in self.pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                excerpt = text[match.start() : match.start() + 160].splitlines()
                hits.append((line, excerpt[0].strip() if excerpt else ""))
            return hits
        return [
            (index, line.strip()[:160])
            for index, line in enumerate(text.splitlines(), start=1)
            if self.pattern.search(line)
        ]


@dataclass(frozen=True, slots=True)
class Domain:
    name: str
    title: str
    description: str
    examples: tuple[str, ...]
    role: str
    checklist: tuple[str, ...]
    traps: tuple[Trap, ...] = field(default_factory=tuple)
    input_hint: str = "source code"

    def prompt(self, subject: str, body: str, static: str) -> str:
        checks = "\n".join(f"{index}. {item}" for index, item in enumerate(self.checklist, 1))
        return f"""{self.role}

You are reviewing: {subject}

Work through this checklist. For each item, either report a concrete finding or
say nothing about it — do not pad the review with items that are fine.

{checks}

Rules:
- Every finding must point at a specific line or construct in what you were given.
- If the excerpt does not show enough to judge something, say what you would
  need to see. Do not guess and do not assume the surrounding code is wrong.
- Rank by consequence: what corrupts memory or hangs the machine first, style last.
- Say plainly when the code is correct. A clean review is a useful review.

{static}

--- BEGIN {self.input_hint.upper()} ---
{body}
--- END ---

Reply as JSON only:
{{"verdict": "one sentence overall",
  "findings": [{{"severity": "critical|high|medium|low",
                 "where": "line number or construct",
                 "problem": "what is wrong",
                 "why": "what happens at runtime as a result",
                 "fix": "the specific change"}}],
  "needs_to_see": ["anything you would have to look at to finish the review"]}}
"""


def _trap(
    pattern: str, finding: str, severity: str = "warning", *, multiline: bool = False
) -> Trap:
    return Trap(re.compile(pattern), finding, severity, multiline)


KERNEL = Domain(
    name="kernel",
    title="Kernel code review",
    description=(
        "Review kernel-mode or driver code for IRQL violations, pool misuse, "
        "unchecked user pointers, synchronisation errors and leak paths."
    ),
    examples=(
        "review this driver code",
        "why does this bugcheck at IRQL 2?",
        "is this kernel code safe?",
    ),
    role=(
        "You are reviewing kernel-mode code with someone who has debugged the "
        "resulting bugchecks. You know Windows kernel (IRQL, IRPs, MDLs, pool "
        "types, KeAcquireSpinLock, ProbeForRead) and Linux kernel (context "
        "types, GFP flags, copy_from_user, RCU, spinlock vs mutex) idioms."
    ),
    checklist=(
        "IRQL / context: does anything touch pageable memory, take a mutex, or "
        "call a pageable routine at DISPATCH_LEVEL or higher? On Linux, does "
        "anything sleep in atomic or interrupt context (GFP_KERNEL under a "
        "spinlock, mutex_lock in an ISR, copy_from_user with preemption off)?",
        "User-supplied data: is every buffer from user mode probed and captured "
        "inside a try/except (or copy_from_user checked)? Is it re-read after "
        "validation — the double-fetch that lets a second thread change it "
        "between the check and the use?",
        "Integer arithmetic on sizes: any multiply or add on a length that could "
        "overflow before it reaches an allocator or a copy?",
        "Allocation: correct pool type (NonPagedPoolNx for anything touched at "
        "raised IRQL, never executable), size checked, failure handled, tagged, "
        "and freed on every path including the error paths?",
        "Locking: is the acquire/release balanced on every return? Any lock held "
        "across a call that can block, or across a callback into other code? Is "
        "the acquisition order consistent everywhere (the deadlock)?",
        "Reference counting on objects, files and devices: released on the error "
        "paths as well as the success path?",
        "IRP handling: is the IRP completed exactly once on every path, is "
        "IoMarkIrpPending paired with STATUS_PENDING, and is the cancel routine "
        "race-free?",
        "MDLs: probed and locked with the right access mode, unlocked and freed, "
        "and mapped with the right MmCached/MmNonCached attributes?",
        "Structures shared with user mode: packed and versioned, with no compiler "
        "padding leaking uninitialised kernel stack to user space?",
        "Reentrancy and unload: can this run concurrently on multiple cores, and "
        "can the driver unload while this is in flight?",
    ),
    traps=(
        _trap(
            r"\bExAllocatePool(WithTag)?\s*\(\s*(PagedPool|NonPagedPool)\b(?!Nx)",
            "PagedPool cannot be touched above APC_LEVEL, and plain NonPagedPool "
            "is executable — use NonPagedPoolNx.",
            "high",
        ),
        _trap(
            r"\bExAllocatePool\w*\s*\([^)]*\)\s*;(?!\s*(if|//|/\*))",
            "Allocation result not checked on the next line — a failed allocation "
            "returns NULL and the next dereference bugchecks.",
            multiline=True,
        ),
        _trap(
            r"\bstrcpy\b|\bstrcat\b|\bsprintf\b|\bwcscpy\b|\bwcscat\b",
            "Unbounded string copy in kernel code — use the RtlStringCch* or "
            "safe_str* family, which take the destination size.",
            "high",
        ),
        _trap(
            r"\bmemcpy\s*\([^,]+,\s*(Irp->AssociatedIrp\.SystemBuffer|user\w*|__user)",
            "Copying from a user buffer without an explicit length check against "
            "the input buffer length.",
            "high",
        ),
        _trap(
            r"spin_lock[\s\S]{0,200}?\bkmalloc\s*\([^)]*GFP_KERNEL",
            "GFP_KERNEL can sleep; allocating it inside a spinlock region is the "
            "classic 'scheduling while atomic'. Use GFP_ATOMIC inside the lock.",
            "high",
            multiline=True,
        ),
        _trap(
            r"\bProbeForRead\b|\bProbeForWrite\b",
            "Probe present — check it is inside __try/__except and that the "
            "buffer is captured to kernel memory before validation.",
            "info",
        ),
    ),
)

HYPERVISOR = Domain(
    name="hypervisor",
    title="Hypervisor code review",
    description=(
        "Review VMX/SVM hypervisor code: VMCS/VMCB setup, VM-exit handling, EPT, "
        "MSR and I/O bitmaps, and guest state consistency."
    ),
    examples=(
        "why does my VM-entry fail?",
        "review this VMX setup code",
        "why am I getting an EPT violation loop?",
    ),
    role=(
        "You are reviewing hypervisor code with someone debugging VM-entry "
        "failures and triple faults. You know Intel VT-x (VMCS fields, VM-exit "
        "reasons, EPT, VM-entry checks) and AMD-V (VMCB, NPT, intercepts) at the "
        "level of the SDM and APM."
    ),
    checklist=(
        "VM-entry checks: are the control fields adjusted against the "
        "IA32_VMX_*_CTLS MSRs (allowed-0 forced on, allowed-1 forced off) rather "
        "than written raw? Writing an unsupported bit is the most common cause "
        "of a VM-entry failure with no exit.",
        "Host state: is every host field set — CR0/CR3/CR4, RSP/RIP, the segment "
        "selectors with RPL/TI zero, GDTR/IDTR bases, and the host MSRs? A "
        "missing host segment base is what makes the *host* triple-fault after "
        "the first exit.",
        "Guest state consistency: segment access rights matching the segment "
        "type, unusable bit set where the selector is null, CR0.PE/PG versus "
        "EFER.LME/LMA, and the activity and interruptibility states.",
        "The exit handler: does it advance guest RIP by the instruction length "
        "for the exits that need it — and *not* for faults that must be "
        "re-executed? Advancing on an EPT violation is how you get a guest that "
        "silently skips instructions.",
        "The exit loop: any exit reason that is handled by resuming without "
        "changing the condition that caused it? That is the VM-exit loop.",
        "EPT/NPT: are the permission bits set for what the guest actually does "
        "(execute-only pages need the CPU to support them), is the memory type "
        "correct for MMIO versus RAM, and is the EPT flushed with INVEPT after "
        "a mapping change?",
        "MSR and I/O bitmaps: allocated, zeroed, aligned to 4 KB, and physical "
        "addresses written to the VMCS — not virtual ones.",
        "CPUID virtualisation: are the leaves the guest reads sanitised, and is "
        "the hypervisor present bit (leaf 1 ECX bit 31) set deliberately rather "
        "than by accident?",
        "Per-CPU state: is every VMCS, VMXON region and host stack allocated "
        "per-logical-processor, with no field written from the wrong core?",
        "Interrupt handling: event injection field format, the interrupt window "
        "exiting handshake, and NMI blocking after an IRET-shaped exit.",
    ),
    traps=(
        _trap(
            r"__vmx_vmwrite\s*\(\s*(CPU_BASED|PIN_BASED|VM_ENTRY_CONTROLS|VM_EXIT_CONTROLS|SECONDARY)",
            "Writing a control field — confirm the value was adjusted against "
            "the corresponding IA32_VMX_*_CTLS MSR first.",
            "info",
        ),
        _trap(
            r"(?i)\bvmwrite\s*\([^,]*(MSR_BITMAP|IO_BITMAP|EPT_POINTER)[^,]*,\s*(?!.*(Physical|PA|pa_|MmGetPhysical))",
            "Bitmap and EPT pointer fields take physical addresses; a virtual "
            "address there faults on VM-entry.",
            "high",
        ),
        _trap(
            r"(?i)guest_rip\s*\+=|advance.*rip",
            "RIP advance — verify this exit reason is one where the instruction "
            "should be skipped. EPT violations and exceptions must re-execute.",
            "info",
        ),
        _trap(
            r"(?i)(?:(?:vmxon|vmcs|vmcb)[^;\n]{0,80}\b(?:ExAllocatePool\w*|kmalloc|malloc)\b)"
            r"|(?:\b(?:ExAllocatePool\w*|kmalloc|malloc)\b[\s\S]{0,120}(?:vmxon|vmcs|vmcb))",
            "VMXON/VMCS regions must be 4 KB aligned and physically contiguous — "
            "a general allocator does not guarantee either.",
            "high",
            multiline=True,
        ),
    ),
)

CPP_MEMORY = Domain(
    name="cpp_memory",
    title="C++ ownership and lifetime review",
    description=(
        "Review C++ for ownership, lifetime, RAII and move/copy correctness — "
        "dangling references, double frees and the rule of five."
    ),
    examples=(
        "who owns this pointer?",
        "is this class safe to copy?",
        "review the lifetimes in this code",
    ),
    role=(
        "You are reviewing C++ for ownership and lifetime. You care about who "
        "owns each resource, how long each reference stays valid, and what "
        "happens on every exit path from a scope."
    ),
    checklist=(
        "For each raw pointer and reference: who owns the object, and is the "
        "reference guaranteed to outlive its use? Name the specific path where "
        "it could dangle.",
        "Rule of zero/three/five: does any class own a resource while relying on "
        "the compiler-generated copy? Is a user-declared destructor suppressing "
        "the move operations, silently turning moves into copies?",
        "Moved-from objects: is anything used after being moved from, beyond "
        "assignment and destruction?",
        "Reference and iterator invalidation: does anything hold a reference, "
        "iterator, pointer or string_view into a container across a mutation of "
        "that container?",
        "Temporaries: any reference or string_view bound to a temporary that dies "
        "at the end of the full expression? Returning a string_view into a "
        "std::string parameter is the common form.",
        "Lambda captures: does any capture-by-reference outlive the referent — "
        "particularly a lambda stored, queued or passed to another thread?",
        "shared_ptr cycles, and shared_ptr passed where a raw reference would do "
        "(an atomic refcount bump on a hot path for no ownership change).",
        "std::function and type erasure: what owns the captured state, and can "
        "it be destroyed while the callable is in flight?",
        "Exception paths: is every acquired resource released if the next line "
        "throws? Two raw new expressions in one call is the classic leak.",
        "this-capture in async work: does the object outlive the callback?",
    ),
    traps=(
        _trap(
            r"\bnew\s+\w[\w:<>]*\s*(\(|\[)(?![^;]*(unique_ptr|shared_ptr|make_))",
            "Bare new without an owner — if the next statement throws, this leaks.",
        ),
        _trap(
            r"\bdelete\b(?!\s*\[)(?=[\s\S]{0,40}\bdelete\b)",
            "Two deletes in close succession — check for a double-free path.",
            "high",
            multiline=True,
        ),
        _trap(
            r"(?:(?:thread|async|detach|post|enqueue|then)[^;\n]{0,80}\[&\])"
            r"|(?:\[&\][\s\S]{0,200}(?:thread|async|detach|post|enqueue|then))",
            "Capture-by-reference in a lambda that outlives the enclosing scope.",
            "high",
            multiline=True,
        ),
        _trap(
            r"string_view\s+\w+\s*=\s*[^;]*(\+|to_string|std::string\s*\()",
            "string_view bound to a temporary string — it dangles at the end of "
            "the full expression.",
            "high",
        ),
        _trap(
            r"\b(strcpy|strcat|sprintf|gets|alloca)\s*\(",
            "Unbounded C string function in C++ code.",
            "high",
        ),
        _trap(
            r"~\w+\s*\([^)]*\)\s*\{(?![\s\S]{0,400}(noexcept|try))",
            "Destructor — confirm nothing in it can throw; an exception escaping "
            "a destructor during unwinding calls std::terminate.",
            "info",
            multiline=True,
        ),
    ),
)

CONCURRENCY = Domain(
    name="concurrency",
    title="Concurrency review",
    description=(
        "Review threaded code for data races, deadlocks, memory-ordering "
        "mistakes and lifetime bugs across threads."
    ),
    examples=(
        "is this thread-safe?",
        "why does this deadlock?",
        "review the memory ordering here",
    ),
    role=(
        "You are reviewing concurrent code. You reason in terms of the C++ "
        "memory model — happens-before, acquire/release, sequential consistency "
        "— rather than in terms of what usually happens on x86."
    ),
    checklist=(
        "Shared mutable state: for each variable touched by more than one "
        "thread, what synchronises the accesses? Unsynchronised access to a "
        "non-atomic is a data race and therefore undefined behaviour, not merely "
        "a stale read.",
        "Lock ordering: is every lock acquired in the same order everywhere? "
        "Name the two call paths that could invert it.",
        "Locks held across blocking calls, I/O, callbacks or user code — each is "
        "a place where an unrelated component can deadlock this one.",
        "Memory ordering on atomics: is relaxed used where a happens-before edge "
        "is actually needed? Does each release have a matching acquire on the "
        "same variable?",
        "Double-checked locking: is the guarded pointer atomic with the right "
        "ordering, or is this the broken form?",
        "Condition variables: is the wait inside a loop re-checking the "
        "predicate, and is the predicate change made under the same mutex as the "
        "notify?",
        "Check-then-act: any place that tests a condition and then acts on it, "
        "where another thread could invalidate the condition in between?",
        "Object lifetime across threads: can an object be destroyed while another "
        "thread is inside one of its methods?",
        "Fire-and-forget work: is every thread or task joined, or deliberately "
        "detached with its lifetime reasoned about?",
        "False sharing: are variables written by different threads on the same "
        "cache line?",
    ),
    traps=(
        _trap(
            r"memory_order_relaxed",
            "Relaxed ordering — confirm no happens-before relationship is being "
            "relied on here. Relaxed guarantees atomicity and nothing else.",
        ),
        _trap(
            r"\bvolatile\b\s+(?!.*(MMIO|hardware|register|sig_atomic))",
            "volatile is not a threading primitive in C or C++ — it provides no "
            "atomicity and no ordering. Use std::atomic.",
            "high",
        ),
        _trap(
            r"\.lock\(\)(?=[\s\S]{0,300}\.lock\(\))",
            "Two locks taken in one region — check the acquisition order against "
            "every other site, or use std::scoped_lock for both at once.",
            multiline=True,
        ),
        _trap(
            r"\bwait\s*\(\s*\w+\s*\)\s*;",
            "Condition-variable wait without a predicate — spurious wakeups will "
            "let this through. Use the predicate overload.",
            "high",
        ),
        _trap(
            r"\bstd::thread\s+\w+\s*\([^)]*\)\s*;(?![\s\S]{0,300}(join|detach))",
            "A std::thread that is neither joined nor detached terminates the "
            "process in its destructor.",
            "high",
            multiline=True,
        ),
    ),
)

UNDEFINED_BEHAVIOUR = Domain(
    name="undefined_behaviour",
    title="Undefined behaviour hunt",
    description=(
        "Hunt for undefined behaviour in C and C++: signed overflow, strict "
        "aliasing, alignment, lifetime and unsequenced modification."
    ),
    examples=(
        "is there undefined behaviour here?",
        "why does this break at -O2 but work at -O0?",
    ),
    role=(
        "You are hunting undefined behaviour. You know that UB is not 'works "
        "but is ugly' — the optimiser is allowed to assume it never happens, "
        "which is why the bug appears only at -O2 and only in release."
    ),
    checklist=(
        "Signed integer overflow, including in loop induction variables and in "
        "the size arithmetic before an allocation.",
        "Strict aliasing: any type-punning through a cast rather than memcpy or "
        "std::bit_cast? This is what -fno-strict-aliasing exists to paper over.",
        "Alignment: any cast of a char* or byte buffer to a wider type without "
        "an alignment guarantee?",
        "Shifts: any shift by an amount greater than or equal to the width, or a "
        "left shift of a negative value?",
        "Uninitialised reads, including partially initialised structs later "
        "compared or hashed as a whole.",
        "Pointer arithmetic outside an object or one-past-the-end, and comparing "
        "pointers into different objects.",
        "Unsequenced modification within one expression (i = i++, f(i, i++)).",
        "Object lifetime: use after free, use after destructor, use after the "
        "end of the enclosing scope, and reads of a moved-from object.",
        "Null dereference paths the compiler may have already assumed away — a "
        "null check *after* a dereference tells the optimiser the pointer is "
        "non-null and lets it delete the check.",
        "Missing return on a non-void path, and falling off the end of a "
        "function with a return type.",
    ),
    traps=(
        _trap(
            r"\(\s*(u?int(8|16|32|64)_t|float|double|short|long|unsigned)\s*\*\s*\)\s*&?\w",
            "Type-punning cast — reading through a pointer of a different type "
            "violates strict aliasing. Use memcpy or std::bit_cast.",
            "high",
        ),
        _trap(
            r"\w+\s*=\s*\w+\+\+|\w+\+\+\s*[+\-*/]\s*\w+\+\+|\bf?\w+\s*\(\s*\w+\s*,\s*\w+\+\+",
            "Possible unsequenced modification and read of the same object in "
            "one expression.",
            "high",
        ),
        _trap(
            r"<<\s*(3[2-9]|[4-9]\d|\d{3,})\b",
            "Shift amount at or above the operand width is undefined.",
            "high",
        ),
        _trap(
            r"if\s*\(\s*!?\s*(\w+)\s*(==\s*(NULL|nullptr|0)\s*)?\)(?<=\))(?=[\s\S]{0,10})",
            "Null check — confirm it comes before every dereference of that "
            "pointer, not after.",
            "info",
        ),
        _trap(
            r"\bmemcpy\s*\([^,]+,[^,]+,\s*sizeof\s*\(\s*\w+\s*\*\s*\)",
            "sizeof of a pointer, not of the pointed-to object — this copies 4 "
            "or 8 bytes.",
            "high",
        ),
    ),
)

PERFORMANCE = Domain(
    name="performance",
    title="Performance and memory layout review",
    description=(
        "Review for cache behaviour, memory layout, allocation on hot paths and "
        "missed vectorisation."
    ),
    examples=(
        "why is this slow?",
        "how is this struct laid out?",
        "will this loop vectorise?",
    ),
    role=(
        "You are reviewing for performance, and you reason about memory first: "
        "on modern hardware most 'slow code' is a cache miss, an allocation, or "
        "a branch the predictor cannot learn — not arithmetic."
    ),
    checklist=(
        "Struct layout: field ordering and the padding it causes, whether hot "
        "and cold fields share a cache line, and whether the struct crosses a "
        "64-byte boundary unnecessarily.",
        "Access pattern: is the inner loop walking memory sequentially? "
        "Array-of-structs versus struct-of-arrays for what this code actually "
        "touches.",
        "Allocation on the hot path: any new/malloc, std::string, std::vector "
        "growth, or shared_ptr copy inside the loop?",
        "False sharing: variables written by different threads within 64 bytes "
        "of each other.",
        "Vectorisation blockers: aliasing the compiler cannot rule out, "
        "loop-carried dependencies, non-unit stride, function calls in the body, "
        "or floating-point reassociation the compiler is not allowed to make "
        "without -ffast-math.",
        "Branches: is anything unpredictable in the inner loop that could be "
        "branchless, and is anything predictable being re-checked every "
        "iteration?",
        "Virtual calls and function pointers in hot loops — the indirect branch "
        "plus the missed inlining.",
        "Copies that could be moves or references, especially parameters taken "
        "by value and range-for over a container of non-trivial types without &.",
        "Redundant work: computation inside the loop that is loop-invariant, and "
        "repeated size()/end() calls the compiler may not hoist.",
        "Algorithmic complexity: is there an O(n²) hiding inside an inner "
        "``find`` or ``contains``?",
    ),
    traps=(
        _trap(
            r"for\s*\(\s*(auto|[\w:<>]+)\s+\w+\s*:\s*\w+",
            "Range-for by value — copies each element. Use `const auto&` unless "
            "a copy is intended.",
        ),
        _trap(
            r"\b(?:std::)?vector<[^>;]*>\s+\w+\s*;(?![\s\S]{0,400}reserve)"
            r"[\s\S]{0,400}?\.(?:push_back|emplace_back)\s*\(",
            "Growing a vector without a reserve — reallocations and copies, and "
            "invalidated references.",
            multiline=True,
        ),
        _trap(
            r"for\s*\([^)]*\)[\s\S]{0,200}?\.(?:find|count|contains)\s*\(",
            "A lookup inside a loop — check this is not turning a linear pass "
            "into a quadratic one.",
            multiline=True,
        ),
        _trap(
            r"\bstd::endl\b",
            "std::endl flushes on every line. Use '\\n' unless the flush is wanted.",
            "info",
        ),
        _trap(
            r"\b(shared_ptr|std::string|std::function)\s*<?[^>]*>?\s+\w+\s*\)",
            "Passing by value — confirm ownership is actually being transferred, "
            "otherwise take a const reference.",
            "info",
        ),
    ),
)

IMGUI = Domain(
    name="imgui",
    title="Dear ImGui review",
    description=(
        "Review Dear ImGui code for ID collisions, state that should not live in "
        "the draw loop, docking and DPI mistakes, and per-frame allocations."
    ),
    examples=(
        "why do my ImGui widgets interfere with each other?",
        "why is my ImGui window not docking?",
        "review this ImGui code",
    ),
    role=(
        "You are reviewing Dear ImGui code. You know that ImGui is immediate "
        "mode: every widget is identified by a hash of its label and the current "
        "ID stack, all state lives in the caller, and everything in the draw "
        "function runs every single frame."
    ),
    checklist=(
        "ID collisions: two widgets with the same label in the same ID scope "
        "share state — one will not respond, or both will move together. Look "
        "for labels built in loops without PushID, and for empty labels.",
        "The ##suffix and ###id forms: is a dynamic label changing the ID every "
        "frame (which resets the widget's state), where ###stable was meant?",
        "Begin/End pairing: is every Begin matched by an End on every path "
        "including early returns, and is End called even when Begin returned "
        "false (which is required for Begin, not for BeginChild)?",
        "PushID/PopID, PushStyleVar/PopStyleVar, PushStyleColor/PopStyleColor "
        "and PushFont/PopFont balance across every branch and early return.",
        "State in the draw loop: anything expensive computed every frame that "
        "should be cached — file reads, string formatting, sorting, allocations.",
        "Pointers held across frames: any pointer into a vector that could "
        "reallocate, or a pointer to an ImGui-internal structure?",
        "Docking: is the DockSpace created before the windows that dock into it, "
        "and is the dock builder code guarded so it runs once rather than every "
        "frame?",
        "Fonts and DPI: is the font atlas rebuilt only when the DPI changes "
        "rather than per frame, is ScaleAllSizes applied to a fresh style rather "
        "than compounding, and are font sizes chosen at load rather than scaled?",
        "Textures: are IDs valid for the backend in use, and is anything creating "
        "or destroying a texture inside the draw loop?",
        "Input: is io.WantCaptureMouse/WantCaptureKeyboard respected before the "
        "application handles the same input?",
    ),
    traps=(
        _trap(
            r"ImGui::Begin\s*\((?![\s\S]{0,2000}ImGui::End\s*\(\s*\))",
            "Begin without a visible matching End.",
            "high",
            multiline=True,
        ),
        _trap(
            r"for\s*\([^)]*\)\s*\{(?![\s\S]{0,300}PushID)[\s\S]{0,300}?"
            r"ImGui::(?:Button|Selectable|InputText|Checkbox|SliderFloat)\s*\(\s*\"[^\"#]*\"",
            "Widget with a constant label inside a loop — every iteration shares "
            "one ID. Wrap the body in PushID(i)/PopID().",
            "high",
            multiline=True,
        ),
        _trap(
            r"ImGui::PushStyleVar\s*\((?![\s\S]{0,600}PopStyleVar)",
            "PushStyleVar without a matching PopStyleVar in view — the style "
            "leaks into the rest of the frame.",
            multiline=True,
        ),
        _trap(
            r"ImGui::(Text|LabelText)\s*\(\s*[a-zA-Z_]\w*\s*\)",
            "Passing a runtime string as the format argument — a stray %s in the "
            "data is a format-string bug. Use TextUnformatted or \"%s\".",
            "high",
        ),
        _trap(
            r"(AddFontFrom\w+|Fonts->Build\(\)|ScaleAllSizes)",
            "Font or style scaling — confirm this runs on DPI change only, not "
            "every frame.",
            "info",
        ),
    ),
)

REVERSE = Domain(
    name="reverse",
    title="Reverse engineering assistance",
    description=(
        "Interpret disassembly or decompiler output: recover types, identify "
        "structures and calling conventions, and name what a function does."
    ),
    examples=(
        "what does this function do?",
        "recover the struct from this offsets access",
        "what calling convention is this?",
    ),
    role=(
        "You are reading disassembly or decompiler output with someone reversing "
        "a binary. You infer types from how values are used rather than from "
        "what they are declared as, and you say when an inference is a guess."
    ),
    checklist=(
        "What the function does, in one sentence, and a proposed name.",
        "Calling convention: which registers carry arguments, who cleans the "
        "stack, where the return value is, and whether this is a member function "
        "with a this pointer.",
        "Argument types and count, inferred from how each is used — sizes of the "
        "accesses, whether it is dereferenced, whether it is compared to a "
        "constant.",
        "Structure recovery: for each base pointer that is accessed at fixed "
        "offsets, propose the layout with field sizes and likely types.",
        "Stack frame: locals, buffers and their sizes, saved registers, and "
        "whether there is a stack cookie.",
        "Control flow: the loops, the early-out conditions, and any check that "
        "looks like validation.",
        "Library and syscall identification: what standard functions the calls "
        "correspond to, and what the constants passed to them mean.",
        "Interesting constants: magic values, hash seeds, sizes and error codes "
        "worth searching for.",
        "Whether the code shows signs of obfuscation, anti-debugging or a packer "
        "stub.",
        "What to look at next to confirm the reading.",
    ),
    input_hint="disassembly or decompiler output",
)

API_DESIGN = Domain(
    name="api_design",
    title="API and ABI review",
    description=(
        "Review a public interface for usability, misuse resistance and — for "
        "shared libraries — ABI compatibility."
    ),
    examples=(
        "review this API",
        "is this change ABI compatible?",
        "is this header a good interface?",
    ),
    role=(
        "You are reviewing a public interface. Your standard is that the "
        "obvious use should be correct and the incorrect use should be hard to "
        "write — and, for a shipped library, that today's change does not break "
        "someone else's binary."
    ),
    checklist=(
        "Can the API be used wrongly without a compiler error? Parameters of the "
        "same type in a row that could be swapped, bare bools at call sites, "
        "raw pointers with unclear ownership.",
        "Ownership and lifetime: does each function make clear who owns what it "
        "returns and how long anything it hands out stays valid?",
        "Error reporting: is it consistent across the interface, and is it "
        "possible to ignore an error silently?",
        "const-correctness, noexcept where it is guaranteed, and [[nodiscard]] "
        "on anything whose result must not be dropped.",
        "Header hygiene: what does including this header pull in, and could any "
        "of it be forward-declared or moved to the implementation?",
        "ABI, for a shared library: any change to a class layout, virtual table, "
        "inline function, default argument, enum value, or exported signature "
        "breaks binary compatibility with existing callers. Name each one.",
        "Symbol visibility: is the exported surface deliberate, or is everything "
        "visible by default?",
        "Versioning: is there a way to add to this interface later without "
        "breaking it — a reserved field, a size member, an opaque handle?",
        "Consistency with the rest of the codebase's conventions.",
        "What the documentation would have to say that the signature does not "
        "already say. Each of those is a design smell.",
    ),
)

ARCHITECTURE = Domain(
    name="architecture",
    title="Architecture and over-engineering review",
    description=(
        "Review structure and abstraction: coupling, layering, and abstractions "
        "that cost more than they save."
    ),
    examples=(
        "is this over-engineered?",
        "review the architecture of this module",
        "is this abstraction worth it?",
    ),
    role=(
        "You are reviewing structure. You are equally suspicious of tangled code "
        "and of abstraction added for a second use case that never arrived — the "
        "interface with one implementation, the factory that constructs one "
        "type, the event bus between two functions."
    ),
    checklist=(
        "Where are the module boundaries, and does the dependency direction "
        "match them? Name any cycle.",
        "Which abstractions have exactly one implementation, and what would be "
        "lost by removing them?",
        "Indirection that adds a hop without adding a decision: pass-through "
        "wrappers, managers that only delegate, config objects with one field.",
        "Coupling: what would have to change together, and is that surprising?",
        "State: where does it live, who mutates it, and is any of it duplicated "
        "in two places that could disagree?",
        "Error handling strategy: is it consistent, or does each layer invent "
        "its own?",
        "Testability: what needs a real database, network or clock to test, and "
        "what would it take to not need one?",
        "The parts a new contributor would misread, and what makes them "
        "misleading.",
        "What is missing rather than wrong: a boundary that should exist, a "
        "concept the code keeps expressing indirectly.",
        "If this were half the size, what would you cut?",
    ),
)

CRASH = Domain(
    name="crash",
    title="Crash and dump analysis",
    description=(
        "Interpret a crash: a stack trace, bugcheck, panic or sanitiser report — "
        "what failed, where, and what to look at next."
    ),
    examples=(
        "what does this bugcheck mean?",
        "analyse this stack trace",
        "why did this segfault?",
    ),
    role=(
        "You are analysing a crash with someone who has the dump in front of "
        "them. You separate what the evidence proves from what it merely "
        "suggests, and you finish with the specific next command to run."
    ),
    checklist=(
        "What the crash code or signal means, exactly — including what each "
        "parameter of a Windows bugcheck holds.",
        "Where the fault occurred: the faulting frame, and whether the stack "
        "looks trustworthy or corrupted.",
        "The nature of the bad address: null, small offset from null (a null "
        "struct pointer plus a field offset), a poison pattern, freed memory, or "
        "a wild value.",
        "What the call chain says about how execution arrived there.",
        "Whether this looks like the cause or a downstream symptom — memory "
        "corruption usually crashes somewhere innocent.",
        "For a sanitiser report: which allocation and which free the report "
        "names, and what that pairing means.",
        "Concurrency: does the crash pattern suggest a race — a torn value, an "
        "object freed under another thread?",
        "The single most informative next step, as a specific debugger command "
        "(!analyze -v, dt on the structure, lm to check the module, ~*k for all "
        "threads).",
        "What in the source to examine, given the frames.",
        "What would confirm or eliminate the leading hypothesis.",
    ),
    input_hint="crash dump, stack trace or sanitiser report",
)

SECURITY_REVIEW = Domain(
    name="security",
    title="Memory-safety and security review",
    description=(
        "Review native code for exploitable bugs: buffer handling, integer "
        "issues, injection points and trust boundaries."
    ),
    examples=(
        "is this code exploitable?",
        "security review this parser",
        "check this input handling",
    ),
    role=(
        "You are reviewing native code for exploitable bugs. You think in terms "
        "of trust boundaries: what an attacker controls, how far that data "
        "travels, and what it can reach."
    ),
    checklist=(
        "Trust boundary: what input is attacker-controlled, and where does it "
        "first get used without validation?",
        "Every buffer write: is the bound derived from the destination size, or "
        "from the source length? The second is the bug.",
        "Integer handling on any length or index: overflow, truncation on "
        "assignment to a narrower type, and signed/unsigned comparison that lets "
        "a negative length pass a maximum check.",
        "Off-by-one, especially around NUL termination and inclusive bounds.",
        "Use-after-free and double-free paths, including error paths that free "
        "and then fall through to a cleanup that frees again.",
        "Format strings built from data, and any printf-family call where the "
        "format is not a literal.",
        "Command and path construction from input: injection, traversal, and "
        "symlink races between a check and an open.",
        "TOCTOU: anything checked and then used, where the state can change in "
        "between.",
        "Cryptographic use: hard-coded keys, predictable randomness, missing "
        "verification, and comparisons of secrets that are not constant-time.",
        "For each real finding, state what an attacker gains — information "
        "disclosure, a crash, or control of execution.",
    ),
)

TEMPLATES = Domain(
    name="templates",
    title="C++ template and metaprogramming review",
    description=(
        "Review templates: instantiation errors, overload resolution, SFINAE and "
        "concepts, and compile-time cost."
    ),
    examples=(
        "why won't this template compile?",
        "explain this template error",
        "review this metaprogramming",
    ),
    role=(
        "You are reviewing C++ templates. You know two-phase lookup, dependent "
        "names, overload resolution order, SFINAE and concepts, and you can read "
        "an instantiation backtrace to the line that actually matters."
    ),
    checklist=(
        "Dependent names: is `typename` present before every dependent type and "
        "`template` before every dependent template member? Missing one reads as "
        "a syntax error far from the cause.",
        "Two-phase lookup: anything relying on a name that only exists at "
        "instantiation, which GCC and Clang reject but MSVC historically "
        "accepted?",
        "Overload resolution: which candidates exist, and which is chosen for the "
        "call in question? Watch for a greedy perfect-forwarding constructor "
        "beating the copy constructor.",
        "SFINAE versus a hard error: is the failing expression in the immediate "
        "context? If not, it is an error rather than a removed candidate.",
        "Concepts and requires-clauses: is the constraint expressing what is "
        "actually needed, and does the diagnostic point at the real requirement?",
        "Forwarding references: is `std::forward` used with the right type, and "
        "is anything forwarded twice?",
        "Template instantiation cost: how many instantiations does this produce, "
        "and could any of it be moved to a non-template base or an erased "
        "implementation?",
        "ODR: are any inline or template definitions differing between "
        "translation units?",
        "Error message quality: could a static_assert with a message replace a "
        "hundred-line instantiation backtrace?",
        "Whether the metaprogramming is earning its complexity, or whether a "
        "runtime solution would be clearer at the same cost.",
    ),
)

DOMAINS: tuple[Domain, ...] = (
    KERNEL,
    HYPERVISOR,
    CPP_MEMORY,
    CONCURRENCY,
    UNDEFINED_BEHAVIOUR,
    PERFORMANCE,
    IMGUI,
    TEMPLATES,
    REVERSE,
    API_DESIGN,
    ARCHITECTURE,
    CRASH,
    SECURITY_REVIEW,
)

BY_NAME = {domain.name: domain for domain in DOMAINS}

__all__ = ["BY_NAME", "DOMAINS", "Domain", "Trap"]
