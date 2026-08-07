"""Safety: permissions, risk assessment, approvals and secret redaction.

Glaze can delete files, run shell commands and send email.  The safety layer is
what stands between the model's intent and the operating system:

* :mod:`~glaze.safety.policy` classifies every tool call as *allow*, *confirm*
  or *deny* based on declared permissions, risk level, path/command sandboxes
  and user configuration;
* :mod:`~glaze.safety.approvals` asks the human when the policy says *confirm*;
* :mod:`~glaze.safety.redaction` keeps credentials out of logs and prompts.
"""

from __future__ import annotations

from glaze.safety.approvals import (
    ApprovalBroker,
    ApprovalRequest,
    AutoApproveBroker,
    CallbackApprovalBroker,
    ConsoleApprovalBroker,
    DenyAllBroker,
)
from glaze.safety.policy import Decision, SafetyPolicy, Verdict
from glaze.safety.redaction import Redactor

__all__ = [
    "ApprovalBroker",
    "ApprovalRequest",
    "AutoApproveBroker",
    "CallbackApprovalBroker",
    "ConsoleApprovalBroker",
    "Decision",
    "DenyAllBroker",
    "Redactor",
    "SafetyPolicy",
    "Verdict",
]
