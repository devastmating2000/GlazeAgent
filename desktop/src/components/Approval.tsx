/** The one thing that blocks the agent until a human decides. */

import type { Approval } from "../state/useAgent";

export function ApprovalDialog({
  approval,
  onAnswer,
}: {
  approval: Approval;
  onAnswer: (approved: boolean, remember: boolean) => void;
}) {
  const critical = approval.risk === "critical" || approval.risk === "high";
  return (
    <div className="scrim">
      <div className={`approval ${critical ? "critical" : ""}`}>
        <div className="approval-head">
          <span className={`badge risk-${approval.risk}`}>{approval.risk}</span>
          <h2>{approval.tool}</h2>
        </div>

        <p className="approval-summary">{approval.summary}</p>
        {approval.reason && <p className="approval-reason">{approval.reason}</p>}

        {Object.keys(approval.arguments).length > 0 && (
          <pre className="code approval-args">
            {JSON.stringify(approval.arguments, null, 2)}
          </pre>
        )}

        <div className="approval-actions">
          {/* Deny is the default focus: the safe answer should be the one a
              stray Enter key produces. */}
          <button className="deny" autoFocus onClick={() => onAnswer(false, false)}>
            Don't
          </button>
          <button className="allow-once" onClick={() => onAnswer(true, false)}>
            Allow once
          </button>
          {!critical && (
            <button className="allow-always" onClick={() => onAnswer(true, true)}>
              Always allow {approval.tool}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
